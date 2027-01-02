//! Native ROCm/HIP GPU inference engine for Cohere Transcribe 2B / Nano.
//!
//! Uses a single resident HIP stream, `hipModuleLoadData` on the build-time
//! compiled `cohere_rocm.hsaco`, and `hipblasSgemm` for prefill/encoder GEMMs
//! paired with fused wave32 Q4 GEMV kernels for single-token decode steps.

use std::ffi::c_char;
use std::ffi::c_int;
use std::ffi::c_uint;
use std::ffi::c_void;
use std::ffi::CStr;
use std::ffi::CString;
use std::path::Path;
use std::ptr;

use anyhow::anyhow;
use anyhow::bail;
use anyhow::ensure;
use anyhow::Result;

use crate::features::split_audio;
use crate::features::MelExtractor;
use crate::features::N_MELS;
use crate::guard::guarded_chunk;
use crate::guard::trim_tail;
use crate::guard::ChunkResult;
use crate::guard::STOP_BAR;
use crate::guard::TRIM_BAR;
use crate::onnx_loader::load_decoder_weights;
use crate::onnx_loader::load_encoder_weights;
use crate::onnx_loader::ConvWeight;
use crate::onnx_loader::DecoderWeights;
use crate::onnx_loader::EncoderWeights;
use crate::onnx_loader::Q4Weight;
use crate::tokenizer::Tokenizer;

const DECODER_START: i64 = 13_764; // "▁"
const EOS: i64 = 3;
const MAX_LENGTH: usize = 512;
const MAX_PREFILL: usize = 64;

const MEL_FILTERS_BYTES: &[u8] = include_bytes!("../assets/mel_filters.bin");
const TOKENIZER_JSON: &str = include_str!("../assets/tokenizer.json");
const HSACO_BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/cohere_rocm.hsaco"));

const HIP_SUCCESS: c_int = 0;
const HIP_MEMCPY_HOST_TO_DEVICE: c_int = 1;
const HIP_MEMCPY_DEVICE_TO_HOST: c_int = 2;
const HIP_R_32F: c_int = 0;
const HIP_R_16F: c_int = 2;
const HIPBLAS_COMPUTE_32F: c_int = 2;
const HIPBLAS_GEMM_DEFAULT: c_int = 160;
const HIPBLAS_STATUS_SUCCESS: c_int = 0;
const HIPBLAS_OP_N: c_int = 111;
const HIPBLAS_OP_T: c_int = 112;

type HipStream = *mut c_void;
type HipModule = *mut c_void;
type HipFunction = *mut c_void;
type HipBlasHandle = *mut c_void;

#[link(name = "amdhip64")]
extern "C" {
    fn hipGetDeviceCount(count: *mut c_int) -> c_int;
    fn hipGetErrorString(err: c_int) -> *const c_char;
    fn hipMalloc(ptr: *mut *mut c_void, size: usize) -> c_int;
    fn hipFree(ptr: *mut c_void) -> c_int;
    fn hipMemcpy(dst: *mut c_void, src: *const c_void, size: usize, kind: c_int) -> c_int;
    fn hipStreamCreate(stream: *mut HipStream) -> c_int;
    fn hipStreamDestroy(stream: HipStream) -> c_int;
    fn hipStreamSynchronize(stream: HipStream) -> c_int;
    fn hipModuleLoadData(module: *mut HipModule, image: *const c_void) -> c_int;
    fn hipModuleUnload(module: HipModule) -> c_int;
    fn hipModuleGetFunction(
        func: *mut HipFunction,
        module: HipModule,
        name: *const c_char,
    ) -> c_int;
    fn hipModuleLaunchKernel(
        func: HipFunction,
        gx: c_uint,
        gy: c_uint,
        gz: c_uint,
        bx: c_uint,
        by: c_uint,
        bz: c_uint,
        shared_bytes: c_uint,
        stream: HipStream,
        params: *mut *mut c_void,
        extra: *mut *mut c_void,
    ) -> c_int;
}

#[link(name = "hipblas")]
extern "C" {
    fn hipblasCreate(handle: *mut HipBlasHandle) -> c_int;
    fn hipblasDestroy(handle: HipBlasHandle) -> c_int;
    fn hipblasSetStream(handle: HipBlasHandle, stream: HipStream) -> c_int;
    fn hipblasSgemm(
        handle: HipBlasHandle,
        transa: c_int,
        transb: c_int,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: *const f32,
        a: *const f32,
        lda: c_int,
        b: *const f32,
        ldb: c_int,
        beta: *const f32,
        c: *mut f32,
        ldc: c_int,
    ) -> c_int;
    fn hipblasGemmEx(
        handle: HipBlasHandle,
        transa: c_int,
        transb: c_int,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: *const c_void,
        a: *const c_void,
        a_type: c_int,
        lda: c_int,
        b: *const c_void,
        b_type: c_int,
        ldb: c_int,
        beta: *const c_void,
        c: *mut c_void,
        c_type: c_int,
        ldc: c_int,
        compute_type: c_int,
        algo: c_int,
    ) -> c_int;
}

fn hip_check(code: c_int, ctx: &str) -> Result<()> {
    if code == HIP_SUCCESS {
        return Ok(());
    }
    let msg = unsafe {
        let p = hipGetErrorString(code);
        if p.is_null() {
            "unknown HIP error".to_owned()
        } else {
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    };
    bail!("{ctx}: HIP error {code} ({msg})")
}

fn hipblas_check(code: c_int, ctx: &str) -> Result<()> {
    if code == HIPBLAS_STATUS_SUCCESS {
        return Ok(());
    }
    bail!("{ctx}: hipBLAS error {code}")
}

/// Returns true if at least one ROCm GPU device is visible to HIP.
pub fn rocm_available() -> bool {
    let mut count: c_int = 0;
    let rc = unsafe { hipGetDeviceCount(&mut count) };
    rc == HIP_SUCCESS && count > 0
}

struct GpuBuf {
    ptr: *mut c_void,
    bytes: usize,
}

unsafe impl Send for GpuBuf {}

impl GpuBuf {
    fn alloc(bytes: usize) -> Result<Self> {
        let alloc_bytes = bytes.max(4);
        let mut ptr: *mut c_void = ptr::null_mut();
        let rc = unsafe { hipMalloc(&mut ptr, alloc_bytes) };
        hip_check(rc, "hipMalloc")?;
        Ok(Self {
            ptr,
            bytes: alloc_bytes,
        })
    }

    fn upload_slice<T: Copy>(slice: &[T]) -> Result<Self> {
        let bytes = std::mem::size_of_val(slice);
        let buf = Self::alloc(bytes)?;
        if bytes > 0 {
            let rc = unsafe {
                hipMemcpy(
                    buf.ptr,
                    slice.as_ptr() as *const c_void,
                    bytes,
                    HIP_MEMCPY_HOST_TO_DEVICE,
                )
            };
            hip_check(rc, "hipMemcpy H2D")?;
        }
        Ok(buf)
    }

    fn write_slice<T: Copy>(&mut self, slice: &[T]) -> Result<()> {
        let bytes = std::mem::size_of_val(slice);
        ensure!(bytes <= self.bytes, "GpuBuf write overflow ({bytes} > {})", self.bytes);
        if bytes > 0 {
            let rc = unsafe {
                hipMemcpy(
                    self.ptr,
                    slice.as_ptr() as *const c_void,
                    bytes,
                    HIP_MEMCPY_HOST_TO_DEVICE,
                )
            };
            hip_check(rc, "hipMemcpy H2D write")?;
        }
        Ok(())
    }

    fn read_scalar_i32(&self) -> Result<i32> {
        let mut val: i32 = 0;
        let rc = unsafe {
            hipMemcpy(
                (&mut val as *mut i32) as *mut c_void,
                self.ptr,
                std::mem::size_of::<i32>(),
                HIP_MEMCPY_DEVICE_TO_HOST,
            )
        };
        hip_check(rc, "hipMemcpy D2H scalar i32")?;
        Ok(val)
    }

    fn as_ptr<T>(&self) -> *const T {
        self.ptr as *const T
    }

    fn as_mut_ptr<T>(&self) -> *mut T {
        self.ptr as *mut T
    }
}

impl Drop for GpuBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = hipFree(self.ptr);
            }
            self.ptr = ptr::null_mut();
        }
    }
}

struct Kernels {
    dequant_nbits_to_f16: HipFunction,
    f32_to_f16: HipFunction,
    matmul_nbits_gemv_f32: HipFunction,
    conv2d_s2_p1_silu_f32: HipFunction,
    dw_conv2d_s2_p1_f32: HipFunction,
    bias_silu_nchw_f32: HipFunction,
    transpose_subsampler_f32: HipFunction,
    rms_norm_f32: HipFunction,
    skip_rms_norm_f32: HipFunction,
    add_bias_f32: HipFunction,
    add_scaled_f32: HipFunction,
    swiglu_f32: HipFunction,
    glu_split_f32: HipFunction,
    depthwise_conv1d_silu_f32: HipFunction,
    rope_enc_f32: HipFunction,
    enc_sdpa_f32: HipFunction,
    transpose_cross_kv_f32: HipFunction,
    embed_q4_f32: HipFunction,
    rope_dec_and_kv_write_f32: HipFunction,
    dec_gqa_sdpa_f32: HipFunction,
    dec_cross_mha_f32: HipFunction,
    argmax_f32: HipFunction,
}

fn load_fn(module: HipModule, name: &str) -> Result<HipFunction> {
    let cname = CString::new(name)?;
    let mut f: HipFunction = ptr::null_mut();
    let rc = unsafe { hipModuleGetFunction(&mut f, module, cname.as_ptr()) };
    hip_check(rc, &format!("hipModuleGetFunction({name})"))?;
    Ok(f)
}

struct HipRuntime {
    stream: HipStream,
    module: HipModule,
    blas: HipBlasHandle,
    k: Kernels,
}

unsafe impl Send for HipRuntime {}

impl HipRuntime {
    fn new() -> Result<Self> {
        if !rocm_available() {
            bail!("no ROCm GPU device available");
        }
        let mut stream: HipStream = ptr::null_mut();
        hip_check(unsafe { hipStreamCreate(&mut stream) }, "hipStreamCreate")?;

        let mut blas: HipBlasHandle = ptr::null_mut();
        hipblas_check(unsafe { hipblasCreate(&mut blas) }, "hipblasCreate")?;
        hipblas_check(unsafe { hipblasSetStream(blas, stream) }, "hipblasSetStream")?;

        let mut module: HipModule = ptr::null_mut();
        hip_check(
            unsafe { hipModuleLoadData(&mut module, HSACO_BYTES.as_ptr() as *const c_void) },
            "hipModuleLoadData(cohere_rocm.hsaco)",
        )?;

        let k = Kernels {
            dequant_nbits_to_f16: load_fn(module, "dequant_nbits_to_f16")?,
            f32_to_f16: load_fn(module, "f32_to_f16")?,
            matmul_nbits_gemv_f32: load_fn(module, "matmul_nbits_gemv_f32")?,
            conv2d_s2_p1_silu_f32: load_fn(module, "conv2d_s2_p1_silu_f32")?,
            dw_conv2d_s2_p1_f32: load_fn(module, "dw_conv2d_s2_p1_f32")?,
            bias_silu_nchw_f32: load_fn(module, "bias_silu_nchw_f32")?,
            transpose_subsampler_f32: load_fn(module, "transpose_subsampler_f32")?,
            rms_norm_f32: load_fn(module, "rms_norm_f32")?,
            skip_rms_norm_f32: load_fn(module, "skip_rms_norm_f32")?,
            add_bias_f32: load_fn(module, "add_bias_f32")?,
            add_scaled_f32: load_fn(module, "add_scaled_f32")?,
            swiglu_f32: load_fn(module, "swiglu_f32")?,
            glu_split_f32: load_fn(module, "glu_split_f32")?,
            depthwise_conv1d_silu_f32: load_fn(module, "depthwise_conv1d_silu_f32")?,
            rope_enc_f32: load_fn(module, "rope_enc_f32")?,
            enc_sdpa_f32: load_fn(module, "enc_sdpa_f32")?,
            transpose_cross_kv_f32: load_fn(module, "transpose_cross_kv_f32")?,
            embed_q4_f32: load_fn(module, "embed_q4_f32")?,
            rope_dec_and_kv_write_f32: load_fn(module, "rope_dec_and_kv_write_f32")?,
            dec_gqa_sdpa_f32: load_fn(module, "dec_gqa_sdpa_f32")?,
            dec_cross_mha_f32: load_fn(module, "dec_cross_mha_f32")?,
            argmax_f32: load_fn(module, "argmax_f32")?,
        };

        Ok(Self {
            stream,
            module,
            blas,
            k,
        })
    }

    fn launch(
        &self,
        func: HipFunction,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared_bytes: u32,
        params: &mut [*mut c_void],
        label: &str,
    ) -> Result<()> {
        let rc = unsafe {
            hipModuleLaunchKernel(
                func,
                grid.0,
                grid.1,
                grid.2,
                block.0,
                block.1,
                block.2,
                shared_bytes,
                self.stream,
                params.as_mut_ptr(),
                ptr::null_mut(),
            )
        };
        hip_check(rc, label)
    }

    fn sync(&self) -> Result<()> {
        hip_check(unsafe { hipStreamSynchronize(self.stream) }, "hipStreamSynchronize")
    }

    /// Run linear projection `Y[M, N] = X[M, K] @ W[N, K]^T (+ bias)`.
    /// Uses fused vectorized Q4 GEMV when `m == 1`, else FP16 dequant + `hipblasGemmEx`.
    #[allow(clippy::too_many_arguments)]
    fn linear_q4(
        &self,
        x: &GpuBuf,
        w: &GpuQ4,
        bias: Option<&GpuBuf>,
        y: &GpuBuf,
        w_deq_f16: &GpuBuf,
        x_f16: &GpuBuf,
        m: usize,
    ) -> Result<()> {
        let n = w.n as c_int;
        let k = w.k as c_int;
        let half_bs = w.block_size / 2;
        ensure!(
            half_bs.is_power_of_two(),
            "MatMulNBits block_size {} not power-of-two",
            w.block_size
        );
        let log2_half_bs = half_bs.trailing_zeros() as c_int;
        let has_zp: c_int = if w.zp.is_some() { 1 } else { 0 };
        let zp_ptr: *const u8 = w.zp.as_ref().map_or(ptr::null(), |b| b.as_ptr());

        if m == 1 {
            let mut x_ptr = x.as_ptr::<f32>();
            let mut q4_ptr = w.q4.as_ptr::<u8>();
            let mut sc_ptr = w.scales.as_ptr::<f32>();
            let mut zp_p = zp_ptr;
            let mut bias_ptr: *const f32 = bias.map_or(ptr::null(), |b| b.as_ptr());
            let mut y_ptr = y.as_mut_ptr::<f32>();
            let mut n_arg = n;
            let mut k_arg = k;
            let mut hbs_arg = log2_half_bs;
            let mut hz_arg = has_zp;
            let mut hb_arg: c_int = if bias.is_some() { 1 } else { 0 };
            let grid_x = (w.n as u32).div_ceil(4);
            let mut params: [*mut c_void; 11] = [
                (&mut x_ptr as *mut _) as *mut c_void,
                (&mut q4_ptr as *mut _) as *mut c_void,
                (&mut sc_ptr as *mut _) as *mut c_void,
                (&mut zp_p as *mut _) as *mut c_void,
                (&mut bias_ptr as *mut _) as *mut c_void,
                (&mut y_ptr as *mut _) as *mut c_void,
                (&mut n_arg as *mut _) as *mut c_void,
                (&mut k_arg as *mut _) as *mut c_void,
                (&mut hbs_arg as *mut _) as *mut c_void,
                (&mut hz_arg as *mut _) as *mut c_void,
                (&mut hb_arg as *mut _) as *mut c_void,
            ];
            return self.launch(
                self.k.matmul_nbits_gemv_f32,
                (grid_x, 1, 1),
                (128, 1, 1),
                0,
                &mut params,
                "matmul_nbits_gemv_f32",
            );
        }

        // Cast X[M, K] from F32 -> F16 scratch.
        let x_elems = m * w.k;
        ensure!(
            x_f16.bytes >= x_elems * 2,
            "x_f16 scratch too small ({} < {})",
            x_f16.bytes,
            x_elems * 2
        );
        {
            let mut src_ptr = x.as_ptr::<f32>();
            let mut dst_ptr = x_f16.as_mut_ptr::<u16>();
            let mut n_arg = x_elems as c_int;
            let grid_x = ((x_elems + 1) / 2).div_ceil(256) as u32;
            let mut params: [*mut c_void; 3] = [
                (&mut src_ptr as *mut _) as *mut c_void,
                (&mut dst_ptr as *mut _) as *mut c_void,
                (&mut n_arg as *mut _) as *mut c_void,
            ];
            self.launch(
                self.k.f32_to_f16,
                (grid_x, 1, 1),
                (256, 1, 1),
                0,
                &mut params,
                "f32_to_f16",
            )?;
        }

        // Dequantize W[N, K] into FP16 scratch buffer via 2D division-free grid.
        let need_bytes = w.n * w.k * 2;
        ensure!(
            w_deq_f16.bytes >= need_bytes,
            "w_deq_f16 scratch too small ({} < {need_bytes})",
            w_deq_f16.bytes
        );
        {
            let mut q4_ptr = w.q4.as_ptr::<u8>();
            let mut sc_ptr = w.scales.as_ptr::<f32>();
            let mut zp_p = zp_ptr;
            let mut out_ptr = w_deq_f16.as_mut_ptr::<u16>();
            let mut n_arg = n;
            let mut k_arg = k;
            let mut hbs_arg = log2_half_bs;
            let mut hz_arg = has_zp;
            let half_k = (w.k / 2) as u32;
            let grid_x = half_k.div_ceil(256);
            let mut params: [*mut c_void; 8] = [
                (&mut q4_ptr as *mut _) as *mut c_void,
                (&mut sc_ptr as *mut _) as *mut c_void,
                (&mut zp_p as *mut _) as *mut c_void,
                (&mut out_ptr as *mut _) as *mut c_void,
                (&mut n_arg as *mut _) as *mut c_void,
                (&mut k_arg as *mut _) as *mut c_void,
                (&mut hbs_arg as *mut _) as *mut c_void,
                (&mut hz_arg as *mut _) as *mut c_void,
            ];
            self.launch(
                self.k.dequant_nbits_to_f16,
                (grid_x, w.n as u32, 1),
                (256, 1, 1),
                0,
                &mut params,
                "dequant_nbits_to_f16",
            )?;
        }

        // Row-major Y[M, N] = X[M, K] @ W[N, K]^T
        // <=> Col-major Y_cm[N, M] = W_cm[K, N]^T @ X_cm[K, M]
        let alpha = 1.0f32;
        let beta = 0.0f32;
        let m_i = m as c_int;
        hipblas_check(
            unsafe {
                hipblasGemmEx(
                    self.blas,
                    HIPBLAS_OP_T,
                    HIPBLAS_OP_N,
                    n,
                    m_i,
                    k,
                    (&alpha as *const f32) as *const c_void,
                    w_deq_f16.ptr as *const c_void,
                    HIP_R_16F,
                    k,
                    x_f16.ptr as *const c_void,
                    HIP_R_16F,
                    k,
                    (&beta as *const f32) as *const c_void,
                    y.ptr,
                    HIP_R_32F,
                    n,
                    HIPBLAS_COMPUTE_32F,
                    HIPBLAS_GEMM_DEFAULT,
                )
            },
            "hipblasGemmEx",
        )?;

        if let Some(b) = bias {
            self.add_bias(y, b, m, w.n)?;
        }
        Ok(())
    }

    /// Pointwise 1x1 NCHW conv2d via `hipblasSgemm` + bias + SiLU.
    fn pw_conv2d_1x1_silu(
        &self,
        input: &GpuBuf,
        w: &GpuConv,
        out: &GpuBuf,
        c_out: usize,
        c_in: usize,
        hw: usize,
    ) -> Result<()> {
        // Row-major out[C_out, HW] = w[C_out, C_in] @ input[C_in, HW]
        // <=> Col-major out_cm[HW, C_out] = input_cm[HW, C_in] @ w_cm[C_in, C_out]
        let alpha = 1.0f32;
        let beta = 0.0f32;
        hipblas_check(
            unsafe {
                hipblasSgemm(
                    self.blas,
                    HIPBLAS_OP_N,
                    HIPBLAS_OP_N,
                    hw as c_int,
                    c_out as c_int,
                    c_in as c_int,
                    &alpha,
                    input.as_ptr::<f32>(),
                    hw as c_int,
                    w.weight.as_ptr::<f32>(),
                    c_in as c_int,
                    &beta,
                    out.as_mut_ptr::<f32>(),
                    hw as c_int,
                )
            },
            "hipblasSgemm(pw_conv2d_1x1)",
        )?;

        let mut o_p = out.as_mut_ptr::<f32>();
        let mut b_p = w.bias.as_ptr::<f32>();
        let mut c_a = c_out as c_int;
        let mut hw_a = hw as c_int;
        let grid = ((c_out * hw) as u32).div_ceil(256);
        let mut params: [*mut c_void; 4] = [
            (&mut o_p as *mut _) as *mut c_void,
            (&mut b_p as *mut _) as *mut c_void,
            (&mut c_a as *mut _) as *mut c_void,
            (&mut hw_a as *mut _) as *mut c_void,
        ];
        self.launch(
            self.k.bias_silu_nchw_f32,
            (grid, 1, 1),
            (256, 1, 1),
            0,
            &mut params,
            "bias_silu_nchw_f32",
        )
    }

    fn rms_norm(
        &self,
        x: &GpuBuf,
        weight: &GpuBuf,
        out: &GpuBuf,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<()> {
        let mut x_ptr = x.as_ptr::<f32>();
        let mut w_ptr = weight.as_ptr::<f32>();
        let mut o_ptr = out.as_mut_ptr::<f32>();
        let mut r_arg = rows as c_int;
        let mut d_arg = dim as c_int;
        let mut e_arg = eps;
        let block = if dim <= 128 { 128 } else { 256 };
        let mut params: [*mut c_void; 6] = [
            (&mut x_ptr as *mut _) as *mut c_void,
            (&mut w_ptr as *mut _) as *mut c_void,
            (&mut o_ptr as *mut _) as *mut c_void,
            (&mut r_arg as *mut _) as *mut c_void,
            (&mut d_arg as *mut _) as *mut c_void,
            (&mut e_arg as *mut _) as *mut c_void,
        ];
        self.launch(
            self.k.rms_norm_f32,
            (rows as u32, 1, 1),
            (block, 1, 1),
            0,
            &mut params,
            "rms_norm_f32",
        )
    }

    fn skip_rms_norm(
        &self,
        x: &GpuBuf,
        res: &GpuBuf,
        weight: &GpuBuf,
        norm_out: &GpuBuf,
        sum_out: &GpuBuf,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<()> {
        let mut x_ptr = x.as_ptr::<f32>();
        let mut r_ptr = res.as_ptr::<f32>();
        let mut w_ptr = weight.as_ptr::<f32>();
        let mut n_ptr = norm_out.as_mut_ptr::<f32>();
        let mut s_ptr = sum_out.as_mut_ptr::<f32>();
        let mut rows_arg = rows as c_int;
        let mut dim_arg = dim as c_int;
        let mut eps_arg = eps;
        let mut params: [*mut c_void; 8] = [
            (&mut x_ptr as *mut _) as *mut c_void,
            (&mut r_ptr as *mut _) as *mut c_void,
            (&mut w_ptr as *mut _) as *mut c_void,
            (&mut n_ptr as *mut _) as *mut c_void,
            (&mut s_ptr as *mut _) as *mut c_void,
            (&mut rows_arg as *mut _) as *mut c_void,
            (&mut dim_arg as *mut _) as *mut c_void,
            (&mut eps_arg as *mut _) as *mut c_void,
        ];
        self.launch(
            self.k.skip_rms_norm_f32,
            (rows as u32, 1, 1),
            (256, 1, 1),
            0,
            &mut params,
            "skip_rms_norm_f32",
        )
    }

    fn add_bias(&self, x: &GpuBuf, bias: &GpuBuf, rows: usize, dim: usize) -> Result<()> {
        let mut x_ptr = x.as_mut_ptr::<f32>();
        let mut b_ptr = bias.as_ptr::<f32>();
        let mut r_arg = rows as c_int;
        let mut d_arg = dim as c_int;
        let grid = ((rows * dim) as u32).div_ceil(256);
        let mut params: [*mut c_void; 4] = [
            (&mut x_ptr as *mut _) as *mut c_void,
            (&mut b_ptr as *mut _) as *mut c_void,
            (&mut r_arg as *mut _) as *mut c_void,
            (&mut d_arg as *mut _) as *mut c_void,
        ];
        self.launch(
            self.k.add_bias_f32,
            (grid, 1, 1),
            (256, 1, 1),
            0,
            &mut params,
            "add_bias_f32",
        )
    }

    fn add_scaled(&self, dst: &GpuBuf, src: &GpuBuf, alpha: f32, n: usize) -> Result<()> {
        let mut d_ptr = dst.as_mut_ptr::<f32>();
        let mut s_ptr = src.as_ptr::<f32>();
        let mut a_arg = alpha;
        let mut n_arg = n as c_int;
        let grid = (n as u32).div_ceil(256);
        let mut params: [*mut c_void; 4] = [
            (&mut d_ptr as *mut _) as *mut c_void,
            (&mut s_ptr as *mut _) as *mut c_void,
            (&mut a_arg as *mut _) as *mut c_void,
            (&mut n_arg as *mut _) as *mut c_void,
        ];
        self.launch(
            self.k.add_scaled_f32,
            (grid, 1, 1),
            (256, 1, 1),
            0,
            &mut params,
            "add_scaled_f32",
        )
    }

    fn swiglu(&self, gate: &GpuBuf, up: &GpuBuf, out: &GpuBuf, n: usize) -> Result<()> {
        let mut g_ptr = gate.as_ptr::<f32>();
        let mut u_ptr = up.as_ptr::<f32>();
        let mut o_ptr = out.as_mut_ptr::<f32>();
        let mut n_arg = n as c_int;
        let grid = (n as u32).div_ceil(256);
        let mut params: [*mut c_void; 4] = [
            (&mut g_ptr as *mut _) as *mut c_void,
            (&mut u_ptr as *mut _) as *mut c_void,
            (&mut o_ptr as *mut _) as *mut c_void,
            (&mut n_arg as *mut _) as *mut c_void,
        ];
        self.launch(
            self.k.swiglu_f32,
            (grid, 1, 1),
            (256, 1, 1),
            0,
            &mut params,
            "swiglu_f32",
        )
    }
}

impl Drop for HipRuntime {
    fn drop(&mut self) {
        unsafe {
            if !self.blas.is_null() {
                let _ = hipblasDestroy(self.blas);
            }
            if !self.module.is_null() {
                let _ = hipModuleUnload(self.module);
            }
            if !self.stream.is_null() {
                let _ = hipStreamDestroy(self.stream);
            }
        }
    }
}

struct GpuQ4 {
    q4: GpuBuf,
    scales: GpuBuf,
    zp: Option<GpuBuf>,
    k: usize,
    n: usize,
    block_size: usize,
}

impl GpuQ4 {
    fn upload(w: &Q4Weight) -> Result<Self> {
        let zp = match &w.zp {
            Some(z) => Some(GpuBuf::upload_slice(z)?),
            None => None,
        };
        Ok(Self {
            q4: GpuBuf::upload_slice(&w.q4)?,
            scales: GpuBuf::upload_slice(&w.scales)?,
            zp,
            k: w.k,
            n: w.n,
            block_size: w.block_size,
        })
    }
}

struct GpuConv {
    weight: GpuBuf,
    bias: GpuBuf,
}

impl GpuConv {
    fn upload(c: &ConvWeight) -> Result<Self> {
        Ok(Self {
            weight: GpuBuf::upload_slice(&c.weight)?,
            bias: GpuBuf::upload_slice(&c.bias)?,
        })
    }
}

struct GpuEncoderLayer {
    norm_ff1: GpuBuf,
    ff1_gate: GpuQ4,
    ff1_gate_bias: GpuBuf,
    ff1_up: GpuQ4,
    ff1_up_bias: GpuBuf,
    ff1_down: GpuQ4,
    ff1_down_bias: GpuBuf,
    norm_self_att: GpuBuf,
    q_proj: GpuQ4,
    q_norm: GpuBuf,
    k_proj: GpuQ4,
    k_norm: GpuBuf,
    v_proj: GpuQ4,
    o_proj: GpuQ4,
    o_bias: GpuBuf,
    norm_conv: GpuBuf,
    pw_conv1: GpuQ4,
    pw_conv1_bias: GpuBuf,
    dw_conv: GpuConv,
    pw_conv2: GpuQ4,
    pw_conv2_bias: GpuBuf,
    norm_ff2: GpuBuf,
    ff2_gate: GpuQ4,
    ff2_gate_bias: GpuBuf,
    ff2_up: GpuQ4,
    ff2_up_bias: GpuBuf,
    ff2_down: GpuQ4,
    ff2_down_bias: GpuBuf,
}

struct GpuEncoder {
    d_enc: usize,
    d_ff: usize,
    enc_heads: usize,
    enc_head_dim: usize,
    attn_scale: f32,
    sub_channels: usize,
    conv_kernel: usize,
    rms_eps: f32,
    inv_freq: GpuBuf,
    sub_conv0: GpuConv,
    sub_conv2: GpuConv,
    sub_conv3: GpuConv,
    sub_conv5: GpuConv,
    sub_conv6: GpuConv,
    sub_linear: GpuQ4,
    sub_linear_bias: GpuBuf,
    layers: Vec<GpuEncoderLayer>,
    out_norm: GpuBuf,
    proj_linear: GpuQ4,
    proj_linear_bias: Option<GpuBuf>,
    cross_k_proj: Vec<GpuQ4>,
    cross_k_norm: Vec<GpuBuf>,
    cross_v_proj: Vec<GpuQ4>,
    d_dec: usize,
    cross_heads: usize,
    dec_head_dim: usize,
}

impl GpuEncoder {
    fn upload(w: &EncoderWeights) -> Result<Self> {
        let mut layers = Vec::with_capacity(w.layers.len());
        for l in &w.layers {
            layers.push(GpuEncoderLayer {
                norm_ff1: GpuBuf::upload_slice(&l.norm_ff1)?,
                ff1_gate: GpuQ4::upload(&l.ff1_gate)?,
                ff1_gate_bias: GpuBuf::upload_slice(&l.ff1_gate_bias)?,
                ff1_up: GpuQ4::upload(&l.ff1_up)?,
                ff1_up_bias: GpuBuf::upload_slice(&l.ff1_up_bias)?,
                ff1_down: GpuQ4::upload(&l.ff1_down)?,
                ff1_down_bias: GpuBuf::upload_slice(&l.ff1_down_bias)?,
                norm_self_att: GpuBuf::upload_slice(&l.norm_self_att)?,
                q_proj: GpuQ4::upload(&l.q_proj)?,
                q_norm: GpuBuf::upload_slice(&l.q_norm)?,
                k_proj: GpuQ4::upload(&l.k_proj)?,
                k_norm: GpuBuf::upload_slice(&l.k_norm)?,
                v_proj: GpuQ4::upload(&l.v_proj)?,
                o_proj: GpuQ4::upload(&l.o_proj)?,
                o_bias: GpuBuf::upload_slice(&l.o_bias)?,
                norm_conv: GpuBuf::upload_slice(&l.norm_conv)?,
                pw_conv1: GpuQ4::upload(&l.pw_conv1)?,
                pw_conv1_bias: GpuBuf::upload_slice(&l.pw_conv1_bias)?,
                dw_conv: GpuConv::upload(&l.dw_conv)?,
                pw_conv2: GpuQ4::upload(&l.pw_conv2)?,
                pw_conv2_bias: GpuBuf::upload_slice(&l.pw_conv2_bias)?,
                norm_ff2: GpuBuf::upload_slice(&l.norm_ff2)?,
                ff2_gate: GpuQ4::upload(&l.ff2_gate)?,
                ff2_gate_bias: GpuBuf::upload_slice(&l.ff2_gate_bias)?,
                ff2_up: GpuQ4::upload(&l.ff2_up)?,
                ff2_up_bias: GpuBuf::upload_slice(&l.ff2_up_bias)?,
                ff2_down: GpuQ4::upload(&l.ff2_down)?,
                ff2_down_bias: GpuBuf::upload_slice(&l.ff2_down_bias)?,
            });
        }
        let proj_linear_bias = match &w.proj_linear_bias {
            Some(b) => Some(GpuBuf::upload_slice(b)?),
            None => None,
        };
        let cross_k_proj = w.cross_k_proj.iter().map(GpuQ4::upload).collect::<Result<Vec<_>>>()?;
        let cross_k_norm = w
            .cross_k_norm
            .iter()
            .map(|v| GpuBuf::upload_slice(v))
            .collect::<Result<Vec<_>>>()?;
        let cross_v_proj = w.cross_v_proj.iter().map(GpuQ4::upload).collect::<Result<Vec<_>>>()?;

        Ok(Self {
            d_enc: w.d_enc,
            d_ff: w.d_ff,
            enc_heads: w.enc_heads,
            enc_head_dim: w.enc_head_dim,
            attn_scale: w.attn_scale,
            sub_channels: w.sub_channels,
            conv_kernel: w.conv_kernel,
            rms_eps: w.rms_eps,
            inv_freq: GpuBuf::upload_slice(&w.inv_freq)?,
            sub_conv0: GpuConv::upload(&w.sub_conv0)?,
            sub_conv2: GpuConv::upload(&w.sub_conv2)?,
            sub_conv3: GpuConv::upload(&w.sub_conv3)?,
            sub_conv5: GpuConv::upload(&w.sub_conv5)?,
            sub_conv6: GpuConv::upload(&w.sub_conv6)?,
            sub_linear: GpuQ4::upload(&w.sub_linear)?,
            sub_linear_bias: GpuBuf::upload_slice(&w.sub_linear_bias)?,
            layers,
            out_norm: GpuBuf::upload_slice(&w.out_norm)?,
            proj_linear: GpuQ4::upload(&w.proj_linear)?,
            proj_linear_bias,
            cross_k_proj,
            cross_k_norm,
            cross_v_proj,
            d_dec: w.d_dec,
            cross_heads: w.cross_heads,
            dec_head_dim: w.dec_head_dim,
        })
    }

    fn max_weight_elems(&self) -> usize {
        let mut m = self.sub_linear.n * self.sub_linear.k;
        m = m.max(self.proj_linear.n * self.proj_linear.k);
        for l in &self.layers {
            m = m
                .max(l.ff1_gate.n * l.ff1_gate.k)
                .max(l.ff1_up.n * l.ff1_up.k)
                .max(l.ff1_down.n * l.ff1_down.k)
                .max(l.pw_conv1.n * l.pw_conv1.k)
                .max(l.q_proj.n * l.q_proj.k);
        }
        for k in &self.cross_k_proj {
            m = m.max(k.n * k.k);
        }
        m
    }
}

struct GpuDecoderLayer {
    ln1: GpuBuf,
    q: GpuQ4,
    qn: GpuBuf,
    k: GpuQ4,
    kn: GpuBuf,
    v: GpuQ4,
    o: GpuQ4,
    ln2: GpuBuf,
    cq: GpuQ4,
    cqn: GpuBuf,
    co: GpuQ4,
    ln3: GpuBuf,
    gate: GpuQ4,
    up: GpuQ4,
    down: GpuQ4,
}

struct GpuDecoder {
    vocab: usize,
    d_dec: usize,
    d_ff: usize,
    q_heads: usize,
    kv_heads: usize,
    cross_heads: usize,
    head_dim: usize,
    self_scale: f32,
    cross_scale: f32,
    rms_eps: f32,
    emb_block_size: usize,
    emb_packed: GpuBuf,
    emb_scales: GpuBuf,
    emb_zp: GpuBuf,
    cos_cache: GpuBuf,
    sin_cache: GpuBuf,
    layers: Vec<GpuDecoderLayer>,
    final_norm: GpuBuf,
    lm_head: GpuQ4,
}

impl GpuDecoder {
    fn upload(w: &DecoderWeights) -> Result<Self> {
        let mut layers = Vec::with_capacity(w.layers.len());
        for l in &w.layers {
            layers.push(GpuDecoderLayer {
                ln1: GpuBuf::upload_slice(&l.ln1)?,
                q: GpuQ4::upload(&l.q)?,
                qn: GpuBuf::upload_slice(&l.qn)?,
                k: GpuQ4::upload(&l.k)?,
                kn: GpuBuf::upload_slice(&l.kn)?,
                v: GpuQ4::upload(&l.v)?,
                o: GpuQ4::upload(&l.o)?,
                ln2: GpuBuf::upload_slice(&l.ln2)?,
                cq: GpuQ4::upload(&l.cq)?,
                cqn: GpuBuf::upload_slice(&l.cqn)?,
                co: GpuQ4::upload(&l.co)?,
                ln3: GpuBuf::upload_slice(&l.ln3)?,
                gate: GpuQ4::upload(&l.gate)?,
                up: GpuQ4::upload(&l.up)?,
                down: GpuQ4::upload(&l.down)?,
            });
        }
        Ok(Self {
            vocab: w.vocab,
            d_dec: w.d_dec,
            d_ff: w.d_ff,
            q_heads: w.q_heads,
            kv_heads: w.kv_heads,
            cross_heads: w.cross_heads,
            head_dim: w.head_dim,
            self_scale: w.self_scale,
            cross_scale: w.cross_scale,
            rms_eps: w.rms_eps,
            emb_block_size: w.emb_block_size,
            emb_packed: GpuBuf::upload_slice(&w.emb_packed)?,
            emb_scales: GpuBuf::upload_slice(&w.emb_scales)?,
            emb_zp: GpuBuf::upload_slice(&w.emb_zp)?,
            cos_cache: GpuBuf::upload_slice(&w.cos_cache)?,
            sin_cache: GpuBuf::upload_slice(&w.sin_cache)?,
            layers,
            final_norm: GpuBuf::upload_slice(&w.final_norm)?,
            lm_head: GpuQ4::upload(&w.lm_head)?,
        })
    }

    fn max_weight_elems(&self) -> usize {
        let mut m = 0usize;
        for l in &self.layers {
            m = m
                .max(l.q.n * l.q.k)
                .max(l.gate.n * l.gate.k)
                .max(l.down.n * l.down.k);
        }
        m
    }
}

struct Scratch {
    cap_frames: usize,
    cap_t3: usize,
    w_deq: GpuBuf,
    x_f16: GpuBuf,
    mel: GpuBuf,
    sub_a: GpuBuf,
    sub_b: GpuBuf,
    sub_flat: GpuBuf,

    enc_h: GpuBuf,
    enc_norm: GpuBuf,
    enc_ff_gate: GpuBuf,
    enc_ff_up: GpuBuf,
    enc_ff_act: GpuBuf,
    enc_q: GpuBuf,
    enc_k: GpuBuf,
    enc_v: GpuBuf,
    enc_attn: GpuBuf,
    enc_pw1: GpuBuf,
    enc_glu: GpuBuf,
    enc_dw: GpuBuf,
    enc_proj: GpuBuf,

    cross_k: Vec<GpuBuf>,
    cross_v: Vec<GpuBuf>,

    dec_ids: GpuBuf,
    dec_x: GpuBuf,
    dec_res: GpuBuf,
    dec_norm: GpuBuf,
    dec_q: GpuBuf,
    dec_k: GpuBuf,
    dec_v: GpuBuf,
    dec_attn: GpuBuf,
    dec_o: GpuBuf,
    dec_gate: GpuBuf,
    dec_up: GpuBuf,
    dec_gu: GpuBuf,
    dec_logits: GpuBuf,
    dec_argmax: GpuBuf,
    kv_k: Vec<GpuBuf>,
    kv_v: Vec<GpuBuf>,
}

impl Scratch {
    fn alloc(enc: &GpuEncoder, dec: &GpuDecoder, cap_frames: usize) -> Result<Self> {
        let f32b = std::mem::size_of::<f32>();
        let t1 = (cap_frames + 1) / 2;
        let t2 = (t1 + 1) / 2;
        let t3 = (t2 + 1) / 2;
        let w_elems = enc.max_weight_elems().max(dec.max_weight_elems());
        let n_dec = dec.layers.len();

        let cross_bytes = enc.cross_heads * t3 * enc.dec_head_dim * f32b;
        let kv_bytes = dec.kv_heads * MAX_LENGTH * dec.head_dim * f32b;

        let cross_k = (0..n_dec).map(|_| GpuBuf::alloc(cross_bytes)).collect::<Result<Vec<_>>>()?;
        let cross_v = (0..n_dec).map(|_| GpuBuf::alloc(cross_bytes)).collect::<Result<Vec<_>>>()?;
        let kv_k = (0..n_dec).map(|_| GpuBuf::alloc(kv_bytes)).collect::<Result<Vec<_>>>()?;
        let kv_v = (0..n_dec).map(|_| GpuBuf::alloc(kv_bytes)).collect::<Result<Vec<_>>>()?;

        let x_f16_elems = (t3 * enc.d_ff.max(4096)).max(MAX_PREFILL * dec.d_ff.max(dec.d_dec));
        Ok(Self {
            cap_frames,
            cap_t3: t3,
            w_deq: GpuBuf::alloc(w_elems * 2)?,
            x_f16: GpuBuf::alloc(x_f16_elems * 2)?,
            mel: GpuBuf::alloc(cap_frames * N_MELS * f32b)?,
            sub_a: GpuBuf::alloc(enc.sub_channels * t1 * 64 * f32b)?,
            sub_b: GpuBuf::alloc(enc.sub_channels * t2 * 32 * f32b)?,
            sub_flat: GpuBuf::alloc(t3 * enc.sub_channels * 16 * f32b)?,
            enc_h: GpuBuf::alloc(t3 * enc.d_enc * f32b)?,
            enc_norm: GpuBuf::alloc(t3 * enc.d_enc * f32b)?,
            enc_ff_gate: GpuBuf::alloc(t3 * enc.d_ff * f32b)?,
            enc_ff_up: GpuBuf::alloc(t3 * enc.d_ff * f32b)?,
            enc_ff_act: GpuBuf::alloc(t3 * enc.d_ff * f32b)?,
            enc_q: GpuBuf::alloc(t3 * enc.d_enc * f32b)?,
            enc_k: GpuBuf::alloc(t3 * enc.d_enc * f32b)?,
            enc_v: GpuBuf::alloc(t3 * enc.d_enc * f32b)?,
            enc_attn: GpuBuf::alloc(t3 * enc.d_enc * f32b)?,
            enc_pw1: GpuBuf::alloc(t3 * enc.d_enc * 2 * f32b)?,
            enc_glu: GpuBuf::alloc(t3 * enc.d_enc * f32b)?,
            enc_dw: GpuBuf::alloc(t3 * enc.d_enc * f32b)?,
            enc_proj: GpuBuf::alloc(t3 * enc.d_dec * f32b)?,
            cross_k,
            cross_v,
            dec_ids: GpuBuf::alloc(MAX_PREFILL * std::mem::size_of::<i64>())?,
            dec_x: GpuBuf::alloc(MAX_PREFILL * dec.d_dec * f32b)?,
            dec_res: GpuBuf::alloc(MAX_PREFILL * dec.d_dec * f32b)?,
            dec_norm: GpuBuf::alloc(MAX_PREFILL * dec.d_dec * f32b)?,
            dec_q: GpuBuf::alloc(MAX_PREFILL * dec.q_heads * dec.head_dim * f32b)?,
            dec_k: GpuBuf::alloc(MAX_PREFILL * dec.kv_heads * dec.head_dim * f32b)?,
            dec_v: GpuBuf::alloc(MAX_PREFILL * dec.kv_heads * dec.head_dim * f32b)?,
            dec_attn: GpuBuf::alloc(MAX_PREFILL * dec.q_heads * dec.head_dim * f32b)?,
            dec_o: GpuBuf::alloc(MAX_PREFILL * dec.d_dec * f32b)?,
            dec_gate: GpuBuf::alloc(MAX_PREFILL * dec.d_ff * f32b)?,
            dec_up: GpuBuf::alloc(MAX_PREFILL * dec.d_ff * f32b)?,
            dec_gu: GpuBuf::alloc(MAX_PREFILL * dec.d_ff * f32b)?,
            dec_logits: GpuBuf::alloc(dec.vocab * f32b)?,
            dec_argmax: GpuBuf::alloc(std::mem::size_of::<i32>())?,
            kv_k,
            kv_v,
        })
    }

    fn ensure_frames(&mut self, enc: &GpuEncoder, dec: &GpuDecoder, frames: usize) -> Result<()> {
        if frames <= self.cap_frames {
            return Ok(());
        }
        let next_cap = frames.max(3200);
        *self = Self::alloc(enc, dec, next_cap)?;
        Ok(())
    }
}

/// Warm ROCm/HIP Cohere Transcribe engine holding model weights and scratch buffers in VRAM.
pub struct RocmAsrEngine {
    rt: HipRuntime,
    enc: GpuEncoder,
    dec: GpuDecoder,
    scratch: Scratch,
    mel: MelExtractor,
    tokenizer: Tokenizer,
    profile: bool,
}

impl RocmAsrEngine {
    /// Load `encoder.onnx` and `decoder.onnx` directly to GPU VRAM.
    pub fn load(model_dir: &Path) -> Result<Self> {
        let rt = HipRuntime::new()?;
        let enc_w = load_encoder_weights(model_dir)?;
        let dec_w = load_decoder_weights(model_dir)?;
        ensure!(
            enc_w.cross_k_proj.len() == dec_w.layers.len(),
            "encoder cross_kv layers ({}) != decoder layers ({})",
            enc_w.cross_k_proj.len(),
            dec_w.layers.len()
        );
        let enc = GpuEncoder::upload(&enc_w)?;
        let dec = GpuDecoder::upload(&dec_w)?;
        // Default scratch covers up to 16s without resizing; grows transparently to 30s+.
        let scratch = Scratch::alloc(&enc, &dec, 1600)?;
        let mel = MelExtractor::from_bytes(MEL_FILTERS_BYTES)?;
        let tokenizer = Tokenizer::from_json(TOKENIZER_JSON)?;
        Ok(Self {
            rt,
            enc,
            dec,
            scratch,
            mel,
            tokenizer,
            profile: false,
        })
    }

    /// Enable or disable per-stage timing logs on `stderr`.
    pub fn set_profile(&mut self, enabled: bool) {
        self.profile = enabled;
    }

    /// Transcribe 16 kHz mono audio samples on the ROCm GPU.
    pub fn transcribe(&mut self, samples: &[f32], language: Option<&str>) -> Result<String> {
        let chunks = split_audio(samples);
        let mut parts = Vec::with_capacity(chunks.len());
        let mut active_lang = language.map(str::to_owned);

        for chunk in chunks {
            let res = guarded_chunk(
                &mut |audio, lang| self.transcribe_chunk(audio, lang),
                chunk,
                active_lang.as_deref(),
                0,
            )?;
            if active_lang.is_none() {
                active_lang = res.language;
            }
            if !res.text.is_empty() {
                parts.push(res.text);
            }
        }

        let sep = if matches!(active_lang.as_deref(), Some(l) if l.starts_with("zh") || l.starts_with("ja"))
        {
            ""
        } else {
            " "
        };
        Ok(parts.join(sep).replace('\n', " ").trim().to_owned())
    }

    fn build_prompt(&self, language: Option<&str>) -> Result<Vec<i64>> {
        let mut prompt = vec![
            DECODER_START,
            self.tokenizer.id("<|startofcontext|>")?,
            self.tokenizer.id("<|startoftranscript|>")?,
            self.tokenizer.id("<|pnc|>")?,
            self.tokenizer.id("<|verbatim|>")?,
        ];
        if let Some(lang) = language.map(str::trim).filter(|s| !s.is_empty() && *s != "auto") {
            prompt.push(self.tokenizer.id(&format!("<|{lang}|>"))?);
        }
        Ok(prompt)
    }

    fn transcribe_chunk(&mut self, audio: &[f32], language: Option<&str>) -> Result<ChunkResult> {
        let t0 = std::time::Instant::now();
        let (mel_data, frames) = self.mel.log_mel(audio)?;
        let t_mel = t0.elapsed();
        if frames == 0 {
            return Ok(ChunkResult {
                text: String::new(),
                language: None,
                capped: false,
                looped: false,
            });
        }
        let t_enc_start = std::time::Instant::now();
        let enc_len = self.run_encoder(&mel_data, frames)?;
        if self.profile {
            self.rt.sync()?;
        }
        let t_enc = t_enc_start.elapsed();

        let prompt = self.build_prompt(language)?;
        let prompt_len = prompt.len();
        ensure!(prompt_len <= MAX_PREFILL, "prompt length {prompt_len} exceeds MAX_PREFILL");

        let mut ids = prompt;
        let mut past = 0usize;
        let mut out_ids: Vec<i64> = Vec::new();
        let mut looped = false;
        let t_dec_start = std::time::Instant::now();

        while prompt_len + out_ids.len() < MAX_LENGTH {
            let seq_len = ids.len();
            let best = self.run_decoder_step(&ids, past, enc_len)?;
            past += seq_len;

            if best == EOS {
                break;
            }
            out_ids.push(best);
            if out_ids.len() % 8 == 0 && trim_tail(&mut out_ids, STOP_BAR) {
                looped = true;
                break;
            }
            ids = vec![best];
        }
        let t_dec = t_dec_start.elapsed();
        if self.profile {
            eprintln!(
                "cohere-asr profile: frames={frames} enc_len={enc_len} out_tok={} mel={:.1}ms enc={:.1}ms dec={:.1}ms total={:.1}ms",
                out_ids.len(),
                t_mel.as_secs_f64() * 1e3,
                t_enc.as_secs_f64() * 1e3,
                t_dec.as_secs_f64() * 1e3,
                t0.elapsed().as_secs_f64() * 1e3
            );
        }

        let capped = !looped && prompt_len + out_ids.len() >= MAX_LENGTH;
        if capped {
            trim_tail(&mut out_ids, TRIM_BAR);
        }

        let (heard, text_ids) = if language.is_some_and(|l| !l.is_empty() && l != "auto") {
            (None, out_ids.as_slice())
        } else {
            self.tokenizer.extract_language(&out_ids)
        };
        let text = self.tokenizer.decode(text_ids).trim().to_owned();
        Ok(ChunkResult {
            text,
            language: language
                .filter(|l| !l.is_empty() && *l != "auto")
                .map(str::to_owned)
                .or(heard),
            capped,
            looped,
        })
    }

    fn run_encoder(&mut self, mel_data: &[f32], frames: usize) -> Result<usize> {
        self.scratch.ensure_frames(&self.enc, &self.dec, frames)?;
        self.scratch.mel.write_slice(mel_data)?;

        let c_sub = self.enc.sub_channels;
        let t1 = (frames + 1) / 2;
        let t2 = (t1 + 1) / 2;
        let t3 = (t2 + 1) / 2;
        ensure!(t3 <= self.scratch.cap_t3, "subsampler t3 overflow");
        ensure!(
            (t3 + 8) * std::mem::size_of::<f32>() <= 48 * 1024,
            "encoder sequence length {t3} exceeds shared memory limit"
        );

        let rt = &self.rt;
        let enc = &self.enc;
        let s = &self.scratch;

        // Subsampler layer 0: Conv2d(1 -> C, 3x3, s=2, p=1) + bias + SiLU -> sub_a [C, t1, 64]
        {
            let mut in_p = s.mel.as_ptr::<f32>();
            let mut w_p = enc.sub_conv0.weight.as_ptr::<f32>();
            let mut b_p = enc.sub_conv0.bias.as_ptr::<f32>();
            let mut o_p = s.sub_a.as_mut_ptr::<f32>();
            let mut c_arg = c_sub as c_int;
            let mut hi = frames as c_int;
            let mut wi = N_MELS as c_int;
            let mut ho = t1 as c_int;
            let mut wo = 64 as c_int;
            let grid = ((c_sub * t1 * 64) as u32).div_ceil(256);
            let mut params: [*mut c_void; 9] = [
                (&mut in_p as *mut _) as *mut c_void,
                (&mut w_p as *mut _) as *mut c_void,
                (&mut b_p as *mut _) as *mut c_void,
                (&mut o_p as *mut _) as *mut c_void,
                (&mut c_arg as *mut _) as *mut c_void,
                (&mut hi as *mut _) as *mut c_void,
                (&mut wi as *mut _) as *mut c_void,
                (&mut ho as *mut _) as *mut c_void,
                (&mut wo as *mut _) as *mut c_void,
            ];
            rt.launch(
                rt.k.conv2d_s2_p1_silu_f32,
                (grid, 1, 1),
                (256, 1, 1),
                0,
                &mut params,
                "conv2d_s2_p1_silu_f32",
            )?;
        }
        // Layer 2: DW Conv2d(C, 3x3, s=2, p=1) + bias -> sub_b [C, t2, 32]
        {
            let mut in_p = s.sub_a.as_ptr::<f32>();
            let mut w_p = enc.sub_conv2.weight.as_ptr::<f32>();
            let mut b_p = enc.sub_conv2.bias.as_ptr::<f32>();
            let mut o_p = s.sub_b.as_mut_ptr::<f32>();
            let mut c_arg = c_sub as c_int;
            let mut hi = t1 as c_int;
            let mut wi = 64 as c_int;
            let mut ho = t2 as c_int;
            let mut wo = 32 as c_int;
            let grid = ((c_sub * t2 * 32) as u32).div_ceil(256);
            let mut params: [*mut c_void; 9] = [
                (&mut in_p as *mut _) as *mut c_void,
                (&mut w_p as *mut _) as *mut c_void,
                (&mut b_p as *mut _) as *mut c_void,
                (&mut o_p as *mut _) as *mut c_void,
                (&mut c_arg as *mut _) as *mut c_void,
                (&mut hi as *mut _) as *mut c_void,
                (&mut wi as *mut _) as *mut c_void,
                (&mut ho as *mut _) as *mut c_void,
                (&mut wo as *mut _) as *mut c_void,
            ];
            rt.launch(
                rt.k.dw_conv2d_s2_p1_f32,
                (grid, 1, 1),
                (256, 1, 1),
                0,
                &mut params,
                "dw_conv2d_s2_p1_f32(l2)",
            )?;
        }
        // Layer 3: PW Conv2d(C -> C, 1x1) + bias + SiLU -> sub_a [C, t2, 32]
        rt.pw_conv2d_1x1_silu(&s.sub_b, &enc.sub_conv3, &s.sub_a, c_sub, c_sub, t2 * 32)?;
        // Layer 5: DW Conv2d(C, 3x3, s=2, p=1) + bias -> sub_b [C, t3, 16]
        {
            let mut in_p = s.sub_a.as_ptr::<f32>();
            let mut w_p = enc.sub_conv5.weight.as_ptr::<f32>();
            let mut b_p = enc.sub_conv5.bias.as_ptr::<f32>();
            let mut o_p = s.sub_b.as_mut_ptr::<f32>();
            let mut c_arg = c_sub as c_int;
            let mut hi = t2 as c_int;
            let mut wi = 32 as c_int;
            let mut ho = t3 as c_int;
            let mut wo = 16 as c_int;
            let grid = ((c_sub * t3 * 16) as u32).div_ceil(256);
            let mut params: [*mut c_void; 9] = [
                (&mut in_p as *mut _) as *mut c_void,
                (&mut w_p as *mut _) as *mut c_void,
                (&mut b_p as *mut _) as *mut c_void,
                (&mut o_p as *mut _) as *mut c_void,
                (&mut c_arg as *mut _) as *mut c_void,
                (&mut hi as *mut _) as *mut c_void,
                (&mut wi as *mut _) as *mut c_void,
                (&mut ho as *mut _) as *mut c_void,
                (&mut wo as *mut _) as *mut c_void,
            ];
            rt.launch(
                rt.k.dw_conv2d_s2_p1_f32,
                (grid, 1, 1),
                (256, 1, 1),
                0,
                &mut params,
                "dw_conv2d_s2_p1_f32(l5)",
            )?;
        }
        // Layer 6: PW Conv2d(C -> C, 1x1) + bias + SiLU -> sub_a [C, t3, 16]
        rt.pw_conv2d_1x1_silu(&s.sub_b, &enc.sub_conv6, &s.sub_a, c_sub, c_sub, t3 * 16)?;
        // Transpose [C, t3, 16] -> [t3, C*16]
        {
            let mut src_p = s.sub_a.as_ptr::<f32>();
            let mut dst_p = s.sub_flat.as_mut_ptr::<f32>();
            let mut c_arg = c_sub as c_int;
            let mut t_arg = t3 as c_int;
            let mut f_arg = 16 as c_int;
            let grid = ((c_sub * t3 * 16) as u32).div_ceil(256);
            let mut params: [*mut c_void; 5] = [
                (&mut src_p as *mut _) as *mut c_void,
                (&mut dst_p as *mut _) as *mut c_void,
                (&mut c_arg as *mut _) as *mut c_void,
                (&mut t_arg as *mut _) as *mut c_void,
                (&mut f_arg as *mut _) as *mut c_void,
            ];
            rt.launch(
                rt.k.transpose_subsampler_f32,
                (grid, 1, 1),
                (256, 1, 1),
                0,
                &mut params,
                "transpose_subsampler_f32",
            )?;
        }

        // Linear projection -> enc_h [t3, d_enc]
        rt.linear_q4(
            &s.sub_flat,
            &enc.sub_linear,
            Some(&enc.sub_linear_bias),
            &s.enc_h,
            &s.w_deq,
            &s.x_f16,
            t3,
        )?;

        let t_sub = if self.profile {
            rt.sync()?;
            Some(std::time::Instant::now())
        } else {
            None
        };
        let t_sub_ms = t_sub.map(|_| 0.0f64);
        let _ = t_sub_ms;

        let d_enc = enc.d_enc;
        let d_ff = enc.d_ff;
        let h_enc = enc.enc_heads;
        let hd_enc = enc.enc_head_dim;
        let eps = enc.rms_eps;
        let td = t3 * d_enc;
        let t_ff = t3 * d_ff;

        for layer in &enc.layers {
            // 1. FF1 (residual scale 0.5)
            rt.rms_norm(&s.enc_h, &layer.norm_ff1, &s.enc_norm, t3, d_enc, eps)?;
            rt.linear_q4(
                &s.enc_norm,
                &layer.ff1_gate,
                Some(&layer.ff1_gate_bias),
                &s.enc_ff_gate,
                &s.w_deq,
                &s.x_f16,
                t3,
            )?;
            rt.linear_q4(
                &s.enc_norm,
                &layer.ff1_up,
                Some(&layer.ff1_up_bias),
                &s.enc_ff_up,
                &s.w_deq,
                &s.x_f16,
                t3,
            )?;
            rt.swiglu(&s.enc_ff_gate, &s.enc_ff_up, &s.enc_ff_act, t_ff)?;
            rt.linear_q4(
                &s.enc_ff_act,
                &layer.ff1_down,
                Some(&layer.ff1_down_bias),
                &s.enc_norm,
                &s.w_deq,
                &s.x_f16,
                t3,
            )?;
            rt.add_scaled(&s.enc_h, &s.enc_norm, 0.5, td)?;

            // 2. Self-Attention with QK-norm + half-split RoPE
            rt.rms_norm(&s.enc_h, &layer.norm_self_att, &s.enc_norm, t3, d_enc, eps)?;
            rt.linear_q4(&s.enc_norm, &layer.q_proj, None, &s.enc_q, &s.w_deq, &s.x_f16, t3)?;
            rt.linear_q4(&s.enc_norm, &layer.k_proj, None, &s.enc_k, &s.w_deq, &s.x_f16, t3)?;
            rt.linear_q4(&s.enc_norm, &layer.v_proj, None, &s.enc_v, &s.w_deq, &s.x_f16, t3)?;
            rt.rms_norm(&s.enc_q, &layer.q_norm, &s.enc_q, t3 * h_enc, hd_enc, eps)?;
            rt.rms_norm(&s.enc_k, &layer.k_norm, &s.enc_k, t3 * h_enc, hd_enc, eps)?;

            for buf in [&s.enc_q, &s.enc_k] {
                let mut x_p = buf.as_mut_ptr::<f32>();
                let mut inv_p = enc.inv_freq.as_ptr::<f32>();
                let mut t_arg = t3 as c_int;
                let mut h_arg = h_enc as c_int;
                let mut hd_arg = hd_enc as c_int;
                let grid = ((t3 * h_enc * (hd_enc / 2)) as u32).div_ceil(256);
                let mut params: [*mut c_void; 5] = [
                    (&mut x_p as *mut _) as *mut c_void,
                    (&mut inv_p as *mut _) as *mut c_void,
                    (&mut t_arg as *mut _) as *mut c_void,
                    (&mut h_arg as *mut _) as *mut c_void,
                    (&mut hd_arg as *mut _) as *mut c_void,
                ];
                rt.launch(
                    rt.k.rope_enc_f32,
                    (grid, 1, 1),
                    (256, 1, 1),
                    0,
                    &mut params,
                    "rope_enc_f32",
                )?;
            }

            {
                let mut q_p = s.enc_q.as_ptr::<f32>();
                let mut k_p = s.enc_k.as_ptr::<f32>();
                let mut v_p = s.enc_v.as_ptr::<f32>();
                let mut o_p = s.enc_attn.as_mut_ptr::<f32>();
                let mut t_arg = t3 as c_int;
                let mut h_arg = h_enc as c_int;
                let mut hd_arg = hd_enc as c_int;
                let mut sc_arg = enc.attn_scale;
                let smem = ((t3 + 8) * std::mem::size_of::<f32>()) as u32;
                let mut params: [*mut c_void; 8] = [
                    (&mut q_p as *mut _) as *mut c_void,
                    (&mut k_p as *mut _) as *mut c_void,
                    (&mut v_p as *mut _) as *mut c_void,
                    (&mut o_p as *mut _) as *mut c_void,
                    (&mut t_arg as *mut _) as *mut c_void,
                    (&mut h_arg as *mut _) as *mut c_void,
                    (&mut hd_arg as *mut _) as *mut c_void,
                    (&mut sc_arg as *mut _) as *mut c_void,
                ];
                rt.launch(
                    rt.k.enc_sdpa_f32,
                    (t3 as u32, h_enc as u32, 1),
                    (256, 1, 1),
                    smem,
                    &mut params,
                    "enc_sdpa_f32",
                )?;
            }

            rt.linear_q4(
                &s.enc_attn,
                &layer.o_proj,
                Some(&layer.o_bias),
                &s.enc_norm,
                &s.w_deq,
                &s.x_f16,
                t3,
            )?;
            rt.add_scaled(&s.enc_h, &s.enc_norm, 1.0, td)?;

            // 3. Conformer Conv Module (PW1 -> GLU -> DW1D + SiLU -> PW2)
            rt.rms_norm(&s.enc_h, &layer.norm_conv, &s.enc_norm, t3, d_enc, eps)?;
            rt.linear_q4(
                &s.enc_norm,
                &layer.pw_conv1,
                Some(&layer.pw_conv1_bias),
                &s.enc_pw1,
                &s.w_deq,
                &s.x_f16,
                t3,
            )?;
            {
                let mut in_p = s.enc_pw1.as_ptr::<f32>();
                let mut o_p = s.enc_glu.as_mut_ptr::<f32>();
                let mut t_arg = t3 as c_int;
                let mut d_arg = d_enc as c_int;
                let grid = (td as u32).div_ceil(256);
                let mut params: [*mut c_void; 4] = [
                    (&mut in_p as *mut _) as *mut c_void,
                    (&mut o_p as *mut _) as *mut c_void,
                    (&mut t_arg as *mut _) as *mut c_void,
                    (&mut d_arg as *mut _) as *mut c_void,
                ];
                rt.launch(
                    rt.k.glu_split_f32,
                    (grid, 1, 1),
                    (256, 1, 1),
                    0,
                    &mut params,
                    "glu_split_f32",
                )?;
            }
            {
                let mut in_p = s.enc_glu.as_ptr::<f32>();
                let mut w_p = layer.dw_conv.weight.as_ptr::<f32>();
                let mut b_p = layer.dw_conv.bias.as_ptr::<f32>();
                let mut o_p = s.enc_dw.as_mut_ptr::<f32>();
                let mut t_arg = t3 as c_int;
                let mut d_arg = d_enc as c_int;
                let mut k_arg = enc.conv_kernel as c_int;
                let grid = (td as u32).div_ceil(256);
                let mut params: [*mut c_void; 7] = [
                    (&mut in_p as *mut _) as *mut c_void,
                    (&mut w_p as *mut _) as *mut c_void,
                    (&mut b_p as *mut _) as *mut c_void,
                    (&mut o_p as *mut _) as *mut c_void,
                    (&mut t_arg as *mut _) as *mut c_void,
                    (&mut d_arg as *mut _) as *mut c_void,
                    (&mut k_arg as *mut _) as *mut c_void,
                ];
                rt.launch(
                    rt.k.depthwise_conv1d_silu_f32,
                    (grid, 1, 1),
                    (256, 1, 1),
                    0,
                    &mut params,
                    "depthwise_conv1d_silu_f32",
                )?;
            }
            rt.linear_q4(
                &s.enc_dw,
                &layer.pw_conv2,
                Some(&layer.pw_conv2_bias),
                &s.enc_norm,
                &s.w_deq,
                &s.x_f16,
                t3,
            )?;
            rt.add_scaled(&s.enc_h, &s.enc_norm, 1.0, td)?;

            // 4. FF2 (residual scale 0.5)
            rt.rms_norm(&s.enc_h, &layer.norm_ff2, &s.enc_norm, t3, d_enc, eps)?;
            rt.linear_q4(
                &s.enc_norm,
                &layer.ff2_gate,
                Some(&layer.ff2_gate_bias),
                &s.enc_ff_gate,
                &s.w_deq,
                &s.x_f16,
                t3,
            )?;
            rt.linear_q4(
                &s.enc_norm,
                &layer.ff2_up,
                Some(&layer.ff2_up_bias),
                &s.enc_ff_up,
                &s.w_deq,
                &s.x_f16,
                t3,
            )?;
            rt.swiglu(&s.enc_ff_gate, &s.enc_ff_up, &s.enc_ff_act, t_ff)?;
            rt.linear_q4(
                &s.enc_ff_act,
                &layer.ff2_down,
                Some(&layer.ff2_down_bias),
                &s.enc_norm,
                &s.w_deq,
                &s.x_f16,
                t3,
            )?;
            rt.add_scaled(&s.enc_h, &s.enc_norm, 0.5, td)?;
        }

        if let Some(ts) = t_sub {
            rt.sync()?;
            eprintln!(
                "cohere-asr profile: conformer={:.1}ms ({} layers)",
                ts.elapsed().as_secs_f64() * 1e3,
                enc.layers.len()
            );
        }

        // Final encoder norm + linear projection to decoder dim
        rt.rms_norm(&s.enc_h, &enc.out_norm, &s.enc_norm, t3, d_enc, eps)?;
        rt.linear_q4(
            &s.enc_norm,
            &enc.proj_linear,
            enc.proj_linear_bias.as_ref(),
            &s.enc_proj,
            &s.w_deq,
            &s.x_f16,
            t3,
        )?;

        // Project cross-attention K/V for every decoder layer, leaving them resident in VRAM.
        let ch = enc.cross_heads;
        let chd = enc.dec_head_dim;
        let cross_grid = ((t3 * ch * chd) as u32).div_ceil(256);
        for d in 0..enc.cross_k_proj.len() {
            rt.linear_q4(
                &s.enc_proj,
                &enc.cross_k_proj[d],
                None,
                &s.enc_q, // reuse buffer [t3, d_dec]
                &s.w_deq,
                &s.x_f16,
                t3,
            )?;
            rt.rms_norm(&s.enc_q, &enc.cross_k_norm[d], &s.enc_q, t3 * ch, chd, eps)?;
            {
                let mut src_p = s.enc_q.as_ptr::<f32>();
                let mut dst_p = s.cross_k[d].as_mut_ptr::<f32>();
                let mut t_arg = t3 as c_int;
                let mut h_arg = ch as c_int;
                let mut hd_arg = chd as c_int;
                let mut params: [*mut c_void; 5] = [
                    (&mut src_p as *mut _) as *mut c_void,
                    (&mut dst_p as *mut _) as *mut c_void,
                    (&mut t_arg as *mut _) as *mut c_void,
                    (&mut h_arg as *mut _) as *mut c_void,
                    (&mut hd_arg as *mut _) as *mut c_void,
                ];
                rt.launch(
                    rt.k.transpose_cross_kv_f32,
                    (cross_grid, 1, 1),
                    (256, 1, 1),
                    0,
                    &mut params,
                    "transpose_cross_kv_f32(k)",
                )?;
            }

            rt.linear_q4(
                &s.enc_proj,
                &enc.cross_v_proj[d],
                None,
                &s.enc_k, // reuse buffer [t3, d_dec]
                &s.w_deq,
                &s.x_f16,
                t3,
            )?;
            {
                let mut src_p = s.enc_k.as_ptr::<f32>();
                let mut dst_p = s.cross_v[d].as_mut_ptr::<f32>();
                let mut t_arg = t3 as c_int;
                let mut h_arg = ch as c_int;
                let mut hd_arg = chd as c_int;
                let mut params: [*mut c_void; 5] = [
                    (&mut src_p as *mut _) as *mut c_void,
                    (&mut dst_p as *mut _) as *mut c_void,
                    (&mut t_arg as *mut _) as *mut c_void,
                    (&mut h_arg as *mut _) as *mut c_void,
                    (&mut hd_arg as *mut _) as *mut c_void,
                ];
                rt.launch(
                    rt.k.transpose_cross_kv_f32,
                    (cross_grid, 1, 1),
                    (256, 1, 1),
                    0,
                    &mut params,
                    "transpose_cross_kv_f32(v)",
                )?;
            }
        }

        Ok(t3)
    }

    fn run_decoder_step(&mut self, ids: &[i64], past: usize, enc_len: usize) -> Result<i64> {
        let seq_len = ids.len();
        let d_dec = self.dec.d_dec;
        let d_ff = self.dec.d_ff;
        let qh = self.dec.q_heads;
        let kvh = self.dec.kv_heads;
        let ch = self.dec.cross_heads;
        let hd = self.dec.head_dim;
        let eps = self.dec.rms_eps;
        let n_layers = self.dec.layers.len();

        self.scratch.dec_ids.write_slice(ids)?;

        let rt = &self.rt;
        let dec = &self.dec;
        let s = &self.scratch;

        // 1. Token embedding lookup from Q4 table (1-byte-per-block emb_zp).
        {
            let mut ids_p = s.dec_ids.as_ptr::<i64>();
            let mut ep_p = dec.emb_packed.as_ptr::<u8>();
            let mut es_p = dec.emb_scales.as_ptr::<f32>();
            let mut ez_p = dec.emb_zp.as_ptr::<u8>();
            let mut out_p = s.dec_res.as_mut_ptr::<f32>();
            let mut sl = seq_len as c_int;
            let mut dd = d_dec as c_int;
            let mut bs = dec.emb_block_size as c_int;
            let grid = ((seq_len * d_dec) as u32).div_ceil(256);
            let mut params: [*mut c_void; 8] = [
                (&mut ids_p as *mut _) as *mut c_void,
                (&mut ep_p as *mut _) as *mut c_void,
                (&mut es_p as *mut _) as *mut c_void,
                (&mut ez_p as *mut _) as *mut c_void,
                (&mut out_p as *mut _) as *mut c_void,
                (&mut sl as *mut _) as *mut c_void,
                (&mut dd as *mut _) as *mut c_void,
                (&mut bs as *mut _) as *mut c_void,
            ];
            rt.launch(
                rt.k.embed_q4_f32,
                (grid, 1, 1),
                (256, 1, 1),
                0,
                &mut params,
                "embed_q4_f32",
            )?;
        }

        // Layer 0 starts with ln1(embeds), residual = embeds.
        // Layers 1..N start with skip_rms_norm(prev_down, prev_res, ln1) -> (norm, new_res).
        let self_smem = ((past + seq_len + 8) * std::mem::size_of::<f32>()) as u32;
        let cross_smem = ((enc_len + 8) * std::mem::size_of::<f32>()) as u32;
        let rope_elems = (seq_len * qh * (hd / 2)).max(seq_len * kvh * (hd / 2)) as u32;
        let rope_grid = rope_elems.div_ceil(256);

        for (l_idx, layer) in dec.layers.iter().enumerate() {
            if l_idx == 0 {
                rt.rms_norm(&s.dec_res, &layer.ln1, &s.dec_norm, seq_len, d_dec, eps)?;
            } else {
                rt.skip_rms_norm(
                    &s.dec_x,
                    &s.dec_res,
                    &layer.ln1,
                    &s.dec_norm,
                    &s.dec_res,
                    seq_len,
                    d_dec,
                    eps,
                )?;
            }

            // Self-attention Q, K, V + QK-norm
            rt.linear_q4(&s.dec_norm, &layer.q, None, &s.dec_q, &s.w_deq, &s.x_f16, seq_len)?;
            rt.linear_q4(&s.dec_norm, &layer.k, None, &s.dec_k, &s.w_deq, &s.x_f16, seq_len)?;
            rt.linear_q4(&s.dec_norm, &layer.v, None, &s.dec_v, &s.w_deq, &s.x_f16, seq_len)?;
            rt.rms_norm(&s.dec_q, &layer.qn, &s.dec_q, seq_len * qh, hd, eps)?;
            rt.rms_norm(&s.dec_k, &layer.kn, &s.dec_k, seq_len * kvh, hd, eps)?;

            // Half-split RoPE + write K/V into resident cache
            {
                let mut q_p = s.dec_q.as_mut_ptr::<f32>();
                let mut k_p = s.dec_k.as_ptr::<f32>();
                let mut v_p = s.dec_v.as_ptr::<f32>();
                let mut cos_p = dec.cos_cache.as_ptr::<f32>();
                let mut sin_p = dec.sin_cache.as_ptr::<f32>();
                let mut kc_p = s.kv_k[l_idx].as_mut_ptr::<f32>();
                let mut vc_p = s.kv_v[l_idx].as_mut_ptr::<f32>();
                let mut sl = seq_len as c_int;
                let mut pa = past as c_int;
                let mut ml = MAX_LENGTH as c_int;
                let mut qh_a = qh as c_int;
                let mut kvh_a = kvh as c_int;
                let mut hd_a = hd as c_int;
                let mut params: [*mut c_void; 13] = [
                    (&mut q_p as *mut _) as *mut c_void,
                    (&mut k_p as *mut _) as *mut c_void,
                    (&mut v_p as *mut _) as *mut c_void,
                    (&mut cos_p as *mut _) as *mut c_void,
                    (&mut sin_p as *mut _) as *mut c_void,
                    (&mut kc_p as *mut _) as *mut c_void,
                    (&mut vc_p as *mut _) as *mut c_void,
                    (&mut sl as *mut _) as *mut c_void,
                    (&mut pa as *mut _) as *mut c_void,
                    (&mut ml as *mut _) as *mut c_void,
                    (&mut qh_a as *mut _) as *mut c_void,
                    (&mut kvh_a as *mut _) as *mut c_void,
                    (&mut hd_a as *mut _) as *mut c_void,
                ];
                rt.launch(
                    rt.k.rope_dec_and_kv_write_f32,
                    (rope_grid, 1, 1),
                    (256, 1, 1),
                    0,
                    &mut params,
                    "rope_dec_and_kv_write_f32",
                )?;
            }

            // Causal GQA attention
            {
                let mut q_p = s.dec_q.as_ptr::<f32>();
                let mut kc_p = s.kv_k[l_idx].as_ptr::<f32>();
                let mut vc_p = s.kv_v[l_idx].as_ptr::<f32>();
                let mut o_p = s.dec_attn.as_mut_ptr::<f32>();
                let mut sl = seq_len as c_int;
                let mut pa = past as c_int;
                let mut ml = MAX_LENGTH as c_int;
                let mut qh_a = qh as c_int;
                let mut kvh_a = kvh as c_int;
                let mut hd_a = hd as c_int;
                let mut sc_a = dec.self_scale;
                let mut params: [*mut c_void; 11] = [
                    (&mut q_p as *mut _) as *mut c_void,
                    (&mut kc_p as *mut _) as *mut c_void,
                    (&mut vc_p as *mut _) as *mut c_void,
                    (&mut o_p as *mut _) as *mut c_void,
                    (&mut sl as *mut _) as *mut c_void,
                    (&mut pa as *mut _) as *mut c_void,
                    (&mut ml as *mut _) as *mut c_void,
                    (&mut qh_a as *mut _) as *mut c_void,
                    (&mut kvh_a as *mut _) as *mut c_void,
                    (&mut hd_a as *mut _) as *mut c_void,
                    (&mut sc_a as *mut _) as *mut c_void,
                ];
                rt.launch(
                    rt.k.dec_gqa_sdpa_f32,
                    (seq_len as u32, qh as u32, 1),
                    (256, 1, 1),
                    self_smem,
                    &mut params,
                    "dec_gqa_sdpa_f32",
                )?;
            }

            rt.linear_q4(&s.dec_attn, &layer.o, None, &s.dec_o, &s.w_deq, &s.x_f16, seq_len)?;
            rt.skip_rms_norm(
                &s.dec_o,
                &s.dec_res,
                &layer.ln2,
                &s.dec_norm,
                &s.dec_res,
                seq_len,
                d_dec,
                eps,
            )?;

            // Cross-attention
            rt.linear_q4(&s.dec_norm, &layer.cq, None, &s.dec_q, &s.w_deq, &s.x_f16, seq_len)?;
            rt.rms_norm(&s.dec_q, &layer.cqn, &s.dec_q, seq_len * ch, hd, eps)?;
            {
                let mut q_p = s.dec_q.as_ptr::<f32>();
                let mut ck_p = s.cross_k[l_idx].as_ptr::<f32>();
                let mut cv_p = s.cross_v[l_idx].as_ptr::<f32>();
                let mut o_p = s.dec_attn.as_mut_ptr::<f32>();
                let mut sl = seq_len as c_int;
                let mut el = enc_len as c_int;
                let mut qh_a = ch as c_int;
                let mut kvh_a = ch as c_int;
                let mut hd_a = hd as c_int;
                let mut sc_a = dec.cross_scale;
                let mut params: [*mut c_void; 10] = [
                    (&mut q_p as *mut _) as *mut c_void,
                    (&mut ck_p as *mut _) as *mut c_void,
                    (&mut cv_p as *mut _) as *mut c_void,
                    (&mut o_p as *mut _) as *mut c_void,
                    (&mut sl as *mut _) as *mut c_void,
                    (&mut el as *mut _) as *mut c_void,
                    (&mut qh_a as *mut _) as *mut c_void,
                    (&mut kvh_a as *mut _) as *mut c_void,
                    (&mut hd_a as *mut _) as *mut c_void,
                    (&mut sc_a as *mut _) as *mut c_void,
                ];
                rt.launch(
                    rt.k.dec_cross_mha_f32,
                    (seq_len as u32, ch as u32, 1),
                    (256, 1, 1),
                    cross_smem,
                    &mut params,
                    "dec_cross_mha_f32",
                )?;
            }

            rt.linear_q4(&s.dec_attn, &layer.co, None, &s.dec_o, &s.w_deq, &s.x_f16, seq_len)?;
            rt.skip_rms_norm(
                &s.dec_o,
                &s.dec_res,
                &layer.ln3,
                &s.dec_norm,
                &s.dec_res,
                seq_len,
                d_dec,
                eps,
            )?;

            // MLP (SwiGLU)
            rt.linear_q4(&s.dec_norm, &layer.gate, None, &s.dec_gate, &s.w_deq, &s.x_f16, seq_len)?;
            rt.linear_q4(&s.dec_norm, &layer.up, None, &s.dec_up, &s.w_deq, &s.x_f16, seq_len)?;
            rt.swiglu(&s.dec_gate, &s.dec_up, &s.dec_gu, seq_len * d_ff)?;
            rt.linear_q4(&s.dec_gu, &layer.down, None, &s.dec_x, &s.w_deq, &s.x_f16, seq_len)?;
        }

        // Final norm + lm_head on the LAST token position only.
        let last_off = (seq_len - 1) * d_dec * std::mem::size_of::<f32>();
        let x_last = unsafe { (s.dec_x.ptr as *const u8).add(last_off) as *const f32 };
        let r_last = unsafe { (s.dec_res.ptr as *const u8).add(last_off) as *const f32 };
        {
            let mut xp = x_last;
            let mut rp = r_last;
            let mut wp = dec.final_norm.as_ptr::<f32>();
            let mut np = s.dec_norm.as_mut_ptr::<f32>();
            let mut sp = s.dec_o.as_mut_ptr::<f32>();
            let mut rows_a = 1 as c_int;
            let mut dim_a = d_dec as c_int;
            let mut eps_a = eps;
            let mut params: [*mut c_void; 8] = [
                (&mut xp as *mut _) as *mut c_void,
                (&mut rp as *mut _) as *mut c_void,
                (&mut wp as *mut _) as *mut c_void,
                (&mut np as *mut _) as *mut c_void,
                (&mut sp as *mut _) as *mut c_void,
                (&mut rows_a as *mut _) as *mut c_void,
                (&mut dim_a as *mut _) as *mut c_void,
                (&mut eps_a as *mut _) as *mut c_void,
            ];
            rt.launch(
                rt.k.skip_rms_norm_f32,
                (1, 1, 1),
                (256, 1, 1),
                0,
                &mut params,
                "skip_rms_norm_f32(final)",
            )?;
        }

        // lm_head (always M == 1 fused GEMV)
        rt.linear_q4(&s.dec_norm, &dec.lm_head, None, &s.dec_logits, &s.w_deq, &s.x_f16, 1)?;

        // Argmax on GPU -> single i32 D2H readback.
        {
            let mut lp = s.dec_logits.as_ptr::<f32>();
            let mut op = s.dec_argmax.as_mut_ptr::<c_int>();
            let mut n_a = dec.vocab as c_int;
            let mut params: [*mut c_void; 3] = [
                (&mut lp as *mut _) as *mut c_void,
                (&mut op as *mut _) as *mut c_void,
                (&mut n_a as *mut _) as *mut c_void,
            ];
            rt.launch(
                rt.k.argmax_f32,
                (1, 1, 1),
                (256, 1, 1),
                0,
                &mut params,
                "argmax_f32",
            )?;
        }

        rt.sync()?;
        let _ = n_layers;
        let idx = s.dec_argmax.read_scalar_i32()?;
        if idx < 0 || idx as usize >= dec.vocab {
            return Err(anyhow!("decoder produced invalid token id {idx}"));
        }
        Ok(i64::from(idx))
    }
}
