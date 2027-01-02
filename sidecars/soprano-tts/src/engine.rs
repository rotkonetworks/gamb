//! Native ROCm/HIP streaming inference engine for `Soprano-1.1-80M`.

use std::ffi::c_char;
use std::ffi::c_int;
use std::ffi::c_uint;
use std::ffi::c_void;
use std::ffi::CStr;
use std::ffi::CString;
use std::path::Path;
use std::ptr;

use anyhow::bail;
use anyhow::ensure;
use anyhow::Result;

use crate::istft::Istft;
use crate::istft::N_FFT;
use crate::safetensors::SafeTensors;
use crate::tokenizer::split_sentences;
use crate::tokenizer::SopranoTokenizer;
use crate::tokenizer::TOKEN_STOP;

const LM_VOCAB: usize = 8_192;
const LM_DIM: usize = 512;
const LM_FF: usize = 2_304;
const LM_LAYERS: usize = 17;
const LM_Q_HEADS: usize = 4;
const LM_KV_HEADS: usize = 1;
const LM_HEAD_DIM: usize = 128;
const LM_MAX_POS: usize = 1_024;
const LM_EPS: f32 = 1e-6;
const LM_ROPE_THETA: f32 = 10_000.0;
const LM_ATTN_SCALE: f32 = 0.088_388_346; // 1 / sqrt(128)

const VOCOS_DIM: usize = 768;
const VOCOS_FF: usize = 2_304;
const VOCOS_LAYERS: usize = 8;
const VOCOS_UPSCALE: usize = 4;
const VOCOS_HEAD_OUT: usize = N_FFT + 2; // 2050
const VOCOS_MAX_T: usize = 64;
const VOCOS_MAX_L: usize = VOCOS_UPSCALE * (VOCOS_MAX_T - 1) + 1;

const RECEPTIVE_FIELD: usize = 4;
const TOKEN_SIZE: usize = 2_048;
const MAX_NEW_TOKENS: usize = 512;
const MAX_PREFILL: usize = 512;

const HIP_SUCCESS: c_int = 0;
const HIP_MEMCPY_HOST_TO_DEVICE: c_int = 1;
const HIP_MEMCPY_DEVICE_TO_HOST: c_int = 2;
const HIPBLAS_STATUS_SUCCESS: c_int = 0;
const HIPBLAS_OP_N: c_int = 111;
const HIPBLAS_OP_T: c_int = 112;

const HSACO_BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/soprano_rocm.hsaco"));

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

/// Returns true if a ROCm GPU is visible.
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
        hip_check(unsafe { hipMalloc(&mut ptr, alloc_bytes) }, "hipMalloc")?;
        Ok(Self {
            ptr,
            bytes: alloc_bytes,
        })
    }

    fn upload_bytes(bytes: &[u8]) -> Result<Self> {
        let buf = Self::alloc(bytes.len())?;
        if !bytes.is_empty() {
            hip_check(
                unsafe {
                    hipMemcpy(
                        buf.ptr,
                        bytes.as_ptr() as *const c_void,
                        bytes.len(),
                        HIP_MEMCPY_HOST_TO_DEVICE,
                    )
                },
                "hipMemcpy H2D",
            )?;
        }
        Ok(buf)
    }

    fn write_slice<T: Copy>(&mut self, slice: &[T]) -> Result<()> {
        let bytes = std::mem::size_of_val(slice);
        ensure!(bytes <= self.bytes, "GpuBuf overflow ({bytes} > {})", self.bytes);
        if bytes > 0 {
            hip_check(
                unsafe {
                    hipMemcpy(
                        self.ptr,
                        slice.as_ptr() as *const c_void,
                        bytes,
                        HIP_MEMCPY_HOST_TO_DEVICE,
                    )
                },
                "hipMemcpy H2D write",
            )?;
        }
        Ok(())
    }

    fn read_f32(&self, dst: &mut [f32]) -> Result<()> {
        let bytes = std::mem::size_of_val(dst);
        ensure!(bytes <= self.bytes, "GpuBuf read overflow ({bytes} > {})", self.bytes);
        if bytes > 0 {
            hip_check(
                unsafe {
                    hipMemcpy(
                        dst.as_mut_ptr() as *mut c_void,
                        self.ptr,
                        bytes,
                        HIP_MEMCPY_DEVICE_TO_HOST,
                    )
                },
                "hipMemcpy D2H f32",
            )?;
        }
        Ok(())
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
    embed_bf16_f32: HipFunction,
    bf16_to_f32_kernel: HipFunction,
    bf16_gemv_f32: HipFunction,
    rms_norm_bf16w_f32: HipFunction,
    add_inplace_f32: HipFunction,
    swiglu_f32: HipFunction,
    rope_mqa_kv_write_f32: HipFunction,
    mqa_sdpa_f32: HipFunction,
    linear_upsample_f32: HipFunction,
    layer_norm_f32: HipFunction,
    dw_conv1d_k3_f32: HipFunction,
    gelu_inplace_f32: HipFunction,
    add_bias_f32: HipFunction,
    add_gamma_residual_f32: HipFunction,
}

fn load_fn(module: HipModule, name: &str) -> Result<HipFunction> {
    let cname = CString::new(name)?;
    let mut f: HipFunction = ptr::null_mut();
    hip_check(
        unsafe { hipModuleGetFunction(&mut f, module, cname.as_ptr()) },
        &format!("hipModuleGetFunction({name})"),
    )?;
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
            bail!("no ROCm GPU device available for soprano-tts");
        }
        let mut stream: HipStream = ptr::null_mut();
        hip_check(unsafe { hipStreamCreate(&mut stream) }, "hipStreamCreate")?;
        let mut blas: HipBlasHandle = ptr::null_mut();
        hipblas_check(unsafe { hipblasCreate(&mut blas) }, "hipblasCreate")?;
        hipblas_check(unsafe { hipblasSetStream(blas, stream) }, "hipblasSetStream")?;
        let mut module: HipModule = ptr::null_mut();
        hip_check(
            unsafe { hipModuleLoadData(&mut module, HSACO_BYTES.as_ptr() as *const c_void) },
            "hipModuleLoadData(soprano_rocm.hsaco)",
        )?;
        let k = Kernels {
            embed_bf16_f32: load_fn(module, "embed_bf16_f32")?,
            bf16_to_f32_kernel: load_fn(module, "bf16_to_f32_kernel")?,
            bf16_gemv_f32: load_fn(module, "bf16_gemv_f32")?,
            rms_norm_bf16w_f32: load_fn(module, "rms_norm_bf16w_f32")?,
            add_inplace_f32: load_fn(module, "add_inplace_f32")?,
            swiglu_f32: load_fn(module, "swiglu_f32")?,
            rope_mqa_kv_write_f32: load_fn(module, "rope_mqa_kv_write_f32")?,
            mqa_sdpa_f32: load_fn(module, "mqa_sdpa_f32")?,
            linear_upsample_f32: load_fn(module, "linear_upsample_f32")?,
            layer_norm_f32: load_fn(module, "layer_norm_f32")?,
            dw_conv1d_k3_f32: load_fn(module, "dw_conv1d_k3_f32")?,
            gelu_inplace_f32: load_fn(module, "gelu_inplace_f32")?,
            add_bias_f32: load_fn(module, "add_bias_f32")?,
            add_gamma_residual_f32: load_fn(module, "add_gamma_residual_f32")?,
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
        hip_check(
            unsafe {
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
            },
            label,
        )
    }

    fn sync(&self) -> Result<()> {
        hip_check(unsafe { hipStreamSynchronize(self.stream) }, "hipStreamSynchronize")
    }

    fn linear_bf16(
        &self,
        x: &GpuBuf,
        w: &GpuBuf,
        y: &GpuBuf,
        w_f32: &GpuBuf,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        if m == 1 {
            let mut xp = x.as_ptr::<f32>();
            let mut wp = w.as_ptr::<u16>();
            let mut yp = y.as_mut_ptr::<f32>();
            let mut n_a = n as c_int;
            let mut k_a = k as c_int;
            let grid = (n as u32).div_ceil(4);
            let mut params: [*mut c_void; 5] = [
                (&mut xp as *mut _) as *mut c_void,
                (&mut wp as *mut _) as *mut c_void,
                (&mut yp as *mut _) as *mut c_void,
                (&mut n_a as *mut _) as *mut c_void,
                (&mut k_a as *mut _) as *mut c_void,
            ];
            return self.launch(
                self.k.bf16_gemv_f32,
                (grid, 1, 1),
                (128, 1, 1),
                0,
                &mut params,
                "bf16_gemv_f32",
            );
        }

        let elems = n * k;
        {
            let mut sp = w.as_ptr::<u16>();
            let mut dp = w_f32.as_mut_ptr::<f32>();
            let mut n_a = elems as c_int;
            let grid = (elems as u32).div_ceil(256);
            let mut params: [*mut c_void; 3] = [
                (&mut sp as *mut _) as *mut c_void,
                (&mut dp as *mut _) as *mut c_void,
                (&mut n_a as *mut _) as *mut c_void,
            ];
            self.launch(
                self.k.bf16_to_f32_kernel,
                (grid, 1, 1),
                (256, 1, 1),
                0,
                &mut params,
                "bf16_to_f32_kernel",
            )?;
        }
        self.sgemm_row_major_nt(x, w_f32, y, m, n, k)
    }

    fn linear_f32(
        &self,
        x: &GpuBuf,
        w: &GpuBuf,
        bias: &GpuBuf,
        y: &GpuBuf,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        self.sgemm_row_major_nt(x, w, y, m, n, k)?;
        let mut yp = y.as_mut_ptr::<f32>();
        let mut bp = bias.as_ptr::<f32>();
        let mut r_a = m as c_int;
        let mut d_a = n as c_int;
        let grid = ((m * n) as u32).div_ceil(256);
        let mut params: [*mut c_void; 4] = [
            (&mut yp as *mut _) as *mut c_void,
            (&mut bp as *mut _) as *mut c_void,
            (&mut r_a as *mut _) as *mut c_void,
            (&mut d_a as *mut _) as *mut c_void,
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

    fn sgemm_row_major_nt(
        &self,
        x: &GpuBuf,
        w: &GpuBuf,
        y: &GpuBuf,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        let alpha = 1.0f32;
        let beta = 0.0f32;
        hipblas_check(
            unsafe {
                hipblasSgemm(
                    self.blas,
                    HIPBLAS_OP_T,
                    HIPBLAS_OP_N,
                    n as c_int,
                    m as c_int,
                    k as c_int,
                    &alpha,
                    w.as_ptr::<f32>(),
                    k as c_int,
                    x.as_ptr::<f32>(),
                    k as c_int,
                    &beta,
                    y.as_mut_ptr::<f32>(),
                    n as c_int,
                )
            },
            "hipblasSgemm",
        )
    }

    fn rms_norm_bf16w(&self, x: &GpuBuf, w: &GpuBuf, out: &GpuBuf, rows: usize, dim: usize) -> Result<()> {
        let mut xp = x.as_ptr::<f32>();
        let mut wp = w.as_ptr::<u16>();
        let mut op = out.as_mut_ptr::<f32>();
        let mut r_a = rows as c_int;
        let mut d_a = dim as c_int;
        let mut eps = LM_EPS;
        let block = if dim <= 128 { 128 } else { 256 };
        let mut params: [*mut c_void; 6] = [
            (&mut xp as *mut _) as *mut c_void,
            (&mut wp as *mut _) as *mut c_void,
            (&mut op as *mut _) as *mut c_void,
            (&mut r_a as *mut _) as *mut c_void,
            (&mut d_a as *mut _) as *mut c_void,
            (&mut eps as *mut _) as *mut c_void,
        ];
        self.launch(
            self.k.rms_norm_bf16w_f32,
            (rows as u32, 1, 1),
            (block, 1, 1),
            0,
            &mut params,
            "rms_norm_bf16w_f32",
        )
    }

    fn layer_norm(&self, x: &GpuBuf, w: &GpuBuf, b: &GpuBuf, out: &GpuBuf, rows: usize, dim: usize) -> Result<()> {
        let mut xp = x.as_ptr::<f32>();
        let mut wp = w.as_ptr::<f32>();
        let mut bp = b.as_ptr::<f32>();
        let mut op = out.as_mut_ptr::<f32>();
        let mut r_a = rows as c_int;
        let mut d_a = dim as c_int;
        let mut eps = LM_EPS;
        let mut params: [*mut c_void; 7] = [
            (&mut xp as *mut _) as *mut c_void,
            (&mut wp as *mut _) as *mut c_void,
            (&mut bp as *mut _) as *mut c_void,
            (&mut op as *mut _) as *mut c_void,
            (&mut r_a as *mut _) as *mut c_void,
            (&mut d_a as *mut _) as *mut c_void,
            (&mut eps as *mut _) as *mut c_void,
        ];
        self.launch(
            self.k.layer_norm_f32,
            (rows as u32, 1, 1),
            (256, 1, 1),
            0,
            &mut params,
            "layer_norm_f32",
        )
    }

    fn add_inplace(&self, dst: &GpuBuf, src: &GpuBuf, n: usize) -> Result<()> {
        let mut dp = dst.as_mut_ptr::<f32>();
        let mut sp = src.as_ptr::<f32>();
        let mut n_a = n as c_int;
        let grid = (n as u32).div_ceil(256);
        let mut params: [*mut c_void; 3] = [
            (&mut dp as *mut _) as *mut c_void,
            (&mut sp as *mut _) as *mut c_void,
            (&mut n_a as *mut _) as *mut c_void,
        ];
        self.launch(
            self.k.add_inplace_f32,
            (grid, 1, 1),
            (256, 1, 1),
            0,
            &mut params,
            "add_inplace_f32",
        )
    }

    fn swiglu(&self, gate: &GpuBuf, up: &GpuBuf, out: &GpuBuf, n: usize) -> Result<()> {
        let mut gp = gate.as_ptr::<f32>();
        let mut up_p = up.as_ptr::<f32>();
        let mut op = out.as_mut_ptr::<f32>();
        let mut n_a = n as c_int;
        let grid = (n as u32).div_ceil(256);
        let mut params: [*mut c_void; 4] = [
            (&mut gp as *mut _) as *mut c_void,
            (&mut up_p as *mut _) as *mut c_void,
            (&mut op as *mut _) as *mut c_void,
            (&mut n_a as *mut _) as *mut c_void,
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

struct LmLayer {
    in_norm: GpuBuf,
    q: GpuBuf,
    k: GpuBuf,
    v: GpuBuf,
    o: GpuBuf,
    q_norm: GpuBuf,
    k_norm: GpuBuf,
    post_norm: GpuBuf,
    gate: GpuBuf,
    up: GpuBuf,
    down: GpuBuf,
}

struct ConvNeXtLayer {
    dw_w: GpuBuf,
    dw_b: GpuBuf,
    norm_w: GpuBuf,
    norm_b: GpuBuf,
    pw1_w: GpuBuf,
    pw1_b: GpuBuf,
    pw2_w: GpuBuf,
    pw2_b: GpuBuf,
    gamma: GpuBuf,
}

struct Weights {
    embed: GpuBuf,
    lm_layers: Vec<LmLayer>,
    lm_norm: GpuBuf,
    lm_head: GpuBuf,

    v_embed_w: GpuBuf,
    v_embed_b: GpuBuf,
    v_norm_w: GpuBuf,
    v_norm_b: GpuBuf,
    v_blocks: Vec<ConvNeXtLayer>,
    v_final_w: GpuBuf,
    v_final_b: GpuBuf,
    v_head_w: GpuBuf,
    v_head_b: GpuBuf,
}

impl Weights {
    fn load(st: &SafeTensors) -> Result<Self> {
        let mut lm_layers = Vec::with_capacity(LM_LAYERS);
        for l in 0..LM_LAYERS {
            let p = format!("model.layers.{l}");
            lm_layers.push(LmLayer {
                in_norm: GpuBuf::upload_bytes(st.bf16_bytes(&format!("{p}.input_layernorm.weight"))?)?,
                q: GpuBuf::upload_bytes(st.bf16_bytes(&format!("{p}.self_attn.q_proj.weight"))?)?,
                k: GpuBuf::upload_bytes(st.bf16_bytes(&format!("{p}.self_attn.k_proj.weight"))?)?,
                v: GpuBuf::upload_bytes(st.bf16_bytes(&format!("{p}.self_attn.v_proj.weight"))?)?,
                o: GpuBuf::upload_bytes(st.bf16_bytes(&format!("{p}.self_attn.o_proj.weight"))?)?,
                q_norm: GpuBuf::upload_bytes(st.bf16_bytes(&format!("{p}.self_attn.q_norm.weight"))?)?,
                k_norm: GpuBuf::upload_bytes(st.bf16_bytes(&format!("{p}.self_attn.k_norm.weight"))?)?,
                post_norm: GpuBuf::upload_bytes(st.bf16_bytes(&format!("{p}.post_attention_layernorm.weight"))?)?,
                gate: GpuBuf::upload_bytes(st.bf16_bytes(&format!("{p}.mlp.gate_proj.weight"))?)?,
                up: GpuBuf::upload_bytes(st.bf16_bytes(&format!("{p}.mlp.up_proj.weight"))?)?,
                down: GpuBuf::upload_bytes(st.bf16_bytes(&format!("{p}.mlp.down_proj.weight"))?)?,
            });
        }

        let mut v_blocks = Vec::with_capacity(VOCOS_LAYERS);
        for l in 0..VOCOS_LAYERS {
            let p = format!("decoder.decoder.convnext.{l}");
            v_blocks.push(ConvNeXtLayer {
                dw_w: GpuBuf::upload_bytes(st.f32_bytes(&format!("{p}.dwconv.weight"))?)?,
                dw_b: GpuBuf::upload_bytes(st.f32_bytes(&format!("{p}.dwconv.bias"))?)?,
                norm_w: GpuBuf::upload_bytes(st.f32_bytes(&format!("{p}.norm.weight"))?)?,
                norm_b: GpuBuf::upload_bytes(st.f32_bytes(&format!("{p}.norm.bias"))?)?,
                pw1_w: GpuBuf::upload_bytes(st.f32_bytes(&format!("{p}.pwconv1.weight"))?)?,
                pw1_b: GpuBuf::upload_bytes(st.f32_bytes(&format!("{p}.pwconv1.bias"))?)?,
                pw2_w: GpuBuf::upload_bytes(st.f32_bytes(&format!("{p}.pwconv2.weight"))?)?,
                pw2_b: GpuBuf::upload_bytes(st.f32_bytes(&format!("{p}.pwconv2.bias"))?)?,
                gamma: GpuBuf::upload_bytes(st.f32_bytes(&format!("{p}.gamma"))?)?,
            });
        }

        Ok(Self {
            embed: GpuBuf::upload_bytes(st.bf16_bytes("model.embed_tokens.weight")?)?,
            lm_layers,
            lm_norm: GpuBuf::upload_bytes(st.bf16_bytes("model.norm.weight")?)?,
            lm_head: GpuBuf::upload_bytes(st.bf16_bytes("lm_head.weight")?)?,
            v_embed_w: GpuBuf::upload_bytes(st.f32_bytes("decoder.decoder.embed.weight")?)?,
            v_embed_b: GpuBuf::upload_bytes(st.f32_bytes("decoder.decoder.embed.bias")?)?,
            v_norm_w: GpuBuf::upload_bytes(st.f32_bytes("decoder.decoder.norm.weight")?)?,
            v_norm_b: GpuBuf::upload_bytes(st.f32_bytes("decoder.decoder.norm.bias")?)?,
            v_blocks,
            v_final_w: GpuBuf::upload_bytes(st.f32_bytes("decoder.decoder.final_layer_norm.weight")?)?,
            v_final_b: GpuBuf::upload_bytes(st.f32_bytes("decoder.decoder.final_layer_norm.bias")?)?,
            v_head_w: GpuBuf::upload_bytes(st.f32_bytes("decoder.head.out.weight")?)?,
            v_head_b: GpuBuf::upload_bytes(st.f32_bytes("decoder.head.out.bias")?)?,
        })
    }
}

struct Scratch {
    ids: GpuBuf,
    w_f32: GpuBuf,
    x: GpuBuf,
    norm: GpuBuf,
    q: GpuBuf,
    k: GpuBuf,
    v: GpuBuf,
    attn: GpuBuf,
    gate: GpuBuf,
    up: GpuBuf,
    gu: GpuBuf,
    logits: GpuBuf,
    kv_k: Vec<GpuBuf>,
    kv_v: Vec<GpuBuf>,

    v_in: GpuBuf,
    v_up: GpuBuf,
    v_h: GpuBuf,
    v_tmp: GpuBuf,
    v_pw1: GpuBuf,
    v_pw2: GpuBuf,
    v_head: GpuBuf,
}

impl Scratch {
    fn alloc() -> Result<Self> {
        let f32b = std::mem::size_of::<f32>();
        let kv_bytes = LM_KV_HEADS * LM_MAX_POS * LM_HEAD_DIM * f32b;
        let kv_k = (0..LM_LAYERS).map(|_| GpuBuf::alloc(kv_bytes)).collect::<Result<Vec<_>>>()?;
        let kv_v = (0..LM_LAYERS).map(|_| GpuBuf::alloc(kv_bytes)).collect::<Result<Vec<_>>>()?;

        Ok(Self {
            ids: GpuBuf::alloc(MAX_PREFILL * std::mem::size_of::<i32>())?,
            w_f32: GpuBuf::alloc(LM_VOCAB * LM_DIM * f32b)?,
            x: GpuBuf::alloc(MAX_PREFILL * LM_DIM * f32b)?,
            norm: GpuBuf::alloc(MAX_PREFILL * LM_DIM * f32b)?,
            q: GpuBuf::alloc(MAX_PREFILL * LM_Q_HEADS * LM_HEAD_DIM * f32b)?,
            k: GpuBuf::alloc(MAX_PREFILL * LM_KV_HEADS * LM_HEAD_DIM * f32b)?,
            v: GpuBuf::alloc(MAX_PREFILL * LM_KV_HEADS * LM_HEAD_DIM * f32b)?,
            attn: GpuBuf::alloc(MAX_PREFILL * LM_Q_HEADS * LM_HEAD_DIM * f32b)?,
            gate: GpuBuf::alloc(MAX_PREFILL * LM_FF * f32b)?,
            up: GpuBuf::alloc(MAX_PREFILL * LM_FF * f32b)?,
            gu: GpuBuf::alloc(MAX_PREFILL * LM_FF * f32b)?,
            logits: GpuBuf::alloc(LM_VOCAB * f32b)?,
            kv_k,
            kv_v,
            v_in: GpuBuf::alloc(VOCOS_MAX_T * LM_DIM * f32b)?,
            v_up: GpuBuf::alloc(VOCOS_MAX_L * LM_DIM * f32b)?,
            v_h: GpuBuf::alloc(VOCOS_MAX_L * VOCOS_DIM * f32b)?,
            v_tmp: GpuBuf::alloc(VOCOS_MAX_L * VOCOS_DIM * f32b)?,
            v_pw1: GpuBuf::alloc(VOCOS_MAX_L * VOCOS_FF * f32b)?,
            v_pw2: GpuBuf::alloc(VOCOS_MAX_L * VOCOS_DIM * f32b)?,
            v_head: GpuBuf::alloc(VOCOS_MAX_L * VOCOS_HEAD_OUT * f32b)?,
        })
    }
}

/// Synthesis hyperparameters matching `SopranoTTS.infer_stream`.
#[derive(Clone, Debug)]
pub struct SynthParams {
    pub chunk_size: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub repetition_penalty: f32,
}

impl Default for SynthParams {
    fn default() -> Self {
        Self {
            chunk_size: 1,
            temperature: 0.3,
            top_p: 0.95,
            repetition_penalty: 1.2,
        }
    }
}

/// Warm ROCm/HIP streaming `Soprano-1.1-80M` engine.
pub struct SopranoEngine {
    rt: HipRuntime,
    w: Weights,
    s: Scratch,
    tokenizer: SopranoTokenizer,
    istft: Istft,
    rng_state: u64,
}

impl SopranoEngine {
    /// Load weights, tokenizer, and ISTFT tables from `model_dir` into VRAM.
    pub fn load(model_dir: &Path) -> Result<Self> {
        let rt = HipRuntime::new()?;
        let st = SafeTensors::load(&model_dir.join("model.safetensors"))?;
        let w = Weights::load(&st)?;
        let s = Scratch::alloc()?;
        let tokenizer = SopranoTokenizer::load(&model_dir.join("tokenizer.json"))?;
        let istft = Istft::new();
        Ok(Self {
            rt,
            w,
            s,
            tokenizer,
            istft,
            rng_state: 0x9e37_79b9_7f4a_7c15,
        })
    }

    /// Stream 32 kHz mono `i16` PCM chunks for `text`. Stops immediately if `on_pcm` returns `Ok(false)`.
    pub fn synthesize_stream<F>(
        &mut self,
        text: &str,
        params: &SynthParams,
        mut on_pcm: F,
    ) -> Result<()>
    where
        F: FnMut(&[i16]) -> Result<bool>,
    {
        let sentences = split_sentences(text);
        if sentences.is_empty() {
            return Ok(());
        }
        let chunk_size = params.chunk_size.max(1).min(8);
        let max_buf = 2 * RECEPTIVE_FIELD + chunk_size;

        for sentence in sentences {
            let prompt_ids = self.tokenizer.encode_prompt(&sentence);
            if prompt_ids.is_empty() {
                continue;
            }
            let prompt_len = prompt_ids.len().min(MAX_PREFILL);
            let mut history: Vec<i32> = prompt_ids[..prompt_len].to_vec();
            let mut logits = vec![0.0f32; LM_VOCAB];
            let mut hidden = vec![0.0f32; LM_DIM];

            // Prefill prompt -> sample first token (do NOT push prompt hidden state).
            self.forward_lm(&prompt_ids[..prompt_len], 0, &mut logits, None)?;
            let mut past = prompt_len;
            let mut next_tok = self.sample(&mut logits, &history, params);

            let mut hidden_buf: Vec<Vec<f32>> = Vec::with_capacity(max_buf + 1);
            let mut chunk_counter = chunk_size;

            for _step in 0..MAX_NEW_TOKENS {
                if past >= LM_MAX_POS {
                    break;
                }
                history.push(next_tok);
                self.forward_lm(&[next_tok], past, &mut logits, Some(&mut hidden))?;
                past += 1;

                let finished = next_tok == TOKEN_STOP || _step + 1 == MAX_NEW_TOKENS;
                if !finished {
                    hidden_buf.push(hidden.clone());
                }
                if hidden_buf.len() > max_buf {
                    let drop_n = hidden_buf.len() - max_buf;
                    hidden_buf.drain(0..drop_n);
                }

                if (finished || hidden_buf.len() >= RECEPTIVE_FIELD + chunk_size)
                    && !hidden_buf.is_empty()
                {
                    if finished || chunk_counter == chunk_size {
                        let audio = self.run_vocos(&hidden_buf)?;
                        let slice = if finished {
                            let keep = (RECEPTIVE_FIELD + chunk_counter)
                                .saturating_sub(2)
                                .saturating_mul(TOKEN_SIZE);
                            let start = audio.len().saturating_sub(keep);
                            &audio[start..]
                        } else {
                            let start_off = (RECEPTIVE_FIELD + chunk_size - 1) * TOKEN_SIZE;
                            let end_off = (RECEPTIVE_FIELD - 1) * TOKEN_SIZE;
                            let start = audio.len().saturating_sub(start_off);
                            let end = audio.len().saturating_sub(end_off).max(start);
                            &audio[start..end]
                        };
                        if !slice.is_empty() {
                            let pcm: Vec<i16> = slice
                                .iter()
                                .map(|&v| (v.clamp(-1.0, 1.0) * 32767.0) as i16)
                                .collect();
                            if !on_pcm(&pcm)? {
                                return Ok(());
                            }
                        }
                        chunk_counter = 0;
                    }
                    chunk_counter += 1;
                }

                if finished {
                    break;
                }
                next_tok = self.sample(&mut logits, &history, params);
            }
        }
        Ok(())
    }

    fn forward_lm(
        &mut self,
        ids: &[i32],
        past: usize,
        out_logits: &mut [f32],
        out_hidden: Option<&mut [f32]>,
    ) -> Result<()> {
        let seq_len = ids.len();
        self.s.ids.write_slice(ids)?;

        let rt = &self.rt;
        let w = &self.w;
        let s = &self.s;

        // 1. Embedding lookup
        {
            let mut ip = s.ids.as_ptr::<i32>();
            let mut tp = w.embed.as_ptr::<u16>();
            let mut op = s.x.as_mut_ptr::<f32>();
            let mut sl = seq_len as c_int;
            let mut dm = LM_DIM as c_int;
            let grid = ((seq_len * LM_DIM) as u32).div_ceil(256);
            let mut params: [*mut c_void; 5] = [
                (&mut ip as *mut _) as *mut c_void,
                (&mut tp as *mut _) as *mut c_void,
                (&mut op as *mut _) as *mut c_void,
                (&mut sl as *mut _) as *mut c_void,
                (&mut dm as *mut _) as *mut c_void,
            ];
            rt.launch(
                rt.k.embed_bf16_f32,
                (grid, 1, 1),
                (256, 1, 1),
                0,
                &mut params,
                "embed_bf16_f32",
            )?;
        }

        let sd = seq_len * LM_DIM;
        let sff = seq_len * LM_FF;
        let smem = ((past + seq_len + 8) * std::mem::size_of::<f32>()) as u32;
        let rope_grid = ((seq_len * LM_Q_HEADS * (LM_HEAD_DIM / 2)) as u32).div_ceil(256);

        for (l_idx, layer) in w.lm_layers.iter().enumerate() {
            rt.rms_norm_bf16w(&s.x, &layer.in_norm, &s.norm, seq_len, LM_DIM)?;
            rt.linear_bf16(&s.norm, &layer.q, &s.q, &s.w_f32, seq_len, LM_DIM, LM_DIM)?;
            rt.linear_bf16(&s.norm, &layer.k, &s.k, &s.w_f32, seq_len, LM_HEAD_DIM, LM_DIM)?;
            rt.linear_bf16(&s.norm, &layer.v, &s.v, &s.w_f32, seq_len, LM_HEAD_DIM, LM_DIM)?;
            rt.rms_norm_bf16w(&s.q, &layer.q_norm, &s.q, seq_len * LM_Q_HEADS, LM_HEAD_DIM)?;
            rt.rms_norm_bf16w(&s.k, &layer.k_norm, &s.k, seq_len * LM_KV_HEADS, LM_HEAD_DIM)?;

            {
                let mut qp = s.q.as_mut_ptr::<f32>();
                let mut kp = s.k.as_ptr::<f32>();
                let mut vp = s.v.as_ptr::<f32>();
                let mut kcp = s.kv_k[l_idx].as_mut_ptr::<f32>();
                let mut vcp = s.kv_v[l_idx].as_mut_ptr::<f32>();
                let mut sl = seq_len as c_int;
                let mut pa = past as c_int;
                let mut ml = LM_MAX_POS as c_int;
                let mut qh = LM_Q_HEADS as c_int;
                let mut kvh = LM_KV_HEADS as c_int;
                let mut hd = LM_HEAD_DIM as c_int;
                let mut theta = LM_ROPE_THETA;
                let mut params: [*mut c_void; 12] = [
                    (&mut qp as *mut _) as *mut c_void,
                    (&mut kp as *mut _) as *mut c_void,
                    (&mut vp as *mut _) as *mut c_void,
                    (&mut kcp as *mut _) as *mut c_void,
                    (&mut vcp as *mut _) as *mut c_void,
                    (&mut sl as *mut _) as *mut c_void,
                    (&mut pa as *mut _) as *mut c_void,
                    (&mut ml as *mut _) as *mut c_void,
                    (&mut qh as *mut _) as *mut c_void,
                    (&mut kvh as *mut _) as *mut c_void,
                    (&mut hd as *mut _) as *mut c_void,
                    (&mut theta as *mut _) as *mut c_void,
                ];
                rt.launch(
                    rt.k.rope_mqa_kv_write_f32,
                    (rope_grid, 1, 1),
                    (256, 1, 1),
                    0,
                    &mut params,
                    "rope_mqa_kv_write_f32",
                )?;
            }

            {
                let mut qp = s.q.as_ptr::<f32>();
                let mut kcp = s.kv_k[l_idx].as_ptr::<f32>();
                let mut vcp = s.kv_v[l_idx].as_ptr::<f32>();
                let mut op = s.attn.as_mut_ptr::<f32>();
                let mut sl = seq_len as c_int;
                let mut pa = past as c_int;
                let mut ml = LM_MAX_POS as c_int;
                let mut qh = LM_Q_HEADS as c_int;
                let mut kvh = LM_KV_HEADS as c_int;
                let mut hd = LM_HEAD_DIM as c_int;
                let mut sc = LM_ATTN_SCALE;
                let mut params: [*mut c_void; 11] = [
                    (&mut qp as *mut _) as *mut c_void,
                    (&mut kcp as *mut _) as *mut c_void,
                    (&mut vcp as *mut _) as *mut c_void,
                    (&mut op as *mut _) as *mut c_void,
                    (&mut sl as *mut _) as *mut c_void,
                    (&mut pa as *mut _) as *mut c_void,
                    (&mut ml as *mut _) as *mut c_void,
                    (&mut qh as *mut _) as *mut c_void,
                    (&mut kvh as *mut _) as *mut c_void,
                    (&mut hd as *mut _) as *mut c_void,
                    (&mut sc as *mut _) as *mut c_void,
                ];
                rt.launch(
                    rt.k.mqa_sdpa_f32,
                    (seq_len as u32, LM_Q_HEADS as u32, 1),
                    (256, 1, 1),
                    smem,
                    &mut params,
                    "mqa_sdpa_f32",
                )?;
            }

            rt.linear_bf16(&s.attn, &layer.o, &s.norm, &s.w_f32, seq_len, LM_DIM, LM_DIM)?;
            rt.add_inplace(&s.x, &s.norm, sd)?;

            rt.rms_norm_bf16w(&s.x, &layer.post_norm, &s.norm, seq_len, LM_DIM)?;
            rt.linear_bf16(&s.norm, &layer.gate, &s.gate, &s.w_f32, seq_len, LM_FF, LM_DIM)?;
            rt.linear_bf16(&s.norm, &layer.up, &s.up, &s.w_f32, seq_len, LM_FF, LM_DIM)?;
            rt.swiglu(&s.gate, &s.up, &s.gu, sff)?;
            rt.linear_bf16(&s.gu, &layer.down, &s.norm, &s.w_f32, seq_len, LM_DIM, LM_FF)?;
            rt.add_inplace(&s.x, &s.norm, sd)?;
        }

        // Final norm on LAST token only.
        let last_off = (seq_len - 1) * LM_DIM * std::mem::size_of::<f32>();
        let x_last_ptr = unsafe { (s.x.ptr as *const u8).add(last_off) as *const f32 };
        {
            let mut xp = x_last_ptr;
            let mut wp = w.lm_norm.as_ptr::<u16>();
            let mut op = s.norm.as_mut_ptr::<f32>();
            let mut r_a = 1 as c_int;
            let mut d_a = LM_DIM as c_int;
            let mut eps = LM_EPS;
            let mut params: [*mut c_void; 6] = [
                (&mut xp as *mut _) as *mut c_void,
                (&mut wp as *mut _) as *mut c_void,
                (&mut op as *mut _) as *mut c_void,
                (&mut r_a as *mut _) as *mut c_void,
                (&mut d_a as *mut _) as *mut c_void,
                (&mut eps as *mut _) as *mut c_void,
            ];
            rt.launch(
                rt.k.rms_norm_bf16w_f32,
                (1, 1, 1),
                (256, 1, 1),
                0,
                &mut params,
                "rms_norm_bf16w_f32(final)",
            )?;
        }

        rt.linear_bf16(&s.norm, &w.lm_head, &s.logits, &s.w_f32, 1, LM_VOCAB, LM_DIM)?;
        rt.sync()?;
        if let Some(h) = out_hidden {
            s.norm.read_f32(h)?;
        }
        s.logits.read_f32(out_logits)?;
        Ok(())
    }

    fn run_vocos(&mut self, hidden_buf: &[Vec<f32>]) -> Result<Vec<f32>> {
        let t_len = hidden_buf.len();
        ensure!(t_len <= VOCOS_MAX_T, "vocos window {t_len} exceeds {VOCOS_MAX_T}");
        let l_len = VOCOS_UPSCALE * (t_len.saturating_sub(1)) + 1;

        let mut flat = Vec::with_capacity(t_len * LM_DIM);
        for row in hidden_buf {
            flat.extend_from_slice(row);
        }
        self.s.v_in.write_slice(&flat)?;

        let rt = &self.rt;
        let w = &self.w;
        let s = &self.s;

        // Linear upsample 4x (align_corners=True)
        {
            let mut sp = s.v_in.as_ptr::<f32>();
            let mut dp = s.v_up.as_mut_ptr::<f32>();
            let mut t_a = t_len as c_int;
            let mut l_a = l_len as c_int;
            let mut c_a = LM_DIM as c_int;
            let grid = ((l_len * LM_DIM) as u32).div_ceil(256);
            let mut params: [*mut c_void; 5] = [
                (&mut sp as *mut _) as *mut c_void,
                (&mut dp as *mut _) as *mut c_void,
                (&mut t_a as *mut _) as *mut c_void,
                (&mut l_a as *mut _) as *mut c_void,
                (&mut c_a as *mut _) as *mut c_void,
            ];
            rt.launch(
                rt.k.linear_upsample_f32,
                (grid, 1, 1),
                (256, 1, 1),
                0,
                &mut params,
                "linear_upsample_f32",
            )?;
        }

        // Embed [L, 512] -> [L, 768] + LayerNorm
        rt.linear_f32(&s.v_up, &w.v_embed_w, &w.v_embed_b, &s.v_h, l_len, VOCOS_DIM, LM_DIM)?;
        rt.layer_norm(&s.v_h, &w.v_norm_w, &w.v_norm_b, &s.v_h, l_len, VOCOS_DIM)?;

        let lc = l_len * VOCOS_DIM;
        let lff = l_len * VOCOS_FF;
        let lc_grid = (lc as u32).div_ceil(256);
        let lff_grid = (lff as u32).div_ceil(256);

        for blk in &w.v_blocks {
            // DWConv1d(k=3, pad=1)
            {
                let mut xp = s.v_h.as_ptr::<f32>();
                let mut wp = blk.dw_w.as_ptr::<f32>();
                let mut bp = blk.dw_b.as_ptr::<f32>();
                let mut op = s.v_tmp.as_mut_ptr::<f32>();
                let mut l_a = l_len as c_int;
                let mut c_a = VOCOS_DIM as c_int;
                let mut params: [*mut c_void; 6] = [
                    (&mut xp as *mut _) as *mut c_void,
                    (&mut wp as *mut _) as *mut c_void,
                    (&mut bp as *mut _) as *mut c_void,
                    (&mut op as *mut _) as *mut c_void,
                    (&mut l_a as *mut _) as *mut c_void,
                    (&mut c_a as *mut _) as *mut c_void,
                ];
                rt.launch(
                    rt.k.dw_conv1d_k3_f32,
                    (lc_grid, 1, 1),
                    (256, 1, 1),
                    0,
                    &mut params,
                    "dw_conv1d_k3_f32",
                )?;
            }
            // LayerNorm -> PW1 -> GELU -> PW2 -> res += gamma * out
            rt.layer_norm(&s.v_tmp, &blk.norm_w, &blk.norm_b, &s.v_tmp, l_len, VOCOS_DIM)?;
            rt.linear_f32(&s.v_tmp, &blk.pw1_w, &blk.pw1_b, &s.v_pw1, l_len, VOCOS_FF, VOCOS_DIM)?;
            {
                let mut xp = s.v_pw1.as_mut_ptr::<f32>();
                let mut n_a = lff as c_int;
                let mut params: [*mut c_void; 2] = [
                    (&mut xp as *mut _) as *mut c_void,
                    (&mut n_a as *mut _) as *mut c_void,
                ];
                rt.launch(
                    rt.k.gelu_inplace_f32,
                    (lff_grid, 1, 1),
                    (256, 1, 1),
                    0,
                    &mut params,
                    "gelu_inplace_f32",
                )?;
            }
            rt.linear_f32(&s.v_pw1, &blk.pw2_w, &blk.pw2_b, &s.v_pw2, l_len, VOCOS_DIM, VOCOS_FF)?;
            {
                let mut rp = s.v_h.as_mut_ptr::<f32>();
                let mut xp = s.v_pw2.as_ptr::<f32>();
                let mut gp = blk.gamma.as_ptr::<f32>();
                let mut l_a = l_len as c_int;
                let mut c_a = VOCOS_DIM as c_int;
                let mut params: [*mut c_void; 5] = [
                    (&mut rp as *mut _) as *mut c_void,
                    (&mut xp as *mut _) as *mut c_void,
                    (&mut gp as *mut _) as *mut c_void,
                    (&mut l_a as *mut _) as *mut c_void,
                    (&mut c_a as *mut _) as *mut c_void,
                ];
                rt.launch(
                    rt.k.add_gamma_residual_f32,
                    (lc_grid, 1, 1),
                    (256, 1, 1),
                    0,
                    &mut params,
                    "add_gamma_residual_f32",
                )?;
            }
        }

        rt.layer_norm(&s.v_h, &w.v_final_w, &w.v_final_b, &s.v_h, l_len, VOCOS_DIM)?;
        rt.linear_f32(
            &s.v_h,
            &w.v_head_w,
            &w.v_head_b,
            &s.v_head,
            l_len,
            VOCOS_HEAD_OUT,
            VOCOS_DIM,
        )?;
        rt.sync()?;

        let mut head_host = vec![0.0f32; l_len * VOCOS_HEAD_OUT];
        s.v_head.read_f32(&mut head_host)?;
        Ok(self.istft.synthesize(&head_host, l_len))
    }

    fn sample(&mut self, logits: &mut [f32], history: &[i32], params: &SynthParams) -> i32 {
        // Repetition penalty (matches HF RepetitionPenaltyLogitsProcessor).
        let rep = params.repetition_penalty;
        if (rep - 1.0).abs() > 1e-4 {
            for &tok in history {
                if tok >= 0 && (tok as usize) < logits.len() {
                    let v = &mut logits[tok as usize];
                    if *v < 0.0 {
                        *v *= rep;
                    } else {
                        *v /= rep;
                    }
                }
            }
        }

        if params.temperature <= 1e-3 {
            let mut best_i = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &v) in logits.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best_i = i;
                }
            }
            return best_i as i32;
        }

        let inv_t = 1.0 / params.temperature;
        let mut max_v = f32::NEG_INFINITY;
        for v in logits.iter_mut() {
            *v *= inv_t;
            if *v > max_v {
                max_v = *v;
            }
        }
        let mut pairs: Vec<(usize, f32)> = logits
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| {
                let p = (v - max_v).exp();
                (p > 1e-6).then_some((i, p))
            })
            .collect();
        if pairs.is_empty() {
            return TOKEN_STOP;
        }
        pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
        let sum_all: f32 = pairs.iter().map(|p| p.1).sum();

        let mut kept = Vec::new();
        let mut cum = 0.0f32;
        for (i, p) in pairs {
            let prob = p / sum_all;
            kept.push((i, prob));
            cum += prob;
            if cum >= params.top_p {
                break;
            }
        }
        let norm: f32 = kept.iter().map(|p| p.1).sum();
        let u = self.next_rand_f32() * norm;
        let mut acc = 0.0f32;
        for (i, prob) in &kept {
            acc += *prob;
            if u <= acc {
                return *i as i32;
            }
        }
        kept.last().map_or(TOKEN_STOP, |(i, _)| *i as i32)
    }

    fn next_rand_f32(&mut self) -> f32 {
        let mut x = self.rng_state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng_state = x;
        let r = x.wrapping_mul(0x2545_f491_4f6c_dd1d);
        ((r >> 40) as f32) / ((1u64 << 24) as f32)
    }
}
