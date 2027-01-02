// Native ROCm/HIP kernels for Cohere Transcribe 2B / Nano (zero MIGraphX JIT).
// Targets AMD wave32 (RDNA3/RDNA4) with standard portable HIP intrinsics.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <stdint.h>

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float wave_reduce_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ float wave_reduce_max(float v) {
    v = fmaxf(v, __shfl_xor(v, 16, 32));
    v = fmaxf(v, __shfl_xor(v, 8, 32));
    v = fmaxf(v, __shfl_xor(v, 4, 32));
    v = fmaxf(v, __shfl_xor(v, 2, 32));
    v = fmaxf(v, __shfl_xor(v, 1, 32));
    return v;
}

// ---------------------------------------------------------------------------
// Q4 MatMulNBits dequantization (for hipBLAS GemmEx prefill / encoder GEMMs)
// ---------------------------------------------------------------------------
// q4:     [N, n_blocks, block_size / 2] uint8 (low nibble = even k, high = odd k)
// scales: [N, n_blocks] float32
// zp:     [N, (n_blocks + 1) / 2] uint8 (low nibble = even block, high = odd block)
// out:    [N, K] __half row-major (2D grid: x = pair_in_row / 256, y = row n)
extern "C" __global__ void dequant_nbits_to_f16(
    const uint8_t* __restrict__ q4,
    const float* __restrict__ scales,
    const uint8_t* __restrict__ zp,
    __half2* __restrict__ out2,
    int N,
    int K,
    int log2_half_bs,
    int has_zp
) {
    int n = blockIdx.y;
    int pair = blockIdx.x * blockDim.x + threadIdx.x;
    int half_k = K >> 1;
    if (n >= N || pair >= half_k) return;

    int n_blocks = half_k >> log2_half_bs;
    int b = pair >> log2_half_bs;
    size_t row_off = (size_t)n * half_k;

    uint8_t byte = q4[row_off + pair];
    float s = scales[(size_t)n * n_blocks + b];
    float z = 8.0f;
    if (has_zp) {
        int zp_stride = (n_blocks + 1) >> 1;
        uint8_t zb = zp[(size_t)n * zp_stride + (b >> 1)];
        z = (float)((b & 1) ? (zb >> 4) : (zb & 0x0Fu));
    }

    float v0 = ((float)(byte & 0x0Fu) - z) * s;
    float v1 = ((float)(byte >> 4) - z) * s;
    out2[row_off + pair] = __floats2half2_rn(v0, v1);
}

extern "C" __global__ void f32_to_f16(
    const float* __restrict__ src,
    __half* __restrict__ dst,
    int n
) {
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) << 1;
    if (idx + 1 < n) {
        float2 v = *reinterpret_cast<const float2*>(src + idx);
        *reinterpret_cast<__half2*>(dst + idx) = __floats2half2_rn(v.x, v.y);
    } else if (idx < n) {
        dst[idx] = __float2half_rn(src[idx]);
    }
}

// Legacy F32 dequant kept for fallback if ever needed.
extern "C" __global__ void dequant_nbits_to_f32(
    const uint8_t* __restrict__ q4,
    const float* __restrict__ scales,
    const uint8_t* __restrict__ zp,
    float* __restrict__ out,
    int N,
    int K,
    int block_size,
    int has_zp
) {
    int n_blocks = K / block_size;
    int half_bs = block_size >> 1;
    int total_pairs = N * (K >> 1);
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_pairs) return;

    int half_k = K >> 1;
    int n = idx / half_k;
    int pair_in_row = idx - n * half_k;
    int b = pair_in_row / half_bs;

    uint8_t byte = q4[idx];
    float s = scales[n * n_blocks + b];
    float z = 8.0f;
    if (has_zp) {
        int zp_stride = (n_blocks + 1) >> 1;
        uint8_t zb = zp[n * zp_stride + (b >> 1)];
        z = (float)((b & 1) ? (zb >> 4) : (zb & 0x0Fu));
    }

    int out_idx = idx << 1;
    out[out_idx] = ((float)(byte & 0x0Fu) - z) * s;
    out[out_idx + 1] = ((float)(byte >> 4) - z) * s;
}

// ---------------------------------------------------------------------------
// Fused Vectorized Q4 MatMulNBits GEMV (M == 1 decode steps, zero scratch)
// ---------------------------------------------------------------------------
// Grid: ceil(N / 4), Block: 128 (4 wave32s, 1 output row per wave32).
// Loads 4 packed bytes (8 nibbles) via uint32_t paired with two float4 loads of x.
extern "C" __global__ void matmul_nbits_gemv_f32(
    const float* __restrict__ x,
    const uint8_t* __restrict__ q4,
    const float* __restrict__ scales,
    const uint8_t* __restrict__ zp,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int N,
    int K,
    int log2_half_bs,
    int has_zp,
    int has_bias
) {
    int wave_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + wave_id;
    if (row >= N) return;

    int half_k = K >> 1;
    int n_blocks = half_k >> log2_half_bs;
    int zp_stride = (n_blocks + 1) >> 1;
    const uint8_t* row_q4 = q4 + (size_t)row * half_k;
    const float* row_sc = scales + (size_t)row * n_blocks;
    const uint8_t* row_zp = has_zp ? (zp + (size_t)row * zp_stride) : nullptr;

    float acc = 0.0f;
    int quads = half_k >> 2;
    const uint32_t* q4_u32 = reinterpret_cast<const uint32_t*>(row_q4);
    const float4* x4 = reinterpret_cast<const float4*>(x);

    for (int q = lane; q < quads; q += 32) {
        int p = q << 2;
        int b = p >> log2_half_bs;
        float s = row_sc[b];
        float z = 8.0f;
        if (has_zp) {
            uint8_t zb = row_zp[b >> 1];
            z = (float)((b & 1) ? (zb >> 4) : (zb & 0x0Fu));
        }
        uint32_t packed = q4_u32[q];
        float4 a0 = x4[q << 1];
        float4 a1 = x4[(q << 1) + 1];
        float dot = 0.0f;
        dot += a0.x * ((float)(packed & 0x0Fu) - z);
        dot += a0.y * ((float)((packed >> 4) & 0x0Fu) - z);
        dot += a0.z * ((float)((packed >> 8) & 0x0Fu) - z);
        dot += a0.w * ((float)((packed >> 12) & 0x0Fu) - z);
        dot += a1.x * ((float)((packed >> 16) & 0x0Fu) - z);
        dot += a1.y * ((float)((packed >> 20) & 0x0Fu) - z);
        dot += a1.z * ((float)((packed >> 24) & 0x0Fu) - z);
        dot += a1.w * ((float)((packed >> 28) & 0x0Fu) - z);
        acc += dot * s;
    }

    acc = wave_reduce_sum(acc);
    if (lane == 0) {
        if (has_bias) acc += bias[row];
        y[row] = acc;
    }
}

// Coalesced bias + SiLU for NCHW tensor [C, HW] after hipblasSgemm pointwise conv.
extern "C" __global__ void bias_silu_nchw_f32(
    float* __restrict__ out,
    const float* __restrict__ bias,
    int C,
    int HW
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = C * HW;
    if (idx >= total) return;
    int c = idx / HW;
    out[idx] = silu_f32(out[idx] + bias[c]);
}

// ---------------------------------------------------------------------------
// Encoder Subsampler Convolutions (NCHW with N=1)
// ---------------------------------------------------------------------------
// layers.0: C_in=1, C_out=C, 3x3, stride=2, pad=1, bias + SiLU
extern "C" __global__ void conv2d_s2_p1_silu_f32(
    const float* __restrict__ in,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ out,
    int C_out,
    int H_in,
    int W_in,
    int H_out,
    int W_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = C_out * H_out * W_out;
    if (idx >= total) return;

    int ow = idx % W_out;
    int tmp = idx / W_out;
    int oh = tmp % H_out;
    int oc = tmp / H_out;

    float sum = b[oc];
    const float* wc = w + oc * 9;
    int ih_base = oh * 2 - 1;
    int iw_base = ow * 2 - 1;

    #pragma unroll
    for (int kh = 0; kh < 3; ++kh) {
        int ih = ih_base + kh;
        if (ih < 0 || ih >= H_in) continue;
        #pragma unroll
        for (int kw = 0; kw < 3; ++kw) {
            int iw = iw_base + kw;
            if (iw >= 0 && iw < W_in) {
                sum += in[ih * W_in + iw] * wc[kh * 3 + kw];
            }
        }
    }
    out[idx] = silu_f32(sum);
}

// layers.2, 5: Depthwise 3x3, stride=2, pad=1, group=C, bias (no activation)
extern "C" __global__ void dw_conv2d_s2_p1_f32(
    const float* __restrict__ in,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ out,
    int C,
    int H_in,
    int W_in,
    int H_out,
    int W_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = C * H_out * W_out;
    if (idx >= total) return;

    int ow = idx % W_out;
    int tmp = idx / W_out;
    int oh = tmp % H_out;
    int c = tmp / H_out;

    float sum = b[c];
    const float* inc = in + (size_t)c * H_in * W_in;
    const float* wc = w + c * 9;
    int ih_base = oh * 2 - 1;
    int iw_base = ow * 2 - 1;

    #pragma unroll
    for (int kh = 0; kh < 3; ++kh) {
        int ih = ih_base + kh;
        if (ih < 0 || ih >= H_in) continue;
        #pragma unroll
        for (int kw = 0; kw < 3; ++kw) {
            int iw = iw_base + kw;
            if (iw >= 0 && iw < W_in) {
                sum += inc[ih * W_in + iw] * wc[kh * 3 + kw];
            }
        }
    }
    out[idx] = sum;
}

// layers.3, 6: Pointwise 1x1 conv2d, bias + SiLU
extern "C" __global__ void pw_conv2d_1x1_silu_f32(
    const float* __restrict__ in,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ out,
    int C_out,
    int C_in,
    int HW
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = C_out * HW;
    if (idx >= total) return;

    int hw = idx % HW;
    int oc = idx / HW;
    const float* wc = w + (size_t)oc * C_in;
    float sum = b[oc];
    for (int ic = 0; ic < C_in; ++ic) {
        sum += in[(size_t)ic * HW + hw] * wc[ic];
    }
    out[idx] = silu_f32(sum);
}

// [C, T, F] -> [T, C * F]
extern "C" __global__ void transpose_subsampler_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int C,
    int T,
    int F
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = C * T * F;
    if (idx >= total) return;

    int f = idx % F;
    int tmp = idx / F;
    int c = tmp % C;
    int t = tmp / C;
    dst[idx] = src[((size_t)c * T + t) * F + f];
}

// ---------------------------------------------------------------------------
// Normalization & Elementwise Ops
// ---------------------------------------------------------------------------
extern "C" __global__ void rms_norm_f32(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ out,
    int rows,
    int dim,
    float eps
) {
    __shared__ float s_wave[8];
    int row = blockIdx.x;
    if (row >= rows) return;

    const float* xr = x + (size_t)row * dim;
    float* yr = out + (size_t)row * dim;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = xr[i];
        sum_sq += v * v;
    }
    sum_sq = wave_reduce_sum(sum_sq);
    int wave = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n_waves = blockDim.x >> 5;
    if (lane == 0) s_wave[wave] = sum_sq;
    __syncthreads();

    float total = 0.0f;
    if (wave == 0) {
        total = (lane < n_waves) ? s_wave[lane] : 0.0f;
        total = wave_reduce_sum(total);
        if (lane == 0) s_wave[0] = rsqrtf(total / (float)dim + eps);
    }
    __syncthreads();

    float inv = s_wave[0];
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        yr[i] = xr[i] * inv * weight[i];
    }
}

// Fused residual add + RMSNorm (decoder SkipSimplifiedLayerNormalization).
// sum_out[i] = x[i] + res[i], norm_out[i] = rms_norm(sum_out, weight, eps)
extern "C" __global__ void skip_rms_norm_f32(
    const float* __restrict__ x,
    const float* __restrict__ res,
    const float* __restrict__ weight,
    float* __restrict__ norm_out,
    float* __restrict__ sum_out,
    int rows,
    int dim,
    float eps
) {
    __shared__ float s_wave[8];
    int row = blockIdx.x;
    if (row >= rows) return;

    const float* xr = x + (size_t)row * dim;
    const float* rr = res + (size_t)row * dim;
    float* sr = sum_out + (size_t)row * dim;
    float* nr = norm_out + (size_t)row * dim;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = xr[i] + rr[i];
        sr[i] = v;
        sum_sq += v * v;
    }
    sum_sq = wave_reduce_sum(sum_sq);
    int wave = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n_waves = blockDim.x >> 5;
    if (lane == 0) s_wave[wave] = sum_sq;
    __syncthreads();

    if (wave == 0) {
        float total = (lane < n_waves) ? s_wave[lane] : 0.0f;
        total = wave_reduce_sum(total);
        if (lane == 0) s_wave[0] = rsqrtf(total / (float)dim + eps);
    }
    __syncthreads();

    float inv = s_wave[0];
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        nr[i] = sr[i] * inv * weight[i];
    }
}

extern "C" __global__ void add_bias_f32(
    float* __restrict__ x,
    const float* __restrict__ bias,
    int rows,
    int dim
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * dim;
    if (idx >= total) return;
    x[idx] += bias[idx % dim];
}

extern "C" __global__ void add_scaled_f32(
    float* __restrict__ dst,
    const float* __restrict__ src,
    float alpha,
    int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    dst[idx] += alpha * src[idx];
}

extern "C" __global__ void swiglu_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    out[idx] = silu_f32(gate[idx]) * up[idx];
}

// Split last dim [T, 2*D] -> a * sigmoid(b) [T, D]
extern "C" __global__ void glu_split_f32(
    const float* __restrict__ in,
    float* __restrict__ out,
    int T,
    int D
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T * D;
    if (idx >= total) return;
    int t = idx / D;
    int d = idx - t * D;
    const float* row = in + (size_t)t * (D << 1);
    float a = row[d];
    float b = row[D + d];
    out[idx] = a / (1.0f + expf(-b));
}

// Depthwise Conv1d directly on [T, D] row-major layout with pad = K_conv/2, bias, and SiLU.
// w: [D, K_conv], b: [D]
extern "C" __global__ void depthwise_conv1d_silu_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ out,
    int T,
    int D,
    int K_conv
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T * D;
    if (idx >= total) return;
    int t = idx / D;
    int d = idx - t * D;
    int pad = K_conv >> 1;
    const float* wd = w + d * K_conv;
    float sum = b[d];
    for (int k = 0; k < K_conv; ++k) {
        int ti = t + k - pad;
        if (ti >= 0 && ti < T) {
            sum += x[(size_t)ti * D + d] * wd[k];
        }
    }
    out[idx] = silu_f32(sum);
}

// ---------------------------------------------------------------------------
// Encoder RoPE & Bidirectional Self-Attention
// ---------------------------------------------------------------------------
// x: [T, H, hd] in-place half-split RoPE
extern "C" __global__ void rope_enc_f32(
    float* __restrict__ x,
    const float* __restrict__ inv_freq,
    int T,
    int H,
    int hd
) {
    int half_hd = hd >> 1;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T * H * half_hd;
    if (idx >= total) return;

    int i = idx % half_hd;
    int tmp = idx / half_hd;
    int h = tmp % H;
    int t = tmp / H;

    float angle = (float)t * inv_freq[i];
    float c = cosf(angle);
    float s = sinf(angle);

    int base = (t * H + h) * hd;
    float x0 = x[base + i];
    float x1 = x[base + i + half_hd];
    x[base + i] = x0 * c - x1 * s;
    x[base + i + half_hd] = x1 * c + x0 * s;
}

// Dynamic shared mem size required: (T + 8) * sizeof(float)
// Grid: (T, H), Block: 256 (8 waves of 32)
extern "C" __global__ void enc_sdpa_f32(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out,
    int T,
    int H,
    int hd,
    float scale
) {
    extern __shared__ float smem[];
    float* s_wave = smem;       // [8]
    float* scores = smem + 8;   // [T]

    int t = blockIdx.x;
    int h = blockIdx.y;
    int tid = threadIdx.x;
    int wave = tid >> 5;
    int lane = tid & 31;
    int n_waves = blockDim.x >> 5;

    const float* qh = q + ((size_t)t * H + h) * hd;
    float max_s = -3.402823466e+38f;

    for (int j = tid; j < T; j += blockDim.x) {
        const float* kh = k + ((size_t)j * H + h) * hd;
        float dot = 0.0f;
        for (int d = 0; d < hd; ++d) dot += qh[d] * kh[d];
        float sc = dot * scale;
        scores[j] = sc;
        max_s = fmaxf(max_s, sc);
    }

    max_s = wave_reduce_max(max_s);
    if (lane == 0) s_wave[wave] = max_s;
    __syncthreads();
    if (wave == 0) {
        float m = (lane < n_waves) ? s_wave[lane] : -3.402823466e+38f;
        m = wave_reduce_max(m);
        if (lane == 0) s_wave[0] = m;
    }
    __syncthreads();
    float m_val = s_wave[0];

    float sum_e = 0.0f;
    for (int j = tid; j < T; j += blockDim.x) {
        float e = expf(scores[j] - m_val);
        scores[j] = e;
        sum_e += e;
    }
    sum_e = wave_reduce_sum(sum_e);
    if (lane == 0) s_wave[wave] = sum_e;
    __syncthreads();
    if (wave == 0) {
        float s = (lane < n_waves) ? s_wave[lane] : 0.0f;
        s = wave_reduce_sum(s);
        if (lane == 0) s_wave[0] = 1.0f / fmaxf(s, 1e-20f);
    }
    __syncthreads();
    float inv_sum = s_wave[0];

    float* oh = out + ((size_t)t * H + h) * hd;
    for (int d = tid; d < hd; d += blockDim.x) {
        float acc = 0.0f;
        for (int j = 0; j < T; ++j) {
            acc += scores[j] * v[((size_t)j * H + h) * hd + d];
        }
        oh[d] = acc * inv_sum;
    }
}

// Transpose [T, H, hd] -> [H, T, hd]
extern "C" __global__ void transpose_cross_kv_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int T,
    int H,
    int hd
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T * H * hd;
    if (idx >= total) return;
    int d = idx % hd;
    int tmp = idx / hd;
    int h = tmp % H;
    int t = tmp / H;
    dst[((size_t)h * T + t) * hd + d] = src[idx];
}

// ---------------------------------------------------------------------------
// Decoder Embedding, RoPE + KV Write, Causal GQA, Cross MHA, Argmax
// ---------------------------------------------------------------------------
// emb_zp is 1 BYTE PER BLOCK (NOT nibble-packed).
extern "C" __global__ void embed_q4_f32(
    const int64_t* __restrict__ ids,
    const uint8_t* __restrict__ emb_packed,
    const float* __restrict__ emb_scales,
    const uint8_t* __restrict__ emb_zp,
    float* __restrict__ out,
    int seq_len,
    int d_dec,
    int block_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = seq_len * d_dec;
    if (idx >= total) return;

    int s_idx = idx / d_dec;
    int k = idx - s_idx * d_dec;
    int tok = (int)ids[s_idx];
    int n_blocks = d_dec / block_size;
    int b = k / block_size;

    uint8_t byte = emb_packed[(size_t)tok * (d_dec >> 1) + (k >> 1)];
    float q = (float)((k & 1) ? (byte >> 4) : (byte & 0x0Fu));
    float sc = emb_scales[(size_t)tok * n_blocks + b];
    float z = (float)emb_zp[(size_t)tok * n_blocks + b];
    out[idx] = (q - z) * sc;
}

// Apply half-split RoPE to q[S, q_heads, hd] and k[S, kv_heads, hd],
// and write roped k and raw v[S, kv_heads, hd] into cache[kv_heads, max_len, hd].
extern "C" __global__ void rope_dec_and_kv_write_f32(
    float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ cos_cache,
    const float* __restrict__ sin_cache,
    float* __restrict__ k_cache,
    float* __restrict__ v_cache,
    int seq_len,
    int past_len,
    int max_len,
    int q_heads,
    int kv_heads,
    int hd
) {
    int half_hd = hd >> 1;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int q_total = seq_len * q_heads * half_hd;
    int kv_total = seq_len * kv_heads * half_hd;
    int max_total = (q_total > kv_total) ? q_total : kv_total;
    if (idx >= max_total) return;

    if (idx < q_total) {
        int i = idx % half_hd;
        int tmp = idx / half_hd;
        int h = tmp % q_heads;
        int s_idx = tmp / q_heads;
        int pos = past_len + s_idx;
        float c = cos_cache[pos * half_hd + i];
        float sn = sin_cache[pos * half_hd + i];
        int base = (s_idx * q_heads + h) * hd;
        float x0 = q[base + i];
        float x1 = q[base + i + half_hd];
        q[base + i] = x0 * c - x1 * sn;
        q[base + i + half_hd] = x1 * c + x0 * sn;
    }

    if (idx < kv_total) {
        int i = idx % half_hd;
        int tmp = idx / half_hd;
        int h = tmp % kv_heads;
        int s_idx = tmp / kv_heads;
        int pos = past_len + s_idx;
        float c = cos_cache[pos * half_hd + i];
        float sn = sin_cache[pos * half_hd + i];
        int in_base = (s_idx * kv_heads + h) * hd;
        float k0 = k[in_base + i];
        float k1 = k[in_base + i + half_hd];
        size_t out_base = ((size_t)h * max_len + pos) * hd;
        k_cache[out_base + i] = k0 * c - k1 * sn;
        k_cache[out_base + i + half_hd] = k1 * c + k0 * sn;
        v_cache[out_base + i] = v[in_base + i];
        v_cache[out_base + i + half_hd] = v[in_base + i + half_hd];
    }
}

// Causal GQA attention. Dynamic smem: (total_seq + 8) * sizeof(float) where total_seq = past_len + seq_len.
// Grid: (seq_len, q_heads), Block: 256
extern "C" __global__ void dec_gqa_sdpa_f32(
    const float* __restrict__ q,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    float* __restrict__ out,
    int seq_len,
    int past_len,
    int max_len,
    int q_heads,
    int kv_heads,
    int hd,
    float scale
) {
    extern __shared__ float smem[];
    float* s_wave = smem;
    float* scores = smem + 8;

    int s_idx = blockIdx.x;
    int qh_idx = blockIdx.y;
    int kvh_idx = (qh_idx * kv_heads) / q_heads;
    int attend_len = past_len + s_idx + 1;

    int tid = threadIdx.x;
    int wave = tid >> 5;
    int lane = tid & 31;
    int n_waves = blockDim.x >> 5;

    const float* qp = q + ((size_t)s_idx * q_heads + qh_idx) * hd;
    const float* kp_base = k_cache + (size_t)kvh_idx * max_len * hd;
    const float* vp_base = v_cache + (size_t)kvh_idx * max_len * hd;

    float max_s = -3.402823466e+38f;
    for (int j = tid; j < attend_len; j += blockDim.x) {
        const float* kp = kp_base + (size_t)j * hd;
        float dot = 0.0f;
        for (int d = 0; d < hd; ++d) dot += qp[d] * kp[d];
        float sc = dot * scale;
        scores[j] = sc;
        max_s = fmaxf(max_s, sc);
    }

    max_s = wave_reduce_max(max_s);
    if (lane == 0) s_wave[wave] = max_s;
    __syncthreads();
    if (wave == 0) {
        float m = (lane < n_waves) ? s_wave[lane] : -3.402823466e+38f;
        m = wave_reduce_max(m);
        if (lane == 0) s_wave[0] = m;
    }
    __syncthreads();
    float m_val = s_wave[0];

    float sum_e = 0.0f;
    for (int j = tid; j < attend_len; j += blockDim.x) {
        float e = expf(scores[j] - m_val);
        scores[j] = e;
        sum_e += e;
    }
    sum_e = wave_reduce_sum(sum_e);
    if (lane == 0) s_wave[wave] = sum_e;
    __syncthreads();
    if (wave == 0) {
        float s = (lane < n_waves) ? s_wave[lane] : 0.0f;
        s = wave_reduce_sum(s);
        if (lane == 0) s_wave[0] = 1.0f / fmaxf(s, 1e-20f);
    }
    __syncthreads();
    float inv_sum = s_wave[0];

    float* op = out + ((size_t)s_idx * q_heads + qh_idx) * hd;
    for (int d = tid; d < hd; d += blockDim.x) {
        float acc = 0.0f;
        for (int j = 0; j < attend_len; ++j) {
            acc += scores[j] * vp_base[(size_t)j * hd + d];
        }
        op[d] = acc * inv_sum;
    }
}

// Decoder cross-attention over resident encoder cross_k/cross_v [cross_heads, enc_len, hd].
// Dynamic smem: (enc_len + 8) * sizeof(float). Grid: (seq_len, q_heads), Block: 256.
extern "C" __global__ void dec_cross_mha_f32(
    const float* __restrict__ q,
    const float* __restrict__ cross_k,
    const float* __restrict__ cross_v,
    float* __restrict__ out,
    int seq_len,
    int enc_len,
    int q_heads,
    int kv_heads,
    int hd,
    float scale
) {
    extern __shared__ float smem[];
    float* s_wave = smem;
    float* scores = smem + 8;

    int s_idx = blockIdx.x;
    int qh_idx = blockIdx.y;
    int kvh_idx = (qh_idx * kv_heads) / q_heads;

    int tid = threadIdx.x;
    int wave = tid >> 5;
    int lane = tid & 31;
    int n_waves = blockDim.x >> 5;

    const float* qp = q + ((size_t)s_idx * q_heads + qh_idx) * hd;
    const float* kp_base = cross_k + (size_t)kvh_idx * enc_len * hd;
    const float* vp_base = cross_v + (size_t)kvh_idx * enc_len * hd;

    float max_s = -3.402823466e+38f;
    for (int j = tid; j < enc_len; j += blockDim.x) {
        const float* kp = kp_base + (size_t)j * hd;
        float dot = 0.0f;
        for (int d = 0; d < hd; ++d) dot += qp[d] * kp[d];
        float sc = dot * scale;
        scores[j] = sc;
        max_s = fmaxf(max_s, sc);
    }

    max_s = wave_reduce_max(max_s);
    if (lane == 0) s_wave[wave] = max_s;
    __syncthreads();
    if (wave == 0) {
        float m = (lane < n_waves) ? s_wave[lane] : -3.402823466e+38f;
        m = wave_reduce_max(m);
        if (lane == 0) s_wave[0] = m;
    }
    __syncthreads();
    float m_val = s_wave[0];

    float sum_e = 0.0f;
    for (int j = tid; j < enc_len; j += blockDim.x) {
        float e = expf(scores[j] - m_val);
        scores[j] = e;
        sum_e += e;
    }
    sum_e = wave_reduce_sum(sum_e);
    if (lane == 0) s_wave[wave] = sum_e;
    __syncthreads();
    if (wave == 0) {
        float s = (lane < n_waves) ? s_wave[lane] : 0.0f;
        s = wave_reduce_sum(s);
        if (lane == 0) s_wave[0] = 1.0f / fmaxf(s, 1e-20f);
    }
    __syncthreads();
    float inv_sum = s_wave[0];

    float* op = out + ((size_t)s_idx * q_heads + qh_idx) * hd;
    for (int d = tid; d < hd; d += blockDim.x) {
        float acc = 0.0f;
        for (int j = 0; j < enc_len; ++j) {
            acc += scores[j] * vp_base[(size_t)j * hd + d];
        }
        op[d] = acc * inv_sum;
    }
}

// Single-block argmax over logits[n]. Grid: 1, Block: 256.
extern "C" __global__ void argmax_f32(
    const float* __restrict__ logits,
    int* __restrict__ out_idx,
    int n
) {
    __shared__ float s_val[8];
    __shared__ int s_idx[8];

    float best_v = -3.402823466e+38f;
    int best_i = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }

    // Wave-level argmax reduction.
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor(best_v, off, 32);
        int oi = __shfl_xor(best_i, off, 32);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    int wave = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n_waves = blockDim.x >> 5;
    if (lane == 0) {
        s_val[wave] = best_v;
        s_idx[wave] = best_i;
    }
    __syncthreads();

    if (wave == 0) {
        float v = (lane < n_waves) ? s_val[lane] : -3.402823466e+38f;
        int i = (lane < n_waves) ? s_idx[lane] : 0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor(v, off, 32);
            int oi = __shfl_xor(i, off, 32);
            if (ov > v || (ov == v && oi < i)) {
                v = ov;
                i = oi;
            }
        }
        if (lane == 0) out_idx[0] = i;
    }
}
