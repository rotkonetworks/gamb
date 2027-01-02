// Native ROCm/HIP kernels for Soprano-1.1-80M (Qwen3-80M BF16 LM + Vocos F32 decoder).
// Targets AMD wave32 (RDNA3/RDNA4).

#include <hip/hip_runtime.h>
#include <stdint.h>

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    return __uint_as_float(u);
}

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
// Qwen3-80M BF16 LM Kernels
// ---------------------------------------------------------------------------
extern "C" __global__ void embed_bf16_f32(
    const int* __restrict__ ids,
    const uint16_t* __restrict__ table,
    float* __restrict__ out,
    int seq_len,
    int dim
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = seq_len * dim;
    if (idx >= total) return;
    int s = idx / dim;
    int d = idx - s * dim;
    int tok = ids[s];
    out[idx] = bf16_to_f32(table[(size_t)tok * dim + d]);
}

extern "C" __global__ void bf16_to_f32_kernel(
    const uint16_t* __restrict__ src,
    float* __restrict__ dst,
    int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    dst[idx] = bf16_to_f32(src[idx]);
}

// Vectorized wave32 BF16 GEMV for M == 1 decode steps.
// Grid: ceil(N / 4), Block: 128 (4 waves, 1 row per wave).
extern "C" __global__ void bf16_gemv_f32(
    const float* __restrict__ x,
    const uint16_t* __restrict__ w,
    float* __restrict__ y,
    int N,
    int K
) {
    int wave_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + wave_id;
    if (row >= N) return;

    int k2 = K >> 1;
    const uint32_t* w2 = reinterpret_cast<const uint32_t*>(w + (size_t)row * K);
    const float2* x2 = reinterpret_cast<const float2*>(x);

    float acc = 0.0f;
    for (int i = lane; i < k2; i += 32) {
        uint32_t packed = w2[i];
        float2 xv = x2[i];
        float w0 = __uint_as_float((packed & 0xFFFFu) << 16);
        float w1 = __uint_as_float(packed & 0xFFFF0000u);
        acc += xv.x * w0 + xv.y * w1;
    }
    acc = wave_reduce_sum(acc);
    if (lane == 0) y[row] = acc;
}

extern "C" __global__ void rms_norm_bf16w_f32(
    const float* __restrict__ x,
    const uint16_t* __restrict__ weight,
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

    if (wave == 0) {
        float total = (lane < n_waves) ? s_wave[lane] : 0.0f;
        total = wave_reduce_sum(total);
        if (lane == 0) s_wave[0] = rsqrtf(total / (float)dim + eps);
    }
    __syncthreads();

    float inv = s_wave[0];
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        yr[i] = xr[i] * inv * bf16_to_f32(weight[i]);
    }
}

extern "C" __global__ void add_inplace_f32(
    float* __restrict__ dst,
    const float* __restrict__ src,
    int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    dst[idx] += src[idx];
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

// Half-split RoPE (theta = 10000) + KV cache write for Qwen3 MQA (q_heads=4, kv_heads=1, hd=128).
extern "C" __global__ void rope_mqa_kv_write_f32(
    float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ k_cache,
    float* __restrict__ v_cache,
    int seq_len,
    int past_len,
    int max_len,
    int q_heads,
    int kv_heads,
    int hd,
    float rope_theta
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
        int s = tmp / q_heads;
        float pos = (float)(past_len + s);
        float inv_freq = powf(rope_theta, -((float)(2 * i) / (float)hd));
        float angle = pos * inv_freq;
        float c = cosf(angle);
        float sn = sinf(angle);
        int base = (s * q_heads + h) * hd;
        float x0 = q[base + i];
        float x1 = q[base + i + half_hd];
        q[base + i] = x0 * c - x1 * sn;
        q[base + i + half_hd] = x1 * c + x0 * sn;
    }

    if (idx < kv_total) {
        int i = idx % half_hd;
        int tmp = idx / half_hd;
        int h = tmp % kv_heads;
        int s = tmp / kv_heads;
        int pos = past_len + s;
        float inv_freq = powf(rope_theta, -((float)(2 * i) / (float)hd));
        float angle = (float)pos * inv_freq;
        float c = cosf(angle);
        float sn = sinf(angle);
        int in_base = (s * kv_heads + h) * hd;
        float k0 = k[in_base + i];
        float k1 = k[in_base + i + half_hd];
        size_t out_base = ((size_t)h * max_len + pos) * hd;
        k_cache[out_base + i] = k0 * c - k1 * sn;
        k_cache[out_base + i + half_hd] = k1 * c + k0 * sn;
        v_cache[out_base + i] = v[in_base + i];
        v_cache[out_base + i + half_hd] = v[in_base + i + half_hd];
    }
}

// Causal MQA attention. Dynamic smem: (past_len + seq_len + 8) * sizeof(float).
// Grid: (seq_len, q_heads), Block: 256.
extern "C" __global__ void mqa_sdpa_f32(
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

// ---------------------------------------------------------------------------
// Vocos 32 kHz Neural Decoder Kernels (all F32, layout [L, C])
// ---------------------------------------------------------------------------
// Linear upsample with align_corners=True: [T, C] -> [L = upscale*(T-1)+1, C]
extern "C" __global__ void linear_upsample_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int T,
    int L,
    int C
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = L * C;
    if (idx >= total) return;
    int l = idx / C;
    int c = idx - l * C;
    if (T <= 1 || L <= 1) {
        dst[idx] = src[c];
        return;
    }
    float pos = (float)l * (float)(T - 1) / (float)(L - 1);
    int i0 = (int)floorf(pos);
    int i1 = (i0 + 1 < T) ? (i0 + 1) : i0;
    float frac = pos - (float)i0;
    float v0 = src[(size_t)i0 * C + c];
    float v1 = src[(size_t)i1 * C + c];
    dst[idx] = v0 + (v1 - v0) * frac;
}

extern "C" __global__ void layer_norm_f32(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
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
    int wave = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n_waves = blockDim.x >> 5;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) sum += xr[i];
    sum = wave_reduce_sum(sum);
    if (lane == 0) s_wave[wave] = sum;
    __syncthreads();
    if (wave == 0) {
        float t = (lane < n_waves) ? s_wave[lane] : 0.0f;
        t = wave_reduce_sum(t);
        if (lane == 0) s_wave[0] = t / (float)dim;
    }
    __syncthreads();
    float mean = s_wave[0];

    float var_sum = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float d = xr[i] - mean;
        var_sum += d * d;
    }
    var_sum = wave_reduce_sum(var_sum);
    if (lane == 0) s_wave[wave] = var_sum;
    __syncthreads();
    if (wave == 0) {
        float t = (lane < n_waves) ? s_wave[lane] : 0.0f;
        t = wave_reduce_sum(t);
        if (lane == 0) s_wave[0] = rsqrtf(t / (float)dim + eps);
    }
    __syncthreads();
    float inv_std = s_wave[0];

    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        yr[i] = (xr[i] - mean) * inv_std * weight[i] + bias[i];
    }
}

// Depthwise Conv1d k=3, pad=1 on [L, C] row-major layout. weight: [C, 3].
extern "C" __global__ void dw_conv1d_k3_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ out,
    int L,
    int C
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = L * C;
    if (idx >= total) return;
    int l = idx / C;
    int c = idx - l * C;
    const float* wc = w + c * 3;
    float sum = b[c];
    if (l > 0) sum += x[(size_t)(l - 1) * C + c] * wc[0];
    sum += x[(size_t)l * C + c] * wc[1];
    if (l + 1 < L) sum += x[(size_t)(l + 1) * C + c] * wc[2];
    out[idx] = sum;
}

extern "C" __global__ void gelu_inplace_f32(float* __restrict__ x, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float v = x[idx];
    x[idx] = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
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

extern "C" __global__ void add_gamma_residual_f32(
    float* __restrict__ res,
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    int L,
    int C
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = L * C;
    if (idx >= total) return;
    int c = idx % C;
    res[idx] += gamma[c] * x[idx];
}
