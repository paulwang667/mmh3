// Elementwise / norm / attention / SSM / hyper-connection kernels for the
// GPU-resident decode forward. Ports of the Metal kernels in
// mmh3-metal/kernels/ops.metal (same math, same layouts), single-token
// shapes: activations are one row unless a kernel says otherwise.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cmath>

static __device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + expf(-x));
}
static __device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// y = op(x): 0 = x*scale, 1 = silu(x), 2 = sigmoid(x), 3 = 2*sigmoid(x).
__global__ void unary_kernel(const float* x, float* y, int n, int op, float scale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    float r;
    if (op == 0) r = v * scale;
    else if (op == 1) r = silu_f(v);
    else if (op == 2) r = sigmoid_f(v);
    else r = 2.0f * sigmoid_f(v);
    y[i] = r;
}

extern "C" int mmh3_cuda_unary(const float* x, float* y, int n, int op, float scale,
                               cudaStream_t stream) {
    if (n <= 0) return static_cast<int>(cudaErrorInvalidValue);
    dim3 grid(static_cast<uint>((n + 255) / 256));
    unary_kernel<<<grid, 256, 0, stream>>>(x, y, n, op, scale);
    return static_cast<int>(cudaGetLastError());
}

__global__ void silu_mul_kernel(const float* a, const float* b, float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    y[i] = silu_f(a[i]) * b[i];
}

extern "C" int mmh3_cuda_silu_mul(const float* a, const float* b, float* y, int n,
                                  cudaStream_t stream) {
    if (n <= 0) return static_cast<int>(cudaErrorInvalidValue);
    dim3 grid(static_cast<uint>((n + 255) / 256));
    silu_mul_kernel<<<grid, 256, 0, stream>>>(a, b, y, n);
    return static_cast<int>(cudaGetLastError());
}

__global__ void binary_kernel(const float* a, const float* b, float* y, int n, int op) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    y[i] = (op == 0) ? (a[i] * b[i]) : (a[i] + b[i]);
}

extern "C" int mmh3_cuda_binary(const float* a, const float* b, float* y, int n, int op,
                                cudaStream_t stream) {
    if (n <= 0) return static_cast<int>(cudaErrorInvalidValue);
    dim3 grid(static_cast<uint>((n + 255) / 256));
    binary_kernel<<<grid, 256, 0, stream>>>(a, b, y, n, op);
    return static_cast<int>(cudaGetLastError());
}

// RMSNorm per row: y[r] = x[r] * rsqrt(mean(x[r]^2) + eps) * gamma[off(r)],
// off(r) = (r % hc) * cols segments the gamma for grouped (HC) norms;
// hc == 1 is the plain norm.
__global__ void rms_norm_kernel(const float* x, const float* gamma, float* y,
                                int rows, int cols, int hc, float eps) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const float* xr = x + static_cast<size_t>(r) * cols;
    float* yr = y + static_cast<size_t>(r) * cols;
    const float* g = gamma + static_cast<size_t>(r % hc) * cols;
    float ss = 0.0f;
    for (int i = 0; i < cols; ++i) ss += xr[i] * xr[i];
    const float scale = rsqrtf(ss / static_cast<float>(cols) + eps);
    for (int i = 0; i < cols; ++i) yr[i] = xr[i] * scale * g[i];
}

extern "C" int mmh3_cuda_rms_norm(const float* x, const float* gamma, float* y,
                                  int rows, int cols, int hc, float eps, cudaStream_t stream) {
    if (rows <= 0 || cols <= 0 || hc <= 0) return static_cast<int>(cudaErrorInvalidValue);
    dim3 grid(static_cast<uint>((rows + 255) / 256));
    rms_norm_kernel<<<grid, 256, 0, stream>>>(x, gamma, y, rows, cols, hc, eps);
    return static_cast<int>(cudaGetLastError());
}

// RMSNormGated per row: y = rms_norm(x) * gamma * sigmoid(z).
__global__ void rms_gate_kernel(const float* x, const float* gamma, const float* z,
                                float* y, int rows, int cols, float eps) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const float* xr = x + static_cast<size_t>(r) * cols;
    const float* zr = z + static_cast<size_t>(r) * cols;
    float* yr = y + static_cast<size_t>(r) * cols;
    float ss = 0.0f;
    for (int i = 0; i < cols; ++i) ss += xr[i] * xr[i];
    const float scale = rsqrtf(ss / static_cast<float>(cols) + eps);
    for (int i = 0; i < cols; ++i) {
        yr[i] = xr[i] * scale * gamma[i] * sigmoid_f(zr[i]);
    }
}

extern "C" int mmh3_cuda_rms_gate(const float* x, const float* gamma, const float* z,
                                  float* y, int rows, int cols, float eps, cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) return static_cast<int>(cudaErrorInvalidValue);
    dim3 grid(static_cast<uint>((rows + 255) / 256));
    rms_gate_kernel<<<grid, 256, 0, stream>>>(x, gamma, z, y, rows, cols, eps);
    return static_cast<int>(cudaGetLastError());
}

// The launcher-visible rope kernel (dim stride explicit).
__global__ void rope_partial2_kernel(float* x, int rows, int dim, int rot_dim,
                                     float log_theta, int position) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    float* xr = x + static_cast<size_t>(r) * dim;
    const int half = rot_dim / 2;
    for (int i = 0; i < half; ++i) {
        const float freq = expf(-log_theta * (2.0f * static_cast<float>(i) / static_cast<float>(rot_dim)));
        const float angle = static_cast<float>(position) * freq;
        const float c = cosf(angle);
        const float s = sinf(angle);
        const float a = xr[i];
        const float b = xr[i + half];
        xr[i] = a * c - b * s;
        xr[i + half] = a * s + b * c;
    }
}

extern "C" int mmh3_cuda_rope_partial(float* x, int rows, int dim, int rot_dim,
                                      float theta, int position, cudaStream_t stream) {
    if (rows <= 0 || dim <= 0 || rot_dim <= 0 || rot_dim % 2 != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    dim3 grid(static_cast<uint>((rows + 255) / 256));
    rope_partial2_kernel<<<grid, 256, 0, stream>>>(
        x, rows, dim, rot_dim, logf(theta), position);
    return static_cast<int>(cudaGetLastError());
}

// Depthwise conv step (kernel 4): state [c,3] shifts, silu output.
__global__ void conv1d_step_kernel(const float* x, float* state, const float* w,
                                   float* y, int channels) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    float s0 = state[c * 3];
    float s1 = state[c * 3 + 1];
    float s2 = state[c * 3 + 2];
    float xv = x[c];
    const float acc = w[c * 4] * s0 + w[c * 4 + 1] * s1 + w[c * 4 + 2] * s2 + w[c * 4 + 3] * xv;
    y[c] = silu_f(acc);
    state[c * 3] = s1;
    state[c * 3 + 1] = s2;
    state[c * 3 + 2] = xv;
}

extern "C" int mmh3_cuda_conv1d_step(const float* x, float* state, const float* w,
                                     float* y, int channels, cudaStream_t stream) {
    if (channels <= 0) return static_cast<int>(cudaErrorInvalidValue);
    dim3 grid(static_cast<uint>((channels + 255) / 256));
    conv1d_step_kernel<<<grid, 256, 0, stream>>>(x, state, w, y, channels);
    return static_cast<int>(cudaGetLastError());
}

// Expand post-conv [q | k | v] to per-value-head q/k/v (port of expand_qkv).
__global__ void expand_qkv_kernel(const float* x, float* q, float* k, float* v,
                                  int key_heads, int value_heads, int head_k, int head_v) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 3 * value_heads) return;
    const int k_off = key_heads * head_k;
    const int v_off = k_off + key_heads * head_k;
    if (idx < value_heads) {
        const int src = (idx % key_heads) * head_k;
        float ss = 0.0f;
        for (int j = 0; j < head_k; ++j) { const float t = x[src + j]; ss += t * t; }
        const float scale = rsqrtf(ss + 1e-6f) / sqrtf(static_cast<float>(head_k));
        for (int j = 0; j < head_k; ++j) q[idx * head_k + j] = x[src + j] * scale;
    } else if (idx < 2 * value_heads) {
        const int h = idx - value_heads;
        const int src = k_off + (h % key_heads) * head_k;
        float ss = 0.0f;
        for (int j = 0; j < head_k; ++j) { const float t = x[src + j]; ss += t * t; }
        const float scale = rsqrtf(ss + 1e-6f);
        for (int j = 0; j < head_k; ++j) k[h * head_k + j] = x[src + j] * scale;
    } else {
        const int h = idx - 2 * value_heads;
        for (int j = 0; j < head_v; ++j) v[h * head_v + j] = x[v_off + h * head_v + j];
    }
}

extern "C" int mmh3_cuda_expand_qkv(const float* x, float* q, float* k, float* v,
                                    int key_heads, int value_heads, int head_k, int head_v,
                                    cudaStream_t stream) {
    int threads = 3 * value_heads;
    if (threads <= 0) return static_cast<int>(cudaErrorInvalidValue);
    dim3 grid(static_cast<uint>((threads + 255) / 256));
    expand_qkv_kernel<<<grid, 256, 0, stream>>>(x, q, k, v, key_heads, value_heads, head_k, head_v);
    return static_cast<int>(cudaGetLastError());
}

// One GatedDeltaNet step per head (port of delta_step): block = one head,
// thread i owns column i of the [dk, dv] state throughout.
__global__ void delta_step_kernel(float* s, const float* q, const float* k,
                                  const float* v, const float* g, const float* beta,
                                  float* out, int dk, int dv) {
    const int h = blockIdx.x;
    const int i = threadIdx.x;
    if (i >= dv) return;
    float* sh = s + static_cast<size_t>(h) * dk * dv;
    const float decay = expf(g[h]);
    for (int j = 0; j < dk; ++j) sh[j * dv + i] *= decay;
    float kv = 0.0f;
    for (int j = 0; j < dk; ++j) kv += sh[j * dv + i] * k[h * dk + j];
    const float d = (v[h * dv + i] - kv) * beta[h];
    for (int j = 0; j < dk; ++j) sh[j * dv + i] += k[h * dk + j] * d;
    float sum = 0.0f;
    for (int j = 0; j < dk; ++j) sum += sh[j * dv + i] * q[h * dk + j];
    out[h * dv + i] = sum;
}

extern "C" int mmh3_cuda_delta_step(float* s, const float* q, const float* k,
                                    const float* v, const float* g, const float* beta,
                                    float* out, int heads, int dk, int dv, cudaStream_t stream) {
    if (heads <= 0 || dk <= 0 || dv <= 0 || dv > 1024) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    delta_step_kernel<<<static_cast<uint>(heads), static_cast<uint>(dv), 0, stream>>>(
        s, q, k, v, g, beta, out, dk, dv);
    return static_cast<int>(cudaGetLastError());
}

// g[h] = neg_exp_a[h] * softplus(alpha[h] + dt_bias[h]); beta[h] = sigmoid(beta_pre[h]).
// neg_exp_a = -exp(A_log) is precomputed on the host and uploaded per layer.
__global__ void g_beta_kernel(const float* alpha, const float* beta_pre,
                              const float* dt_bias, const float* neg_exp_a,
                              float* g, float* beta, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float a = alpha[i] + dt_bias[i];
    const float sp = a > 20.0f ? a : log1pf(expf(a));
    g[i] = neg_exp_a[i] * sp;
    beta[i] = sigmoid_f(beta_pre[i]);
}

extern "C" int mmh3_cuda_g_beta(const float* alpha, const float* beta_pre,
                                const float* dt_bias, const float* neg_exp_a,
                                float* g, float* beta, int n, cudaStream_t stream) {
    if (n <= 0) return static_cast<int>(cudaErrorInvalidValue);
    dim3 grid(static_cast<uint>((n + 255) / 256));
    g_beta_kernel<<<grid, 256, 0, stream>>>(alpha, beta_pre, dt_bias, neg_exp_a, g, beta, n);
    return static_cast<int>(cudaGetLastError());
}

// out[t,j] = mean_s x[t,s,j] (layout [tokens][hc][hidden]).
__global__ void hc_mean_kernel(const float* x, float* y, int tokens, int hidden, int hc) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tokens * hidden) return;
    const int t = i / hidden;
    const int j = i % hidden;
    float sum = 0.0f;
    for (int s = 0; s < hc; ++s) sum += x[(t * hc + s) * hidden + j];
    y[i] = sum / static_cast<float>(hc);
}

extern "C" int mmh3_cuda_hc_mean(const float* x, float* y, int tokens, int hidden, int hc,
                                 cudaStream_t stream) {
    int n = tokens * hidden;
    if (n <= 0) return static_cast<int>(cudaErrorInvalidValue);
    dim3 grid(static_cast<uint>((n + 255) / 256));
    hc_mean_kernel<<<grid, 256, 0, stream>>>(x, y, tokens, hidden, hc);
    return static_cast<int>(cudaGetLastError());
}

// residual[t,s,j] += out[t,j] * inject[t,s] in place.
__global__ void hc_combine_kernel(float* res, const float* out, const float* inject,
                                  int tokens, int hidden, int hc) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tokens * hc * hidden) return;
    const int t = i / (hc * hidden);
    const int s = (i / hidden) % hc;
    const int j = i % hidden;
    res[i] += out[t * hidden + j] * inject[t * hc + s];
}

extern "C" int mmh3_cuda_hc_combine(float* res, const float* out, const float* inject,
                                    int tokens, int hidden, int hc, cudaStream_t stream) {
    int n = tokens * hc * hidden;
    if (n <= 0) return static_cast<int>(cudaErrorInvalidValue);
    dim3 grid(static_cast<uint>((n + 255) / 256));
    hc_combine_kernel<<<grid, 256, 0, stream>>>(res, out, inject, tokens, hidden, hc);
    return static_cast<int>(cudaGetLastError());
}

// Deinterleave per-head [q(256) | gate(256)] pairs into q and gate planes.
__global__ void deinterleave_qg_kernel(const float* x, float* q, float* gate, int heads, int dim) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= heads * dim) return;
    const int h = i / dim;
    const int j = i % dim;
    q[i] = x[h * 2 * dim + j];
    gate[i] = x[h * 2 * dim + dim + j];
}

extern "C" int mmh3_cuda_deinterleave_qg(const float* x, float* q, float* gate,
                                         int heads, int dim, cudaStream_t stream) {
    int n = heads * dim;
    if (n <= 0) return static_cast<int>(cudaErrorInvalidValue);
    dim3 grid(static_cast<uint>((n + 255) / 256));
    deinterleave_qg_kernel<<<grid, 256, 0, stream>>>(x, q, gate, heads, dim);
    return static_cast<int>(cudaGetLastError());
}

// y[s*hidden + j] = emb[j] (embedding broadcast over HC streams).
__global__ void embed_broadcast_kernel(const float* emb, float* y, int hc, int hidden) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hc * hidden) return;
    y[i] = emb[i % hidden];
}

extern "C" int mmh3_cuda_embed_broadcast(const float* emb, float* y, int hc, int hidden,
                                         cudaStream_t stream) {
    int n = hc * hidden;
    if (n <= 0) return static_cast<int>(cudaErrorInvalidValue);
    dim3 grid(static_cast<uint>((n + 255) / 256));
    embed_broadcast_kernel<<<grid, 256, 0, stream>>>(emb, y, hc, hidden);
    return static_cast<int>(cudaGetLastError());
}

// y[i] = b[i] * sigmoid(sum_j a[j] * w[j]) for a single row (shared-expert
// gate without a host roundtrip). One block; reduction via shared memory.
__global__ void sigmoid_dot_scale_kernel(const float* a, const float* w,
                                         const float* b, float* y, int cols) {
    __shared__ float partial[256];
    __shared__ float scale_s;
    const int tid = threadIdx.x;
    float s = 0.0f;
    for (int j = tid; j < cols; j += 256) s += a[j] * w[j];
    partial[tid] = s;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) partial[tid] += partial[tid + stride];
        __syncthreads();
    }
    if (tid == 0) scale_s = sigmoid_f(partial[0]);
    __syncthreads();
    for (int j = tid; j < cols; j += 256) y[j] = b[j] * scale_s;
}

extern "C" int mmh3_cuda_sigmoid_dot_scale(const float* a, const float* w,
                                           const float* b, float* y, int cols,
                                           cudaStream_t stream) {
    if (cols <= 0) return static_cast<int>(cudaErrorInvalidValue);
    sigmoid_dot_scale_kernel<<<1, 256, 0, stream>>>(a, w, b, y, cols);
    return static_cast<int>(cudaGetLastError());
}

// --- SDPA for one query token -------------------------------------------------
// Block per head (256 threads). q: [heads, dim]; kcache/vcache: [ctx, kv_heads*dim]
// token-major; indices: visible token positions (count); probs: [heads*count]
// scratch; out: [heads, dim]. Causal/prefix masking is the caller's job via
// the index list.

static __device__ __forceinline__ float block_reduce_sum(float v, float* shared) {
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    if (lane == 0) shared[warp] = v;
    __syncthreads();
    if (warp == 0) {
        v = (lane < 8) ? shared[lane] : 0.0f;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            v += __shfl_down_sync(0xffffffffu, v, offset);
        }
        if (lane == 0) shared[0] = v;
    }
    __syncthreads();
    return shared[0];
}

static __device__ __forceinline__ float block_reduce_max(float v, float* shared) {
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, offset));
    }
    if (lane == 0) shared[warp] = v;
    __syncthreads();
    if (warp == 0) {
        v = (lane < 8) ? shared[lane] : -INFINITY;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, offset));
        }
        if (lane == 0) shared[0] = v;
    }
    __syncthreads();
    return shared[0];
}

__global__ void sdpa_kernel(const float* q, const float* kcache, const float* vcache,
                            const uint32_t* indices, float* probs, float* out,
                            int heads, int kv_heads, int dim, const uint32_t* count_ptr, float scale) {
    const int count = static_cast<int>(*count_ptr);
    __shared__ float red[8];
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int kv = h / (heads / kv_heads);
    const int dimkv = kv_heads * dim;
    const float* qh = q + h * dim;
    float* pr = probs + h * count;
    // Scores.
    for (int p = 0; p < count; ++p) {
        const float* kr = kcache + static_cast<size_t>(indices[p]) * dimkv + kv * dim;
        float partial = 0.0f;
        for (int j = tid; j < dim; j += 256) partial += qh[j] * kr[j];
        partial = block_reduce_sum(partial, red);
        if (tid == 0) pr[p] = partial * scale;
        __syncthreads();
    }
    // Softmax (parallel max/sum over the strided score array).
    float my_max = -INFINITY;
    for (int p = tid; p < count; p += 256) my_max = fmaxf(my_max, pr[p]);
    const float mx = block_reduce_max(my_max, red);
    float my_sum = 0.0f;
    for (int p = tid; p < count; p += 256) {
        const float e = (pr[p] == -INFINITY) ? 0.0f : expf(pr[p] - mx);
        pr[p] = e;
        my_sum += e;
    }
    const float sum = block_reduce_sum(my_sum, red);
    const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (int p = tid; p < count; p += 256) pr[p] *= inv;
    __syncthreads();
    // Weighted sum.
    for (int j = tid; j < dim; j += 256) {
        float acc = 0.0f;
        for (int p = 0; p < count; ++p) {
            acc += pr[p] * vcache[static_cast<size_t>(indices[p]) * dimkv + kv * dim + j];
        }
        out[h * dim + j] = acc;
    }
}

extern "C" int mmh3_cuda_sdpa(const float* q, const float* kcache, const float* vcache,
                              const uint32_t* indices, float* probs, float* out,
                              int heads, int kv_heads, int dim, const uint32_t* count_ptr, float scale,
                              cudaStream_t stream) {
    if (heads <= 0 || kv_heads <= 0 || dim <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    sdpa_kernel<<<static_cast<uint>(heads), 256, 0, stream>>>(
        q, kcache, vcache, indices, probs, out, heads, kv_heads, dim, count_ptr, scale);
    return static_cast<int>(cudaGetLastError());
}

// Fused elementwise chains used by the HC mix (fewer launches than
// separate scale/silu/sigmoid/mul kernels).
__global__ void scale_silu_kernel(const float* x, float* y, int n, float s) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    y[i] = silu_f(x[i] * s);
}
extern "C" int mmh3_cuda_scale_silu(const float* x, float* y, int n, float s, cudaStream_t stream) {
    if (n <= 0) return static_cast<int>(cudaErrorInvalidValue);
    dim3 grid(static_cast<uint>((n + 255) / 256));
    scale_silu_kernel<<<grid, 256, 0, stream>>>(x, y, n, s);
    return static_cast<int>(cudaGetLastError());
}

__global__ void mul_sigmoid_kernel(const float* a, const float* b, float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    y[i] = a[i] * sigmoid_f(b[i]);
}
extern "C" int mmh3_cuda_mul_sigmoid(const float* a, const float* b, float* y, int n, cudaStream_t stream) {
    if (n <= 0) return static_cast<int>(cudaErrorInvalidValue);
    dim3 grid(static_cast<uint>((n + 255) / 256));
    mul_sigmoid_kernel<<<grid, 256, 0, stream>>>(a, b, y, n);
    return static_cast<int>(cudaGetLastError());
}

__global__ void scale_2sigmoid_kernel(const float* x, float* y, int n, float s) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    y[i] = 2.0f * sigmoid_f(x[i] * s);
}
extern "C" int mmh3_cuda_scale_2sigmoid(const float* x, float* y, int n, float s, cudaStream_t stream) {
    if (n <= 0) return static_cast<int>(cudaErrorInvalidValue);
    dim3 grid(static_cast<uint>((n + 255) / 256));
    scale_2sigmoid_kernel<<<grid, 256, 0, stream>>>(x, y, n, s);
    return static_cast<int>(cudaGetLastError());
}

// Block-per-row RMSNorm (replaces the thread-per-row kernel for the small
// row counts of decode: HC grouped norm has 4 rows of 2048, where one
// thread per row wastes the whole block).
__global__ void rms_norm_par_kernel(const float* x, const float* gamma, float* y,
                                    int cols, int hc, float eps) {
    __shared__ float red[8];
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const float* xr = x + static_cast<size_t>(r) * cols;
    float* yr = y + static_cast<size_t>(r) * cols;
    const float* g = gamma + static_cast<size_t>(r % hc) * cols;
    float ss = 0.0f;
    for (int i = tid; i < cols; i += 256) ss += xr[i] * xr[i];
    // block reduce (8 warps)
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        ss += __shfl_down_sync(0xffffffffu, ss, offset);
    }
    if ((tid % 32) == 0) red[tid / 32] = ss;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? red[tid] : 0.0f;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            v += __shfl_down_sync(0xffffffffu, v, offset);
        }
        if (tid == 0) red[0] = v;
    }
    __syncthreads();
    const float scale = rsqrtf(red[0] / static_cast<float>(cols) + eps);
    for (int i = tid; i < cols; i += 256) yr[i] = xr[i] * scale * g[i];
}

extern "C" int mmh3_cuda_rms_norm_par(const float* x, const float* gamma, float* y,
                                      int rows, int cols, int hc, float eps, cudaStream_t stream) {
    if (rows <= 0 || cols <= 0 || hc <= 0) return static_cast<int>(cudaErrorInvalidValue);
    rms_norm_par_kernel<<<static_cast<uint>(rows), 256, 0, stream>>>(x, gamma, y, cols, hc, eps);
    return static_cast<int>(cudaGetLastError());
}

// Block-per-row RMSNormGated (SSM output norm, 32 rows of 128).
__global__ void rms_gate_par_kernel(const float* x, const float* gamma, const float* z,
                                    float* y, int cols, float eps) {
    __shared__ float red[8];
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const float* xr = x + static_cast<size_t>(r) * cols;
    const float* zr = z + static_cast<size_t>(r) * cols;
    float* yr = y + static_cast<size_t>(r) * cols;
    float ss = 0.0f;
    for (int i = tid; i < cols; i += 256) ss += xr[i] * xr[i];
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        ss += __shfl_down_sync(0xffffffffu, ss, offset);
    }
    if ((tid % 32) == 0) red[tid / 32] = ss;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? red[tid] : 0.0f;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            v += __shfl_down_sync(0xffffffffu, v, offset);
        }
        if (tid == 0) red[0] = v;
    }
    __syncthreads();
    const float scale = rsqrtf(red[0] / static_cast<float>(cols) + eps);
    for (int i = tid; i < cols; i += 256) {
        yr[i] = xr[i] * scale * gamma[i] * sigmoid_f(zr[i]);
    }
}

extern "C" int mmh3_cuda_rms_gate_par(const float* x, const float* gamma, const float* z,
                                      float* y, int rows, int cols, float eps, cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) return static_cast<int>(cudaErrorInvalidValue);
    rms_gate_par_kernel<<<static_cast<uint>(rows), 256, 0, stream>>>(x, gamma, z, y, cols, eps);
    return static_cast<int>(cudaGetLastError());
}

// --- QSA indexer ------------------------------------------------------------
// Pooled group keys: mean of `ratio` raw keys -> folded RMSNorm -> RoPE at
// the group's first position. One block (256 threads) per group; only
// newly completed groups are launched during decode.
__global__ void indexer_pool_kernel(const float* raw, float* pooled,
                                    const float* gamma, int start_group,
                                    int ratio, int dim, int rot_dim,
                                    float log_theta, float eps) {
    __shared__ float red[8];
    __shared__ float vals[256];
    const int g = start_group + blockIdx.x;
    const int tid = threadIdx.x;
    float mean = 0.0f;
    if (tid < dim) {
        float s = 0.0f;
        for (int r = 0; r < ratio; ++r) {
            s += raw[static_cast<size_t>((g * ratio + r) * dim + tid)] / static_cast<float>(ratio);
        }
        mean = s;
        vals[tid] = mean;
    }
    __syncthreads();
    float ss = (tid < dim) ? mean * mean : 0.0f;
    ss = block_reduce_sum(ss, red);
    const float scale = rsqrtf(ss / static_cast<float>(dim) + eps);
    if (tid < dim) vals[tid] = mean * scale * gamma[tid];
    __syncthreads();
    const int half = rot_dim / 2;
    float* out = pooled + static_cast<size_t>(g) * dim;
    if (tid < half) {
        const float freq = expf(-log_theta * (2.0f * static_cast<float>(tid) / static_cast<float>(rot_dim)));
        const float angle = static_cast<float>(g * ratio) * freq;
        const float c = cosf(angle);
        const float s = sinf(angle);
        const float a = vals[tid];
        const float b = vals[tid + half];
        out[tid] = a * c - b * s;
        out[tid + half] = a * s + b * c;
    } else if (tid >= rot_dim && tid < dim) {
        out[tid] = vals[tid];
    }
}

extern "C" int mmh3_cuda_indexer_pool(const float* raw, float* pooled,
                                      const float* gamma, int start_group, int groups,
                                      int ratio, int dim, int rot_dim, float theta,
                                      float eps, cudaStream_t stream) {
    if (groups <= 0 || dim <= 0 || dim > 256 || ratio <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    indexer_pool_kernel<<<static_cast<uint>(groups), 256, 0, stream>>>(
        raw, pooled, gamma, start_group, ratio, dim, rot_dim, logf(theta), eps);
    return static_cast<int>(cudaGetLastError());
}

// Per-group indexer scores: sum_h relu(q_h . pooled_g) / sqrt(dim).
// One block per group.
__global__ void indexer_scores_kernel(const float* q, const float* pooled,
                                      float* scores, int heads, int dim) {
    __shared__ float red[8];
    __shared__ float acc_s;
    const int g = blockIdx.x;
    const int tid = threadIdx.x;
    const float* pg = pooled + static_cast<size_t>(g) * dim;
    if (tid == 0) acc_s = 0.0f;
    __syncthreads();
    for (int h = 0; h < heads; ++h) {
        const float* qh = q + h * dim;
        float partial = 0.0f;
        for (int j = tid; j < dim; j += 256) partial += qh[j] * pg[j];
        partial = block_reduce_sum(partial, red);
        if (tid == 0) acc_s += fmaxf(partial, 0.0f);
        __syncthreads();
    }
    if (tid == 0) scores[g] = acc_s / sqrtf(static_cast<float>(dim));
}

extern "C" int mmh3_cuda_indexer_scores(const float* q, const float* pooled,
                                        float* scores, int groups, int heads, int dim,
                                        cudaStream_t stream) {
    if (groups <= 0 || heads <= 0 || dim <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    indexer_scores_kernel<<<static_cast<uint>(groups), 256, 0, stream>>>(
        q, pooled, scores, heads, dim);
    return static_cast<int>(cudaGetLastError());
}

// Router top-k: one block (256 threads), experts <= 256. Softmax in shared
// memory, then 8 iterative argmax passes by thread 0 (prob desc, index asc
// on ties — the same order as the CPU sort). Writes indices (u32) and
// renormalized weights (f32) packed into one 64-byte output buffer.
__global__ void router_topk_kernel(const float* logits, uint32_t* idx_out,
                                   float* w_out, int experts, int topk) {
    __shared__ float sdata[256];
    __shared__ float red[8];
    __shared__ int red_i[8];
    __shared__ int sel_idx[16];
    __shared__ float sel_prob[16];
    const int tid = threadIdx.x;
    float v = (tid < experts) ? logits[tid] : -INFINITY;
    sdata[tid] = v;
    __syncthreads();
    float mx = v;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, offset));
    }
    if ((tid % 32) == 0) red[tid / 32] = mx;
    __syncthreads();
    if (tid < 32) {
        float mm = (tid < 8) ? red[tid] : -INFINITY;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            mm = fmaxf(mm, __shfl_down_sync(0xffffffffu, mm, offset));
        }
        if (tid == 0) red[0] = mm;
    }
    __syncthreads();
    mx = red[0];
    float e = (tid < experts) ? expf(v - mx) : 0.0f;
    sdata[tid] = e;
    __syncthreads();
    float sum = e;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    }
    if ((tid % 32) == 0) red[tid / 32] = sum;
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
        for (int i = 0; i < 8; ++i) total += red[i];
        const float inv = (total > 0.0f) ? (1.0f / total) : 0.0f;
        for (int i = 0; i < experts; ++i) sdata[i] *= inv;
    }
    __syncthreads();
    // Parallel iterative argmax: block-reduce (value desc, index asc).
    float top_sum = 0.0f;
    for (int iter = 0; iter < topk; ++iter) {
        float bv = sdata[tid];
        int bi = tid;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, offset);
            const int oi = __shfl_down_sync(0xffffffffu, bi, offset);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if ((tid % 32) == 0) { red[tid / 32] = bv; red_i[tid / 32] = bi; }
        __syncthreads();
        if (tid < 32) {
            float wv = (tid < 8) ? red[tid] : -1.0f;
            int wi = (tid < 8) ? red_i[tid] : 0x7fffffff;
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, wv, offset);
                const int oi = __shfl_down_sync(0xffffffffu, wi, offset);
                if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
            }
            if (tid == 0) { red[0] = wv; red_i[0] = wi; }
        }
        __syncthreads();
        if (tid == 0) {
            sel_idx[iter] = red_i[0];
            sel_prob[iter] = red[0];
            top_sum += red[0];
            sdata[red_i[0]] = -1.0f;
        }
        __syncthreads();
    }
    if (tid == 0) {
        const float inv_top = (top_sum > 0.0f) ? (1.0f / top_sum) : 0.0f;
        for (int k = 0; k < topk; ++k) {
            idx_out[k] = static_cast<uint32_t>(sel_idx[k] < 0 ? 0 : sel_idx[k]);
            w_out[k] = sel_prob[k] * inv_top;
        }
    }
}

extern "C" int mmh3_cuda_router_topk(const float* logits, void* out_buf,
                                     int experts, int topk, cudaStream_t stream) {
    if (experts <= 0 || experts > 256 || topk <= 0 || topk > 16) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    router_topk_kernel<<<1, 256, 0, stream>>>(
        logits, static_cast<uint32_t*>(out_buf),
        reinterpret_cast<float*>(static_cast<uint8_t*>(out_buf) + 64),
        experts, topk);
    return static_cast<int>(cudaGetLastError());
}

// Rope with the position read from device memory (graph-replay safe:
// the host updates the parameter buffer between replays).
__global__ void rope_partial_ind_kernel(float* x, int rows, int dim, int rot_dim,
                                        float log_theta, const uint32_t* pos_ptr) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const int position = static_cast<int>(*pos_ptr);
    float* xr = x + static_cast<size_t>(r) * dim;
    const int half = rot_dim / 2;
    for (int i = 0; i < half; ++i) {
        const float freq = expf(-log_theta * (2.0f * static_cast<float>(i) / static_cast<float>(rot_dim)));
        const float angle = static_cast<float>(position) * freq;
        const float c = cosf(angle);
        const float s = sinf(angle);
        const float a = xr[i];
        const float b = xr[i + half];
        xr[i] = a * c - b * s;
        xr[i + half] = a * s + b * c;
    }
}

extern "C" int mmh3_cuda_rope_partial_ind(float* x, int rows, int dim, int rot_dim,
                                          float theta, const uint32_t* pos_ptr,
                                          cudaStream_t stream) {
    if (rows <= 0 || dim <= 0 || rot_dim <= 0 || rot_dim % 2 != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    dim3 grid(static_cast<uint>((rows + 255) / 256));
    rope_partial_ind_kernel<<<grid, 256, 0, stream>>>(
        x, rows, dim, rot_dim, logf(theta), pos_ptr);
    return static_cast<int>(cudaGetLastError());
}

// dst[*pos_ptr * stride + i] = src[i] (KV/indexer appends inside graphs).
__global__ void copy_at_kernel(const float* src, float* dst,
                               const uint32_t* pos_ptr, int stride, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[static_cast<size_t>(*pos_ptr) * stride + i] = src[i];
}

extern "C" int mmh3_cuda_copy_at(const float* src, float* dst,
                                 const uint32_t* pos_ptr, int stride, int n,
                                 cudaStream_t stream) {
    if (n <= 0) return static_cast<int>(cudaErrorInvalidValue);
    dim3 grid(static_cast<uint>((n + 255) / 256));
    copy_at_kernel<<<grid, 256, 0, stream>>>(src, dst, pos_ptr, stride, n);
    return static_cast<int>(cudaGetLastError());
}

// Indexer pool with group range read from device params; grid is 1 block
// (decode completes at most one group per token). groups value 0 = no-op.
__global__ void indexer_pool_ind_kernel(const float* raw, float* pooled,
                                        const float* gamma,
                                        const uint32_t* start_ptr,
                                        const uint32_t* groups_ptr,
                                        int ratio, int dim, int rot_dim,
                                        float log_theta, float eps) {
    __shared__ float red[8];
    __shared__ float vals[256];
    if (*groups_ptr == 0) return;
    const int g = static_cast<int>(*start_ptr);
    const int tid = threadIdx.x;
    float mean = 0.0f;
    if (tid < dim) {
        float sum = 0.0f;
        for (int r = 0; r < ratio; ++r) {
            sum += raw[static_cast<size_t>((g * ratio + r) * dim + tid)] / static_cast<float>(ratio);
        }
        mean = sum;
        vals[tid] = mean;
    }
    __syncthreads();
    float ss = (tid < dim) ? mean * mean : 0.0f;
    ss = block_reduce_sum(ss, red);
    const float scale = rsqrtf(ss / static_cast<float>(dim) + eps);
    if (tid < dim) vals[tid] = mean * scale * gamma[tid];
    __syncthreads();
    const int half = rot_dim / 2;
    float* out = pooled + static_cast<size_t>(g) * dim;
    if (tid < half) {
        const float freq = expf(-log_theta * (2.0f * static_cast<float>(tid) / static_cast<float>(rot_dim)));
        const float angle = static_cast<float>(g * ratio) * freq;
        const float c = cosf(angle);
        const float sn = sinf(angle);
        const float a = vals[tid];
        const float b = vals[tid + half];
        out[tid] = a * c - b * sn;
        out[tid + half] = a * sn + b * c;
    } else if (tid >= rot_dim && tid < dim) {
        out[tid] = vals[tid];
    }
}

extern "C" int mmh3_cuda_indexer_pool_ind(const float* raw, float* pooled,
                                          const float* gamma,
                                          const uint32_t* start_ptr,
                                          const uint32_t* groups_ptr,
                                          int ratio, int dim, int rot_dim, float theta,
                                          float eps, cudaStream_t stream) {
    if (dim <= 0 || dim > 256 || ratio <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    indexer_pool_ind_kernel<<<1, 256, 0, stream>>>(
        raw, pooled, gamma, start_ptr, groups_ptr, ratio, dim, rot_dim, logf(theta), eps);
    return static_cast<int>(cudaGetLastError());
}

// Indexer scores with the group count read from device memory; launches a
// fixed 4096-block grid (16284-token preallocation bound), extra blocks exit.
__global__ void indexer_scores_ind_kernel(const float* q, const float* pooled,
                                          float* scores, const uint32_t* groups_ptr,
                                          int heads, int dim) {
    __shared__ float red[8];
    __shared__ float acc_s;
    const int g = blockIdx.x;
    if (static_cast<uint32_t>(g) >= *groups_ptr) return;
    const int tid = threadIdx.x;
    const float* pg = pooled + static_cast<size_t>(g) * dim;
    if (tid == 0) acc_s = 0.0f;
    __syncthreads();
    for (int h = 0; h < heads; ++h) {
        const float* qh = q + h * dim;
        float partial = 0.0f;
        for (int j = tid; j < dim; j += 256) partial += qh[j] * pg[j];
        partial = block_reduce_sum(partial, red);
        if (tid == 0) acc_s += fmaxf(partial, 0.0f);
        __syncthreads();
    }
    if (tid == 0) scores[g] = acc_s / sqrtf(static_cast<float>(dim));
}

extern "C" int mmh3_cuda_indexer_scores_ind(const float* q, const float* pooled,
                                            float* scores, const uint32_t* groups_ptr,
                                            int heads, int dim, cudaStream_t stream) {
    if (heads <= 0 || dim <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    indexer_scores_ind_kernel<<<4096, 256, 0, stream>>>(q, pooled, scores, groups_ptr, heads, dim);
    return static_cast<int>(cudaGetLastError());
}

// DeltaNet step v2: block per (head, column split of 32). The [dk, dv]
// state tile for the split lives in shared memory; decay, kv, update and
// output phases run from shared (the v1 kernel was latency-bound on
// strided global accesses with only `heads` blocks of occupancy).
__global__ void delta_step_v2_kernel(float* s, const float* q, const float* k,
                                     const float* v, const float* g, const float* beta,
                                     float* out, int dk, int dv) {
    __shared__ float tile[128 * 32];
    __shared__ float dsh[32];
    __shared__ float red[8];
    const int h = blockIdx.x / 4;
    const int split = blockIdx.x % 4;
    const int col0 = split * 32;
    const int tid = threadIdx.x;
    const float* kh = k + h * dk;
    const float* qh = q + h * dk;
    float* sh = s + static_cast<size_t>(h) * dk * dv;
    const float decay = expf(g[h]);
    // Load + decay the [dk, 32] tile.
    for (int idx = tid; idx < dk * 32; idx += 256) {
        const int j = idx / 32;
        const int c = idx % 32;
        tile[idx] = sh[j * dv + col0 + c] * decay;
    }
    __syncthreads();
    // kv + delta for this split's columns.
    if (tid < 32) {
        float kv = 0.0f;
        for (int j = 0; j < dk; ++j) kv += tile[j * 32 + tid] * kh[j];
        dsh[tid] = (v[h * dv + col0 + tid] - kv) * beta[h];
    }
    __syncthreads();
    // Rank-1 update in shared.
    for (int idx = tid; idx < dk * 32; idx += 256) {
        const int j = idx / 32;
        const int c = idx % 32;
        tile[idx] += kh[j] * dsh[c];
    }
    __syncthreads();
    // Output for this split's columns + write back.
    if (tid < 32) {
        float sum = 0.0f;
        for (int j = 0; j < dk; ++j) sum += tile[j * 32 + tid] * qh[j];
        out[h * dv + col0 + tid] = sum;
    }
    for (int idx = tid; idx < dk * 32; idx += 256) {
        const int j = idx / 32;
        const int c = idx % 32;
        sh[j * dv + col0 + c] = tile[idx];
    }
}

extern "C" int mmh3_cuda_delta_step_v2(float* s, const float* q, const float* k,
                                       const float* v, const float* g, const float* beta,
                                       float* out, int heads, int dk, int dv, cudaStream_t stream) {
    if (heads <= 0 || dk <= 0 || dv <= 0 || dv > 1024 || dk > 128) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (dv % 4 != 0) {
        // Fall back to the v1 kernel for odd shapes.
        delta_step_kernel<<<static_cast<uint>(heads), static_cast<uint>(dv), 0, stream>>>(
            s, q, k, v, g, beta, out, dk, dv);
        return static_cast<int>(cudaGetLastError());
    }
    delta_step_v2_kernel<<<static_cast<uint>(heads * 4), 256, 0, stream>>>(
        s, q, k, v, g, beta, out, dk, dv);
    return static_cast<int>(cudaGetLastError());
}

// Parallel expand_qkv: one block per (kind, head); block-reduced sumsq for
// the l2norm, strided writes. Replaces 96 serial threads.
__global__ void expand_qkv_par_kernel(const float* x, float* q, float* k, float* v,
                                      int key_heads, int value_heads, int head_k, int head_v) {
    __shared__ float red[8];
    const int idx = blockIdx.x;
    const int tid = threadIdx.x;
    const int k_off = key_heads * head_k;
    const int v_off = k_off + key_heads * head_k;
    if (idx < value_heads) {
        const int src = (idx % key_heads) * head_k;
        float ss = 0.0f;
        for (int j = tid; j < head_k; j += 256) { const float t = x[src + j]; ss += t * t; }
        ss = block_reduce_sum(ss, red);
        const float scale = rsqrtf(ss + 1e-6f) / sqrtf(static_cast<float>(head_k));
        for (int j = tid; j < head_k; j += 256) q[idx * head_k + j] = x[src + j] * scale;
    } else if (idx < 2 * value_heads) {
        const int h = idx - value_heads;
        const int src = k_off + (h % key_heads) * head_k;
        float ss = 0.0f;
        for (int j = tid; j < head_k; j += 256) { const float t = x[src + j]; ss += t * t; }
        ss = block_reduce_sum(ss, red);
        const float scale = rsqrtf(ss + 1e-6f);
        for (int j = tid; j < head_k; j += 256) k[h * head_k + j] = x[src + j] * scale;
    } else {
        const int h = idx - 2 * value_heads;
        for (int j = tid; j < head_v; j += 256) v[h * head_v + j] = x[v_off + h * head_v + j];
    }
}

extern "C" int mmh3_cuda_expand_qkv_par(const float* x, float* q, float* k, float* v,
                                        int key_heads, int value_heads, int head_k, int head_v,
                                        cudaStream_t stream) {
    int threads = 3 * value_heads;
    if (threads <= 0) return static_cast<int>(cudaErrorInvalidValue);
    expand_qkv_par_kernel<<<static_cast<uint>(threads), 256, 0, stream>>>(
        x, q, k, v, key_heads, value_heads, head_k, head_v);
    return static_cast<int>(cudaGetLastError());
}

// Fused gated mean: y[j] = mean_s( normed[s,j] * sigmoid(gate[s,j]) ).
// Replaces mul_sigmoid + hc_mean (same summation order as both kernels).
__global__ void hc_mean_sigmoid_kernel(const float* normed, const float* gate,
                                       float* y, int hidden, int hc, int tokens) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tokens * hidden) return;
    const int t = i / hidden;
    const int j = i % hidden;
    float sum = 0.0f;
    for (int s = 0; s < hc; ++s) {
        const int off = (t * hc + s) * hidden + j;
        sum += normed[off] * sigmoid_f(gate[off]);
    }
    y[t * hidden + j] = sum / static_cast<float>(hc);
}

extern "C" int mmh3_cuda_hc_mean_sigmoid(const float* normed, const float* gate,
                                         float* y, int hidden, int hc,
                                         cudaStream_t stream) {
    if (hidden <= 0 || hc <= 0) return static_cast<int>(cudaErrorInvalidValue);
    dim3 grid(static_cast<uint>((hidden + 255) / 256));
    hc_mean_sigmoid_kernel<<<grid, 256, 0, stream>>>(normed, gate, y, hidden, hc, 1);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int mmh3_cuda_hc_mean_sigmoid_tok(const float* normed, const float* gate,
                                             float* y, int hidden, int hc, int tokens,
                                             cudaStream_t stream) {
    if (hidden <= 0 || hc <= 0 || tokens <= 0) return static_cast<int>(cudaErrorInvalidValue);
    dim3 grid(static_cast<uint>((tokens * hidden + 255) / 256));
    hc_mean_sigmoid_kernel<<<grid, 256, 0, stream>>>(normed, gate, y, hidden, hc, tokens);
    return static_cast<int>(cudaGetLastError());
}

// Fused hc_combine + grouped RMSNorm: wide[s,j] += out[j]*inject[s] (in
// place), then normed[s,j] = wide[s,j]*rsqrt(mean_s(wide[s,:]^2)+eps)*gamma[s,j].
// One block (256 threads) per stream row; combined values are recomputed
// from L1 in the second pass (no register array assumptions on hidden).
__global__ void hc_combine_norm_kernel(float* wide, const float* out,
                                       const float* inject, const float* gamma,
                                       float* normed, int hidden, int hc, float eps) {
    __shared__ float red[8];
    const int t = blockIdx.x / hc;
    const int s = blockIdx.x % hc;
    const int tid = threadIdx.x;
    wide += static_cast<size_t>(t) * hc * hidden;
    out += static_cast<size_t>(t) * hidden;
    inject += static_cast<size_t>(t) * hc;
    normed += static_cast<size_t>(t) * hc * hidden;
    float* wrow = wide + static_cast<size_t>(s) * hidden;
    const float inj = inject[s];
    float ss = 0.0f;
    for (int i = tid * 4; i < hidden; i += 1024) {
        float4 v = *reinterpret_cast<float4*>(wrow + i);
        const float4 o = *reinterpret_cast<const float4*>(out + i);
        v.x += o.x * inj; v.y += o.y * inj; v.z += o.z * inj; v.w += o.w * inj;
        *reinterpret_cast<float4*>(wrow + i) = v;
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    ss = block_reduce_sum(ss, red);
    const float scale = rsqrtf(ss / static_cast<float>(hidden) + eps);
    const float* grow = gamma + static_cast<size_t>(s) * hidden;
    float* nrow = normed + static_cast<size_t>(s) * hidden;
    for (int i = tid * 4; i < hidden; i += 1024) {
        const float4 v = *reinterpret_cast<const float4*>(wrow + i);
        const float4 g = *reinterpret_cast<const float4*>(grow + i);
        float4 r;
        r.x = v.x * scale * g.x; r.y = v.y * scale * g.y;
        r.z = v.z * scale * g.z; r.w = v.w * scale * g.w;
        *reinterpret_cast<float4*>(nrow + i) = r;
    }
}

extern "C" int mmh3_cuda_hc_combine_norm(float* wide, const float* out,
                                         const float* inject, const float* gamma,
                                         float* normed, int hidden, int hc, float eps,
                                         cudaStream_t stream) {
    if (hidden <= 0 || hc <= 0 || hidden % 4 != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    hc_combine_norm_kernel<<<static_cast<uint>(hc), 256, 0, stream>>>(
        wide, out, inject, gamma, normed, hidden, hc, eps);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int mmh3_cuda_hc_combine_norm_tok(float* wide, const float* out,
                                             const float* inject, const float* gamma,
                                             float* normed, int hidden, int hc, int tokens,
                                             float eps, cudaStream_t stream) {
    if (hidden <= 0 || hc <= 0 || hidden % 4 != 0 || tokens <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    hc_combine_norm_kernel<<<static_cast<uint>(hc * tokens), 256, 0, stream>>>(
        wide, out, inject, gamma, normed, hidden, hc, eps);
    return static_cast<int>(cudaGetLastError());
}

// --- Batched-verify helpers ----------------------------------------------------
// RoPE over R*heads rows where row r belongs to token (r/heads) at sequence
// position base_pos + token.
__global__ void rope_partial_seq_kernel(float* x, int rows, int heads, int dim,
                                        int rot_dim, float log_theta, int base_pos) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const int position = base_pos + (heads > 0 ? r / heads : 0);
    float* xr = x + static_cast<size_t>(r) * dim;
    const int half = rot_dim / 2;
    for (int i = 0; i < half; ++i) {
        const float freq = expf(-log_theta * (2.0f * static_cast<float>(i) / static_cast<float>(rot_dim)));
        const float angle = static_cast<float>(position) * freq;
        const float c = cosf(angle);
        const float s = sinf(angle);
        const float a = xr[i];
        const float b = xr[i + half];
        xr[i] = a * c - b * s;
        xr[i + half] = a * s + b * c;
    }
}

extern "C" int mmh3_cuda_rope_partial_seq(float* x, int rows, int heads, int dim,
                                          int rot_dim, float theta, int base_pos,
                                          cudaStream_t stream) {
    if (rows <= 0 || dim <= 0 || rot_dim <= 0 || rot_dim % 2 != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    dim3 grid(static_cast<uint>((rows + 255) / 256));
    rope_partial_seq_kernel<<<grid, 256, 0, stream>>>(
        x, rows, heads, dim, rot_dim, logf(theta), base_pos);
    return static_cast<int>(cudaGetLastError());
}

// dst[(base_pos+t)*dst_stride + i] = src[t*src_stride + i] for t in [0,R).
__global__ void copy_at_seq_kernel(const float* src, int src_stride, float* dst,
                                   int dst_stride, int base_pos, int n, int R) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= R * n) return;
    const int t = idx / n;
    const int i = idx % n;
    dst[static_cast<size_t>(base_pos + t) * dst_stride + i] =
        src[static_cast<size_t>(t) * src_stride + i];
}

extern "C" int mmh3_cuda_copy_at_seq(const float* src, int src_stride, float* dst,
                                     int dst_stride, int base_pos, int n, int R,
                                     cudaStream_t stream) {
    if (n <= 0 || R <= 0) return static_cast<int>(cudaErrorInvalidValue);
    dim3 grid(static_cast<uint>((R * n + 255) / 256));
    copy_at_seq_kernel<<<grid, 256, 0, stream>>>(
        src, src_stride, dst, dst_stride, base_pos, n, R);
    return static_cast<int>(cudaGetLastError());
}

// wide[t, s, j] = emb[t, j] for all streams s.
__global__ void embed_broadcast_batch_kernel(const float* emb, float* wide,
                                             int streams, int hidden, int R) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= R * streams * hidden) return;
    const int t = i / (streams * hidden);
    const int j = i % hidden;
    wide[i] = emb[static_cast<size_t>(t) * hidden + j];
}

extern "C" int mmh3_cuda_embed_broadcast_batch(const float* emb, float* wide,
                                               int streams, int hidden, int R,
                                               cudaStream_t stream) {
    if (streams <= 0 || hidden <= 0 || R <= 0) return static_cast<int>(cudaErrorInvalidValue);
    dim3 grid(static_cast<uint>((R * streams * hidden + 255) / 256));
    embed_broadcast_batch_kernel<<<grid, 256, 0, stream>>>(emb, wide, streams, hidden, R);
    return static_cast<int>(cudaGetLastError());
}

// RMSNormGated with z rows strided by token (z for token t, head h lives at
// z + t*z_stride + h*cols); x/y are contiguous R*heads rows.
__global__ void rms_gate_strided_kernel(const float* x, const float* gamma,
                                        const float* z, int z_stride,
                                        float* y, int rows, int heads, int cols,
                                        float eps) {
    __shared__ float red[8];
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const float* xr = x + static_cast<size_t>(r) * cols;
    const float* zr = z + static_cast<size_t>(r / heads) * z_stride
                    + static_cast<size_t>(r % heads) * cols;
    float* yr = y + static_cast<size_t>(r) * cols;
    float ss = 0.0f;
    for (int i = tid; i < cols; i += 256) ss += xr[i] * xr[i];
    ss = block_reduce_sum(ss, red);
    const float scale = rsqrtf(ss / static_cast<float>(cols) + eps);
    for (int i = tid; i < cols; i += 256) {
        yr[i] = xr[i] * scale * gamma[i] * sigmoid_f(zr[i]);
    }
}

extern "C" int mmh3_cuda_rms_gate_strided(const float* x, const float* gamma,
                                          const float* z, int z_stride,
                                          float* y, int rows, int heads, int cols,
                                          float eps, cudaStream_t stream) {
    if (rows <= 0 || cols <= 0 || heads <= 0) return static_cast<int>(cudaErrorInvalidValue);
    rms_gate_strided_kernel<<<static_cast<uint>(rows), 256, 0, stream>>>(
        x, gamma, z, z_stride, y, rows, heads, cols, eps);
    return static_cast<int>(cudaGetLastError());
}

// Batched SDPA: block per (token, head); fixed 16384 stride per (token,head)
// segment in both indices (u32) and probs scratch.
__global__ void sdpa_batch_kernel(const float* q, const float* kcache, const float* vcache,
                                  const uint32_t* indices, float* probs, float* out,
                                  const uint32_t* counts_ptr,
                                  int heads, int kv_heads, int dim, int R, float scale) {
    constexpr int CAP = 16384;
    __shared__ float red[8];
    const int t = blockIdx.x / heads;
    const int h = blockIdx.x % heads;
    const int tid = threadIdx.x;
    const int count = static_cast<int>(counts_ptr[t]);
    if (t >= R || count <= 0) return;
    const int kv = h / (heads / kv_heads);
    const int dimkv = kv_heads * dim;
    const float* qh = q + static_cast<size_t>(t * heads + h) * dim;
    const uint32_t* idx = indices + static_cast<size_t>(t) * CAP;
    float* pr = probs + static_cast<size_t>(t * heads + h) * CAP;
    for (int p = 0; p < count; ++p) {
        const float* kr = kcache + static_cast<size_t>(idx[p]) * dimkv + kv * dim;
        float partial = 0.0f;
        for (int j = tid; j < dim; j += 256) partial += qh[j] * kr[j];
        partial = block_reduce_sum(partial, red);
        if (tid == 0) pr[p] = partial * scale;
        __syncthreads();
    }
    float my_max = -INFINITY;
    for (int p = tid; p < count; p += 256) my_max = fmaxf(my_max, pr[p]);
    const float mx = block_reduce_max(my_max, red);
    float my_sum = 0.0f;
    for (int p = tid; p < count; p += 256) {
        const float e = (pr[p] == -INFINITY) ? 0.0f : expf(pr[p] - mx);
        pr[p] = e;
        my_sum += e;
    }
    const float sum = block_reduce_sum(my_sum, red);
    const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (int p = tid; p < count; p += 256) pr[p] *= inv;
    __syncthreads();
    for (int j = tid; j < dim; j += 256) {
        float acc = 0.0f;
        for (int p = 0; p < count; ++p) {
            acc += pr[p] * vcache[static_cast<size_t>(idx[p]) * dimkv + kv * dim + j];
        }
        out[static_cast<size_t>(t * heads + h) * dim + j] = acc;
    }
}

extern "C" int mmh3_cuda_sdpa_batch(const float* q, const float* kcache, const float* vcache,
                                    const uint32_t* indices, float* probs, float* out,
                                    const uint32_t* counts_ptr,
                                    int heads, int kv_heads, int dim, int R, float scale,
                                    cudaStream_t stream) {
    if (heads <= 0 || kv_heads <= 0 || dim <= 0 || R <= 0 || R > 4 || heads % kv_heads != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    sdpa_batch_kernel<<<static_cast<uint>(R * heads), 256, 0, stream>>>(
        q, kcache, vcache, indices, probs, out, counts_ptr, heads, kv_heads, dim, R, scale);
    return static_cast<int>(cudaGetLastError());
}

// Indirect variants (base position read from device params; graph-safe).
__global__ void rope_partial_seq_ind_kernel(float* x, int rows, int heads, int dim,
                                            int rot_dim, float log_theta,
                                            const uint32_t* base_ptr) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const int position = static_cast<int>(*base_ptr) + (heads > 0 ? r / heads : 0);
    float* xr = x + static_cast<size_t>(r) * dim;
    const int half = rot_dim / 2;
    for (int i = 0; i < half; ++i) {
        const float freq = expf(-log_theta * (2.0f * static_cast<float>(i) / static_cast<float>(rot_dim)));
        const float angle = static_cast<float>(position) * freq;
        const float c = cosf(angle);
        const float s = sinf(angle);
        const float a = xr[i];
        const float b = xr[i + half];
        xr[i] = a * c - b * s;
        xr[i + half] = a * s + b * c;
    }
}

extern "C" int mmh3_cuda_rope_partial_seq_ind(float* x, int rows, int heads, int dim,
                                             int rot_dim, float theta,
                                             const uint32_t* base_ptr,
                                             cudaStream_t stream) {
    if (rows <= 0 || dim <= 0 || rot_dim <= 0 || rot_dim % 2 != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    dim3 grid(static_cast<uint>((rows + 255) / 256));
    rope_partial_seq_ind_kernel<<<grid, 256, 0, stream>>>(
        x, rows, heads, dim, rot_dim, logf(theta), base_ptr);
    return static_cast<int>(cudaGetLastError());
}

__global__ void copy_at_seq_ind_kernel(const float* src, int src_stride, float* dst,
                                       int dst_stride, const uint32_t* base_ptr,
                                       int n, int R) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= R * n) return;
    const int t = idx / n;
    const int i = idx % n;
    dst[static_cast<size_t>(*base_ptr + t) * dst_stride + i] =
        src[static_cast<size_t>(t) * src_stride + i];
}

extern "C" int mmh3_cuda_copy_at_seq_ind(const float* src, int src_stride, float* dst,
                                         int dst_stride, const uint32_t* base_ptr,
                                         int n, int R, cudaStream_t stream) {
    if (n <= 0 || R <= 0) return static_cast<int>(cudaErrorInvalidValue);
    dim3 grid(static_cast<uint>((R * n + 255) / 256));
    copy_at_seq_ind_kernel<<<grid, 256, 0, stream>>>(
        src, src_stride, dst, dst_stride, base_ptr, n, R);
    return static_cast<int>(cudaGetLastError());
}
