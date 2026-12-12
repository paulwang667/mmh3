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
                            int heads, int kv_heads, int dim, int count, float scale) {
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
                              int heads, int kv_heads, int dim, int count, float scale,
                              cudaStream_t stream) {
    if (heads <= 0 || kv_heads <= 0 || dim <= 0 || count < 0 || count > 65536) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (count == 0) return 0;
    sdpa_kernel<<<static_cast<uint>(heads), 256, 0, stream>>>(
        q, kcache, vcache, indices, probs, out, heads, kv_heads, dim, count, scale);
    return static_cast<int>(cudaGetLastError());
}
