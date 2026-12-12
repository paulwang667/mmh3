// Fused quantized expert kernels for MoE inference.
//
// Ports of the Metal kernels in mmh3-metal's ops.metal (q4k_matvec,
// q4k_swiglu, q8_0_matvec), one thread per output row, dequantizing GGUF
// block-quants in-shader. Byte layouts must match mmh3-moe's dequant.rs
// (llama.cpp ggml-quants.c): Q4_K blocks are 144 bytes per 256 values
// (f16 d, f16 dmin, 12 scale bytes, 128 nibble bytes); Q8_0 blocks are
// 34 bytes per 32 values (f16 d + 32 signed bytes).
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cuda_pipeline.h>
#include <cstdlib>

static bool mmh3_v5_enabled();

static __device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + expf(-x));
}

// Warp-per-row matvec kernels (defined at the end of this file).
__global__ void q4k_matvec_warp_kernel(const uint8_t* w, const float* x, float* y, int rows, int cols);
__global__ void q5k_matvec_warp_kernel(const uint8_t* w, const float* x, float* y, int rows, int cols);
__global__ void q6k_matvec_warp_kernel(const uint8_t* w, const float* x, float* y, int rows, int cols);
__global__ void q8_0_matvec_warp_kernel(const uint8_t* w, const float* x, float* y, int rows, int cols);
__global__ void f32_matvec_warp_kernel(const float* w, const float* x, float* y, int rows, int cols);
__global__ void q4k_swiglu_warp_kernel(const uint8_t* gate, const uint8_t* up, const float* x, float* y, int rows, int cols);
__global__ void q4k_bpr_kernel(const uint8_t* w, const float* x, float* y, int rows, int cols);
__global__ void f32_bpr_kernel(const float* w, const float* x, float* y, int rows, int cols);
__global__ void q5k_bpr_kernel(const uint8_t* w, const float* x, float* y, int rows, int cols);
__global__ void q6k_bpr_kernel(const uint8_t* w, const float* x, float* y, int rows, int cols);
__global__ void q8_0_bpr_kernel(const uint8_t* w, const float* x, float* y, int rows, int cols, int epilogue, float escale);
__global__ void q8_0_cp_bpr_kernel(const uint8_t* w, const float* x, float* y, int rows, int cols, int epilogue, float escale);
__global__ void q4k_matvec_v3_kernel(const uint8_t* w, const float* x, float* y, int rows, int cols);
__global__ void q5k_matvec_v3_kernel(const uint8_t* w, const float* x, float* y, int rows, int cols);
__global__ void q6k_matvec_v3_kernel(const uint8_t* w, const float* x, float* y, int rows, int cols);

static __device__ __forceinline__ float qk_half(const uint8_t* p) {
    return __half2float(reinterpret_cast<const __half*>(p)[0]);
}

static __device__ __forceinline__ uint2 q4k_scale_min(uint j, const uint8_t* q) {
    if (j < 4) {
        return make_uint2(q[j] & 63, q[j + 4] & 63);
    }
    uint s = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
    uint m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    return make_uint2(s, m);
}

// SUM over one Q4_K row: sum_i dequant(w[r,i]) * x[i].
static __device__ __forceinline__ float q4k_row_dot(const uint8_t* w, uint r,
                                                    const float* x, uint blocks) {
    float sum = 0.0f;
    for (uint b = 0; b < blocks; ++b) {
        const uint8_t* blk = w + (static_cast<size_t>(r) * blocks + b) * 144;
        const float d = qk_half(blk);
        const float dmin = qk_half(blk + 2);
        const uint8_t* scales = blk + 4;
        const uint8_t* qs = blk + 16;
        const uint base = b * 256;
        for (uint sub = 0; sub < 4; ++sub) {
            const uint2 sm1 = q4k_scale_min(2 * sub, scales);
            const uint2 sm2 = q4k_scale_min(2 * sub + 1, scales);
            const float d1 = d * static_cast<float>(sm1.x);
            const float w1 = dmin * static_cast<float>(sm1.y);
            const float d2 = d * static_cast<float>(sm2.x);
            const float w2 = dmin * static_cast<float>(sm2.y);
            for (uint i = 0; i < 32; ++i) {
                const uint8_t byte = qs[sub * 32 + i];
                sum += (d1 * static_cast<float>(byte & 0xF) - w1) * x[base + sub * 64 + i];
                sum += (d2 * static_cast<float>(byte >> 4) - w2) * x[base + sub * 64 + 32 + i];
            }
        }
    }
    return sum;
}

__global__ void q4k_matvec_kernel(const uint8_t* w, const float* x, float* y,
                                  int rows, int cols) {
    uint r = blockIdx.x * blockDim.x + threadIdx.x;
    if (static_cast<int>(r) >= rows) return;
    y[r] = q4k_row_dot(w, r, x, static_cast<uint>(cols) / 256);
}

// Fused gate+up SwiGLU: y[r] = silu(dot(gate_r, x)) * dot(up_r, x).
__global__ void q4k_swiglu_kernel(const uint8_t* gate, const uint8_t* up,
                                  const float* x, float* y, int rows, int cols) {
    uint r = blockIdx.x * blockDim.x + threadIdx.x;
    if (static_cast<int>(r) >= rows) return;
    const uint blocks = static_cast<uint>(cols) / 256;
    const float g = q4k_row_dot(gate, r, x, blocks);
    const float u = q4k_row_dot(up, r, x, blocks);
    y[r] = (g / (1.0f + expf(-g))) * u;
}

static __device__ __forceinline__ int q8_0_sbyte(uint8_t b) {
    return static_cast<int>(static_cast<int8_t>(b));
}

// Q8_0 row dot with the CPU `dot_row` reduction order (per-block f16 scale
// applied after four partial sums), matching dequant.rs.
static __device__ __forceinline__ float q8_0_row_dot(const uint8_t* w, uint r,
                                                     const float* x, uint blocks) {
    const uint8_t* row = w + static_cast<size_t>(r) * blocks * 34;
    float sum = 0.0f;
    for (uint b = 0; b < blocks; ++b) {
        const uint8_t* blk = row + b * 34;
        const float d = qk_half(blk);
        const uint base = b * 32;
        const uint8_t* v = blk + 2;
        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
        for (uint j = 0; j < 8; ++j) {
            const uint at = j * 4;
            p0 += static_cast<float>(q8_0_sbyte(v[at])) * x[base + at];
            p1 += static_cast<float>(q8_0_sbyte(v[at + 1])) * x[base + at + 1];
            p2 += static_cast<float>(q8_0_sbyte(v[at + 2])) * x[base + at + 2];
            p3 += static_cast<float>(q8_0_sbyte(v[at + 3])) * x[base + at + 3];
        }
        sum += d * ((p0 + p1) + (p2 + p3));
    }
    return sum;
}

__global__ void q8_0_matvec_kernel(const uint8_t* w, const float* x, float* y,
                                   int rows, int cols) {
    uint r = blockIdx.x * blockDim.x + threadIdx.x;
    if (static_cast<int>(r) >= rows) return;
    y[r] = q8_0_row_dot(w, r, x, static_cast<uint>(cols) / 32);
}

// y[i] = silu(a[i]) * b[i], elementwise (the unfused half of a Q8_0 FFN).
__global__ void swiglu_kernel(const float* a, const float* b, float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = a[i];
    y[i] = (g / (1.0f + expf(-g))) * b[i];
}

// acc[i] += w * y[i].
__global__ void axpy_kernel(float* acc, const float* y, float w, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    acc[i] += w * y[i];
}

extern "C" int mmh3_cuda_q4k_matvec(const void* w, const float* x, float* y,
                                    int rows, int cols, cudaStream_t stream) {
    if (rows <= 0 || cols % 256 != 0) return static_cast<int>(cudaErrorInvalidValue);
    q4k_bpr_kernel<<<static_cast<uint>(rows), 256, 0, stream>>>(
        static_cast<const uint8_t*>(w), x, y, rows, cols);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int mmh3_cuda_q4k_swiglu(const void* gate, const void* up, const float* x,
                                    float* y, int rows, int cols, cudaStream_t stream) {
    if (rows <= 0 || cols % 256 != 0) return static_cast<int>(cudaErrorInvalidValue);
    dim3 grid(static_cast<uint>((rows + 7) / 8));
    q4k_swiglu_warp_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const uint8_t*>(gate), static_cast<const uint8_t*>(up), x, y, rows, cols);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int mmh3_cuda_q8_0_matvec(const void* w, const float* x, float* y,
                                     int rows, int cols, cudaStream_t stream) {
    if (rows <= 0 || cols % 32 != 0) return static_cast<int>(cudaErrorInvalidValue);
    if (cols <= 256) {
        dim3 grid(static_cast<uint>((rows + 7) / 8));
        q8_0_matvec_warp_kernel<<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t*>(w), x, y, rows, cols);
    } else if (mmh3_v5_enabled() && cols % 1024 == 0) {
        q8_0_cp_bpr_kernel<<<static_cast<uint>(rows), 256, 0, stream>>>(
            static_cast<const uint8_t*>(w), x, y, rows, cols, 0, 0.0f);
    } else {
        q8_0_bpr_kernel<<<static_cast<uint>(rows), 256, 0, stream>>>(
            static_cast<const uint8_t*>(w), x, y, rows, cols, 0, 0.0f);
    }
    return static_cast<int>(cudaGetLastError());
}

extern "C" int mmh3_cuda_q8_0_matvec_epi(const uint8_t* w, const float* x, float* y,
                                         int rows, int cols, int epilogue, float escale,
                                         cudaStream_t stream) {
    if (rows <= 0 || cols <= 0 || cols % 32 != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (mmh3_v5_enabled() && cols % 1024 == 0) {
        q8_0_cp_bpr_kernel<<<static_cast<uint>(rows), 256, 0, stream>>>(
            w, x, y, rows, cols, epilogue, escale);
    } else {
        q8_0_bpr_kernel<<<static_cast<uint>(rows), 256, 0, stream>>>(
            w, x, y, rows, cols, epilogue, escale);
    }
    return static_cast<int>(cudaGetLastError());
}

extern "C" int mmh3_cuda_swiglu(const float* a, const float* b, float* y,
                                int n, cudaStream_t stream) {
    if (n <= 0) return static_cast<int>(cudaErrorInvalidValue);
    dim3 grid(static_cast<uint>((n + 255) / 256));
    swiglu_kernel<<<grid, 256, 0, stream>>>(a, b, y, n);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int mmh3_cuda_axpy(float* acc, const float* y, float w,
                              int n, cudaStream_t stream) {
    if (n <= 0) return static_cast<int>(cudaErrorInvalidValue);
    dim3 grid(static_cast<uint>((n + 255) / 256));
    axpy_kernel<<<grid, 256, 0, stream>>>(acc, y, w, n);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int mmh3_cuda_memset_async(void* ptr, int value, size_t bytes, cudaStream_t stream) {
    return static_cast<int>(cudaMemsetAsync(ptr, value, bytes, stream));
}

// Q5_K row dot (176-byte blocks; mirrors llama.cpp dequantize_row_q5_K
// term order: low nibble + 16 * high bit from qh).
static __device__ __forceinline__ float q5k_row_dot(const uint8_t* w, uint r,
                                                    const float* x, uint blocks) {
    float sum = 0.0f;
    for (uint b = 0; b < blocks; ++b) {
        const uint8_t* blk = w + (static_cast<size_t>(r) * blocks + b) * 176;
        const float d = qk_half(blk);
        const float dmin = qk_half(blk + 2);
        const uint8_t* scales = blk + 4;
        const uint8_t* qh = blk + 16;
        const uint8_t* qs = blk + 48;
        const uint base = b * 256;
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (uint sub = 0; sub < 4; ++sub) {
            const uint2 sm1 = q4k_scale_min(is, scales);
            const uint2 sm2 = q4k_scale_min(is + 1, scales);
            const float d1 = d * static_cast<float>(sm1.x);
            const float m1 = dmin * static_cast<float>(sm1.y);
            const float d2 = d * static_cast<float>(sm2.x);
            const float m2 = dmin * static_cast<float>(sm2.y);
            for (uint l = 0; l < 32; ++l) {
                const uint8_t byte = qs[sub * 32 + l];
                sum += (d1 * (static_cast<float>(byte & 0xF) + (qh[l] & u1 ? 16.0f : 0.0f)) - m1) * x[base + sub * 64 + l];
                sum += (d2 * (static_cast<float>(byte >> 4) + (qh[l] & u2 ? 16.0f : 0.0f)) - m2) * x[base + sub * 64 + 32 + l];
            }
            is += 2;
            u1 = static_cast<uint8_t>(u1 << 2);
            u2 = static_cast<uint8_t>(u2 << 2);
        }
    }
    return sum;
}

__global__ void q5k_matvec_kernel(const uint8_t* w, const float* x, float* y,
                                  int rows, int cols) {
    uint r = blockIdx.x * blockDim.x + threadIdx.x;
    if (static_cast<int>(r) >= rows) return;
    y[r] = q5k_row_dot(w, r, x, static_cast<uint>(cols) / 256);
}

extern "C" int mmh3_cuda_q5k_matvec(const void* w, const float* x, float* y,
                                    int rows, int cols, cudaStream_t stream) {
    if (rows <= 0 || cols % 256 != 0) return static_cast<int>(cudaErrorInvalidValue);
    q5k_bpr_kernel<<<static_cast<uint>(rows), 256, 0, stream>>>(
        static_cast<const uint8_t*>(w), x, y, rows, cols);
    return static_cast<int>(cudaGetLastError());
}

// Q6_K row dot (210-byte blocks; scales are signed int8, values offset -32).
static __device__ __forceinline__ float q6k_row_dot(const uint8_t* w, uint r,
                                                    const float* x, uint blocks) {
    float sum = 0.0f;
    for (uint b = 0; b < blocks; ++b) {
        const uint8_t* blk = w + (static_cast<size_t>(r) * blocks + b) * 210;
        const float d = qk_half(blk + 208);
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128;
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
        const uint base = b * 256;
        for (uint half = 0; half < 2; ++half) {
            const uint8_t* ql_h = ql + half * 64;
            const uint8_t* qh_h = qh + half * 32;
            const int8_t* sc_h = sc + half * 8;
            for (uint l = 0; l < 32; ++l) {
                const uint is = l / 16;
                const int q1 = static_cast<int>(static_cast<int8_t>((ql_h[l] & 0xF) | (((qh_h[l] >> 0) & 3) << 4))) - 32;
                const int q2 = static_cast<int>(static_cast<int8_t>((ql_h[l + 32] & 0xF) | (((qh_h[l] >> 2) & 3) << 4))) - 32;
                const int q3 = static_cast<int>(static_cast<int8_t>((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 3) << 4))) - 32;
                const int q4 = static_cast<int>(static_cast<int8_t>((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 3) << 4))) - 32;
                const uint xb = base + half * 128 + l;
                sum += d * static_cast<float>(sc_h[is]) * static_cast<float>(q1) * x[xb];
                sum += d * static_cast<float>(sc_h[is + 2]) * static_cast<float>(q2) * x[xb + 32];
                sum += d * static_cast<float>(sc_h[is + 4]) * static_cast<float>(q3) * x[xb + 64];
                sum += d * static_cast<float>(sc_h[is + 6]) * static_cast<float>(q4) * x[xb + 96];
            }
        }
    }
    return sum;
}

__global__ void q6k_matvec_kernel(const uint8_t* w, const float* x, float* y,
                                  int rows, int cols) {
    uint r = blockIdx.x * blockDim.x + threadIdx.x;
    if (static_cast<int>(r) >= rows) return;
    y[r] = q6k_row_dot(w, r, x, static_cast<uint>(cols) / 256);
}

extern "C" int mmh3_cuda_q6k_matvec(const void* w, const float* x, float* y,
                                    int rows, int cols, cudaStream_t stream) {
    if (rows <= 0 || cols % 256 != 0) return static_cast<int>(cudaErrorInvalidValue);
    q6k_bpr_kernel<<<static_cast<uint>(rows), 256, 0, stream>>>(
        static_cast<const uint8_t*>(w), x, y, rows, cols);
    return static_cast<int>(cudaGetLastError());
}

// Plain f32 matvec (router and other unquantized dense matrices kept on
// device by the hybrid dense-GPU path): one thread per output row.
__global__ void f32_matvec_kernel(const float* w, const float* x, float* y,
                                  int rows, int cols) {
    uint r = blockIdx.x * blockDim.x + threadIdx.x;
    if (static_cast<int>(r) >= rows) return;
    const float* row = w + static_cast<size_t>(r) * cols;
    float sum = 0.0f;
    for (uint i = 0; i < static_cast<uint>(cols); ++i) {
        sum += row[i] * x[i];
    }
    y[r] = sum;
}

extern "C" int mmh3_cuda_f32_matvec(const float* w, const float* x, float* y,
                                    int rows, int cols, cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) return static_cast<int>(cudaErrorInvalidValue);
    f32_bpr_kernel<<<static_cast<uint>(rows), 256, 0, stream>>>(w, x, y, rows, cols);
    return static_cast<int>(cudaGetLastError());
}

// Warp-per-row matvec kernels: one warp computes each output row with
// coalesced weight/activation reads and a shuffle reduction. The naive
// one-thread-per-row kernels above leave most of the memory bandwidth
// unused (each thread serially streams a whole row with strided warp
// accesses). Block = 8 warps = 8 rows.

static __device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

// Dequantized element `i` of Q4_K row `r` (block b = i/256, in-block j).
static __device__ __forceinline__ float q4k_elem(const uint8_t* blk, uint j) {
    const float d = qk_half(blk);
    const float dmin = qk_half(blk + 2);
    const uint8_t* scales = blk + 4;
    const uint8_t* qs = blk + 16;
    const uint sub = j / 64;
    const uint within = j % 64;
    const uint2 sm = q4k_scale_min(2 * sub + (within >= 32 ? 1 : 0), scales);
    const float scale = d * static_cast<float>(sm.x);
    const float minv = dmin * static_cast<float>(sm.y);
    const uint8_t byte = qs[sub * 32 + (within % 32)];
    const float q = static_cast<float>(within < 32 ? (byte & 0xF) : (byte >> 4));
    return scale * q - minv;
}

__global__ void q4k_matvec_warp_kernel(const uint8_t* w, const float* x, float* y,
                                       int rows, int cols) {
    const uint lane = threadIdx.x % 32;
    const uint warp = threadIdx.x / 32;
    const uint r = blockIdx.x * 8 + warp;
    if (static_cast<int>(r) >= rows) return;
    const uint blocks = static_cast<uint>(cols) / 256;
    const uint8_t* row = w + static_cast<size_t>(r) * blocks * 144;
    float acc = 0.0f;
    for (uint i = lane; i < static_cast<uint>(cols); i += 32) {
        const uint8_t* blk = row + (i / 256) * 144;
        acc += q4k_elem(blk, i % 256) * x[i];
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[r] = acc;
}

__global__ void q5k_matvec_warp_kernel(const uint8_t* w, const float* x, float* y,
                                       int rows, int cols) {
    const uint lane = threadIdx.x % 32;
    const uint warp = threadIdx.x / 32;
    const uint r = blockIdx.x * 8 + warp;
    if (static_cast<int>(r) >= rows) return;
    const uint blocks = static_cast<uint>(cols) / 256;
    const uint8_t* row = w + static_cast<size_t>(r) * blocks * 176;
    float acc = 0.0f;
    for (uint i = lane; i < static_cast<uint>(cols); i += 32) {
        const uint b = i / 256;
        const uint j = i % 256;
        const uint8_t* blk = row + b * 176;
        const uint sub = j / 64;
        const uint within = j % 64;
        const uint2 sm = q4k_scale_min(2 * sub + (within >= 32 ? 1 : 0), blk + 4);
        const float dsub = qk_half(blk) * static_cast<float>(sm.x);
        const float msub = qk_half(blk + 2) * static_cast<float>(sm.y);
        const uint8_t mix = blk[48 + sub * 32 + (within % 32)];
        const uint8_t hi = blk[16 + (within % 32)];
        const uint bit = (within < 32 ? (2 * sub) : (2 * sub + 1));
        const float q = static_cast<float>(within < 32 ? (mix & 0xF) : (mix >> 4))
                      + ((hi >> bit) & 1 ? 16.0f : 0.0f);
        acc += (dsub * q - msub) * x[i];
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[r] = acc;
}

__global__ void q6k_matvec_warp_kernel(const uint8_t* w, const float* x, float* y,
                                       int rows, int cols) {
    const uint lane = threadIdx.x % 32;
    const uint warp = threadIdx.x / 32;
    const uint r = blockIdx.x * 8 + warp;
    if (static_cast<int>(r) >= rows) return;
    const uint blocks = static_cast<uint>(cols) / 256;
    const uint8_t* row = w + static_cast<size_t>(r) * blocks * 210;
    float acc = 0.0f;
    for (uint i = lane; i < static_cast<uint>(cols); i += 32) {
        const uint b = i / 256;
        const uint j = i % 256;
        const uint8_t* blk = row + b * 210;
        const float d = qk_half(blk + 208);
        const uint half = j / 128;
        const uint jj = j % 128;
        const uint8_t* ql = blk + half * 64;
        const uint8_t* qh = blk + 128 + half * 32;
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192 + half * 8);
        const uint l = jj % 32;
        const uint quad = jj / 32;
        const uint is = l / 16;
        uint8_t byte;
        uint hi2;
        if (quad == 0) { byte = ql[l]; hi2 = (qh[l] >> 0) & 3; }
        else if (quad == 1) { byte = ql[l + 32]; hi2 = (qh[l] >> 2) & 3; }
        else if (quad == 2) { byte = ql[l]; hi2 = (qh[l] >> 4) & 3; }
        else { byte = ql[l + 32]; hi2 = (qh[l] >> 6) & 3; }
        const uint lo4 = (quad < 2) ? (byte & 0xF) : (byte >> 4);
        const int q = static_cast<int>(static_cast<int8_t>(lo4 | (hi2 << 4))) - 32;
        acc += d * static_cast<float>(sc[is + 2 * quad]) * static_cast<float>(q) * x[i];
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[r] = acc;
}

__global__ void q8_0_matvec_warp_kernel(const uint8_t* w, const float* x, float* y,
                                        int rows, int cols) {
    const uint lane = threadIdx.x % 32;
    const uint warp = threadIdx.x / 32;
    const uint r = blockIdx.x * 8 + warp;
    if (static_cast<int>(r) >= rows) return;
    const uint blocks = static_cast<uint>(cols) / 32;
    const uint8_t* row = w + static_cast<size_t>(r) * blocks * 34;
    float acc = 0.0f;
    for (uint i = lane; i < static_cast<uint>(cols); i += 32) {
        const uint8_t* blk = row + (i / 32) * 34;
        acc += qk_half(blk) * static_cast<float>(static_cast<int8_t>(blk[2 + (i % 32)])) * x[i];
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[r] = acc;
}

__global__ void f32_matvec_warp_kernel(const float* w, const float* x, float* y,
                                       int rows, int cols) {
    const uint lane = threadIdx.x % 32;
    const uint warp = threadIdx.x / 32;
    const uint r = blockIdx.x * 8 + warp;
    if (static_cast<int>(r) >= rows) return;
    const float* rowptr = w + static_cast<size_t>(r) * cols;
    float acc = 0.0f;
    for (uint i = lane; i < static_cast<uint>(cols); i += 32) {
        acc += rowptr[i] * x[i];
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[r] = acc;
}

// Warp-per-row fused SwiGLU: lane accumulates both gate and up dots over
// its strided elements; one shuffle reduction per dot, lane 0 applies silu.
__global__ void q4k_swiglu_warp_kernel(const uint8_t* gate, const uint8_t* up,
                                       const float* x, float* y, int rows, int cols) {
    const uint lane = threadIdx.x % 32;
    const uint warp = threadIdx.x / 32;
    const uint r = blockIdx.x * 8 + warp;
    if (static_cast<int>(r) >= rows) return;
    const uint blocks = static_cast<uint>(cols) / 256;
    const uint8_t* grow = gate + static_cast<size_t>(r) * blocks * 144;
    const uint8_t* urow = up + static_cast<size_t>(r) * blocks * 144;
    float ag = 0.0f, au = 0.0f;
    for (uint i = lane; i < static_cast<uint>(cols); i += 32) {
        const uint j = i % 256;
        const uint8_t* gb = grow + (i / 256) * 144;
        const uint8_t* ub = urow + (i / 256) * 144;
        const float xi = x[i];
        ag += q4k_elem(gb, j) * xi;
        au += q4k_elem(ub, j) * xi;
    }
    ag = warp_reduce_sum(ag);
    au = warp_reduce_sum(au);
    if (lane == 0) {
        y[r] = (ag / (1.0f + expf(-ag))) * au;
    }
}

// --- Matvec v3 ---------------------------------------------------------------
// Q8_0 block-per-row: 256 threads/row, each thread strides 4-element chunks
// (one scale load per 4 elements, block reduction at the end).
static bool mmh3_v5_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("MMH3_NO_V5");
        return v == nullptr;
    }();
    return on;
}

static __device__ __forceinline__ float bpr_reduce_sum(float v, float* shared) {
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

__global__ void q8_0_bpr_kernel(const uint8_t* w, const float* x, float* y,
                                int rows, int cols, int epilogue, float escale) {
    __shared__ float red[8];
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    if (r >= rows) return;
    const uint blocks = static_cast<uint>(cols) / 32;
    const uint8_t* row = w + static_cast<size_t>(r) * blocks * 34;
    float acc = 0.0f;
    for (int i0 = tid * 4; i0 < cols; i0 += 1024) {
        const uint8_t* blk = row + (static_cast<uint>(i0) >> 5) * 34;
        const int off = i0 & 31;
        const float d = qk_half(blk);
        const float4 xv = *reinterpret_cast<const float4*>(x + i0);
        uint32_t packed;
        __builtin_memcpy(&packed, blk + 2 + off, 4);
        acc += d * (static_cast<float>(static_cast<int8_t>(packed & 0xFF)) * xv.x
                  + static_cast<float>(static_cast<int8_t>((packed >> 8) & 0xFF)) * xv.y
                  + static_cast<float>(static_cast<int8_t>((packed >> 16) & 0xFF)) * xv.z
                  + static_cast<float>(static_cast<int8_t>(packed >> 24)) * xv.w);
    }
    acc = bpr_reduce_sum(acc, red);
    if (tid == 0) {
        if (epilogue == 1) {
            const float t = acc * escale;
            y[r] = t / (1.0f + expf(-t));
        } else if (epilogue == 2) {
            y[r] = 2.0f / (1.0f + expf(-(acc * escale)));
        } else {
            y[r] = acc;
        }
    }
}

// Q4_K warp-per-row v3: each lane processes 8 consecutive elements per
// sub-block from one uint64 load (16 elements incl. both nibble halves),
// one scale pair per sub-block.
__global__ void q4k_matvec_v3_kernel(const uint8_t* w, const float* x, float* y,
                                     int rows, int cols) {
    const uint lane = threadIdx.x % 32;
    const uint warp = threadIdx.x / 32;
    const uint r = blockIdx.x * 8 + warp;
    if (static_cast<int>(r) >= rows) return;
    const uint blocks = static_cast<uint>(cols) / 256;
    const uint8_t* row = w + static_cast<size_t>(r) * blocks * 144;
    float acc = 0.0f;
    for (uint b = 0; b < blocks; ++b) {
        const uint8_t* blk = row + b * 144;
        const float d = qk_half(blk);
        const float dmin = qk_half(blk + 2);
        const uint8_t* scales = blk + 4;
        const uint8_t* qs = blk + 16;
        const uint base = b * 256;
        for (uint sub = 0; sub < 4; ++sub) {
            const uint2 sm1 = q4k_scale_min(2 * sub, scales);
            const uint2 sm2 = q4k_scale_min(2 * sub + 1, scales);
            const float d1 = d * static_cast<float>(sm1.x);
            const float m1 = dmin * static_cast<float>(sm1.y);
            const float d2 = d * static_cast<float>(sm2.x);
            const float m2 = dmin * static_cast<float>(sm2.y);
            const uint64_t packed = *reinterpret_cast<const uint64_t*>(qs + sub * 32 + lane * 8);
            const uint xbase = base + sub * 64 + lane * 8;
            #pragma unroll
            for (uint k = 0; k < 8; ++k) {
                const float lo = static_cast<float>((packed >> (8 * k)) & 0xF);
                const float hi = static_cast<float>((packed >> (8 * k + 4)) & 0xF);
                acc += (d1 * lo - m1) * x[xbase + k];
                acc += (d2 * hi - m2) * x[xbase + 32 + k];
            }
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[r] = acc;
}

// Q5_K warp-per-row v3: same chunking; high bits from qh bytes.
__global__ void q5k_matvec_v3_kernel(const uint8_t* w, const float* x, float* y,
                                     int rows, int cols) {
    const uint lane = threadIdx.x % 32;
    const uint warp = threadIdx.x / 32;
    const uint r = blockIdx.x * 8 + warp;
    if (static_cast<int>(r) >= rows) return;
    const uint blocks = static_cast<uint>(cols) / 256;
    const uint8_t* row = w + static_cast<size_t>(r) * blocks * 176;
    float acc = 0.0f;
    for (uint b = 0; b < blocks; ++b) {
        const uint8_t* blk = row + b * 176;
        const float d = qk_half(blk);
        const float dmin = qk_half(blk + 2);
        const uint8_t* scales = blk + 4;
        const uint8_t* qh = blk + 16;
        const uint8_t* qs = blk + 48;
        const uint base = b * 256;
        for (uint sub = 0; sub < 4; ++sub) {
            const uint2 sm1 = q4k_scale_min(2 * sub, scales);
            const uint2 sm2 = q4k_scale_min(2 * sub + 1, scales);
            const float d1 = d * static_cast<float>(sm1.x);
            const float m1 = dmin * static_cast<float>(sm1.y);
            const float d2 = d * static_cast<float>(sm2.x);
            const float m2 = dmin * static_cast<float>(sm2.y);
            const uint64_t packed = *reinterpret_cast<const uint64_t*>(qs + sub * 32 + lane * 8);
            const uint64_t qhpacked = *reinterpret_cast<const uint64_t*>(qh + lane * 8);
            const uint bit_lo = 2 * sub;
            const uint bit_hi = 2 * sub + 1;
            const uint xbase = base + sub * 64 + lane * 8;
            #pragma unroll
            for (uint k = 0; k < 8; ++k) {
                const uint8_t qhb = static_cast<uint8_t>((qhpacked >> (8 * k)) & 0xFF);
                const float lo = static_cast<float>((packed >> (8 * k)) & 0xF)
                               + (((qhb >> bit_lo) & 1) ? 16.0f : 0.0f);
                const float hi = static_cast<float>((packed >> (8 * k + 4)) & 0xF)
                               + (((qhb >> bit_hi) & 1) ? 16.0f : 0.0f);
                acc += (d1 * lo - m1) * x[xbase + k];
                acc += (d2 * hi - m2) * x[xbase + 32 + k];
            }
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[r] = acc;
}

// Q6_K warp-per-row v3: 8-element chunks within each 32-wide quad.
__global__ void q6k_matvec_v3_kernel(const uint8_t* w, const float* x, float* y,
                                     int rows, int cols) {
    const uint lane = threadIdx.x % 32;
    const uint warp = threadIdx.x / 32;
    const uint r = blockIdx.x * 8 + warp;
    if (static_cast<int>(r) >= rows) return;
    const uint blocks = static_cast<uint>(cols) / 256;
    const uint8_t* row = w + static_cast<size_t>(r) * blocks * 210;
    float acc = 0.0f;
    for (uint b = 0; b < blocks; ++b) {
        const uint8_t* blk = row + b * 210;
        const float d = qk_half(blk + 208);
        const uint base = b * 256;
        for (uint half = 0; half < 2; ++half) {
            const uint8_t* ql = blk + half * 64;
            const uint8_t* qh = blk + 128 + half * 32;
            const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192 + half * 8);
            const uint is = lane / 2;
            // 210-byte blocks are not 8-byte aligned: load via memcpy.
            uint64_t qhpacked;
            __builtin_memcpy(&qhpacked, qh + lane * 8, 8);
            for (uint quad = 0; quad < 4; ++quad) {
                uint64_t qlpacked;
                __builtin_memcpy(&qlpacked, ql + (quad % 2) * 32 + lane * 8, 8);
                const float scale = d * static_cast<float>(sc[is + 2 * quad]);
                const uint shift = 2 * (quad % 2);
                const uint xbase = base + half * 128 + quad * 32 + lane * 8;
                #pragma unroll
                for (uint k = 0; k < 8; ++k) {
                    const uint8_t byte = static_cast<uint8_t>((qlpacked >> (8 * k)) & 0xFF);
                    const uint8_t qhb = static_cast<uint8_t>((qhpacked >> (8 * k)) & 0xFF);
                    const uint lo4 = (quad < 2) ? (byte & 0xF) : (byte >> 4);
                    const int q = static_cast<int>(static_cast<int8_t>(
                        lo4 | (((qhb >> shift) & 3) << 4))) - 32;
                    acc += scale * static_cast<float>(q) * x[xbase + k];
                }
            }
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[r] = acc;
}

// --- K-quant block-per-row matvec (v4) ---------------------------------------
// 256 threads/row; each thread strides 4-element chunks (one scale load per
// chunk). Correct by construction from the per-element layouts.

__global__ void q4k_bpr_kernel(const uint8_t* w, const float* x, float* y,
                               int rows, int cols) {
    __shared__ float red[8];
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    if (r >= rows) return;
    const uint blocks = static_cast<uint>(cols) / 256;
    const uint8_t* row = w + static_cast<size_t>(r) * blocks * 144;
    float acc = 0.0f;
    for (int i0 = tid * 4; i0 < cols; i0 += 1024) {
        const uint b = static_cast<uint>(i0) >> 8;
        const uint j = static_cast<uint>(i0) & 255;
        const uint sub = j >> 6;
        const uint jj = j & 63;
        const uint8_t* blk = row + b * 144;
        const uint2 sm = q4k_scale_min(2 * sub + (jj >= 32 ? 1 : 0), blk + 4);
        const float scale = qk_half(blk) * static_cast<float>(sm.x);
        const float minv = qk_half(blk + 2) * static_cast<float>(sm.y);
        uint32_t packed;
        __builtin_memcpy(&packed, blk + 16 + sub * 32 + (jj & 31), 4);
        const float4 xv = *reinterpret_cast<const float4*>(x + i0);
        const float xvv[4] = {xv.x, xv.y, xv.z, xv.w};
        #pragma unroll
        for (uint k = 0; k < 4; ++k) {
            const float q = static_cast<float>(jj < 32
                ? ((packed >> (8 * k)) & 0xF)
                : ((packed >> (8 * k + 4)) & 0xF));
            acc += (scale * q - minv) * xvv[k];
        }
    }
    acc = bpr_reduce_sum(acc, red);
    if (tid == 0) y[r] = acc;
}

__global__ void q5k_bpr_kernel(const uint8_t* w, const float* x, float* y,
                               int rows, int cols) {
    __shared__ float red[8];
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    if (r >= rows) return;
    const uint blocks = static_cast<uint>(cols) / 256;
    const uint8_t* row = w + static_cast<size_t>(r) * blocks * 176;
    float acc = 0.0f;
    for (int i0 = tid * 4; i0 < cols; i0 += 1024) {
        const uint b = static_cast<uint>(i0) >> 8;
        const uint j = static_cast<uint>(i0) & 255;
        const uint sub = j >> 6;
        const uint jj = j & 63;
        const uint8_t* blk = row + b * 176;
        const uint2 sm = q4k_scale_min(2 * sub + (jj >= 32 ? 1 : 0), blk + 4);
        const float scale = qk_half(blk) * static_cast<float>(sm.x);
        const float minv = qk_half(blk + 2) * static_cast<float>(sm.y);
        uint32_t packed, qhpacked;
        __builtin_memcpy(&packed, blk + 48 + sub * 32 + (jj & 31), 4);
        __builtin_memcpy(&qhpacked, blk + 16 + (jj & 31), 4);
        const uint bit = (jj < 32) ? (2 * sub) : (2 * sub + 1);
        const float4 xv = *reinterpret_cast<const float4*>(x + i0);
        const float xvv[4] = {xv.x, xv.y, xv.z, xv.w};
        #pragma unroll
        for (uint k = 0; k < 4; ++k) {
            const uint8_t qhb = static_cast<uint8_t>((qhpacked >> (8 * k)) & 0xFF);
            const float q = static_cast<float>(jj < 32
                    ? ((packed >> (8 * k)) & 0xF)
                    : ((packed >> (8 * k + 4)) & 0xF))
                + (((qhb >> bit) & 1) ? 16.0f : 0.0f);
            acc += (scale * q - minv) * xvv[k];
        }
    }
    acc = bpr_reduce_sum(acc, red);
    if (tid == 0) y[r] = acc;
}

__global__ void q6k_bpr_kernel(const uint8_t* w, const float* x, float* y,
                               int rows, int cols) {
    __shared__ float red[8];
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    if (r >= rows) return;
    const uint blocks = static_cast<uint>(cols) / 256;
    const uint8_t* row = w + static_cast<size_t>(r) * blocks * 210;
    float acc = 0.0f;
    for (int i0 = tid * 4; i0 < cols; i0 += 1024) {
        const uint b = static_cast<uint>(i0) >> 8;
        const uint j = static_cast<uint>(i0) & 255;
        const uint half = j >> 7;
        const uint jj = j & 127;
        const uint quad = jj >> 5;
        const uint l32 = jj & 31;
        const uint8_t* blk = row + b * 210;
        const float d = qk_half(blk + 208);
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192 + half * 8);
        const float scale = d * static_cast<float>(sc[(l32 >> 4) + 2 * quad]);
        uint32_t qlpacked, qhpacked;
        __builtin_memcpy(&qlpacked, blk + half * 64 + (quad % 2) * 32 + l32, 4);
        __builtin_memcpy(&qhpacked, blk + 128 + half * 32 + l32, 4);
        const uint shift = 2 * quad;
        const float4 xv = *reinterpret_cast<const float4*>(x + i0);
        const float xvv[4] = {xv.x, xv.y, xv.z, xv.w};
        #pragma unroll
        for (uint k = 0; k < 4; ++k) {
            const uint8_t byte = static_cast<uint8_t>((qlpacked >> (8 * k)) & 0xFF);
            const uint8_t qhb = static_cast<uint8_t>((qhpacked >> (8 * k)) & 0xFF);
            const uint lo4 = (quad < 2) ? (byte & 0xF) : (byte >> 4);
            const int q = static_cast<int>(static_cast<int8_t>(
                lo4 | (((qhb >> shift) & 3) << 4))) - 32;
            acc += scale * static_cast<float>(q) * xvv[k];
        }
    }
    acc = bpr_reduce_sum(acc, red);
    if (tid == 0) y[r] = acc;
}

// --- Batched MoE expert FFN (preload-resident path) ---------------------------
// One launch for all picks' SwiGLU, one for all picks' down+accumulate.
// Experts are addressed by index into the flat arena (slot = layer*E + e);
// per-expert quant codes live in a small uploaded table [layers*E*3]
// (0=Q4_K, 1=Q5_K, 2=Q6_K, 3=Q8_0). Warp-per-row dots dispatch on the code.


// One 4-element chunk contribution (j = in-block offset, multiple of 4).
template<int Q>
static __device__ __forceinline__ float moe_chunk4(const uint8_t* blk, uint j,
                                                   float4 xv) {
    const float xvv[4] = {xv.x, xv.y, xv.z, xv.w};
    if (Q == 3) {
        const float d = qk_half(blk);
        uint32_t packed;
        __builtin_memcpy(&packed, blk + 2 + (j & 31), 4);
        float acc = 0.0f;
        #pragma unroll
        for (uint k = 0; k < 4; ++k) {
            acc += d * static_cast<float>(static_cast<int8_t>((packed >> (8 * k)) & 0xFF)) * xvv[k];
        }
        return acc;
    } else if (Q == 0) {
        const uint sub = j >> 6;
        const uint jj = j & 63;
        const uint2 sm = q4k_scale_min(2 * sub + (jj >= 32 ? 1 : 0), blk + 4);
        const float scale = qk_half(blk) * static_cast<float>(sm.x);
        const float minv = qk_half(blk + 2) * static_cast<float>(sm.y);
        uint32_t packed;
        __builtin_memcpy(&packed, blk + 16 + sub * 32 + (jj & 31), 4);
        float acc = 0.0f;
        #pragma unroll
        for (uint k = 0; k < 4; ++k) {
            const float q = static_cast<float>(jj < 32
                ? ((packed >> (8 * k)) & 0xF) : ((packed >> (8 * k + 4)) & 0xF));
            acc += (scale * q - minv) * xvv[k];
        }
        return acc;
    } else if (Q == 1) {
        const uint sub = j >> 6;
        const uint jj = j & 63;
        const uint2 sm = q4k_scale_min(2 * sub + (jj >= 32 ? 1 : 0), blk + 4);
        const float scale = qk_half(blk) * static_cast<float>(sm.x);
        const float minv = qk_half(blk + 2) * static_cast<float>(sm.y);
        uint32_t packed, qhpacked;
        __builtin_memcpy(&packed, blk + 48 + sub * 32 + (jj & 31), 4);
        __builtin_memcpy(&qhpacked, blk + 16 + (jj & 31), 4);
        const uint bit = (jj < 32) ? (2 * sub) : (2 * sub + 1);
        float acc = 0.0f;
        #pragma unroll
        for (uint k = 0; k < 4; ++k) {
            const uint8_t qhb = static_cast<uint8_t>((qhpacked >> (8 * k)) & 0xFF);
            const float q = static_cast<float>(jj < 32
                    ? ((packed >> (8 * k)) & 0xF) : ((packed >> (8 * k + 4)) & 0xF))
                + (((qhb >> bit) & 1) ? 16.0f : 0.0f);
            acc += (scale * q - minv) * xvv[k];
        }
        return acc;
    } else {
        const uint half = j >> 7;
        const uint jj = j & 127;
        const uint quad = jj >> 5;
        const uint l32 = jj & 31;
        const float d = qk_half(blk + 208);
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192 + half * 8);
        const float scale = d * static_cast<float>(sc[(l32 >> 4) + 2 * quad]);
        uint32_t qlpacked, qhpacked;
        __builtin_memcpy(&qlpacked, blk + half * 64 + (quad % 2) * 32 + l32, 4);
        __builtin_memcpy(&qhpacked, blk + 128 + half * 32 + l32, 4);
        const uint shift = 2 * quad;
        float acc = 0.0f;
        #pragma unroll
        for (uint k = 0; k < 4; ++k) {
            const uint8_t byte = static_cast<uint8_t>((qlpacked >> (8 * k)) & 0xFF);
            const uint8_t qhb = static_cast<uint8_t>((qhpacked >> (8 * k)) & 0xFF);
            const uint lo4 = (quad < 2) ? (byte & 0xF) : (byte >> 4);
            const int q = static_cast<int>(static_cast<int8_t>(
                lo4 | (((qhb >> shift) & 3) << 4))) - 32;
            acc += scale * static_cast<float>(q) * xvv[k];
        }
        return acc;
    }
}

template<int Q, int BS, int BSB>
static __device__ __forceinline__ float moe_warp_dot(const uint8_t* w, uint row,
                                                     int cols, const float* x) {
    const uint lane = threadIdx.x % 32;
    const uint8_t* rowp = w + static_cast<size_t>(row) * (cols / BS) * BSB;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    // Two interleaved chunk streams (independent accumulators); each
    // stream step processes 8 consecutive elements as two 4-chunks
    // sharing one scale load per quant branch via moe_chunk4 pairs.
    for (int i0 = static_cast<int>(lane) * 8; i0 < cols; i0 += 512) {
        {
            const int i = i0;
            const uint b = static_cast<uint>(i) / BS;
            const uint j = static_cast<uint>(i) % BS;
            const float4 xv0 = *reinterpret_cast<const float4*>(x + i);
            const float4 xv1 = *reinterpret_cast<const float4*>(x + i + 4);
            acc0 += moe_chunk4<Q>(rowp + b * BSB, j, xv0);
            acc0 += moe_chunk4<Q>(rowp + b * BSB, j + 4, xv1);
        }
        if (i0 + 256 < cols) {
            const int i = i0 + 256;
            const uint b = static_cast<uint>(i) / BS;
            const uint j = static_cast<uint>(i) % BS;
            const float4 xv0 = *reinterpret_cast<const float4*>(x + i);
            const float4 xv1 = *reinterpret_cast<const float4*>(x + i + 4);
            acc1 += moe_chunk4<Q>(rowp + b * BSB, j, xv0);
            acc1 += moe_chunk4<Q>(rowp + b * BSB, j + 4, xv1);
        }
    }
    return warp_reduce_sum(acc0 + acc1);
}

static __device__ __forceinline__ float moe_dot_by_code(int code, const uint8_t* w,
                                                        uint row, int cols, const float* x) {
    switch (code) {
        case 0: return moe_warp_dot<0, 256, 144>(w, row, cols, x);
        case 1: return moe_warp_dot<1, 256, 176>(w, row, cols, x);
        case 2: return moe_warp_dot<2, 256, 210>(w, row, cols, x);
        default: return moe_warp_dot<3, 32, 34>(w, row, cols, x);
    }
}

static __device__ __forceinline__ int moe_row_bytes(int code, int cols) {
    switch (code) {
        case 0: return (cols / 256) * 144;
        case 1: return (cols / 256) * 176;
        case 2: return (cols / 256) * 210;
        default: return (cols / 32) * 34;
    }
}

__global__ void moe_swiglu_kernel(const uint8_t* arena, size_t slot_bytes,
                                  const uint8_t* table, const uint32_t* indices,
                                  const float* x, float* act,
                                  int layer, int experts_per_layer, int topk,
                                  int hidden, int intermediate) {
    const uint lane = threadIdx.x % 32;
    const uint wid = blockIdx.x * 8 + (threadIdx.x / 32);
    const uint pick = wid / static_cast<uint>(intermediate);
    if (static_cast<int>(pick) >= topk) return;
    const uint row = wid % static_cast<uint>(intermediate);
    const int e = static_cast<int>(indices[pick]);
    const size_t base = static_cast<size_t>(layer) * experts_per_layer + e;
    const uint8_t* codes = table + base * 3;
    const uint8_t* slot = arena + base * slot_bytes;
    const int gate_len = intermediate * moe_row_bytes(codes[0], hidden);
    const float dg = moe_dot_by_code(codes[0], slot, row, hidden, x);
    const float du = moe_dot_by_code(codes[1], slot + gate_len, row, hidden, x);
    if (lane == 0) act[pick * intermediate + row] = silu_f(dg) * du;
}

extern "C" int mmh3_cuda_moe_swiglu(void* arena, size_t slot_bytes, const void* table,
                                    const void* indices, const float* x, float* act,
                                    int layer, int experts_per_layer, int topk,
                                    int hidden, int intermediate, cudaStream_t stream) {
    if (topk <= 0 || hidden <= 0 || intermediate <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    uint warps = static_cast<uint>(topk) * static_cast<uint>(intermediate);
    dim3 grid((warps + 7) / 8);
    moe_swiglu_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const uint8_t*>(arena), slot_bytes,
        static_cast<const uint8_t*>(table), static_cast<const uint32_t*>(indices),
        x, act, layer, experts_per_layer, topk, hidden, intermediate);
    return static_cast<int>(cudaGetLastError());
}

// Down projection + weighted atomic accumulation into acc[hidden].
__global__ void moe_down_kernel(const uint8_t* arena, size_t slot_bytes,
                                const uint8_t* table, const uint32_t* indices,
                                const float* weights, const float* act, float* acc,
                                int layer, int experts_per_layer, int topk,
                                int hidden, int intermediate) {
    const uint lane = threadIdx.x % 32;
    const uint wid = blockIdx.x * 8 + (threadIdx.x / 32);
    const uint pick = wid / static_cast<uint>(hidden);
    if (static_cast<int>(pick) >= topk) return;
    const uint row = wid % static_cast<uint>(hidden);
    const int e = static_cast<int>(indices[pick]);
    const size_t base = static_cast<size_t>(layer) * experts_per_layer + e;
    const uint8_t* codes = table + base * 3;
    const uint8_t* slot = arena + base * slot_bytes;
    const int gate_len = intermediate * moe_row_bytes(codes[0], hidden);
    const int up_len = intermediate * moe_row_bytes(codes[1], hidden);
    const float dot = moe_dot_by_code(codes[2], slot + gate_len + up_len, row,
                                      intermediate, act + pick * intermediate);
    if (lane == 0) atomicAdd(&acc[row], weights[pick] * dot);
}

extern "C" int mmh3_cuda_moe_down(void* arena, size_t slot_bytes, const void* table,
                                  const void* indices, const float* weights,
                                  const float* act, float* acc,
                                  int layer, int experts_per_layer, int topk,
                                  int hidden, int intermediate, cudaStream_t stream) {
    if (topk <= 0 || hidden <= 0 || intermediate <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    uint warps = static_cast<uint>(topk) * static_cast<uint>(hidden);
    dim3 grid((warps + 7) / 8);
    moe_down_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const uint8_t*>(arena), slot_bytes,
        static_cast<const uint8_t*>(table), static_cast<const uint32_t*>(indices),
        weights, act, acc, layer, experts_per_layer, topk, hidden, intermediate);
    return static_cast<int>(cudaGetLastError());
}

// F32 block-per-row matvec (router/beta/alpha in the resident path).
__global__ void f32_bpr_kernel(const float* w, const float* x, float* y,
                               int rows, int cols) {
    __shared__ float red[8];
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    if (r >= rows) return;
    const float* row = w + static_cast<size_t>(r) * cols;
    float acc = 0.0f;
    for (int i0 = tid * 4; i0 < cols; i0 += 1024) {
        const float4 wv = *reinterpret_cast<const float4*>(row + i0);
        const float4 xv = *reinterpret_cast<const float4*>(x + i0);
        acc += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
    }
    acc = bpr_reduce_sum(acc, red);
    if (tid == 0) y[r] = acc;
}

// F32 BPR with sigmoid epilogue (SSM beta gate).
__global__ void f32_bpr_sigmoid_kernel(const float* w, const float* x, float* y,
                                       int rows, int cols) {
    __shared__ float red[8];
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    if (r >= rows) return;
    const float* row = w + static_cast<size_t>(r) * cols;
    float acc = 0.0f;
    for (int i0 = tid * 4; i0 < cols; i0 += 1024) {
        const float4 wv = *reinterpret_cast<const float4*>(row + i0);
        const float4 xv = *reinterpret_cast<const float4*>(x + i0);
        acc += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
    }
    acc = bpr_reduce_sum(acc, red);
    if (tid == 0) y[r] = 1.0f / (1.0f + expf(-acc));
}

extern "C" int mmh3_cuda_f32_matvec_sigmoid(const float* w, const float* x, float* y,
                                            int rows, int cols, cudaStream_t stream) {
    if (rows <= 0 || cols <= 0 || cols % 4 != 0) return static_cast<int>(cudaErrorInvalidValue);
    f32_bpr_sigmoid_kernel<<<static_cast<uint>(rows), 256, 0, stream>>>(w, x, y, rows, cols);
    return static_cast<int>(cudaGetLastError());
}

// F32 BPR with GatedDeltaNet g epilogue: y[i] = -expA[i] * softplus(acc + dtBias[i]).
__global__ void f32_bpr_gbeta_kernel(const float* w, const float* x, float* y,
                                     const float* expA, const float* dtBias,
                                     int rows, int cols) {
    __shared__ float red[8];
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    if (r >= rows) return;
    const float* row = w + static_cast<size_t>(r) * cols;
    float acc = 0.0f;
    for (int i0 = tid * 4; i0 < cols; i0 += 1024) {
        const float4 wv = *reinterpret_cast<const float4*>(row + i0);
        const float4 xv = *reinterpret_cast<const float4*>(x + i0);
        acc += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
    }
    acc = bpr_reduce_sum(acc, red);
    if (tid == 0) {
        const float a = acc + dtBias[r];
        const float sp = (a > 20.0f) ? a : log1pf(expf(a));
        y[r] = expA[r] * sp; // expA buffer holds -exp(A_log) (already negated)
    }
}

extern "C" int mmh3_cuda_f32_matvec_gbeta(const float* w, const float* x, float* y,
                                          const float* expA, const float* dtBias,
                                          int rows, int cols, cudaStream_t stream) {
    if (rows <= 0 || cols <= 0 || cols % 4 != 0) return static_cast<int>(cudaErrorInvalidValue);
    f32_bpr_gbeta_kernel<<<static_cast<uint>(rows), 256, 0, stream>>>(
        w, x, y, expA, dtBias, rows, cols);
    return static_cast<int>(cudaGetLastError());
}

// --- Q8_0 matvec v5 (kernel-rewrite branch) -----------------------------------
// cp.async double-buffered weight staging + shared activation chunks.
// One block (256 threads) per row; each thread owns 4 consecutive elements
// per 1024-element chunk. Weight chunks are 32 Q8_0 blocks (1088 B).
__global__ void q8_0_cp_bpr_kernel(const uint8_t* w, const float* x, float* y,
                                   int rows, int cols, int epilogue, float escale) {
    __shared__ alignas(16) uint8_t ws[2][1088];
    __shared__ float xs[2][1024];
    __shared__ float red[8];
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    if (r >= rows) return;
    const int chunks = cols / 1024;
    const uint8_t* row = w + static_cast<size_t>(r) * (cols / 32) * 34;
    auto load_x = [&](int chunk, int buf) {
        const float4* src = reinterpret_cast<const float4*>(x + chunk * 1024 + tid * 4);
        *reinterpret_cast<float4*>(xs[buf] + tid * 4) = *src;
    };
    auto load_w = [&](int chunk, int buf) {
        const uint8_t* src = row + chunk * 1088;
        // 68 lanes issue one 16 B cp.async each.
        if (tid < 68) {
            __pipeline_memcpy_async(ws[buf] + tid * 16, src + tid * 16, 16);
        }
        __pipeline_commit();
    };
    float acc = 0.0f;
    load_x(0, 0);
    load_w(0, 0);
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int buf = chunk & 1;
        const int next = chunk + 1;
        if (next < chunks) {
            load_x(next, buf ^ 1);
            load_w(next, buf ^ 1);
            __pipeline_wait_prior(1);
        } else {
            __pipeline_wait_prior(0);
        }
        __syncthreads();
        const uint8_t* wbuf = ws[buf];
        const float* xbuf = xs[buf];
        const uint8_t* blk = wbuf + (tid >> 3) * 34;
        const float d = qk_half(blk);
        uint32_t packed;
        __builtin_memcpy(&packed, blk + 2 + (tid & 7) * 4, 4);
        const float4 xv = *reinterpret_cast<const float4*>(xbuf + tid * 4);
        acc += d * (static_cast<float>(static_cast<int8_t>(packed & 0xFF)) * xv.x
                  + static_cast<float>(static_cast<int8_t>((packed >> 8) & 0xFF)) * xv.y
                  + static_cast<float>(static_cast<int8_t>((packed >> 16) & 0xFF)) * xv.z
                  + static_cast<float>(static_cast<int8_t>(packed >> 24)) * xv.w);
        __syncthreads();
    }
    acc = bpr_reduce_sum(acc, red);
    if (tid == 0) {
        if (epilogue == 1) {
            const float t = acc * escale;
            y[r] = t / (1.0f + expf(-t));
        } else if (epilogue == 2) {
            y[r] = 2.0f / (1.0f + expf(-(acc * escale)));
        } else {
            y[r] = acc;
        }
    }
}


// --- MoE swiglu v5 (kernel-rewrite): cp.async staged block-per-row dots ------
// One block (256 threads) per (pick, row). Gate/up weights are staged
// through shared memory in 1024-element chunks (double buffered) with the
// activation chunk; moe_chunk4 reads from shared.
template<int ABYTES>
static __device__ __forceinline__ void moe_cp_stage(uint8_t* dst, const uint8_t* src,
                                                    int tid, int cbytes) {
    const int lanes = cbytes / ABYTES;
    if (tid < lanes) {
        if (ABYTES == 16) __pipeline_memcpy_async(dst + tid * 16, src + tid * 16, 16);
        else __pipeline_memcpy_async(dst + tid * 8, src + tid * 8, 8);
    }
    __pipeline_commit();
}

template<int QG, int QU>
__global__ void __launch_bounds__(256) moe_swiglu_cp_kernel(
        const uint8_t* arena, size_t slot_bytes, const uint8_t* table,
        const uint32_t* indices, const float* x, float* act,
        int layer, int experts_per_layer, int topk, int hidden, int intermediate) {
    constexpr int BS_G = (QG == 3) ? 32 : 256;
    constexpr int BSB_G = (QG == 0) ? 144 : (QG == 1) ? 176 : (QG == 2) ? 210 : 34;
    constexpr int BS_U = (QU == 3) ? 32 : 256;
    constexpr int BSB_U = (QU == 0) ? 144 : (QU == 1) ? 176 : (QU == 2) ? 210 : 34;
    constexpr int CH = 1024;
    constexpr int CB_G = (CH / BS_G) * BSB_G;
    constexpr int CB_U = (CH / BS_U) * BSB_U;
    constexpr int CB_MAX = CB_G > CB_U ? CB_G : CB_U;
    constexpr int ABYTES = (QG == 2 || QU == 2) ? 8 : 16;
    __shared__ alignas(16) uint8_t ws[2][CB_MAX];
    __shared__ alignas(16) float xs[2][CH];
    __shared__ float red[8];
    const uint bid = blockIdx.x;
    const uint pick = bid / static_cast<uint>(intermediate);
    if (static_cast<int>(pick) >= topk) return;
    const uint row = bid % static_cast<uint>(intermediate);
    const int tid = threadIdx.x;
    const int e = static_cast<int>(indices[pick]);
    const size_t base = static_cast<size_t>(layer) * experts_per_layer + e;
    const uint8_t* codes = table + base * 3;
    const uint8_t* slot = arena + base * slot_bytes;
    const int gate_len = intermediate * moe_row_bytes(codes[0], hidden);
    const uint8_t* gate_row = slot + static_cast<size_t>(row) * moe_row_bytes(codes[0], hidden);
    const uint8_t* up_row = slot + gate_len + static_cast<size_t>(row) * moe_row_bytes(codes[1], hidden);
    const int chunks = hidden / CH;
    float dg = 0.0f, du = 0.0f;
    // Gate pass.
    *reinterpret_cast<float4*>(xs[0] + tid * 4) =
        *reinterpret_cast<const float4*>(x + tid * 4);
    moe_cp_stage<ABYTES>(ws[0], gate_row, tid, CB_G);
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int buf = chunk & 1;
        if (chunk + 1 < chunks) {
            *reinterpret_cast<float4*>(xs[buf ^ 1] + tid * 4) =
                *reinterpret_cast<const float4*>(x + (chunk + 1) * CH + tid * 4);
            moe_cp_stage<ABYTES>(ws[buf ^ 1], gate_row + (chunk + 1) * CB_G, tid, CB_G);
            __pipeline_wait_prior(1);
        } else {
            __pipeline_wait_prior(0);
        }
        __syncthreads();
        {
            const uint j = static_cast<uint>(tid * 4);
            dg += moe_chunk4<QG>(ws[buf] + (j / BS_G) * BSB_G, j % BS_G,
                                 *reinterpret_cast<const float4*>(xs[buf] + tid * 4));
        }
        __syncthreads();
    }
    // Up pass.
    *reinterpret_cast<float4*>(xs[0] + tid * 4) =
        *reinterpret_cast<const float4*>(x + tid * 4);
    moe_cp_stage<ABYTES>(ws[0], up_row, tid, CB_U);
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int buf = chunk & 1;
        if (chunk + 1 < chunks) {
            *reinterpret_cast<float4*>(xs[buf ^ 1] + tid * 4) =
                *reinterpret_cast<const float4*>(x + (chunk + 1) * CH + tid * 4);
            moe_cp_stage<ABYTES>(ws[buf ^ 1], up_row + (chunk + 1) * CB_U, tid, CB_U);
            __pipeline_wait_prior(1);
        } else {
            __pipeline_wait_prior(0);
        }
        __syncthreads();
        {
            const uint j = static_cast<uint>(tid * 4);
            du += moe_chunk4<QU>(ws[buf] + (j / BS_U) * BSB_U, j % BS_U,
                                 *reinterpret_cast<const float4*>(xs[buf] + tid * 4));
        }
        __syncthreads();
    }
    dg = bpr_reduce_sum(dg, red);
    du = bpr_reduce_sum(du, red);
    if (tid == 0) act[pick * intermediate + row] = silu_f(dg) * du;
}

template<int QG, int QU>
static int launch_moe_swiglu_cp_t(void* arena, size_t slot_bytes, const void* table,
                                  const void* indices, const float* x, float* act,
                                  int layer, int epl, int topk, int hidden, int intermediate,
                                  cudaStream_t stream) {
    moe_swiglu_cp_kernel<QG, QU><<<static_cast<uint>(topk * intermediate), 256, 0, stream>>>(
        static_cast<const uint8_t*>(arena), slot_bytes,
        static_cast<const uint8_t*>(table), static_cast<const uint32_t*>(indices),
        x, act, layer, epl, topk, hidden, intermediate);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int mmh3_cuda_moe_swiglu_cp(void* arena, size_t slot_bytes, const void* table,
                                       const void* indices, const float* x, float* act,
                                       int layer, int experts_per_layer, int topk,
                                       int hidden, int intermediate, int gate_code, int up_code,
                                       cudaStream_t stream) {
    if (topk <= 0 || hidden <= 0 || intermediate <= 0 || hidden % 1024 != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    // GGUF expert matrices share one quant type per (layer, matrix); the
    // host passes that layer's gate/up codes (the kernel still reads
    // per-expert codes from the device table for row lengths).
    if (gate_code < 0 || gate_code > 3 || up_code < 0 || up_code > 3) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int key = gate_code * 4 + up_code;

    switch (key) {
        case 0: return launch_moe_swiglu_cp_t<0,0>(arena, slot_bytes, table, indices, x, act, layer, experts_per_layer, topk, hidden, intermediate, stream);
        case 1: return launch_moe_swiglu_cp_t<0,1>(arena, slot_bytes, table, indices, x, act, layer, experts_per_layer, topk, hidden, intermediate, stream);
        case 2: return launch_moe_swiglu_cp_t<0,2>(arena, slot_bytes, table, indices, x, act, layer, experts_per_layer, topk, hidden, intermediate, stream);
        case 3: return launch_moe_swiglu_cp_t<0,3>(arena, slot_bytes, table, indices, x, act, layer, experts_per_layer, topk, hidden, intermediate, stream);
        case 4: return launch_moe_swiglu_cp_t<1,0>(arena, slot_bytes, table, indices, x, act, layer, experts_per_layer, topk, hidden, intermediate, stream);
        case 5: return launch_moe_swiglu_cp_t<1,1>(arena, slot_bytes, table, indices, x, act, layer, experts_per_layer, topk, hidden, intermediate, stream);
        case 6: return launch_moe_swiglu_cp_t<1,2>(arena, slot_bytes, table, indices, x, act, layer, experts_per_layer, topk, hidden, intermediate, stream);
        case 7: return launch_moe_swiglu_cp_t<1,3>(arena, slot_bytes, table, indices, x, act, layer, experts_per_layer, topk, hidden, intermediate, stream);
        case 8: return launch_moe_swiglu_cp_t<2,0>(arena, slot_bytes, table, indices, x, act, layer, experts_per_layer, topk, hidden, intermediate, stream);
        case 9: return launch_moe_swiglu_cp_t<2,1>(arena, slot_bytes, table, indices, x, act, layer, experts_per_layer, topk, hidden, intermediate, stream);
        case 10: return launch_moe_swiglu_cp_t<2,2>(arena, slot_bytes, table, indices, x, act, layer, experts_per_layer, topk, hidden, intermediate, stream);
        case 11: return launch_moe_swiglu_cp_t<2,3>(arena, slot_bytes, table, indices, x, act, layer, experts_per_layer, topk, hidden, intermediate, stream);
        case 12: return launch_moe_swiglu_cp_t<3,0>(arena, slot_bytes, table, indices, x, act, layer, experts_per_layer, topk, hidden, intermediate, stream);
        case 13: return launch_moe_swiglu_cp_t<3,1>(arena, slot_bytes, table, indices, x, act, layer, experts_per_layer, topk, hidden, intermediate, stream);
        case 14: return launch_moe_swiglu_cp_t<3,2>(arena, slot_bytes, table, indices, x, act, layer, experts_per_layer, topk, hidden, intermediate, stream);
        default: return launch_moe_swiglu_cp_t<3,3>(arena, slot_bytes, table, indices, x, act, layer, experts_per_layer, topk, hidden, intermediate, stream);
    }
}


// Fused shared-expert gate/up: act[r] = silu(gate_row . x) * (up_row . x),
// warp per row, activation chunk loaded once for both matrices.
__global__ void q8_0_swiglu_dual_kernel(const uint8_t* gate, const uint8_t* up,
                                        const float* x, float* act,
                                        int rows, int cols) {
    const uint lane = threadIdx.x % 32;
    const uint warp = threadIdx.x / 32;
    const uint r = blockIdx.x * 8 + warp;
    if (static_cast<int>(r) >= rows) return;
    const uint blocks = static_cast<uint>(cols) / 32;
    const uint8_t* grow = gate + static_cast<size_t>(r) * blocks * 34;
    const uint8_t* urow = up + static_cast<size_t>(r) * blocks * 34;
    float dg = 0.0f, du = 0.0f;
    for (int i0 = static_cast<int>(lane) * 4; i0 < cols; i0 += 128) {
        const float4 xv = *reinterpret_cast<const float4*>(x + i0);
        const float xvv[4] = {xv.x, xv.y, xv.z, xv.w};
        {
            const uint8_t* blk = grow + (static_cast<uint>(i0) >> 5) * 34;
            const float d = qk_half(blk);
            uint32_t packed;
            __builtin_memcpy(&packed, blk + 2 + (i0 & 31), 4);
            #pragma unroll
            for (uint k = 0; k < 4; ++k) {
                dg += d * static_cast<float>(static_cast<int8_t>((packed >> (8 * k)) & 0xFF)) * xvv[k];
            }
        }
        {
            const uint8_t* blk = urow + (static_cast<uint>(i0) >> 5) * 34;
            const float d = qk_half(blk);
            uint32_t packed;
            __builtin_memcpy(&packed, blk + 2 + (i0 & 31), 4);
            #pragma unroll
            for (uint k = 0; k < 4; ++k) {
                du += d * static_cast<float>(static_cast<int8_t>((packed >> (8 * k)) & 0xFF)) * xvv[k];
            }
        }
    }
    dg = warp_reduce_sum(dg);
    du = warp_reduce_sum(du);
    if (lane == 0) act[r] = silu_f(dg) * du;
}

extern "C" int mmh3_cuda_q8_0_swiglu(const uint8_t* gate, const uint8_t* up,
                                     const float* x, float* act,
                                     int rows, int cols, cudaStream_t stream) {
    if (rows <= 0 || cols <= 0 || cols % 32 != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    dim3 grid(static_cast<uint>((rows + 7) / 8));
    q8_0_swiglu_dual_kernel<<<grid, 256, 0, stream>>>(gate, up, x, act, rows, cols);
    return static_cast<int>(cudaGetLastError());
}

// --- Batched matvec (MTP verify: R activation rows, weights read once) -------
__global__ void q8_0_matmat_kernel(const uint8_t* w, const float* xs, float* ys,
                                   int rows, int cols, int R, int epilogue, float escale) {
    __shared__ float red[8];
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    if (r >= rows) return;
    const uint blocks = static_cast<uint>(cols) / 32;
    const uint8_t* row = w + static_cast<size_t>(r) * blocks * 34;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int i0 = tid * 4; i0 < cols; i0 += 1024) {
        const uint8_t* blk = row + (static_cast<uint>(i0) >> 5) * 34;
        const float d = qk_half(blk);
        uint32_t packed;
        __builtin_memcpy(&packed, blk + 2 + (i0 & 31), 4);
        const float q0 = static_cast<float>(static_cast<int8_t>(packed & 0xFF));
        const float q1 = static_cast<float>(static_cast<int8_t>((packed >> 8) & 0xFF));
        const float q2 = static_cast<float>(static_cast<int8_t>((packed >> 16) & 0xFF));
        const float q3 = static_cast<float>(static_cast<int8_t>(packed >> 24));
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            if (t < R) {
                const float4 xv = *reinterpret_cast<const float4*>(xs + static_cast<size_t>(t) * cols + i0);
                acc[t] += d * (q0 * xv.x + q1 * xv.y + q2 * xv.z + q3 * xv.w);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        if (t >= R) break;
        const float a = bpr_reduce_sum(acc[t], red);
        if (tid == 0) {
            float* yp = ys + static_cast<size_t>(t) * rows + r;
            if (epilogue == 1) {
                const float v = a * escale;
                *yp = v / (1.0f + expf(-v));
            } else if (epilogue == 2) {
                *yp = 2.0f / (1.0f + expf(-(a * escale)));
            } else {
                *yp = a;
            }
        }
    }
}

extern "C" int mmh3_cuda_q8_0_matmat(const uint8_t* w, const float* xs, float* ys,
                                     int rows, int cols, int R, int epilogue, float escale,
                                     cudaStream_t stream) {
    if (rows <= 0 || cols <= 0 || cols % 32 != 0 || R <= 0 || R > 4) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    q8_0_matmat_kernel<<<static_cast<uint>(rows), 256, 0, stream>>>(
        w, xs, ys, rows, cols, R, epilogue, escale);
    return static_cast<int>(cudaGetLastError());
}

__global__ void f32_matmat_kernel(const float* w, const float* xs, float* ys,
                                  const float* expA, const float* dtBias,
                                  int rows, int cols, int R, int epilogue) {
    __shared__ float red[8];
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    if (r >= rows) return;
    const float* row = w + static_cast<size_t>(r) * cols;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int i0 = tid * 4; i0 < cols; i0 += 1024) {
        const float4 wv = *reinterpret_cast<const float4*>(row + i0);
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            if (t < R) {
                const float4 xv = *reinterpret_cast<const float4*>(xs + static_cast<size_t>(t) * cols + i0);
                acc[t] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        if (t >= R) break;
        const float a = bpr_reduce_sum(acc[t], red);
        if (tid == 0) {
            float* yp = ys + static_cast<size_t>(t) * rows + r;
            if (epilogue == 1) {
                *yp = 1.0f / (1.0f + expf(-a));
            } else if (epilogue == 2) {
                const float av = a + dtBias[r];
                const float sp = (av > 20.0f) ? av : log1pf(expf(av));
                *yp = expA[r] * sp;
            } else {
                *yp = a;
            }
        }
    }
}

extern "C" int mmh3_cuda_f32_matmat(const float* w, const float* xs, float* ys,
                                    const float* expA, const float* dtBias,
                                    int rows, int cols, int R, int epilogue,
                                    cudaStream_t stream) {
    if (rows <= 0 || cols <= 0 || cols % 4 != 0 || R <= 0 || R > 4) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    f32_matmat_kernel<<<static_cast<uint>(rows), 256, 0, stream>>>(
        w, xs, ys, expA, dtBias, rows, cols, R, epilogue);
    return static_cast<int>(cudaGetLastError());
}

// Q6_K batched matvec (lm_head in verify): warp per row, weight values for
// a 4-element chunk extracted once, applied to all R activations.
__global__ void q6k_matmat_kernel(const uint8_t* w, const float* xs, float* ys,
                                  int rows, int cols, int R) {
    const uint lane = threadIdx.x % 32;
    const uint warp = threadIdx.x / 32;
    const uint r = blockIdx.x * 8 + warp;
    if (static_cast<int>(r) >= rows) return;
    const uint blocks = static_cast<uint>(cols) / 256;
    const uint8_t* row = w + static_cast<size_t>(r) * blocks * 210;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int i0 = static_cast<int>(lane) * 4; i0 < cols; i0 += 128) {
        const uint b = static_cast<uint>(i0) >> 8;
        const uint j = static_cast<uint>(i0) & 255;
        const uint half = j >> 7;
        const uint jj = j & 127;
        const uint quad = jj >> 5;
        const uint l32 = jj & 31;
        const uint8_t* blk = row + b * 210;
        const float d = qk_half(blk + 208);
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192 + half * 8);
        const float scale = d * static_cast<float>(sc[(l32 >> 4) + 2 * quad]);
        uint32_t qlpacked, qhpacked;
        __builtin_memcpy(&qlpacked, blk + half * 64 + (quad % 2) * 32 + l32, 4);
        __builtin_memcpy(&qhpacked, blk + 128 + half * 32 + l32, 4);
        const uint shift = 2 * quad;
        float wv[4];
        #pragma unroll
        for (uint k = 0; k < 4; ++k) {
            const uint8_t byte = static_cast<uint8_t>((qlpacked >> (8 * k)) & 0xFF);
            const uint8_t qhb = static_cast<uint8_t>((qhpacked >> (8 * k)) & 0xFF);
            const uint lo4 = (quad < 2) ? (byte & 0xF) : (byte >> 4);
            const int q = static_cast<int>(static_cast<int8_t>(
                lo4 | (((qhb >> shift) & 3) << 4))) - 32;
            wv[k] = scale * static_cast<float>(q);
        }
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            if (t < R) {
                const float4 xv = *reinterpret_cast<const float4*>(xs + static_cast<size_t>(t) * cols + i0);
                acc[t] += wv[0] * xv.x + wv[1] * xv.y + wv[2] * xv.z + wv[3] * xv.w;
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        if (t >= R) break;
        const float a = warp_reduce_sum(acc[t]);
        if (lane == 0) ys[static_cast<size_t>(t) * rows + r] = a;
    }
}

extern "C" int mmh3_cuda_q6k_matmat(const uint8_t* w, const float* xs, float* ys,
                                    int rows, int cols, int R, cudaStream_t stream) {
    if (rows <= 0 || cols <= 0 || cols % 256 != 0 || R <= 0 || R > 4) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    dim3 grid(static_cast<uint>((rows + 7) / 8));
    q6k_matmat_kernel<<<grid, 256, 0, stream>>>(w, xs, ys, rows, cols, R);
    return static_cast<int>(cudaGetLastError());
}
