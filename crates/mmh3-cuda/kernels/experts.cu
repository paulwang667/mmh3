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

// Warp-per-row matvec kernels (defined at the end of this file).
__global__ void q4k_matvec_warp_kernel(const uint8_t* w, const float* x, float* y, int rows, int cols);
__global__ void q5k_matvec_warp_kernel(const uint8_t* w, const float* x, float* y, int rows, int cols);
__global__ void q6k_matvec_warp_kernel(const uint8_t* w, const float* x, float* y, int rows, int cols);
__global__ void q8_0_matvec_warp_kernel(const uint8_t* w, const float* x, float* y, int rows, int cols);
__global__ void f32_matvec_warp_kernel(const float* w, const float* x, float* y, int rows, int cols);
__global__ void q4k_swiglu_warp_kernel(const uint8_t* gate, const uint8_t* up, const float* x, float* y, int rows, int cols);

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
    dim3 grid(static_cast<uint>((rows + 7) / 8));
    q4k_matvec_warp_kernel<<<grid, 256, 0, stream>>>(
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
    dim3 grid(static_cast<uint>((rows + 7) / 8));
    q8_0_matvec_warp_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const uint8_t*>(w), x, y, rows, cols);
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
    dim3 grid(static_cast<uint>((rows + 7) / 8));
    q5k_matvec_warp_kernel<<<grid, 256, 0, stream>>>(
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
    dim3 grid(static_cast<uint>((rows + 7) / 8));
    q6k_matvec_warp_kernel<<<grid, 256, 0, stream>>>(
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
    dim3 grid(static_cast<uint>((rows + 7) / 8));
    f32_matvec_warp_kernel<<<grid, 256, 0, stream>>>(w, x, y, rows, cols);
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
