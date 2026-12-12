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
    dim3 grid(static_cast<uint>((rows + 255) / 256));
    q4k_matvec_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const uint8_t*>(w), x, y, rows, cols);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int mmh3_cuda_q4k_swiglu(const void* gate, const void* up, const float* x,
                                    float* y, int rows, int cols, cudaStream_t stream) {
    if (rows <= 0 || cols % 256 != 0) return static_cast<int>(cudaErrorInvalidValue);
    dim3 grid(static_cast<uint>((rows + 255) / 256));
    q4k_swiglu_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const uint8_t*>(gate), static_cast<const uint8_t*>(up), x, y, rows, cols);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int mmh3_cuda_q8_0_matvec(const void* w, const float* x, float* y,
                                     int rows, int cols, cudaStream_t stream) {
    if (rows <= 0 || cols % 32 != 0) return static_cast<int>(cudaErrorInvalidValue);
    dim3 grid(static_cast<uint>((rows + 255) / 256));
    q8_0_matvec_kernel<<<grid, 256, 0, stream>>>(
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
