// The original checkpoint is BF16. Expand it directly in threadgroup
// memory and accumulate in FP32, one 64x64 output tile per group.
kernel void lm_prefill_bf16(device const ushort *w [[buffer(0)]],
                            device const float *x [[buffer(1)]],
                            device float *y [[buffer(2)]],
                            constant uint *p [[buffer(3)]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint group [[threadgroup_position_in_grid]],
                            uint simd [[simdgroup_index_in_threadgroup]]) {
    constexpr uint Height = 64, Rows = 4, Cols = 2;
    const uint n = p[0], k = p[1], m = p[2];
    const uint tiles = (m + Height - 1) / Height;
    const uint start = group % tiles * Height, base = group / tiles * 64;
    const uint row = (simd / 4) * 32, col = (simd % 4) * 16;
    const uint valid = min(m - start, Height);
    threadgroup float scratch[128 * 32];
    threadgroup float *a = scratch;
    threadgroup float *b = scratch + Height * 32;
    simdgroup_float8x8 z[Rows][Cols];
    #pragma unroll
    for (uint r = 0; r < Rows; ++r) {
        #pragma unroll
        for (uint c = 0; c < Cols; ++c)
            z[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint depth = 0; depth < k; depth += 32) {
        const uint i = depth + (tid % 8) * 4;
        const uint src = start + tid / 8;
        const float4 x0 = *((device const float4 *)(x + min(src, m - 1) * k + i));
        const float4 x1 = *((device const float4 *)(x + min(src + 32, m - 1) * k + i));
        const device ushort *weight = w + (base + tid / 8) * k + i;
        const float4 w0 = as_type<float4>(uint4(*((device const ushort4 *)weight)) << 16);
        const float4 w1 = as_type<float4>(uint4(*((device const ushort4 *)(weight + 32 * k))) << 16);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ((threadgroup float4 *)a)[tid] = x0;
        ((threadgroup float4 *)a)[tid + 256] = x1;
        ((threadgroup float4 *)b)[tid] = w0;
        ((threadgroup float4 *)b)[tid + 256] = w1;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint j = 0; j < 32; j += 8) {
            simdgroup_float8x8 weights[Cols];
            #pragma unroll
            for (uint c = 0; c < Cols; ++c)
                simdgroup_load(weights[c], b + (col + 8 * c) * 32 + j, 32, ulong2(0), true);
            #pragma unroll
            for (uint r = 0; r < Rows; ++r) {
                simdgroup_float8x8 ax;
                simdgroup_load(ax, a + (row + 8 * r) * 32 + j, 32);
                #pragma unroll
                for (uint c = 0; c < Cols; ++c)
                    simdgroup_multiply_accumulate(z[r][c], ax, weights[c], z[r][c]);
            }
        }
    }

    // Complete 8-row stripes go straight to the destination. Stage at
    // most one partial stripe in the now unused activation buffer.
    if (valid % 8 != 0)
        threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint r = 0; r < Rows; ++r) {
        const uint at = row + 8 * r;
        #pragma unroll
        for (uint c = 0; c < Cols; ++c) {
            const uint channel = col + 8 * c;
            if (at + 8 <= valid)
                simdgroup_store(z[r][c], y + (start + at) * n + base + channel, n);
            else if (at < valid)
                simdgroup_store(z[r][c], a + channel, 64);
        }
    }
    if (valid % 8 != 0) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < (valid % 8) * 64; i += 256)
            y[(start + valid - valid % 8 + i / 64) * n + base + i % 64] = a[i];
    }
}
