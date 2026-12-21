// Clear only the prefix and suffix of a partially owned time window.
kernel void spec_clear_margins(device float *out, constant uint *p,
                               uint i [[thread_position_in_grid]]) {
    out[i < p[0] ? i : i + p[1]] = 0.0f;
}

// A SIMD load reads eight neighboring bins. The first and last shifted
// stripes need one zero on either side. Pack just those two stripes.
kernel void spec_edges(device const float4 *x, device float4 *out, constant uint *p,
                       uint i [[thread_position_in_grid]]) {
    const uint c = p[0], w = p[1], row = i / c, f = row % 16;
    const uint bin = f < 8 ? f - 1 : w + f - 15;
    out[i] = bin < w ? x[((row / 16) * w + bin) * c + i % c] : float4(0);
}

// Store the 16 fragments consumed by all eight SIMD groups at the same
// depth next to each other. Keep the original MPS matrix for short tails.
kernel void spec_weight_tiles(device const float *w, device float *tiles,
                              constant uint *p, uint i [[thread_position_in_grid]]) {
    const uint k = p[0], c = i / k, d = i % k;
    const uint block = (c / 128) * 128 * k + (d / 8) * 1024;
    tiles[block + (c % 128 / 8) * 64 + (d % 8) * 8 + c % 8] = w[i];
}

// A 32x128 output tile per group. The eight SIMD groups each accumulate
// 32 neighboring bins by 16 channels. Keep FP32 SIMD matrix accumulation
// in tap order. The MPP float product differs from MPS on Apple M5.
// kw=3 applies bias and SnakeBeta. kw=2 adds the shortcut and scatters
// one compact frequency phase. Only the final activations reach memory.
kernel void spec_direct(device const float *x, device const float *edges,
                        device const float *w, device float4 *y,
                        device const float4 *bias, device const float *extra, device const float *beta,
                        constant uint *p, uint group [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup float scratch[4096];
    threadgroup float *tile = scratch + simd * 512;
    constexpr uint M = 32, N = 128, R = 4, C = 2;
    const uint cin = p[0], cout = p[1], width = p[2], kw = p[3], pad = p[4];
    const uint pixel = (group / (cout / N)) * M;
    const uint col = group % (cout / N) * N + simd * 16;
    const uint src = pixel + p[5];
    const uint height = p[6], stride = p[7], phase = p[8];
    const uint k = 3 * kw * cin;
    device const float *base = w + (col / N) * N * k + simd * 128;
    simdgroup_float8x8 z[R][C];
    #pragma unroll
    for (uint r = 0; r < R; r++)
        for (uint c = 0; c < C; c++) z[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint tap = 0; tap < 3 * kw; ++tap) {
        const uint t = src / width + tap / kw - 1;
        if (t >= height) continue;
        device const float *rows[R];
        #pragma unroll
        for (uint r = 0; r < R; ++r) {
            const uint f = src % width + r * 8 + tap % kw - pad;
            rows[r] = f < width - 7 ? x + (t * width + f) * cin
                : edges + (t * 16 + (f == uint(-1) ? 0 : 8)) * cin;
        }
        #pragma unroll 2
        for (uint d = 0; d < cin; d += 8) {
            simdgroup_float8x8 weights[C];
            #pragma unroll
            for (uint c = 0; c < C; ++c)
                simdgroup_load(weights[c], base + (tap * cin + d) * N + c * 64, 8);
            #pragma unroll
            for (uint r = 0; r < R; ++r) {
                simdgroup_float8x8 ax;
                simdgroup_load(ax, rows[r] + d, cin);
                #pragma unroll
                for (uint c = 0; c < C; ++c)
                    simdgroup_multiply_accumulate(z[r][c], ax, weights[c], z[r][c]);
            }
        }
    }
    #pragma unroll
    for (uint r = 0; r < R; ++r)
        for (uint c = 0; c < C; ++c)
            simdgroup_store(z[r][c], tile + (r * 8) * 16 + c * 8, 16);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    // In the last upsampler group adjacent frequencies by float4 plane.
    const uint pixels = p[9], begin = p[10], id = tid % 32;
    const uint lane = pixels ? (id % 8) * 4 + id / 8 : id;
    const uint channel = col / 4 + lane % 4;
    for (uint j = 0; j < 4; j++) {
        const uint row = src + lane / 4 + j * 8;
        const float4 value = ((threadgroup float4 *)tile)[j * 32 + lane] + bias[channel];
        if (kw == 3) {
            const uint freq = row % width;
            const float4 s = sin(extra[freq] * value);
            y[row * (cout / 4) + channel] = value + s * s * beta[freq];
        } else {
            float4 residual = ((device const float4 *)extra)[row * (cout / 4) + channel];
            if (p[11]) residual += ((device const float4 *)beta)[channel];
            const uint dst = pixels ? channel * pixels + (row - begin) * stride + phase
                                    : (row * stride + phase) * (cout / 4) + channel;
            y[dst] = value + residual;
        }
    }
}

// Transpose four adjacent channels as a unit. Neighbouring lanes read
// adjacent float4s both here and in the final convolution.
kernel void spec_planes4(device const float4 *x, device float4 *planes, constant uint *p,
                         uint tid [[thread_index_in_threadgroup]],
                         uint group [[threadgroup_position_in_grid]]) {
    threadgroup float4 tile[16][17];
    const uint channels = p[0], pixels = p[1], begin = p[2];
    const uint blocks = (channels + 15) / 16;
    const uint c = group % blocks * 16, r = group / blocks * 16;
    const uint u = tid % 16, v = tid / 16;
    if (c + u < channels && r + v < pixels)
        tile[v][u] = x[(begin + r + v) * channels + c + u];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (c + v < channels && r + u < pixels)
        planes[(c + v) * pixels + r + u] = tile[u][v];
}

// Three adjacent output times share input rows. Each accumulator
// retains the scalar projection's dy, dx and channel order.
kernel void spec_output4(device const float4 *x, device const float4 *w,
                         device const float *bias, device float *out,
                         constant uint *p, uint i [[thread_position_in_grid]]) {
    constexpr uint rows = 3;
    const uint cin = p[0], h = p[1], width = p[2];
    const uint t = (i / width) * rows, f = i % width;
    float2 acc[rows];
    #pragma unroll
    for (uint r = 0; r < rows; ++r) acc[r] = float2(bias[0], bias[1]);
    for (uint dy = 0; dy < 6 + rows; ++dy) {
        const uint y = t + dy - 3;
        if (y >= h) continue;
        for (uint dx = 0; dx < 7; ++dx) {
            const uint col = f + dx - 3;
            if (col >= width) continue;
            for (uint c = 0; c < cin; ++c) {
                const float4 v = x[(c * h + y) * width + col];
                #pragma unroll
                for (uint r = 0; r < rows; ++r) {
                    if (dy - r >= 7) continue;
                    const uint tap = ((dy - r) * 7 + dx) * cin + c;
                    const float4 a = w[tap], b = w[49 * cin + tap];
                    #pragma unroll
                    for (uint j = 0; j < 4; ++j)
                        acc[r] += float2(a[j], b[j]) * v[j];
                }
            }
        }
    }
    #pragma unroll
    for (uint r = 0; r < rows; ++r) {
        if (t + r < h) {
            out[(t + r) * width + f] = acc[r].x;
            out[(h + t + r) * width + f] = acc[r].y;
        }
    }
}
