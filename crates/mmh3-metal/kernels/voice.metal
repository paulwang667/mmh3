// The two Gated DeltaNet projections each have 16 output channels.
// One SIMD group handles both for one row. Keep the M1 dot product in
// input order, including across the four components of each load.
kernel void gdn_gates(device const float4 *x [[buffer(0)]],
                      device const float4 *wa [[buffer(1)]],
                      device const float4 *wb [[buffer(2)]],
                      device float *a [[buffer(3)]],
                      device float *b [[buffer(4)]],
                      constant uint *p [[buffer(5)]],
                      uint t [[thread_position_in_grid]]) {
    if (t >= p[0] * 32) return;
    const uint row = t / 32, head = t % 16;
    const device float4 *w = (t % 32 < 16 ? wa : wb) + head * 512;
    float sum = 0;
    #pragma unroll(4)
    for (uint j = 0; j < 512; ++j) {
        const float4 values = x[row * 512 + j], weight = w[j];
        for (uint i = 0; i < 4; ++i)
            sum = fma(values[i], weight[i], sum);
    }
    (t % 32 < 16 ? a : b)[row * 16 + head] = sum;
}

// Apple Silicon. One SIMD group computes an output channel for one or
// two input rows, reusing the weights across the residual predictor pair.
kernel void short_f32(device const float4 *w [[buffer(0)]],
                      device const float4 *x [[buffer(1)]],
                      device float *y [[buffer(2)]],
                      constant uint *p [[buffer(3)]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint group [[threadgroup_position_in_grid]],
                      uint simd [[simdgroup_index_in_threadgroup]]) {
    const uint row = group * 8 + simd;
    if (row >= p[0]) return;
    const uint width = p[1] / 4;
    float4 a = 0, b = 0;
    for (uint k = lane; k < width; k += 32) {
        const float4 weight = w[row * width + k];
        a = fma(weight, x[k], a);
        if (p[2] == 2) b = fma(weight, x[width + k], b);
    }
    const float s0 = simd_sum((a.x + a.y) + (a.z + a.w));
    if (lane == 0) y[row] = s0;
    if (p[2] == 2) {
        const float s1 = simd_sum((b.x + b.y) + (b.z + b.w));
        if (lane == 0) y[p[0] + row] = s1;
    }
}

// BF16 model weights are the high 16 bits of an FP32 value. Expand them
// only in registers and keep the same accumulation order as short_f32.
kernel void short_bf16(device const ushort4 *w [[buffer(0)]],
                       device const float4 *x [[buffer(1)]],
                       device float *y [[buffer(2)]],
                       constant uint *p [[buffer(3)]],
                       uint lane [[thread_index_in_simdgroup]],
                       uint group [[threadgroup_position_in_grid]],
                       uint simd [[simdgroup_index_in_threadgroup]]) {
    const uint tiles = (p[0] + 7) / 8;
    const uint row = (group % tiles) * 8 + simd;
    if (row >= p[0]) return;
    const uint first = 2 * (group / tiles);
    const uint width = p[1] / 4;
    const bool pair = first + 1 < p[2];
    float4 a = 0, b = 0;
    for (uint k = lane; k < width; k += 32) {
        const float4 weight = as_type<float4>(uint4(w[row * width + k]) << 16);
        a = fma(weight, x[first * width + k], a);
        if (pair) b = fma(weight, x[(first + 1) * width + k], b);
    }
    const float s0 = simd_sum((a.x + a.y) + (a.z + a.w));
    if (lane == 0) y[first * p[0] + row] = s0;
    if (pair) {
        const float s1 = simd_sum((b.x + b.y) + (b.z + b.w));
        if (lane == 0) y[(first+1)*p[0] + row] = s1;
    }
}

// Inverse of AcousticWeight::from_f32, restoring the exact bit pattern.
inline float4 acoustic_expand(uint4 code, uint base) {
    const uint4 bits = ((code & 0x8000u) << 16) | ((code & 0x7ff8u) << 13) | (code & 7u);
    return as_type<float4>(bits + (base - 4u));
}

// A group shares a 32-deep activation tile and 64 weight rows across
// eight SIMD groups. The 52-row acoustic prompt fits in seven stripes:
// one SIMD group covers all seven for eight output channels, avoiding
// an eighth stripe and a second load of the same weight fragment.
template <uint Height, bool Quantized, bool Packed = false, bool Compact = false,
          bool BFloat = false, bool HalfTileTail = false>
inline void voice_projection(device const uchar *w, device const float *x,
                             device float *y, constant uint *p,
                             uint tid, uint group, uint simd,
                             threadgroup float *scratch, device const float *bias = nullptr,
                             device const float *residual = nullptr) {
    const uint n = p[0], k = p[1], m = p[2];
    const uint tiles = (m + Height - 1) / Height;
    const uint start = group % tiles * Height, base = group / tiles * 64;
    constexpr uint Rows = Height == 56 ? 7 : Height / 16;
    constexpr uint Cols = Height == 56 ? 1 : 2;
    // Pair adjacent SIMD groups on the same 16 output channels for
    // the two 24-row halves of a microphone window.
    constexpr bool paired = Height == 48 && Quantized;
    const uint row = (paired ? simd % 2 : simd * Cols / 8) * Rows * 8;
    const uint col = (paired ? simd / 2 * Cols : simd * Cols % 8) * 8;
    const uint valid = min(m - start, Height);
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
        float4 x1;
        if (Height > 32)
            x1 = *((device const float4 *)(x + min(src + 32, m - 1) * k + i));

        float4 w0, w1;
        if (Quantized) {
            const device uchar *block = w + ((size_t(base) + tid / 4) * (k / 32) + depth / 32) * 34;
            const float scale = float(*((device const half *)block));
            const device packed_char4 *q = (device const packed_char4 *)(block + 2 + (tid % 4) * 8);
            w0 = float4(char4(q[0])) * scale;
            w1 = float4(char4(q[1])) * scale;
        } else if (BFloat) {
            const device ushort4 *tile = (device const ushort4 *)w + (size_t(base) * k + depth * 64) / 4;
            w0 = as_type<float4>(uint4(tile[tid]) << 16);
            w1 = as_type<float4>(uint4(tile[tid + 256]) << 16);
        } else if (Compact) {
            const device ushort4 *tile = (device const ushort4 *)w + (size_t(base) * k + depth * 64) / 4;
            w0 = acoustic_expand(uint4(tile[tid]), p[4]);
            w1 = acoustic_expand(uint4(tile[tid + 256]), p[4]);
        } else if (Packed) {
            const device float4 *tile = (device const float4 *)w + (size_t(base) * k + depth * 64) / 4;
            w0 = tile[tid];
            w1 = tile[tid + 256];
        } else {
            const device float *weight = (device const float *)w + (base + tid / 8) * k + i;
            w0 = *((device const float4 *)weight);
            w1 = HalfTileTail && base + 32 >= n ? float4(0) :
                *((device const float4 *)(weight + 32 * k));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ((threadgroup float4 *)a)[tid] = x0;
        if (tid + 256 < Height * 8)
            ((threadgroup float4 *)a)[tid + 256] = x1;
        ((threadgroup float4 *)b)[Quantized ? 2 * tid : tid] = w0;
        ((threadgroup float4 *)b)[Quantized ? 2 * tid + 1 : tid + 256] = w1;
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

    // The 48 x 64 result fits in the now unused input and weight tiles.
    // Apply the bias and following operation before writing to device memory.
    if (Packed && p[3] != 0) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint r = 0; r < Rows; ++r) {
            #pragma unroll
            for (uint c = 0; c < Cols; ++c)
                simdgroup_store(z[r][c], scratch + (row + 8*r)*64 + col + 8*c, 64);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float offset = bias[base + tid % 64];
        for (uint i = tid; i < valid * 64; i += 256) {
            const uint dst = (start + i / 64) * n + base + i % 64;
            const float value = scratch[i] + offset;
            y[dst] = p[3] == 2 ? gelu_erf(value) : p[3] == 3 ? residual[dst] + value
                   : p[3] == 4 ? gelu_tanh(value) : value;
        }
        return;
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
            if (HalfTileTail && base + channel >= n) continue;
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

// Reorder exact BF16 weights once at load. Four-row kernels read groups
// of four consecutive inputs across all outputs. Other short batches use
// the same 64 x 32 tiles as the acoustic tower.
kernel void codec_pack(device const uint *src [[buffer(0)]],
                       device ushort *dst [[buffer(1)]],
                       constant uint *p [[buffer(2)]],
                       uint i [[thread_position_in_grid]]) {
    const uint n = p[0], k = p[1];
    if (i >= n * k) return;
    uint row, col;
    if (p[2] == 4) {
        row = (i / 4) % n;
        col = (i / 4 / n) * 4 + i % 4;
    } else {
        const uint tile = i / (64 * 32);
        row = tile / (k / 32) * 64 + (i / 32) % 64;
        col = tile % (k / 32) * 32 + i % 32;
    }
    dst[i] = ushort(src[p[3] ? col * n + row : row * k + col] >> 16);
}

kernel void codec_four_rows(device const ushort4 *w [[buffer(0)]],
                            device const float4 *x [[buffer(1)]],
                            device float *y [[buffer(2)]],
                            constant uint *p [[buffer(3)]],
                            uint col [[thread_position_in_grid]]) {
    const uint n = p[0], depth = p[1] / 4;
    if (col >= n) return;
    float4 sums[4] = {};
    #pragma unroll(2)
    for (uint i = 0; i < depth; ++i) {
        const float4 wt = as_type<float4>(uint4(w[i * n + col]) << 16);
        #pragma unroll
        for (uint r = 0; r < 4; ++r)
            sums[r] = fma(wt, x[r * depth + i], sums[r]);
    }
    // Retain the four independent partial sums and ordered final reduction
    // of the M1 four-row projection.
    for (uint r = 0; r < 4; ++r) {
        const float4 v = sums[r];
        y[r * n + col] = ((v.x + v.y) + v.z) + v.w;
    }
}

kernel void codec_tile(device const uchar *w [[buffer(0)]],
                       device const float *x [[buffer(1)]],
                       device float *y [[buffer(2)]],
                       constant uint *p [[buffer(3)]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint group [[threadgroup_position_in_grid]],
                       uint simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup float scratch[(32 + 64) * 32];
    voice_projection<32, false, false, false, true>(w, x, y, p, tid, group, simd, scratch);
}

kernel void q8_0_block_mm(device const uchar *w [[buffer(0)]],
                          device const float *x [[buffer(1)]],
                          device float *y [[buffer(2)]],
                          constant uint *p [[buffer(3)]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint group [[threadgroup_position_in_grid]],
                          uint simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup float scratch[(32 + 64) * 32];
    voice_projection<32, true>(w, x, y, p, tid, group, simd, scratch);
}

kernel void q8_0_window_mm(device const uchar *w [[buffer(0)]],
                           device const float *x [[buffer(1)]],
                           device float *y [[buffer(2)]],
                           constant uint *p [[buffer(3)]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint group [[threadgroup_position_in_grid]],
                           uint simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup float scratch[(64 + 64) * 32];
    voice_projection<64, true>(w, x, y, p, tid, group, simd, scratch);
}

kernel void q8_0_audio_rows(device const uchar *w [[buffer(0)]],
                           device const float *x [[buffer(1)]],
                           device float *y [[buffer(2)]],
                           constant uint *p [[buffer(3)]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint group [[threadgroup_position_in_grid]],
                           uint simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup float scratch[(48 + 64) * 32];
    voice_projection<48, true>(w, x, y, p, tid, group, simd, scratch);
}

kernel void q8_0_acoustic_mm(device const uchar *w [[buffer(0)]],
                           device const float *x [[buffer(1)]],
                           device float *y [[buffer(2)]],
                           constant uint *p [[buffer(3)]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint group [[threadgroup_position_in_grid]],
                           uint simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup float scratch[(56 + 64) * 32];
    voice_projection<56, true>(w, x, y, p, tid, group, simd, scratch);
}

kernel void acoustic_f32(device const uchar *w [[buffer(0)]],
                         device const float *x [[buffer(1)]],
                         device float *y [[buffer(2)]],
                         constant uint *p [[buffer(3)]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint group [[threadgroup_position_in_grid]],
                         uint simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup float scratch[(48 + 64) * 32];
    voice_projection<48, false>(w, x, y, p, tid, group, simd, scratch);
}

// Stride-two mel convolutions have 480 channels (seven full tiles and
// one half tile). Each chunk contributes a whole number of 8-row stripes.
kernel void audio_conv(device const uchar *w [[buffer(0)]],
                       device const float *x [[buffer(1)]],
                       device float *y [[buffer(2)]],
                       constant uint *p [[buffer(3)]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint group [[threadgroup_position_in_grid]],
                       uint simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup float scratch[(64 + 64) * 32];
    voice_projection<64, false, false, false, false, true>(w, x, y, p, tid, group, simd, scratch);
}

// Store each 64-output by 32-input tile contiguously, once at load.
kernel void acoustic_pack(device const float4 *w [[buffer(0)]],
                          device float4 *packed [[buffer(1)]],
                          constant uint *p [[buffer(2)]],
                          uint i [[thread_position_in_grid]]) {
    if (i >= p[0]) return;
    const uint tile = i / 512, width = p[1] / 4;
    const uint row = tile / (width / 8) * 64 + (i / 8) % 64;
    packed[i] = w[row * width + tile % (width / 8) * 8 + i % 8];
}

kernel void acoustic_packed_f32(device const uchar *w [[buffer(0)]],
                                device const float *x [[buffer(1)]],
                                device float *y [[buffer(2)]],
                                device const float *bias [[buffer(3)]],
                                device const float *residual [[buffer(4)]],
                                constant uint *p [[buffer(5)]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint group [[threadgroup_position_in_grid]],
                                uint simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup float scratch[(48 + 64) * 32];
    voice_projection<48, false, true>(w, x, y, p, tid, group, simd, scratch, bias, residual);
}

kernel void acoustic_compact(device const uchar *w [[buffer(0)]],
                                device const float *x [[buffer(1)]],
                                device float *y [[buffer(2)]],
                                device const float *bias [[buffer(3)]],
                                device const float *residual [[buffer(4)]],
                                constant uint *p [[buffer(5)]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint group [[threadgroup_position_in_grid]],
                                uint simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup float scratch[(48 + 64) * 32];
    voice_projection<48, false, true, true>(w, x, y, p, tid, group, simd, scratch, bias, residual);
}

kernel void vision_bf16(device const uchar *w [[buffer(0)]],
                                device const float *x [[buffer(1)]],
                                device float *y [[buffer(2)]],
                                device const float *bias [[buffer(3)]],
                                device const float *residual [[buffer(4)]],
                                constant uint *p [[buffer(5)]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint group [[threadgroup_position_in_grid]],
                                uint simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup float scratch[(64 + 64) * 32];
    voice_projection<64, false, true, false, true>(w, x, y, p, tid, group, simd, scratch, bias, residual);
}
