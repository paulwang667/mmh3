#include <metal_stdlib>
using namespace metal;
// Integer exponent bits also catch infinities and NaNs under fast math.
kernel void first_nonfinite(device const uint *bits [[buffer(0)]],
                            device atomic_uint *first [[buffer(1)]],
                            constant uint *p [[buffer(2)]],
                            uint i [[thread_position_in_grid]]) {
    if (i < p[0] && (bits[i] & 0x7f800000u) == 0x7f800000u)
        atomic_fetch_min_explicit(first + p[1], i, memory_order_relaxed);
}

float load_value(device const uchar *x, uint i, uint type) {
    if (type == 0)
        return ((device const float *)x)[i];
    if (type == 1)
        return float(((device const half *)x)[i]);
    if (type == 2)
        return as_type<float>(uint(((device const ushort *)x)[i]) << 16);
    return float(((device const char *)x)[i]);
}

kernel void fill_zero(device float *y [[buffer(0)]], constant uint *p [[buffer(1)]],
                      uint i [[thread_position_in_grid]]) {
    if (i < p[0])
        y[i] = 0;
}

kernel void convert_float(device const uchar *x [[buffer(0)]], device float *y [[buffer(1)]],
                          constant uint *p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < p[0])
        y[i] = load_value(x, i + p[2], p[1]);
}

kernel void binary_op(device const float *a [[buffer(0)]], device const float *b [[buffer(1)]],
                      device float *y [[buffer(2)]], constant uint *p [[buffer(3)]],
                      uint i [[thread_position_in_grid]]) {
    if (i < p[0])
        y[i] = p[2] == 0 ? a[i] + b[i % p[1]] : a[i] * b[i % p[1]];
}

kernel void modulation(device const float *x [[buffer(0)]], device const float *m [[buffer(1)]],
                       device const uint *rows [[buffer(2)]],
                       device const float *delta [[buffer(3)]], device float *out [[buffer(4)]],
                       constant uint *p [[buffer(5)]], uint i [[thread_position_in_grid]]) {
    if (i >= p[0])
        return;
    uint width = p[1], base = rows[i / width] * p[2] + i % width;
    float a = m[base + p[3] * width], b = m[base + p[4] * width];
    out[i] = p[5] ? x[i] + delta[i] * a : x[i] * (1 + b) + a;
}

// x + delta × scale, with `scale` a row of p[1] values: a residual stream taking a scaled block.
kernel void add_scaled(device const float *x [[buffer(0)]], device const float *delta [[buffer(1)]],
                       device const float *scale [[buffer(2)]], device float *y [[buffer(3)]],
                       constant uint *p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i < p[0])
        y[i] = x[i] + delta[i] * scale[i % p[1]];
}

// erfc(x) for x ≥ 0 by the Chebyshev fit of Numerical Recipes, within 1.2e-7 of it relatively.
// Metal has no error function, and GELU needs one close to FP32's own.
float erfc_positive(float x) {
    const float t = 1 / (1 + 0.5f * x);
    const float series =
        -1.26551223f +
        t * (1.00002368f +
             t * (0.37409196f +
                  t * (0.09678418f +
                       t * (-0.18628806f +
                            t * (0.27886807f + t * (-1.13520398f +
                                                    t * (1.48851587f + t * (-0.82215223f +
                                                                            t * 0.17087277f))))))));
    return t * exp(-x * x + series);
}

// GELU with the exact error function: x · Φ(x). Each side takes the complement of the tail, so
// neither loses precision where Φ(x) is near 0 or 1.
float gelu_erf(float v) {
    const float tail = 0.5f * erfc_positive(abs(v) * 0.70710678118654752f);
    return v < 0 ? v * tail : v - v * tail;
}

// GELU with the tanh approximation. Metal's tanh is NaN for large arguments, so they are clamped
// where it is ±1 in FP32 already.
float gelu_tanh(float v) {
    const float inner = 0.79788456080286536f * (v + 0.044715f * v * v * v);
    return 0.5f * v * (1 + tanh(clamp(inner, -10.0f, 10.0f)));
}

// p[1] picks the operation: 0 scales by p[2], 1 is SiLU, 2 clamps to ±p[2], 3 is GELU with the
// tanh approximation and 4 GELU with the error function.
kernel void unary_op(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
                     constant uint *p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= p[0])
        return;
    float v = x[i], s = as_type<float>(p[2]);
    y[i] = p[1] == 0   ? v * s
           : p[1] == 1 ? v / (1 + exp(-v))
           : p[1] == 2 ? clamp(v, -s, s)
           : p[1] == 3 ? gelu_tanh(v)
           : p[1] == 4 ? gelu_erf(v)
           : p[1] == 5 ? 1.0f / (1.0f + exp(-v))
           : p[1] == 6 ? (v > 20.0f ? v : log(1.0f + exp(v)))
                       : v;
}

kernel void slice_rows(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
                       constant uint *p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < p[0])
        y[i] = x[(i / p[2] + p[3]) * p[1] + i % p[2] + p[4]];
}

// Assemble the DiT tower input without materializing the audio sum.
kernel void dit_pack(device const float *prefix, device const float *time,
                     device const float *input, device const float *music,
                     device float *out, constant uint *p, uint i [[thread_position_in_grid]]) {
    if (i >= p[2]) return;
    if (i < p[0]) out[i] = prefix[i];
    else if (i < p[1]) out[i] = time[i - p[0]];
    else out[i] = input[i - p[1]] + music[i - p[1]];
}

kernel void copy_rows(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
                      constant uint *p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < p[0])
        y[(i / p[1] + p[3]) * p[2] + i % p[1] + p[4]] = x[i];
}

// Packed words work for the FP16 and FP32 rows read by attention.
kernel void gather_indexed_rows(device const uint4 *x [[buffer(0)]],
                                device const uint *indices [[buffer(1)]],
                                device uint4 *y [[buffer(2)]], constant uint *p [[buffer(3)]],
                                uint i [[thread_position_in_grid]]) {
    if (i < p[0] * p[1])
        y[i] = x[indices[i / p[1]] * p[1] + i % p[1]];
}

kernel void scatter_indexed_rows(device const uint4 *x [[buffer(0)]],
                                 device const uint *indices [[buffer(1)]],
                                 device uint4 *y [[buffer(2)]], constant uint *p [[buffer(3)]],
                                 uint i [[thread_position_in_grid]]) {
    if (i < p[0] * p[1])
        y[indices[i / p[1]] * p[1] + i % p[1]] = x[i];
}

// Feature expansion gives each DiT row a 2 × 2 patch of the finer grid. The global
// rows follow the pixel rows, with a zero class token after each block's registers.
kernel void dwd_expand_rows(device const float *expanded [[buffer(0)]],
                            device const float *registers [[buffer(1)]],
                            device float *hidden [[buffer(2)]], constant uint *p [[buffer(3)]],
                            uint i [[thread_position_in_grid]]) {
    const uint height = p[0], width = p[1], video_rows = p[2], dim = p[4];
    const uint row = i / dim, col = i % dim;
    if (row >= p[3])
        return;
    if (row < video_rows) {
        const uint t = row / (height * width), y = row / width % height, x = row % width;
        const uint coarse = (t * (height / 2) + y / 2) * (width / 2) + x / 2;
        const uint fine = (y % 2) * 2 + x % 2;
        hidden[i] = expanded[(coarse * 4 + fine) * dim + col];
    } else {
        const uint reg = (row - video_rows) % p[5];
        hidden[i] = reg < p[6] ? registers[reg * dim + col] : 0.0f;
    }
}

// Unpatchify projected [token, channel, time, y, x] rows into planar RGB and undo normalization.
kernel void dwd_pixels(device const float *projected [[buffer(0)]], device float *rgb [[buffer(1)]],
                       constant uint *p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= p[0])
        return;
    constexpr float mean[] = {-0.03f, -0.088f, -0.188f};
    constexpr float deviation[] = {0.458f, 0.448f, 0.45f};
    const uint patch_frames = p[3], height = p[4], width = p[5], patch = p[6];
    const uint plane = height * width;
    const uint x = i % width, y = i / width % height, channel = i / plane % 3;
    const uint frame = i / (3 * plane);
    const uint token =
        (frame / patch_frames * (height / patch) + y / patch) * (width / patch) + x / patch;
    const uint source =
        (((token * 3 + channel) * patch_frames + frame % patch_frames) * patch + y % patch) *
            patch +
        x % patch;
    const uint destination = (channel * p[1] + p[2] + frame) * plane + i % plane;
    rgb[destination] =
        clamp((projected[source] * deviation[channel] + mean[channel] + 1.0f) * 0.5f, 0.0f, 1.0f);
}

kernel void embedding(device const uchar *x [[buffer(0)]], device const uint *indices [[buffer(1)]],
                      device float *y [[buffer(2)]], constant uint *p [[buffer(3)]],
                      uint i [[thread_position_in_grid]]) {
    if (i < p[0])
        y[i] = load_value(x, indices[i / p[1]] * p[1] + i % p[1], p[2]);
}

// The values a thread keeps of a row it normalizes: rows of up to 256 × ROW_VALUES values, which
// both models' are, are read once rather than once a pass.
constant constexpr uint ROW_VALUES = 24;

// The sum over a threadgroup of 256 threads, which every thread gets.
float row_sum(float v, threadgroup float *scratch, uint tid) {
    v = simd_sum(v);
    if (tid % 32 == 0)
        scratch[tid / 32] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0;
    for (uint i = 0; i < 8; ++i)
        sum += scratch[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sum;
}

// One row of normalize, and with MODULATE of normalize_modulate: `x` and `y` point at the row, and
// `table` at its row of the modulation table.
template <bool MODULATE>
void normalize_row(device const float *x, device const float *w, device float *y, uint width,
                   float epsilon, bool center, device const float *table, uint shift, uint scale,
                   uint tid, threadgroup float *scratch) {
    const bool kept = width <= 256 * ROW_VALUES;
    float v[ROW_VALUES], sum = 0;
    if (kept) {
        _Pragma("clang loop unroll(full)") for (uint i = 0; i < ROW_VALUES; ++i) {
            const uint c = tid + i * 256;
            v[i] = c < width ? x[c] : 0;
            sum += v[i];
        }
    } else {
        for (uint c = tid; c < width; c += 256)
            sum += x[c];
    }
    const float mean = center ? row_sum(sum, scratch, tid) / width : 0;

    float squares = 0;
    if (kept) {
        _Pragma("clang loop unroll(full)") for (uint i = 0; i < ROW_VALUES; ++i) {
            const float d = tid + i * 256 < width ? v[i] - mean : 0;
            squares += d * d;
        }
    } else {
        for (uint c = tid; c < width; c += 256)
            squares += (x[c] - mean) * (x[c] - mean);
    }
    const float inv = rsqrt(row_sum(squares, scratch, tid) / width + epsilon);

    auto write = [&](uint c, float value) {
        float normalized = (value - mean) * inv * w[c];
        if (MODULATE)
            normalized = normalized * (1 + table[scale * width + c]) + table[shift * width + c];
        y[c] = normalized;
    };
    if (kept) {
        _Pragma("clang loop unroll(full)") for (uint i = 0; i < ROW_VALUES;
                                                ++i) if (tid + i * 256 < width)
            write(tid + i * 256, v[i]);
    } else {
        for (uint c = tid; c < width; c += 256)
            write(c, x[c]);
    }
}

// Match mul -> zero prefix -> concat -> add. Do not contract the product
// into the final add, even for non-power-of-two refiner scales.
kernel void add_scaled_suffix(device const float *x, device const float *update,
                              device const float *scale, device float *out,
                              constant uint *p, uint i [[thread_position_in_grid]]) {
    #pragma clang fp contract(off)
    float delta = i < p[0] ? 0.0f : update[i - p[0]] * scale[i % p[1]];
    out[i] = x[i] + delta;
}

// Keep the eight input values per thread in registers across the reduction.
kernel void add_rms_2048(device const float *x [[buffer(0)]],
                         device const float *delta [[buffer(1)]],
                         device const float *w [[buffer(2)]],
                         device float *stream [[buffer(3)]],
                         device float *y [[buffer(4)]],
                         constant uint *p [[buffer(5)]],
                         uint row [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float scratch[8];
    float v[8], ss = 0;
    const uint base = row * 2048 + tid;
    #pragma unroll
    for (uint j = 0; j < 8; ++j) {
        const uint i = base + j * 256;
        v[j] = x[i] + delta[i];
        stream[i] = v[j];
        ss += v[j] * v[j];
    }
    const float inv = rsqrt(row_sum(ss, scratch, tid) / 2048.0f + as_type<float>(p[0]));
    #pragma unroll
    for (uint j = 0; j < 8; ++j)
        y[base + j * 256] = v[j] * inv * w[tid + j * 256];
}

kernel void normalize(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]],
                      device float *y [[buffer(2)]], constant uint *p [[buffer(3)]],
                      uint row [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_threadgroup]]) {
    threadgroup float scratch[8];
    const uint width = p[0];
    normalize_row<false>(x + row * width, w, y + row * width, width, as_type<float>(p[1]), p[2], x,
                         0, 0, lane, scratch);
}

// normalize without centering, followed by modulation's x × (1 + scale) + shift, in one pass over
// a row. The row's scale and shift are chunks p[4] and p[3] of its row of the modulation table.
kernel void normalize_modulate(device const float *x [[buffer(0)]],
                               device const float *w [[buffer(1)]],
                               device const float *m [[buffer(2)]],
                               device const uint *rows [[buffer(3)]], device float *y [[buffer(4)]],
                               constant uint *p [[buffer(5)]],
                               uint row [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_threadgroup]]) {
    threadgroup float scratch[8];
    const uint width = p[0];
    normalize_row<true>(x + row * width, w, y + row * width, width, as_type<float>(p[1]), false,
                        m + rows[row] * p[2], p[3], p[4], lane, scratch);
}

// The maximum over a threadgroup of 256 threads, which every thread gets.
float row_max(float v, threadgroup float *scratch, uint tid) {
    v = simd_max(v);
    if (tid % 32 == 0)
        scratch[tid / 32] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float maximum = scratch[0];
    for (uint i = 1; i < 8; ++i)
        maximum = max(maximum, scratch[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return maximum;
}

// softmax(p[1] · row) of rows of p[0] values, a threadgroup a row: the scores of an attention
// whose products run as matrix products.
kernel void softmax_rows(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
                         constant uint *p [[buffer(2)]], uint row [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_threadgroup]]) {
    threadgroup float scratch[8];
    const uint width = p[0];
    const float scale = as_type<float>(p[1]);
    device const float *source = x + size_t(row) * width;
    device float *destination = y + size_t(row) * width;
    float maximum = -INFINITY;
    for (uint c = lane; c < width; c += 256)
        maximum = max(maximum, source[c] * scale);
    maximum = row_max(maximum, scratch, lane);
    float sum = 0;
    for (uint c = lane; c < width; c += 256)
        sum += exp(source[c] * scale - maximum);
    const float inverse = 1 / row_sum(sum, scratch, lane);
    for (uint c = lane; c < width; c += 256)
        destination[c] = exp(source[c] * scale - maximum) * inverse;
}

// [p[1] rows, p[2] columns] to [columns, rows].
kernel void transpose(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
                      constant uint *p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < p[0])
        y[i] = x[(i % p[1]) * p[2] + i / p[1]];
}

kernel void rotary(device const float *x [[buffer(0)]], device const float *angles [[buffer(1)]],
                   device float *y [[buffer(2)]], constant uint *p [[buffer(3)]],
                   uint i [[thread_position_in_grid]]) {
    if (i >= p[0])
        return;
    uint c = i % p[2], pairs = p[3];
    if (c >= 2 * pairs) {
        y[i] = x[i];
        return;
    }

    uint pair = c % pairs;
    float a = angles[(i / p[1]) * pairs + pair];
    uint start = i - c;
    float first = x[start + pair], second = x[start + pair + pairs];
    y[i] = c < pairs ? first * cos(a) - second * sin(a) : first * sin(a) + second * cos(a);
}

kernel void hadamard(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
                     constant uint *p [[buffer(2)]], uint block [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_threadgroup]]) {
    threadgroup float values[256];
    values[lane] = x[block * 256 + lane];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // ConvRot uses the regular radix-4 Hadamard, not the Sylvester radix-2 transform.

    for (uint s = 1; s < 256; s *= 4) {
        uint digit = (lane / s) % 4, base = lane - digit * s;
        float a = values[base], b = values[base + s], c = values[base + 2 * s],
              d = values[base + 3 * s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        values[lane] = digit == 0   ? a + b + c - d
                       : digit == 1 ? a + b - c + d
                       : digit == 2 ? a - b + c + d
                                    : -a + b + c + d;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    y[block * 256 + lane] = values[lane] * (1.0f / 16.0f);
}

// During single-token decoding all eight SIMD groups score independent
// keys, then each thread folds one value channel in the original row order.
// This uses 1 KiB of shared storage and never pads seven nonexistent queries.
kernel void attention_decode_256(device const float *q [[buffer(0)]],
                                 device const float *k [[buffer(1)]],
                                 device const float *v [[buffer(2)]],
                                 device float *out [[buffer(3)]],
                                 constant uint *p [[buffer(4)]],
                                 uint head [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint simd [[simdgroup_index_in_threadgroup]]) {
    const uint stride = p[2] * 256;
    const uint offset = head / (p[1] / p[2]) * 256;
    threadgroup float scores[256];
    float query[8];
    for (uint c = 0; c < 8; ++c)
        query[c] = q[head * 256 + lane + 32 * c];
    float maximum = -INFINITY, total = 0, acc = 0;
    for (uint base = 0; base < p[0]; base += 256) {
        const uint length = min(256u, p[0] - base);
        for (uint t = simd; t < length; t += 8) {
            float dot = 0;
            for (uint c = 0; c < 8; ++c)
                dot += query[c] * k[(base + t) * stride + offset + lane + 32 * c];
            float score = simd_sum(dot) * rsqrt(float(p[3]));
            if (lane == 0) scores[t] = score;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint t = 0; t < length; ++t) {
            float score = scores[t];
            float next = max(maximum, score), correction = exp(maximum - next);
            float probability = exp(score - next);
            acc = acc * correction + probability * v[(base + t) * stride + offset + tid];
            total = total * correction + probability;
            maximum = next;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    out[head * 256 + tid] = acc / total;
}

// Eight queries share a K/V tile. Each SIMD group owns one query, keeping softmax
// and output accumulators in registers; only tile loads need threadgroup barriers.
template <uint D>
void tiled_attention(device const float *q, device const float *k, device const float *v,
                     device float *o, constant uint *p, uint group, uint tid, uint lane, uint simd,
                     threadgroup float *keys, threadgroup float *values) {
    constexpr uint TILE = 16, QUERIES = 8, LANES = 32;
    uint heads = p[1], kv_heads = p[2], dim = p[3];
    const uint groups_per_window = ((p[5] + QUERIES - 1) / QUERIES) * heads;
    const uint window = group / groups_per_window;
    q += size_t(window) * p[5] * heads * dim;
    o += size_t(window) * p[5] * heads * dim;
    k += size_t(window) * p[0] * kv_heads * dim;
    v += size_t(window) * p[0] * kv_heads * dim;
    group %= groups_per_window;
    const uint head = group % heads;
    uint first = (group / heads) * QUERIES, row = first + simd;
    uint kh = head / (heads / kv_heads);
    const uint prefix = p[4] ? p[0] - p[5] : 0;
    uint count = p[4] ? min(p[0], prefix + first + QUERIES) : p[0];
    float query[D / LANES], acc[D / LANES];

    for (uint c = 0; c < D / LANES; ++c) {
        uint col = lane + c * LANES;
        query[c] = row < p[5] && col < dim ? q[(row * heads + head) * dim + col] : 0;
        acc[c] = 0;
    }

    float maximum = -INFINITY, total = 0;
    for (uint base = 0; base < count; base += TILE) {
        uint length = min(TILE, count - base);
        for (uint i = tid; i < length * D; i += 256) {
            uint t = i / D, col = i % D;
            uint offset = ((base + t) * kv_heads + kh) * dim + col;
            keys[i] = col < dim ? k[offset] : 0;
            values[i] = col < dim ? v[offset] : 0;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (row < p[5]) {
            for (uint t = 0; t < length; ++t) {
                if (p[4] && base + t > prefix + row)
                    break;
                float dot = 0;
                for (uint c = 0; c < D / LANES; ++c)
                    dot += query[c] * keys[t * D + lane + c * LANES];
                float score = simd_sum(dot) * rsqrt(float(dim));
                float next = max(maximum, score), correction = exp(maximum - next);
                float probability = exp(score - next);
                for (uint c = 0; c < D / LANES; ++c)
                    acc[c] = acc[c] * correction + probability * values[t * D + lane + c * LANES];
                total = total * correction + probability;
                maximum = next;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row < p[5]) {
        for (uint c = 0; c < D / LANES; ++c) {
            uint col = lane + c * LANES;
            if (col < dim)
                o[(row * heads + head) * dim + col] = acc[c] / total;
        }
    }
}
#define ATTENTION(D)                                                                               \
    kernel void attention_##D(                                                                     \
        device const float *q [[buffer(0)]], device const float *k [[buffer(1)]],                  \
        device const float *v [[buffer(2)]], device float *o [[buffer(3)]],                        \
        constant uint *p [[buffer(4)]], uint group [[threadgroup_position_in_grid]],               \
        uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],         \
        uint simd [[simdgroup_index_in_threadgroup]]) {                                            \
        threadgroup float keys[16 * D], values[16 * D];                                            \
        tiled_attention<D>(q, k, v, o, p, group, tid, lane, simd, keys, values);                   \
    }
ATTENTION(32)
ATTENTION(64)
ATTENTION(128)
ATTENTION(256)
#undef ATTENTION
// im2col rows of sequences of p[1] samples, p[2] channels each, for a kernel of p[3] taps p[4]
// apart that steps p[5] samples a row over p[6] samples of zero padding, giving p[7] rows a
// sequence. The rows start at output row p[8], so that a long signal's go a slice at a time.
kernel void audio_columns(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
                          constant uint *p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= p[0])
        return;
    uint channels = p[2], kernel_size = p[3], row = i / (channels * kernel_size) + p[8],
         tap = i / channels % kernel_size;
    int source = int(row % p[7] * p[5] + tap * p[4]) - int(p[6]);
    y[i] = source >= 0 && source < int(p[1])
               ? x[((row / p[7]) * p[1] + source) * channels + i % channels]
               : 0;
}

kernel void audio_reorder_weight(device const uchar *x [[buffer(0)]], device float *y [[buffer(1)]],
                                 constant uint *p [[buffer(2)]],
                                 uint i [[thread_position_in_grid]]) {
    if (i >= p[0])
        return;
    uint inputs = p[1], outputs = p[2], kernel_size = p[3], input = i % inputs;
    uint tap = p[4] ? i / (inputs * outputs) : i / inputs % kernel_size;
    uint output = p[4] ? i / inputs % outputs : i / (inputs * kernel_size);
    uint source = p[4] ? (input * outputs + output) * kernel_size + tap
                       : (output * inputs + input) * kernel_size + tap;
    y[i] = load_value(x, source, p[5]);
}

kernel void audio_transpose(device const float *x [[buffer(0)]],
                            device const float *bias [[buffer(1)]], device float *y [[buffer(2)]],
                            constant uint *p [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i >= p[0])
        return;
    uint channels = p[3], c = i % channels, t = i / channels % p[2],
         sequence = i / (channels * p[2]);
    int padding = int(p[4] - p[5]) / 2;
    float sum = bias[c];

    for (int tap = (int(t) + padding) % int(p[5]); tap < int(p[4]); tap += p[5]) {
        int shifted = int(t) + padding - tap;
        if (shifted < 0)
            break;
        uint source = uint(shifted) / p[5];
        if (source < p[1])
            sum += x[((sequence * p[1] + source) * p[4] + tap) * channels + c];
    }

    y[i] = sum;
}

kernel void audio_snake(device const float *x [[buffer(0)]],
                        device const float *parameters [[buffer(1)]],
                        device const float *up [[buffer(2)]],
                        device const float *down [[buffer(3)]], device float *y [[buffer(4)]],
                        constant uint *p [[buffer(5)]], uint i [[thread_position_in_grid]]) {
    if (i >= p[0])
        return;
    int length = p[1], channels = p[2], channel = i % channels, time = i / channels % length,
        sequence = i / (channels * length);
    float alpha = parameters[channel], inv_beta = parameters[channels + channel], sum = 0;
    for (int tap = 0; tap < 12; ++tap) {
        int position = clamp(2 * time + tap - 5, 0, 2 * length - 1), shifted = position + 15;
        float value = 0;
        for (int j = shifted % 2; j < 12; j += 2) {
            int source = clamp((shifted - j) / 2 - 5, 0, length - 1);
            value += up[j] * x[(sequence * length + source) * channels + channel];
        }

        value *= 2;
        float sine = sin(alpha * value);
        sum += down[tap] * (value + sine * sine * inv_beta);
    }

    y[i] = sum;
}

// Snake with one parameter per channel of p[1], which the audio encoder uses as both α and β:
// x + sin²(αx) / (α + 1e-9).
kernel void audio_encoder_snake(device const float *x [[buffer(0)]],
                                device const float *alpha [[buffer(1)]],
                                device float *y [[buffer(2)]], constant uint *p [[buffer(3)]],
                                uint i [[thread_position_in_grid]]) {
    if (i >= p[0])
        return;
    float a = alpha[i % p[1]], v = x[i], sine = sin(a * v);
    y[i] = v + sine * sine / (a + 1e-9f);
}

// The mean of the p[1] heads of p[2] values in a row of attention output, then average pooling
// of the head's values down to p[3] groups, bounded as adaptive pooling bounds them.
kernel void audio_pool_heads(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
                             constant uint *p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= p[0])
        return;
    uint heads = p[1], dim = p[2], outputs = p[3], output = i % outputs, row = i / outputs;
    uint start = output * dim / outputs, end = (output * dim + dim + outputs - 1) / outputs;
    float sum = 0;
    for (uint head = 0; head < heads; ++head)
        for (uint c = start; c < end; ++c)
            sum += x[(row * heads + head) * dim + c];
    y[i] = sum / float(heads * (end - start));
}

// GeGLU: the gate through GELU with the tanh approximation, times the value.
kernel void audio_geglu(device const float *gate [[buffer(0)]],
                        device const float *value [[buffer(1)]], device float *y [[buffer(2)]],
                        constant uint *p [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i >= p[0])
        return;
    float x = gate[i], inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);
    y[i] = 0.5f * x * (1 + tanh(inner)) * value[i];
}

// A token decodes into p[4] frames: 4 for the video VAE and 1 for MiniMax H3 Image's picture VAE.
// p[5] tiles decode together, a token's rows of all the tiles side by side, into
// [tile][3][frames][height][width].
kernel void video_unpatch(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
                          constant uint *p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= p[0])
        return;
    uint w = p[3], h = p[2], f = p[1], patch_frames = p[4], tiles = p[5];
    uint col = i % w, row = i / w % h, t = i / (w * h) % f, c = i / (w * h * f) % 3,
         tile = i / (w * h * f * 3);
    uint token = ((t / patch_frames) * (h / 16) + row / 16) * (w / 16) + col / 16;
    uint feature = (c * patch_frames + t % patch_frames) * 256 + row % 16 * 16 + col % 16;
    y[i] = x[(token * tiles + tile) * 3 * patch_frames * 256 + feature];
}

// Write only the region owned by this tile. Neighbors are the original, unblended
// tiles, preserving the reference's vertical-then-horizontal blend at intersections.
kernel void video_blend_tile(device const float *tile [[buffer(0)]],
                             device const float *above [[buffer(1)]],
                             device const float *left [[buffer(2)]],
                             device float *out [[buffer(3)]], constant uint *p [[buffer(4)]],
                             uint i [[thread_position_in_grid]]) {
    if (i >= p[0])
        return;
    uint w = p[1], h = p[2], th = p[3], tw = p[4], kh = p[7], kw = p[8];
    uint x = i % kw, y = i / kw % kh, ct = i / (kw * kh);
    float value = tile[(ct * th + y) * tw + x];

    if (y < p[9]) {
        float b = float(y) / float(p[9]);
        value = above[(ct * th + th - p[9] + y) * tw + x] * (1 - b) + value * b;
    }

    if (x < p[10]) {
        float b = float(x) / float(p[10]);
        value = left[(ct * th + y) * tw + tw - p[10] + x] * (1 - b) + value * b;
    }

    out[(ct * h + p[5] + y) * w + p[6] + x] = value;
}

kernel void video_write_frames(device const float *canvas [[buffer(0)]],
                               device const float *tail [[buffer(1)]],
                               device float *out [[buffer(2)]], constant uint *p [[buffer(3)]],
                               uint i [[thread_position_in_grid]]) {
    if (i >= p[0])
        return;
    uint plane = p[1], f = i / plane % p[5], c = i / (plane * p[5]), pixel = i % plane;
    float value = canvas[(c * p[2] + p[4] + f) * plane + pixel];
    if (p[6] && f < 5) {
        float b = float(f) / 5;
        value = tail[(c * 5 + f) * plane + pixel] * (1 - b) + value * b;
    }

    const float scale[3] = {0.229, 0.224, 0.225}, mean[3] = {0.485, 0.456, 0.406};
    out[(c * p[3] + p[7] + f) * plane + pixel] = clamp(value * scale[c] + mean[c], 0.0f, 1.0f);
}

// One group per activation row. Normalizing before conversion avoids FP16 overflow
// and gives INT8 a symmetric per-token scale. All-zero rows use unit scale.
kernel void pack_linear_input(device const float *x [[buffer(0)]],
                              device uchar *packed [[buffer(1)]],
                              device float *scales [[buffer(2)]], constant uint *p [[buffer(3)]],
                              uint row [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float maxima[8];
    const uint cols = p[0];
    float maximum = 0;
    for (uint j = tid; j < cols; j += 256)
        maximum = max(maximum, abs(x[row * cols + j]));
    maximum = simd_max(maximum);
    if (lane == 0)
        maxima[sg] = maximum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    maximum = simd_max(lane < 8 ? maxima[lane] : 0.0f);
    const float scale = maximum == 0 ? 1.0f : maximum;
    if (tid == 0)
        scales[row] = p[1] ? scale / 127.0f : scale;
    for (uint j = tid; j < cols; j += 256) {
        const uint i = row * cols + j;
        const float normalized = x[i] / scale;
        if (p[1])
            ((device char *)packed)[i] = char(rint(clamp(normalized * 127.0f, -127.0f, 127.0f)));
        else
            ((device half *)packed)[i] = half(normalized);
    }
}

// SiLU of the first half of a row times its second half, the MLP's gate: rows of 2 × p[1] values
// in, of p[1] out.
kernel void swiglu(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
                   constant uint *p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= p[0])
        return;
    const uint width = p[1], at = i / width * 2 * width + i % width;
    const float gate = x[at];
    y[i] = gate / (1 + exp(-gate)) * x[at + width];
}

// swiglu of rows whose outputs alternate 16 gates and their 16 up values, as a SwiGLU layer's
// weights do once `interleave_swiglu` has put them in that order.
kernel void swiglu_interleaved(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
                               constant uint *p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= p[0])
        return;
    const uint width = p[1], c = i % width, at = i / width * 2 * width + c / 16 * 32 + c % 16;
    const float gate = x[at];
    y[i] = gate / (1 + exp(-gate)) * x[at + 16];
}

// The rows of a SwiGLU layer's gate half and up half, p[0] rows of p[1] bytes, reordered to
// alternate 16 gate rows and their 16 up rows. One thread a byte.
kernel void interleave_swiglu_rows(device const uchar *x [[buffer(0)]],
                                   device uchar *y [[buffer(1)]], constant uint *p [[buffer(2)]],
                                   uint i [[thread_position_in_grid]]) {
    const uint rows = p[0], row_bytes = p[1];
    if (i >= rows * row_bytes)
        return;
    const uint row = i / row_bytes, pair = row / 32, k = row % 32;
    const uint source = (k < 16 ? 0 : rows / 2) + pair * 16 + k % 16;
    y[i] = x[source * row_bytes + i % row_bytes];
}

// A block's attention inputs from its qkv projection, rows of [3][heads][p[4]], or of
// [heads][3][p[4]] with p[5] = 1, for heads of up to 256: the queries and keys RMS-normalized per
// head by their weights, and with p[1] pairs of angles a token rotated in the first 2 × p[1]
// dimensions of each head. All three are written as FP16 for the matrix units, or as FP32. With
// p[6], the queries and keys are also written as INT8 with one scale a token and head, the
// queries' p[7] tokens of scales first and then the keys'. Eight SIMD groups a token, a head at a
// time.
kernel void
attention_inputs(device const float *qkv [[buffer(0)]], device const float *q_norm [[buffer(1)]],
                 device const float *k_norm [[buffer(2)]], device const float *angles [[buffer(3)]],
                 device uchar *q [[buffer(4)]], device uchar *k [[buffer(5)]],
                 device uchar *v [[buffer(6)]], device char *q8 [[buffer(7)]],
                 device char *k8 [[buffer(8)]], device float *scales [[buffer(9)]],
                 constant uint *p [[buffer(10)]], uint token [[threadgroup_position_in_grid]],
                 uint simd [[simdgroup_index_in_threadgroup]],
                 uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint MAX_DIM = 256, PARTS = MAX_DIM / 32;
    threadgroup float normalized[8][MAX_DIM];
    const uint heads = p[0], pairs = p[1], half_out = p[2], dim = p[4], inner = heads * dim;
    const float epsilon = as_type<float>(p[3]);
    for (uint h = simd; h < 3 * heads; h += 8) {
        const uint tensor = h / heads, head = h % heads;
        device const float *row = qkv + token * 3 * inner +
                                  (p[5] ? (head * 3 + tensor) * dim : tensor * inner + head * dim);
        float x[PARTS], squares = 0;
        for (uint c = 0; c < PARTS; ++c) {
            const uint d = lane + c * 32;
            x[c] = d < dim ? row[d] : 0;
            squares += x[c] * x[c];
        }
        if (tensor < 2) {
            const float inverse = rsqrt(simd_sum(squares) / dim + epsilon);
            device const float *weight = tensor == 0 ? q_norm : k_norm;
            for (uint c = 0; c < PARTS; ++c)
                if (lane + c * 32 < dim)
                    x[c] *= inverse * weight[lane + c * 32];
        }
        if (tensor < 2 && pairs) {
            for (uint c = 0; c < PARTS; ++c)
                normalized[simd][lane + c * 32] = x[c];
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint c = 0; c < PARTS; ++c) {
                const uint d = lane + c * 32, pair = d % pairs;
                if (d >= 2 * pairs)
                    continue;
                const float a = angles[token * pairs + pair];
                const float first = normalized[simd][pair], second = normalized[simd][pair + pairs];
                x[c] =
                    d < pairs ? first * cos(a) - second * sin(a) : first * sin(a) + second * cos(a);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (p[6] && tensor < 2) {
            float maximum = 0;
            for (uint c = 0; c < PARTS; ++c)
                maximum = max(maximum, abs(x[c]));
            const float scale = max(simd_max(maximum), 1e-30f) / 127.0f;
            if (lane == 0)
                scales[(tensor * p[7] + token) * heads + head] = scale;
            device char *out8 = tensor == 0 ? q8 : k8;
            for (uint c = 0; c < PARTS; ++c) {
                const uint d = lane + c * 32;
                if (d < dim)
                    out8[(token * heads + head) * dim + d] = char(rint(x[c] / scale));
            }
        }
        device uchar *out = tensor == 0 ? q : tensor == 1 ? k : v;
        for (uint c = 0; c < PARTS; ++c) {
            const uint d = lane + c * 32, i = (token * heads + head) * dim + d;
            if (d >= dim)
                continue;
            if (half_out)
                ((device half *)out)[i] = half(x[c]);
            else
                ((device float *)out)[i] = x[c];
        }
    }
}

// The radix-4 butterfly of the Hadamard kernel: the output of digit `digit` from the four inputs
// that differ only in that digit.
float radix4(float a, float b, float c, float d, uint digit) {
    return digit == 0   ? a + b + c - d
           : digit == 1 ? a + b - c + d
           : digit == 2 ? a - b + c + d
                        : -a + b + c + d;
}

// ConvRot's rotation of one 256-value block in a SIMD group's registers, eight values a lane at
// index lane + 32 j. The four digits of an index are its bit pairs: the first two are the lane's
// low bits, the third the lane's top bit with j's lowest, and the last j's top bits. The stages and
// their sums are the hadamard kernel's, in its order, so the results are the same. A lane holds one
// of the four values of each butterfly and takes the other three from the lanes whose digit differs
// from its own, rather than shuffling all four in: the shuffles, not memory, bounded the kernels.
void hadamard_registers(thread float *x, uint lane) {
    for (uint s = 1; s <= 4; s *= 4) {
        const uint digit = lane / s % 4;
        for (uint j = 0; j < 8; ++j) {
            // The lanes that differ in this digit, by how far their digit is from this lane's.
            const float own = x[j], one = simd_shuffle_xor(own, s),
                        two = simd_shuffle_xor(own, 2 * s), three = simd_shuffle_xor(own, 3 * s);
            const float a = digit == 0 ? own : digit == 1 ? one : digit == 2 ? two : three;
            const float b = digit == 1 ? own : digit == 0 ? one : digit == 3 ? two : three;
            const float c = digit == 2 ? own : digit == 3 ? one : digit == 0 ? two : three;
            const float d = digit == 3 ? own : digit == 2 ? one : digit == 1 ? two : three;
            x[j] = radix4(a, b, c, d, digit);
        }
    }
    const uint bit = lane / 16;
    for (uint j = 0; j < 8; j += 2) {
        const float first = simd_shuffle_xor(x[j], 16), second = simd_shuffle_xor(x[j + 1], 16);
        const float a = bit ? first : x[j], b = bit ? x[j] : first;
        const float c = bit ? second : x[j + 1], d = bit ? x[j + 1] : second;
        x[j] = radix4(a, b, c, d, bit);
        x[j + 1] = radix4(a, b, c, d, 2 + bit);
    }
    for (uint j = 0; j < 2; ++j) {
        const float a = x[j], b = x[j + 2], c = x[j + 4], d = x[j + 6];
        for (uint digit = 0; digit < 4; ++digit)
            x[j + 2 * digit] = radix4(a, b, c, d, digit);
    }
    for (uint j = 0; j < 8; ++j)
        x[j] *= 1.0f / 16.0f;
}

// A row's value at `c`, or with `gated` SwiGLU of its gate at `c` and its up half at `cols` + `c`,
// as the swiglu kernel computes it.
float gated_value(device const float *row, uint c, uint cols, uint gated) {
    if (!gated)
        return row[c];
    const float gate = row[c];
    return gate / (1 + exp(-gate)) * row[cols + c];
}

// hadamard and pack_linear_input in one pass over a row: the first pass rotates each block to find
// the row's maximum, and the second rotates it again to pack it rather than keeping the row. With
// p[2] = 1 the rows are an MLP's gate and up halves, 2 × p[0] values, and SwiGLU of them is what
// is rotated and packed, so the gated rows are never written out.
// The 256-value blocks of a row a SIMD group of rotate_pack_linear_input keeps in registers: rows
// of up to 14,336 values, which every DiT and VAE product reads, are read once rather than twice.
constant constexpr uint ROTATE_BLOCKS = 7;

// A value of block `k` packed as rotate_pack_linear_input packs it, at `i`.
void pack_value(device uchar *packed, uint i, float value, float scale, bool int8) {
    const float normalized = value / scale;
    if (int8)
        ((device char *)packed)[i] = char(rint(clamp(normalized * 127.0f, -127.0f, 127.0f)));
    else
        ((device half *)packed)[i] = half(normalized);
}

// The RMS reduction must use add_rms_2048's strided layout. Transpose
// within the threadgroup only after rounding the normalized values, then
// perform the same 256-wide rotation and packing as rotate_pack_linear_input.
kernel void add_rms_pack_2048(device const float *x, device const float *delta,
                              device const float *gain, device float *stream,
                              device uchar *packed, device float *scales, constant uint *p,
                              uint row [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint simd [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[8], normed[2048];
    const uint base = row * 2048;
    float v[8], ss = 0;
    #pragma unroll
    for (uint j = 0; j < 8; ++j) {
        const uint i = base + j * 256 + tid;
        v[j] = x[i] + delta[i];
        stream[i] = v[j];
        ss += v[j] * v[j];
    }
    const float inv = rsqrt(row_sum(ss, scratch, tid) / 2048.0f + as_type<float>(p[0]));
    #pragma unroll
    for (uint j = 0; j < 8; ++j)
        normed[j * 256 + tid] = v[j] * inv * gain[j * 256 + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint offset = simd * 256 + lane;
    #pragma unroll
    for (uint j = 0; j < 8; ++j) v[j] = normed[offset + j * 32];
    hadamard_registers(v, lane);
    float maximum = 0;
    #pragma unroll
    for (uint j = 0; j < 8; ++j) maximum = max(maximum, abs(v[j]));
    maximum = simd_max(maximum);
    if (lane == 0) scratch[simd] = maximum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    maximum = simd_max(lane < 8 ? scratch[lane] : 0.0f);
    const float scale = maximum == 0 ? 1.0f : maximum;
    if (tid == 0) scales[row] = scale / 127.0f;
    #pragma unroll
    for (uint j = 0; j < 8; ++j)
        pack_value(packed, base + offset + j * 32, v[j], scale, true);
}

kernel void rotate_pack_linear_input(device const float *x [[buffer(0)]],
                                     device uchar *packed [[buffer(1)]],
                                     device float *scales [[buffer(2)]],
                                     constant uint *p [[buffer(3)]],
                                     uint row [[threadgroup_position_in_grid]],
                                     uint simd [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float maxima[8];
    const uint cols = p[0], blocks = cols / 256, gated = p[2];
    device const float *in = x + row * cols * (gated ? 2 : 1);
    const bool kept = blocks <= 8 * ROTATE_BLOCKS;
    float v[ROTATE_BLOCKS][8], maximum = 0;
    if (kept) {
        _Pragma("clang loop unroll(full)") for (uint k = 0; k < ROTATE_BLOCKS; ++k) {
            const uint block = simd + k * 8;
            if (block >= blocks)
                continue;
            _Pragma("clang loop unroll(full)") for (uint j = 0; j < 8; ++j) v[k][j] =
                gated_value(in, block * 256 + j * 32 + lane, cols, gated);
            hadamard_registers(v[k], lane);
            _Pragma("clang loop unroll(full)") for (uint j = 0; j < 8; ++j) maximum =
                max(maximum, abs(v[k][j]));
        }
    } else {
        for (uint block = simd; block < blocks; block += 8) {
            float w[8];
            for (uint j = 0; j < 8; ++j)
                w[j] = gated_value(in, block * 256 + j * 32 + lane, cols, gated);
            hadamard_registers(w, lane);
            for (uint j = 0; j < 8; ++j)
                maximum = max(maximum, abs(w[j]));
        }
    }
    maximum = simd_max(maximum);
    if (lane == 0)
        maxima[simd] = maximum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    maximum = simd_max(lane < 8 ? maxima[lane] : 0.0f);
    const float scale = maximum == 0 ? 1.0f : maximum;
    if (simd == 0 && lane == 0)
        scales[row] = p[1] ? scale / 127.0f : scale;
    if (kept) {
        _Pragma("clang loop unroll(full)") for (uint k = 0; k < ROTATE_BLOCKS; ++k) {
            const uint block = simd + k * 8;
            if (block >= blocks)
                continue;
            _Pragma("clang loop unroll(full)") for (uint j = 0; j < 8; ++j)
                pack_value(packed, row * cols + block * 256 + j * 32 + lane, v[k][j], scale, p[1]);
        }
    } else {
        for (uint block = simd; block < blocks; block += 8) {
            float w[8];
            for (uint j = 0; j < 8; ++j)
                w[j] = gated_value(in, block * 256 + j * 32 + lane, cols, gated);
            hadamard_registers(w, lane);
            for (uint j = 0; j < 8; ++j)
                pack_value(packed, row * cols + block * 256 + j * 32 + lane, w[j], scale, p[1]);
        }
    }
}

// The 256-value blocks of a row a SIMD group of add_norm_pack keeps: rows of up to 6,144 values.
constant constexpr uint PACK_BLOCKS = 3;

// A residual stream's next block input in one pass over a row, as add_gated, normalize_modulate and
// rotate_pack_linear_input would make it in three: with p[5], the row takes `delta` times its gate,
// chunk p[6] of its row of `gates`, and the new row is written to `hidden` with p[10]; it is then
// RMS-normalized by `w`, modulated by chunks p[4] (scale) and p[3] (shift) of its row of `m`,
// written to `normed` with p[9] for a LoRA's down projection, and rotated and packed as
// rotate_pack_linear_input packs it, INT8 with p[8] and FP16 otherwise. The row stays in the SIMD
// groups' registers, a group's blocks laid out as the Hadamard rotation wants them.
kernel void
add_norm_pack(device const float *x [[buffer(0)]], device const float *delta [[buffer(1)]],
              device const float *gates [[buffer(2)]], device const float *m [[buffer(3)]],
              device const uint *rows [[buffer(4)]], device const float *w [[buffer(5)]],
              device float *hidden [[buffer(6)]], device float *normed [[buffer(7)]],
              device uchar *packed [[buffer(8)]], device float *scales [[buffer(9)]],
              constant uint *p [[buffer(10)]], uint row [[threadgroup_position_in_grid]],
              uint tid [[thread_index_in_threadgroup]],
              uint simd [[simdgroup_index_in_threadgroup]],
              uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[8];
    const uint width = p[0], blocks = width / 256;
    device const float *table = m + rows[row] * p[2];
    device const float *gate = gates + rows[row] * p[7] + p[6] * width;
    float v[PACK_BLOCKS][8], squares = 0;
    _Pragma("clang loop unroll(full)") for (uint k = 0; k < PACK_BLOCKS; ++k) {
        const uint block = simd + k * 8;
        if (block >= blocks)
            continue;
        _Pragma("clang loop unroll(full)") for (uint j = 0; j < 8; ++j) {
            const uint c = block * 256 + j * 32 + lane, i = row * width + c;
            float value = x[i];
            if (p[5]) {
                value = value + delta[i] * gate[c];
                if (p[10])
                    hidden[i] = value;
            }
            v[k][j] = value;
            squares += value * value;
        }
    }
    const float inv = rsqrt(row_sum(squares, scratch, tid) / width + as_type<float>(p[1]));

    float maximum = 0;
    _Pragma("clang loop unroll(full)") for (uint k = 0; k < PACK_BLOCKS; ++k) {
        const uint block = simd + k * 8;
        if (block >= blocks)
            continue;
        _Pragma("clang loop unroll(full)") for (uint j = 0; j < 8; ++j) {
            const uint c = block * 256 + j * 32 + lane;
            const float value = v[k][j] * inv * w[c];
            v[k][j] = value * (1 + table[p[4] * width + c]) + table[p[3] * width + c];
            if (p[9])
                normed[row * width + c] = v[k][j];
        }
        hadamard_registers(v[k], lane);
        _Pragma("clang loop unroll(full)") for (uint j = 0; j < 8; ++j) maximum =
            max(maximum, abs(v[k][j]));
    }
    maximum = simd_max(maximum);
    if (lane == 0)
        scratch[simd] = maximum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    maximum = simd_max(lane < 8 ? scratch[lane] : 0.0f);
    const float scale = maximum == 0 ? 1.0f : maximum;
    if (tid == 0)
        scales[row] = p[8] ? scale / 127.0f : scale;
    _Pragma("clang loop unroll(full)") for (uint k = 0; k < PACK_BLOCKS; ++k) {
        const uint block = simd + k * 8;
        if (block >= blocks)
            continue;
        _Pragma("clang loop unroll(full)") for (uint j = 0; j < 8; ++j) {
            const uint i = row * width + block * 256 + j * 32 + lane;
            const float normalized = v[k][j] / scale;
            if (p[8])
                ((device char *)packed)[i] =
                    char(rint(clamp(normalized * 127.0f, -127.0f, 127.0f)));
            else
                ((device half *)packed)[i] = half(normalized);
        }
    }
}

// The FP16 copy of an attention input that the tensor-product attention reads.
kernel void float_to_half(device const float *x [[buffer(0)]], device half *y [[buffer(1)]],
                          constant uint *p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < p[0])
        y[i] = half(x[i]);
}

// float_to_half of heads of p[1] values, each padded with zeros to p[2] values and multiplied by
// the float in p[3], for the attention on the matrix units, which takes only some head widths.
// p[0] is the output's length.
kernel void pad_heads_to_half(device const float *x [[buffer(0)]], device half *y [[buffer(1)]],
                              constant uint *p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= p[0])
        return;
    const uint dim = p[1], padded = p[2], column = i % padded, head = i / padded;
    y[i] = column < dim ? half(x[head * dim + column] * as_type<float>(p[3])) : half(0);
}

// The first p[1] of every p[2] values: the heads of a padded attention's output at their width.
kernel void unpad_heads(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
                        constant uint *p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < p[0])
        y[i] = x[i / p[1] * p[2] + i % p[1]];
}

// MPS comparison path: INT8 is exactly representable as FP16.
kernel void int8_to_half(device const char *x [[buffer(0)]], device half *y [[buffer(1)]],
                         constant uint *p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < p[0])
        y[i] = half(x[p[1] + i]);
}

// The MPS product's result, finished the way the MPP kernels finish theirs: the rows' scales,
// and by the flags the outputs' scales, a bias and a result to add.
kernel void finish_linear(device float *x [[buffer(0)]], device const float *scales [[buffer(1)]],
                          device const float *outputs [[buffer(2)]],
                          device const float *bias [[buffer(3)]],
                          device const float *addend [[buffer(4)]], constant uint *p [[buffer(5)]],
                          uint i [[thread_position_in_grid]]) {
    if (i >= p[0])
        return;
    const uint n = i % p[1];
    float value = x[i] * scales[i / p[1]];
    if (p[2] & 1)
        value *= outputs[n];
    if (p[2] & 2)
        value += bias[n];
    if (p[2] & 4)
        value += addend[i];
    x[i] = value;
}

// Gathers the heads one rank owns out of [tokens][tensors][heads][dim] into
// [tokens][tensors][span][dim], the shape the attention already reads.
kernel void shard_pack(device const float *source [[buffer(0)]], device float *packed [[buffer(1)]],
                       constant uint *p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= p[0])
        return;
    uint dim = p[1], span = p[2], tensors = p[3], heads = p[4];
    uint lane = i % dim, rest = i / dim;
    uint head = rest % span + p[5], above = rest / span;
    uint tensor = above % tensors, token = above / tensors;
    packed[i] = source[((token * tensors + tensor) * heads + head) * dim + lane];
}

// Scatters one rank's share of an attention output, [tokens][span][dim], into the rows this rank
// carries onward, [tokens][heads][dim], at head p[4]. The heads it does not own are left alone.
kernel void shard_unpack(device const float *part [[buffer(0)]], device float *output [[buffer(1)]],
                         constant uint *p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= p[0])
        return;
    uint dim = p[1], span = p[2], heads = p[3];
    uint lane = i % dim, rest = i / dim;
    uint head = rest % span + p[4], token = rest / span;
    output[(token * heads + head) * dim + lane] = part[i];
}

// The exchange carries a block's attention tensors in bf16, which Metal has no type for, so they
// convert on the way out and back. Rounds to nearest, ties to even, and leaves a NaN a NaN, which
// is what mmh3_core::numeric does on the host.
kernel void to_bf16(device const float *x [[buffer(0)]], device ushort *y [[buffer(1)]],
                    constant uint *p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= p[0])
        return;
    uint bits = as_type<uint>(x[i]);
    if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u)
        y[p[1] + i] = ushort((bits >> 16) | 0x40u);
    else
        y[p[1] + i] = ushort((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
}

kernel void from_bf16(device const ushort *x [[buffer(0)]], device float *y [[buffer(1)]],
                      constant uint *p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= p[0])
        return;
    y[i] = as_type<float>(uint(x[p[1] + i]) << 16);
}

// An input another rank rotated and quantized, back in FP32. Only the road that runs products in
// FP32 needs it; the packed roads take the INT8 values as they are.
kernel void dequantize_rows(device const char *q [[buffer(0)]],
                            device const float *scales [[buffer(1)]], device float *y [[buffer(2)]],
                            constant uint *p [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i >= p[0])
        return;
    y[i] = float(q[i]) * scales[i / p[1]];
}

// Moves a run of bytes into a region at a byte offset, which is how a rank's own rows reach the
// memory its peers read.
kernel void copy_bytes(device const char *x [[buffer(0)]], device char *y [[buffer(1)]],
                       constant uint *p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < p[0])
        y[p[2] + i] = x[p[1] + i];
}

// Block-sparse attention over heads of 128: Sol-Attn and VSA (see mmh3-core's dit/sparse.rs and
// dit/vsa.rs). The sequence is cut into tiles of at most 64 consecutive tokens, whose starts and
// lengths are tables of their own: 64-token blocks for Sol-Attn, and for VSA its tiles of the
// sequence in the order it runs it.
//
// 1. sparse_pool: per head and tile, the mean query and key and the summed value.
// 2. sparse_center_keys (Sol-Attn): per head, the mean and variance of the tile keys, which are
//    then centered.
// 3. sol_route or vsa_select: per head and query tile, the pooled scores against every tile and
//    the tiles it attends token by token, in ascending order. Sol-Attn keeps the pooled tail of
//    the other tiles as a softmax state: its maximum, its weighted sum and its weighted values.
//    Gated VSA keeps its coarse output, softmax(scores) · mean values.
// 4. attention_sparse_128, or mpp_sparse_attention_128 on the matrix units: attention over those
//    tiles, merged with the tail, or plus the gate times the coarse output.
//
// A query tile's row in the tables is head × tiles + tile, and its tail row holds 128 values and,
// for Sol-Attn, the tail's maximum and sum.
constant constexpr uint SPARSE_HEAD = 128, SPARSE_TAIL = SPARSE_HEAD + 2;
constant constexpr uint SPARSE_MAX_TILES = 4096;

// The sum or the maximum over a threadgroup of eight SIMD groups, which every thread gets.
template <bool MAXIMUM>
float group_reduce(float value, threadgroup float *scratch, uint simd, uint lane) {
    value = MAXIMUM ? simd_max(value) : simd_sum(value);
    if (lane == 0)
        scratch[simd] = value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float result = scratch[0];
    for (uint i = 1; i < 8; ++i)
        result = MAXIMUM ? max(result, scratch[i]) : result + scratch[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return result;
}

// Two heads a threadgroup, a thread a dimension. The inputs are FP32, or FP16 with p[2] = 1.
kernel void sparse_pool(device const uchar *q [[buffer(0)]], device const uchar *k [[buffer(1)]],
                        device const uchar *v [[buffer(2)]],
                        device const uint *starts [[buffer(3)]],
                        device const uint *lengths [[buffer(4)]],
                        device float *pooled_q [[buffer(5)]], device float *pooled_k [[buffer(6)]],
                        device float *pooled_v [[buffer(7)]], constant uint *p [[buffer(8)]],
                        uint g [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]]) {
    const uint tiles = p[0], heads = p[1];
    const uint tile = g % tiles, head = g / tiles * 2 + tid / SPARSE_HEAD;
    const uint d = tid % SPARSE_HEAD;
    if (head >= heads)
        return;
    const uint start = starts[tile], rows = lengths[tile];
    float queries = 0, keys = 0, values = 0;
    for (uint r = 0; r < rows; ++r) {
        const uint i = ((start + r) * heads + head) * SPARSE_HEAD + d;
        queries += load_value(q, i, p[2]);
        keys += load_value(k, i, p[2]);
        values += load_value(v, i, p[2]);
    }
    const uint o = (head * tiles + tile) * SPARSE_HEAD + d;
    pooled_q[o] = queries / rows;
    pooled_k[o] = keys / rows;
    pooled_v[o] = values;
}

kernel void sparse_center_keys(device float *pooled_k [[buffer(0)]],
                               device float *key_mean [[buffer(1)]],
                               device float *key_variance [[buffer(2)]],
                               constant uint *p [[buffer(3)]],
                               uint g [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    const uint tiles = p[0], heads = p[1];
    const uint head = g * 2 + tid / SPARSE_HEAD, d = tid % SPARSE_HEAD;
    if (head >= heads)
        return;
    device float *keys = pooled_k + head * tiles * SPARSE_HEAD + d;
    float sum = 0;
    for (uint t = 0; t < tiles; ++t)
        sum += keys[t * SPARSE_HEAD];
    const float mean = sum / tiles;
    float squares = 0;
    for (uint t = 0; t < tiles; ++t) {
        const float centered = keys[t * SPARSE_HEAD] - mean;
        keys[t * SPARSE_HEAD] = centered;
        squares += centered * centered;
    }
    key_mean[head * SPARSE_HEAD + d] = mean;
    key_variance[head * SPARSE_HEAD + d] = squares / tiles;
}

// scores[t] = (query · pooled[t]) × scale for every tile, a SIMD group a tile at a time.
void pooled_scores(threadgroup const float *query, device const float *pooled, uint tiles,
                   float scale, threadgroup float *scores, uint simd, uint lane) {
    for (uint t = simd; t < tiles; t += 8) {
        device const float *row = pooled + t * SPARSE_HEAD;
        float partial = 0;
        for (uint c = 0; c < SPARSE_HEAD; c += 32)
            partial += query[lane + c] * row[lane + c];
        const float score = simd_sum(partial) * scale;
        if (lane == 0)
            scores[t] = score;
    }
}

// Σ weights[t] · values[t] for this thread's dimension, the two halves of the threadgroup taking
// every other tile. The first half answers.
float weighted_values(threadgroup const float *weights, device const float *values, uint tiles,
                      threadgroup float *halves, uint tid) {
    const uint d = tid % SPARSE_HEAD;
    float sum = 0;
    for (uint t = tid / SPARSE_HEAD; t < tiles; t += 2)
        sum += weights[t] * values[t * SPARSE_HEAD + d];
    if (tid >= SPARSE_HEAD)
        halves[d] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sum + halves[d];
}

// A threadgroup a query tile of one head. The scores are in log2 units.
kernel void
sol_route(device const float *pooled_q [[buffer(0)]], device const float *pooled_k [[buffer(1)]],
          device const float *pooled_v [[buffer(2)]],
          device const float *key_variance [[buffer(3)]], device const uint *lengths [[buffer(4)]],
          device ushort *routes [[buffer(5)]], device uint *counts [[buffer(6)]],
          device float *tails [[buffer(7)]], device atomic_uint *routed [[buffer(8)]],
          constant uint *p [[buffer(9)]], uint g [[threadgroup_position_in_grid]],
          uint tid [[thread_index_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
          uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scores[SPARSE_MAX_TILES];
    threadgroup bool exact[SPARSE_MAX_TILES];
    threadgroup float centroid[SPARSE_HEAD], halves[SPARSE_HEAD], scratch[8];
    const uint tiles = p[0];
    const float tau = as_type<float>(p[2]), log2_scale = as_type<float>(p[3]);
    const uint query = g % tiles, head = g / tiles, row = g;
    const bool dense_query = query >= p[6] && query < p[7];

    float spread = 0;
    if (tid < SPARSE_HEAD) {
        const float c = pooled_q[row * SPARSE_HEAD + tid];
        centroid[tid] = c;
        spread = c * c * key_variance[head * SPARSE_HEAD + tid];
    }
    spread = group_reduce<false>(spread, scratch, simd, lane);
    const float threshold = tau * sqrt(spread * log2_scale * log2_scale + 1e-6f);
    pooled_scores(centroid, pooled_k + head * tiles * SPARSE_HEAD, tiles, log2_scale, scores, simd,
                  lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float maximum = -FLT_MAX;
    for (uint t = tid; t < tiles; t += 256) {
        const bool flag = dense_query || scores[t] > threshold ||
                          max(query, t) - min(query, t) <= 1 || (t >= p[4] && t < p[5]);
        exact[t] = flag;
        if (!flag)
            maximum = max(maximum, scores[t]);
    }
    maximum = group_reduce<true>(maximum, scratch, simd, lane);
    float sum = 0;
    for (uint t = tid; t < tiles; t += 256) {
        const float weight = exact[t] ? 0.0f : exp2(scores[t] - maximum);
        scores[t] = weight;
        sum += weight * lengths[t];
    }
    sum = group_reduce<false>(sum, scratch, simd, lane);

    const float tail =
        weighted_values(scores, pooled_v + head * tiles * SPARSE_HEAD, tiles, halves, tid);
    device float *out = tails + row * SPARSE_TAIL;
    if (tid < SPARSE_HEAD)
        out[tid] = tail;
    if (tid == 0) {
        out[SPARSE_HEAD] = maximum;
        out[SPARSE_HEAD + 1] = sum;
    }

    if (simd == 0) {
        device ushort *route = routes + row * tiles;
        uint count = 0;
        for (uint first = 0; first < tiles; first += 32) {
            const uint t = first + lane;
            const uint flag = t < tiles && exact[t];
            const uint before = simd_prefix_exclusive_sum(flag);
            if (flag)
                route[count + before] = ushort(t);
            count += simd_sum(flag);
        }
        if (lane == 0) {
            counts[row] = count;
            atomic_fetch_add_explicit(routed, count, memory_order_relaxed);
        }
    }
}

// A float's bits as an unsigned integer of the same order.
uint ordered_bits(float value) {
    const uint bits = as_type<uint>(value);
    return (bits & 0x80000000u) ? ~bits : bits | 0x80000000u;
}

// A threadgroup a query tile of one head. A video query tile keeps the `kept` video tiles of the
// highest scores, ties going to the lower tile, besides every tile before the video.
kernel void
vsa_select(device const float *pooled_q [[buffer(0)]], device const float *pooled_k [[buffer(1)]],
           device const float *pooled_v [[buffer(2)]], device const uint *lengths [[buffer(3)]],
           device ushort *routes [[buffer(4)]], device uint *counts [[buffer(5)]],
           device float *coarse [[buffer(6)]], constant uint *p [[buffer(7)]],
           uint g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
           uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scores[SPARSE_MAX_TILES];
    threadgroup float pooled[SPARSE_HEAD], halves[SPARSE_HEAD], scratch[8];
    const uint tiles = p[0], prefix = p[2], kept = p[3], gated = p[5];
    const float scale = as_type<float>(p[4]);
    const uint query = g % tiles, head = g / tiles, row = g;

    if (tid < SPARSE_HEAD)
        pooled[tid] = pooled_q[row * SPARSE_HEAD + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    pooled_scores(pooled, pooled_k + head * tiles * SPARSE_HEAD, tiles, scale, scores, simd, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // The kept-th largest video score, a bit at a time from the top: `threshold` gathers its bits,
    // and `ties` ends as how many video scores equal to it are kept.
    const bool dense = query < prefix || kept >= tiles - prefix;
    uint threshold = 0, ties = kept;
    for (int bit = 31; bit >= 0 && !dense; --bit) {
        const uint high = bit == 31 ? 0u : ~0u << (bit + 1);
        float ones = 0;
        for (uint t = prefix + tid; t < tiles; t += 256) {
            const uint bits = ordered_bits(scores[t]);
            ones += (bits & high) == threshold && (bits >> bit) & 1u;
        }
        const uint total = uint(group_reduce<false>(ones, scratch, simd, lane));
        if (total >= ties)
            threshold |= 1u << bit;
        else
            ties -= total;
    }

    if (simd == 0) {
        device ushort *route = routes + row * tiles;
        uint count = 0, seen = 0;
        for (uint first = 0; first < tiles; first += 32) {
            const uint t = first + lane;
            const bool candidate = !dense && t >= prefix && t < tiles;
            const uint bits = candidate ? ordered_bits(scores[t]) : 0;
            const uint tie = candidate && bits == threshold;
            const uint rank = seen + simd_prefix_exclusive_sum(tie);
            seen += simd_sum(tie);
            const uint flag = candidate ? bits > threshold || (tie && rank < ties) : t < tiles;
            const uint before = simd_prefix_exclusive_sum(flag);
            if (flag)
                route[count + before] = ushort(t);
            count += simd_sum(flag);
        }
        if (lane == 0)
            counts[row] = count;
    }
    if (!gated)
        return;

    // The weights divide by the tile lengths, since the pooled values are sums.
    float maximum = -FLT_MAX;
    for (uint t = tid; t < tiles; t += 256)
        maximum = max(maximum, scores[t]);
    maximum = group_reduce<true>(maximum, scratch, simd, lane);
    float sum = 0;
    for (uint t = tid; t < tiles; t += 256) {
        const float weight = exp(scores[t] - maximum);
        scores[t] = weight / lengths[t];
        sum += weight;
    }
    sum = group_reduce<false>(sum, scratch, simd, lane);
    const float value =
        weighted_values(scores, pooled_v + head * tiles * SPARSE_HEAD, tiles, halves, tid);
    if (tid < SPARSE_HEAD)
        coarse[row * SPARSE_TAIL + tid] = value / sum;
}

// The attention of step 4 in FP32. Eight queries of one tile share each key tile, a SIMD group a
// query, as tiled_attention does. Parameters: tiles, heads, the method (0 for Sol-Attn, 1 for
// VSA), whether VSA is gated, and the scale in log2 units.
kernel void attention_sparse_128(
    device const float *q [[buffer(0)]], device const float *k [[buffer(1)]],
    device const float *v [[buffer(2)]], device float *o [[buffer(3)]],
    device const uint *starts [[buffer(4)]], device const uint *lengths [[buffer(5)]],
    device const ushort *routes [[buffer(6)]], device const uint *counts [[buffer(7)]],
    device const float *tails [[buffer(8)]], device const float *key_mean [[buffer(9)]],
    device const float *gate [[buffer(10)]], constant uint *p [[buffer(11)]],
    uint g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint TILE = 16, D = SPARSE_HEAD, PARTS = D / 32;
    threadgroup float keys[TILE * D], values[TILE * D];
    const uint tiles = p[0], heads = p[1], sol = p[2] == 0, gated = p[3];
    const float scale_log2 = as_type<float>(p[4]);
    const uint head = g / (tiles * 8), tile = g / 8 % tiles, row = head * tiles + tile;
    const uint r = g % 8 * 8 + simd, token = starts[tile] + r;
    const bool live = r < lengths[tile];

    float query[PARTS], acc[PARTS], offset = 0;
    for (uint c = 0; c < PARTS; ++c) {
        query[c] = live ? q[(token * heads + head) * D + lane + c * 32] : 0;
        acc[c] = 0;
        if (sol)
            offset += query[c] * key_mean[head * D + lane + c * 32];
    }
    offset = simd_sum(offset) * scale_log2;

    float maximum = -INFINITY, total = 0;
    device const ushort *route = routes + row * tiles;
    for (uint entry = 0; entry < counts[row]; ++entry) {
        const uint first = starts[route[entry]], rows = lengths[route[entry]];
        for (uint base = 0; base < rows; base += TILE) {
            const uint length = min(TILE, rows - base);
            for (uint i = tid; i < length * D; i += 256) {
                const uint at = ((first + base + i / D) * heads + head) * D + i % D;
                keys[i] = k[at];
                values[i] = v[at];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (live) {
                for (uint t = 0; t < length; ++t) {
                    float dot = 0;
                    for (uint c = 0; c < PARTS; ++c)
                        dot += query[c] * keys[t * D + lane + c * 32];
                    const float score = simd_sum(dot) * scale_log2 - offset;
                    const float next = max(maximum, score), correction = exp2(maximum - next);
                    const float probability = exp2(score - next);
                    for (uint c = 0; c < PARTS; ++c)
                        acc[c] = acc[c] * correction + probability * values[t * D + lane + c * 32];
                    total = total * correction + probability;
                    maximum = next;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (!live)
        return;

    device const float *tail = tails + row * SPARSE_TAIL;
    for (uint c = 0; c < PARTS; ++c) {
        const uint d = lane + c * 32, i = (token * heads + head) * D + d;
        if (sol) {
            const float merged = max(maximum, tail[D]);
            const float routed = exp2(maximum - merged), pooled = exp2(tail[D] - merged);
            o[i] = (acc[c] * routed + tail[d] * pooled) / (total * routed + tail[D + 1] * pooled);
        } else {
            o[i] = acc[c] / total + (gated ? gate[i] * tail[d] : 0.0f);
        }
    }
}

// Veda (see mmh3-core's dit/veda.rs) attends with each group of a layer's heads that share a tile
// shape over a copy of their rows in the shape's tile order, where every tile is consecutive and
// cut into two tiles of at most 64 for the attention of steps 4 above.
//
// 1. veda_gather: a group's rows in tile order, and after the attention veda_scatter its output
//    back in the packed order.
// 2. veda_pool: per head and video tile, the mean, the maximum and the minimum of the queries and
//    of the keys.
// 3. veda_project: the predictor's view of a tile, pooled · P + mean, with P the FP8 projection of
//    the layer and head times its scale, rounded to BF16 as the predictor runs it.
// 4. veda_select: per head and query tile of 128, the scores against every video tile, and the
//    tiles of 64 it attends as routes for attention_sparse_128 or mpp_sparse_attention_128, the
//    same for the two halves of the tile.
constant constexpr uint VEDA_POOLED = 3 * SPARSE_HEAD;
// Video tiles one threadgroup of veda_project projects, sharing the reads of P.
constant constexpr uint VEDA_PROJECT_TILES = 8;

// Words of a (row, head) of the input, from row p[4] + order[row] and head group[member], into
// row p[5] + row and member `member` of the output.
// p: rows, heads, members, words, input row offset, output row offset.
kernel void veda_gather(device const uint *x [[buffer(0)]], device uint *y [[buffer(1)]],
                        device const uint *order [[buffer(2)]],
                        device const uint *group [[buffer(3)]], constant uint *p [[buffer(4)]],
                        uint i [[thread_position_in_grid]]) {
    const uint rows = p[0], heads = p[1], members = p[2], words = p[3];
    if (i >= rows * members * words)
        return;
    const uint word = i % words, member = i / words % members, row = i / (words * members);
    y[((p[5] + row) * members + member) * words + word] =
        x[((p[4] + order[row]) * heads + group[member]) * words + word];
}

// The inverse of veda_gather for the attention's FP32 output of heads of 128.
// p: rows, heads, members.
kernel void veda_scatter(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
                         device const uint *order [[buffer(2)]],
                         device const uint *group [[buffer(3)]], constant uint *p [[buffer(4)]],
                         uint i [[thread_position_in_grid]]) {
    const uint rows = p[0], heads = p[1], members = p[2];
    if (i >= rows * members * SPARSE_HEAD)
        return;
    const uint d = i % SPARSE_HEAD, member = i / SPARSE_HEAD % members;
    const uint row = i / (SPARSE_HEAD * members);
    y[(order[row] * heads + group[member]) * SPARSE_HEAD + d] = x[i];
}

// Two heads a threadgroup, a thread a dimension. An empty tile pools to zeros.
// p: video tiles, members, whether the inputs are FP16.
kernel void veda_pool(device const uchar *q [[buffer(0)]], device const uchar *k [[buffer(1)]],
                      device const uint *starts [[buffer(2)]],
                      device const uint *lengths [[buffer(3)]],
                      device float *pooled_q [[buffer(4)]], device float *pooled_k [[buffer(5)]],
                      constant uint *p [[buffer(6)]], uint g [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]]) {
    const uint tiles = p[0], heads = p[1];
    const uint tile = g % tiles, head = g / tiles * 2 + tid / SPARSE_HEAD;
    const uint d = tid % SPARSE_HEAD;
    if (head >= heads)
        return;
    const uint start = starts[tile], rows = lengths[tile];
    float query_sum = 0, query_max = -INFINITY, query_min = INFINITY;
    float key_sum = 0, key_max = -INFINITY, key_min = INFINITY;
    for (uint r = 0; r < rows; ++r) {
        const uint i = ((start + r) * heads + head) * SPARSE_HEAD + d;
        const float query = load_value(q, i, p[2]), key = load_value(k, i, p[2]);
        query_sum += query;
        query_max = max(query_max, query);
        query_min = min(query_min, query);
        key_sum += key;
        key_max = max(key_max, key);
        key_min = min(key_min, key);
    }
    const uint o = (head * tiles + tile) * VEDA_POOLED + d;
    const bool empty = rows == 0;
    pooled_q[o] = empty ? 0 : query_sum / rows;
    pooled_q[o + SPARSE_HEAD] = empty ? 0 : query_max;
    pooled_q[o + 2 * SPARSE_HEAD] = empty ? 0 : query_min;
    pooled_k[o] = empty ? 0 : key_sum / rows;
    pooled_k[o + SPARSE_HEAD] = empty ? 0 : key_max;
    pooled_k[o + 2 * SPARSE_HEAD] = empty ? 0 : key_min;
}

float fp8_e4m3(uchar bits) {
    const int exponent = (bits >> 3) & 0xF;
    const float mantissa = float(bits & 7) * 0.125f;
    const float value = exponent == 0 ? mantissa * 0.015625f : ldexp(1.0f + mantissa, exponent - 7);
    return (bits & 0x80) ? -value : value;
}

// Rounds to nearest BF16, ties to even.
float round_bf16(float value) {
    const uint bits = as_type<uint>(value);
    return as_type<float>((bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000u);
}

// A threadgroup VEDA_PROJECT_TILES tiles of one head, a thread a dimension of half of them.
// `weights` holds every layer's P, [layers, heads, 384, 128], and `scales` their [layers, heads].
// p: video tiles, members, layer, heads.
kernel void veda_project(device const float *pooled [[buffer(0)]],
                         device const uchar *weights [[buffer(1)]],
                         device const float *scales [[buffer(2)]],
                         device const uint *group [[buffer(3)]], device float *out [[buffer(4)]],
                         constant uint *p [[buffer(5)]], uint g [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint HALF = VEDA_PROJECT_TILES / 2;
    threadgroup float tiles[VEDA_PROJECT_TILES * VEDA_POOLED];
    const uint count = p[0], blocks = (count + VEDA_PROJECT_TILES - 1) / VEDA_PROJECT_TILES;
    const uint member = g / blocks, first = g % blocks * VEDA_PROJECT_TILES;
    const uint head = p[2] * p[3] + group[member];
    for (uint i = tid; i < VEDA_PROJECT_TILES * VEDA_POOLED; i += 256) {
        const uint tile = first + i / VEDA_POOLED;
        tiles[i] =
            tile < count ? pooled[(member * count + tile) * VEDA_POOLED + i % VEDA_POOLED] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint d = tid % SPARSE_HEAD, half_index = tid / SPARSE_HEAD;
    threadgroup const float *mine = tiles + half_index * HALF * VEDA_POOLED;
    device const uchar *column = weights + head * VEDA_POOLED * SPARSE_HEAD + d;
    const float scale = scales[head];
    float sums[HALF] = {};
    for (uint row = 0; row < VEDA_POOLED; ++row) {
        const float weight = round_bf16(fp8_e4m3(column[row * SPARSE_HEAD]) * scale);
        for (uint t = 0; t < HALF; ++t)
            sums[t] += mine[t * VEDA_POOLED + row] * weight;
    }
    for (uint t = 0; t < HALF; ++t) {
        const uint tile = first + half_index * HALF + t;
        if (tile < count)
            out[(member * count + tile) * SPARSE_HEAD + d] = sums[t] + mine[t * VEDA_POOLED + d];
    }
}

// Rows of tile `tile` of 64 in Veda's tiles of 128.
uint veda_rows(device const uint *lengths, uint tile) {
    const uint length = lengths[tile / 2];
    return tile % 2 == 0 ? min(length, 64u) : (length > 64 ? length - 64 : 0);
}

// A threadgroup a query tile of 128 of one head. A video query tile keeps, of each column block,
// the allowed number of tiles of the highest scores, its own tile first and ties going to the
// lower tile, and never an empty tile; then every global tile. A global query tile keeps all.
// `allowed` holds each video query tile's count for the reference block and the generated block,
// and `kept` gathers how many video tiles the query tiles kept.
// p: tiles, video tiles, reference tiles, scale.
kernel void
veda_select(device const float *queries [[buffer(0)]], device const float *keys [[buffer(1)]],
            device const uint *lengths [[buffer(2)]], device const uint *allowed [[buffer(3)]],
            device ushort *routes [[buffer(4)]], device uint *counts [[buffer(5)]],
            device atomic_uint *kept [[buffer(6)]], constant uint *p [[buffer(7)]],
            uint g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
            uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scores[SPARSE_MAX_TILES];
    threadgroup bool chosen[SPARSE_MAX_TILES];
    threadgroup float pooled[SPARSE_HEAD], scratch[8];
    const uint tiles = p[0], video = p[1], reference = p[2];
    const float scale = as_type<float>(p[3]);
    const uint query = g % tiles, head = g / tiles, small = 2 * tiles;
    const uint row = head * small + 2 * query;
    const bool global = query >= video;

    if (!global) {
        if (tid < SPARSE_HEAD)
            pooled[tid] = queries[(head * video + query) * SPARSE_HEAD + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        pooled_scores(pooled, keys + head * video * SPARSE_HEAD, video, scale, scores, simd, lane);
        for (uint t = tid; t < video; t += 256)
            chosen[t] = false;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint block = reference == 0 ? 1 : 0; block < 2; ++block) {
            const uint start = block == 0 ? 0 : reference, end = block == 0 ? reference : video;
            // The kept-th largest candidate score, a bit at a time from the top, as vsa_select
            // finds it.
            float candidates = 0;
            for (uint t = start + tid; t < end; t += 256)
                candidates += t == query || lengths[t] > 0;
            const uint total = uint(group_reduce<false>(candidates, scratch, simd, lane));
            const uint count = min(allowed[query * 2 + block], total);
            uint threshold = 0, ties = count;
            for (int bit = 31; bit >= 0 && count > 0; --bit) {
                const uint high = bit == 31 ? 0u : ~0u << (bit + 1);
                float ones = 0;
                for (uint t = start + tid; t < end; t += 256) {
                    if (t != query && lengths[t] == 0)
                        continue;
                    const uint bits = ordered_bits(t == query ? INFINITY : scores[t]);
                    ones += (bits & high) == threshold && (bits >> bit) & 1u;
                }
                const uint above = uint(group_reduce<false>(ones, scratch, simd, lane));
                if (above >= ties)
                    threshold |= 1u << bit;
                else
                    ties -= above;
            }
            if (simd == 0 && count > 0) {
                uint seen = 0;
                for (uint first = start; first < end; first += 32) {
                    const uint t = first + lane;
                    const bool candidate = t < end && (t == query || lengths[t] > 0);
                    const uint bits =
                        candidate ? ordered_bits(t == query ? INFINITY : scores[t]) : 0;
                    const uint tie = candidate && bits == threshold;
                    const uint rank = seen + simd_prefix_exclusive_sum(tie);
                    seen += simd_sum(tie);
                    if (candidate && (bits > threshold || (tie && rank < ties)))
                        chosen[t] = true;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (simd == 0) {
        device ushort *route = routes + row * small, *twin = route + small;
        uint count = 0, video_count = 0;
        for (uint first = 0; first < small; first += 32) {
            const uint t = first + lane, tile = t / 2;
            const bool live = t < small && veda_rows(lengths, t) > 0;
            const uint flag = live && (global || tile >= video || chosen[tile]);
            const uint before = simd_prefix_exclusive_sum(flag);
            if (flag) {
                route[count + before] = ushort(t);
                twin[count + before] = ushort(t);
            }
            count += simd_sum(flag);
            if (!global)
                video_count +=
                    simd_sum(uint(t < small && t % 2 == 0 && tile < video && chosen[tile]));
        }
        if (lane == 0) {
            counts[row] = count;
            counts[row + 1] = count;
            if (!global)
                atomic_fetch_add_explicit(kept, video_count, memory_order_relaxed);
        }
    }
}

// Kernels of the video VAE's encoder, whose activations are FP16 [sequences, frames, height,
// width, channels]: a sequence is one tile of one clip, and the group norms' statistics are those
// of one frame of one sequence.
constant constexpr uint VIDEO_GROUPS = 32;
// Pixels one threadgroup of video_encoder_norm_partials sums.
constant constexpr uint VIDEO_NORM_PIXELS = 1024;
// Channels each of its threads sums at most, which holds the encoder's 1024.
constant constexpr uint VIDEO_NORM_SLOTS = 4;

// The tiles of the canvas [frames, height, width, 3] in [0, 1], normalized with the ImageNet
// statistics, into [sequences, frames, tile height, tile width, p[7]] with the channels past the
// third zero, so the first convolution reads whole fragments. `tiles` holds each sequence's first
// frame, top and left, and a frame past the canvas repeats its last one, as the reference pads a
// short clip.
//
// p: values, canvas frames, height, width, frames, tile height, tile width, channels.
kernel void video_encoder_tile_input(device const float *canvas [[buffer(0)]],
                                     device const uint *tiles [[buffer(1)]],
                                     device half *y [[buffer(2)]], constant uint *p [[buffer(3)]],
                                     uint i [[thread_position_in_grid]]) {
    if (i >= p[0])
        return;
    const uint channels = p[7], tile_pixels = p[5] * p[6];
    const uint channel = i % channels, pixel = i / channels % tile_pixels;
    const uint frame = i / (channels * tile_pixels) % p[4];
    const uint sequence = i / (channels * tile_pixels * p[4]);
    if (channel >= 3) {
        y[i] = 0;
        return;
    }
    const float mean[3] = {0.485, 0.456, 0.406}, deviation[3] = {0.229, 0.224, 0.225};
    device const uint *tile = tiles + sequence * 3;
    const uint source_frame = min(tile[0] + frame, p[1] - 1);
    const uint row = pixel / p[6] + tile[1], column = pixel % p[6] + tile[2];
    const float value = canvas[((size_t(source_frame) * p[2] + row) * p[3] + column) * 3 + channel];
    y[i] = half((value - mean[channel]) / deviation[channel]);
}

// Sums and sums of squares of each group over VIDEO_NORM_PIXELS pixels of one frame, into
// partials[frame, chunk, group, 2]. The values are taken from the group's first value in the frame,
// so that a mean far from zero does not swallow the variance. A thread's channels land in their own
// slots and a group adds them up in a fixed order, so two encodes of one input agree.
//
// p: pixels, channels, chunks of a frame.
kernel void video_encoder_norm_partials(device const half *x [[buffer(0)]],
                                        device float *partials [[buffer(1)]],
                                        constant uint *p [[buffer(2)]],
                                        uint g [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sums[256 * VIDEO_NORM_SLOTS * 2];
    const uint pixels = p[0], channels = p[1], chunks = p[2];
    const uint group_size = channels / VIDEO_GROUPS;
    x += size_t(g / chunks) * pixels * channels;
    // Threads go across a pixel's channels, so the reads of one pixel are contiguous.
    const uint lanes = min(channels, 256u), lane = tid % lanes, step = 256 / lanes;
    const uint first = g % chunks * VIDEO_NORM_PIXELS;
    const uint last = min(first + VIDEO_NORM_PIXELS, pixels);
    for (uint slot = 0; slot < VIDEO_NORM_SLOTS; ++slot) {
        const uint channel = lane + slot * 256;
        float sum = 0, squares = 0;
        if (channel < channels) {
            const float shift = float(x[channel / group_size * group_size]);
            for (uint pixel = first + tid / lanes; pixel < last; pixel += step) {
                const float value = float(x[size_t(pixel) * channels + channel]) - shift;
                sum += value;
                squares = fma(value, value, squares);
            }
        }
        sums[(tid * VIDEO_NORM_SLOTS + slot) * 2] = sum;
        sums[(tid * VIDEO_NORM_SLOTS + slot) * 2 + 1] = squares;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid >= VIDEO_GROUPS)
        return;
    float sum = 0, squares = 0;
    for (uint other = 0; other < 256; ++other) {
        for (uint slot = 0; slot < VIDEO_NORM_SLOTS; ++slot) {
            const uint channel = other % lanes + slot * 256;
            if (channel < channels && channel / group_size == tid) {
                sum += sums[(other * VIDEO_NORM_SLOTS + slot) * 2];
                squares += sums[(other * VIDEO_NORM_SLOTS + slot) * 2 + 1];
            }
        }
    }
    partials[(size_t(g) * VIDEO_GROUPS + tid) * 2] = sum;
    partials[(size_t(g) * VIDEO_GROUPS + tid) * 2 + 1] = squares;
}

// The mean and reciprocal standard deviation of each group of each frame from its partials, into
// statistics[frame, group, 2].
//
// p: frames × groups, pixels, channels, chunks of a frame, epsilon.
kernel void video_encoder_norm_statistics(device const half *x [[buffer(0)]],
                                          device const float *partials [[buffer(1)]],
                                          device float *statistics [[buffer(2)]],
                                          constant uint *p [[buffer(3)]],
                                          uint i [[thread_position_in_grid]]) {
    if (i >= p[0])
        return;
    const uint frame = i / VIDEO_GROUPS, group = i % VIDEO_GROUPS;
    const uint pixels = p[1], channels = p[2], chunks = p[3], group_size = channels / VIDEO_GROUPS;
    float sum = 0, squares = 0;
    for (uint chunk = 0; chunk < chunks; ++chunk) {
        const size_t at = ((size_t(frame) * chunks + chunk) * VIDEO_GROUPS + group) * 2;
        sum += partials[at];
        squares += partials[at + 1];
    }
    const float count = float(pixels * group_size);
    const float mean = sum / count, variance = max(squares / count - mean * mean, 0.0f);
    const float shift = float(x[size_t(frame) * pixels * channels + group * group_size]);
    statistics[i * 2] = shift + mean;
    statistics[i * 2 + 1] = rsqrt(variance + as_type<float>(p[4]));
}

// SiLU of the group-normalized input with a per-channel affine, each frame with its own
// statistics.
//
// p: values, pixels of a frame, channels.
kernel void video_encoder_norm_silu(device const half *x [[buffer(0)]],
                                    device const float *statistics [[buffer(1)]],
                                    device const float *w [[buffer(2)]],
                                    device const float *b [[buffer(3)]],
                                    device half *y [[buffer(4)]], constant uint *p [[buffer(5)]],
                                    uint i [[thread_position_in_grid]]) {
    if (i >= p[0])
        return;
    const uint channels = p[2], channel = i % channels;
    const uint group = i / (channels * p[1]) * VIDEO_GROUPS + channel / (channels / VIDEO_GROUPS);
    const float value =
        (float(x[i]) - statistics[group * 2]) * statistics[group * 2 + 1] * w[channel] + b[channel];
    y[i] = half(value / (1 + exp(-value)));
}

// A depthwise convolution of the latent upscaler along time, FP16 [frames, pixels, channels]:
// y[t, p, c] = b[c] + sum over k of w[c, k] · x[t + k − kernel / 2, p, c], with zeros past either
// end of the clip.
//
// p: values, pixels of a frame, channels, frames, kernel.
kernel void latent_upscaler_temporal(device const half *x [[buffer(0)]],
                                     device const float *w [[buffer(1)]],
                                     device const float *b [[buffer(2)]],
                                     device half *y [[buffer(3)]], constant uint *p [[buffer(4)]],
                                     uint i [[thread_position_in_grid]]) {
    if (i >= p[0])
        return;
    const uint channels = p[2], frame_values = p[1] * channels, kernel_taps = p[4];
    const uint channel = i % channels;
    const int frame = int(i / frame_values), frames = int(p[3]);
    float sum = b[channel];
    for (uint tap = 0; tap < kernel_taps; ++tap) {
        const int source = frame + int(tap) - int(kernel_taps / 2);
        if (source >= 0 && source < frames)
            sum = fma(w[channel * kernel_taps + tap],
                      float(x[size_t(source) * frame_values + i % frame_values]), sum);
    }
    y[i] = half(sum);
}

// A bilinear resize of every frame of FP16 [frames, height, width, channels], with the pixel
// centers aligned as align_corners=False aligns them.
//
// p: values, height, width, channels, output height, output width.
kernel void latent_upscaler_resize(device const half *x [[buffer(0)]], device half *y [[buffer(1)]],
                                   constant uint *p [[buffer(2)]],
                                   uint i [[thread_position_in_grid]]) {
    if (i >= p[0])
        return;
    const uint height = p[1], width = p[2], channels = p[3], output_height = p[4],
               output_width = p[5];
    const uint channel = i % channels, pixel = i / channels;
    const uint column = pixel % output_width, row = pixel / output_width % output_height;
    const uint frame = pixel / (output_width * output_height);
    const float sy = max((float(row) + 0.5f) * float(height) / float(output_height) - 0.5f, 0.0f);
    const float sx = max((float(column) + 0.5f) * float(width) / float(output_width) - 0.5f, 0.0f);
    const uint top = min(uint(sy), height - 1), bottom = min(top + 1, height - 1);
    const uint left = min(uint(sx), width - 1), right = min(left + 1, width - 1);
    const float down = sy - float(top), across = sx - float(left);
    device const half *plane = x + size_t(frame) * height * width * channels + channel;
    const float upper = float(plane[(top * width + left) * channels]) * (1 - across) +
                        float(plane[(top * width + right) * channels]) * across;
    const float lower = float(plane[(bottom * width + left) * channels]) * (1 - across) +
                        float(plane[(bottom * width + right) * channels]) * across;
    y[i] = half(upper * (1 - down) + lower * down);
}

// Q8_0 matrix-vector product: y[r] = sum_i dequant(W[r, i]) * x[i], one thread per row.
// W is GGUF Q8_0 bytes: each row holds cols/32 blocks of 34 bytes
// (f16 d followed by 32 signed bytes), matching `q8_0_block` in dequant.rs.
// Keeping the weights quantized on device cuts resident weight traffic by
// ~2.5x versus the f32 upload while preserving the exact dequantized value.
static inline int q8_0_sbyte(uchar b) {
    return int(int(b) << 24) >> 24; // sign-extend the low 8 bits
}

kernel void q8_0_matvec(device const uchar *w [[buffer(0)]],
                        device const float *x [[buffer(1)]],
                        device float *y [[buffer(2)]],
                        constant uint *p [[buffer(3)]],
                        uint r [[thread_position_in_grid]]) {
    const uint rows = p[0];
    const uint cols = p[1];
    if (r >= rows)
        return;
    const uint blocks = cols / 32;
    device const uchar *row = w + r * blocks * 34;
    float sum = 0.0f;
    for (uint b = 0; b < blocks; ++b) {
        device const uchar *blk = row + b * 34;
        const float d = float(((device const half *)blk)[0]);
        const uint base = b * 32;
        device const uchar *v = blk + 2;
        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
        for (uint j = 0; j < 8; ++j) {
            const uint at = j * 4;
            p0 += float(q8_0_sbyte(v[at])) * x[base + at];
            p1 += float(q8_0_sbyte(v[at + 1])) * x[base + at + 1];
            p2 += float(q8_0_sbyte(v[at + 2])) * x[base + at + 2];
            p3 += float(q8_0_sbyte(v[at + 3])) * x[base + at + 3];
        }
        // The CPU Q8_0 dot applies the scale once per block after the four
        // partial sums; mirror that order to keep the error profile.
        sum += d * ((p0 + p1) + (p2 + p3));
    }
    y[r] = sum;
}

// Q4_K matrix-vector product: y[r] = sum_i dequant(W[r, i]) * x[i], one thread per row.
// W is GGUF Q4_K bytes: each row holds cols/256 blocks of 144 bytes
// (f16 d, f16 dmin, 12 scale bytes, 128 nibble bytes), matching the CPU
// reference `q4_k_block` in mmh3-moe's dequant.rs (llama.cpp ggml-quants.c).
static inline float q4k_half(device const uchar *p) {
    return float(((device const half *)p)[0]);
}

static inline uint2 q4k_scale_min(uint j, device const uchar *q) {
    if (j < 4) {
        return uint2(q[j] & 63, q[j + 4] & 63);
    }
    uint s = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
    uint m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    return uint2(s, m);
}

kernel void q4k_matvec(device const uchar *w [[buffer(0)]],
                       device const float *x [[buffer(1)]],
                       device float *y [[buffer(2)]],
                       constant uint *p [[buffer(3)]],
                       uint r [[thread_position_in_grid]]) {
    const uint rows = p[0];
    const uint cols = p[1];
    if (r >= rows)
        return;
    const uint blocks = cols / 256;
    float sum = 0.0f;
    for (uint b = 0; b < blocks; ++b) {
        device const uchar *blk = w + (r * blocks + b) * 144;
        const float d = q4k_half(blk);
        const float dmin = q4k_half(blk + 2);
        device const uchar *scales = blk + 4;
        device const uchar *qs = blk + 16;
        const uint base = b * 256;
        for (uint sub = 0; sub < 4; ++sub) {
            uint2 sm1 = q4k_scale_min(2 * sub, scales);
            uint2 sm2 = q4k_scale_min(2 * sub + 1, scales);
            const float d1 = d * float(sm1.x);
            const float w1 = dmin * float(sm1.y);
            const float d2 = d * float(sm2.x);
            const float w2 = dmin * float(sm2.y);
            for (uint i = 0; i < 32; ++i) {
                const uchar byte = qs[sub * 32 + i];
                sum += (d1 * float(byte & 0xF) - w1) * x[base + sub * 64 + i];
                sum += (d2 * float(byte >> 4) - w2) * x[base + sub * 64 + 32 + i];
            }
        }
    }
    y[r] = sum;
}

// Fused Q4_K SwiGLU projection pair: y[r] = silu(dot(gate_r, x)) * dot(up_r, x).
// One thread per row computes both dots (x stays cache-resident), replacing
// gate/up matvec + concat + swiglu dispatches with one.
static inline float q4k_row_dot(device const uchar *w, uint r, device const float *x, uint blocks) {
    float sum = 0.0f;
    for (uint b = 0; b < blocks; ++b) {
        device const uchar *blk = w + (r * blocks + b) * 144;
        const float d = q4k_half(blk);
        const float dmin = q4k_half(blk + 2);
        device const uchar *scales = blk + 4;
        device const uchar *qs = blk + 16;
        const uint base = b * 256;
        for (uint sub = 0; sub < 4; ++sub) {
            uint2 sm1 = q4k_scale_min(2 * sub, scales);
            uint2 sm2 = q4k_scale_min(2 * sub + 1, scales);
            const float d1 = d * float(sm1.x);
            const float w1 = dmin * float(sm1.y);
            const float d2 = d * float(sm2.x);
            const float w2 = dmin * float(sm2.y);
            for (uint i = 0; i < 32; ++i) {
                const uchar byte = qs[sub * 32 + i];
                sum += (d1 * float(byte & 0xF) - w1) * x[base + sub * 64 + i];
                sum += (d2 * float(byte >> 4) - w2) * x[base + sub * 64 + 32 + i];
            }
        }
    }
    return sum;
}

kernel void q4k_swiglu(device const uchar *gate [[buffer(0)]],
                       device const uchar *up [[buffer(1)]],
                       device const float *x [[buffer(2)]],
                       device float *y [[buffer(3)]],
                       constant uint *p [[buffer(4)]],
                       uint r [[thread_position_in_grid]]) {
    const uint rows = p[0];
    const uint cols = p[1];
    if (r >= rows)
        return;
    const uint blocks = cols / 256;
    const float g = q4k_row_dot(gate, r, x, blocks);
    const float u = q4k_row_dot(up, r, x, blocks);
    y[r] = (g / (1.0f + exp(-g))) * u;
}

// Single-token and two-token verification share the same 256-lane
// RMS reduction as normalize. Exchange normalized values through local
// memory so rotation sees the rounded inputs of the separate kernels.
kernel void ace_decode_qk(device const float *qg, device const float *key,
                          device const float *qw, device const float *kw,
                          device const float *angles, device float *q, device float *k,
                          device float *gate, constant uint *p,
                          uint group [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
    const uint heads = p[0], kv = p[1], token = group / (heads + kv);
    const uint head = group % (heads + kv);
    const bool query = head < heads;
    const uint row = query ? token * heads + head : token * kv + head - heads;
    const uint index = row * 256 + tid;
    if (query) gate[index] = 1.0f / (1.0f + exp(-qg[row * 512 + 256 + tid]));
    const float x = query ? qg[row * 512 + tid] : key[index];
    threadgroup float sums[8], normalized[256];
    const float inv = rsqrt(row_sum(x * x, sums, tid) / 256.0f + 1e-6f);
    float v = x * inv * (query ? qw[tid] : kw[tid]);
    normalized[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64) {
        const uint j = tid % 32;
        const float a = angles[token * 32 + j];
        const float first = normalized[j], second = normalized[j + 32];
        v = tid < 32 ? first * cos(a) - second * sin(a) : first * sin(a) + second * cos(a);
    }
    if (query) q[index] = v;
    else k[index] = v;
}

// Deinterleave per-head [q | gate] rows: x[t, h, 2*dim] -> q[t, h, dim], g[t, h, dim].
kernel void deinterleave_qg(device const float *x [[buffer(0)]],
                            device float *q [[buffer(1)]],
                            device float *g [[buffer(2)]],
                            constant uint *p [[buffer(3)]],
                            uint i [[thread_position_in_grid]]) {
    const uint tokens = p[0];
    const uint heads = p[1];
    const uint dim = p[2];
    if (i >= tokens * heads * dim)
        return;
    const uint t = i / (heads * dim);
    const uint h = (i / dim) % heads;
    const uint j = i % dim;
    const uint src = (t * heads + h) * 2 * dim;
    q[i] = x[src + j];
    g[i] = x[src + dim + j];
}

// Grouped RMSNorm with per-group weights: row_inv_rms computes one
// rsqrt(mean(x^2)+eps) per row (serial per row; rows are few in decode),
// grouped_norm_apply scales by inv[row] * w[(row % hc) * cols + col].
kernel void row_inv_rms(device const float *x [[buffer(0)]],
                        device float *inv [[buffer(1)]],
                        constant uint *p [[buffer(2)]],
                        uint r [[thread_position_in_grid]]) {
    if (r >= p[0])
        return;
    const uint cols = p[1];
    float ss = 0.0f;
    for (uint c = 0; c < cols; ++c) {
        const float v = x[r * cols + c];
        ss += v * v;
    }
    inv[r] = rsqrt(ss / float(cols) + as_type<float>(p[2]));
}

kernel void grouped_norm_apply(device const float *x [[buffer(0)]],
                               device const float *inv [[buffer(1)]],
                               device const float *w [[buffer(2)]],
                               device float *y [[buffer(3)]],
                               constant uint *p [[buffer(4)]],
                               uint i [[thread_position_in_grid]]) {
    const uint cols = p[1];
    const uint hc = p[2];
    if (i >= p[0] * cols)
        return;
    const uint r = i / cols;
    const uint c = i % cols;
    y[i] = x[i] * inv[r] * w[(r % hc) * cols + c];
}

// Depthwise causal conv step (kernel=4, dilation=1, single token):
// state[c*3..c*3+3] holds the last 3 inputs (oldest first); computes
// silu(sum_k w[c*4+k] * tap_k) with tap = [state0, state1, state2, x],
// then shifts the state left and appends x. One thread per channel.
kernel void conv1d_step(device const float *x [[buffer(0)]],
                        device float *state [[buffer(1)]],
                        device const float *w [[buffer(2)]],
                        device float *y [[buffer(3)]],
                        constant uint *p [[buffer(4)]],
                        uint c [[thread_position_in_grid]]) {
    if (c >= p[0])
        return;
    float s0 = state[c * 3];
    float s1 = state[c * 3 + 1];
    float s2 = state[c * 3 + 2];
    float xv = x[c];
    const float acc = w[c * 4] * s0 + w[c * 4 + 1] * s1 + w[c * 4 + 2] * s2 + w[c * 4 + 3] * xv;
    y[c] = acc / (1.0f + exp(-acc));
    state[c * 3] = s1;
    state[c * 3 + 1] = s2;
    state[c * 3 + 2] = xv;
}

// Expand post-conv [q | k | v] channels to per-value-head q/k/v:
// q/k heads repeat key_heads -> value_heads with l2norm (x * rsqrt(sum x^2 + 1e-6)),
// q additionally scaled by 1/sqrt(head_k); v copies directly.
// Thread idx: [0, value_heads) q, [value_heads, 2*value_heads) k, rest v.
kernel void expand_qkv(device const float *x [[buffer(0)]],
                       device float *q [[buffer(1)]],
                       device float *k [[buffer(2)]],
                       device float *v [[buffer(3)]],
                       constant uint *p [[buffer(4)]],
                       uint idx [[thread_position_in_grid]]) {
    const uint key_heads = p[0];
    const uint value_heads = p[1];
    const uint head_k = p[2];
    const uint head_v = p[3];
    if (idx >= 3 * value_heads)
        return;
    const uint k_off = key_heads * head_k;
    const uint v_off = k_off + key_heads * head_k;
    if (idx < value_heads) {
        const uint src = (idx % key_heads) * head_k;
        float ss = 0.0f;
        for (uint j = 0; j < head_k; ++j) {
            const float t = x[src + j];
            ss += t * t;
        }
        const float scale = rsqrt(ss + 1e-6f) / sqrt(float(head_k));
        for (uint j = 0; j < head_k; ++j) {
            q[idx * head_k + j] = x[src + j] * scale;
        }
    } else if (idx < 2 * value_heads) {
        const uint h = idx - value_heads;
        const uint src = k_off + (h % key_heads) * head_k;
        float ss = 0.0f;
        for (uint j = 0; j < head_k; ++j) {
            const float t = x[src + j];
            ss += t * t;
        }
        const float scale = rsqrt(ss + 1e-6f);
        for (uint j = 0; j < head_k; ++j) {
            k[h * head_k + j] = x[src + j] * scale;
        }
    } else {
        const uint h = idx - 2 * value_heads;
        for (uint j = 0; j < head_v; ++j) {
            v[h * head_v + j] = x[v_off + h * head_v + j];
        }
    }
}

// One recurrent GatedDeltaNet step per head (state S [heads, dk, dv] in place):
// S *= exp(g); kv = S.k; delta = (v - kv) * beta; S += k (x) delta; out = S.q.
// q/k arrive l2-normalized (q pre-scaled by 1/sqrt(dk)) from expand_qkv.
kernel void delta_step(device float *s [[buffer(0)]],
                       device const float *q [[buffer(1)]],
                       device const float *k [[buffer(2)]],
                       device const float *v [[buffer(3)]],
                       device const float *g [[buffer(4)]],
                       device const float *beta [[buffer(5)]],
                       device float *out [[buffer(6)]],
                       constant uint *p [[buffer(7)]],
                       uint h [[threadgroup_position_in_grid]],
                       uint i [[thread_index_in_threadgroup]]) {
    const uint dk = p[1];
    const uint dv = p[2];
    if (h >= p[0] || i >= dv)
        return;
    device float *sh = s + h * dk * dv;
    const float decay = exp(g[h]);
    for (uint j = 0; j < dk; ++j) {
        sh[j * dv + i] *= decay;
    }
    float kv = 0.0f;
    for (uint j = 0; j < dk; ++j) {
        kv += sh[j * dv + i] * k[h * dk + j];
    }
    const float d = (v[h * dv + i] - kv) * beta[h];
    for (uint j = 0; j < dk; ++j) {
        sh[j * dv + i] += k[h * dk + j] * d;
    }
    float sum = 0.0f;
    for (uint j = 0; j < dk; ++j) {
        sum += sh[j * dv + i] * q[h * dk + j];
    }
    out[h * dv + i] = sum;
}

// Hyper-connection reductions over the stream axis (layout [tokens][hc][hidden]):
// hc_mean: out[t, j] = mean_s(in[t, s, j]); hc_combine (in place):
// residual[t, s, j] += out[t, j] * inject[t, s].
kernel void hc_mean(device const float *x [[buffer(0)]],
                    device float *y [[buffer(1)]],
                    constant uint *p [[buffer(2)]],
                    uint i [[thread_position_in_grid]]) {
    const uint tokens = p[0];
    const uint hidden = p[1];
    const uint hc = p[2];
    if (i >= tokens * hidden)
        return;
    const uint t = i / hidden;
    const uint j = i % hidden;
    float sum = 0.0f;
    for (uint s = 0; s < hc; ++s) {
        sum += x[(t * hc + s) * hidden + j];
    }
    y[i] = sum / float(hc);
}

kernel void hc_combine(device float *res [[buffer(0)]],
                       device const float *out [[buffer(1)]],
                       device const float *inject [[buffer(2)]],
                       constant uint *p [[buffer(3)]],
                       uint i [[thread_position_in_grid]]) {
    const uint tokens = p[0];
    const uint hidden = p[1];
    const uint hc = p[2];
    if (i >= tokens * hc * hidden)
        return;
    const uint t = i / (hc * hidden);
    const uint s = (i / hidden) % hc;
    const uint j = i % hidden;
    res[i] += out[t * hidden + j] * inject[t * hc + s];
}

// y[i] = b[i] * sigmoid(sum_j a[j] * w[j]) per row, one threadgroup per row.
// Used for the shared-expert gate: avoids downloading the activations to
// the host just to compute one scalar dot per layer. Reduction is a
// threadgroup tree sum (order differs from the sequential CPU dot by
// ~1ulp, irrelevant on the resident path).
kernel void sigmoid_dot_scale(device const float *a [[buffer(0)]],
                              device const float *w [[buffer(1)]],
                              device const float *b [[buffer(2)]],
                              device float *y [[buffer(3)]],
                              constant uint *p [[buffer(4)]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint row [[threadgroup_position_in_grid]]) {
    const uint cols = p[0];
    if (row >= p[1])
        return;
    device const float *ar = a + row * cols;
    device const float *wr = w + row * cols;
    device const float *br = b + row * cols;
    device float *yr = y + row * cols;
    threadgroup float partial[256];
    threadgroup float scale;
    float s = 0.0f;
    for (uint j = tid; j < cols; j += 256) {
        s += ar[j] * wr[j];
    }
    partial[tid] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            partial[tid] += partial[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        scale = 1.0f / (1.0f + exp(-partial[0]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = tid; j < cols; j += 256) {
        yr[j] = br[j] * scale;
    }
}

// ---- ACE spectral decoder kernels (FP32, channel-plane layout) ----
// Activations are [C][H][W] flattened; weights use the ACE bundle
// layout [out][kh][kw][in]. p[0] is always the element count.

kernel void spec_conv2d(device const float *x, device const float *w, device const float *bias,
                        device float *y, constant uint *p, uint i [[thread_position_in_grid]]) {
    if (i >= p[0])
        return;
    const uint cin = p[1], H = p[2], W = p[3], cout = p[4], Hout = p[5], Wout = p[6];
    const uint kh = p[7], kw = p[8];
    const int ph = (int)p[9], pw = (int)p[10];
    const uint o = i / (Hout * Wout);
    const uint rem = i % (Hout * Wout);
    const uint oy = rem / Wout, ox = rem % Wout;
    float acc = bias[o];
    for (uint dy = 0; dy < kh; dy++) {
        const int iy = (int)oy + (int)dy - ph;
        if (iy < 0 || iy >= (int)H)
            continue;
        for (uint dx = 0; dx < kw; dx++) {
            const int ix = (int)ox + (int)dx - pw;
            if (ix < 0 || ix >= (int)W)
                continue;
            const uint wbase = ((o * kh + dy) * kw + dx) * cin;
            const uint xbase = (uint)iy * W + (uint)ix;
            for (uint ic = 0; ic < cin; ic++) {
                acc += w[wbase + ic] * x[ic * H * W + xbase];
            }
        }
    }
    y[i] = acc;
}

// Gather-form transposed conv: each output element reverse-maps to
// the contributing input taps (deterministic, no atomics).
kernel void spec_conv_transpose2d(device const float *x, device const float *w, device const float *bias,
                                  device float *y, constant uint *p, uint i [[thread_position_in_grid]]) {
    if (i >= p[0])
        return;
    const uint cin = p[1], H = p[2], W = p[3], cout = p[4], Hout = p[5], Wout = p[6];
    const uint kh = p[7], kw = p[8];
    const int sh = (int)p[11], sw = (int)p[12];
    const int ph = (int)p[9], pw = (int)p[10];
    const uint o = i / (Hout * Wout);
    const uint rem = i % (Hout * Wout);
    const uint oy = rem / Wout, ox = rem % Wout;
    float acc = bias[o];
    for (uint dy = 0; dy < kh; dy++) {
        const int numy = (int)oy + ph - (int)dy;
        if (numy < 0 || numy % sh != 0)
            continue;
        const uint iy = (uint)(numy / sh);
        if (iy >= H)
            continue;
        for (uint dx = 0; dx < kw; dx++) {
            const int numx = (int)ox + pw - (int)dx;
            if (numx < 0 || numx % sw != 0)
                continue;
            const uint ix = (uint)(numx / sw);
            if (ix >= W)
                continue;
            const uint wbase = ((o * kh + dy) * kw + dx) * cin;
            const uint xbase = iy * W + ix;
            for (uint ic = 0; ic < cin; ic++) {
                acc += w[wbase + ic] * x[ic * H * W + xbase];
            }
        }
    }
    y[i] = acc;
}

// SnakeBeta elementwise: y = v + sin^2(alpha*v) * inv_beta.
// axis 0: parameter index = i % cols (per frequency bin);
// axis 1: parameter index = i / cols (per channel).
kernel void spec_snake_beta(device const float *x, device const float *alpha,
                            device const float *inv_beta, device float *y,
                            constant uint *p, uint i [[thread_position_in_grid]]) {
    if (i >= p[0])
        return;
    const uint cols = p[2];
    const uint idx = p[3] == 0 ? (i % cols) : (i / cols);
    const float v = x[i];
    const float s = sin(alpha[idx] * v);
    y[i] = v + s * s * inv_beta[idx];
}

// Nearest-neighbour upsample by integer factors (sy, sx).
kernel void spec_upsample_nearest(device const float *x, device float *y,
                                  constant uint *p, uint i [[thread_position_in_grid]]) {
    if (i >= p[0])
        return;
    const uint H = p[2], W = p[3], sy = p[4], sx = p[5], Wout = p[7];
    const uint Hout = p[6];
    const uint o = i / (Hout * Wout);
    const uint rem = i % (Hout * Wout);
    const uint iy = (rem / Wout) / sy;
    const uint ix = (rem % Wout) / sx;
    y[i] = x[o * H * W + iy * W + ix];
}

// Bottleneck split: in [8*c8][T] -> out [c8][T][8] (freq last).
kernel void spec_split_freq(device const float *x, device float *y,
                            constant uint *p, uint i [[thread_position_in_grid]]) {
    if (i >= p[0])
        return;
    const uint T = p[2];
    const uint f = i % 8;
    const uint t = (i / 8) % T;
    const uint c = i / (8 * T);
    y[i] = x[(c * 8 + f) * T + t];
}

// ACE loop injection: retained = state*decay; coeff = (retained.write)
// / (write.write + eps) when ortho; out = retained - coeff*write + write.
// One threadgroup per [width] row. p = [width, eps_bits, use_ortho].
kernel void spec_loop_inject(device const float *state, device const float *decay,
                             device const float *write, device float *out,
                             constant uint *p, uint tid [[thread_index_in_threadgroup]],
                             uint row [[threadgroup_position_in_grid]]) {
    const uint width = p[0];
    state += row * width;
    write += row * width;
    out += row * width;
    const float eps = as_type<float>(p[1]);
    threadgroup float partial_num[256];
    threadgroup float partial_den[256];
    threadgroup float coeff;
    float num = 0.0f;
    float den = 0.0f;
    for (uint i = tid; i < width; i += 256) {
        const float r = state[i] * decay[i];
        num += r * write[i];
        den += write[i] * write[i];
    }
    partial_num[tid] = num;
    partial_den[tid] = den;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            partial_num[tid] += partial_num[tid + stride];
            partial_den[tid] += partial_den[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        coeff = p[2] != 0 ? partial_num[0] / (partial_den[0] + eps) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < width; i += 256) {
        out[i] = state[i] * decay[i] - coeff * write[i] + write[i];
    }
}

// Crop time and transpose HWC to channel planes in one pass. The padded
// tile keeps both the global reads and writes contiguous across lanes.
kernel void spec_planes(device const float *x, device float *planes, constant uint *p,
                        uint tid [[thread_index_in_threadgroup]],
                        uint group [[threadgroup_position_in_grid]]) {
    threadgroup float tile[16][17];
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

// Final 7x7 projection. Both components share the same input. Keep
// dy, dx, channel order (including the initial bias) for each sum.
kernel void spec_output(device const float *x, device const float *w, device const float *bias,
                        device float *out, constant uint *p, uint i [[thread_position_in_grid]]) {
    const uint cin = p[0], h = p[1], width = p[2];
    const uint t = i / width, f = i % width;
    float2 acc(bias[0], bias[1]);
    for (uint dy = 0; dy < 7; ++dy) {
        const uint y = t + dy - 3;
        if (y >= h) continue;
        for (uint dx = 0; dx < 7; ++dx) {
            const uint col = f + dx - 3;
            if (col >= width) continue;
            const uint tap = (dy * 7 + dx) * cin;
            for (uint c = 0; c < cin; ++c) {
                float v = x[(c * h + y) * width + col];
                acc += float2(w[tap + c], w[49 * cin + tap + c]) * v;
            }
        }
    }
    out[i] = acc.x;
    out[i + h * width] = acc.y;
}

// Spectral decoder activations are [time * frequency, channels]. Gather
// a dense patch or one packed frequency phase in flipped-kernel order.
kernel void spec_patch(device const float4 *x, device float4 *cols,
                       constant uint *p, uint i [[thread_position_in_grid]]) {
    const uint c4 = p[0], h = p[1], w = p[2], kh = p[3], kw = p[4];
    const uint tap = i / c4, pix = p[7] + tap / (kh * kw);
    const uint sy = p[8], sx = p[9], ow = w * sx;
    const uint y = pix / ow + (tap / kw) % kh - p[5], f = pix % ow + tap % kw - p[6];
    if (sy == 1 && sx == 1) {
        cols[i] = y < h && f < w ? x[(y * w + f) * c4 + i % c4] : float4(0);
        return;
    }
    cols[i] = y < h * sy && f < ow && y % sy == 0 && f % sx == 0
        ? x[((y / sy) * w + f / sx) * c4 + i % c4] : float4(0);
}

// Apply the first SnakeBeta, or combine the 3x3 bias and second SnakeBeta.
kernel void spec_activate(device const float4 *x, device const float4 *bias,
                          device const float *alpha, device const float *inv_beta,
                          device float4 *out, constant uint *p, uint i [[thread_position_in_grid]]) {
    // The first SnakeBeta only feeds a 3x3 filter. Leave unused rows
    // zero for the MPS boundary slices and the edge packing pass.
    if (!p[3] && (i < p[4] || i >= p[5])) {
        out[i] = 0;
        return;
    }
    const uint c4 = p[0], f = (i / c4 + p[2]) % p[1];
    float4 v = x[i];
    if (p[3]) v += bias[i % c4];
    const float4 s = sin(alpha[f] * v);
    out[p[2] * c4 + i] = v + s * s * inv_beta[f];
}

// Scatter one phase. Keep both additions in the original order.
kernel void spec_phase_add(device const float4 *x, device const float4 *bias,
                           device const float4 *shortcut, device float4 *out,
                           device const float4 *skip_bias,
                           constant uint *p, uint i [[thread_position_in_grid]]) {
    const uint c4 = p[0], pix = p[1] + i / c4;
    // MPS slices may straddle the requested time range in planar mode.
    if (p[4] && (pix - p[5]) * p[2] >= p[4]) return;
    const uint dst = p[4] ? (i % c4) * p[4] + (pix - p[5]) * p[2] + p[3]
                          : (pix * p[2] + p[3]) * c4 + i % c4;
    float4 residual = shortcut[p[1] * c4 + i];
    if (p[6]) residual += skip_bias[i % c4];
    out[dst] = (x[i] + bias[i % c4]) + residual;
}

// Pixel shuffle one 2x2 phase directly into the output spectrum.
kernel void spec_time_phase_add(device const float4 *x, device const float4 *bias,
                                device const float4 *skip, device float4 *out,
                                device const float4 *skip_bias,
                                constant uint *p, uint i [[thread_position_in_grid]]) {
    const uint c4 = p[0], pix = p[1] + i / c4, w = p[2], phase = p[3];
    const uint dst = (2 * (pix / w) + phase / 2) * (2 * w) + 2 * (pix % w) + phase % 2;
    float4 residual = skip[p[1] * c4 + i];
    if (p[4]) residual += skip_bias[i % c4];
    out[dst * c4 + i % c4] = (x[i] + bias[i % c4]) + residual;
}

// Dense path for time upsampling and short products.
kernel void spec_shuffle_add(device const float4 *x, device const float4 *bias,
                             device const float4 *shortcut, device float4 *out,
                             device const float4 *skip_bias,
                             constant uint *p, uint i [[thread_position_in_grid]]) {
    const uint c4 = p[0], w = p[1], pix = p[2] + i / c4;
    const uint ow = w * p[4];
    const uint src = pix / ow / p[3] * w + (pix % ow) / p[4];
    if (p[5] && pix - p[6] >= p[5]) return;
    const uint dst = p[5] ? (i % c4) * p[5] + (pix - p[6]) : p[2] * c4 + i;
    float4 residual = shortcut[src * c4 + i % c4];
    if (p[7]) residual += skip_bias[i % c4];
    out[dst] = (x[i] + bias[i % c4]) + residual;
}

// im2col for spec_conv2d: fills cols[pixel, (dy*kw+dx)*cin + ic] with
// the zero-padded input patch. One thread per output pixel.
// p = [pixels_in_chunk, cin, H, W, Hout, Wout, kh, kw, pad_h, pad_w, row0]
kernel void spec_columns2d(device const float *x, device float *cols,
                           constant uint *p, uint i [[thread_position_in_grid]]) {
    if (i >= p[0])
        return;
    const uint cin = p[1], H = p[2], W = p[3], Wout = p[5], kh = p[6], kw = p[7];
    const int ph = (int)p[8], pw = (int)p[9];
    const uint pix = p[10] + i;
    const uint oy = pix / Wout, ox = pix % Wout;
    device float *dst = cols + (uint)i * kh * kw * cin;
    for (uint dy = 0; dy < kh; dy++) {
        const int iy = (int)oy + (int)dy - ph;
        for (uint dx = 0; dx < kw; dx++) {
            const int ix = (int)ox + (int)dx - pw;
            const uint base = (dy * kw + dx) * cin;
            if (iy < 0 || iy >= (int)H || ix < 0 || ix >= (int)W) {
                for (uint ic = 0; ic < cin; ic++)
                    dst[base + ic] = 0.0f;
            } else {
                const uint xbase = (uint)iy * W + (uint)ix;
                for (uint ic = 0; ic < cin; ic++) {
                    dst[base + ic] = x[ic * H * W + xbase];
                }
            }
        }
    }
}

// Zero-insert upsample by integer factors (for transposed conv as
// regular conv on a dilated grid): y[o][oy][ox] = x[o][oy/sy][ox/sx]
// when both coordinates are on the stride lattice, else 0.
kernel void spec_upsample_zeros(device const float *x, device float *y,
                                constant uint *p, uint i [[thread_position_in_grid]]) {
    if (i >= p[0])
        return;
    const uint H = p[2], W = p[3], sy = p[4], sx = p[5], Wout = p[7];
    const uint Hout = p[6];
    const uint o = i / (Hout * Wout);
    const uint rem = i % (Hout * Wout);
    const uint oy = rem / Wout, ox = rem % Wout;
    float v = 0.0f;
    if (oy % sy == 0 && ox % sx == 0) {
        v = x[o * H * W + (oy / sy) * W + (ox / sx)];
    }
    y[i] = v;
}

// Tiled direct Conv2d: one threadgroup computes a 16x16 output tile
// for a block of 8 output channels. Input tiles are staged in
// threadgroup memory per input-channel block of 16, so each input
// element is read once per output-channel block instead of once per
// (output channel, tap). No im2col materialization, no host sync.
// p = [cout, pixels, cin, H, W, Hout, Wout, kh, kw, pad_h, pad_w, num_tile_blocks]
kernel void spec_conv2d_tiled(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]],
                              device const float *bias [[buffer(2)]], device float *y [[buffer(3)]],
                              constant uint *p [[buffer(4)]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint gid [[threadgroup_position_in_grid]]) {
    const uint cout = p[0], pixels = p[1], cin = p[2], H = p[3], W = p[4];
    const uint Hout = p[5], Wout = p[6], kh = p[7], kw = p[8];
    const int ph = (int)p[9], pw = (int)p[10];
    const uint ntb = p[11];
    const uint tiles_x = (Wout + 15) / 16;
    const uint pix_block = gid % ntb;
    const uint oc_block = gid / ntb;
    const uint tile_y = pix_block / tiles_x;
    const uint tile_x = pix_block % tiles_x;
    const uint ty = tid / 16, tx = tid % 16;
    const uint oy = tile_y * 16 + ty;
    const uint ox = tile_x * 16 + tx;
    const bool valid = oy < Hout && ox < Wout;
    const uint pix = oy * Wout + ox;
    const uint tile_h = kh + 15;
    const uint tile_w = kw + 15;
    threadgroup float tile[8 * 22 * 22];
    float acc[8];
    const uint oc0 = oc_block * 8;
    for (uint oc = 0; oc < 8; oc++)
        acc[oc] = (oc0 + oc < cout) ? bias[oc0 + oc] : 0.0f;
    const uint tapcin = kh * kw * cin;
    const int oy0 = (int)(tile_y * 16) - ph;
    const int ox0 = (int)(tile_x * 16) - pw;
    for (uint ic0 = 0; ic0 < cin; ic0 += 8) {
        const uint icb = min(8u, cin - ic0);
        const uint elems = icb * tile_h * tile_w;
        for (uint e = tid; e < elems; e += 256) {
            const uint ic = e / (tile_h * tile_w);
            const uint rem = e % (tile_h * tile_w);
            const int sy = oy0 + (int)(rem / tile_w);
            const int sx = ox0 + (int)(rem % tile_w);
            float v = 0.0f;
            if (sy >= 0 && sy < (int)H && sx >= 0 && sx < (int)W) {
                v = x[(ic0 + ic) * H * W + (uint)sy * W + (uint)sx];
            }
            tile[e] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid) {
            for (uint dy = 0; dy < kh; dy++) {
                for (uint dx = 0; dx < kw; dx++) {
                    const uint tap = dy * kw + dx;
                    for (uint ic = 0; ic < icb; ic++) {
                        const float v = tile[(ic * tile_h + dy + ty) * tile_w + dx + tx];
                        const uint wbase = tap * cin + ic0 + ic;
                        for (uint oc = 0; oc < 8; oc++) {
                            if (oc0 + oc < cout) {
                                acc[oc] += w[(oc0 + oc) * tapcin + wbase] * v;
                            }
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (valid) {
        for (uint oc = 0; oc < 8; oc++) {
            if (oc0 + oc < cout) {
                y[(oc0 + oc) * pixels + pix] = acc[oc];
            }
        }
    }
}

// Fused DiT GDN sequence scan: one threadgroup per value head runs
// the full causal (or reverse) scan for its head in-kernel —
// depthwise conv1d(SiLU) -> q/k L2norm -> delta-rule recurrence ->
// RMSNorm-gated epilogue — replacing ~14 dispatches per position
// with one dispatch per layer. State S[dk][dv] is distributed over
// 256 threads (thread t owns column v=t%128, k-half t/128); partial
// kv/output sums combine through threadgroup memory.
// Buffers: qkv_all, a_all, b_all, z_all, conv_w, dt_bias, neg_exp_a,
//          norm_w, gated_out, q_out
// p = [vh, dk, dv, kh, channels, len, reverse]
// DiT with 128-wide heads. Move the time-independent causal convolution
// and normalizations out of the sequential recurrence. Each reduction uses
// the original channel order, including the two distinct 64-term dot sums.
kernel void spec_scan_conv(device const float *x, device const float4 *weights,
                           device float *mixed, device float *queries,
                           constant uint *p, uint i [[thread_position_in_grid]]) {
    const uint width = p[0] * 128, channels = 3 * width;
    const uint t = i / channels, c = i % channels;
    const uint step = p[2] ? p[1] - 1 - t : t;
    const uint stride = p[2] ? 0u - channels : channels;
    const float a = step >= 3 ? x[i - 3 * stride] : 0.0f;
    const float b = step >= 2 ? x[i - 2 * stride] : 0.0f;
    const float d = step >= 1 ? x[i - stride] : 0.0f;
    const float4 w = weights[c];
    const float v = w.x * a + w.y * b + w.z * d + w.w * x[i];
    const float y = v / (1.0f + exp(-v));
    mixed[i] = y;
    if (c < width && t >= p[4]) queries[(t - p[4]) * width + c] = y;
}

kernel void spec_scan_params(device float *mixed, device const float *a, device const float *b,
                             device const float *bias, device const float *neg_exp_a,
                             device float2 *params, constant uint *p, uint i [[thread_position_in_grid]]) {
    const uint heads = p[0], h = i % heads, width = heads * 128;
    const uint base = (i / heads) * 3 * width + h * 128;
    float ssq = 0.0f, ssk = 0.0f;
    for (uint j = 0; j < 128; j++) {
        const float q = mixed[base + j], k = mixed[base + width + j];
        ssq += q * q;
        ssk += k * k;
    }
    const float av = a[i] + bias[h];
    const float sp = av > 20.0f ? av : log(1.0f + exp(av));
    const float qs = rsqrt(ssq + 1e-6f) / sqrt(float(p[3]));
    const float ks = rsqrt(ssk + 1e-6f);
    // All 128 value columns of this head use the same normalized q and k.
    device float4 *q = (device float4 *)(mixed + base);
    device float4 *k = q + width / 4;
    for (uint j = 0; j < 32; ++j) {
        q[j] *= qs;
        k[j] *= ks;
    }
    params[i] = float2(exp(sp * neg_exp_a[h]), 1.0f / (1.0f + exp(-b[i])));
}

// Lanes 0..15 and 16..31 own opposite halves of the state for the same
// sixteen values. The shuffle replaces two threadgroup-wide reductions.
kernel void spec_scan_recur(device const float *mixed, device const float2 *params,
                            device float *values, constant uint *p,
                            uint tid [[thread_position_in_grid]]) {
    // Each SIMD group owns 16 independent values. Split one head across
    // eight groups so the scheduler can distribute a 16-head scan.
    const uint heads = p[0], width = heads * 128, h = tid / 256;
    const uint col = (tid / 32 % 8) * 16 + tid % 16;
    const uint first = (tid & 16) ? 64 : 0;
    float4 state[16] = {};
    for (uint step = 0; step < p[1]; ++step) {
        const uint pos = p[2] ? p[1] - 1 - step : step;
        const uint base = pos * 3 * width + h * 128;
        const float2 s = params[pos * heads + h];
        const device float4 *q = (const device float4 *)(mixed + base + first);
        const device float4 *k = q + width / 4;
        float kv = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 16; ++j) {
            state[j] *= s.x;
            const float4 key = k[j];
            // Preserve the serial 64-term sum in each half.
            #pragma unroll
            for (uint c = 0; c < 4; ++c) kv += state[j][c] * key[c];
        }
        kv += simd_shuffle_xor(kv, 16);
        const float delta = (mixed[base + 2 * width + col] - kv) * s.y;
        float ov = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 16; ++j) {
            state[j] += k[j] * delta;
            const float4 query = q[j];
            #pragma unroll
            for (uint c = 0; c < 4; ++c) ov += state[j][c] * query[c];
        }
        ov += simd_shuffle_xor(ov, 16);
        if (first == 0) values[pos * width + h * 128 + col] = ov;
    }
}

kernel void spec_scan_gate(device const float *values, device const float *z,
                           device const float *norm, device float *gated,
                           constant uint *p, uint i [[thread_position_in_grid]]) {
    const uint base = i * 128;
    float ss = 0.0f;
    for (uint j = 0; j < 128; ++j) {
        const float v = values[base + j];
        // The original kernel stores each square before summation.
        // Explicit rounding prevents contraction with the running sum.
        ss += fma(v, v, 0.0f);
    }
    const float inv = rsqrt(ss / float(p[3]) + 1e-6f);
    for (uint j = 0; j < 128; ++j) {
        const float zv = z[base + j];
        gated[base + j] = values[base + j] * inv * norm[j] * (zv / (1.0f + exp(-zv)));
    }
}

kernel void spec_gdn_scan_fused(device const float *qkv [[buffer(0)]],
                                device const float *a_all [[buffer(1)]],
                                device const float *b_all [[buffer(2)]],
                                device const float *z_all [[buffer(3)]],
                                device const float *conv_w [[buffer(4)]],
                                device const float *dt_bias [[buffer(5)]],
                                device const float *neg_exp_a [[buffer(6)]],
                                device const float *norm_w [[buffer(7)]],
                                device float *gated [[buffer(8)]],
                                device float *q_out [[buffer(9)]],
                                constant uint *p [[buffer(10)]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint h [[threadgroup_position_in_grid]]) {
    const uint vh = p[0], dk = p[1], dv = p[2], kh = p[3], channels = p[4], len = p[5];
    const bool reverse = p[6] != 0;
    if (h >= vh)
        return;
    const uint kh_h = h % kh;
    threadgroup float hist[384 * 3];
    threadgroup float mixed[384];
    threadgroup float qn[128];
    threadgroup float kn[128];
    threadgroup float part[256];
    threadgroup float scalars[2];
    for (uint i = tid; i < 384 * 3; i += 256)
        hist[i] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float st[64];
    for (uint j = 0; j < 64; j++)
        st[j] = 0.0f;
    const uint vcol = tid % dv;
    const uint koff = (tid >= dv) ? dk / 2 : 0;
    const uint k_half = dk / 2;
    for (uint step = 0; step < len; step++) {
        const uint pos = reverse ? (len - 1 - step) : step;
        // conv phase over this head's 384 channels (q,k,v)
        for (uint c = tid; c < 384; c += 256) {
            const uint gc = (c < dk) ? (kh_h * dk + c)
                          : (c < 2 * dk) ? (kh * dk + kh_h * dk + (c - dk))
                                         : (2 * kh * dk + h * dv + (c - 2 * dk));
            const float xv = qkv[(ulong)pos * channels + gc];
            float s0 = hist[c * 3], s1 = hist[c * 3 + 1], s2 = hist[c * 3 + 2];
            float acc = conv_w[gc * 4] * s0 + conv_w[gc * 4 + 1] * s1 +
                        conv_w[gc * 4 + 2] * s2 + conv_w[gc * 4 + 3] * xv;
            mixed[c] = acc / (1.0f + exp(-acc));
            hist[c * 3] = s1;
            hist[c * 3 + 1] = s2;
            hist[c * 3 + 2] = xv;
            if (c < dk && pos >= p[7]) {
                q_out[(ulong)(pos - p[7]) * (kh * dk) + kh_h * dk + c] = mixed[c];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // q/k L2 norms (thread 0 computes scales; broadcast via scalars)
        if (tid == 0) {
            float ssq = 0.0f, ssk = 0.0f;
            for (uint j = 0; j < dk; j++) {
                ssq += mixed[j] * mixed[j];
                ssk += mixed[dk + j] * mixed[dk + j];
            }
            scalars[0] = rsqrt(ssq + 1e-6f) / sqrt(float(dk));
            scalars[1] = rsqrt(ssk + 1e-6f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < dk) {
            qn[tid] = mixed[tid] * scalars[0];
            kn[tid] = mixed[dk + tid] * scalars[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // scalar g/beta for this head/position (redundant per thread)
        const float av = a_all[(ulong)pos * vh + h] + dt_bias[h];
        const float sp = av > 20.0f ? av : log(1.0f + exp(av));
        const float decay = exp(sp * neg_exp_a[h]);
        const float bv = b_all[(ulong)pos * vh + h];
        const float beta = 1.0f / (1.0f + exp(-bv));
        for (uint j = 0; j < k_half; j++)
            st[j] *= decay;
        float kvp = 0.0f;
        for (uint j = 0; j < k_half; j++)
            kvp += st[j] * kn[koff + j];
        part[tid] = kvp;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float kv = part[vcol] + part[vcol + dv];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float d = (mixed[2 * dk + vcol] - kv) * beta;
        for (uint j = 0; j < k_half; j++)
            st[j] += kn[koff + j] * d;
        float outp = 0.0f;
        for (uint j = 0; j < k_half; j++)
            outp += st[j] * qn[koff + j];
        part[tid] = outp;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float ov = part[vcol] + part[vcol + dv];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        part[tid] = (tid < dv) ? ov * ov : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float ss = 0.0f;
            for (uint j = 0; j < dv; j++)
                ss += part[j];
            scalars[0] = rsqrt(ss / float(dv) + 1e-6f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < dv) {
            const float zv = z_all[((ulong)pos * vh + h) * dv + tid];
            const float silu_z = zv / (1.0f + exp(-zv));
            gated[((ulong)pos * vh + h) * dv + tid] =
                ov * scalars[0] * norm_w[tid] * silu_z;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Fused single-token GDN step for the looped Qwen3.5 LM. One
// threadgroup per value head runs depthwise conv1d(SiLU) with a
// persistent 3-tap state, q/k L2 norms, one delta-rule recurrence
// step on an fp32 [dk][dv] state, and the RMSNorm-gated epilogue,
// replacing ~10 separate dispatches per layer per token.
// Buffers: qkv[channels], a[vh], b[vh], z[vh*dv], conv_w[channels,4],
//          dt_bias[vh], neg_exp_a[vh], norm_w[dv], s[vh*dk*dv],
//          conv[channels,3], gated[vh*dv], s_out, conv_out
// p = [vh, dk, dv, kh, channels]
kernel void spec_gdn_step_fused(device const float *qkv [[buffer(0)]],
                                device const float *a_all [[buffer(1)]],
                                device const float *b_all [[buffer(2)]],
                                device const float *z_all [[buffer(3)]],
                                device const float *conv_w [[buffer(4)]],
                                device const float *dt_bias [[buffer(5)]],
                                device const float *neg_exp_a [[buffer(6)]],
                                device const float *norm_w [[buffer(7)]],
                                device float *s [[buffer(8)]],
                                device float *conv [[buffer(9)]],
                                device float *gated [[buffer(10)]],
                                device float *s_out [[buffer(11)]],
                                device float *conv_out [[buffer(12)]],
                                constant uint *p [[buffer(13)]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint h [[threadgroup_position_in_grid]]) {
    const uint vh = p[0], dk = 128, dv = 128, kh = p[3], channels = p[4];
    if (h >= vh)
        return;
    const uint kh_h = h % kh;
    const uint k_half = dk / 2;
    const uint vcol = tid % dv;
    const uint koff = (tid >= dv) ? k_half : 0;
    threadgroup float mixed[384];
    threadgroup float qn[128];
    threadgroup float kn[128];
    threadgroup float part[256];
    threadgroup float scalars[2];
    // Start the coalesced state read before the serial q/k reductions.
    // A verification pair retains the anchor state in registers and in
    // the alternate buffer. Only the proposal overwrites the input state.
    const uint first = h * dk * dv + koff * dv + vcol;
    float st[64];
    for (uint j = 0; j < k_half; ++j)
        st[j] = s[first + j * dv];
    for (uint pos = 0; pos < p[5]; ++pos) {
        device float *state = pos == 0 ? s_out : s;
        device float *history = pos == 0 ? conv_out : conv;
        // depthwise conv1d step, 384 channels per head
        for (uint c = tid; c < 384; c += 256) {
            const uint gc = (c < dk) ? (kh_h * dk + c)
                          : (c < 2 * dk) ? (kh * dk + kh_h * dk + (c - dk))
                                         : (2 * kh * dk + h * dv + (c - 2 * dk));
            const float xv = qkv[pos * channels + gc];
            const float s0 = conv[gc * 3 + pos], s1 = conv[gc * 3 + pos + 1];
            const float s2 = pos == 0 ? conv[gc * 3 + 2] : qkv[gc];
            const float acc = conv_w[gc * 4] * s0 + conv_w[gc * 4 + 1] * s1 +
                              conv_w[gc * 4 + 2] * s2 + conv_w[gc * 4 + 3] * xv;
            mixed[c] = acc / (1.0f + exp(-acc));
            history[gc * 3] = s1;
            history[gc * 3 + 1] = s2;
            history[gc * 3 + 2] = xv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float ssq = 0.0f, ssk = 0.0f;
            for (uint j = 0; j < dk; j++) {
                ssq += mixed[j] * mixed[j];
                ssk += mixed[dk + j] * mixed[dk + j];
            }
            scalars[0] = rsqrt(ssq + 1e-6f) / sqrt(float(dk));
            scalars[1] = rsqrt(ssk + 1e-6f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < dk) {
            qn[tid] = mixed[tid] * scalars[0];
            kn[tid] = mixed[dk + tid] * scalars[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // recurrence scalars
        const float av = a_all[pos * vh + h] + dt_bias[h];
        const float sp = av > 20.0f ? av : log(1.0f + exp(av));
        const float decay = exp(sp * neg_exp_a[h]);
        const float beta = 1.0f / (1.0f + exp(-b_all[pos * vh + h]));
        for (uint j = 0; j < k_half; j++) {
            st[j] *= decay;
        }
        float kvp = 0.0f;
        for (uint j = 0; j < k_half; j++)
            kvp += st[j] * kn[koff + j];
        part[tid] = kvp;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float kv = part[vcol] + part[vcol + dv];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float d = (mixed[2 * dk + vcol] - kv) * beta;
        float outp = 0.0f;
        for (uint j = 0; j < k_half; j++) {
            st[j] += kn[koff + j] * d;
            state[first + j * dv] = st[j];
            outp += st[j] * qn[koff + j];
        }
        part[tid] = outp;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float ov = part[vcol] + part[vcol + dv];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        part[tid] = (tid < dv) ? ov * ov : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float ss = 0.0f;
            for (uint j = 0; j < dv; j++)
                ss += part[j];
            scalars[0] = rsqrt(ss / float(dv) + 1e-6f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < dv) {
            const float zv = z_all[(pos * vh + h) * dv + tid];
            const float silu_z = zv / (1.0f + exp(-zv));
            gated[(pos * vh + h) * dv + tid] = ov * scalars[0] * norm_w[tid] * silu_z;
        }
    }
}

// Stateful LM scan. One threadgroup owns each head, including its
// convolution history and delta state, for the entire block.
// p = [vh, dk, dv, kh, channels, tokens], with kh == vh and dk == dv == 128.
kernel void spec_gdn_prefill(device const float *qkv [[buffer(0)]],
                                device const float *a_all [[buffer(1)]],
                                device const float *b_all [[buffer(2)]],
                                device const float *z_all [[buffer(3)]],
                                device const float *conv_w [[buffer(4)]],
                                device const float *dt_bias [[buffer(5)]],
                                device const float *neg_exp_a [[buffer(6)]],
                                device const float *norm_w [[buffer(7)]],
                                device const float *s [[buffer(8)]],
                                device const float *conv [[buffer(9)]],
                                device float *gated [[buffer(10)]],
                                device float *s_out [[buffer(11)]],
                                device float *conv_out [[buffer(12)]],
                                constant uint *p [[buffer(13)]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint h [[threadgroup_position_in_grid]]) {
    // Match the FP32 block path's serial dot products and 256-thread
    // RMS reduction. The decode kernel instead splits each dot in half.
    const uint vh = p[0], dk = 128, dv = 128, kh = p[3], channels = p[4];
    const uint kh_h = h;
    threadgroup float mixed[384];
    threadgroup float qn[128];
    threadgroup float kn[128];
    threadgroup float scratch[8];
    threadgroup float scalars[2];
    float st[128];
    if (tid < dv) {
        for (uint j = 0; j < dk; ++j)
            st[j] = s[(h * dk + j) * dv + tid];
    }
    for (uint pos = 0; pos < p[5]; ++pos) {
        // depthwise conv1d step, 384 channels per head
        for (uint c = tid; c < 384; c += 256) {
            const uint gc = (c < dk) ? (kh_h * dk + c)
                          : (c < 2 * dk) ? (kh * dk + kh_h * dk + (c - dk))
                                         : (2 * kh * dk + h * dv + (c - 2 * dk));
            const float xv = qkv[pos * channels + gc];
            const float s0 = pos < 3 ? conv[gc * 3 + pos] : qkv[(pos - 3) * channels + gc];
            const float s1 = pos < 2 ? conv[gc * 3 + pos + 1] : qkv[(pos - 2) * channels + gc];
            const float s2 = pos == 0 ? conv[gc * 3 + 2] : qkv[(pos - 1) * channels + gc];
            const float acc = conv_w[gc * 4] * s0 + conv_w[gc * 4 + 1] * s1 +
                              conv_w[gc * 4 + 2] * s2 + conv_w[gc * 4 + 3] * xv;
            mixed[c] = acc / (1.0f + exp(-acc));
            if (pos + 1 == p[5]) {
                conv_out[gc * 3] = s1;
                conv_out[gc * 3 + 1] = s2;
                conv_out[gc * 3 + 2] = xv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float ssq = 0.0f, ssk = 0.0f;
            for (uint j = 0; j < dk; j++) {
                ssq += mixed[j] * mixed[j];
                ssk += mixed[dk + j] * mixed[dk + j];
            }
            scalars[0] = rsqrt(ssq + 1e-6f) / sqrt(float(dk));
            scalars[1] = rsqrt(ssk + 1e-6f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < dk) {
            qn[tid] = mixed[tid] * scalars[0];
            kn[tid] = mixed[dk + tid] * scalars[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // recurrence scalars
        const float av = a_all[pos * vh + h] + dt_bias[h];
        const float sp = av > 20.0f ? av : log(1.0f + exp(av));
        const float decay = exp(sp * neg_exp_a[h]);
        const float beta = 1.0f / (1.0f + exp(-b_all[pos * vh + h]));
        float ov = 0;
        if (tid < dv) {
            float kv = 0;
            for (uint j = 0; j < dk; ++j) {
                st[j] *= decay;
                kv += st[j] * kn[j];
            }
            const float delta = (mixed[2 * dk + tid] - kv) * beta;
            for (uint j = 0; j < dk; ++j) {
                st[j] += kn[j] * delta;
                ov += st[j] * qn[j];
            }
        }
        const float inv = rsqrt(row_sum(ov * ov, scratch, tid) / float(dv) + 1e-6f);
        if (tid < dv) {
            const uint i = (pos * vh + h) * dv + tid;
            const float zv = z_all[i];
            gated[i] = ov * inv * norm_w[tid] * (zv / (1.0f + exp(-zv)));
        }
    }
    if (tid < dv) {
        for (uint j = 0; j < dk; ++j)
            s_out[(h * dk + j) * dv + tid] = st[j];
    }
}

// Decode four channels per SIMD group. Keep the same 32-element blocks,
// lane assignment and four partial sums as q8_0_matvec_simd. Each block only
// guarantees 2-byte alignment, including the eight-byte vector loads.
kernel void q8_0_decode4(device const uchar *w [[buffer(0)]],
                         device const float4 *x [[buffer(1)]],
                         device float *y [[buffer(2)]],
                         constant uint *p [[buffer(3)]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint group [[threadgroup_position_in_grid]],
                         uint simd [[simdgroup_index_in_threadgroup]]) {
    const uint row = (group * 8 + simd) * 4, blocks = p[1] / 32;
    if (row >= p[0]) return;
    w += size_t(p[2]) * blocks * 34;
    float sum[4] = {};
    for (uint b = lane; b < blocks; b += 32) {
        float4 inputs[8];
        #pragma unroll
        for (uint j = 0; j < 8; ++j)
            inputs[j] = x[b * 8 + j];
        #pragma unroll
        for (uint r = 0; r < 4; ++r) {
            const device uchar *q = w + (size_t(min(row + r, p[0] - 1)) * blocks + b) * 34;
            const float scale = float(*(device const half *)q);
            const device packed_ushort4 *values = (device const packed_ushort4 *)(q + 2);
            float4 v = 0;
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                const ushort4 pair = ushort4(values[j]);
                v += inputs[2 * j] * float4(as_type<char4>(pair.xy));
                v += inputs[2 * j + 1] * float4(as_type<char4>(pair.zw));
            }
            sum[r] += scale * ((v.x + v.y) + (v.z + v.w));
        }
    }
    for (uint r = 0; r < 4; ++r) {
        const float score = simd_sum(sum[r]);
        if (lane == 0 && row + r < p[0]) y[row + r] = score;
    }
}

// Each 4 x 1,024 tile holds 128 scales followed by four pairs of uint4 planes.
// Each SIMD load is contiguous. Dot-product ordering matches q8_0_decode4.
template<uint N>
inline void accumulate_tile(device const uchar *w, uint tile, uint lane, uint offset,
                            thread const float4 (&inputs)[N][8], thread float (&sum)[N][4]) {
    const device uchar *codes = w + 2048 + tile * 160;
    const uint low = offset ? ((device const uint *)codes)[lane] : 0;
    const uint high = offset ? codes[128 + lane] : 0;
    const device uchar *data = offset ? w + offset + tile * 4096 : w + tile * 4352 + 256;
    float scales[4];
    #pragma unroll
    for (uint r = 0; r < 4; ++r) {
        const uint index = ((low >> (8 * r)) & 255) | (((high >> (2 * r)) & 3) << 8);
        const uint scale_slot = offset ? index : tile * 2176 + r * 32 + lane;
        scales[r] = float(((device const half *)w)[scale_slot]);
    }
    #pragma unroll
    for (uint r = 0; r < 4; ++r) {
        const device uint4 *values = (device const uint4 *)(data + r * 1024);
        float4 v[N] = {};
        #pragma unroll
        for (uint j = 0; j < 2; ++j) {
            const uint4 packed = values[j * 32 + lane];
            #pragma unroll
            for (uint i = 0; i < 4; ++i)
                for (uint n = 0; n < N; ++n)
                    v[n] += inputs[n][j * 4 + i] * float4(as_type<char4>(packed[i]));
        }
        for (uint n = 0; n < N; ++n)
            sum[n][r] += scales[r] * ((v[n].x + v[n].y) + (v[n].z + v[n].w));
    }
}

template<uint N>
inline void tiled_sum(device const uchar *w, device const float4 *x, uint row, uint blocks,
                      uint lane, uint offset, thread float (&sum)[N][4]) {
    for (uint b = lane; b < blocks; b += 32) {
        float4 inputs[N][8];
        #pragma unroll
        for (uint n = 0; n < N; ++n)
            for (uint j = 0; j < 8; ++j)
                inputs[n][j] = x[(n * blocks + b) * 8 + j];
        const uint tile = (row / 4) * (blocks / 32) + b / 32;
        accumulate_tile<N>(w, tile, lane, offset, inputs, sum);
    }
}

// Two projections with identical row ownership. Keep both reductions
// in registers through the activation, preserving the original sums.
kernel void q8_0_swiglu(device const uchar *gate, device const uchar *up,
                        device const float4 *x, device float *y, constant uint *p,
                        uint lane [[thread_index_in_simdgroup]],
                        uint group [[threadgroup_position_in_grid]],
                        uint simd [[simdgroup_index_in_threadgroup]]) {
    const uint row = (group * 8 + simd) * 4;
    float g[1][4] = {}, u[1][4] = {};
    // Gate and up consume the same 32 activations per lane. Stream both
    // weight tiles before advancing, preserving each projection's block order.
    for (uint b = lane; b < p[0]; b += 32) {
        float4 inputs[1][8];
        #pragma unroll
        for (uint j = 0; j < 8; ++j) inputs[0][j] = x[b * 8 + j];
        const uint tile = (row / 4) * (p[0] / 32) + b / 32;
        accumulate_tile<1>(gate, tile, lane, p[1], inputs, g);
        accumulate_tile<1>(up, tile, lane, p[2], inputs, u);
    }
    #pragma unroll
    for (uint r = 0; r < 4; ++r) {
        const float a = simd_sum(g[0][r]), b = simd_sum(u[0][r]);
        if (lane == 0) y[row + r] = a / (1 + exp(-a)) * b;
    }
}

template<uint N, bool ADD>
inline void tiled_dot(device const uchar *w, device const float4 *x, device float *y,
                      uint row, uint blocks, uint lane, uint stride, device const float *residual, uint offset) {
    float sum[N][4] = {};
    tiled_sum<N>(w, x, row, blocks, lane, offset, sum);
    for (uint r = 0; r < 4; ++r) {
        for (uint n = 0; n < N; ++n) {
            const float score = simd_sum(sum[n][r]);
            const uint i = n * stride + row + r;
            if (lane == 0) y[i] = ADD ? residual[i] + score : score;
        }
    }
}

kernel void q8_0_tiled(device const uchar *w [[buffer(0)]],
                         device const float4 *x [[buffer(1)]],
                         device float *y [[buffer(2)]],
                         constant uint *p [[buffer(3)]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint group [[threadgroup_position_in_grid]],
                         uint simd [[simdgroup_index_in_threadgroup]]) {
    const uint row = (group * 8 + simd) * 4, blocks = p[1] / 32;
    tiled_dot<1, false>(w, x, y, row, blocks, lane, p[0], y, p[2]);
}

kernel void q8_0_verify(device const uchar *w [[buffer(0)]],
                         device const float4 *x [[buffer(1)]],
                         device float *y [[buffer(2)]],
                         constant uint *p [[buffer(3)]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint group [[threadgroup_position_in_grid]],
                         uint simd [[simdgroup_index_in_threadgroup]]) {
    const uint row = (group * 8 + simd) * 4, blocks = p[1] / 32;
    // Both token rows reuse each unpacked weight, with the same reduction as decode.
    tiled_dot<2, false>(w, x, y, row, blocks, lane, p[0], y, p[2]);
}

kernel void q8_0_add(device const uchar *w [[buffer(0)]],
                         device const float4 *x [[buffer(1)]],
                         device float *y [[buffer(2)]],
                         device const float *residual [[buffer(3)]],
                         constant uint *p [[buffer(4)]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint group [[threadgroup_position_in_grid]],
                         uint simd [[simdgroup_index_in_threadgroup]]) {
    const uint row = (group * 8 + simd) * 4, blocks = p[1] / 32;
    tiled_dot<1, true>(w, x, y, row, blocks, lane, p[0], residual, p[2]);
}

kernel void q8_0_parallel(device const uchar *w [[buffer(0)]],
                         device const float4 *x [[buffer(1)]],
                         device float *y [[buffer(2)]],
                         device const uchar *other_w [[buffer(3)]],
                         device float *other_y [[buffer(4)]],
                         constant uint *p [[buffer(5)]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint group [[threadgroup_position_in_grid]],
                         uint simd [[simdgroup_index_in_threadgroup]]) {
    const uint row = (group * 8 + simd) * 4, blocks = p[1] / 32;
    const bool second = row >= p[0];
    tiled_dot<1, false>(second ? other_w : w, x, second ? other_y : y,
                        second ? row - p[0] : row, blocks, lane, 0, y, second ? p[3] : p[2]);
}

// SIMD-group cooperative Q8_0 matvec: 32 lanes split the 2048-wide
// dot, then a tree sum. One SIMD group per output row; blocks are
// distributed round-robin so all lanes finish together. Keeps the
// CPU Q8_0 scale-per-block order within each lane's partial.
kernel void q8_0_matvec_simd(device const uchar *w [[buffer(0)]],
                             device const float *x [[buffer(1)]],
                             device float *y [[buffer(2)]],
                             constant uint *p [[buffer(3)]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint simd [[simdgroup_index_in_threadgroup]],
                             uint sg [[threadgroup_position_in_grid]]) {
    const uint rows = p[0], cols = p[1];
    const uint r = sg * 8 + simd;
    if (r >= rows)
        return;
    const uint blocks = cols / 32;
    device const uchar *row = w + (size_t(p[2]) + r) * blocks * 34;
    float partial = 0.0f;
    for (uint b = lane; b < blocks; b += 32) {
        device const uchar *blk = row + b * 34;
        const float d = float(((device const half *)blk)[0]);
        const uint base = b * 32;
        device const uchar *v = blk + 2;
        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
        for (uint j = 0; j < 8; ++j) {
            const uint at = j * 4;
            p0 += float(q8_0_sbyte(v[at])) * x[base + at];
            p1 += float(q8_0_sbyte(v[at + 1])) * x[base + at + 1];
            p2 += float(q8_0_sbyte(v[at + 2])) * x[base + at + 2];
            p3 += float(q8_0_sbyte(v[at + 3])) * x[base + at + 3];
        }
        partial += d * ((p0 + p1) + (p2 + p3));
    }
    const float total = simd_sum(partial);
    if (lane == 0)
        y[r] = total;
}

inline void gdn_gate_dot(device const float4 *x, device const float4 *wa,
                         device const float4 *wb, device float *a, device float *b, uint t) {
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

// Submit the serial FP32 gate dots in the first group, so their dependent
// FMAs can run alongside the large, independent Q8 projections.
kernel void q8_0_gdn(device const uchar *w, device const float4 *x, device float *qkv,
                     device const uchar *wz, device float *z,
                     device const float4 *wa, device const float4 *wb,
                     device float *a, device float *b, constant uint *p,
                     uint lane [[thread_index_in_simdgroup]],
                     uint group [[threadgroup_position_in_grid]],
                     uint simd [[simdgroup_index_in_threadgroup]]) {
    if (group == 0) {
        if (simd != 0) return;
        if (p[3] == 0) {
            gdn_gate_dot(x, wa, wb, a, b, lane);
            return;
        }
        // The checkpoint BF16 bits are the high half of each FP32 weight.
        // Adjacent lanes read consecutive vectors instead of striding 8 KiB.
        const device ushort4 *pairs = (const device ushort4 *)wa;
        float sum = 0;
        #pragma unroll(4)
        for (uint j = 0; j < 512; ++j) {
            const float4 weight = as_type<float4>(uint4(pairs[j * 32 + lane]) << 16);
            const float4 values = x[j];
            for (uint i = 0; i < 4; ++i)
                sum = fma(values[i], weight[i], sum);
        }
        (lane < 16 ? a : b)[lane % 16] = sum;
        return;
    }
    const uint row = ((group - 1) * 8 + simd) * 4;
    const bool second = row >= p[0];
    tiled_dot<1, false>(second ? wz : w, x, second ? z : qkv,
                        second ? row - p[0] : row, 64, lane, 0, qkv, second ? p[2] : p[1]);
}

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
    gdn_gate_dot(x, wa, wb, a, b, t);
}

// Separate projections can feed SiLU directly without two row copies.
kernel void swiglu_split(device const float *gate [[buffer(0)]],
                         device const float *up [[buffer(1)]],
                         device float *y [[buffer(2)]],
                         constant uint *p [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i < p[0])
        y[i] = gate[i] / (1 + exp(-gate[i])) * up[i];
}
