//! GGUF Q8_0 block quantization for resident Metal weights:
//! per 32 values, `[f16 scale][32 x i8]`, scale = amax/127,
//! values round-to-nearest clamped to [-127, 127]. Matches
//! mmh3-metal's `linear_q8_0` kernel layout (34 bytes per block).

use mmh3_core::numeric::{f16_to_f32, f32_to_f16};

pub const Q8_0_BLOCK: usize = 32;
pub const Q8_0_BYTES: usize = 34;

/// Encodes a row-major [rows][cols] FP32 matrix (cols % 32 == 0).
pub fn encode_q8_0(data: &[f32], rows: usize, cols: usize) -> Vec<u8> {
    assert_eq!(cols % Q8_0_BLOCK, 0, "Q8_0 width must be a multiple of 32");
    assert_eq!(data.len(), rows * cols, "Q8_0 data size mismatch");
    let mut out = Vec::with_capacity(rows * (cols / Q8_0_BLOCK) * Q8_0_BYTES);
    for row in data.chunks_exact(cols) {
        for block in row.chunks_exact(Q8_0_BLOCK) {
            let amax = block.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let scale = if amax > 0.0 { amax / 127.0 } else { 0.0 };
            out.extend_from_slice(&f32_to_f16(scale).to_le_bytes());
            if scale > 0.0 {
                for v in block {
                    let q = (v / scale).round().clamp(-127.0, 127.0) as i8;
                    out.push(q as u8);
                }
            } else {
                out.extend_from_slice(&[0u8; Q8_0_BLOCK]);
            }
        }
    }
    out
}

// Keep the FP32 scale for rounding. Only its stored copy is FP16.
#[inline]
fn bf16_block(src: &[u8]) -> ([u8; 2], [u8; 32]) {
    let values: [f32; 32] = std::array::from_fn(|i| {
        mmh3_core::numeric::bf16_to_f32(u16::from_le_bytes([src[i * 2], src[i * 2 + 1]]))
    });
    let max = values.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let scale = max / 127.0;
    let q = if scale > 0.0 {
        values.map(|v| (v / scale).round().clamp(-127.0, 127.0) as i8 as u8)
    } else {
        [0; 32]
    };
    (f32_to_f16(scale).to_le_bytes(), q)
}

/// Convert disjoint groups of rows (or individual blocks for linear Q8).
fn convert_groups(
    bytes: &[u8],
    group: usize,
    convert: impl Fn(&[u8], &mut [u8]) + Sync,
) -> Vec<u8> {
    let src = group * Q8_0_BLOCK * 2;
    let dst = group * Q8_0_BYTES;
    assert!(bytes.len().is_multiple_of(src));
    let groups = bytes.len() / src;
    let mut result = vec![0u8; groups * dst];
    let workers = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(4)
        .min(bytes.len().div_ceil(2 << 20));
    if workers <= 1 {
        convert(bytes, &mut result);
    } else {
        let count = groups.div_ceil(workers);
        std::thread::scope(|scope| {
            let convert = &convert;
            for (source, target) in bytes
                .chunks(count * src)
                .zip(result.chunks_mut(count * dst))
            {
                scope.spawn(move || convert(source, target));
            }
        });
    }
    result
}

/// Quantize into the GPU's 4 × 1024 layout directly. Each worker owns
/// complete groups of four rows, including both 16-byte weight planes.
#[cfg(target_os = "macos")]
pub(crate) fn encode_bf16_tiles(bytes: &[u8], cols: usize) -> Vec<u8> {
    assert!(cols > 0 && cols.is_multiple_of(1024));
    const TILE_BYTES: usize = 4 * 32 * Q8_0_BYTES;
    let blocks = cols / Q8_0_BLOCK;
    convert_groups(bytes, 4 * blocks, |src, dst| {
        for (rows, packed) in src
            .chunks_exact(8 * cols)
            .zip(dst.chunks_exact_mut(4 * blocks * Q8_0_BYTES))
        {
            for (r, row) in rows.chunks_exact(2 * cols).enumerate() {
                for (stripe, tile) in row
                    .chunks_exact(2048)
                    .zip(packed.chunks_exact_mut(TILE_BYTES))
                {
                    for (lane, block) in stripe.chunks_exact(64).enumerate() {
                        let (scale, q) = bf16_block(block);
                        let id = (r * 32 + lane) * 2;
                        tile[id..id + 2].copy_from_slice(&scale);
                        let lo = 256 + r * 1024 + lane * 16;
                        tile[lo..lo + 16].copy_from_slice(&q[..16]);
                        tile[lo + 512..lo + 528].copy_from_slice(&q[16..]);
                    }
                }
            }
        }
    })
}

pub(crate) fn encode_bf16_q8(bytes: &[u8]) -> Vec<u8> {
    convert_groups(bytes, 1, |src, dst| {
        for (block, out) in src.chunks_exact(64).zip(dst.chunks_exact_mut(Q8_0_BYTES)) {
            let (scale, q) = bf16_block(block);
            out[..2].copy_from_slice(&scale);
            out[2..].copy_from_slice(&q);
        }
    })
}

/// Reference decode (tests / CPU fallback).
pub fn decode_q8_0(bytes: &[u8], rows: usize, cols: usize) -> Vec<f32> {
    assert_eq!(bytes.len(), rows * (cols / Q8_0_BLOCK) * Q8_0_BYTES);
    let mut out = Vec::with_capacity(rows * cols);
    let mut pos = 0usize;
    for _ in 0..rows * (cols / Q8_0_BLOCK) {
        let scale = f16_to_f32(u16::from_le_bytes([bytes[pos], bytes[pos + 1]]));
        pos += 2;
        for _ in 0..Q8_0_BLOCK {
            out.push(bytes[pos] as i8 as f32 * scale);
            pos += 1;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mapped_q8_matches_fp32_staging() {
        let mut bytes = vec![0u8; 64];
        for i in 0..(65536 * 17) {
            bytes.extend_from_slice(&((i * 257) as u16).to_le_bytes());
        }
        let floats: Vec<_> = bytes
            .chunks_exact(2)
            .map(|p| mmh3_core::numeric::bf16_to_f32(u16::from_le_bytes([p[0], p[1]])))
            .collect();
        assert_eq!(
            encode_bf16_q8(&bytes),
            encode_q8_0(&floats, floats.len() / 32, 32)
        );
    }

    #[test]
    fn roundtrip_error_is_small() {
        let data: Vec<f32> = (0..64 * 32)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 13.0)
            .collect();
        let enc = encode_q8_0(&data, 64, 32);
        assert_eq!(enc.len(), 64 * Q8_0_BYTES);
        let dec = decode_q8_0(&enc, 64, 32);
        let err: f32 = data
            .iter()
            .zip(&dec)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            .sqrt()
            / data.iter().map(|a| a * a).sum::<f32>().sqrt();
        assert!(err < 0.01, "rel err {err}");
    }
}
