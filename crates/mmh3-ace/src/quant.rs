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
