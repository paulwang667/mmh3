//! Reference dequantization for the GGML K-quant blocks used by Qwen3-MoE GGUF checkpoints.
//!
//! These are line-for-line translations of llama.cpp's `ggml-quants.c` reference routines
//! (`dequantize_row_q4_K`, `dequantize_row_q6_K`, `get_scale_min_k4`). They are used to stage an
//! expert's weights on the device; the grouped GEMM itself consumes the quantized bytes where a
//! backend provides a fused kernel.
//!
//! A super-block holds `QK_K = 256` values. Q4_K stores it in 144 bytes (4.5 bits per value),
//! Q6_K in 210 bytes (6.5625 bits per value).

use mmh3_core::numeric::f16_to_f32;

/// Values in one K-quant super-block.
pub const QK_K: usize = 256;
/// Bytes in one Q4_K block: `2 * f16 + 12 scales + 128 quants`.
pub const Q4_K_BYTES: usize = 144;
/// Bytes in one Q6_K block: `128 low + 64 high + 16 scales + 2 f16`.
pub const Q6_K_BYTES: usize = 210;

/// Read a little-endian `f16` from `bytes`.
fn f16(bytes: &[u8]) -> f32 {
    let bits = u16::from_le_bytes([bytes[0], bytes[1]]);
    f16_to_f32(bits)
}

/// The 6-bit scale and min for group `j` of a Q4_K block, as llama.cpp stores them.
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Dequantize one Q4_K block into `256` f32 values.
pub fn q4_k_block(block: &[u8], mut out: &mut [f32]) {
    assert!(block.len() >= Q4_K_BYTES, "a Q4_K block is 144 bytes");
    assert!(out.len() >= QK_K, "a Q4_K block yields 256 values");
    let d = f16(&block[0..2]);
    let min = f16(&block[2..4]);
    let scales = &block[4..16];
    let mut q = &block[16..];
    let mut is = 0;
    for _ in (0..QK_K).step_by(64) {
        let (s1, m1) = get_scale_min_k4(is, scales);
        let (d1, m1) = (d * s1 as f32, min * m1 as f32);
        let (s2, m2) = get_scale_min_k4(is + 1, scales);
        let (d2, m2) = (d * s2 as f32, min * m2 as f32);
        for (value, byte) in out[..32].iter_mut().zip(&q[..32]) {
            *value = d1 * (byte & 0xF) as f32 - m1;
        }
        for (value, byte) in out[32..64].iter_mut().zip(&q[..32]) {
            *value = d2 * (byte >> 4) as f32 - m2;
        }
        q = &q[32..];
        is += 2;
        out = &mut out[64..];
    }
}

/// Dequantize one Q6_K block into `256` f32 values.
pub fn q6_k_block(block: &[u8], mut out: &mut [f32]) {
    assert!(block.len() >= Q6_K_BYTES, "a Q6_K block is 210 bytes");
    assert!(out.len() >= QK_K, "a Q6_K block yields 256 values");
    let d = f16(&block[208..210]);
    let ql = &block[..128];
    let qh = &block[128..192];
    let scales = &block[192..208];
    for _n in (0..QK_K).step_by(128) {
        for l in 0..32 {
            let is = l / 16;
            let q1 = ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) as i8 - 32;
            let q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i8 - 32;
            let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i8 - 32;
            let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i8 - 32;
            out[l] = d * scales[is] as f32 * q1 as f32;
            out[l + 32] = d * scales[is + 2] as f32 * q2 as f32;
            out[l + 64] = d * scales[is + 4] as f32 * q3 as f32;
            out[l + 96] = d * scales[is + 6] as f32 * q4 as f32;
        }
        out = &mut out[128..];
    }
}

/// Number of bytes one row of `count` values occupies in a quant format.
pub fn row_bytes(quant: Quant, count: usize) -> Option<usize> {
    match quant {
        Quant::Q4K => (count % QK_K == 0).then(|| count / QK_K * Q4_K_BYTES),
        Quant::Q6K => (count % QK_K == 0).then(|| count / QK_K * Q6_K_BYTES),
        Quant::F16 => Some(count * 2),
        Quant::F32 => Some(count * 4),
    }
}

/// Quantization formats supported by the streaming engine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Quant {
    Q4K,
    Q6K,
    F16,
    F32,
}

impl Quant {
    /// Dequantize one row of `count` values.
    pub fn dequantize_row(self, bytes: &[u8], count: usize, out: &mut [f32]) -> Result<(), String> {
        let needed = row_bytes(self, count).ok_or("the row is not a whole number of blocks")?;
        if bytes.len() < needed || out.len() < count {
            return Err(format!(
                "a {self:?} row of {count} values needs {needed} input and {count} output bytes"
            ));
        }
        match self {
            Quant::Q4K => {
                for (block, target) in bytes[..needed]
                    .chunks_exact(Q4_K_BYTES)
                    .zip(out.chunks_exact_mut(QK_K))
                {
                    q4_k_block(block, target);
                }
            }
            Quant::Q6K => {
                for (block, target) in bytes[..needed]
                    .chunks_exact(Q6_K_BYTES)
                    .zip(out.chunks_exact_mut(QK_K))
                {
                    q6_k_block(block, target);
                }
            }
            Quant::F16 => {
                for (value, chunk) in out[..count].iter_mut().zip(bytes.chunks_exact(2)) {
                    *value = f16(chunk);
                }
            }
            Quant::F32 => {
                for (value, chunk) in out[..count].iter_mut().zip(bytes.chunks_exact(4)) {
                    *value = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q4_k_zero_block_dequantizes_to_zero() {
        let block = vec![0u8; Q4_K_BYTES];
        let mut out = [1.0f32; QK_K];
        q4_k_block(&block, &mut out);
        assert!(out.iter().all(|value| *value == 0.0));
    }

    #[test]
    fn q6_k_zero_block_dequantizes_to_zero() {
        let block = vec![0u8; Q6_K_BYTES];
        let mut out = [1.0f32; QK_K];
        q6_k_block(&block, &mut out);
        // A zero Q6_K block has ql = 0, qh = 0, sc = 0, d = 0: q = -32, scale = 0, d = 0.
        assert!(out.iter().all(|value| *value == 0.0));
    }

    #[test]
    fn q4_k_decodes_the_low_and_high_nibbles() {
        let mut block = vec![0u8; Q4_K_BYTES];
        // d = 1.0 in f16, dmin = 0. Sub-block scales 0 and 1 are 4; get_scale_min_k4(0)
        // reads scales[0] and scales[4], get_scale_min_k4(1) reads scales[1] and scales[5].
        block[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
        block[4] = 4;
        block[5] = 4;
        // First 16 values in the first 32-byte group are 1..=15 in the low nibble.
        for (index, byte) in block[16..32].iter_mut().enumerate() {
            *byte = (index + 1) as u8;
        }
        let mut out = [0f32; QK_K];
        q4_k_block(&block, &mut out);
        for index in 0..16 {
            let quantized = (index + 1) as u8 & 0xF;
            assert_eq!(out[index], 4.0 * quantized as f32, "value {index}");
        }
    }

    #[test]
    fn q6_k_decodes_known_values() {
        let mut block = vec![0u8; Q6_K_BYTES];
        // d = 1.0; scales = 2 for the first group of 16, others 1; q = 33 (0x21 + high bits 0).
        block[208..210].copy_from_slice(&0x3C00u16.to_le_bytes());
        block[192] = 2;
        for scale in &mut block[193..208] {
            *scale = 1;
        }
        block[0] = 0x21; // low nibble 1, high bits from qh[0] = 0 -> q = 1 - 32 = -31
        let mut out = [0f32; QK_K];
        q6_k_block(&block, &mut out);
        assert_eq!(out[0], 2.0 * -31.0);
    }

    #[test]
    fn row_bytes_tracks_block_sizes() {
        assert_eq!(row_bytes(Quant::Q4K, 256), Some(144));
        assert_eq!(row_bytes(Quant::Q6K, 256), Some(210));
        assert_eq!(row_bytes(Quant::Q4K, 128), None);
    }
}
