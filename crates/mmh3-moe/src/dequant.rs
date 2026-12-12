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

/// Values in one Q8_0 / IQ4_NL block.
pub const QK8_0: usize = 32;
pub const QK4_NL: usize = 32;
/// Bytes in one Q8_0 block: f16 scale + 32 signed bytes.
pub const Q8_0_BYTES: usize = 34;
/// Bytes in one IQ4_NL block: f16 scale + 16 packed nibbles.
pub const IQ4_NL_BYTES: usize = 18;

/// The 16 non-linear 4-bit values used by IQ4_NL (from ggml-common.h).
const KVALUES_IQ4NL: [f32; 16] = [
    -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0,
    1.0, 13.0, 25.0, 38.0, 53.0, 69.0, 89.0, 113.0,
];

/// Values in one K-quant super-block.
pub const QK_K: usize = 256;
/// Bytes in one Q4_K block: `2 * f16 + 12 scales + 128 quants`.
pub const Q4_K_BYTES: usize = 144;
/// Bytes in one Q5_K block: `2 f16 + 12 scales + 32 high-bit + 128 low-nibble`.
pub const Q5_K_BYTES: usize = 176;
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

/// Dequantize one Q5_K block into `256` f32 values. Layout per
/// llama.cpp `dequantize_row_q5_K`: f16 d/dmin, 12 packed scale/min bytes
/// (same `get_scale_min_k4` packing as Q4_K), `qh` high-bit bytes, then
/// `qs` low nibbles; value = nibble + 16 * high_bit.
pub fn q5_k_block(block: &[u8], mut out: &mut [f32]) {
    assert!(block.len() >= Q5_K_BYTES, "a Q5_K block is 176 bytes");
    assert!(out.len() >= QK_K, "a Q5_K block yields 256 values");
    let d = f16(&block[0..2]);
    let min = f16(&block[2..4]);
    let scales = &block[4..16];
    let qh = &block[16..48];
    let mut qs = &block[48..176];
    let mut is = 0;
    let (mut u1, mut u2) = (1u8, 2u8);
    for _ in (0..QK_K).step_by(64) {
        let (s1, m1) = get_scale_min_k4(is, scales);
        let (d1, m1) = (d * s1 as f32, min * m1 as f32);
        let (s2, m2) = get_scale_min_k4(is + 1, scales);
        let (d2, m2) = (d * s2 as f32, min * m2 as f32);
        for l in 0..32 {
            out[l] = d1 * ((qs[l] & 0xF) as f32 + if qh[l] & u1 != 0 { 16.0 } else { 0.0 }) - m1;
            out[32 + l] = d2 * ((qs[l] >> 4) as f32 + if qh[l] & u2 != 0 { 16.0 } else { 0.0 }) - m2;
        }
        qs = &qs[32..];
        is += 2;
        u1 <<= 2;
        u2 <<= 2;
        out = &mut out[64..];
    }
}

/// Dequantize one Q6_K block into `256` f32 values.
pub fn q6_k_block(block: &[u8], mut out: &mut [f32]) {
    assert!(block.len() >= Q6_K_BYTES, "a Q6_K block is 210 bytes");
    assert!(out.len() >= QK_K, "a Q6_K block yields 256 values");
    let d = f16(&block[208..210]);
    let mut ql = &block[..128];
    let mut qh = &block[128..192];
    let mut scales = &block[192..208];
    // Two 128-value halves per block; each consumes the next slice of
    // ql (64 bytes), qh (32) and scales (8) — mirroring llama.cpp.
    for _ in 0..2 {
        for l in 0..32 {
            let is = l / 16;
            let q1 = ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) as i8 - 32;
            let q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i8 - 32;
            let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i8 - 32;
            let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i8 - 32;
            out[l] = d * (scales[is] as i8) as f32 * q1 as f32;
            out[l + 32] = d * (scales[is + 2] as i8) as f32 * q2 as f32;
            out[l + 64] = d * (scales[is + 4] as i8) as f32 * q3 as f32;
            out[l + 96] = d * (scales[is + 6] as i8) as f32 * q4 as f32;
        }
        ql = &ql[64..];
        qh = &qh[32..];
        scales = &scales[8..];
        out = &mut out[128..];
    }
}

/// Dequantize one Q8_0 block (f16 scale + 32 signed bytes) into 32 f32 values.
pub fn q8_0_block(block: &[u8], out: &mut [f32]) {
    assert!(block.len() >= Q8_0_BYTES, "a Q8_0 block is 34 bytes");
    assert!(out.len() >= QK8_0, "a Q8_0 block yields 32 values");
    let d = f16(&block[..2]);
    for (value, &byte) in out[..QK8_0].iter_mut().zip(&block[2..34]) {
        *value = (byte as i8) as f32 * d;
    }
}

/// Dequantize one IQ4_NL block (f16 scale + 16 packed nibbles) into 32 f32 values.
/// Ported from llama.cpp's `dequantize_row_iq4_nl` (ggml-quants.c, MIT).
pub fn iq4_nl_block(block: &[u8], out: &mut [f32]) {
    assert!(block.len() >= IQ4_NL_BYTES, "an IQ4_NL block is 18 bytes");
    assert!(out.len() >= QK4_NL, "an IQ4_NL block yields 32 values");
    let d = f16(&block[..2]);
    for (j, byte) in block[2..18].iter().enumerate() {
        out[j] = d * KVALUES_IQ4NL[(byte & 0xF) as usize];
        out[j + 16] = d * KVALUES_IQ4NL[(byte >> 4) as usize];
    }
}

/// Dequantize a bfloat16 value (top 16 bits of an f32).
fn bf16(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Number of bytes one row of `count` values occupies in a quant format.
pub fn row_bytes(quant: Quant, count: usize) -> Option<usize> {
    match quant {
        Quant::Q4K => (count % QK_K == 0).then(|| count / QK_K * Q4_K_BYTES),
        Quant::Q5K => (count % QK_K == 0).then(|| count / QK_K * Q5_K_BYTES),
        Quant::Q6K => (count % QK_K == 0).then(|| count / QK_K * Q6_K_BYTES),
        Quant::Q8_0 => (count % QK8_0 == 0).then(|| count / QK8_0 * Q8_0_BYTES),
        Quant::IQ4Nl => (count % QK4_NL == 0).then(|| count / QK4_NL * IQ4_NL_BYTES),
        Quant::F16 | Quant::Bf16 => Some(count * 2),
        Quant::F32 => Some(count * 4),
    }
}

/// Quantization formats supported by the streaming engine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Quant {
    Q4K,
    Q5K,
    Q6K,
    Q8_0,
    IQ4Nl,
    F16,
    Bf16,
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
            Quant::Q5K => {
                for (block, target) in bytes[..needed]
                    .chunks_exact(Q5_K_BYTES)
                    .zip(out.chunks_exact_mut(QK_K))
                {
                    q5_k_block(block, target);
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
            Quant::Q8_0 => {
                for (block, target) in bytes[..needed]
                    .chunks_exact(Q8_0_BYTES)
                    .zip(out.chunks_exact_mut(QK8_0))
                {
                    q8_0_block(block, target);
                }
            }
            Quant::IQ4Nl => {
                for (block, target) in bytes[..needed]
                    .chunks_exact(IQ4_NL_BYTES)
                    .zip(out.chunks_exact_mut(QK4_NL))
                {
                    iq4_nl_block(block, target);
                }
            }
            Quant::F16 => {
                for (value, chunk) in out[..count].iter_mut().zip(bytes.chunks_exact(2)) {
                    *value = f16(chunk);
                }
            }
            Quant::Bf16 => {
                for (value, chunk) in out[..count].iter_mut().zip(bytes.chunks_exact(2)) {
                    *value = bf16(u16::from_le_bytes([chunk[0], chunk[1]]));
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

    /// Fused dequantize + dot product for one row: `Σ dequant(bytes)[i] * x[i]`,
    /// computed block by block without materializing the row (the lazy-quant
    /// matmul's hot loop — this saves a full write/read pass over the row).
    ///
    /// Accumulation uses four partial sums per block, reassociated relative
    /// to the sequential dequantize-then-dot order; differences are at f32
    /// rounding level. F16/Bf16/F32 fall back to dequantize+dot (they are
    /// materialized to F32 storage at load time, so this path is cold).
    pub fn dot_row(self, bytes: &[u8], x: &[f32]) -> Result<f32, String> {
        let count = x.len();
        let needed = row_bytes(self, count).ok_or("the row is not a whole number of blocks")?;
        if bytes.len() < needed {
            return Err(format!(
                "a {self:?} row of {count} values needs {needed} input bytes"
            ));
        }
        let bytes = &bytes[..needed];
        let mut total = 0.0f32;
        match self {
            Quant::Q8_0 => {
                for (block, xv) in bytes.chunks_exact(Q8_0_BYTES).zip(x.chunks_exact(QK8_0)) {
                    let d = f16(&block[..2]);
                    let mut p = [0.0f32; 4];
                    for i in 0..QK8_0 {
                        p[i & 3] += (block[2 + i] as i8) as f32 * xv[i];
                    }
                    total += d * ((p[0] + p[1]) + (p[2] + p[3]));
                }
            }
            Quant::IQ4Nl => {
                for (block, xv) in bytes.chunks_exact(IQ4_NL_BYTES).zip(x.chunks_exact(QK4_NL)) {
                    let d = f16(&block[..2]);
                    let mut lo = [0.0f32; 4];
                    let mut hi = [0.0f32; 4];
                    for j in 0..16 {
                        let byte = block[2 + j];
                        lo[j & 3] += KVALUES_IQ4NL[(byte & 0xF) as usize] * xv[j];
                        hi[j & 3] += KVALUES_IQ4NL[(byte >> 4) as usize] * xv[j + 16];
                    }
                    total += d * (((lo[0] + lo[1]) + (lo[2] + lo[3])) + ((hi[0] + hi[1]) + (hi[2] + hi[3])));
                }
            }
            Quant::Q4K => {
                for (block, xv) in bytes.chunks_exact(Q4_K_BYTES).zip(x.chunks_exact(QK_K)) {
                    let d = f16(&block[0..2]);
                    let min = f16(&block[2..4]);
                    let scales = &block[4..16];
                    let mut q = &block[16..];
                    let mut is = 0;
                    for group in 0..4 {
                        let (s1, m1) = get_scale_min_k4(is, scales);
                        let (d1, m1v) = (d * s1 as f32, min * m1 as f32);
                        let (s2, m2) = get_scale_min_k4(is + 1, scales);
                        let (d2, m2v) = (d * s2 as f32, min * m2 as f32);
                        let xg = &xv[group * 64..group * 64 + 64];
                        let mut p1 = [0.0f32; 4];
                        let mut p2 = [0.0f32; 4];
                        let (mut sx1, mut sx2) = (0.0f32, 0.0f32);
                        for i in 0..32 {
                            p1[i & 3] += (q[i] & 0xF) as f32 * xg[i];
                            sx1 += xg[i];
                            p2[i & 3] += (q[i] >> 4) as f32 * xg[32 + i];
                            sx2 += xg[32 + i];
                        }
                        total += d1 * ((p1[0] + p1[1]) + (p1[2] + p1[3])) - m1v * sx1
                            + d2 * ((p2[0] + p2[1]) + (p2[2] + p2[3])) - m2v * sx2;
                        q = &q[32..];
                        is += 2;
                    }
                }
            }
            Quant::Q5K => {
                for (block, xv) in bytes.chunks_exact(Q5_K_BYTES).zip(x.chunks_exact(QK_K)) {
                    let d = f16(&block[0..2]);
                    let min = f16(&block[2..4]);
                    let scales = &block[4..16];
                    let qh = &block[16..48];
                    let mut qs = &block[48..176];
                    let mut is = 0;
                    let (mut u1, mut u2) = (1u8, 2u8);
                    for group in 0..4 {
                        let (s1, m1) = get_scale_min_k4(is, scales);
                        let (d1, m1v) = (d * s1 as f32, min * m1 as f32);
                        let (s2, m2) = get_scale_min_k4(is + 1, scales);
                        let (d2, m2v) = (d * s2 as f32, min * m2 as f32);
                        let xg = &xv[group * 64..group * 64 + 64];
                        let mut p1 = [0.0f32; 4];
                        let mut p2 = [0.0f32; 4];
                        let (mut sx1, mut sx2) = (0.0f32, 0.0f32);
                        for l in 0..32 {
                            p1[l & 3] += ((qs[l] & 0xF) as f32 + if qh[l] & u1 != 0 { 16.0 } else { 0.0 }) * xg[l];
                            sx1 += xg[l];
                            p2[l & 3] += ((qs[l] >> 4) as f32 + if qh[l] & u2 != 0 { 16.0 } else { 0.0 }) * xg[32 + l];
                            sx2 += xg[32 + l];
                        }
                        total += d1 * ((p1[0] + p1[1]) + (p1[2] + p1[3])) - m1v * sx1
                            + d2 * ((p2[0] + p2[1]) + (p2[2] + p2[3])) - m2v * sx2;
                        qs = &qs[32..];
                        is += 2;
                        u1 <<= 2;
                        u2 <<= 2;
                    }
                }
            }
            Quant::Q6K => {
                for (block, xv) in bytes.chunks_exact(Q6_K_BYTES).zip(x.chunks_exact(QK_K)) {
                    let d = f16(&block[208..210]);
                    let ql = &block[..128];
                    let qh = &block[128..192];
                    let scales = &block[192..208];
                    let mut streams = [0.0f32; 4];
                    for half in 0..2 {
                        // Second half consumes the next ql/qh/scales slices.
                        let ql = &ql[half * 64..];
                        let qh = &qh[half * 32..];
                        let scales = &scales[half * 8..];
                        let xo = &xv[half * 128..half * 128 + 128];
                        for l in 0..32 {
                            let is = l / 16;
                            let q1 = ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) as i8 - 32;
                            let q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i8 - 32;
                            let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i8 - 32;
                            let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i8 - 32;
                            streams[0] += d * (scales[is] as i8) as f32 * q1 as f32 * xo[l];
                            streams[1] += d * (scales[is + 2] as i8) as f32 * q2 as f32 * xo[l + 32];
                            streams[2] += d * (scales[is + 4] as i8) as f32 * q3 as f32 * xo[l + 64];
                            streams[3] += d * (scales[is + 6] as i8) as f32 * q4 as f32 * xo[l + 96];
                        }
                    }
                    total += (streams[0] + streams[1]) + (streams[2] + streams[3]);
                }
            }
            Quant::F16 => {
                let mut p = [0.0f32; 4];
                for (i, chunk) in bytes.chunks_exact(2).enumerate() {
                    let v = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
                    p[i & 3] += v * x[i];
                }
                total = (p[0] + p[1]) + (p[2] + p[3]);
            }
            Quant::Bf16 => {
                // Fixed four-lane unroll (vs indexed p[i & 3]) so the
                // shift-convert + FMA loop vectorizes; a scalar indexed
                // version measured 33% slower than F32 materialization.
                let mut p = [0.0f32; 4];
                for (b4, x4) in bytes.chunks_exact(8).zip(x.chunks_exact(4)) {
                    p[0] += bf16(u16::from_le_bytes([b4[0], b4[1]])) * x4[0];
                    p[1] += bf16(u16::from_le_bytes([b4[2], b4[3]])) * x4[1];
                    p[2] += bf16(u16::from_le_bytes([b4[4], b4[5]])) * x4[2];
                    p[3] += bf16(u16::from_le_bytes([b4[6], b4[7]])) * x4[3];
                }
                total = (p[0] + p[1]) + (p[2] + p[3]);
                let done = bytes.len() / 8 * 4;
                for (j, chunk) in bytes[done * 2..].chunks_exact(2).enumerate() {
                    total += bf16(u16::from_le_bytes([chunk[0], chunk[1]])) * x[done + j];
                }
            }
            Quant::F32 => {
                let mut row = vec![0.0f32; count];
                self.dequantize_row(bytes, count, &mut row)?;
                let mut p = [0.0f32; 4];
                for (i, (a, b)) in row.iter().zip(x.iter()).enumerate() {
                    p[i & 3] += a * b;
                }
                total = (p[0] + p[1]) + (p[2] + p[3]);
            }
        }
        Ok(total)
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

    /// `dot_row` must agree with dequantize-then-dot to rounding level for
    /// every format, on deterministic patterned bytes.
    #[test]
    fn dot_row_matches_dequantize_then_dot() {
        let x: Vec<f32> = (0..256).map(|i| ((i * 37 % 17) as f32 - 8.0) * 0.13).collect();
        let check = |quant: Quant, bytes: &[u8]| {
            let mut row = vec![0.0f32; 256];
            quant.dequantize_row(bytes, 256, &mut row).unwrap();
            let sequential: f32 = row.iter().zip(&x).map(|(a, b)| a * b).sum();
            let fused = quant.dot_row(bytes, &x).unwrap();
            let scale = sequential.abs().max(1.0);
            assert!(
                (fused - sequential).abs() / scale < 1e-4,
                "{quant:?}: fused {fused} vs sequential {sequential}"
            );
        };
        let patterned = |len: usize, seed: u8| -> Vec<u8> {
            (0..len).map(|i| seed.wrapping_add((i * 31) as u8)).collect()
        };
        // Overwrite each block's scale field(s) with sane values (1.0 / 0.5)
        // so the patterned payload cannot produce inf/NaN scales.
        let one = 0x3C00u16.to_le_bytes();
        let half = 0x3800u16.to_le_bytes();
        let mut q8 = patterned(256 / 32 * Q8_0_BYTES, 7);
        for block in q8.chunks_exact_mut(Q8_0_BYTES) {
            block[0..2].copy_from_slice(&one);
        }
        check(Quant::Q8_0, &q8);
        let mut iq = patterned(256 / 32 * IQ4_NL_BYTES, 3);
        for block in iq.chunks_exact_mut(IQ4_NL_BYTES) {
            block[0..2].copy_from_slice(&one);
        }
        check(Quant::IQ4Nl, &iq);
        let mut q4 = patterned(Q4_K_BYTES, 11);
        q4[0..2].copy_from_slice(&one);
        q4[2..4].copy_from_slice(&half);
        check(Quant::Q4K, &q4);
        let mut q6 = patterned(Q6_K_BYTES, 5);
        q6[208..210].copy_from_slice(&one);
        check(Quant::Q6K, &q6);
        let mut q5 = patterned(Q5_K_BYTES, 9);
        q5[0..2].copy_from_slice(&one);
        q5[2..4].copy_from_slice(&half);
        check(Quant::Q5K, &q5);
        // F32 fallback (dequantize + partial-sum dot): sane finite values.
        let mut f32_bytes = Vec::with_capacity(256 * 4);
        for i in 0..256 {
            f32_bytes.extend_from_slice(&((i as f32) * 0.01 - 1.0).to_le_bytes());
        }
        check(Quant::F32, &f32_bytes);
        // F16/BF16 fused dots over exactly-representable small values.
        let mut f16_bytes = Vec::with_capacity(256 * 2);
        let mut bf16_bytes = Vec::with_capacity(256 * 2);
        for i in 0..256 {
            let v = (i % 13) as f32 - 6.0;
            f16_bytes.extend_from_slice(&mmh3_core::numeric::f32_to_f16(v).to_le_bytes());
            bf16_bytes.extend_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes());
        }
        check(Quant::F16, &f16_bytes);
        check(Quant::Bf16, &bf16_bytes);
    }

    #[test]
    fn row_bytes_tracks_block_sizes() {
        assert_eq!(row_bytes(Quant::Q4K, 256), Some(144));
        assert_eq!(row_bytes(Quant::Q6K, 256), Some(210));
        assert_eq!(row_bytes(Quant::Q4K, 128), None);
    }

    #[test]
    fn q8_0_decodes_known_values() {
        let mut block = vec![0u8; Q8_0_BYTES];
        block[..2].copy_from_slice(&0x3C00u16.to_le_bytes()); // scale = 1.0
        block[2..32].fill(5);
        block[32..34].fill(0xFB); // -5
        let mut out = [0f32; QK8_0];
        q8_0_block(&block, &mut out);
        assert_eq!(&out[..30], &[5.0; 30]);
        assert_eq!(&out[30..], &[-5.0, -5.0]);
    }

    #[test]
    fn iq4_nl_decodes_known_values() {
        let mut block = vec![0u8; IQ4_NL_BYTES];
        block[..2].copy_from_slice(&0x3C00u16.to_le_bytes()); // scale = 1.0
        block[2] = 0x70; // low nibble 0 -> -127, high nibble 7 -> -10
        let mut out = [0f32; QK4_NL];
        iq4_nl_block(&block, &mut out);
        assert_eq!(out[0], -127.0);
        assert_eq!(out[16], -10.0);
    }

    #[test]
    fn bf16_decodes_top_bits() {
        let bytes = 0x3F80u16.to_le_bytes(); // 1.0f32 in bf16
        let mut out = [0f32; 1];
        Quant::Bf16.dequantize_row(&bytes, 1, &mut out).unwrap();
        assert_eq!(out[0], 1.0);
    }

    /// Q5_K block from a real UD file (blk.40.attn_q block 0), checked
    /// against an independent port of llama.cpp `dequantize_row_q5_K`.
    #[test]
    fn q5k_real_block_matches_reference() {
        let hex = "8005521164598fd9bfb4e0f981447b0f9a6504ba30313a07340b3e36211607061b3b143c207602181f38351a313f311d78cfff7f09b10f14af33fc0df216617f7209dedbcf3e00af795df1099446d4b262d1f03ff3d74ebaff89ea7316d482f420030e657965ef7935bec72ae32790e66f2e973f35208ed970f0b9fd368dece00266d11cab2ee8ff5c0431c232a0b962f85469793e794b994b92675b767b7444ad7638f4787f50a84979680a3c774b87";
        let mut block = vec![0u8; hex.len() / 2];
        for (i, b) in block.iter_mut().enumerate() {
            *b = u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap();
        }
        let mut out = vec![0.0f32; 256];
        Quant::Q5K.dequantize_row(&block, 256, &mut out).unwrap();
        let expected_first8 = [-0.016745567321777344, 0.052742958068847656, 0.004403114318847656, 0.004403114318847656, -0.013724327087402344, 0.010445594787597656, 0.004403114318847656, 0.019509315490722656];
        for i in 0..8 {
            assert!((out[i] - expected_first8[i]).abs() < 1e-6, "index {i}: {} vs {}", out[i], expected_first8[i]);
        }
        let sum: f32 = out.iter().sum();
        assert!((sum - 0.3307647705078125).abs() < 1e-4, "sum {sum} vs 0.3307647705078125");
    }


/// Q6_K block from a real UD file (blk.16.ffn_down_exps block 0),
    /// checked against an independent port of llama.cpp
    /// `dequantize_row_q6_K` (both 128-value halves, signed int8 scales).
    #[test]
    fn q6k_real_block_matches_reference() {
        let hex = "09f598f66933562b016e766b47a3f4c3659530dfa29c3e4d4a5eb31368ed212031ad57b999d717106c1a11b4618b4eefce48302d98b4f7f9100bca4592bec10a98abf70fa093a38e3016252557f974296018fe22a6d45bf94585f43ff12f0f058c1ceac830e5423b3bf4a7bba27bf80e80f500fafffef7d5e2c4cba2c09e7f7faa94465a704a16e284f06926547199657a96c19566295d9926fd9e4f6a81badc98694e7f8057de289589bbe047d4a21bbb791aa6405a117daa7a54baa097854f78878aabb5b1ad66aa34625669a49e805881";
        let mut block = vec![0u8; hex.len() / 2];
        for (i, b) in block.iter_mut().enumerate() {
            *b = u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap();
        }
        let mut out = vec![0.0f32; 256];
        Quant::Q6K.dequantize_row(&block, 256, &mut out).unwrap();
        let expected_first8 = [-0.022144317626953125, 0.06643295288085938, -0.019683837890625, -0.01476287841796875, 0.056591033935546875, -0.007381439208984375, -0.01476287841796875, -0.027065277099609375];
        for i in 0..8 {
            assert!((out[i] - expected_first8[i]).abs() < 1e-6, "index {i}: {} vs {}", out[i], expected_first8[i]);
        }
        let expected_second_half = [-0.04232025146484375, -0.008816719055175781, 0.012343406677246094, 0.054663658142089844, -0.056427001953125, 0.03350353240966797, 0.005290031433105469, -0.03174018859863281];
        for i in 0..8 {
            assert!((out[128 + i] - expected_second_half[i]).abs() < 1e-6, "index {}: {} vs {}", 128 + i, out[128 + i], expected_second_half[i]);
        }
        let sum: f32 = out.iter().sum();
        assert!((sum - 0.09105825424194336).abs() < 1e-4, "sum {sum} vs 0.09105825424194336");
    }

}
