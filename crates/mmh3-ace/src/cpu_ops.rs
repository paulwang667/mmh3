//! Scalar CPU reference ops (correctness first; GPU kernels come later).

/// RMSNorm over the last dimension. HF Qwen3.5 checkpoints store the
/// *offset* form: the effective gain is `1 + weight` (verified against
/// the official runtime: max error 2.4e-7 on layer 0). Callers pass
/// raw stored weights.
pub fn rms_norm(input: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let n = input.len();
    debug_assert_eq!(n, weight.len());
    let mean_sq = input.iter().map(|v| v * v).sum::<f32>() / n as f32;
    let inv = 1.0 / (mean_sq + eps).sqrt();
    input
        .iter()
        .zip(weight)
        .map(|(x, w)| x * inv * (1.0 + w))
        .collect()
}

/// RMSNorm with the weight used directly (no +1 offset). This is the
/// `Qwen3_5RMSNormGated` convention for the linear-attention output
/// norm — distinct from `rms_norm` above (verified: silu gate + direct
/// weight matches the official runtime exactly).
pub fn rms_norm_direct(input: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let n = input.len();
    debug_assert_eq!(n, weight.len());
    let mean_sq = input.iter().map(|v| v * v).sum::<f32>() / n as f32;
    let inv = 1.0 / (mean_sq + eps).sqrt();
    input
        .iter()
        .zip(weight)
        .map(|(x, w)| x * inv * w)
        .collect()
}

pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Row-major matvec: `y[i] = sum_j w[i*cols+j] * x[j]`.
pub fn matvec(w: &[f32], x: &[f32]) -> Vec<f32> {
    let cols = x.len();
    debug_assert_eq!(w.len() % cols, 0);
    w.chunks_exact(cols)
        .map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum())
        .collect()
}

pub fn add_in_place(acc: &mut [f32], x: &[f32]) {
    debug_assert_eq!(acc.len(), x.len());
    for (a, b) in acc.iter_mut().zip(x) {
        *a += b;
    }
}

/// Rotary embedding over the first `rotary_dim` entries of each head
/// vector (partial rotary), rotate-half convention, theta given.
pub fn apply_rope_partial(
    vec: &mut [f32],
    position: usize,
    rotary_dim: usize,
    theta: f32,
) {
    debug_assert_eq!(vec.len() % 2, 0);
    let half = rotary_dim / 2;
    let freqs: Vec<f32> = (0..half)
        .map(|i| {
            let exponent = 2.0 * i as f32 / rotary_dim as f32;
            1.0 / theta.powf(exponent)
        })
        .collect();
    for i in 0..half {
        let angle = position as f32 * freqs[i];
        let (sin, cos) = angle.sin_cos();
        let x1 = vec[i];
        let x2 = vec[i + half];
        vec[i] = x1 * cos - x2 * sin;
        vec[i + half] = x2 * cos + x1 * sin;
    }
}

pub fn softmax_in_place(v: &mut [f32]) {
    let max = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for x in v.iter_mut() {
        *x = (*x - max).exp();
        sum += *x;
    }
    if sum > 0.0 {
        for x in v.iter_mut() {
            *x /= sum;
        }
    }
}
