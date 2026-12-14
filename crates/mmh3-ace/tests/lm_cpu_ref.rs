//! CPU-reference building blocks: ops sanity + real-weight loading.

use mmh3_ace::cpu_ops::{matvec, rms_norm, silu};
use mmh3_ace::lm_weights::LmWeights;
use std::path::{Path, PathBuf};

fn lm_path() -> PathBuf {
    if let Ok(dir) = std::env::var("MMH3_ACE_MODELS") {
        return PathBuf::from(dir).join("lm/model.safetensors");
    }
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../ace-music/models/lm/model.safetensors")
}

#[test]
fn rms_norm_scales_to_unit_rms_before_weight() {
    let x = vec![1.0, 2.0, 3.0, 4.0];
    // Stored offset-form weights: 0 -> effective gain 1 (identity RMSNorm).
    let w = vec![0.0; 4];
    let y = rms_norm(&x, &w, 1e-6);
    let mean_sq = y.iter().map(|v| v * v).sum::<f32>() / 4.0;
    assert!((mean_sq - 1.0).abs() < 1e-5);
    // Silu sanity: silu(0)=0, silu(1)~0.731
    assert!(silu(0.0).abs() < 1e-7);
    assert!((silu(1.0) - 0.731_058_6).abs() < 1e-6);
    // Matvec identity.
    let ident = vec![1.0, 0.0, 0.0, 1.0];
    assert_eq!(matvec(&ident, &[3.0, 4.0]), vec![3.0, 4.0]);
}

#[test]
fn loads_real_lm_weights_lazily() {
    let path = lm_path();
    if !path.is_file() {
        return;
    }
    let weights = LmWeights::open(&path).unwrap();
    assert_eq!(weights.tensor_count(), 320);
    assert!(weights.has("model.language_model.embed_tokens.weight"));
    assert!(weights.has("model.language_model.layers.0.linear_attn.in_proj_qkv.weight"));
    assert!(weights.has("model.language_model.layers.3.self_attn.q_proj.weight"));

    let row = weights.embed_row(248044, 2048).unwrap();
    assert_eq!(row.len(), 2048);
    assert!(row.iter().all(|v| v.is_finite()));
    let norm = weights.f32_tensor(LmWeights::FINAL_NORM).unwrap();
    assert_eq!(norm.len(), 2048);
    assert!(norm.iter().all(|v| v.is_finite()));

    let qkv = weights
        .f32_tensor("model.language_model.layers.0.linear_attn.in_proj_qkv.weight")
        .unwrap();
    assert_eq!(qkv.len(), 6144 * 2048);
}
