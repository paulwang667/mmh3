//! Tests for the looped-LM boundary mathematics (P1.1/P1.2).
//! Weight-dependent checks skip when the package is absent.

use mmh3_ace::config::{LoopConfig, read_json};
use mmh3_ace::lm::{
    canonical_first, inject, logical_layout, stage_allows, InjectionWeights, InitialStateTable,
    LoopBoundary, Stage,
};
use std::path::{Path, PathBuf};

fn models_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("MMH3_ACE_MODELS") {
        return PathBuf::from(dir);
    }
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../ace-music/models")
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[test]
fn layout_expands_core_per_depth() {
    let cfg = LoopConfig {
        layout: [8, 8, 8],
        depth: 2,
        injection: "orthoinj".to_owned(),
        ortho_eps: 1e-6,
    };
    let d1 = logical_layout(&cfg, 1);
    let d2 = logical_layout(&cfg, 2);
    let d3 = logical_layout(&cfg, 3);
    assert_eq!(d1.len(), 24);
    assert_eq!(d2.len(), 32);
    assert_eq!(d3.len(), 40);
    assert_eq!(&d2[..8], &[0, 1, 2, 3, 4, 5, 6, 7]);
    assert_eq!(&d2[8..16], &[8, 9, 10, 11, 12, 13, 14, 15]);
    assert_eq!(&d2[16..24], &[8, 9, 10, 11, 12, 13, 14, 15]);
    assert_eq!(&d2[24..], &[16, 17, 18, 19, 20, 21, 22, 23]);

    let first = canonical_first(&d2, 24);
    assert_eq!(first[8], 8); // core loaded at first visit
    assert_eq!(first[20], 28); // coda remapped to logical slot
}

#[test]
fn injection_scale_and_decay_at_zero() {
    // dt_bias=0, log_a=0 -> scale=softplus(0)=ln2, decay=exp(-ln2)=1/2.
    let w = InjectionWeights::new(vec![1.0, 0.0, 0.0, 1.0], &[0.0, 0.0], &[0.0, 0.0]).unwrap();
    assert!((w.scale[0] - std::f32::consts::LN_2).abs() < 1e-6);
    assert!((w.decay[0] - 0.5).abs() < 1e-6);
    // Sign regression: softplus(-0.4043) = ln(1+e^-0.4043) = 0.5113 (not 0.9156).
    let w2 = InjectionWeights::new(vec![1.0], &[-0.4043], &[0.0]).unwrap();
    assert!((w2.scale[0] - 0.5113).abs() < 1e-4, "scale={}", w2.scale[0]);
    assert!((w2.decay[0] - (-0.5113f32).exp()).abs() < 1e-4);
}

#[test]
fn inject_additive_without_eps() {
    let state = [2.0, 4.0];
    let decay = [0.5, 0.25];
    let write = [1.0, 1.0];
    let out = inject(&state, &decay, &write, None);
    assert_eq!(out, vec![2.0, 2.0]); // [2*.5+1, 4*.25+1]
}

#[test]
fn inject_orthogonalises_against_write() {
    let state = [3.0, 1.0];
    let decay = [1.0, 1.0];
    let write = [1.0, 1.0];
    let out = inject(&state, &decay, &write, Some(1e-6));
    // retained = state - coeff*write with coeff=2; result- write must be orthogonal to write.
    let retained: Vec<f32> = out.iter().zip(&write).map(|(o, w)| o - w).collect();
    assert!(dot(&retained, &write).abs() < 1e-5, "retained={retained:?}");
}

#[test]
fn boundary_reuses_write_across_visits() {
    let weights = InjectionWeights::new(vec![1.0, 0.0, 0.0, 1.0], &[0.0, 0.0], &[0.0, 0.0]).unwrap();
    let mut boundary = LoopBoundary::new(weights, Some(1e-6));
    let prelude = [2.0, 0.0];
    let initial = [0.0, 0.0];
    let first = boundary.first_visit(&prelude, &initial);
    // write = [2*ln2, 0]; retained = 0 - orth => 0; input = write.
    assert!((first[0] - 2.0 * std::f32::consts::LN_2).abs() < 1e-6);
    assert!(first[1].abs() < 1e-6);
    let second = boundary.later_visit(&[1.0, 1.0]).unwrap();
    // retained = [0.5,0.5] decayed; orthogonalised vs write [1.386,0] -> [0,0.5]; +write.
    assert!((second[0] - 2.0 * std::f32::consts::LN_2).abs() < 1e-5);
    assert!((second[1] - 0.5).abs() < 1e-5);
    boundary.reset_token();
    assert!(boundary.later_visit(&[0.0, 0.0]).is_none());
}

#[test]
fn initial_state_rows_are_deterministic_and_scaled() {
    let table = InitialStateTable::new(2048, 24576, 42);
    let row_a = table.row(7);
    let row_b = table.row(7);
    assert_eq!(row_a, row_b);
    assert_ne!(row_a, table.row(8));
    let mean_sq: f32 = row_a.iter().map(|v| v * v).sum::<f32>() / 2048.0;
    // E[x^2] = 1/width after randn/sqrt(width) normalisation.
    assert!((mean_sq - 1.0 / 2048.0).abs() < 0.2 / 2048.0, "mean_sq={mean_sq}");
}

#[test]
fn stage_masks_follow_reference_rules() {
    let (first, last, text_limit) = (248077u64, 280844u64, 248044u64);
    assert!(stage_allows(Stage::Plan, 100, first, last, text_limit));
    assert!(!stage_allows(Stage::Plan, 250000, first, last, text_limit));
    assert!(stage_allows(Stage::Abc, 248043, first, last, text_limit));
    assert!(!stage_allows(Stage::Abc, 248044, first, last, text_limit));
    assert!(stage_allows(Stage::Music, 280844, first, last, text_limit));
    assert!(!stage_allows(Stage::Music, 100, first, last, text_limit));
}

#[test]
fn loads_real_loop_weights_when_present() {
    let path = models_dir().join("lm/loop/weights.safetensors");
    if !path.is_file() {
        return;
    }
    let w = InjectionWeights::load(&path).unwrap();
    assert_eq!(w.width, 2048);
    assert_eq!(w.projection.len(), 2048 * 2048);
    assert!(w.scale.iter().all(|v| v.is_finite() && *v > 0.0));
    assert!(w.decay.iter().all(|v| v.is_finite() && *v > 0.0 && *v < 1.0));
    let cfg_path = models_dir().join("lm/loop/config.json");
    if cfg_path.is_file() {
        let cfg = LoopConfig::parse(&read_json(&cfg_path).unwrap()).unwrap();
        assert_eq!(cfg.layout, [8, 8, 8]);
    }
}
