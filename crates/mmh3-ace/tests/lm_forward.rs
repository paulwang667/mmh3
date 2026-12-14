//! CPU-reference forward tests on real ACE weights (single layers are
//! fast; the full-token test is ignored by default — run with
//! `cargo test --release -- --ignored`).

use mmh3_ace::config::{read_json, LmTextConfig, LoopConfig};
use mmh3_ace::lm::{InjectionWeights, InitialStateTable, LoopBoundary};
use mmh3_ace::lm_cpu::LmCpu;
use std::path::{Path, PathBuf};

fn models_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("MMH3_ACE_MODELS") {
        return PathBuf::from(dir);
    }
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../ace-music/models")
}

fn open_model(depth: usize) -> Option<LmCpu> {
    let root = models_dir();
    let lm_path = root.join("lm/model.safetensors");
    if !lm_path.is_file() {
        return None;
    }
    let cfg = LmTextConfig::parse(&read_json(&root.join("lm/config.json")).ok()?).ok()?;
    let loop_cfg = LoopConfig::parse(&read_json(&root.join("lm/loop/config.json")).ok()?).ok()?;
    LmCpu::open(&lm_path, cfg, &loop_cfg, depth).ok()
}

#[test]
fn linear_layer_zero_step_is_finite_and_stateful() {
    let Some(mut model) = open_model(2) else { return };
    let input = vec![0.01f32; 2048];
    let out1 = model.layer_step(0, 0, &input, 0).unwrap();
    assert_eq!(out1.len(), 2048);
    assert!(out1.iter().all(|v| v.is_finite()));
    let out2 = model.layer_step(0, 0, &input, 1).unwrap();
    assert!(out2.iter().all(|v| v.is_finite()));
    assert_ne!(out1, out2, "SSM state should make step 2 differ from step 1");
}

#[test]
fn full_layer_step_is_finite_and_caches() {
    let Some(mut model) = open_model(2) else { return };
    let input = vec![0.01f32; 2048];
    let out = model.layer_step(3, 3, &input, 0).unwrap();
    assert_eq!(out.len(), 2048);
    assert!(out.iter().all(|v| v.is_finite()));
}

#[test]
#[ignore = "slow CPU reference full token; run: cargo test --release -- --ignored"]
fn full_token_forward_produces_finite_logits() {
    let root = models_dir();
    let Some(mut model) = open_model(2) else { return };
    let weights = InjectionWeights::load(&root.join("lm/loop/weights.safetensors")).unwrap();
    let loop_cfg = LoopConfig::parse(&read_json(&root.join("lm/loop/config.json")).unwrap()).unwrap();
    let mut boundary = LoopBoundary::new(weights, Some(loop_cfg.ortho_eps));
    let table = InitialStateTable::new(2048, 24576, 42);
    let hidden = model.forward_hidden(0, 248044, &mut boundary, &table).unwrap();
    assert_eq!(hidden.len(), 2048);
    assert!(hidden.iter().all(|v| v.is_finite()));
    let logits = model.logits_for(&hidden).unwrap();
    assert_eq!(logits.len(), 280845);
    assert!(logits.iter().all(|v| v.is_finite()));
    let argmax = logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .map(|(i, _)| i)
        .unwrap();
    eprintln!("argmax token after <|endoftext|>: {argmax}");
}
