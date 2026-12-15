//! Metal linear layer vs CPU reference golden (macOS only).

#![cfg(target_os = "macos")]

use mmh3_ace::config::{read_json, LmTextConfig, LoopConfig};
use mmh3_ace::lm::{InjectionWeights, InitialStateTable, LoopBoundary};
use mmh3_ace::lm_cpu::LmCpu;
use mmh3_ace::lm_metal::{LmMetal, ResidentLinearLayer, ResidentLinearState};
use mmh3_ace::lm_weights::LmWeights;
use mmh3_metal::ops::Array;
use mmh3_metal::Device;
use std::path::{Path, PathBuf};

fn models_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("MMH3_ACE_MODELS") {
        return PathBuf::from(dir);
    }
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../ace-music/models")
}

fn cos(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    dot / (na * nb + 1e-12)
}

#[test]
fn metal_linear_layer_matches_cpu_golden() {
    let root = models_dir();
    let lm_path = root.join("lm/model.safetensors");
    if !lm_path.is_file() {
        return;
    }
    let cfg = LmTextConfig::parse(&read_json(&root.join("lm/config.json")).unwrap()).unwrap();
    let loop_cfg = LoopConfig::parse(&read_json(&root.join("lm/loop/config.json")).unwrap()).unwrap();
    let weights = LmWeights::open(&lm_path).unwrap();
    let input = weights.embed_row(248044, 2048).unwrap();

    // CPU golden (fresh model, layer 0, three steps on the same input).
    let mut cpu = LmCpu::open(&lm_path, cfg.clone(), &loop_cfg, 2).unwrap();
    let mut cpu_outs = Vec::new();
    let mut cpu_attn = None;
    for step in 0..3 {
        let out = cpu.layer_step(0, 0, &input, step).unwrap();
        if step == 0 {
            cpu_attn = Some(cpu.debug_stages[3].clone());
        }
        cpu_outs.push(out);
    }

    // Metal.
    let device = Device::shared().unwrap();
    let layer = ResidentLinearLayer::from_weights(&device, &weights, &cfg, 0).unwrap();
    let mut state = ResidentLinearState::zero(
        &device,
        cfg.linear_num_value_heads,
        cfg.linear_key_head_dim,
        cfg.linear_value_head_dim,
        cfg.linear_num_key_heads * cfg.linear_key_head_dim * 3,
    )
    .unwrap();
    let x = Array::from_f32(&device, 1, 2048, &input).unwrap();
    for (step, cpu_out) in cpu_outs.iter().enumerate() {
        let (attn_m, out_m) = layer.forward(&x, &mut state).unwrap();
        let out_host = out_m.to_f32().unwrap();
        let c = cos(&out_host, cpu_out);
        assert!(c > 0.9999, "step {step} layer out cos={c}");
        if step == 0 {
            let attn_host = attn_m.to_f32().unwrap();
            let ca = cos(&attn_host, cpu_attn.as_ref().unwrap());
            assert!(ca > 0.9999, "step 0 attn_out cos={ca}");
        }
    }
}

fn maxdiff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

#[test]
fn block_forward_matches_sequential_and_rollback() {
    let root = models_dir();
    let lm_path = root.join("lm/model.safetensors");
    if !lm_path.is_file() {
        return;
    }
    let cfg = LmTextConfig::parse(&read_json(&root.join("lm/config.json")).unwrap()).unwrap();
    let loop_cfg = LoopConfig::parse(&read_json(&root.join("lm/loop/config.json")).unwrap()).unwrap();
    let device = Device::shared().unwrap();
    let tokens = [248044u64, 100, 200, 300];

    // Sequential (Q8_0 single-token path).
    let mut seq = LmMetal::open(device.clone(), &lm_path, cfg.clone(), &loop_cfg, loop_cfg.depth).unwrap();
    seq.capture_layers = true;
    let mut seq_hiddens = Vec::new();
    let mut seq_taps: Vec<Vec<f32>> = Vec::new();
    for (pos, &tok) in tokens.iter().enumerate() {
        seq_hiddens.push(seq.forward_hidden(pos, tok).unwrap());
        for &tap in &[1usize, 6, 23, 26, 29] {
            seq_taps.push(seq.layer_outputs[tap + 1].clone());
        }
    }
    drop(seq);

    // Block (FP32 batched path).
    let mut blk = LmMetal::open(device.clone(), &lm_path, cfg.clone(), &loop_cfg, loop_cfg.depth).unwrap();
    let (hiddens, taps) = blk.forward_block(0, &tokens, &[1, 6, 23, 26, 29]).unwrap();
    for (i, (a, b)) in hiddens.iter().zip(&seq_hiddens).enumerate() {
        let c = cos(a, b);
        // FP32 block path vs Q8_0 sequential path: quantization drift
        // accumulates over tokens (measured cos~=0.9989 at pos 3).
        assert!(c > 0.998, "pos {i} block hidden cos={c}");
    }
    // Rollback: snapshot, run block, restore, run again -> identical.
    let snap = blk.snapshot().unwrap();
    let (h2, _) = blk.forward_block(4, &[400, 500], &[]).unwrap();
    blk.restore(snap);
    let (h3, _) = blk.forward_block(4, &[400, 500], &[]).unwrap();
    for (a, b) in h2.iter().zip(&h3) {
        assert_eq!(maxdiff(a, b), 0.0, "rollback not bitwise");
    }
    let _ = seq_taps;
}

#[test]
fn metal_full_stack_matches_cpu_golden() {
    let root = models_dir();
    let lm_path = root.join("lm/model.safetensors");
    if !lm_path.is_file() {
        return;
    }
    let cfg = LmTextConfig::parse(&read_json(&root.join("lm/config.json")).unwrap()).unwrap();
    let loop_cfg = LoopConfig::parse(&read_json(&root.join("lm/loop/config.json")).unwrap()).unwrap();
    let tokens = [248044u64, 100, 200];

    // CPU golden, session-persistent.
    let mut cpu = LmCpu::open(&lm_path, cfg.clone(), &loop_cfg, loop_cfg.depth).unwrap();
    let inj = InjectionWeights::load(&root.join("lm/loop/weights.safetensors")).unwrap();
    let mut cpu_boundary = LoopBoundary::new(inj.clone(), Some(loop_cfg.ortho_eps));
    let table = InitialStateTable::new(2048, 24576, 42);
    let mut cpu_hiddens = Vec::new();
    for (pos, &tok) in tokens.iter().enumerate() {
        cpu_hiddens.push(cpu.forward_hidden(pos, tok, &mut cpu_boundary, &table).unwrap());
    }

    // Metal.
    let device = Device::shared().unwrap();
    let mut metal = LmMetal::open(device, &lm_path, cfg.clone(), &loop_cfg, loop_cfg.depth).unwrap();
    for (pos, &tok) in tokens.iter().enumerate() {
        let h = metal.forward_hidden(pos, tok).unwrap();
        let c = cos(&h, &cpu_hiddens[pos]);
        // Q8_0 resident weights: 32-layer RTN error floor measured at
        // cos~=0.9993 (FP32 path holds >0.9999 per single-layer test).
        assert!(c > 0.999, "pos {pos} final hidden cos={c}");
    }
}
