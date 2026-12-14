//! Golden-token probe: one forward pass (position 0, given token),
//! dumping top logits + probe indices as JSON for comparison against
//! the official runtime's reference values.
//!
//! Usage: lm_golden --models <lm-dir> --token 248044 --out golden.json

use mmh3_ace::config::{read_json, LmTextConfig, LoopConfig};
use mmh3_ace::lm::{InjectionWeights, InitialStateTable, LoopBoundary};
use mmh3_ace::lm_cpu::LmCpu;
use std::path::PathBuf;

fn arg_value(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let models = PathBuf::from(arg_value(&args, "--models").expect("--models required"));
    let token: u64 = arg_value(&args, "--token")
        .and_then(|v| v.parse().ok())
        .unwrap_or(248044);
    let out = arg_value(&args, "--out").unwrap_or_else(|| "golden_rust.json".to_owned());

    let lm_cfg = LmTextConfig::parse(&read_json(&models.join("config.json")).unwrap()).unwrap();
    let loop_cfg = LoopConfig::parse(&read_json(&models.join("loop/config.json")).unwrap()).unwrap();
    let mut model = LmCpu::open(
        &models.join("model.safetensors"),
        lm_cfg,
        &loop_cfg,
        loop_cfg.depth,
    )
    .unwrap();
    let weights = InjectionWeights::load(&models.join("loop/weights.safetensors")).unwrap();
    let mut boundary = LoopBoundary::new(weights, Some(loop_cfg.ortho_eps));
    let table = InitialStateTable::new(2048, 24576, 42);

    let hidden = model.forward_hidden(0, token, &mut boundary, &table).unwrap();
    let logits = model.logits_for(&hidden).unwrap();

    if let Some(layers_out) = arg_value(&args, "--layers-out") {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(model.layer_outputs.len() as u32).to_le_bytes());
        for v in &model.layer_outputs {
            bytes.extend_from_slice(&(v.len() as u32).to_le_bytes());
            for x in v {
                bytes.extend_from_slice(&x.to_le_bytes());
            }
        }
        std::fs::write(&layers_out, bytes).unwrap();
        eprintln!("wrote {layers_out} ({} stages)", model.layer_outputs.len());
    }
    if let Some(boundary_out) = arg_value(&args, "--boundary-out") {
        let mut bytes = Vec::new();
        let stages: Vec<&Vec<f32>> = vec![
            boundary.last_write.as_ref().unwrap(),
            boundary.last_core_input.as_ref().unwrap(),
        ];
        bytes.extend_from_slice(&(stages.len() as u32).to_le_bytes());
        for v in stages {
            bytes.extend_from_slice(&(v.len() as u32).to_le_bytes());
            for x in v {
                bytes.extend_from_slice(&x.to_le_bytes());
            }
        }
        std::fs::write(&boundary_out, bytes).unwrap();
        eprintln!("wrote {boundary_out}");
        eprintln!(
            "scale[0..3]={:?} decay[0..3]={:?} write[0..3]={:?} proj[0..3]={:?}",
            &boundary.weights.scale[..3],
            &boundary.weights.decay[..3],
            &boundary.last_write.as_ref().unwrap()[..3],
            &boundary.weights.projection[..3]
        );
    }
    if let Some(debug_out) = arg_value(&args, "--debug-out") {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(model.debug_stages.len() as u32).to_le_bytes());
        for v in &model.debug_stages {
            bytes.extend_from_slice(&(v.len() as u32).to_le_bytes());
            for x in v {
                bytes.extend_from_slice(&x.to_le_bytes());
            }
        }
        std::fs::write(&debug_out, bytes).unwrap();
        eprintln!("wrote {debug_out} ({} debug stages)", model.debug_stages.len());
    }
    if let Some(logits_out) = arg_value(&args, "--logits-out") {
        let mut bytes = Vec::new();
        for x in &logits {
            bytes.extend_from_slice(&x.to_le_bytes());
        }
        std::fs::write(&logits_out, bytes).unwrap();
        eprintln!("wrote {logits_out}");
    }

    let mut indexed: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let top: Vec<String> = indexed
        .iter()
        .take(20)
        .map(|(i, v)| format!("{{\"id\":{i},\"logit\":{v:.6}}}"))
        .collect();
    let probes: Vec<String> = [0usize, 100, 248044, 248437, 280844]
        .iter()
        .map(|i| format!("{{\"id\":{i},\"logit\":{:.6}}}", logits[*i]))
        .collect();
    let mean = logits.iter().sum::<f32>() / logits.len() as f32;
    let var = logits.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / logits.len() as f32;
    let json = format!(
        "{{\"token\":{token},\"argmax\":{},\"mean\":{mean:.6},\"std\":{:.6},\"top20\":[{}],\"probes\":[{}]}}\n",
        indexed[0].0,
        var.sqrt(),
        top.join(","),
        probes.join(",")
    );
    std::fs::write(&out, json).unwrap();
    eprintln!("wrote {out}; argmax={}", indexed[0].0);
}
