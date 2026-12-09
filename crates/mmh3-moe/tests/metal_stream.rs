//! Metal device parity test: the same decoder pipeline must produce identical
//! logits on `MetalDevice` and the `CpuDevice` reference.
//!
//! The model is the same tiny synthetic Qwen3-MoE as `tests/decoder.rs`:
//! 1 layer, hidden 4, one Q and one KV head of dim 4, two experts with top-1,
//! vocabulary of 8, all weights F16. The expert bytes travel through the Metal
//! loader (host mirror) while the attention and routing math run on the CPU,
//! so any divergence in staging, slot bookkeeping, or expert selection shows
//! up as a logit difference.

#![cfg(target_os = "macos")]

use mmh3_core::numeric::f32_to_f16;
use mmh3_moe::cache::LruCache;
use mmh3_moe::decoder::Decoder;
use mmh3_moe::device::{CpuDevice, Device};
use mmh3_moe::expert::ExpertId;
use mmh3_moe::gguf::{GgufFile, GgmlType};
use mmh3_moe::metal_device::MetalDevice;
use mmh3_moe::model::ModelConfig;
use mmh3_moe::stream::ExpertStream;
use mmh3_moe::weights::Weights;
use std::collections::HashMap;
use std::io::Write;

fn f16_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|&value| f32_to_f16(value).to_le_bytes())
        .collect()
}

fn build_weights() -> Weights {
    let mut map = HashMap::new();
    let mut put = |name: &str, values: Vec<f32>| {
        map.insert(name.to_owned(), values);
    };
    put("token_embd.weight", (0..8 * 4).map(|i| (i % 7) as f32 * 0.1).collect());
    put("output.weight", (0..8 * 4).map(|i| (i % 5) as f32 * 0.1 - 0.2).collect());
    put("output_norm.weight", vec![1.0; 4]);
    put("blk.0.attn_norm.weight", vec![1.0; 4]);
    put("blk.0.attn_q.weight", (0..4 * 4).map(|i| (i % 3) as f32 * 0.2 - 0.2).collect());
    put("blk.0.attn_k.weight", (0..4 * 4).map(|i| (i % 2) as f32 * 0.1).collect());
    put("blk.0.attn_v.weight", (0..4 * 4).map(|i| (i % 3) as f32 * 0.1).collect());
    put("blk.0.attn_q_norm.weight", vec![1.0; 4]);
    put("blk.0.attn_k_norm.weight", vec![1.0; 4]);
    put("blk.0.attn_output.weight", (0..4 * 4).map(|i| (i % 2) as f32 * 0.1 - 0.05).collect());
    put("blk.0.ffn_norm.weight", vec![1.0; 4]);
    put("blk.0.ffn_gate_inp.weight", vec![0.1, 0.2, 0.3, 0.4, -0.1, -0.2, -0.3, -0.4]);
    Weights::from_tensors(map)
}

fn build_gguf(path: &std::path::Path) {
    let mut header = Vec::new();
    header.extend_from_slice(b"GGUF");
    header.extend_from_slice(&3u32.to_le_bytes());
    let metadata: &[(&str, u32)] = &[
        ("qwen3.block_count", 1),
        ("qwen3.expert_count", 2),
        ("general.alignment", 32),
    ];
    header.extend_from_slice(&(3u64).to_le_bytes()); // tensor count
    header.extend_from_slice(&(metadata.len() as u64).to_le_bytes());
    for (name, value) in metadata {
        header.extend_from_slice(&(name.len() as u64).to_le_bytes());
        header.extend_from_slice(name.as_bytes());
        header.extend_from_slice(&4u32.to_le_bytes());
        header.extend_from_slice(&value.to_le_bytes());
    }
    let names: Vec<String> = ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"]
        .iter()
        .map(|suffix| format!("blk.0.{suffix}.weight"))
        .collect();

    let mut offset = 0u64;
    for name in &names {
        header.extend_from_slice(&(name.len() as u64).to_le_bytes());
        header.extend_from_slice(name.as_bytes());
        let shape = [4u64, 8, 2]; // F16: ne0=4, ne1=8, 2 experts => 4*8*2*2 = 128 bytes
        header.extend_from_slice(&(shape.len() as u32).to_le_bytes());
        for dimension in shape {
            header.extend_from_slice(&dimension.to_le_bytes());
        }
        header.extend_from_slice(&(GgmlType::F16 as u32).to_le_bytes());
        header.extend_from_slice(&offset.to_le_bytes());
        offset += (4 * 8 * 2 * 2) as u64;
    }
    while header.len() % 32 != 0 {
        header.push(0);
    }
    let mut file = std::fs::File::create(path).unwrap();
    file.write_all(&header).unwrap();
    for _matrix in 0..3 {
        for _expert in 0..2 {
            let values: Vec<f32> = (0..4 * 8).map(|i| (i % 3) as f32 * 0.1 - 0.1).collect();
            file.write_all(&f16_bytes(&values)).unwrap();
        }
    }
}

fn model_config() -> ModelConfig {
    ModelConfig {
        layers: 1,
        hidden: 4,
        intermediate: 4,
        expert_intermediate: 8,
        experts: 2,
        experts_per_token: 1,
        attention_heads: 1,
        key_value_heads: 1,
        head_dim: 4,
        vocabulary: 8,
        context: 16,
    }
}

/// Run the same two-position forward pass on a device and return the logits.
fn run_pipeline(file: &GgufFile, device: impl Device + 'static) -> Vec<Vec<f32>> {
    let slots = 2;
    let stream = ExpertStream::new(file, device, LruCache::new(slots), None).unwrap();
    let mut decoder = Decoder::new(model_config(), build_weights(), stream);
    let first = decoder.forward(1, 0).unwrap();
    let second = decoder.forward(2, 1).unwrap();
    vec![first, second]
}

#[test]
fn metal_and_cpu_devices_produce_identical_logits() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("tiny.gguf");
    build_gguf(&path);
    let file = GgufFile::open(&path).unwrap();

    let slot_bytes = 3 * 4 * 8 * 2;
    let cpu_logits = run_pipeline(&file, CpuDevice::new(2, slot_bytes));
    let metal_device = MetalDevice::new(2, slot_bytes).unwrap();
    let metal_logits = run_pipeline(&file, metal_device);

    assert_eq!(cpu_logits.len(), metal_logits.len());
    for (position, (cpu, metal)) in cpu_logits.iter().zip(metal_logits.iter()).enumerate() {
        assert_eq!(cpu.len(), metal.len(), "logit count differs at position {position}");
        for (index, (&cpu_value, &metal_value)) in cpu.iter().zip(metal.iter()).enumerate() {
            assert_eq!(
                cpu_value, metal_value,
                "logit {index} differs at position {position}: cpu={cpu_value} metal={metal_value}"
            );
        }
    }
}

#[test]
fn metal_device_stages_and_reports_the_uploaded_expert() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("tiny.gguf");
    build_gguf(&path);
    let file = GgufFile::open(&path).unwrap();

    let slot_bytes = 3 * 4 * 8 * 2;
    let mut stream = ExpertStream::new(
        &file,
        MetalDevice::new(2, slot_bytes).unwrap(),
        LruCache::new(2),
        None,
    )
    .unwrap();
    // Read a real expert from the checkpoint, then stage it through the Metal loader.
    let weights = stream.read_expert(ExpertId::new(0, 1)).unwrap();
    let generation = stream.device_mut().upload(0, &weights).unwrap();
    stream.device_mut().synchronize(0, generation).unwrap();

    let device = stream.device();
    assert!(device.ready(0, generation));
    let staged = device.weights(0).expect("slot 0 should hold the staged expert");
    assert_eq!(staged.id, weights.id);
    assert_eq!(staged.gate, weights.gate);
    assert_eq!(staged.up, weights.up);
    assert_eq!(staged.down, weights.down);
}