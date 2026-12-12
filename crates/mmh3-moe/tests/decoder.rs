//! End-to-end decoder test on a tiny synthetic Qwen3-MoE model.
//!
//! The model has hidden 4, one Q and one KV head of dim 4, two experts with top-1, and a
//! vocabulary of 8. All weights are F16 so the test needs no quantization fixtures. The fixture
//! is parameterized over the layer count: one layer covers the basic forward pass, two layers
//! cover the residual-lookahead pipeline and the honesty contract (prediction must never change
//! the output).

use mmh3_core::numeric::f32_to_f16;
use mmh3_moe::cache::LruCache;
use mmh3_moe::decoder::Decoder;
use mmh3_moe::device::CpuDevice;
use mmh3_moe::gguf::{GgufFile, GgmlType};
use mmh3_moe::model::ModelConfig;
use mmh3_moe::predict::RouterPredictor;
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

fn tiny_config(layers: usize) -> ModelConfig {
    ModelConfig {
        layers,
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

fn build_weights(layers: usize) -> Weights {
    let mut map = HashMap::new();
    let mut put = |name: &str, values: Vec<f32>| {
        map.insert(name.to_owned(), values);
    };
    // tiny model dimensions
    put("token_embd.weight", (0..8 * 4).map(|i| (i % 7) as f32 * 0.1).collect());
    put("output.weight", (0..8 * 4).map(|i| (i % 5) as f32 * 0.1 - 0.2).collect());
    put("output_norm.weight", vec![1.0; 4]);
    for layer in 0..layers {
        let prefix = format!("blk.{layer}");
        put(&format!("{prefix}.attn_norm.weight"), vec![1.0; 4]);
        put(&format!("{prefix}.attn_q.weight"), (0..4 * 4).map(|i| (i % 3) as f32 * 0.2 - 0.2).collect());
        put(&format!("{prefix}.attn_k.weight"), (0..4 * 4).map(|i| (i % 2) as f32 * 0.1).collect());
        put(&format!("{prefix}.attn_v.weight"), (0..4 * 4).map(|i| (i % 3) as f32 * 0.1).collect());
        put(&format!("{prefix}.attn_q_norm.weight"), vec![1.0; 4]);
        put(&format!("{prefix}.attn_k_norm.weight"), vec![1.0; 4]);
        put(&format!("{prefix}.attn_output.weight"), (0..4 * 4).map(|i| (i % 2) as f32 * 0.1 - 0.05).collect());
        put(&format!("{prefix}.ffn_norm.weight"), vec![1.0; 4]);
        put(&format!("{prefix}.ffn_gate_inp.weight"), vec![0.1, 0.2, 0.3, 0.4, -0.1, -0.2, -0.3, -0.4]);
    }
    Weights::from_tensors(map)
}

fn build_gguf(path: &std::path::Path, layers: usize) {
    let mut header = Vec::new();
    header.extend_from_slice(b"GGUF");
    header.extend_from_slice(&3u32.to_le_bytes());
    let metadata: &[(&str, u32)] = &[
        ("qwen3.block_count", layers as u32),
        ("qwen3.expert_count", 2),
        ("general.alignment", 32),
    ];
    let names: Vec<String> = (0..layers)
        .flat_map(|layer| {
            ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"]
                .iter()
                .map(move |suffix| format!("blk.{layer}.{suffix}.weight"))
        })
        .collect();
    header.extend_from_slice(&(names.len() as u64).to_le_bytes()); // tensor count
    header.extend_from_slice(&(metadata.len() as u64).to_le_bytes());
    for (name, value) in metadata {
        header.extend_from_slice(&(name.len() as u64).to_le_bytes());
        header.extend_from_slice(name.as_bytes());
        header.extend_from_slice(&4u32.to_le_bytes());
        header.extend_from_slice(&value.to_le_bytes());
    }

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
    // Expert tensors: F16 weights; all small values.
    for _layer in 0..layers {
        for _matrix in 0..3 {
            for _expert in 0..2 {
                let values: Vec<f32> = (0..4 * 8).map(|i| (i % 3) as f32 * 0.1 - 0.1).collect();
                file.write_all(&f16_bytes(&values)).unwrap();
            }
        }
    }
}

#[test]
fn a_full_forward_pass_produces_logits() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("tiny.gguf");
    build_gguf(&path, 1);
    let file = GgufFile::open(&path).unwrap();
    let device = CpuDevice::new(2, 3 * 4 * 8 * 2);
    let stream = ExpertStream::new(&file, device, LruCache::new(2), None).unwrap();

    let mut decoder = Decoder::new(tiny_config(1), build_weights(1), stream);
    let logits = decoder.forward(1, 0).unwrap();
    assert_eq!(logits.len(), 8);
    assert!(logits.iter().all(|value| value.is_finite()));
    // A second position exercises the KV cache.
    let logits2 = decoder.forward(2, 1).unwrap();
    assert_eq!(logits2.len(), 8);
    assert!(logits2.iter().all(|value| value.is_finite()));
}

/// Bit-identical comparison: the honesty contract is about exact output, not tolerance.
fn same_logits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

#[test]
fn prediction_prefetch_never_changes_the_output() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("tiny-2layer.gguf");
    build_gguf(&path, 2);

    // Run A: no predictor, purely synchronous expert reads.
    let file_a = GgufFile::open(&path).unwrap();
    let device_a = CpuDevice::new(4, 3 * 4 * 8 * 2);
    let stream_a = ExpertStream::new(&file_a, device_a, LruCache::new(4), None).unwrap();
    let mut decoder_a = Decoder::new(tiny_config(2), build_weights(2), stream_a);
    let logits_a1 = decoder_a.forward(1, 0).unwrap();
    let logits_a2 = decoder_a.forward(2, 1).unwrap();
    let stats_a = decoder_a.stream().stats.clone();

    // Run B: same checkpoint, residual lookahead enabled.
    let file_b = GgufFile::open(&path).unwrap();
    let device_b = CpuDevice::new(4, 3 * 4 * 8 * 2);
    let weights_b = build_weights(2);
    let predictor = RouterPredictor::from_weights(&weights_b, &tiny_config(2));
    let stream_b = ExpertStream::new(&file_b, device_b, LruCache::new(4), Some(predictor)).unwrap();
    let mut decoder_b = Decoder::new(tiny_config(2), weights_b, stream_b);
    let logits_b1 = decoder_b.forward(1, 0).unwrap();
    let logits_b2 = decoder_b.forward(2, 1).unwrap();
    let stats_b = decoder_b.stream().stats.clone();

    // The honesty contract: prediction hides latency, never changes the output.
    assert!(same_logits(&logits_a1, &logits_b1), "token 1 logits diverged with lookahead");
    assert!(same_logits(&logits_a2, &logits_b2), "token 2 logits diverged with lookahead");

    // The lookahead actually ran: one prediction per token (layer 0 -> layer 1), top-1,
    // and in this fixture the predictions were scored against the real routing.
    assert_eq!(stats_b.predicted, 2);
    assert!(stats_b.prediction_hits > 0 && stats_b.prediction_hits <= stats_b.predicted);

    // The baseline reads each first-seen expert synchronously; a repeat token hits the
    // LRU cache instead. Layer 0 is always read synchronously, but a predicted layer 1
    // expert arrives through the prefetch queue, so run B never reads more than run A.
    assert!(stats_a.synchronous_reads >= 2);
    assert!(stats_b.synchronous_reads <= stats_a.synchronous_reads);
    // Same experts, same bytes: the prefetch read exactly what the router needed.
    assert_eq!(stats_b.bytes_read, stats_a.bytes_read);
}
