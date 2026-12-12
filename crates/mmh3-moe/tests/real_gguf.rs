//! Parse a real Qwen3-MoE GGUF checkpoint when one is available locally.
//!
//! These tests are ignored by default because they need multi-gigabyte model files. Run them with
//! `cargo test -p mmh3-moe --test real_gguf -- --ignored` after downloading a checkpoint into
//! `models/moe/`.

use mmh3_moe::gguf::{GgufFile, GgufSet};
use mmh3_moe::model::Qwen4Config;
use mmh3_moe::weights::Weights;

fn file(name: &str, minimum_bytes: u64) -> Option<std::path::PathBuf> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/moe")
        .join(name);
    std::fs::metadata(&path)
        .ok()
        .filter(|metadata| metadata.len() >= minimum_bytes)
        .map(|_| path)
}

#[test]
#[ignore = "requires a downloaded GGUF checkpoint"]
fn parses_qwen3_30b_a3b_q4_k_m() {
    let path = file("Qwen3-30B-A3B-Q4_K_M.gguf", 18_000_000_000).expect("model not downloaded");
    let gguf = GgufFile::open(&path).expect("open the checkpoint");
    assert_eq!(gguf.number("qwen3moe.block_count"), Some(48));
    assert_eq!(gguf.number("qwen3moe.expert_count"), Some(128));
    assert_eq!(gguf.number("qwen3moe.expert_used_count"), Some(8));
    let experts: Vec<_> = gguf.tensors.values().filter(|tensor| tensor.experts() > 1).collect();
    assert_eq!(experts.len(), 48 * 3); // gate, up, down for every layer
    for tensor in &experts {
        assert_eq!(tensor.experts(), 128);
        let per_expert = tensor.expert_bytes(0).expect("one expert fits");
        assert!(per_expert.len() > 0);
    }
}

#[test]
#[ignore = "requires a downloaded GGUF checkpoint"]
fn parses_qwen4_35b_a3b_split() {
    let first = file("Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf", 10_000_000).expect("model not downloaded");
    let set = GgufSet::open_split(&first).expect("open the split checkpoint");
    assert_eq!(set.number("split.count"), Some(3));
    assert_eq!(set.number("qwen4exp.block_count"), Some(40));
    assert_eq!(set.tensors.len(), 882);
    let experts: Vec<_> = set.tensors.values().filter(|t| t.experts() > 1).collect();
    assert_eq!(experts.len(), 40 * 3);
    for tensor in &experts {
        assert_eq!(tensor.experts(), 256);
    }
    // Check key tensors land in the expected shards with the expected types.
    let ple = set.tensor("per_layer_token_embd.weight").expect("PLE table");
    assert_eq!(ple.shard, 1);
    assert_eq!(ple.shape, vec![128, 160_003_584]);
    assert_eq!(ple.dtype as u32, 20); // IQ4_NL
    let head = set.tensor("output.weight").expect("output head");
    assert_eq!(head.shard, 2);
    assert_eq!(head.dtype as u32, 8); // Q8_0
    // A tiny tensor read from shard 3 to verify per-shard file routing.
    let norm = set.tensor("blk.3.attn_q_norm.weight").expect("a norm tensor");
    let bytes = set.read_tensor(norm).expect("read the norm");
    assert_eq!(bytes.len(), 256 * 4);

    // Parse the model hyperparameters from the same metadata.
    let cfg = Qwen4Config::from_gguf(&set).expect("parse qwen4exp config");
    assert_eq!(cfg.layers, 40);
    assert_eq!(cfg.hidden, 2048);
    assert_eq!(cfg.attention_heads, 16);
    assert_eq!(cfg.key_value_heads, 2);
    assert_eq!(cfg.head_dim, 256);
    assert_eq!(cfg.rope_dim, 64);
    assert_eq!(cfg.rope_sections, vec![11, 11, 10, 0]);
    assert_eq!(cfg.experts, 256);
    assert_eq!(cfg.experts_per_token, 8);
    assert_eq!(cfg.expert_intermediate, 512);
    assert_eq!(cfg.hc_streams, 4);
    assert_eq!(cfg.hc_low_rank, 256);
    assert_eq!(cfg.recurrent.iter().filter(|&&x| x).count(), 30);
    assert_eq!(cfg.compress_ratios.iter().filter(|&&x| x == 4).count(), 10);
    assert_eq!(cfg.ple_layers, vec![1]);
    assert_eq!(cfg.ple_multipliers.len(), 3);
    assert_eq!(cfg.ple_heads(), 16);
    assert_eq!(cfg.ple_head_vocab_sizes.len(), 16);
    assert_eq!(cfg.ple_vocab_rows(), 160_003_086);

    // Load every non-expert tensor except the 11.5 GiB PLE table and verify dequantisation.
    let weights = Weights::load_split(&set, 600 * 1024 * 1024).expect("dequantize non-expert tensors");
    assert!(weights.has("token_embd.weight"));
    assert!(weights.has("output.weight"));
    assert!(!weights.has("per_layer_token_embd.weight")); // streamed by row
    assert!(weights.len() > 100);
}

#[test]
#[ignore = "requires a downloaded GGUF checkpoint"]
fn parses_qwen35_2b_moe() {
    let path = file("Qwen35-2B-MoE-A1.3B-Q4_K_M.gguf", 1_000_000_000).expect("model not downloaded");
    let gguf = GgufFile::open(&path).expect("open the checkpoint");
    assert_eq!(gguf.number("qwen35moe.block_count"), Some(24));
    assert_eq!(gguf.number("qwen35moe.expert_count"), Some(32));
    let experts: Vec<_> = gguf.tensors.values().filter(|tensor| tensor.experts() > 1).collect();
    assert_eq!(experts.len(), 24 * 3);
}

#[test]
#[ignore = "requires a downloaded GGUF checkpoint"]
fn qwen4_text_backbone_one_token() {
    let first = file("Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf", 10_000_000).expect("model not downloaded");
    let set = GgufSet::open_split(&first).expect("open the split checkpoint");
    let model = mmh3_moe::qwen4_model::Qwen4Model::from_gguf(&set).expect("load the Qwen4 model");
    let mut dummy = |_layer: usize, _x: &[f32], tokens: usize, _ids: &[usize], _weights: &[f32]| {
        Ok(vec![0.0f32; tokens * 2048])
    };

    // SSM states for each layer (zero-shaped for non-SSM layers is fine; they are unused).
    let mut ssm_states: Vec<mmh3_moe::qwen4::SsmState> = model.layers.iter().map(|layer| {
        layer.ssm.as_ref().map(|s| s.zero_state()).unwrap_or_else(|| mmh3_moe::qwen4::SsmState::zero(1, 1, 1))
    }).collect();
    let mut ssm_conv_states: Vec<Vec<f32>> = model.layers.iter().map(|l| {
        l.ssm.as_ref().map(|s| s.zero_conv_state()).unwrap_or_default()
    }).collect();
    let mut kv = mmh3_moe::qwen4_attn::KvState::new();
    let mut ple_conv = vec![0.0f32; 8192 * 9];
    let mut ple_ids = vec![model.cfg.ple_eos_token as f32; 2];

    let logits = model.forward(&[1], 0, &mut dummy, &mut ssm_states, &mut ssm_conv_states, &mut kv, &mut ple_conv, &mut ple_ids)
        .expect("one-token forward");
    assert_eq!(logits.len(), model.cfg.vocabulary);
    assert!(logits.iter().all(|v| v.is_finite()));
}

#[test]
#[ignore = "requires a downloaded GGUF checkpoint"]
fn qwen4_streamed_experts_evaluate() {
    let first = file("Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf", 10_000_000).expect("model not downloaded");
    let set = GgufSet::open_split(&first).expect("open the split checkpoint");
    let cfg = Qwen4Config::from_gguf(&set).expect("parse config");

    // One 144 MiB expert slot (Q4_K: 3 * 2048 * 512 * 144/256 = ~1.1 MiB per expert).
    let device = mmh3_moe::device::CpuDevice::new(8, 4 * 1024 * 1024);
    let cache = mmh3_moe::cache::LruCache::new(64);
    let stream = mmh3_moe::stream::ExpertStream::from_split(&set, device, cache, None)
        .expect("build stream from split checkpoint");
    let mut experts = mmh3_moe::qwen4_model::Qwen4ExpertStream::new(stream, &cfg);

    let hidden = vec![0.01f32; cfg.hidden]; // 1 token
    let ids: Vec<usize> = (0..cfg.experts_per_token).collect();
    let weights = vec![1.0 / cfg.experts_per_token as f32; cfg.experts_per_token];
    let out = experts.evaluate(0, &hidden, 1, &ids, &weights, cfg.experts_per_token)
        .expect("stream and evaluate experts");
    assert_eq!(out.len(), cfg.hidden);
    assert!(out.iter().all(|v| v.is_finite()));
    assert!(experts.stream_mut().stats.bytes_read > 0);
}


#[test]
#[ignore = "requires the tiny Qwen4 fixture (tests/fixtures/gen_tiny_qwen4.py)"]
fn qwen4_tiny_fixture_matches_numpy_reference() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/moe");
    let path = dir.join("tiny-qwen4.gguf");
    let set = GgufSet::open(&path).expect("open tiny fixture");
    let model = mmh3_moe::qwen4_model::Qwen4Model::from_gguf(&set).expect("load tiny model");
    let device = mmh3_moe::device::CpuDevice::new(8, 1 << 20);
    let cache = mmh3_moe::cache::LruCache::new(16);
    let stream = mmh3_moe::stream::ExpertStream::from_split(&set, device, cache, None)
        .expect("build stream");
    let mut experts = mmh3_moe::qwen4_model::Qwen4ExpertStream::new(stream, &model.cfg);
    let top_k = model.cfg.experts_per_token;
    let mut callback = |layer: usize, x: &[f32], tokens: usize, ids: &[usize], weights: &[f32]| {
        experts.evaluate(layer, x, tokens, ids, weights, top_k)
    };

    let mut ssm_states: Vec<_> = model.layers.iter().map(|l| {
        l.ssm.as_ref().map(|s| s.zero_state()).unwrap_or_else(|| mmh3_moe::qwen4::SsmState::zero(1, 1, 1))
    }).collect();
    let mut ssm_conv_states: Vec<Vec<f32>> = model.layers.iter().map(|l| {
        l.ssm.as_ref().map(|s| s.zero_conv_state()).unwrap_or_default()
    }).collect();
    let mut kv = mmh3_moe::qwen4_attn::KvState::new();
    let mut ple_conv = vec![0.0f32; 8192 * 9];
    let mut ple_ids = vec![model.cfg.ple_eos_token as f32; 2];

    let meta = std::fs::read_to_string(dir.join("tiny-qwen4-meta.txt")).unwrap();
    let ids_line = meta.lines().find(|l| l.starts_with("ids=")).unwrap();
    let input_ids: Vec<u32> = ids_line[4..].split(',').map(|v| v.parse().unwrap()).collect();
    let tokens = input_ids.len();

    let layer_wide = model.cfg.hc_streams * model.cfg.hidden;
    let mut snapshots: Vec<Vec<f32>> = Vec::new();
    let logits = {
        let mut hook = |_il: usize, residual: &[f32]| snapshots.push(residual.to_vec());
        model.forward_traced(&input_ids, 0, &mut callback, &mut ssm_states, &mut ssm_conv_states,
            &mut kv, &mut ple_conv, &mut ple_ids, &mut hook)
    }.expect("tiny forward");

    let read_f32 = |name: &str| -> Vec<f32> {
        let bytes = std::fs::read(dir.join(name)).unwrap();
        bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    };
    let expected_logits = read_f32("tiny-qwen4-logits.bin");
    let expected_layers = read_f32("tiny-qwen4-layers.bin");
    assert_eq!(logits.len(), expected_logits.len(), "logits length");
    assert_eq!(snapshots.len(), model.cfg.layers, "layer snapshots");

    let check = |label: &str, got: &[f32], want: &[f32]| {
        assert_eq!(got.len(), want.len(), "{label} length");
        let mut worst = 0.0f32;
        let mut at = 0usize;
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            let d = (g - w).abs();
            if d > worst { worst = d; at = i; }
        }
        assert!(worst < 2e-3, "{label}: max abs diff {worst} at {at} (got {}, want {})", got[at], want[at]);
        eprintln!("{label}: max abs diff {worst}");
    };
    for (il, snap) in snapshots.iter().enumerate() {
        let start = il * tokens * layer_wide;
        check(&format!("layer {il}"), snap, &expected_layers[start..start + tokens * layer_wide]);
    }
    check("logits", &logits, &expected_logits);
}

#[test]
#[cfg(target_os = "macos")]
#[ignore = "requires a downloaded GGUF checkpoint and a Metal device"]
fn qwen4_streamed_experts_metal_matches_cpu() {
    let first = file("Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf", 10_000_000).expect("model not downloaded");
    let set = GgufSet::open_split(&first).expect("open the split checkpoint");
    let cfg = Qwen4Config::from_gguf(&set).expect("parse config");
    let hidden: Vec<f32> = (0..cfg.hidden).map(|i| ((i % 13) as f32 - 6.0) * 0.01).collect();
    let ids = vec![0usize, 5, 100, 255];
    let weights = vec![0.25f32; ids.len()];

    let cpu_stream = mmh3_moe::stream::ExpertStream::from_split(
        &set, mmh3_moe::device::CpuDevice::new(8, 4 * 1024 * 1024),
        mmh3_moe::cache::LruCache::new(64), None).expect("cpu stream");
    let mut cpu = mmh3_moe::qwen4_model::Qwen4ExpertStream::new(cpu_stream, &cfg);
    let want = cpu.evaluate(3, &hidden, 1, &ids, &weights, ids.len()).expect("cpu evaluate");

    let metal_stream = mmh3_moe::stream::ExpertStream::from_split(
        &set, mmh3_moe::MetalDevice::new(8, 4 * 1024 * 1024).expect("metal device"),
        mmh3_moe::cache::LruCache::new(64), None).expect("metal stream");
    let mut metal = mmh3_moe::qwen4_model::Qwen4ExpertStream::new(metal_stream, &cfg);
    let got = metal.evaluate(3, &hidden, 1, &ids, &weights, ids.len()).expect("metal evaluate");

    assert_eq!(got.len(), want.len());
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!((g - w).abs() <= 1e-3 * (1.0 + w.abs()), "index {i}: metal {g} vs cpu {w}");
    }
}

#[test]
#[cfg(target_os = "macos")]
#[ignore = "requires the tiny Qwen4 fixture and a Metal device"]
fn qwen4_tiny_fixture_gpu_matches_reference() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/moe");
    let set = GgufSet::open(&dir.join("tiny-qwen4.gguf")).expect("open tiny fixture");
    let mut model = mmh3_moe::qwen4_model::Qwen4Model::from_gguf(&set).expect("load tiny model");
    let metal = mmh3_metal::Device::new().expect("metal device");
    model.to_gpu(&metal).expect("upload projections to GPU");

    let stream = mmh3_moe::stream::ExpertStream::from_split(
        &set, mmh3_moe::device::CpuDevice::new(8, 1 << 20),
        mmh3_moe::cache::LruCache::new(16), None).expect("cpu expert stream");
    let mut experts = mmh3_moe::qwen4_model::Qwen4ExpertStream::new(stream, &model.cfg);
    let top_k = model.cfg.experts_per_token;
    let mut callback = |layer: usize, x: &[f32], tokens: usize, ids: &[usize], weights: &[f32]| {
        experts.evaluate(layer, x, tokens, ids, weights, top_k)
    };

    let mut ssm_states: Vec<_> = model.layers.iter().map(|l| {
        l.ssm.as_ref().map(|s| s.zero_state()).unwrap_or_else(|| mmh3_moe::qwen4::SsmState::zero(1, 1, 1))
    }).collect();
    let mut ssm_conv_states: Vec<Vec<f32>> = model.layers.iter().map(|l| {
        l.ssm.as_ref().map(|s| s.zero_conv_state()).unwrap_or_default()
    }).collect();
    let mut kv = mmh3_moe::qwen4_attn::KvState::new();
    let mut ple_conv = vec![0.0f32; 8192 * 9];
    let mut ple_ids = vec![model.cfg.ple_eos_token as f32; 2];

    let meta = std::fs::read_to_string(dir.join("tiny-qwen4-meta.txt")).unwrap();
    let ids_line = meta.lines().find(|l| l.starts_with("ids=")).unwrap();
    let input_ids: Vec<u32> = ids_line[4..].split(',').map(|v| v.parse().unwrap()).collect();
    let tokens = input_ids.len();
    let layer_wide = model.cfg.hc_streams * model.cfg.hidden;

    let mut snapshots: Vec<Vec<f32>> = Vec::new();
    let logits = {
        let mut hook = |_il: usize, residual: &[f32]| snapshots.push(residual.to_vec());
        model.forward_traced(&input_ids, 0, &mut callback, &mut ssm_states, &mut ssm_conv_states,
            &mut kv, &mut ple_conv, &mut ple_ids, &mut hook)
    }.expect("gpu tiny forward");

    let read_f32 = |name: &str| -> Vec<f32> {
        let bytes = std::fs::read(dir.join(name)).unwrap();
        bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    };
    let check = |label: &str, got: &[f32], want: &[f32]| {
        assert_eq!(got.len(), want.len(), "{label} length");
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!((g - w).abs() <= 2e-3 * (1.0 + w.abs()), "{label}[{i}]: gpu {g} vs ref {w}");
        }
    };
    let expected_layers = read_f32("tiny-qwen4-layers.bin");
    for (il, snap) in snapshots.iter().enumerate() {
        let start = il * tokens * layer_wide;
        check(&format!("layer {il}"), snap, &expected_layers[start..start + tokens * layer_wide]);
    }
    check("logits", &logits, &read_f32("tiny-qwen4-logits.bin"));
    eprintln!("gpu tiny fixture matches reference");
}

#[test]
#[cfg(target_os = "macos")]
#[ignore = "requires a downloaded GGUF checkpoint and a Metal device"]
fn qwen4_text_backbone_one_token_gpu() {
    let first = file("Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf", 10_000_000).expect("model not downloaded");
    let set = GgufSet::open_split(&first).expect("open the split checkpoint");
    let mut model = mmh3_moe::qwen4_model::Qwen4Model::from_gguf(&set).expect("load the Qwen4 model");
    let metal = mmh3_metal::Device::new().expect("metal device");
    model.to_gpu(&metal).expect("upload projections to GPU");
    let mut dummy = |_layer: usize, _x: &[f32], tokens: usize, _ids: &[usize], _weights: &[f32]| {
        Ok(vec![0.0f32; tokens * 2048])
    };
    let mut ssm_states: Vec<mmh3_moe::qwen4::SsmState> = model.layers.iter().map(|layer| {
        layer.ssm.as_ref().map(|s| s.zero_state()).unwrap_or_else(|| mmh3_moe::qwen4::SsmState::zero(1, 1, 1))
    }).collect();
    let mut ssm_conv_states: Vec<Vec<f32>> = model.layers.iter().map(|l| {
        l.ssm.as_ref().map(|s| s.zero_conv_state()).unwrap_or_default()
    }).collect();
    let mut kv = mmh3_moe::qwen4_attn::KvState::new();
    let mut ple_conv = vec![0.0f32; 8192 * 9];
    let mut ple_ids = vec![model.cfg.ple_eos_token as f32; 2];
    let logits = model.forward(&[1], 0, &mut dummy, &mut ssm_states, &mut ssm_conv_states, &mut kv, &mut ple_conv, &mut ple_ids)
        .expect("gpu one-token forward");
    assert_eq!(logits.len(), model.cfg.vocabulary);
    assert!(logits.iter().all(|v| v.is_finite()));
}

#[test]
#[ignore = "requires the tiny Qwen4 fixture"]
fn qwen4_tiny_generate_matches_manual_loop() {
    use mmh3_moe::qwen4_attn::KvState;
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/moe");
    let set = GgufSet::open(&dir.join("tiny-qwen4.gguf")).expect("open tiny fixture");
    let model = mmh3_moe::qwen4_model::Qwen4Model::from_gguf(&set).expect("load tiny model");
    let tokenizer = mmh3_moe::tokenizer_from_gguf(&set).expect("build tokenizer");
    let make_experts = || {
        let stream = mmh3_moe::stream::ExpertStream::from_split(
            &set, mmh3_moe::device::CpuDevice::new(8, 1 << 20),
            mmh3_moe::cache::LruCache::new(16), None).expect("expert stream");
        mmh3_moe::qwen4_model::Qwen4ExpertStream::new(stream, &model.cfg)
    };
    let prompt = mmh3_moe::chat_prompt("hi");
    let options = mmh3_moe::GenerateOptions {
        max_tokens: 4,
        sampler: mmh3_moe::Sampler::greedy(),
        prompt: prompt.clone(),
    };
    let mut experts = make_experts();
    let text = mmh3_moe::generate_qwen4(&model, &mut experts, &tokenizer, &options)
        .expect("generate");

    // Manual loop: per-token prefill (recurrent path) then greedy decode.
    let mut experts2 = make_experts();
    let top_k = model.cfg.experts_per_token;
    let mut callback = |layer: usize, x: &[f32], tokens: usize, ids: &[usize], weights: &[f32]| {
        experts2.evaluate(layer, x, tokens, ids, weights, top_k)
    };
    let (mut ssm_states, mut ssm_conv_states) = model.new_states();
    let mut kv = KvState::new();
    let ple_channels = model.cfg.hc_streams * model.cfg.hidden;
    let mut ple_conv = vec![0.0f32; ple_channels * (model.cfg.ple_conv_kernel - 1) * model.cfg.ple_ngram_size];
    let mut ple_ids = vec![model.cfg.ple_eos_token as f32; model.cfg.ple_ngram_size - 1];
    let prompt_ids = tokenizer.encode(&prompt);
    let mut logits = Vec::new();
    for (pos, &id) in prompt_ids.iter().enumerate() {
        logits = model.forward(&[id], pos, &mut callback, &mut ssm_states, &mut ssm_conv_states,
            &mut kv, &mut ple_conv, &mut ple_ids).expect("manual prefill step");
    }
    let im_end = tokenizer.token_id("<|im_end|>").unwrap() as usize;
    let mut manual_ids = Vec::new();
    for step in 0..options.max_tokens {
        let last = &logits[logits.len() - model.cfg.vocabulary..];
        let token = last.iter().enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i).unwrap();
        if token == im_end { break; }
        manual_ids.push(token as u32);
        let position = prompt_ids.len() + step;
        logits = model.forward(&[token as u32], position, &mut callback, &mut ssm_states,
            &mut ssm_conv_states, &mut kv, &mut ple_conv, &mut ple_ids).expect("manual decode step");
    }
    assert_eq!(text, tokenizer.decode(&manual_ids), "generate_qwen4 must match the manual loop");
}

#[test]
#[ignore = "requires a downloaded GGUF checkpoint"]
fn qwen4_generate_smoke() {
    let first = file("Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf", 10_000_000).expect("model not downloaded");
    let set = GgufSet::open_split(&first).expect("open the split checkpoint");
    let cfg = Qwen4Config::from_gguf(&set).expect("parse config");
    let model = mmh3_moe::qwen4_model::Qwen4Model::from_gguf(&set).expect("load the Qwen4 model");
    let tokenizer = mmh3_moe::tokenizer_from_gguf(&set).expect("build tokenizer");
    let expert_bytes = 3 * mmh3_moe::dequant::row_bytes(
        mmh3_moe::dequant::Quant::Q4K, cfg.hidden * cfg.expert_intermediate).unwrap();
    let device = mmh3_moe::device_factory::ExpertDevice::new(mmh3_moe::device_factory::DeviceConfig {
        backend: mmh3_moe::device_factory::DeviceBackend::default(),
        slots: 32,
        slot_bytes: expert_bytes,
    }).expect("expert device");
    let predictor = mmh3_moe::qwen4_predictor(&model);
    let set = std::sync::Arc::new(set);
    let mut stream = mmh3_moe::stream::ExpertStream::from_split(&set, device, mmh3_moe::cache::CrfCache::new(32), Some(predictor))
        .expect("expert stream");
    assert!(stream.enable_async_reader(set.clone(), 2), "async reader should enable for split sources");
    let mut experts = mmh3_moe::qwen4_model::Qwen4ExpertStream::new(stream, &cfg);
    let options = mmh3_moe::GenerateOptions {
        max_tokens: 8,
        sampler: mmh3_moe::Sampler::greedy(),
        prompt: mmh3_moe::chat_prompt("Hello"),
    };
    let text = mmh3_moe::generate_qwen4(&model, &mut experts, &tokenizer, &options)
        .expect("generate");
    eprintln!("generated: {text:?}");
    let stats = experts.stream_mut().stats.clone();
    eprintln!("predictions: {} ({:.1}% accurate), {} synchronous reads",
        stats.predicted, stats.prediction_accuracy() * 100.0, stats.synchronous_reads);
    assert!(text.contains("Hello"), "unexpected greedy output: {text:?}");
    assert!(stats.predicted > 0, "predictor never fired");
    // Depth-3 lookahead dilutes the combined accuracy metric (depth-1
    // alone measures ~78% offline; depth 2/3 are progressively weaker).
    // 0.2 is still ~7x the random-guess rate for top-8 of 256.
    assert!(stats.prediction_accuracy() > 0.2, "prediction accuracy too low: {:.2}", stats.prediction_accuracy());
}

#[test]
#[ignore = "requires a downloaded GGUF checkpoint"]
fn qwen4_predictor_recall_probe() {
    let first = file("Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf", 10_000_000).expect("model not downloaded");
    let set = GgufSet::open_split(&first).expect("open the split checkpoint");
    let model = mmh3_moe::qwen4_model::Qwen4Model::from_gguf(&set).expect("load the Qwen4 model");
    let cfg = &model.cfg;
    let expert_bytes = 3 * mmh3_moe::dequant::row_bytes(
        mmh3_moe::dequant::Quant::Q4K, cfg.hidden * cfg.expert_intermediate).unwrap();
    let device = mmh3_moe::device_factory::ExpertDevice::new(mmh3_moe::device_factory::DeviceConfig {
        backend: mmh3_moe::device_factory::DeviceBackend::default(),
        slots: 16,
        slot_bytes: expert_bytes,
    }).expect("expert device");
    let stream = mmh3_moe::stream::ExpertStream::from_split(&set, device, mmh3_moe::cache::LruCache::new(16), None)
        .expect("expert stream");
    let mut experts = mmh3_moe::qwen4_model::Qwen4ExpertStream::new(stream, cfg);
    let top_k = cfg.experts_per_token;

    // Record per-layer last-token mixed inputs and true routings.
    let mut mixed_rec: Vec<Vec<f32>> = Vec::new();
    let mut chosen_rec: Vec<Vec<usize>> = Vec::new();
    let mut callback = |layer: usize, x: &[f32], tokens: usize, ids: &[usize], weights: &[f32]| {
        let last = tokens - 1;
        mixed_rec.push(x[last * cfg.hidden..(last + 1) * cfg.hidden].to_vec());
        chosen_rec.push(ids[last * top_k..(last + 1) * top_k].to_vec());
        let _ = (layer, weights);
        experts.evaluate(layer, x, tokens, ids, weights, top_k)
    };
    let tokenizer = mmh3_moe::tokenizer_from_gguf(&set).expect("tokenizer");
    let prompt_ids = tokenizer.encode(&mmh3_moe::chat_prompt("Hello"));
    let tokens = prompt_ids.len();
    let (mut ssm_states, mut ssm_conv_states) = model.new_states();
    let mut kv = mmh3_moe::qwen4_attn::KvState::new();
    let mut ple_conv = vec![0.0f32; cfg.hc_streams * cfg.hidden * (cfg.ple_conv_kernel - 1) * cfg.ple_ngram_size];
    let mut ple_ids = vec![cfg.ple_eos_token as f32; cfg.ple_ngram_size - 1];
    let mut snapshots: Vec<Vec<f32>> = Vec::new();
    {
        let mut hook = |_il: usize, r: &[f32]| snapshots.push(r.to_vec());
        model.forward_traced(&prompt_ids, 0, &mut callback, &mut ssm_states, &mut ssm_conv_states,
            &mut kv, &mut ple_conv, &mut ple_ids, &mut hook).expect("forward");
    }

    let recall = |pred: &[usize], truth: &[usize]| -> f32 {
        pred.iter().filter(|e| truth.contains(e)).count() as f32 / truth.len() as f32
    };
    let (mut p1_sum, mut p2_sum, mut n) = (0.0f32, 0.0f32, 0usize);
    for l in 0..model.layers.len() - 1 {
        let truth = &chosen_rec[l + 1];
        let next = &model.layers[l + 1];
        // P1: next router on current mixed (current predictor).
        let (p1, _) = next.moe.route(&mixed_rec[l], 1).expect("route p1");
        // P2: next ffn_hc mix applied to current post-layer residual, then route.
        let (approx, _) = next.ffn_hc.mix(&snapshots[l], tokens, cfg.hidden, cfg.hc_streams, cfg.rms_eps)
            .expect("approx mix");
        let last_row = &approx[(tokens - 1) * cfg.hidden..tokens * cfg.hidden];
        let (p2, _) = next.moe.route(last_row, 1).expect("route p2");
        p1_sum += recall(&p1, truth);
        p2_sum += recall(&p2, truth);
        n += 1;
    }
    eprintln!("P1 (mixed) recall: {:.3}", p1_sum / n as f32);
    eprintln!("P2 (residual mix) recall: {:.3}", p2_sum / n as f32);
}

#[test]
#[ignore = "diagnostic probe: requires downloaded GGUF + MTP draft file"]
fn qwen4_mtp_acceptance_probe() {
    use mmh3_moe::qwen4_model::argmax_last;
    let first = file("Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf", 10_000_000).expect("model not downloaded");
    let mtp_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/moe/mtp-Qwen4-35B-A3B-Q4_K.gguf");
    assert!(mtp_path.exists(), "MTP file missing at {mtp_path:?}");
    let set = GgufSet::open_split(&first).expect("open the split checkpoint");
    let model = mmh3_moe::qwen4_model::Qwen4Model::from_gguf(&set).expect("load the Qwen4 model");
    let cfg = &model.cfg;
    let expert_bytes = 3 * mmh3_moe::dequant::row_bytes(
        mmh3_moe::dequant::Quant::Q4K, cfg.hidden * cfg.expert_intermediate).unwrap();
    let device = mmh3_moe::device_factory::ExpertDevice::new(mmh3_moe::device_factory::DeviceConfig {
        backend: mmh3_moe::device_factory::DeviceBackend::default(),
        slots: 512,
        slot_bytes: expert_bytes,
    }).expect("expert device");
    let stream = mmh3_moe::stream::ExpertStream::from_split(&set, device, mmh3_moe::cache::LruCache::new(512), None)
        .expect("expert stream");
    let mut experts = mmh3_moe::qwen4_model::Qwen4ExpertStream::new(stream, cfg);
    let top_k = cfg.experts_per_token;
    let mut callback = |layer: usize, x: &[f32], tokens: usize, ids: &[usize], weights: &[f32]| {
        experts.evaluate(layer, x, tokens, ids, weights, top_k)
    };

    let mtp_file = mmh3_moe::gguf::GgufFile::open(&mtp_path).expect("open mtp file");
    let mtp_set = GgufSet::open(&mtp_path).expect("open mtp set");
    let mtp_device = mmh3_moe::device_factory::ExpertDevice::new(mmh3_moe::device_factory::DeviceConfig {
        backend: mmh3_moe::device_factory::DeviceBackend::default(),
        slots: 32,
        slot_bytes: 3 * mmh3_moe::dequant::row_bytes(mmh3_moe::dequant::Quant::Q8_0, cfg.hidden * cfg.expert_intermediate).unwrap(),
    }).expect("mtp device");
    let mtp_stream = mmh3_moe::stream::ExpertStream::from_block(&mtp_file, 40, mtp_device, mmh3_moe::cache::LruCache::new(32)).expect("mtp stream");
    let mtp_experts = mmh3_moe::qwen4_model::Qwen4ExpertStream::new(mtp_stream, cfg);
    let mut mtp = mmh3_moe::qwen4_model::MtpDraft::from_gguf(&mtp_set, cfg, 40, mtp_experts).expect("load mtp draft");

    let tokenizer = mmh3_moe::tokenizer_from_gguf(&set).expect("tokenizer");
    let prompt_ids = tokenizer.encode(&mmh3_moe::chat_prompt("Hello"));
    let p_len = prompt_ids.len();
    let vocab = cfg.vocabulary;
    let dim = cfg.hc_streams * cfg.hidden;

    // Phase 1: walk the true greedy trajectory, recording (token, h_after).
    let (mut ssm_states, mut ssm_conv_states) = model.new_states();
    let mut kv = mmh3_moe::qwen4_attn::KvState::new();
    let mut pc = vec![0.0f32; cfg.hc_streams * cfg.hidden * (cfg.ple_conv_kernel - 1) * cfg.ple_ngram_size];
    let mut pi = vec![cfg.ple_eos_token as f32; cfg.ple_ngram_size - 1];
    let mut last_snapshot: Vec<f32> = Vec::new();
    let logits = {
        let mut hook = |il: usize, r: &[f32]| {
            if il == cfg.layers - 1 { last_snapshot = r.to_vec(); }
        };
        model.forward_traced(&prompt_ids, 0, &mut callback, &mut ssm_states, &mut ssm_conv_states,
            &mut kv, &mut pc, &mut pi, &mut hook).expect("prefill")
    };
    // traj[i] = (token_id, trunk h AFTER that token); prompt tokens first.
    let mut traj: Vec<(u32, Vec<f32>)> = prompt_ids.iter().enumerate()
        .map(|(i, &t)| (t, last_snapshot[i * dim..(i + 1) * dim].to_vec()))
        .collect();
    let mut next_token = argmax_last(&logits[logits.len() - vocab..]) as u32;
    let mut position = p_len;
    for _ in 0..12 {
        let (tl, h) = model.forward_full(&[next_token], position, &mut callback, &mut ssm_states,
            &mut ssm_conv_states, &mut kv, &mut pc, &mut pi).expect("trunk step");
        traj.push((next_token, h));
        next_token = argmax_last(&tl[tl.len() - vocab..]) as u32;
        position += 1;
    }

    // Phase 2: fresh-KV depth-2 chaining at each trajectory position.
    let (mut f1_ok, mut f2_ok) = (0usize, 0usize);
    let mut n_eval = 0usize;
    for i in p_len - 1..traj.len() - 3 {
        let (tok_next, _) = traj[i + 1];
        let (_, h_prev) = &traj[i];
        mtp.reset_kv();
        let (d1, dh1) = mtp.draft_step(&model, tok_next, h_prev, i + 1).expect("draft1");
        let (d2, _) = mtp.draft_step(&model, d1, &dh1, i + 2).expect("draft2");
        if d1 == traj[i + 2].0 { f1_ok += 1; }
        if d1 == traj[i + 2].0 && d2 == traj[i + 3].0 { f2_ok += 1; }
        n_eval += 1;
    }

    // Phase 3: seeded persistent KV (seed over prompt, then walk trajectory).
    let (mut s1_ok, mut s2_ok) = (0usize, 0usize);
    {
        mtp.reset_kv();
        let mut h_prev = {
            let e0 = model.embed.row_vec(traj[0].0 as usize).unwrap();
            let mut v = Vec::with_capacity(dim);
            for _ in 0..cfg.hc_streams { v.extend_from_slice(&e0); }
            v
        };
        // Seed draft KV with prompt tokens using trunk h of previous token.
        for i in 0..p_len {
            let (tok, _) = traj[i];
            let _ = mtp.draft_step(&model, tok, &h_prev, i).expect("seed");
            h_prev = traj[i].1.clone();
        }
        // Now walk: at each position, step1 = draft_step(next trunk h), step2 chained.
        for i in p_len - 1..traj.len() - 3 {
            let (tok_next, _) = traj[i + 1];
            let (_, h_trunk) = &traj[i];
            let (d1, dh1) = mtp.draft_step(&model, tok_next, h_trunk, i + 1).expect("seeded d1");
            if d1 == traj[i + 2].0 { s1_ok += 1; }
            let (d2, _) = mtp.draft_step(&model, d1, &dh1, i + 2).expect("seeded d2");
            if d1 == traj[i + 2].0 && d2 == traj[i + 3].0 { s2_ok += 1; }
            // Commit-step for next iteration already appended tok_next; the
            // extra d1 entry from step2 pollutes KV slightly (probe only).
        }
    }
    eprintln!("fresh-KV depth2: d1 {f1_ok}/{n_eval}, d1+d2 {f2_ok}/{n_eval}");
    eprintln!("seeded-KV depth2: d1 {s1_ok}/{n_eval}, d1+d2 {s2_ok}/{n_eval}");
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "requires tiny fixture + Metal"]
fn qwen4_resident_matches_cpu_tiny() {
    // Per-position single-token parity from identical zero states.
    // (Multi-token trajectories amplify 1e-7 accumulation-order
    // differences chaotically in this random-weight fixture; the real
    // oracle for long runs is greedy-text equivalence on the real model.)
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/moe");
    let path = dir.join("tiny-qwen4.gguf");
    if !path.exists() {
        eprintln!("skip: tiny fixture missing");
        return;
    }
    let set = GgufSet::open(&path).expect("open tiny fixture");
    let tokens: Vec<u32> = vec![3, 17, 0, 42, 9];

    let ref_device = mmh3_metal::Device::new().expect("metal device");
    let mut model = mmh3_moe::qwen4_model::Qwen4Model::from_gguf(&set).expect("load tiny model");
    model.to_gpu(&ref_device).expect("upload reference model");
    let cpu_device = mmh3_moe::device_factory::ExpertDevice::Cpu(
        mmh3_moe::device::CpuDevice::new(8, 1 << 20),
    );
    let cpu_stream = mmh3_moe::stream::ExpertStream::from_split(
        &set, cpu_device, mmh3_moe::cache::LruCache::new(8), None,
    ).expect("cpu stream");
    let mut cpu_experts = mmh3_moe::qwen4_model::Qwen4ExpertStream::new(cpu_stream, &model.cfg);
    let top_k = model.cfg.experts_per_token;

    let metal_device = mmh3_moe::device_factory::ExpertDevice::new(
        mmh3_moe::device_factory::DeviceConfig {
            backend: mmh3_moe::device_factory::DeviceBackend::Metal,
            slots: 8,
            slot_bytes: 1 << 20,
        },
    ).expect("metal expert device");
    let stream = mmh3_moe::stream::ExpertStream::from_split(
        &set, metal_device, mmh3_moe::cache::LruCache::new(8), None,
    ).expect("metal stream");
    let mut experts = mmh3_moe::qwen4_model::Qwen4ExpertStream::new(stream, &model.cfg);

    for (pos, &tok) in tokens.iter().enumerate() {
        // Reference (GPU matrices, CPU math) from zero state.
        let (mut s1, mut s2) = model.new_states();
        let mut kv = mmh3_moe::qwen4_attn::KvState::new();
        let mut pc = vec![0.0f32; model.cfg.hc_streams * model.cfg.hidden * 9];
        let mut pi = vec![model.cfg.ple_eos_token as f32; 2];
        let mut cb = |layer: usize, x: &[f32], n: usize, ids: &[usize], w: &[f32]| {
            cpu_experts.evaluate(layer, x, n, ids, w, top_k)
        };
        let want = model.forward(&[tok], pos, &mut cb, &mut s1, &mut s2, &mut kv, &mut pc, &mut pi)
            .expect("reference forward");

        // Resident from zero state.
        let mut state = mmh3_moe::qwen4_model::ResidentState::new(&model, &ref_device).expect("resident state");
        let got = model.forward_resident(&ref_device, &mut experts, &mut state, tok, pos)
            .expect("resident forward");
        assert_eq!(got.len(), want.len());
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!(
                (g - w).abs() <= 1e-3 * (1.0 + w.abs()),
                "pos {pos} logit {i}: resident {g}, reference {w}"
            );
        }
    }
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "requires tiny fixture + Metal"]
fn qwen4_attn_gpu_matches_cpu_tiny() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/moe");
    let path = dir.join("tiny-qwen4.gguf");
    if !path.exists() {
        eprintln!("skip: tiny fixture missing");
        return;
    }
    let set = GgufSet::open(&path).expect("open tiny fixture");
    let cfg = mmh3_moe::model::Qwen4Config::from_gguf(&set).expect("tiny cfg");
    assert!(!cfg.recurrent[1], "tiny layer 1 must be the attention layer");
    let attn_cpu = mmh3_moe::qwen4_attn::FullAttention::from_gguf(&set, 1, &cfg).expect("attn cpu");
    let device = mmh3_metal::Device::new().expect("metal device");
    let mut attn_gpu = mmh3_moe::qwen4_attn::FullAttention::from_gguf(&set, 1, &cfg).expect("attn gpu");
    attn_gpu.to_gpu(&device).expect("upload attn");

    let mixed: Vec<f32> = (0..cfg.hidden)
        .map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.01)
        .collect();
    let mut kv = mmh3_moe::qwen4_attn::KvState::new();
    let mut rkv = mmh3_moe::qwen4_attn::ResidentKv::new();
    for pos in 0..2 {
        let want = attn_cpu.forward(&mixed, 1, pos, &mut kv, 1).expect("cpu attn");
        let mixed_arr = mmh3_metal::ops::Array::from_f32(&device, 1, cfg.hidden, &mixed).unwrap();
        let got = attn_gpu.forward_gpu(&mixed_arr, pos, &mut rkv).expect("gpu attn").to_f32().unwrap();
        assert_eq!(got.len(), want.len());
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!(
                (g - w).abs() <= 1e-3 * (1.0 + w.abs()),
                "pos {pos} logit {i}: gpu {g}, cpu {w}"
            );
        }
    }
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "requires tiny fixture + Metal"]
fn qwen4_shared_gpu_matches_cpu_tiny() {
    use mmh3_metal::ops::Array;
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/moe");
    let path = dir.join("tiny-qwen4.gguf");
    if !path.exists() {
        eprintln!("skip: tiny fixture missing");
        return;
    }
    let set = GgufSet::open(&path).expect("open tiny fixture");
    let cfg = mmh3_moe::model::Qwen4Config::from_gguf(&set).expect("tiny cfg");
    let moe_cpu = mmh3_moe::qwen4_attn::MoeGate::from_gguf(&set, 0, &cfg).expect("moe cpu");
    let device = mmh3_metal::Device::new().expect("metal device");
    let mut moe_gpu = mmh3_moe::qwen4_attn::MoeGate::from_gguf(&set, 0, &cfg).expect("moe gpu");
    moe_gpu.to_gpu(&device).expect("upload moe");

    let mixed: Vec<f32> = (0..cfg.hidden)
        .map(|i| ((i * 53 % 97) as f32 - 48.0) * 0.02)
        .collect();
    let want = moe_cpu.shared(&mixed, 1).expect("cpu shared");

    let mixed_arr = Array::from_f32(&device, 1, cfg.hidden, &mixed).unwrap();
    let g = moe_gpu.gate_shexp.matmul_array(&mixed_arr).unwrap();
    let u = moe_gpu.up_shexp.matmul_array(&mixed_arr).unwrap();
    let act = Array::concat(&[g, u], true).and_then(|gu| gu.swiglu()).unwrap();
    let down = moe_gpu.down_shexp.matmul_array(&act).unwrap();
    let dot: f32 = mixed.iter().zip(&moe_gpu.shared_gate).map(|(a, b)| a * b).sum();
    let got = down.unary(0, 1.0 / (1.0 + (-dot).exp())).unwrap().to_f32().unwrap();
    assert_eq!(got.len(), want.len());
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!(
            (g - w).abs() <= 1e-3 * (1.0 + w.abs()),
            "shared logit {i}: gpu {g}, cpu {w}"
        );
    }
}
