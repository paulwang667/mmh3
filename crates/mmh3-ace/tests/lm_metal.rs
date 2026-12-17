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
    // One more decode puts the current state in the alternate buffers.
    // Overwrite both pairs and append to a KV cache with spare capacity.
    let _scope = device.reuse_compute_encoder();
    blk.forward_hidden(6, 600).unwrap();
    let snap = blk.snapshot().unwrap();
    let expected = blk.forward_hidden(7, 700).unwrap();
    let tail = blk.forward_block(8, &[800, 900], &[]).unwrap().0;
    blk.restore(snap);
    let replay = blk.forward_hidden(7, 700).unwrap();
    assert_eq!(expected, replay);
    assert_eq!(tail, blk.forward_block(8, &[800, 900], &[]).unwrap().0);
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

#[test]
fn kv_append_preserves_snapshots_and_causal_suffix() {
    let dev = Device::shared().unwrap();
    let _outer = dev.reuse_compute_encoder();
    let data = |n, seed| -> Vec<_> {
        (0..n)
            .map(|i| ((i * 41 + seed) % 103) as f32 / 81.0 - 0.5)
            .collect()
    };
    let (dim, heads, kv_heads) = (256, 4, 2);
    let width = dim * kv_heads;
    let mut k = Array::from_f32(&dev, 254, width, &data(254 * width, 3)).unwrap();
    let mut v = Array::from_f32(&dev, 254, width, &data(254 * width, 1)).unwrap();
    let keys = Array::from_f32(&dev, 5, width, &data(5 * width, 7)).unwrap();
    let values = Array::from_f32(&dev, 5, width, &data(5 * width, 5)).unwrap();
    k.append_rows(&keys).unwrap();
    v.append_rows(&values).unwrap();
    let snapshot = k.clone();
    let prefix = snapshot.to_f32().unwrap();
    assert_eq!(prefix.len(), 259 * width);
    {
        let _inner = dev.reuse_compute_encoder();
        k.append_rows(&keys).unwrap();
        v.append_rows(&values).unwrap();
    }
    assert_eq!(snapshot.to_f32().unwrap(), prefix);
    assert_eq!(k.shape(), [264, width]);
    assert!(k.truncate_rows(265).is_err());
    assert!(k.truncate_rows(0).is_err());
    k.truncate_rows(259).unwrap();
    assert_eq!(k.to_f32().unwrap(), prefix);
    k.append_rows(&keys).unwrap();
    assert_eq!(snapshot.to_f32().unwrap(), prefix);
    let q = Array::from_f32(&dev, 5, heads * dim, &data(5 * heads * dim, 9)).unwrap();
    let batch = q
        .attention(&k, &v, heads, kv_heads, true)
        .unwrap()
        .to_f32()
        .unwrap();
    for (i, row) in batch.chunks_exact(heads * dim).enumerate() {
        let upto = 259 + i + 1;
        let qi = q.slice(i, 1, 0, heads * dim).unwrap();
        let ki = k.slice(0, upto, 0, width).unwrap();
        let vi = v.slice(0, upto, 0, width).unwrap();
        let expected = qi
            .attention(&ki, &vi, heads, kv_heads, false)
            .unwrap()
            .to_f32()
            .unwrap();
        assert_eq!(row, expected);
    }
}

#[cfg(target_arch = "aarch64")]
#[test]
fn bf16_projection_matches_fp32_with_partial_tiles() {
    let dev = Device::shared().unwrap();
    let _scope = dev.reuse_compute_encoder();
    let (n, k) = (128, 96);
    let weights: Vec<_> = (0..n * k)
        .map(|i| ((i * 61 % 127) as f32 - 63.0) / 128.0)
        .collect();
    let bytes: Vec<_> = weights
        .iter()
        .flat_map(|w| ((w.to_bits() >> 16) as u16).to_le_bytes())
        .collect();
    let packed = dev.buffer_from_bytes(&bytes).unwrap();
    let dense = Array::from_f32(&dev, n, k, &weights).unwrap();
    for m in [1, 7, 8, 33, 64, 65, 87, 256] {
        let values: Vec<_> = (0..m * k)
            .map(|i| ((i * 17 % 251) as f32 - 125.0) / 256.0)
            .collect();
        let x = Array::from_f32(&dev, m, k, &values).unwrap();
        let expected = x.linear(&dense).unwrap().to_f32().unwrap();
        let got = x.linear_bf16_tiles(&packed, n).unwrap().to_f32().unwrap();
        assert_eq!(got, expected, "rows={m}");
    }
}

#[test]
#[cfg(target_arch = "aarch64")]
fn dspark_reuses_target_draws_across_acceptance_and_rejection() {
    use mmh3_ace::drafter_metal::DrafterMetal;
    use mmh3_ace::engine::generate_music_speculative;
    use mmh3_ace::generate::Sampling;
    use mmh3_ace::lm::Stage;
    use mmh3_ace::text::{build_chat_prompt_user, load_hf_tokenizer, prepare_user_prompt};

    let root = models_dir();
    let lm_path = root.join("lm/model.safetensors");
    let draft_path = root.join("drafter/model.safetensors");
    if !lm_path.is_file() || !draft_path.is_file() {
        return;
    }
    let cfg = LmTextConfig::parse(&read_json(&root.join("lm/config.json")).unwrap()).unwrap();
    let loops = LoopConfig::parse(&read_json(&root.join("lm/loop/config.json")).unwrap()).unwrap();
    let bounds = cfg.music_token_range();
    let device = Device::shared().unwrap();
    let mut model = LmMetal::open(device.clone(), &lm_path, cfg, &loops, loops.depth).unwrap();
    let tok = load_hf_tokenizer(&root.join("lm/tokenizer.json")).unwrap();
    let user = prepare_user_prompt("Solo piano, gentle flowing arpeggios", "[Instrumental]");
    let chat = build_chat_prompt_user(&format!("{user}\n\n# Reference\nnone\nuse_abc: false"));
    let prompt = format!(
        "{chat}<think>\nbpm: 96\nduration: 30\nkeyscale: C major\ntimesignature: 4\n</think>\n\n"
    );
    let prefix: Vec<_> = tok.encode(&prompt).into_iter().map(u64::from).collect();
    for open in [DrafterMetal::open, DrafterMetal::open_light] {
        let mut drafter = open(device.clone(), &draft_path, &lm_path).unwrap();
        for (greedy, cap) in [(false, 9), (true, 16), (false, 2)] {
            let (expected, _) = model
                .generate_stage(
                    &prefix,
                    cap,
                    Stage::Music,
                    43,
                    &tok,
                    None,
                    greedy,
                    None,
                    None,
                )
                .unwrap();
            let (actual, stats) = generate_music_speculative(
                &mut model,
                &mut drafter,
                &prefix,
                cap,
                43,
                &Sampling::defaults(Stage::Music),
                greedy,
                bounds,
            )
            .unwrap();
            assert_eq!(actual, expected);
            if cap > 2 {
                assert!(stats.accepted_drafts > 0);
                if !greedy {
                    assert!(stats.accepted_drafts < stats.proposed);
                }
            } else {
                assert_eq!(stats.proposed, 0);
            }
        }
    }
}
