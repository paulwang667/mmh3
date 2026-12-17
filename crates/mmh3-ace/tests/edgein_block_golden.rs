//! Golden: EdgeIn Thinker block prefill must match sequential decode.
//! Run on macOS (Metal) with:
//!   cargo test -p mmh3-ace --release --test edgein_block_golden -- --nocapture

#![cfg(target_os = "macos")]

use mmh3_ace::config::LmTextConfig;
use mmh3_ace::edgein::{WEIGHT_PREFIX, load_text_config};
use mmh3_ace::lm_metal::LmMetal;
use mmh3_ace::lm_weights::LmWeights;
use mmh3_metal::Device;

fn ckpt() -> std::path::PathBuf {
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    manifest.join("../../models/edgein")
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    assert!(!a.is_empty());
    assert!(
        a.iter().all(|x| x.is_finite()),
        "non-finite sequential hidden"
    );
    assert!(b.iter().all(|x| x.is_finite()), "non-finite block hidden");
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn block_prefill_matches_sequential() {
    let root = ckpt();
    if !root.join("model-lm-0.safetensors").exists() {
        eprintln!("skipping: no checkpoint at {}", root.display());
        return;
    }
    let cfg: LmTextConfig = load_text_config(&root.join("config.json")).unwrap();
    let weights = root.join("model-lm-0.safetensors");
    let device = Device::new().unwrap();

    // Sequential reference: one token at a time.
    let hidden = cfg.hidden_size;
    let mut model = LmMetal::open_plain(device, &weights, cfg, WEIGHT_PREFIX).unwrap();
    let tokens: Vec<u64> = vec![248045, 785, 248046, 198, 248045, 576, 198, 42, 13];
    let mut seq_hidden = Vec::new();
    for (pos, &t) in tokens.iter().enumerate() {
        seq_hidden.push(model.forward_hidden(pos, t).unwrap());
    }

    let next = model.forward_hidden(tokens.len(), 198).unwrap();
    for chunk_size in [tokens.len(), 5, 4, 2] {
        model.reset();
        let mut worst = 0.0f32;
        for (chunk, ids) in tokens.chunks(chunk_size).enumerate() {
            let start = chunk * chunk_size;
            let (blocked, taps) = model.forward_block(start, ids, &[0, 3]).unwrap();
            assert_eq!(blocked.len(), ids.len());
            assert_eq!(taps.len(), 2);
            for tap in taps {
                assert_eq!(tap.len(), ids.len());
                assert!(tap.iter().all(|row| row.len() == hidden));
            }
            for (offset, row) in blocked.iter().enumerate() {
                worst = worst.max(max_abs(&seq_hidden[start + offset], row));
            }
        }
        let snapshot = model.snapshot().unwrap();
        let continuation = model.forward_hidden(tokens.len(), 198).unwrap();
        worst = worst.max(max_abs(&next, &continuation));
        model.restore(snapshot);
        let replay = model.forward_hidden(tokens.len(), 198).unwrap();
        assert_eq!(
            max_abs(&continuation, &replay),
            0.0,
            "rollback after chunk {chunk_size}"
        );
        eprintln!("chunk {chunk_size}, including decode: max diff {worst:e}");
        assert!(worst < 0.05, "block prefill diverged: {worst}");
    }
}

#[test]
fn greedy_prefills_in_blocks_and_stops_at_eos() {
    let root = ckpt();
    if !root.join("model-lm-0.safetensors").exists() {
        eprintln!("skipping: no checkpoint at {}", root.display());
        return;
    }
    let result = std::process::Command::new(env!("CARGO_BIN_EXE_edgein-thinker"))
        .arg("--checkpoint")
        .arg(root)
        .args([
            "--prompt",
            "What is the capital of France?",
            "--max-new",
            "32",
            "--prime",
        ])
        .output()
        .unwrap();
    let log = String::from_utf8(result.stderr).unwrap();
    assert!(result.status.success(), "{log}");
    assert!(log.contains("prefill (block)"), "{log}");
    let text = String::from_utf8(result.stdout).unwrap();
    assert_eq!(
        text.trim(),
        "=== output ===\nThe capital of France is **Paris**.<|im_end|>"
    );
}

#[test]
fn weights_are_readable_with_prefix() {
    let weights = ckpt().join("model-lm-0.safetensors");
    if !weights.exists() {
        return;
    }
    let w = LmWeights::open_with_prefix(&weights, WEIGHT_PREFIX).unwrap();
    assert!(w.has("model.language_model.embed_tokens.weight"));
    assert!(
        w.shape("model.language_model.layers.0.linear_attn.A_log")
            .is_some()
    );
}

/// Compare both modes without reloading the model between runs.
#[test]
#[ignore = "requires the EdgeIn checkpoint and an idle Metal GPU"]
fn compare_prefill_modes() {
    use mmh3_ace::edgein::{EdgeInThinker, chat_prompt};
    use mmh3_ace::text::load_hf_tokenizer;
    let root = ckpt();
    let cfg = load_text_config(&root.join("config.json")).unwrap();
    let tokenizer = load_hf_tokenizer(&root.join("tokenizer.json")).unwrap();
    let mut model = EdgeInThinker::open(&root.join("model-lm-0.safetensors"), cfg).unwrap();
    model.prime().unwrap();
    assert!(model.generate_greedy(&[], 1, &[]).is_err());
    let prompts = [
        "What is the capital of France?",
        "用一句话解释什么是全双工语音对话。",
        "Write a short poem about a sunset over the ocean.",
        "A train leaves Paris for Lyon at noon. It makes three stops along the way. At each stop, five people get off and eight people get on. The train leaves Paris with fifty passengers. Assume that no one else boards or leaves the train before it reaches Lyon. How many passengers arrive in Lyon?",
    ];
    for (i, prompt) in prompts.iter().enumerate() {
        let ids: Vec<_> = tokenizer
            .encode(&chat_prompt(prompt, None))
            .into_iter()
            .map(u64::from)
            .collect();
        if i == prompts.len() - 1 {
            assert!(ids.len() > 65);
        }
        let mut run = |block| {
            model.set_block_prefill(block);
            let output = model.generate_greedy(&ids, 4, &[]).unwrap();
            assert_eq!(output.len(), 4);
            output
        };
        // Alternate which mode runs first to distribute first-use costs.
        assert_eq!(run(i % 2 == 0), run(i % 2 != 0), "{prompt}");
    }
}

#[test]
fn voice_embeddings_match_token_input_and_can_branch_twice() {
    let root = ckpt();
    let path = root.join("model-lm-0.safetensors");
    if !path.exists() {
        eprintln!("skipping: no checkpoint at {}", root.display());
        return;
    }
    let cfg = load_text_config(&root.join("config.json")).unwrap();
    let width = cfg.hidden_size;
    let weights = LmWeights::open_with_prefix(&path, WEIGHT_PREFIX).unwrap();
    let mut model = LmMetal::open_plain(Device::new().unwrap(), &path, cfg, WEIGHT_PREFIX).unwrap();
    let tokens = [248045, 785, 198, 13];
    let mut input = Vec::new();
    for id in tokens {
        input.extend(weights.embed_row(id, width).unwrap());
    }
    // Protocol layers 8/10/12 (decision), 16 (Talker) are one-based.
    let taps = [7, 9, 11, 15];
    let (reference, saved) = model.forward_block(0, &tokens, &taps).unwrap();
    let resident = mmh3_metal::ops::Array::from_f32(&model.device, tokens.len(), width, &input).unwrap();
    let independent = model.classify_window_array(&resident, 24).unwrap();
    assert_eq!(independent.to_f32().unwrap(), reference.concat());
    model.reset();
    assert!(model.forward_embeddings(0, &input[1..], &taps).is_err());
    assert!(model.forward_embeddings(0, &[], &taps).is_err());
    let (out, layers) = model.forward_embeddings(0, &input, &taps).unwrap();
    assert_eq!(out, reference);
    assert_eq!(layers, saved);
    let tip = model.snapshot().unwrap();
    let expected = model.forward_hidden(4, 42).unwrap();
    model.prime_embed().unwrap();
    let logits = model.logits(&expected).unwrap();
    let greedy = logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0;
    assert_eq!(model.greedy_token(&expected).unwrap(), greedy);
    let window = model.classify_window(&input, 8).unwrap();
    assert_eq!(window.len(), input.len());
    assert!(window.iter().all(|x| x.is_finite()));
    assert!(model.classify_window(&input, 25).is_err());
    for _ in 0..2 {
        model.forward_hidden(5, 13).unwrap();
        model.restore_copy(&tip).unwrap();
        assert_eq!(window, model.classify_window(&input, 8).unwrap());
        assert_eq!(model.forward_hidden(4, 42).unwrap(), expected);
    }
}
