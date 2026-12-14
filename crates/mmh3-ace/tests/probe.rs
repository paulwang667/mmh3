//! P0 probes: config parsing and safetensors header checks against the
//! downloaded ACE weight package. Tests skip silently when a component's
//! files are absent (e.g. in CI), and assert exact tensor counts when present.

use mmh3_ace::config::{read_json, DecoderConfig, DrafterConfig, LmTextConfig, LoopConfig, DitConfig};
use mmh3_ace::probe;
use std::path::{Path, PathBuf};

fn models_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("MMH3_ACE_MODELS") {
        return PathBuf::from(dir);
    }
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../ace-music/models")
}

fn present(path: &Path) -> bool {
    path.is_file()
}

#[test]
fn parses_lm_and_loop_configs() {
    let lm = models_dir().join("lm/config.json");
    if !present(&lm) {
        return;
    }
    let lm_cfg = LmTextConfig::parse(&read_json(&lm).unwrap()).unwrap();
    assert_eq!(lm_cfg.hidden_size, 2048);
    assert_eq!(lm_cfg.vocab_size, 280845);
    assert_eq!(lm_cfg.num_layers, 24);
    assert_eq!(lm_cfg.layer_types.len(), 24);
    // 3 gated-linear layers per full-attention layer.
    assert_eq!(
        lm_cfg.layer_types.iter().filter(|t| *t == "full_attention").count(),
        6
    );
    let (first, last) = lm_cfg.music_token_range();
    assert_eq!((first, last), (248077, 280844));

    let loop_cfg = LoopConfig::parse(&read_json(&models_dir().join("lm/loop/config.json")).unwrap()).unwrap();
    assert_eq!(loop_cfg.layout, [8, 8, 8]);
    assert_eq!(loop_cfg.depth, 2);
    assert_eq!(loop_cfg.injection, "orthoinj");
}

#[test]
fn parses_dit_decoder_drafter_configs() {
    let root = models_dir();
    if !present(&root.join("dit/config.json")) {
        return;
    }
    let dit = DitConfig::parse(&read_json(&root.join("dit/config.json")).unwrap()).unwrap();
    assert_eq!(dit.patch_size, 1);
    assert_eq!(dit.tower_hidden_size, 2048);
    assert_eq!(dit.tower_layers, 24);
    assert_eq!(dit.text_hidden_size, 1024);
    assert_eq!(dit.sampler.num_steps, 50);
    assert_eq!(dit.sampler.guidance_mode, "apg");

    let decoder = DecoderConfig::parse(&read_json(&root.join("decoder/config.json")).unwrap()).unwrap();
    assert_eq!(decoder.latent_channels, 128);
    assert_eq!(decoder.fft_size, 4096);
    assert_eq!(decoder.hop_size, 480);
    assert_eq!(decoder.samples_per_latent, 1920);

    let drafter = DrafterConfig::parse(&read_json(&root.join("drafter/config.json")).unwrap()).unwrap();
    assert_eq!(drafter.num_layers, 5);
    assert_eq!(drafter.taps_for_depth(2), Some([1, 6, 23, 26, 29].as_slice()));
    assert_eq!(drafter.taps_for_depth(1), Some([1, 6, 15, 18, 21].as_slice()));
    assert_eq!(drafter.taps_for_depth(3), Some([1, 6, 31, 34, 37].as_slice()));
}

#[test]
fn probes_completed_weight_files() {
    let root = models_dir();

    let loop_weights = root.join("lm/loop/weights.safetensors");
    if present(&loop_weights) {
        let tensors = probe::probe(&loop_weights).unwrap();
        assert_eq!(tensors.len(), 3);
        let proj = tensors.iter().find(|t| t.name == "projection.weight").unwrap();
        assert_eq!(proj.shape, vec![2048, 2048]);
        assert!(tensors.iter().any(|t| t.name == "dt_bias"));
        assert!(tensors.iter().any(|t| t.name == "log_a"));
    }

    let decoder_weights = root.join("decoder/weights.safetensors");
    if present(&decoder_weights) {
        let tensors = probe::probe(&decoder_weights).unwrap();
        assert_eq!(tensors.len(), 76);
    }

    let drafter_weights = root.join("drafter/model.safetensors");
    if present(&drafter_weights) {
        let tensors = probe::probe(&drafter_weights).unwrap();
        assert_eq!(tensors.len(), 64);
        let embed = tensors.iter().find(|t| t.name == "embed_tokens.weight").unwrap();
        assert_eq!(embed.shape, vec![280845, 2048]);
        let fc = tensors.iter().find(|t| t.name == "fc.weight").unwrap();
        assert_eq!(fc.shape, vec![2048, 10240]);
    }

    let lm_weights = root.join("lm/model.safetensors");
    if present(&lm_weights) {
        let tensors = probe::probe(&lm_weights).unwrap();
        assert_eq!(tensors.len(), 320);
        assert!(tensors.iter().all(|t| t.name.starts_with("model.language_model.")));
        let embed = tensors
            .iter()
            .find(|t| t.name == "model.language_model.embed_tokens.weight")
            .unwrap();
        assert_eq!(embed.shape, vec![280845, 2048]);
        let linear = tensors
            .iter()
            .find(|t| t.name == "model.language_model.layers.0.linear_attn.in_proj_qkv.weight")
            .unwrap();
        assert_eq!(linear.shape, vec![6144, 2048]);
        let full_q = tensors
            .iter()
            .find(|t| t.name == "model.language_model.layers.3.self_attn.q_proj.weight")
            .unwrap();
        assert_eq!(full_q.shape, vec![4096, 2048]);
    }

    let dit_weights = root.join("dit/weights.safetensors");
    if present(&dit_weights) {
        let tensors = probe::probe(&dit_weights).unwrap();
        assert_eq!(tensors.len(), 1003);
        let music_proj = tensors
            .iter()
            .find(|t| t.name == "model.embeddings.ace_music_token_proj.weight")
            .unwrap();
        assert_eq!(music_proj.shape, vec![2048, 512]);
        assert!(tensors.iter().any(|t| t.name == "prompt_null_emb"));
        assert!(tensors.iter().any(|t| t.name == "silence_latents"));
    }
}
