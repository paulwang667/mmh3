//! Decoder smoke tests: weight-file shape assertions (fast) and the
//! ignored full parity decode (slow on CPU reference).

use mmh3_ace::config::{read_json, DecoderConfig};
use mmh3_ace::decoder_cpu::SpecDecoder;
use std::path::{Path, PathBuf};

fn models_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("MMH3_ACE_MODELS") {
        return PathBuf::from(dir);
    }
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../ace-music/models")
}

#[test]
fn opens_decoder_weights() {
    let root = models_dir();
    let weights = root.join("decoder/weights.safetensors");
    if !weights.is_file() {
        return;
    }
    let cfg = DecoderConfig::parse(&read_json(&root.join("decoder/config.json")).unwrap()).unwrap();
    assert_eq!(cfg.width, 128);
    assert_eq!(cfg.latent_channels, 128);
    assert_eq!(cfg.samples_per_latent, 1920);
    let decoder = SpecDecoder::open(
        &weights,
        cfg.width,
        cfg.chunk_frames,
        cfg.chunk_overlap,
        cfg.samples_per_latent,
    )
    .unwrap();
    assert_eq!(decoder.tensor_count(), 76);
}

#[test]
#[ignore = "slow CPU parity decode; run with --release -- --ignored after ref_decoder.py"]
fn decodes_latent_to_finite_stereo() {
    let root = models_dir();
    let cfg = DecoderConfig::parse(&read_json(&root.join("decoder/config.json")).unwrap()).unwrap();
    let decoder = SpecDecoder::open(
        &root.join("decoder/weights.safetensors"),
        cfg.width,
        cfg.chunk_frames,
        cfg.chunk_overlap,
        cfg.samples_per_latent,
    )
    .unwrap();
    // 4 frames of zeros still exercise every stage (biases path).
    let latent = vec![0.0f32; 4 * 128];
    let wav = decoder.decode(&latent).unwrap();
    assert_eq!(wav.len(), 4 * 1920 * 2);
    assert!(wav.iter().all(|v| v.is_finite()));
}
