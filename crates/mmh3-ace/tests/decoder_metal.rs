//! Metal decoder vs official golden wav (macOS only).

#![cfg(target_os = "macos")]

use mmh3_ace::config::{read_json, DecoderConfig};
use mmh3_ace::decoder_metal::SpecDecoderMetal;
use mmh3_metal::Device;
use std::path::{Path, PathBuf};

fn ace_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("MMH3_ACE_MODELS") {
        return PathBuf::from(dir).parent().unwrap().to_path_buf();
    }
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../ace-music")
}

fn read_f32(path: &Path) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap();
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn cos(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    dot / (na * nb + 1e-12)
}

#[test]
fn metal_decoder_matches_official_wav() {
    let ace = ace_dir();
    let latent_path = ace.join("decoder_latent.bin");
    let official_path = ace.join("decoder_official.bin");
    if !latent_path.is_file() || !official_path.is_file() {
        return;
    }
    let models = ace.join("models");
    let cfg = DecoderConfig::parse(&read_json(&models.join("decoder/config.json")).unwrap()).unwrap();
    let decoder = SpecDecoderMetal::open(
        Device::shared().unwrap(),
        &models.join("decoder/weights.safetensors"),
        cfg.width,
        cfg.chunk_frames,
        cfg.chunk_overlap,
        cfg.samples_per_latent,
    )
    .unwrap();
    let latent = read_f32(&latent_path);
    let official = read_f32(&official_path);
    let wav = decoder.decode(&latent).unwrap();
    assert_eq!(wav.len(), official.len());
    let c = cos(&wav, &official);
    assert!(c > 0.9999, "wav cos={c}");
    let maxdiff = wav
        .iter()
        .zip(&official)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(maxdiff < 5e-3, "maxdiff={maxdiff}");
}
