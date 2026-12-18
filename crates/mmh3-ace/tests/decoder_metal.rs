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

// Decode the same windows independently, without trimming the network.
// The last window moves back from the regular hop, making its overlap
// substantially larger than the configured odd overlap.
#[test]
fn trimmed_chunks_match_independently_decoded_windows() {
    let ace = ace_dir();
    let path = ace.join("decoder_latent.bin");
    let weights = ace.join("models/decoder/weights.safetensors");
    if !path.is_file() || !weights.is_file() {
        return;
    }
    let source = read_f32(&path);
    let latent: Vec<_> = source.iter().copied().cycle().take(21 * 128).collect();
    let decoder = SpecDecoderMetal::open(Device::shared().unwrap(), &weights, 128, 12, 5, 1920).unwrap();
    let combined = decoder.decode(&latent).unwrap();
    let mut expected = Vec::new();
    for (start, from, to) in [(0, 0, 10), (7, 3, 10), (9, 8, 12)] {
        let whole = decoder.decode(&latent[start * 128..(start + 12) * 128]).unwrap();
        expected.extend_from_slice(&whole[from * 3840..to * 3840]);
    }
    assert_eq!(combined.len(), 21 * 3840);
    assert_eq!(combined.len(), expected.len());
    for (i, (a, b)) in combined.iter().zip(expected).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "interleaved sample {i}");
    }
}
