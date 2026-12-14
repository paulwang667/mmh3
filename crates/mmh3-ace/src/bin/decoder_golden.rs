//! Decoder parity probe: latent .bin in, interleaved stereo wav .bin out.

use mmh3_ace::config::{read_json, DecoderConfig};
use mmh3_ace::decoder_cpu::SpecDecoder;
use std::path::PathBuf;

fn arg_value(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let models = PathBuf::from(arg_value(&args, "--models").expect("--models required"));
    let latent_path = arg_value(&args, "--latent").expect("--latent required");
    let out_path = arg_value(&args, "--out").unwrap_or_else(|| "decoder_rust.bin".to_owned());

    let cfg = DecoderConfig::parse(&read_json(&models.join("config.json")).unwrap()).unwrap();
    let decoder = SpecDecoder::open(
        &models.join("weights.safetensors"),
        cfg.width,
        cfg.chunk_frames,
        cfg.chunk_overlap,
        cfg.samples_per_latent,
    )
    .unwrap();
    let bytes = std::fs::read(&latent_path).unwrap();
    let latent: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let wav = decoder.decode(&latent).unwrap();
    let mut out = Vec::with_capacity(wav.len() * 4);
    for v in &wav {
        out.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(&out_path, out).unwrap();
    eprintln!("wrote {out_path}; samples={}", wav.len() / 2);
}
