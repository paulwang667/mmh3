//! Decode a latent slice with configurable chunking for artifact tests.
//! Usage: decoder_probe --latent file.bin --start F --frames N --chunk C --overlap O --out file.wav [--raw file.f32] [--pool-mib N]
use mmh3_ace::config::{read_json, DecoderConfig};
use mmh3_ace::decoder_metal::SpecDecoderMetal;
use mmh3_metal::Device;
use std::io::Write;
use std::path::PathBuf;

fn arg_value(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn write_wav_pcm16(path: &str, interleaved: &[f32], sample_rate: u32, channels: u16) {
    let mut out = Vec::new();
    let data_len = (interleaved.len() * 2) as u32;
    let byte_rate = sample_rate * channels as u32 * 2;
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&(channels * 2).to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for v in interleaved {
        let s = (v.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        out.extend_from_slice(&s.to_le_bytes());
    }
    let mut f = std::fs::File::create(path).unwrap();
    f.write_all(&out).unwrap();
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let root = PathBuf::from(arg_value(&args, "--models-root").unwrap_or_else(|| "ace-music/models".to_owned()));
    let latent_path = arg_value(&args, "--latent").unwrap();
    let start: usize = arg_value(&args, "--start").and_then(|v| v.parse().ok()).unwrap_or(0);
    let frames: usize = arg_value(&args, "--frames").and_then(|v| v.parse().ok()).unwrap_or(256);
    let chunk: usize = arg_value(&args, "--chunk").and_then(|v| v.parse().ok()).unwrap_or(128);
    let overlap: usize = arg_value(&args, "--overlap").and_then(|v| v.parse().ok()).unwrap_or(32);
    let out_path = arg_value(&args, "--out").unwrap();
    let bytes = std::fs::read(&latent_path).unwrap();
    let latent: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let slice = &latent[start * 128..(start + frames) * 128];
    let dec_cfg =
        DecoderConfig::parse(&read_json(&root.join("decoder/config.json")).unwrap()).unwrap();
    let device = match arg_value(&args, "--pool-mib") {
        Some(mib) => {
            let bytes = mib.parse::<usize>().unwrap().checked_mul(1 << 20).unwrap();
            Device::with_pool_limit(bytes)
        }
        None => Device::shared(),
    }
    .unwrap();
    let decoder = SpecDecoderMetal::open(
        device.clone(),
        &root.join("decoder/weights.safetensors"),
        dec_cfg.width,
        chunk,
        overlap,
        dec_cfg.samples_per_latent,
    )
    .unwrap();
    let start_time = std::time::Instant::now();
    let wav = decoder.decode(slice).unwrap();
    let elapsed = start_time.elapsed().as_secs_f64();
    eprintln!("decoded {frames} frames chunk={chunk} overlap={overlap}: {} samples in {elapsed:.4}s", wav.len() / 2);
    if std::env::var_os("MMH3_ACE_PROFILE").is_some() {
        eprintln!("Decoder Metal stats {:?}", device.stats());
    }
    if let Some(path) = arg_value(&args, "--raw") {
        let bytes: Vec<_> = wav.iter().flat_map(|s| s.to_le_bytes()).collect();
        std::fs::write(path, bytes).unwrap();
    }
    write_wav_pcm16(&out_path, &wav, 48000, 2);
}
