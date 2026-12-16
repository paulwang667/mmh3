//! Render DiT latent from explicit music codes + condition (A/B tests).
//! Usage: render_codes --weights PATH --codes-file FILE --out latent.bin
//!   --caption .. --lyrics .. [--bpm ..] [--keyscale ..] [--timesignature ..]
//!   --duration S --language zxx --seed 42
use mmh3_ace::config::{read_json, DitConfig};
use mmh3_ace::dit_metal::DitMetal;
use mmh3_ace::engine::render_windows;
use mmh3_ace::text::{format_condition_texts, load_hf_tokenizer};
use mmh3_ace::weights::WeightFile;
use mmh3_metal::Device;
use std::path::PathBuf;

fn arg_value(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let root = PathBuf::from(arg_value(&args, "--models-root").unwrap_or_else(|| "ace-music/models".to_owned()));
    let weights = PathBuf::from(arg_value(&args, "--weights").unwrap());
    let codes_text = std::fs::read_to_string(arg_value(&args, "--codes-file").unwrap()).unwrap();
    let codes: Vec<u64> = codes_text
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|s| !s.is_empty())
        .map(|s| s.trim().trim_matches(|c| c == '[' || c == ']'))
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<u64>().unwrap())
        .collect();
    let caption = arg_value(&args, "--caption").unwrap_or_default();
    let lyrics = match arg_value(&args, "--lyrics-file") {
        Some(f) => std::fs::read_to_string(&f).unwrap_or_default(),
        None => arg_value(&args, "--lyrics").unwrap_or_default(),
    };
    let duration: f64 = arg_value(&args, "--duration").and_then(|v| v.parse().ok()).unwrap_or(30.0);
    let seed: u64 = arg_value(&args, "--seed").and_then(|v| v.parse().ok()).unwrap_or(42);
    let language = arg_value(&args, "--language").unwrap_or_else(|| "zxx".to_owned());
    let dit_cfg = DitConfig::parse(&read_json(&root.join("dit/config.json")).unwrap()).unwrap();
    let dit_tok = load_hf_tokenizer(&root.join("dit/tokenizer/tokenizer.json")).unwrap();
    let (prompt_text, lyric_text) = format_condition_texts(
        &caption,
        &lyrics,
        arg_value(&args, "--bpm").as_deref(),
        arg_value(&args, "--timesignature").as_deref(),
        arg_value(&args, "--keyscale").as_deref(),
        duration,
        &language,
    );
    let mut prompt_ids: Vec<u64> = dit_tok.encode(&prompt_text).iter().map(|&i| i as u64).collect();
    prompt_ids.truncate(512);
    let mut lyric_ids: Vec<u64> = dit_tok.encode(&lyric_text).iter().map(|&i| i as u64).collect();
    lyric_ids.truncate(2048);
    let device = Device::shared().unwrap();
    let dit = DitMetal::open(device, &weights, dit_cfg.clone()).unwrap();
    let prompt_h = dit.encode_text(0, &prompt_ids).unwrap();
    let lyric_h = dit.encode_text(1, &lyric_ids).unwrap();
    let dw = WeightFile::open(&weights).unwrap();
    let silence = dw.f32_tensor("silence_latents").unwrap();
    let latent = render_windows(&dit, &codes, &silence, &prompt_h, &lyric_h, seed, 16, dit_cfg.sampler.shift as f32).unwrap();
    let out = arg_value(&args, "--out").unwrap();
    let mut bytes = Vec::with_capacity(latent.len() * 4);
    for v in &latent {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(&out, bytes).unwrap();
    eprintln!("wrote {out}: {} frames from {} codes via {}", latent.len() / 128, codes.len(), weights.display());
}
