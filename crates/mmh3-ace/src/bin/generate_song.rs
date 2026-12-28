//! Formal song generation: staged LM (sampling defaults, natural
//! stops) -> windowed DiT rendering -> Metal spectral decode ->
//! 48 kHz stereo WAV.
//!
//! Checkpoints: the rendered latent is written to `<out>.latent.bin`
//! and the LM result (codes + condition) to `<out>.session.json`.
//! Re-decode from latent with `--latent-in`; re-render+decode from
//! codes with `--session-in` (skips the LM stages entirely).
//!
//! Usage: generate_song --models-root ace-music/models --out song.wav
//!   --caption "..." --lyrics "..." [--lyrics-file F] [--duration 30]
//!   [--no-abc] [--bpm 120] [--keyscale "C major"] [--timesignature "4/4"]
//!   [--seed 42] [--nfe 16] [--greedy] [--dspark | --dspark-light]
//!   [--serial] [--latent-in F] [--latent-out F] [--session-in F] [--session-out F]

use mmh3_ace::engine::{Condition, SongOptions, SongTokens};
use mmh3_ace::pipeline::{self, Renderer, dit_language};
use mmh3_core::json::Value;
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

fn write_f32_bin(path: &str, data: &[f32]) {
    let mut out = Vec::with_capacity(data.len() * 4);
    for v in data {
        out.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(path, out).unwrap();
}

fn read_f32_bin(path: &str) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap();
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn opt_str(v: &Option<String>) -> String {
    match v {
        Some(s) => format!("\"{}\"", json_escape(s)),
        None => "null".to_owned(),
    }
}

fn write_session(path: &str, codes: &[u64], cond: &Condition, language: &str, seed: u64, plan: &str) {
    let mut codes_s = String::with_capacity(codes.len() * 6);
    for (i, c) in codes.iter().enumerate() {
        if i > 0 {
            codes_s.push(',');
        }
        codes_s.push_str(&c.to_string());
    }
    let text = format!(
        "{{\n\"codes\": [{codes_s}],\n\"caption\": \"{}\",\n\"lyrics\": \"{}\",\n\"bpm\": {},\n\"keyscale\": {},\n\"timesignature\": {},\n\"duration_seconds\": {},\n\"language\": \"{}\",\n\"seed\": {},\n\"plan\": \"{}\"\n}}\n",
        json_escape(&cond.caption),
        json_escape(&cond.lyrics),
        opt_str(&cond.bpm),
        opt_str(&cond.keyscale),
        opt_str(&cond.timesignature),
        cond.duration_seconds,
        json_escape(language),
        seed,
        json_escape(plan),
    );
    std::fs::write(path, text).unwrap();
}

fn load_session(path: &str) -> (Vec<u64>, Condition, u64) {
    let text = std::fs::read_to_string(path).unwrap();
    let v = mmh3_core::json::parse(&text).unwrap();
    let get_str = |k: &str| -> String {
        v.get(k).and_then(Value::as_str).unwrap_or_default().to_owned()
    };
    let get_opt = |k: &str| -> Option<String> {
        v.get(k).and_then(Value::as_str).map(|s| s.to_owned())
    };
    let codes_arr = v.get("codes").and_then(Value::as_array).expect("session codes");
    let codes: Vec<u64> = codes_arr.iter().map(|c| c.as_u64().expect("code") ).collect();
    let cond = Condition {
        caption: get_str("caption"),
        lyrics: get_str("lyrics"),
        duration_seconds: v.get("duration_seconds").and_then(Value::as_f64).unwrap_or(30.0),
        bpm: get_opt("bpm"),
        timesignature: get_opt("timesignature"),
        keyscale: get_opt("keyscale"),
        language: Some(get_str("language")),
    };
    let seed = v.get("seed").and_then(Value::as_u64).unwrap_or(42);
    (codes, cond, seed)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let root = PathBuf::from(
        arg_value(&args, "--models-root").unwrap_or_else(|| "ace-music/models".to_owned()),
    );
    let out_path =
        arg_value(&args, "--out").unwrap_or_else(|| "ace-music/songs/song.wav".to_owned());
    let opts = SongOptions {
        arrangement: None,
        caption: arg_value(&args, "--caption").unwrap_or_else(|| "test caption solo piano".to_owned()),
        lyrics: match arg_value(&args, "--lyrics-file") {
            Some(f) => std::fs::read_to_string(&f).unwrap_or_else(|_| "la la la".to_owned()),
            None => arg_value(&args, "--lyrics").unwrap_or_else(|| "la la la".to_owned()),
        },
        duration: arg_value(&args, "--duration").and_then(|v| v.parse().ok()),
        abc: !args.iter().any(|a| a == "--no-abc"),
        seed: arg_value(&args, "--seed").and_then(|v| v.parse().ok()).unwrap_or(42),
        bpm: arg_value(&args, "--bpm"),
        keyscale: arg_value(&args, "--keyscale"),
        timesignature: arg_value(&args, "--timesignature"),
        greedy: args.iter().any(|a| a == "--greedy"),
        dspark: args.iter().any(|a| a == "--dspark" || a == "--dspark-light"),
        temp_override: arg_value(&args, "--temperature").and_then(|v| v.parse().ok()),
        top_p_override: arg_value(&args, "--top-p").and_then(|v| v.parse().ok()),
    };
    let nfe: usize = arg_value(&args, "--nfe").and_then(|v| v.parse().ok()).unwrap_or(16);
    let latent_in = arg_value(&args, "--latent-in");
    let session_in = arg_value(&args, "--session-in");
    let latent_out =
        arg_value(&args, "--latent-out").unwrap_or_else(|| format!("{out_path}.latent.bin"));
    let session_out =
        arg_value(&args, "--session-out").unwrap_or_else(|| format!("{out_path}.session.json"));
    let light = args.iter().any(|a| a == "--dspark-light");
    let start = std::time::Instant::now();
    let checkpoint = |tokens: &SongTokens| -> Result<(), String> {
        eprintln!(
            "LM done in {:.1}s: {} music codes; condition duration={}s bpm={:?} key={:?} ts={:?} lang={:?}",
            start.elapsed().as_secs_f32(),
            tokens.codes.len(),
            tokens.condition.duration_seconds,
            tokens.condition.bpm,
            tokens.condition.keyscale,
            tokens.condition.timesignature,
            tokens.condition.language
        );
        eprintln!("plan:\n{}", tokens.plan);
        if let Some(abc) = &tokens.abc {
            eprintln!("abc chars: {}", abc.chars().count());
        }
        let language = dit_language(&tokens.condition.language, &tokens.condition.lyrics);
        write_session(&session_out, &tokens.codes, &tokens.condition, &language, opts.seed, &tokens.plan);
        eprintln!("wrote session checkpoint {session_out}");

        Ok(())
    };
    let mut wav = Vec::new();
    if latent_in.is_none() && session_in.is_none() && !args.iter().any(|a| a == "--serial") {
        let latent = pipeline::run(&root, &opts, light, nfe, checkpoint, |pcm| {
            wav.extend_from_slice(pcm);
            Ok(())
        })
        .unwrap();
        write_f32_bin(&latent_out, &latent);
        eprintln!("wrote latent checkpoint {latent_out}");
    } else {
        let device = Device::shared().unwrap();
        let latent = if let Some(path) = latent_in {
            read_f32_bin(&path)
        } else {
            let (codes, cond, seed) = if let Some(path) = session_in {
                load_session(&path)
            } else {
                let tokens =
                    pipeline::plan_and_sample(&root, device.clone(), &opts, light, None).unwrap();
                checkpoint(&tokens).unwrap();
                (tokens.codes, tokens.condition, opts.seed)
            };
            let dit_t = std::time::Instant::now();
            let mut latent = Vec::new();
            let renderer = Renderer::open(&root, device.clone(), &cond, seed, nfe).unwrap();
            renderer.append(&codes, &mut latent).unwrap();
            eprintln!(
                "DiT done in {:.1}s: {} latent frames",
                dit_t.elapsed().as_secs_f32(),
                latent.len() / 128
            );
            write_f32_bin(&latent_out, &latent);
            eprintln!("wrote latent checkpoint {latent_out}");
            latent
        };
        let dec_t = std::time::Instant::now();
        let decoder = pipeline::open_decoder(&root, device).unwrap();
        wav = decoder.decode(&latent).unwrap();
        eprintln!("Decode done in {:.1}s", dec_t.elapsed().as_secs_f32());
    }
    eprintln!(
        "Generation done in {:.3}s: {} samples ({:.2}s) peak={:.4}",
        start.elapsed().as_secs_f64(),
        wav.len() / 2,
        wav.len() as f32 / 96000.0,
        wav.iter().fold(0.0f32, |m, v| m.max(v.abs()))
    );
    write_wav_pcm16(&out_path, &wav, 48000, 2);
    eprintln!("wrote {out_path}");
}
