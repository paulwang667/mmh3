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
//!   [--latent-in F] [--latent-out F] [--session-in F] [--session-out F]

use mmh3_ace::config::{read_json, DecoderConfig, DitConfig, LmTextConfig, LoopConfig};
use mmh3_ace::decoder_metal::SpecDecoderMetal;
use mmh3_ace::dit_metal::DitMetal;
use mmh3_ace::engine::{generate_tokens, render_windows, Condition, SongOptions};
use mmh3_ace::lm_metal::LmMetal;
use mmh3_ace::text::{format_condition_texts, load_hf_tokenizer};
use mmh3_ace::weights::WeightFile;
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

fn dit_language(planned: &Option<String>, lyrics: &str) -> String {
    const KNOWN: [&str; 12] = [
        "en", "zh", "yue", "ja", "ko", "es", "fr", "de", "it", "pt", "ru", "ar",
    ];
    if let Some(l) = planned {
        let l = l.trim().to_lowercase();
        if KNOWN.contains(&l.as_str()) {
            return l;
        }
    }
    if lyrics.chars().any(|c| ('\u{4e00}'..='\u{9fff}').contains(&c)) {
        "zh".to_owned()
    } else if lyrics.chars().any(|c| c.is_alphabetic()) {
        "en".to_owned()
    } else {
        "zxx".to_owned()
    }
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

fn dit_render(
    device: &Device,
    root: &PathBuf,
    codes: &[u64],
    cond: &Condition,
    seed: u64,
    nfe: usize,
) -> Vec<f32> {
    let dit_cfg = DitConfig::parse(&read_json(&root.join("dit/config.json")).unwrap()).unwrap();
    let dit_tok = load_hf_tokenizer(&root.join("dit/tokenizer/tokenizer.json")).unwrap();
    let language = dit_language(&cond.language, &cond.lyrics);
    let (prompt_text, lyric_text) = format_condition_texts(
        &cond.caption,
        &cond.lyrics,
        cond.bpm.as_deref(),
        cond.timesignature.as_deref(),
        cond.keyscale.as_deref(),
        cond.duration_seconds,
        &language,
    );
    let mut prompt_ids: Vec<u64> = dit_tok.encode(&prompt_text).iter().map(|&i| i as u64).collect();
    prompt_ids.truncate(512);
    let mut lyric_ids: Vec<u64> = dit_tok.encode(&lyric_text).iter().map(|&i| i as u64).collect();
    lyric_ids.truncate(2048);
    eprintln!(
        "dit tokens: prompt={} lyric={} lang={language}",
        prompt_ids.len(),
        lyric_ids.len()
    );
    let int8 = root.join("dit/weights_int8.safetensors");
    let dit_path = if int8.is_file() {
        int8
    } else {
        root.join("dit/weights.safetensors")
    };
    let dit = DitMetal::open(device.clone(), &dit_path, dit_cfg.clone()).unwrap();
    let prompt_h = dit.encode_text(0, &prompt_ids).unwrap();
    let lyric_h = dit.encode_text(1, &lyric_ids).unwrap();
    let dw = WeightFile::open(&dit_path).unwrap();
    let silence = dw.f32_tensor("silence_latents").unwrap();
    render_windows(&dit, codes, &silence, &prompt_h, &lyric_h, seed, nfe, dit_cfg.sampler.shift as f32)
        .unwrap()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let root = PathBuf::from(
        arg_value(&args, "--models-root").unwrap_or_else(|| "ace-music/models".to_owned()),
    );
    let out_path =
        arg_value(&args, "--out").unwrap_or_else(|| "ace-music/songs/song.wav".to_owned());
    let opts = SongOptions {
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
    let device = Device::shared().unwrap();

    let latent: Vec<f32> = if let Some(path) = &latent_in {
        let latent = read_f32_bin(path);
        eprintln!("loaded latent {} frames from {path}", latent.len() / 128);
        latent
    } else if let Some(path) = &session_in {
        let (codes, cond, seed) = load_session(path);
        eprintln!("loaded session: {} codes from {path}", codes.len());
        let dit_t = std::time::Instant::now();
        let latent = dit_render(&device, &root, &codes, &cond, seed, nfe);
        eprintln!(
            "DiT done in {:.1}s: {} latent frames",
            dit_t.elapsed().as_secs_f32(),
            latent.len() / 128
        );
        write_f32_bin(&latent_out, &latent);
        eprintln!("wrote latent checkpoint {latent_out}");
        latent
    } else {
        let lm_cfg =
            LmTextConfig::parse(&read_json(&root.join("lm/config.json")).unwrap()).unwrap();
        let loop_cfg =
            LoopConfig::parse(&read_json(&root.join("lm/loop/config.json")).unwrap()).unwrap();
        let lm_tok = load_hf_tokenizer(&root.join("lm/tokenizer.json")).unwrap();

        // --- LM stages ---
        let lm_t = std::time::Instant::now();
        let tokens = {
            let mut lm = LmMetal::open(
                device.clone(),
                &root.join("lm/model.safetensors"),
                lm_cfg.clone(),
                &loop_cfg,
                loop_cfg.depth,
            )
            .unwrap();
            let bounds = lm_cfg.music_token_range();
            let mut drafter = if opts.dspark {
                let light = args.iter().any(|a| a == "--dspark-light");
                use mmh3_ace::drafter_metal::DrafterMetal;
                let open = if light { DrafterMetal::open_light } else { DrafterMetal::open };
                Some(
                    open(
                        device.clone(),
                        &root.join("drafter/model.safetensors"),
                        &root.join("lm/model.safetensors"),
                    )
                    .unwrap(),
                )
            } else {
                None
            };
            let tokens = generate_tokens(&mut lm, drafter.as_mut(), &lm_tok, bounds, &opts).unwrap();
            let shown = tokens.codes.len().min(16);
            eprintln!("music codes ({} total, first {shown}): {:?}", tokens.codes.len(), &tokens.codes[..shown]);
            tokens
            // lm dropped before DiT upload.
        };
        eprintln!(
            "LM done in {:.1}s: {} music codes; condition duration={}s bpm={:?} key={:?} ts={:?} lang={:?}",
            lm_t.elapsed().as_secs_f32(),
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

        // --- DiT windowed render ---
        let dit_t = std::time::Instant::now();
        let latent = dit_render(&device, &root, &tokens.codes, &tokens.condition, opts.seed, nfe);
        eprintln!(
            "DiT done in {:.1}s: {} latent frames",
            dit_t.elapsed().as_secs_f32(),
            latent.len() / 128
        );
        write_f32_bin(&latent_out, &latent);
        eprintln!("wrote latent checkpoint {latent_out}");
        latent
    };

    // --- Decode ---
    let dec_t = std::time::Instant::now();
    let dec_cfg =
        DecoderConfig::parse(&read_json(&root.join("decoder/config.json")).unwrap()).unwrap();
    let decoder = SpecDecoderMetal::open(
        device.clone(),
        &root.join("decoder/weights.safetensors"),
        dec_cfg.width,
        dec_cfg.chunk_frames,
        dec_cfg.chunk_overlap,
        dec_cfg.samples_per_latent,
    )
    .unwrap();
    let wav = decoder.decode(&latent).unwrap();
    eprintln!(
        "Decode done in {:.1}s: {} samples ({:.2}s) peak={:.4}",
        dec_t.elapsed().as_secs_f32(),
        wav.len() / 2,
        wav.len() as f32 / 2.0 / 48000.0,
        wav.iter().fold(0.0f32, |m, v| m.max(v.abs()))
    );
    write_wav_pcm16(&out_path, &wav, 48000, 2);
    eprintln!("wrote {out_path}");
}
