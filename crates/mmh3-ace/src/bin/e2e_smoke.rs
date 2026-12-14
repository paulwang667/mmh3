//! Staged end-to-end smoke: LM (plan -> abc -> music) -> DiT AB3 ->
//! spectral decode -> 48 kHz stereo WAV. CPU reference path; short
//! caps keep the run tractable (LM ~12 s/token, DiT ~16 forwards).
//!
//! Usage: e2e_smoke --models-root ace-music/models --out song.wav
//!   [--caption ...] [--lyrics ...] [--seed 42] [--greedy]
//!   [--plan-cap 16] [--abc-cap 16] [--music-tokens 24] [--steps 16]

use mmh3_ace::config::{read_json, DecoderConfig, DitConfig, LmTextConfig, LoopConfig};
use mmh3_ace::decoder_cpu::SpecDecoder;
use mmh3_ace::dit_cpu::{encode_text, flow_sample, seeded_noise, DitModel, TowerDims};
use mmh3_ace::generate::{Generator, Sampling, STOP_IDS, THINK_END_ID, THINK_START_ID};
use mmh3_ace::lm::{stage_allows, InjectionWeights, InitialStateTable, LoopBoundary, Stage};
use mmh3_ace::lm_cpu::LmCpu;
use mmh3_ace::text::{build_chat_prompt, format_condition_texts, load_hf_tokenizer};
use mmh3_ace::weights::WeightFile;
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
    let root = PathBuf::from(
        arg_value(&args, "--models-root").unwrap_or_else(|| "ace-music/models".to_owned()),
    );
    let out_path = arg_value(&args, "--out").unwrap_or_else(|| "ace-music/songs/smoke.wav".to_owned());
    let caption = arg_value(&args, "--caption").unwrap_or_else(|| "test caption solo piano".to_owned());
    let lyrics = arg_value(&args, "--lyrics").unwrap_or_else(|| "la la la".to_owned());
    let seed: u64 = arg_value(&args, "--seed").and_then(|v| v.parse().ok()).unwrap_or(42);
    let greedy = args.iter().any(|a| a == "--greedy");
    let plan_cap: usize = arg_value(&args, "--plan-cap").and_then(|v| v.parse().ok()).unwrap_or(16);
    let abc_cap: usize = arg_value(&args, "--abc-cap").and_then(|v| v.parse().ok()).unwrap_or(16);
    let music_cap: usize = arg_value(&args, "--music-tokens").and_then(|v| v.parse().ok()).unwrap_or(24);
    let steps: usize = arg_value(&args, "--steps").and_then(|v| v.parse().ok()).unwrap_or(16);

    // --- LM stages ---
    let lm_cfg = LmTextConfig::parse(&read_json(&root.join("lm/config.json")).unwrap()).unwrap();
    let loop_cfg = LoopConfig::parse(&read_json(&root.join("lm/loop/config.json")).unwrap()).unwrap();
    let lm_tok = load_hf_tokenizer(&root.join("lm/tokenizer.json")).unwrap();
    let chat = build_chat_prompt(&caption, &lyrics);
    let prompt_ids: Vec<u64> = lm_tok.encode(&chat).iter().map(|&i| i as u64).collect();
    eprintln!("prompt tokens: {}", prompt_ids.len());

    let model = LmCpu::open(&root.join("lm/model.safetensors"), lm_cfg.clone(), &loop_cfg, loop_cfg.depth).unwrap();
    let inj = InjectionWeights::load(&root.join("lm/loop/weights.safetensors")).unwrap();
    let boundary = LoopBoundary::new(inj, Some(loop_cfg.ortho_eps));
    let table = InitialStateTable::new(2048, 24576, 42);
    let mut generator = Generator::new(model, boundary, table, &lm_cfg);

    let sampling = |stage: Stage| {
        if greedy {
            Sampling::greedy()
        } else {
            Sampling::defaults(stage)
        }
    };
    let plan_stops = [STOP_IDS[0], STOP_IDS[1], THINK_END_ID];
    let plan_ids = generator
        .generate(&prompt_ids, &[], plan_cap, Stage::Plan, &sampling(Stage::Plan), &plan_stops, greedy, seed)
        .unwrap();
    eprintln!("plan ids ({}): {:?}", plan_ids.len(), &plan_ids[..plan_ids.len().min(8)]);

    let abc_ids = generator
        .generate(&[THINK_START_ID], &plan_ids, abc_cap, Stage::Abc, &sampling(Stage::Abc), &STOP_IDS, greedy, seed + 1)
        .unwrap();
    eprintln!("abc ids ({}): {:?}", abc_ids.len(), &abc_ids[..abc_ids.len().min(8)]);

    let music_ids = generator
        .generate(&[THINK_END_ID], &abc_ids, music_cap, Stage::Music, &sampling(Stage::Music), &STOP_IDS, greedy, seed + 2)
        .unwrap();
    let (first, last, _, _) = lm_cfg.stage_bounds();
    let codes: Vec<u64> = music_ids
        .iter()
        .filter(|&&id| (first..=last).contains(&id))
        .map(|id| id - first)
        .collect();
    eprintln!("music ids ({}), codes ({}): {:?}", music_ids.len(), codes.len(), &codes[..codes.len().min(8)]);
    assert!(!codes.is_empty(), "no music codes generated");
    let _ = stage_allows(Stage::Music, codes[0] + first, first, last, 248044);

    // --- DiT ---
    let dit_cfg = DitConfig::parse(&read_json(&root.join("dit/config.json")).unwrap()).unwrap();
    let dit_tok = load_hf_tokenizer(&root.join("dit/tokenizer/tokenizer.json")).unwrap();
    let duration = codes.len() as f64 / 25.0;
    let (prompt_text, lyric_text) =
        format_condition_texts(&caption, &lyrics, Some("120"), Some("4/4"), Some("C major"), duration, "en");
    let mut prompt_ids_d: Vec<u64> = dit_tok.encode(&prompt_text).iter().map(|&i| i as u64).collect();
    prompt_ids_d.truncate(512);
    let mut lyric_ids_d: Vec<u64> = dit_tok.encode(&lyric_text).iter().map(|&i| i as u64).collect();
    lyric_ids_d.truncate(2048);
    eprintln!("dit prompt tokens={} lyric tokens={}", prompt_ids_d.len(), lyric_ids_d.len());

    let dit_weights_path = root.join("dit/weights.safetensors");
    let dw = WeightFile::open(&dit_weights_path).unwrap();
    let text_dims = TowerDims::text(&dit_cfg);
    let prompt_h = encode_text(&dw, "prompt_encoder.", &text_dims, &dit_cfg.text_layer_types, &prompt_ids_d).unwrap();
    let lyric_h = encode_text(&dw, "lyrics_encoder.", &text_dims, &dit_cfg.text_layer_types, &lyric_ids_d).unwrap();
    let silence = dw.f32_tensor("silence_latents").unwrap(); // [10000][128] flattened
    let frames = codes.len();
    let mut source = vec![0.0f32; frames * 128];
    for i in 0..frames {
        let src_row = (i % 10000) * 128;
        source[i * 128..(i + 1) * 128].copy_from_slice(&silence[src_row..src_row + 128]);
    }
    let noise = seeded_noise(frames, seed);
    let dit_model = DitModel::open(&dit_weights_path, dit_cfg.clone()).unwrap();
    let mask = vec![1u64; frames];
    let codes_ref = &codes;
    let source_ref = &source;
    let prompt_ref = &prompt_h;
    let lyric_ref = &lyric_h;
    let mask_ref = &mask;
    let mut predict = |x0: &[f32], eps: &[f32], t: f32| -> Vec<f32> {
        let state: Vec<f32> = x0
            .iter()
            .zip(eps)
            .map(|(a, b)| (1.0 - t) * a + t * b)
            .collect();
        dit_model
            .forward(&state, source_ref, mask_ref, codes_ref, t, prompt_ref, lyric_ref)
            .unwrap()
    };
    let latent = flow_sample("ab3", &mut predict, &noise, steps, dit_cfg.sampler.shift as f32);
    eprintln!("dit latent frames={frames} norm={:.3}", latent.iter().map(|v| v * v).sum::<f32>().sqrt());

    // --- Decode ---
    let dec_cfg = DecoderConfig::parse(&read_json(&root.join("decoder/config.json")).unwrap()).unwrap();
    let decoder = SpecDecoder::open(
        &root.join("decoder/weights.safetensors"),
        dec_cfg.width,
        dec_cfg.chunk_frames,
        dec_cfg.chunk_overlap,
        dec_cfg.samples_per_latent,
    )
    .unwrap();
    let wav = decoder.decode(&latent).unwrap();
    eprintln!("wav samples={} peak={:.4}", wav.len() / 2, wav.iter().fold(0.0f32, |m, v| m.max(v.abs())));
    write_wav_pcm16(&out_path, &wav, 48000, 2);
    eprintln!("wrote {out_path}");
}
