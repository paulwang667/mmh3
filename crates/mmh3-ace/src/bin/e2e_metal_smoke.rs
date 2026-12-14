//! Metal staged e2e smoke: LM (Metal, plan -> abc -> music) ->
//! DiT (Metal, AB3) -> spectral decode (Metal) -> 48 kHz stereo WAV.
//! Stages run sequentially with residency drops: LM weights are
//! released before the DiT is uploaded, DiT before the decoder.

use mmh3_ace::config::{read_json, DecoderConfig, DitConfig, LmTextConfig, LoopConfig};
use mmh3_ace::decoder_metal::SpecDecoderMetal;
use mmh3_ace::dit_cpu::{flow_sample, seeded_noise};
use mmh3_ace::dit_metal::DitMetal;
use mmh3_ace::generate::{pick, pick_greedy, Rng, Sampling, STOP_IDS, THINK_END_ID, THINK_START_ID};
use mmh3_ace::lm::{InjectionWeights, InitialStateTable, LoopBoundary, Stage};
use mmh3_ace::lm_metal::LmMetal;
use mmh3_ace::text::{build_chat_prompt, format_condition_texts, load_hf_tokenizer};
use mmh3_ace::weights::WeightFile;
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

struct MetalSession<'a> {
    lm: &'a mut LmMetal,
    boundary: &'a mut LoopBoundary,
    table: &'a InitialStateTable,
    bounds: (u64, u64, u64, u64),
    position: usize,
}

impl<'a> MetalSession<'a> {
    fn generate(
        &mut self,
        prompt_new: &[u64],
        history: &[u64],
        cap: usize,
        stage: Stage,
        sampling: &Sampling,
        stops: &[u64],
        greedy: bool,
        seed: u64,
    ) -> Vec<u64> {
        let mut hidden = None;
        for &tok in prompt_new {
            hidden = Some(
                self.lm
                    .forward_hidden(self.position, tok, self.boundary, self.table)
                    .unwrap(),
            );
            self.position += 1;
        }
        let mut hidden = hidden.expect("empty prefill at session start");
        let mut rng = Rng::new(seed);
        let mut hist: Vec<u64> = history.to_vec();
        let mut generated = Vec::new();
        loop {
            let logits = self.lm.logits(&hidden).unwrap();
            let token = if greedy {
                pick_greedy(&logits, stage, self.bounds, stops, &hist, sampling.penalty, sampling.window)
            } else {
                pick(&logits, stage, self.bounds, stops, &hist, sampling, &mut rng)
            };
            generated.push(token);
            hist.push(token);
            if stops.contains(&token) || generated.len() >= cap {
                break;
            }
            hidden = self
                .lm
                .forward_hidden(self.position, token, self.boundary, self.table)
                .unwrap();
            self.position += 1;
        }
        generated
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let root = PathBuf::from(
        arg_value(&args, "--models-root").unwrap_or_else(|| "ace-music/models".to_owned()),
    );
    let out_path =
        arg_value(&args, "--out").unwrap_or_else(|| "ace-music/songs/smoke_metal.wav".to_owned());
    let caption =
        arg_value(&args, "--caption").unwrap_or_else(|| "test caption solo piano".to_owned());
    let lyrics = arg_value(&args, "--lyrics").unwrap_or_else(|| "la la la".to_owned());
    let seed: u64 = arg_value(&args, "--seed").and_then(|v| v.parse().ok()).unwrap_or(42);
    let greedy = args.iter().any(|a| a == "--greedy");
    let plan_cap: usize = arg_value(&args, "--plan-cap").and_then(|v| v.parse().ok()).unwrap_or(16);
    let abc_cap: usize = arg_value(&args, "--abc-cap").and_then(|v| v.parse().ok()).unwrap_or(16);
    let music_cap: usize =
        arg_value(&args, "--music-tokens").and_then(|v| v.parse().ok()).unwrap_or(24);
    let steps: usize = arg_value(&args, "--steps").and_then(|v| v.parse().ok()).unwrap_or(16);

    let lm_cfg =
        LmTextConfig::parse(&read_json(&root.join("lm/config.json")).unwrap()).unwrap();
    let loop_cfg =
        LoopConfig::parse(&read_json(&root.join("lm/loop/config.json")).unwrap()).unwrap();
    let lm_tok = load_hf_tokenizer(&root.join("lm/tokenizer.json")).unwrap();
    let chat = build_chat_prompt(&caption, &lyrics);
    let prompt_ids: Vec<u64> = lm_tok.encode(&chat).iter().map(|&i| i as u64).collect();
    eprintln!("prompt tokens: {}", prompt_ids.len());

    let device = Device::shared().unwrap();
    let lm_t = std::time::Instant::now();
    // --- LM stage (resident, then dropped) ---
    let codes: Vec<u64> = {
        let mut lm = LmMetal::open(
            device.clone(),
            &root.join("lm/model.safetensors"),
            lm_cfg.clone(),
            &loop_cfg,
            loop_cfg.depth,
        )
        .unwrap();
        let inj =
            InjectionWeights::load(&root.join("lm/loop/weights.safetensors")).unwrap();
        let mut boundary = LoopBoundary::new(inj, Some(loop_cfg.ortho_eps));
        let table = InitialStateTable::new(2048, 24576, 42);
        let mut session = MetalSession {
            lm: &mut lm,
            boundary: &mut boundary,
            table: &table,
            bounds: lm_cfg.stage_bounds(),
            position: 0,
        };
        let sampling = |stage: Stage| {
            if greedy {
                Sampling::greedy()
            } else {
                Sampling::defaults(stage)
            }
        };
        let plan_stops = [STOP_IDS[0], STOP_IDS[1], THINK_END_ID];
        let plan_ids = session.generate(
            &prompt_ids,
            &[],
            plan_cap,
            Stage::Plan,
            &sampling(Stage::Plan),
            &plan_stops,
            greedy,
            seed,
        );
        eprintln!(
            "plan ids ({}): {:?}",
            plan_ids.len(),
            &plan_ids[..plan_ids.len().min(8)]
        );
        let abc_ids = session.generate(
            &[THINK_START_ID],
            &plan_ids,
            abc_cap,
            Stage::Abc,
            &sampling(Stage::Abc),
            &STOP_IDS,
            greedy,
            seed + 1,
        );
        eprintln!(
            "abc ids ({}): {:?}",
            abc_ids.len(),
            &abc_ids[..abc_ids.len().min(8)]
        );
        let music_ids = session.generate(
            &[THINK_END_ID],
            &abc_ids,
            music_cap,
            Stage::Music,
            &sampling(Stage::Music),
            &STOP_IDS,
            greedy,
            seed + 2,
        );
        let (first, last, _, _) = lm_cfg.stage_bounds();
        let codes: Vec<u64> = music_ids
            .iter()
            .filter(|&&id| (first..=last).contains(&id))
            .map(|id| id - first)
            .collect();
        eprintln!(
            "music ids ({}), codes ({}): {:?}",
            music_ids.len(),
            codes.len(),
            &codes[..codes.len().min(8)]
        );
        assert!(!codes.is_empty(), "no music codes generated");
        codes
        // lm dropped here: device buffers released before DiT upload.
    };

    eprintln!("LM stage: {:.1}s", lm_t.elapsed().as_secs_f32());
    let dit_t = std::time::Instant::now();
    // --- DiT stage (Metal) ---
    let dit_cfg = DitConfig::parse(&read_json(&root.join("dit/config.json")).unwrap()).unwrap();
    let dit_tok = load_hf_tokenizer(&root.join("dit/tokenizer/tokenizer.json")).unwrap();
    let duration = codes.len() as f64 / 25.0;
    let (prompt_text, lyric_text) = format_condition_texts(
        &caption,
        &lyrics,
        Some("120"),
        Some("4/4"),
        Some("C major"),
        duration,
        "en",
    );
    let mut prompt_ids_d: Vec<u64> =
        dit_tok.encode(&prompt_text).iter().map(|&i| i as u64).collect();
    prompt_ids_d.truncate(512);
    let mut lyric_ids_d: Vec<u64> =
        dit_tok.encode(&lyric_text).iter().map(|&i| i as u64).collect();
    lyric_ids_d.truncate(2048);
    eprintln!(
        "dit prompt tokens={} lyric tokens={}",
        prompt_ids_d.len(),
        lyric_ids_d.len()
    );

    let latent: Vec<f32> = {
        let dit_path = {
            let int8 = root.join("dit/weights_int8.safetensors");
            if int8.is_file() { int8 } else { root.join("dit/weights.safetensors") }
        };
        let dit = DitMetal::open(device.clone(), &dit_path, dit_cfg.clone()).unwrap();
        let prompt_h = dit.encode_text(0, &prompt_ids_d).unwrap();
        let lyric_h = dit.encode_text(1, &lyric_ids_d).unwrap();
        let dw = WeightFile::open(&dit_path).unwrap();
        let silence = dw.f32_tensor("silence_latents").unwrap();
        let frames = codes.len();
        let mut source = vec![0.0f32; frames * 128];
        for i in 0..frames {
            let src_row = (i % 10000) * 128;
            source[i * 128..(i + 1) * 128].copy_from_slice(&silence[src_row..src_row + 128]);
        }
        let noise = seeded_noise(frames, seed);
        let mask = vec![1u64; frames];
        let mut predict = |x0: &[f32], eps: &[f32], t: f32| -> Vec<f32> {
            let state: Vec<f32> = x0
                .iter()
                .zip(eps)
                .map(|(a, b)| (1.0 - t) * a + t * b)
                .collect();
            dit.forward(&state, &source, &mask, &codes, t, &prompt_h, &lyric_h)
                .unwrap()
        };
        let latent = flow_sample("ab3", &mut predict, &noise, steps, dit_cfg.sampler.shift as f32);
        eprintln!(
            "dit latent frames={frames} norm={:.3}",
            latent.iter().map(|v| v * v).sum::<f32>().sqrt()
        );
        latent
    };

    eprintln!("DiT stage: {:.1}s", dit_t.elapsed().as_secs_f32());
    let dec_t = std::time::Instant::now();
    // --- Decode stage (Metal spec decoder; DiT already dropped) ---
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
        "wav samples={} peak={:.4}",
        wav.len() / 2,
        wav.iter().fold(0.0f32, |m, v| m.max(v.abs()))
    );
    eprintln!("Decode stage: {:.1}s", dec_t.elapsed().as_secs_f32());
    write_wav_pcm16(&out_path, &wav, 48000, 2);
    eprintln!("wrote {out_path}");
}
