//! Bounded ACE pipeline. Only committed music IDs and immutable latent
//! frames cross queues. The Metal buffers stay on their owning devices.
use crate::config::{DecoderConfig, DitConfig, LmTextConfig, LoopConfig, read_json};
use crate::decoder_metal::{DecodeCursor, SpecDecoderMetal};
use crate::dit_cpu::seeded_noise;
use crate::dit_metal::DitMetal;
use crate::engine::{
    CONTEXT, Condition, HOP, MUSIC_TOKEN_RATE_HZ, REDO, SongOptions, SongTokens, WINDOW_FRAMES,
    append_windows, generate_tokens_inner,
};
use crate::lm_metal::LmMetal;
use crate::text::{format_condition_texts, load_hf_tokenizer};
use crate::weights::WeightFile;
use mmh3_metal::Device;
use std::path::Path;
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::time::Instant;

type MR<T> = Result<T, String>;

fn device() -> MR<Device> {
    Device::new().map_err(|e| e.to_string())
}

fn mark(start: Instant, message: std::fmt::Arguments<'_>) {
    if std::env::var_os("MMH3_ACE_PROFILE").is_some() {
        eprintln!(
            "[pipeline +{:.3}s] {message}",
            start.elapsed().as_secs_f64()
        );
    }
}

enum Music {
    Start(Condition),
    LaunchDecoder,
    Codes(Vec<u64>, bool),
}

enum Stable {
    Prepare,
    Frames { frames: Vec<f32>, eof: bool },
}

pub fn plan_and_sample(
    root: &Path,
    device: Device,
    opts: &SongOptions,
    light: bool,
    emit: Option<&mut dyn FnMut(&Condition, u64) -> MR<()>>,
) -> MR<SongTokens> {
    let start = Instant::now();
    let cfg = LmTextConfig::parse(&read_json(&root.join("lm/config.json"))?)?;
    let loops = LoopConfig::parse(&read_json(&root.join("lm/loop/config.json"))?)?;
    let path = root.join("lm/model.safetensors");
    let bounds = cfg.music_token_range();
    let (mut lm, tok) = std::thread::scope(|scope| -> MR<_> {
        let loading = scope.spawn(|| load_hf_tokenizer(&root.join("lm/tokenizer.json")));
        let lm = LmMetal::open_with_plan(device.clone(), &path, cfg, &loops, loops.depth, true)?;
        Ok((
            lm,
            loading
                .join()
                .map_err(|_| "LM tokenizer worker panicked")??,
        ))
    })?;
    let mut drafter = if opts.dspark {
        use crate::drafter_metal::DrafterMetal;
        let open = if light {
            DrafterMetal::open_light
        } else {
            DrafterMetal::open
        };
        Some(open(
            device,
            &root.join("drafter/model.safetensors"),
            &path,
        )?)
    } else {
        None
    };
    mark(start, format_args!("LM loaded"));
    generate_tokens_inner(&mut lm, drafter.as_mut(), &tok, bounds, opts, emit)
}

pub struct Renderer {
    model: DitMetal,
    prompt: Vec<f32>,
    lyric: Vec<f32>,
    silence: Vec<f32>,
    noise: Vec<f32>,
    shift: f32,
    nfe: usize,
}

impl Renderer {
    pub fn open(root: &Path, device: Device, cond: &Condition, seed: u64, nfe: usize) -> MR<Self> {
        let tokenizer = load_hf_tokenizer(&root.join("dit/tokenizer/tokenizer.json"))?;
        Self::with_tokenizer(root, device, cond, seed, nfe, tokenizer)
    }

    fn with_tokenizer(
        root: &Path,
        device: Device,
        cond: &Condition,
        seed: u64,
        nfe: usize,
        tokenizer: mmh3_core::tokenizer::Tokenizer,
    ) -> MR<Self> {
        let cfg = DitConfig::parse(&read_json(&root.join("dit/config.json"))?)?;
        let shift = cfg.sampler.shift as f32;
        let int8 = root.join("dit/weights_int8.safetensors");
        let path = if int8.is_file() {
            int8
        } else {
            root.join("dit/weights.safetensors")
        };
        let language = dit_language(&cond.language, &cond.lyrics);
        let (p, l) = format_condition_texts(
            &cond.caption,
            &cond.lyrics,
            cond.bpm.as_deref(),
            cond.timesignature.as_deref(),
            cond.keyscale.as_deref(),
            cond.duration_seconds,
            &language,
        );
        let encode = |text: &str, n| {
            tokenizer
                .encode(text)
                .into_iter()
                .take(n)
                .map(u64::from)
                .collect::<Vec<_>>()
        };
        let prompt_ids = encode(&p, 512);
        let lyric_ids = encode(&l, 2048);
        drop(tokenizer);
        if std::env::var_os("MMH3_ACE_PROFILE").is_some() {
            eprintln!(
                "DiT Metal tensor ops={} INT8={} prompt={} lyric={}",
                device.supports_tensor_ops(),
                path.ends_with("weights_int8.safetensors"),
                prompt_ids.len(),
                lyric_ids.len()
            );
        }
        let mut model = DitMetal::open(device, &path, cfg)?;
        let prompt = model.encode_text(0, &prompt_ids)?;
        let lyric = model.encode_text(1, &lyric_ids)?;
        model.release_text_towers();
        let silence = WeightFile::open(&path)?.f32_tensor("silence_latents")?;
        Ok(Self {
            model,
            prompt,
            lyric,
            silence,
            noise: seeded_noise(WINDOW_FRAMES, seed),
            shift,
            nfe,
        })
    }

    pub fn append(&self, codes: &[u64], latent: &mut Vec<f32>) -> MR<()> {
        append_windows(
            &self.model,
            codes,
            &self.silence,
            &self.prompt,
            &self.lyric,
            &self.noise,
            self.nfe,
            self.shift,
            latent,
        )
    }
}

// The first window owns less than half a hop of audio. In a two-window
// song, competing with the LM for both of those chunks pushes the next
// diffusion window past their playback deadline. Hold just the first
// stable batch until the LM approaches the end of the second window.
// Duration is only a scheduling hint. Only Codes(_, true) commits EOF.
fn pace_start(duration: f64, nfe: usize, tensor_ops: bool) -> bool {
    let expected = (duration * MUSIC_TOKEN_RATE_HZ).floor() as usize;
    tensor_ops && nfe == 16 && (2 * CONTEXT..=WINDOW_FRAMES).contains(&expected)
}

// Leave less of the LM tail competing with the first high-resolution
// convolutions while keeping a head start on the second diffusion window.
const DEFAULT_PCM_LEAD: usize = 12;

// The pacing signal never carries partial codes. If sampling ends early,
// the EOF message releases any held frames before the final DiT window.
fn decoder_trigger(duration: f64, lead: usize) -> Option<usize> {
    let expected = (duration * MUSIC_TOKEN_RATE_HZ).floor() as usize;
    if lead == 0 || !(2 * CONTEXT..=WINDOW_FRAMES).contains(&expected) {
        return None;
    }
    Some(expected.saturating_sub(lead).max(CONTEXT + 1))
}

fn render(
    root: &Path,
    seed: u64,
    nfe: usize,
    rx: Receiver<Music>,
    tx: SyncSender<Stable>,
    start: Instant,
) -> MR<()> {
    // Compile the second queue while the LM is loading. Do not bring in
    // the DiT weights until the text head and prefill cache are gone.
    let queue = device();
    // Tokenizer preparation is CPU-only and independent of the plan.
    let tokenizer = load_hf_tokenizer(&root.join("dit/tokenizer/tokenizer.json"));
    let Ok(Music::Start(cond)) = rx.recv() else {
        return Ok(());
    };
    let queue = queue?;
    let paced = pace_start(cond.duration_seconds, nfe, queue.supports_tensor_ops())
        && std::env::var_os("MMH3_ACE_EAGER_PCM").is_none();
    let renderer = Renderer::with_tokenizer(root, queue, &cond, seed, nfe, tokenizer?)?;
    mark(start, format_args!("DiT ready"));
    // In a paced run the first window's PCM is held until late in the
    // second batch. Upload decoder weights after that first diffusion
    // pass so they do not compete with both live GPU queues.
    let deliver = |msg| tx.send(msg).map_err(|_| "decoder stopped");
    if !paced {
        deliver(Stable::Prepare)?;
    }
    let mut codes = Vec::new();
    let mut latent = Vec::new();
    let mut sent = 0;
    let mut pending = None;
    while let Ok(message) = rx.recv() {
        if let Some(first) = pending.take() {
            mark(start, format_args!("decoder launch"));
            deliver(first)?;
        }
        let Music::Codes(batch, eof) = message else {
            continue;
        };
        codes.extend(batch);
        // A stop before the first complete window leaves no later
        // sampling interval in which to hide decoder preparation.
        if paced && sent == 0 && eof {
            deliver(Stable::Prepare)?;
        }
        renderer.append(&codes, &mut latent)?;
        let stable = if eof {
            codes.len()
        } else {
            codes.len().saturating_sub(REDO)
        };
        mark(
            start,
            format_args!("DiT {} codes, stable through {stable}", codes.len()),
        );
        let frames = latent[sent * 128..stable * 128].to_vec();
        let msg = Stable::Frames { frames, eof };
        if paced && sent == 0 && !eof {
            deliver(Stable::Prepare)?;
            pending = Some(msg);
        } else {
            deliver(msg)?;
        }
        sent = stable;
        if eof {
            break;
        }
    }
    Ok(())
}

pub fn open_decoder(root: &Path, device: Device) -> MR<SpecDecoderMetal> {
    let cfg = DecoderConfig::parse(&read_json(&root.join("decoder/config.json"))?)?;
    SpecDecoderMetal::open(
        device,
        &root.join("decoder/weights.safetensors"),
        cfg.width,
        cfg.chunk_frames,
        cfg.chunk_overlap,
        cfg.samples_per_latent,
    )
}

#[derive(Default)]
struct PlaybackTiming {
    samples: usize,
    first: Option<f64>,
    last: f64,
    max_gap: f64,
    continuous_start: f64,
}

impl PlaybackTiming {
    fn record(&mut self, now: f64, frames: usize) {
        if self.first.is_some() {
            self.max_gap = self.max_gap.max(now - self.last);
        }
        self.first.get_or_insert(now);
        self.last = now;
        // A chunk is needed by the time all preceding samples have played.
        self.continuous_start = self.continuous_start.max(now - self.seconds());
        self.samples += frames;
    }

    fn seconds(&self) -> f64 {
        self.samples as f64 / 48_000.0
    }
}

fn decode(
    root: &Path,
    rx: Receiver<Stable>,
    mut on_pcm: impl FnMut(&[f32]) -> MR<()>,
    start: Instant,
) -> MR<Vec<f32>> {
    let mut cursor = DecodeCursor::default();
    let mut latent = Vec::new();
    let Ok(Stable::Prepare) = rx.recv() else {
        return Ok(latent);
    };
    // The other two queues can remain live during the first decode window.
    // Retain at most one full 512 MiB spectrum in this queue's free list.
    let queue = Device::with_pool_limit(512 << 20).map_err(|e| e.to_string())?;
    let decoder = open_decoder(root, queue)?;
    mark(start, format_args!("decoder ready"));
    let mut timing = PlaybackTiming::default();
    while let Ok(Stable::Frames { frames, eof }) = rx.recv() {
        latent.extend(frames);
        decoder.decode_ready(&latent, eof, &mut cursor, &mut |chunk| {
            timing.record(start.elapsed().as_secs_f64(), chunk.len() / 2);
            mark(start, format_args!("PCM {:.3}s", timing.seconds()));
            on_pcm(chunk)
        })?;
        if eof {
            break;
        }
    }
    if let Some(first) = timing.first {
        mark(
            start,
            format_args!(
                "first={first:.3}s max_gap={:.3}s continuous_start={:.3}s startup_buffer={:.3}s",
                timing.max_gap,
                timing.continuous_start,
                timing.continuous_start - first
            ),
        );
    }
    Ok(latent)
}

/// The two single-slot channels limit read-ahead under GPU contention.
/// A worker owns one Metal context so a score read cannot drain another
/// stage's command queue. Returning an error drops the receiver, unblocking
/// upstream sends. The downstream error takes precedence over cancellation.
pub fn run(
    root: &Path,
    opts: &SongOptions,
    light: bool,
    nfe: usize,
    on_tokens: impl FnOnce(&SongTokens) -> MR<()>,
    on_pcm: impl FnMut(&[f32]) -> MR<()> + Send,
) -> MR<Vec<f32>> {
    if nfe < 2 {
        return Err("AB3 requires at least two evaluations".into());
    }
    let start = Instant::now();
    let (music, music_rx) = sync_channel(1);
    let (stable, stable_rx) = sync_channel(1);
    std::thread::scope(|scope| {
        let render_job = scope.spawn(move || render(root, opts.seed, nfe, music_rx, stable, start));
        let decoder_job = scope.spawn(move || decode(root, stable_rx, on_pcm, start));
        let generate = move || -> MR<()> {
            let mut batch = Vec::with_capacity(CONTEXT);
            let mut count = 0;
            let mut next = CONTEXT;
            let mut launch = None;
            let send = |m| music.send(m).map_err(|_| "DiT stopped".to_owned());
            let tokens = plan_and_sample(
                root,
                device()?,
                opts,
                light,
                Some(&mut |cond, code| {
                    if count == 0 {
                        mark(start, format_args!("first music code"));
                        let lead = std::env::var("MMH3_ACE_PCM_LEAD")
                            .ok()
                            .and_then(|v| v.parse().ok())
                            .unwrap_or(DEFAULT_PCM_LEAD);
                        if nfe == 16 && std::env::var_os("MMH3_ACE_EAGER_PCM").is_none() {
                            launch = decoder_trigger(cond.duration_seconds, lead);
                        }
                        send(Music::Start(cond.clone()))?;
                    }
                    batch.push(code);
                    count += 1;
                    if count > CONTEXT && count != next && count.is_multiple_of(CONTEXT / 2) {
                        mark(start, format_args!("LM checkpoint {count}"));
                    }
                    if launch == Some(count) {
                        mark(start, format_args!("decoder trigger at {count}"));
                        send(Music::LaunchDecoder)?;
                    }
                    if count == next {
                        mark(start, format_args!("LM window {count}"));
                        send(Music::Codes(std::mem::take(&mut batch), false))?;
                        next += HOP;
                    }
                    Ok(())
                }),
            )?;
            if tokens.codes.len() != count {
                return Err("committed music code count mismatch".into());
            }
            mark(start, format_args!("LM complete {count}"));
            on_tokens(&tokens)?;
            send(Music::Codes(batch, true))
        };
        let result = generate();
        let rendered = render_job.join().map_err(|_| "DiT worker panicked")?;
        let latent = decoder_job
            .join()
            .map_err(|_| "decoder worker panicked")??;
        rendered?;
        result?;
        Ok(latent)
    })
}

pub fn dit_language(planned: &Option<String>, lyrics: &str) -> String {
    const KNOWN: [&str; 12] = [
        "en", "zh", "yue", "ja", "ko", "es", "fr", "de", "it", "pt", "ru", "ar",
    ];
    if let Some(l) = planned {
        let l = l.trim().to_lowercase();
        if KNOWN.contains(&l.as_str()) {
            return l;
        }
    }
    if lyrics
        .chars()
        .any(|c| ('\u{4e00}'..='\u{9fff}').contains(&c))
    {
        "zh".to_owned()
    } else if lyrics.chars().any(|c| c.is_alphabetic()) {
        "en".to_owned()
    } else {
        "zxx".to_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pace_only_the_measured_two_window_schedule() {
        assert!(pace_start(30.0, 16, true));
        assert!(pace_start(768.0 / 25.0, 16, true));
        for seconds in [10.24, 12.0, 769.0 / 25.0, 60.0] {
            assert!(!pace_start(seconds, 16, true));
        }
        assert!(!pace_start(30.0, 16, false));
        assert!(!pace_start(30.0, 8, true));
    }

    #[test]
    fn advance_only_within_second_window() {
        assert_eq!(decoder_trigger(30.0, DEFAULT_PCM_LEAD), Some(738));
        assert_eq!(decoder_trigger(30.0, 0), None);
        assert_eq!(decoder_trigger(30.0, usize::MAX), Some(CONTEXT + 1));
        assert_eq!(decoder_trigger(10.0, 28), None);
        assert_eq!(decoder_trigger(31.0, 28), None);
    }

    #[test]
    fn playback_deadline_accounts_for_all_prior_audio() {
        let mut t = PlaybackTiming::default();
        t.record(10.0, 4 * 48_000);
        t.record(11.0, 3 * 48_000);
        t.record(17.0, 2 * 48_000);
        assert_eq!(t.continuous_start, 10.0);
        assert_eq!(t.max_gap, 6.0);
        t.record(20.5, 48_000);
        assert_eq!(t.continuous_start, 11.5);
        assert_eq!(t.seconds(), 10.0);
        assert_eq!(t.first, Some(10.0));
    }
}
