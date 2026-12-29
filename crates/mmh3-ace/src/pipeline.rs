//! Bounded ACE pipeline. Only committed music IDs and immutable latent
//! frames cross queues. The Metal buffers stay on their owning devices.
use crate::config::{DecoderConfig, DitConfig, LmTextConfig, LoopConfig, read_json};
use crate::decoder_metal::{DecodeCursor, SpecDecoderMetal};
use crate::dit_cpu::seeded_noise;
use crate::dit_metal::DitMetal;
use crate::engine::{
    CONTEXT, Condition, HOP, MUSIC_TOKEN_RATE_HZ, PreparedPlan, REDO, SongOptions, SongTokens,
    WINDOW_FRAMES, append_windows, prepare_plan, sample_music,
};
use crate::lm_metal::LmMetal;
use crate::studio::audio::{DiffusionJournal, Journal};
use crate::text::{format_condition_texts, load_hf_tokenizer};
use crate::weights::WeightFile;
use mmh3_metal::Device;
use std::path::Path;
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::time::Instant;

type MR<T> = Result<T, String>;

/// Only pure GPU work goes in this closure. Publish, journal and advance
/// the sampler outside it so a retry can never duplicate a chunk or step.
pub(crate) fn finite_readback(
    device: &Device,
    stage: &str,
    mut compute: impl FnMut(bool) -> MR<Vec<f32>>,
) -> MR<Vec<f32>> {
    check_cancelled()?;
    let output = compute(false)?;
    check_cancelled()?;
    let Some(index) = output.iter().position(|x| !x.is_finite()) else {
        return Ok(output);
    };
    let len = output.len();
    drop(output);
    eprintln!("ACE {stage}: non-finite value at {index}, retrying on a drained queue");
    let _replay = device.synchronous_replay().map_err(|e| e.to_string())?;
    check_cancelled()?;
    let output = compute(true)?;
    check_cancelled()?;
    if output.len() != len {
        return Err(format!("ACE {stage}: output length changed on replay"));
    }
    if let Some(index) = output.iter().position(|x| !x.is_finite()) {
        return Err(format!(
            "ACE {stage}: non-finite value at {index} after synchronous replay"
        ));
    }
    Ok(output)
}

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
    Prepare { prime_pair: bool },
    Frames { frames: Vec<f32>, eof: bool },
}

/// One independent cancellation handle per request, including queued requests.
#[derive(Clone, Default)]
pub struct Cancellation(std::sync::Arc<std::sync::atomic::AtomicBool>);

thread_local! {
    static CURRENT: std::cell::RefCell<Option<Cancellation>> = const { std::cell::RefCell::new(None) };
}

impl Cancellation {
    pub fn cancel(&self) {
        self.0.store(true, std::sync::atomic::Ordering::Release);
    }
    pub fn cancelled(&self) -> bool {
        self.0.load(std::sync::atomic::Ordering::Acquire)
    }

    // Bind to the three CPU workers, never to a resident model. Restore
    // the outer binding on errors and unwinding as well as normal return.
    pub(crate) fn current() -> Self {
        CURRENT.with_borrow(|slot| slot.clone().unwrap_or_default())
    }

    pub(crate) fn enter<T>(&self, f: impl FnOnce() -> MR<T>) -> MR<T> {
        struct Restore(Option<Cancellation>);
        impl Drop for Restore {
            fn drop(&mut self) {
                CURRENT.replace(self.0.take());
            }
        }
        let _guard = Restore(CURRENT.replace(Some(self.clone())));
        check_cancelled()?;
        f()
    }
}

pub(crate) fn check_cancelled() -> MR<()> {
    if CURRENT.with_borrow(|c| c.as_ref().is_some_and(Cancellation::cancelled)) {
        Err("generation cancelled".into())
    } else {
        Ok(())
    }
}

#[derive(Clone, Copy)]
pub(crate) enum Selection<'a> {
    Natural,
    Generate(&'a crate::studio::Recovery, &'a dyn Fn(usize)),
    Edit(&'a crate::studio::Edit<'a>, &'a dyn Fn(usize), Option<&'a crate::studio::Recovery>),
    Song {
        codes: usize,
        progress: &'a dyn Fn(usize),
        recovery: Option<&'a crate::studio::Recovery>,
    },
}

impl<'a> Selection<'a> {
    // Timed arrangements must fill each section, even for live PCM
    // consumers. The natural-stop sampler has no per-section boundary.
    fn for_song(opts: &SongOptions) -> MR<Self> {
        let Some(a) = opts.arrangement.as_ref().filter(|a| !a.sections.is_empty()) else {
            return Ok(Self::Natural);
        };
        if opts.dspark {
            return Err("timed sections require song mode without DSpark".into());
        }
        a.validate(opts.duration, opts.abc)?;
        Ok(Self::Song {
            codes: crate::studio::code_index(opts.duration.ok_or("song requires duration")?)?,
            recovery: None,
            progress: &|_| {},
        })
    }

    fn recovery(self) -> Option<&'a crate::studio::Recovery> {
        match self {
            Self::Song { recovery, .. } | Self::Edit(_, _, recovery) => recovery,
            Self::Generate(r, _) => Some(r),
            Self::Natural => None,
        }
    }

    // Commit the prefix before any downstream worker can publish a render record.
    fn flush_music(self) -> MR<()> {
        match self {
            Self::Song {
                recovery: Some(r), ..
            }
            | Self::Generate(r, _) => r.flush_music(),
            _ => Ok(()), // Edits commit their whole selection before emitting assembled codes.
        }
    }
}

struct Planner {
    lm: LmMetal,
    tokenizer: mmh3_core::tokenizer::Tokenizer,
    last: Option<(SongOptions, PreparedPlan)>,
}

impl Planner {
    fn open(root: &Path, device: Device) -> MR<Self> {
        let cfg = LmTextConfig::parse(&read_json(&root.join("lm/config.json"))?)?;
        let loops = LoopConfig::parse(&read_json(&root.join("lm/loop/config.json"))?)?;
        let path = root.join("lm/model.safetensors");
        let (lm, tokenizer) = std::thread::scope(|scope| -> MR<_> {
            let loading = scope.spawn(|| load_hf_tokenizer(&root.join("lm/tokenizer.json")));
            let lm = LmMetal::open_with_plan(device, &path, cfg, &loops, loops.depth, true)?;
            Ok((
                lm,
                loading
                    .join()
                    .map_err(|_| "LM tokenizer worker panicked")??,
            ))
        })?;
        Ok(Self {
            lm,
            tokenizer,
            last: None,
        })
    }

    fn has_plan(&self, opts: &SongOptions) -> bool {
        self.last.as_ref().is_some_and(|(key, _)| key == opts)
    }

    fn plan(&mut self, opts: &SongOptions) -> MR<()> {
        check_cancelled()?;
        let start = Instant::now();
        if !self.has_plan(opts) {
            let plan = prepare_plan(&mut self.lm, &self.tokenizer, opts)?;
            self.last = Some((opts.clone(), plan));
            mark(start, format_args!("plan prepared"));
        } else {
            mark(start, format_args!("plan reused"));
        }
        check_cancelled()
    }

    fn sample(
        &mut self,
        root: &Path,
        opts: &SongOptions,
        light: bool,
        music_seed: Option<u64>,
        selection: Selection<'_>,
        emit: Option<&mut dyn FnMut(&Condition, u64) -> MR<()>>,
    ) -> MR<SongTokens> {
        let recovery = selection.recovery();
        let (mut restored, saved) = recovery.map(|r| r.saved()).unwrap_or_default();
        let plan = if let Some(plan) = &mut restored {
            plan.prefix_ids = self.tokenizer.encode(&plan.music_prefix_text)
                .into_iter().map(u64::from).collect();
            &*plan
        } else {
            self.plan(opts)?;
            let plan = &self.last.as_ref().unwrap().1;
            if let Some(r) = recovery {
                r.planned(plan)?;
            }
            plan
        };
        let seed = music_seed.unwrap_or_else(|| opts.seed.wrapping_add(1));
        if let Selection::Song { codes, .. } = selection {
            return crate::engine::full_song(
                &mut self.lm, &self.tokenizer, opts, plan, &saved, codes, seed, emit,
            );
        }
        if let Selection::Edit(edit, progress, _) = selection {
            return crate::engine::edit_music(
                &mut self.lm, &self.tokenizer, opts, plan, edit, &saved, recovery, progress, seed, emit,
            );
        }
        let mut drafter = if opts.dspark {
            use crate::drafter_metal::DrafterMetal;
            let open = if light {
                DrafterMetal::open_light
            } else {
                DrafterMetal::open
            };
            Some(open(
                self.lm.device.clone(),
                &root.join("drafter/model.safetensors"),
                &root.join("lm/model.safetensors"),
            )?)
        } else {
            None
        };
        let bounds = self.lm.music_range();
        sample_music(
            &mut self.lm,
            drafter.as_mut(),
            bounds,
            opts,
            plan,
            &saved,
            music_seed,
            emit,
        )
    }
}

pub fn plan_and_sample(
    root: &Path,
    device: Device,
    opts: &SongOptions,
    light: bool,
    emit: Option<&mut dyn FnMut(&Condition, u64) -> MR<()>>,
) -> MR<SongTokens> {
    Planner::open(root, device)?.sample(root, opts, light, None, Selection::Natural, emit)
}

pub struct Renderer {
    model: DitMetal,
    tokenizer: Option<mmh3_core::tokenizer::Tokenizer>,
    condition: Condition,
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
        Self::with_tokenizer(root, device, cond, seed, nfe, tokenizer, false)
    }

    fn with_tokenizer(
        root: &Path,
        device: Device,
        cond: &Condition,
        seed: u64,
        nfe: usize,
        tokenizer: mmh3_core::tokenizer::Tokenizer,
        resident: bool,
    ) -> MR<Self> {
        let cfg = DitConfig::parse(&read_json(&root.join("dit/config.json"))?)?;
        let shift = cfg.sampler.shift as f32;
        let int8 = root.join("dit/weights_int8.safetensors");
        let path = if int8.is_file() {
            int8
        } else {
            root.join("dit/weights.safetensors")
        };
        let (prompt_ids, lyric_ids) = Self::condition_ids(&tokenizer, cond);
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
        if !resident {
            model.release_text_towers();
        }
        let silence = WeightFile::open(&path)?.f32_tensor("silence_latents")?;
        Ok(Self {
            model,
            tokenizer: resident.then_some(tokenizer),
            condition: cond.clone(),
            prompt,
            lyric,
            silence,
            noise: seeded_noise(WINDOW_FRAMES, seed),
            shift,
            nfe,
        })
    }

    fn condition_ids(
        tokenizer: &mmh3_core::tokenizer::Tokenizer,
        cond: &Condition,
    ) -> (Vec<u64>, Vec<u64>) {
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
        (prompt_ids, lyric_ids)
    }

    fn recondition(&mut self, cond: &Condition, seed: u64, nfe: usize) -> MR<()> {
        if self.condition != *cond {
            let (p, l) = Self::condition_ids(
                self.tokenizer.as_ref().ok_or("renderer is not resident")?,
                cond,
            );
            let prompt = self.model.encode_text(0, &p)?;
            let lyric = self.model.encode_text(1, &l)?;
            self.prompt = prompt;
            self.lyric = lyric;
            self.condition = cond.clone();
        }
        self.noise = seeded_noise(WINDOW_FRAMES, seed);
        self.nfe = nfe;
        Ok(())
    }

    pub fn append(&self, codes: &[u64], latent: &mut Vec<f32>) -> MR<()> {
        self.append_recoverable(codes, latent, None)
    }

    fn append_recoverable(
        &self,
        codes: &[u64],
        latent: &mut Vec<f32>,
        predictions: Option<(&mut Journal, u32)>,
    ) -> MR<()> {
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
            predictions,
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

/// Only the delivery schedule changes. All modes commit the same windows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Playback {
    Wav,
    Immediate,
    Continuous,
}

impl From<bool> for Playback {
    fn from(preview: bool) -> Self {
        if preview { Self::Immediate } else { Self::Wav }
    }
}

// The first stable window feeds 208 frames (8.32 s) of PCM. Leave
// enough time for the second diffusion pass, while overlapping the
// decoder with the LM tail. Never treat an estimated duration as EOF.
fn continuous_trigger(duration: f64) -> Option<usize> {
    let end = ((duration * MUSIC_TOKEN_RATE_HZ).floor() as usize).min(WINDOW_FRAMES);
    // On the M5, a nearly full second pass takes 4.1–4.5s. Allow 2.2s
    // for the overlapping decoder, plus 0.9s of scheduling headroom at
    // full length. Use the slower overlapped LM rate for the tail.
    let reserve = 2.2 + (4.5 + 0.9) * end as f64 / WINDOW_FRAMES as f64;
    let lead = ((208.0 / MUSIC_TOKEN_RATE_HZ - reserve) * 28.0) as usize;
    let at = end.saturating_sub(lead);
    (at > CONTEXT).then_some(at)
}

fn render(
    cache: &mut Option<Renderer>,
    resident: bool,
    playback: Playback,
    root: &Path,
    seed: u64,
    nfe: usize,
    rx: Receiver<Music>,
    tx: SyncSender<Stable>,
    mut journal: Option<DiffusionJournal>,
    start: Instant,
) -> MR<()> {
    // Compile the second queue while the LM is loading. Do not bring in
    // the DiT weights until the text head and prefill cache are gone.
    let mut deferred = journal
        .as_ref()
        .is_some_and(|log| log.windows.has_records());
    let loading = if !deferred && cache.is_none() {
        Some((
            device()?,
            load_hf_tokenizer(&root.join("dit/tokenizer/tokenizer.json"))?,
        ))
    } else {
        None
    };
    let Ok(Music::Start(cond)) = rx.recv() else {
        return Ok(());
    };
    check_cancelled()?;
    if let Some((queue, tokenizer)) = loading {
        *cache = Some(Renderer::with_tokenizer(
            root, queue, &cond, seed, nfe, tokenizer, resident,
        )?);
    } else if !deferred {
        cache.as_mut().unwrap().recondition(&cond, seed, nfe)?;
    }
    let paced = !deferred
        && match playback {
            Playback::Continuous => continuous_trigger(cond.duration_seconds).is_some(),
            Playback::Immediate => false,
            Playback::Wav => {
                pace_start(
                    cond.duration_seconds,
                    nfe,
                    cache.as_ref().unwrap().model.supports_tensor_ops(),
                ) && std::env::var_os("MMH3_ACE_EAGER_PCM").is_none()
            }
        };
    mark(start, format_args!("DiT ready"));
    // In a paced run the first window's PCM is held until late in the
    // second batch. Upload decoder weights after that first diffusion
    // pass so they do not compete with both live GPU queues.
    let deliver = |msg| tx.send(msg).map_err(|_| "decoder stopped");
    if !paced {
        deliver(Stable::Prepare { prime_pair: false })?;
    }
    let mut codes = Vec::new();
    let mut latent = Vec::new();
    let mut sent = 0;
    let mut pending = None;
    while let Ok(message) = rx.recv() {
        check_cancelled()?;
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
            deliver(Stable::Prepare { prime_pair: false })?;
        }
        if let Some(log) = &mut journal {
            log.append(&cond, &codes, &mut latent, |latent, steps, input| {
                if deferred {
                    if let Some(renderer) = cache.as_mut() {
                        renderer.recondition(&cond, seed, nfe)?;
                    } else {
                        let tokenizer =
                            load_hf_tokenizer(&root.join("dit/tokenizer/tokenizer.json"))?;
                        *cache = Some(Renderer::with_tokenizer(
                            root,
                            device()?,
                            &cond,
                            seed,
                            nfe,
                            tokenizer,
                            resident,
                        )?);
                    }
                    deferred = false;
                }
                cache
                    .as_ref()
                    .unwrap()
                    .append_recoverable(&codes, latent, Some((steps, input)))
            })?;
        } else {
            cache.as_ref().unwrap().append(&codes, &mut latent)?;
        }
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
            deliver(Stable::Prepare {
                prime_pair: playback == Playback::Continuous,
            })?;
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

// If the first decoder pass alone consumes most of its playback
// duration, an LM trigger cannot protect the second-window boundary.
// Accumulate only the initial PCM. Once EOF fixes the real length, use
// the observed decode rate to overlap playback with the remaining work.
// Cap the extra queue even when a song has no explicit duration.
#[derive(Default)]
struct StartBuffer {
    pcm: Vec<f32>,
    cost: f64,
    // On a paced transition combine the first two stable chunks. This
    // protects the third packet when LM contention outlasts its estimate.
    prime_pair: bool,
}

impl StartBuffer {
    fn observe(&mut self, elapsed: f64, frames: usize) {
        let cost = elapsed * 48_000.0 / frames.max(1) as f64;
        if cost >= 0.75 {
            self.cost = (cost * 1.5).max(1.0);
        }
    }

    fn ready(&self, end_seconds: Option<f64>) -> bool {
        let seconds = self.pcm.len() as f64 / 96_000.0;
        if self.cost == 0.0 {
            return !self.prime_pair
                || seconds >= 208.0 / MUSIC_TOKEN_RATE_HZ
                || end_seconds.is_some();
        }
        seconds >= 30.0 || end_seconds.is_some_and(|end| seconds >= (end - seconds) * self.cost)
    }

    fn flush(&mut self, send: &mut impl FnMut(&[f32]) -> MR<()>) -> MR<()> {
        if !self.pcm.is_empty() {
            send(&std::mem::take(&mut self.pcm))?;
        }
        self.cost = 0.0;
        self.prime_pair = false;
        Ok(())
    }
}

fn decode(
    continuous: bool,
    cache: &mut Option<SpecDecoderMetal>,
    mut first: Option<SyncSender<()>>,
    root: &Path,
    rx: Receiver<Stable>,
    journal: Option<Journal>,
    mut on_pcm: impl FnMut(&[f32]) -> MR<()>,
    start: Instant,
) -> MR<Vec<f32>> {
    let mut cursor = DecodeCursor::with_journal(journal);
    let mut latent = Vec::new();
    let Ok(Stable::Prepare { prime_pair }) = rx.recv() else {
        return Ok(latent);
    };
    // The other two queues can remain live during the first decode window.
    // Retain at most one full 512 MiB spectrum in this queue's free list.
    check_cancelled()?;
    if cache.is_none() {
        let queue = Device::with_pool_limit(512 << 20).map_err(|e| e.to_string())?;
        *cache = Some(open_decoder(root, queue)?);
    }
    let decoder = cache.as_ref().unwrap();
    mark(start, format_args!("decoder ready"));
    let mut timing = PlaybackTiming::default();
    let mut buffer = StartBuffer {
        prime_pair,
        ..Default::default()
    };
    let mut inspect = continuous;
    let mut publish = |chunk: &[f32]| {
        check_cancelled()?;
        timing.record(start.elapsed().as_secs_f64(), chunk.len() / 2);
        mark(start, format_args!("PCM {:.3}s", timing.seconds()));
        on_pcm(chunk)
    };
    while let Ok(Stable::Frames { frames, eof }) = rx.recv() {
        check_cancelled()?;
        latent.extend(frames);
        let end = eof.then(|| (latent.len() / 128) as f64 / MUSIC_TOKEN_RATE_HZ);
        if !buffer.pcm.is_empty() && buffer.ready(end) {
            buffer.flush(&mut publish)?;
        }
        let decoding = Instant::now();
        decoder.decode_ready(&latent, eof, &mut cursor, &mut |chunk| {
            check_cancelled()?;
            if inspect {
                inspect = false;
                buffer.observe(decoding.elapsed().as_secs_f64(), chunk.len() / 2);
                if buffer.cost > 0.0 {
                    mark(start, format_args!("buffering slow decoder"));
                }
            }
            if buffer.cost > 0.0 || buffer.prime_pair {
                buffer.pcm.extend_from_slice(chunk);
                if buffer.ready(end) {
                    buffer.flush(&mut publish)?;
                }
            } else {
                publish(chunk)?;
            }
            // Release the LM even if we held this chunk for playback.
            if let Some(signal) = first.take() {
                let _ = signal.send(());
            }
            Ok(())
        })?;
        // Nonstandard decoder windows may need more than 240 frames.
        // Never wait for a callback that itself needs more music codes.
        if let Some(signal) = first.take() {
            let _ = signal.send(());
        }
        if eof {
            buffer.flush(&mut publish)?;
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
    Session::new(root, false).run(
        opts,
        light,
        nfe,
        None,
        false,
        &Cancellation::default(),
        on_tokens,
        on_pcm,
    )
}

/// One fixed model root. The server serializes access, keeping each GPU
/// queue and its immutable weights between songs only when requested.
pub struct Session {
    root: std::path::PathBuf,
    resident: bool,
    planner: Option<Planner>,
    renderer: Option<Renderer>,
    decoder: Option<SpecDecoderMetal>,
}

impl Session {
    pub fn new(root: &Path, resident: bool) -> Self {
        Self {
            root: root.to_owned(),
            resident,
            planner: None,
            renderer: None,
            decoder: None,
        }
    }

    /// Only checkpointed edits can safely retry without losing the selection
    /// or resampling an already completed candidate. All workers have joined
    /// by the time run_selection returns.
    pub(crate) fn recover_edit_prefill(
        &mut self,
        cancel: &Cancellation,
        mut run: impl FnMut(&mut Self, &mut bool) -> MR<()>,
    ) -> MR<()> {
        let mut published = false;
        let result = run(self, &mut published);
        if !published && !cancel.cancelled()
            && matches!(&result, Err(e) if e == crate::lm_metal::INVALID_PREFILL)
        {
            eprintln!("ACE edit: reopening the session once from the saved edit checkpoint");
            *self = Self::new(&self.root, self.resident);
            return run(self, &mut published);
        }
        result
    }

    /// Optional, prompt-independent startup for a resident service.
    pub fn preload(&mut self) -> MR<()> {
        if !self.resident {
            return Err("preload requires a resident session".into());
        }
        if self.planner.is_none() {
            let planner = Planner::open(&self.root, device()?)?;
            planner.lm.preload_planning()?;
            self.planner = Some(planner);
        }
        Ok(())
    }

    fn make_room(&mut self, opts: &SongOptions, start: Instant) {
        // Avoid retaining the two renderers across the BF16 planning peak.
        if self.planner.as_ref().is_some_and(|p| !p.has_plan(opts)) {
            self.renderer.take();
            self.decoder.take();
            mark(
                start,
                format_args!("released renderer and decoder for planning"),
            );
        }
    }

    /// Prepare a new arrangement before the user chooses a take. No
    /// sampled music, diffusion or decoder work is performed here.
    pub fn prepare(&mut self, opts: &SongOptions, cancel: &Cancellation) -> MR<String> {
        if !self.resident {
            return Err("preparation requires a resident session".into());
        }
        cancel.enter(|| {
            self.make_room(opts, Instant::now());
            if self.planner.is_none() {
                self.planner = Some(Planner::open(&self.root, device()?)?);
            }
            let planner = self.planner.as_mut().unwrap();
            let result = planner.plan(opts).and_then(|()| {
                let prepared = &planner.last.as_ref().unwrap().1;
                if !opts.dspark {
                    planner.lm.prepare_music_prefix(&prepared.prefix_ids)?;
                }
                check_cancelled()?;
                Ok(prepared.plan.clone())
            });
            planner.lm.finish_request();
            result
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &mut self,
        opts: &SongOptions,
        light: bool,
        nfe: usize,
        music_seed: Option<u64>,
        playback: impl Into<Playback>,
        cancel: &Cancellation,
        on_tokens: impl FnOnce(&SongTokens) -> MR<()>,
        on_pcm: impl FnMut(&[f32]) -> MR<()> + Send,
    ) -> MR<Vec<f32>> {
        self.run_selection(
            opts,
            light,
            nfe,
            music_seed,
            playback,
            cancel,
            Selection::for_song(opts)?,
            on_tokens,
            on_pcm,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_selection(
        &mut self,
        opts: &SongOptions,
        light: bool,
        nfe: usize,
        music_seed: Option<u64>,
        playback: impl Into<Playback>,
        cancel: &Cancellation,
        selection: Selection<'_>,
        on_tokens: impl FnOnce(&SongTokens) -> MR<()>,
        on_pcm: impl FnMut(&[f32]) -> MR<()> + Send,
    ) -> MR<Vec<f32>> {
        let playback = playback.into();
        let preview = playback != Playback::Wav;
        let (dit_log, pcm_log) = match selection.recovery() {
            Some(r) => {
                let (dit, pcm) = r.journals()?;
                (Some(dit), Some(pcm))
            }
            None => (None, None),
        };
        if nfe < 2 {
            return Err("AB3 requires at least two evaluations".into());
        }
        if cancel.cancelled() {
            return Err("generation cancelled".into());
        }
        let start = Instant::now();
        self.make_room(opts, start);
        let Self {
            root,
            resident,
            planner,
            renderer,
            decoder,
        } = self;
        let resident = *resident;
        let root = root.as_path();
        let (music, music_rx) = sync_channel(1);
        let (stable, stable_rx) = sync_channel(1);
        let (signal, first_pcm) = sync_channel(1);
        let signal = preview.then_some(signal);
        let first_pcm = preview.then_some(first_pcm);
        let outcome = std::thread::scope(|scope| {
            let render_job = scope.spawn(move || {
                let r = cancel.enter(|| {
                    render(
                        renderer, resident, playback, root, opts.seed, nfe, music_rx, stable,
                        dit_log, start,
                    )
                });
                if !resident {
                    renderer.take();
                }
                r
            });
            let decoder_job = scope.spawn(move || {
                let r = cancel.enter(|| {
                    decode(
                        playback == Playback::Continuous,
                        decoder,
                        signal,
                        root,
                        stable_rx,
                        pcm_log,
                        on_pcm,
                        start,
                    )
                });
                if !resident {
                    decoder.take();
                }
                r
            });
            let generate = move || -> MR<()> {
                let mut batch = Vec::with_capacity(CONTEXT);
                let mut count = 0usize;
                let mut next = CONTEXT;
                let mut launch = None;
                let send = |m| music.send(m).map_err(|_| "DiT stopped".to_owned());
                if planner.is_none() {
                    *planner = Some(Planner::open(root, device()?)?);
                    mark(start, format_args!("LM loaded"));
                } else {
                    mark(start, format_args!("LM resident"));
                }
                planner.as_mut().unwrap().lm.reuse_music_prefill = resident;
                let tokens = planner.as_mut().unwrap().sample(
                    root,
                    opts,
                    light,
                    music_seed,
                    selection,
                    Some(&mut |cond, code| {
                        check_cancelled()?;
                        if count == 0 {
                            mark(start, format_args!("first music code"));
                            let lead = std::env::var("MMH3_ACE_PCM_LEAD")
                                .ok()
                                .and_then(|v| v.parse().ok())
                                .unwrap_or(DEFAULT_PCM_LEAD);
                            if playback == Playback::Continuous {
                                launch = continuous_trigger(cond.duration_seconds);
                            } else if !preview
                                && nfe == 16
                                && std::env::var_os("MMH3_ACE_EAGER_PCM").is_none()
                            {
                                launch = decoder_trigger(cond.duration_seconds, lead);
                            }
                            send(Music::Start(cond.clone()))?;
                        }
                        batch.push(code);
                        count += 1;
                        if let Selection::Generate(r, progress) = selection {
                            r.record(count, code)?;
                            progress(count);
                        }
                        if let Selection::Song {
                            codes,
                            progress,
                            recovery,
                        } = selection
                        {
                            if let Some(r) = recovery {
                                r.record(count, code)?;
                            }
                            if recovery.is_some()
                                || count == 1
                                || count.is_multiple_of(25)
                                || count == codes
                            {
                                progress(count);
                            }
                        }
                        if count > CONTEXT && count != next && count.is_multiple_of(CONTEXT / 2) {
                            mark(start, format_args!("LM checkpoint {count}"));
                        }
                        if launch == Some(count) {
                            mark(start, format_args!("decoder trigger at {count}"));
                            send(Music::LaunchDecoder)?;
                        }
                        if count == next {
                            mark(start, format_args!("LM window {count}"));
                            selection.flush_music()?;
                            send(Music::Codes(std::mem::take(&mut batch), false))?;
                            // Yield the GPU to the first diffusion and decode
                            // pass. A dropped downstream receiver also wakes us.
                            if count == CONTEXT
                                && launch.is_none()
                                && let Some(rx) = &first_pcm
                            {
                                rx.recv().map_err(|_| "preview stopped")?;
                            }
                            next += HOP;
                        }
                        Ok(())
                    }),
                );
                if resident {
                    planner.as_mut().unwrap().lm.finish_request();
                } else {
                    planner.take();
                }
                let tokens = tokens?;
                check_cancelled()?;
                if tokens.codes.len() != count {
                    return Err("committed music code count mismatch".into());
                }
                mark(start, format_args!("LM complete {count}"));
                selection.flush_music()?;
                on_tokens(&tokens)?;
                send(Music::Codes(batch, true))
            };
            let result = cancel.enter(generate);
            let rendered = render_job.join().map_err(|_| "DiT worker panicked")?;
            let latent = decoder_job
                .join()
                .map_err(|_| "decoder worker panicked")??;
            if cancel.cancelled() {
                return Err("generation cancelled".into());
            }
            rendered?;
            result?;
            Ok(latent)
        });
        // A failed GPU worker can leave mutable state in any of the three
        // queues. Never carry that state into a subsequent resident request.
        if outcome.is_err() && !cancel.cancelled() {
            self.planner.take();
            self.renderer.take();
            self.decoder.take();
        }
        outcome
    }
}

pub(crate) const KNOWN_LANGUAGES: [&str; 12] = [
    "en", "zh", "yue", "ja", "ko", "es", "fr", "de", "it", "pt", "ru", "ar",
];

pub fn dit_language(planned: &Option<String>, lyrics: &str) -> String {
    if let Some(l) = planned {
        let l = l.trim().to_lowercase();
        if KNOWN_LANGUAGES.contains(&l.as_str()) {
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
    fn streaming_sections_require_a_matching_code_budget() -> MR<()> {
        use crate::studio::{Arrangement, Creation};
        let mut opts = Creation {
            caption: Some("piano".into()),
            ..Default::default()
        }
        .compose(None, Some(5.), 0)?
        .options;
        assert!(matches!(Selection::for_song(&opts)?, Selection::Natural));
        opts.arrangement = Some(Arrangement {
            sections: serde_json::from_str(
                r#"[{"name":"Verse","seconds":3},{"name":"Chorus","seconds":2}]"#,
            )
            .unwrap(),
            ..Default::default()
        });
        assert!(matches!(
            Selection::for_song(&opts)?,
            Selection::Song { codes: 125, .. }
        ));
        opts.dspark = true;
        assert!(Selection::for_song(&opts).is_err());
        opts.dspark = false;
        opts.duration = Some(4.);
        assert!(Selection::for_song(&opts).is_err());
        Ok(())
    }

    #[test]
    fn finite_readback_replays_once_before_publication() -> MR<()> {
        let gpu = device()?;
        let mut calls = vec![];
        let samples = finite_readback(&gpu, "decoder", |replay| {
            calls.push(replay);
            Ok(if replay {
                vec![0.25, -0.5]
            } else {
                vec![0.25, f32::NAN]
            })
        })?;
        assert_eq!(calls, [false, true]);
        assert_eq!(samples, [0.25, -0.5]);
        let mut count = 0;
        let error = finite_readback(&gpu, "DiT", |_| {
            count += 1;
            Ok(vec![0., f32::INFINITY])
        })
        .unwrap_err();
        assert_eq!(count, 2);
        assert!(error.contains("DiT") && error.contains("1"));
        Ok(())
    }

    #[test]
    fn finite_readback_respects_cancellation_and_metal_errors() -> MR<()> {
        let gpu = device()?;
        let cancel = Cancellation::default();
        let result = cancel.enter(|| {
            finite_readback(&gpu, "decoder", |replay| {
                assert!(!replay);
                cancel.cancel();
                Ok(vec![f32::NAN])
            })
        });
        assert_eq!(result.unwrap_err(), "generation cancelled");
        let result = finite_readback(&gpu, "decoder", |replay| {
            assert!(!replay);
            Err("command failed".into())
        });
        assert_eq!(result.unwrap_err(), "command failed");
        Ok(())
    }

    #[test]
    fn edit_prefill_retry_is_bounded_and_never_republishes() {
        use crate::lm_metal::INVALID_PREFILL;
        for (error, published, cancelled, expected) in [
            (INVALID_PREFILL, false, false, 2),
            (INVALID_PREFILL, true, false, 1),
            (INVALID_PREFILL, false, true, 1),
            ("command failed", false, false, 1),
        ] {
            let mut session = Session::new(Path::new("."), true);
            let cancel = Cancellation::default();
            let mut calls = 0;
            let result = session.recover_edit_prefill(&cancel, |_, sent| {
                calls += 1;
                *sent = published;
                if cancelled {
                    cancel.cancel();
                }
                Err(error.into())
            });
            assert_eq!(result.unwrap_err(), error);
            assert_eq!(calls, expected);
        }
    }

    #[test]
    fn cancellation_is_scoped_and_does_not_poison_the_next_take() {
        let outer = Cancellation::default();
        outer
            .enter(|| {
                let inner = Cancellation::default();
                let result = inner.enter(|| {
                    std::thread::scope(|scope| {
                        let current = Cancellation::current();
                        scope.spawn(move || current.cancel()).join().unwrap();
                    });
                    check_cancelled()
                });
                assert!(result.is_err());
                assert!(!outer.cancelled());
                check_cancelled()
            })
            .unwrap();
        outer.cancel();
        assert!(
            outer
                .enter(|| -> MR<()> { panic!("started cancelled request") })
                .is_err()
        );
        check_cancelled().unwrap();
    }

    #[test]
    fn paced_pcm_opens_once_and_early_eof_does_not_wait_for_two_chunks() {
        let mut buffer = StartBuffer {
            prime_pair: true,
            ..Default::default()
        };
        buffer.pcm.resize(112 * 1920 * 2, 0.0);
        assert!(!buffer.ready(None));
        assert!(buffer.ready(Some(10.24)));
        buffer.pcm.resize(208 * 1920 * 2, 1.0);
        assert!(buffer.ready(None));
        buffer
            .flush(&mut |chunk| {
                assert_eq!(chunk.len(), 208 * 1920 * 2);
                assert_eq!(chunk[0], 0.0);
                assert_eq!(chunk[chunk.len() - 1], 1.0);
                Ok(())
            })
            .unwrap();
        assert!(buffer.ready(None));
    }

    #[test]
    fn slow_decoder_builds_a_bounded_initial_reserve() {
        let mut buffer = StartBuffer::default();
        buffer.observe(1.9, 215040);
        assert!(buffer.ready(None));
        buffer.observe(5.1, 215040);
        buffer.pcm.resize(8 * 96000, 0.25);
        assert!(!buffer.ready(None));
        assert!(!buffer.ready(Some(30.0)));
        assert!(buffer.ready(Some(12.0)));
        let mut delivered = Vec::new();
        let mut send = |chunk: &[f32]| {
            delivered.extend_from_slice(chunk);
            Ok(())
        };
        buffer.flush(&mut send).unwrap();
        buffer.flush(&mut send).unwrap();
        assert_eq!(delivered, vec![0.25; 8 * 96000]);
        buffer.observe(5.1, 215040);
        buffer.pcm.resize(30 * 96000, 0.);
        assert!(buffer.ready(None));
    }

    #[test]
    fn continuous_playback_waits_only_for_the_first_transition() {
        assert_eq!(continuous_trigger(10.), None);
        assert_eq!(continuous_trigger(12.), None);
        let mid = continuous_trigger(20.).unwrap();
        let end = continuous_trigger(30.).unwrap();
        assert!((CONTEXT + 1..500).contains(&mid));
        // Launching at 694 left a 146 ms gap on the 750-code fixture.
        assert!((720..750).contains(&end));
        assert_eq!(continuous_trigger(31.), continuous_trigger(180.));
        assert!(continuous_trigger(180.).unwrap() < WINDOW_FRAMES);
        assert_eq!(Playback::from(true), Playback::Immediate);
        assert_eq!(Playback::from(false), Playback::Wav);
    }

    #[test]
    fn prepare_requires_residency_and_respects_prior_cancellation() {
        let opts = SongOptions {
            arrangement: None,
            caption: "piano".into(),
            lyrics: String::new(),
            duration: Some(30.),
            abc: false,
            seed: 42,
            bpm: None,
            keyscale: None,
            timesignature: None,
            greedy: false,
            dspark: false,
            temp_override: None,
            top_p_override: None,
        };
        let cancel = Cancellation::default();
        let mut session = Session::new(Path::new("/missing"), false);
        assert!(session.preload().is_err());
        assert!(
            session
                .prepare(&opts, &cancel)
                .unwrap_err()
                .contains("resident")
        );
        session.resident = true;
        cancel.cancel();
        assert!(
            session
                .prepare(&opts, &cancel)
                .unwrap_err()
                .contains("cancelled")
        );
        assert!(session.planner.is_none());
    }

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
