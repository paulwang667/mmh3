//! A single conversation. The caller alternates input and generation steps.
//! Playback markers always refer to samples actually consumed by the client.
use crate::{
    audio::AudioEncoder,
    codec::Codec,
    heads::{DecisionHead, Observation, StateHead},
    talker::Talker,
    thinker::{AcousticModel, Thinker, Tip},
    vision::Pipeline,
    weights::Weights,
};
use anyhow::{Result, ensure};
use mmh3_metal::{Device, ops::Array};
use serde_json::{Value, json};
use std::{
    borrow::Borrow,
    collections::VecDeque,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc::{self, Receiver, Sender, TryRecvError},
    },
    thread::{Builder, JoinHandle},
    time::{Duration, Instant},
};

pub const FRAME: usize = 2560;
pub const BLOCK: usize = 1920;
pub const LEAD_BLOCKS: usize = 6;
pub const MAX_PLAYBACK_STRIDE: usize = 6;
const LEAD: usize = LEAD_BLOCKS * BLOCK;
const WINDOW: usize = 24 * FRAME;

pub enum Event {
    Control(Value),
    Audio {
        turn: usize,
        start: usize,
        pcm: Vec<f32>,
    },
}

#[derive(Default)]
struct Playback {
    staged: Vec<Vec<f32>>,
    emitted: usize,
    played: usize,
    markers: Vec<usize>,
    stopping: Option<&'static str>,
    done: bool,
}

impl Playback {
    fn enqueue(
        &mut self,
        turn: usize,
        prebuffer: usize,
        pcm: Vec<f32>,
        completed: usize,
    ) -> Vec<Event> {
        self.markers.push(completed);
        if self.emitted != 0 || prebuffer == 1 {
            return vec![self.emit(turn, pcm)];
        }
        self.staged.push(pcm);
        if self.staged.len() < prebuffer {
            return vec![];
        }
        self.flush(turn)
    }

    fn emit(&mut self, turn: usize, pcm: Vec<f32>) -> Event {
        let start = self.emitted;
        self.emitted += BLOCK;
        Event::Audio { turn, start, pcm }
    }

    // A reply can finish before the startup buffer fills. Only advance the
    // ACK ceiling when audio is released to the player.
    fn flush(&mut self, turn: usize) -> Vec<Event> {
        std::mem::take(&mut self.staged)
            .into_iter()
            .map(|pcm| self.emit(turn, pcm))
            .collect()
    }

    fn acknowledge(&mut self, end: usize, confirm: bool) -> Result<()> {
        ensure!(!confirm || self.stopping.is_some(), "no stop pending");
        ensure!(
            (self.played..=self.emitted).contains(&end),
            "ACK outside emitted samples"
        );
        self.played = end;
        Ok(())
    }

    fn heard(&self) -> usize {
        (self.played / BLOCK)
            .checked_sub(1)
            .map_or(0, |i| self.markers[i])
    }

    fn ready(&self) -> bool {
        self.overlap_budget() > 0
    }

    // Absolute block positions in this turn. Publishing a block moves
    // the window forward. An ACK can open a slot without starting a new
    // job. A running worker counts its own unpublished results, so only
    // a new job uses the start of the range.
    fn production_window(
        &self,
        pending: &VecDeque<Step>,
        listening: bool,
    ) -> std::ops::Range<usize> {
        // Four released blocks cover two microphone deadlines. While
        // classifying, reserve the last slot until after the decision.
        // Staged startup blocks are not yet audible.
        let limit = if listening && self.emitted - self.played >= 4 * BLOCK {
            1
        } else {
            2
        };
        let mut next = self.markers.len();
        let end = next + self.overlap_budget().min(limit);
        for step in pending {
            match step {
                Step::EndAudio => return end..end,
                Step::Audio(..) => next += 1,
                Step::Text(_) | Step::EndText => {}
            }
        }
        next..end
    }

    fn overlap_budget(&self) -> usize {
        if self.stopping.is_some() || self.done {
            return 0;
        }
        let queued = self.emitted - self.played + self.staged.len() * BLOCK;
        ((LEAD - queued) / BLOCK).min(2)
    }
}

enum Step {
    Text(String),
    EndText,
    Audio(Vec<f32>, usize),
    EndAudio,
}

struct Reply {
    start: Tip,
    playback: Playback,
}

// Only one owner ever mutates the live conversation and speech caches.
// A worker may prepare bounded steps, but only Session publishes them.
struct Speaker {
    thinker: Thinker,
    talker: Talker,
    codec: Codec,
    max_new: usize,
    hidden: Vec<f32>,
    ids: Vec<u32>,
}

impl Speaker {
    fn generate(&mut self) -> Result<Step> {
        if self.talker.needs_input() {
            if self.ids.len() < self.max_new
                && let Some((id, features)) = self.thinker.next(&mut self.hidden)?
            {
                self.ids.push(id);
                self.talker.push(features);
                return Ok(Step::Text(self.thinker.text(&self.ids)));
            }
            self.talker.end_input();
            return Ok(Step::EndText);
        }
        if let Some((codes, completed)) = self.talker.advance()? {
            let pcm = self.codec.decode(&codes)?;
            ensure!(
                pcm.len() == BLOCK && pcm.iter().all(|x| x.is_finite()),
                "invalid codec output"
            );
            ensure!(completed <= self.ids.len(), "invalid token marker");
            Ok(Step::Audio(pcm, completed))
        } else {
            // Finish the provisional history while queued PCM is still playing.
            // The final ACK can then coincide with a microphone deadline without
            // a two-token Thinker pass on the listener thread. Stops still
            // restore Reply::start and replay only acknowledged tokens.
            self.thinker.finish()?;
            Ok(Step::EndAudio)
        }
    }

    fn prepare(
        &mut self,
        mut produced: usize,
        ceiling: &AtomicUsize,
        out: &Sender<Progress>,
        pause: &AtomicBool,
    ) -> Result<()> {
        // The last emitted code may ask for a token. Decode just that
        // token while the player is full, without advancing another block.
        while !pause.load(Ordering::Relaxed)
            && (produced < ceiling.load(Ordering::Relaxed) || self.talker.needs_input())
        {
            let step = self.generate()?;
            produced += usize::from(matches!(step, Step::Audio(..)));
            let done = matches!(step, Step::EndAudio);
            if out.send(Progress::Step(step)).is_err() || done {
                break;
            }
        }
        Ok(())
    }
}

enum Progress {
    Step(Step),
    Finished(Box<Speaker>, Result<()>, Instant),
}

enum Wait {
    Poll,
    Step,
    Speaker,
}

// The one Box<Speaker> is also the work permit. At most one bounded
// batch can be outstanding, including while Session is classifying input.
// Report steps immediately so the first block needn't wait for the second.
struct SpeechWorker {
    jobs: Option<Sender<(Box<Speaker>, usize)>>,
    results: Receiver<Progress>,
    // Absolute block count within this turn. Publishing a block or
    // receiving an ACK may grant another slot during a long GPU job.
    ceiling: Arc<AtomicUsize>,
    pause: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl SpeechWorker {
    fn new() -> Result<Self> {
        let (jobs, input) = mpsc::channel::<(Box<Speaker>, usize)>();
        let (output, results) = mpsc::channel();
        let pause = Arc::new(AtomicBool::new(false));
        let paused = pause.clone();
        let ceiling = Arc::new(AtomicUsize::new(0));
        let limit = ceiling.clone();
        let thread = Builder::new().name("edgein-speech".into()).spawn(move || {
            while let Ok((mut speaker, produced)) = input.recv() {
                let result = speaker.prepare(produced, &limit, &output, &paused);
                if output
                    .send(Progress::Finished(speaker, result, Instant::now()))
                    .is_err()
                {
                    break;
                }
            }
        })?;
        Ok(Self {
            jobs: Some(jobs),
            results,
            ceiling,
            pause,
            thread: Some(thread),
        })
    }
}

impl Drop for SpeechWorker {
    fn drop(&mut self) {
        self.pause.store(true, Ordering::Relaxed);
        drop(self.jobs.take());
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

#[derive(Default)]
struct PlaybackVad {
    detector: earshot::Detector,
    hold: usize,
}

impl PlaybackVad {
    fn quiet(&mut self, pcm: &[f32]) -> bool {
        const _: () = assert!(FRAME.is_multiple_of(earshot::FRAME_SIZE));
        // Feed every 16 ms slice, even after the first positive score. Favor
        // recall over precision: EdgeIn still decides whether to yield.
        let mut voice = false;
        for slice in pcm.chunks_exact(earshot::FRAME_SIZE) {
            voice |= self.detector.predict(slice).as_f32() >= 0.35;
        }
        if voice {
            self.hold = 2;
        } else if self.hold > 0 {
            self.hold -= 1;
        } else {
            return true;
        }
        false
    }
}

struct Microphone {
    vad: Option<PlaybackVad>,
    until_scan: usize,
    window: Vec<f32>,
    features: Option<Array>,
    pending: Vec<f32>,
    frames: usize,
    last_play: Option<usize>,
    silence: usize,
    active: bool,
    prev_speaking: bool,
    prev_endpoint: f32,
    speech_open: bool,
    next_decision: usize,
    acked: bool,
}

impl Default for Microphone {
    fn default() -> Self {
        Self {
            vad: None,
            until_scan: 0,
            window: vec![0.; WINDOW],
            features: None,
            pending: vec![],
            frames: 0,
            last_play: None,
            silence: 0,
            active: false,
            prev_speaking: false,
            prev_endpoint: 0.,
            speech_open: false,
            next_decision: 0,
            acked: false,
        }
    }
}

fn argmax(probs: &[f32]) -> usize {
    probs
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0
}

impl Microphone {
    // Only pace the independent acoustic window while the player is active.
    // Keep the first window, then scan every N frames. An open speech event
    // or a pause immediately returns to full-rate input.
    fn defer_state(&mut self, playing: bool, replying: bool, stride: usize) -> bool {
        if !playing || !replying || self.active || self.prev_speaking || self.speech_open {
            self.until_scan = 0;
            return false;
        }
        if self.until_scan == 0 {
            self.until_scan = stride - 1;
            return false;
        }
        self.until_scan -= 1;
        self.prev_endpoint = 0.;
        true
    }

    /// Retain all input. Return true only when a quiet playback frame can
    /// bypass the Metal classifier without leaving an open speech event.
    fn push(&mut self, frame: &[f32], playing: bool, replying: bool) -> bool {
        self.frames += 1;
        if playing {
            self.last_play = Some(self.frames);
        }
        self.acked = false;
        // A muted microphone can repeat the entire window. The classifier
        // is independent of conversation history, but StateHead also uses
        // playback timing and must run even when the samples stay the same.
        if self.window[WINDOW - FRAME..] != *frame
            || self.window[..WINDOW - FRAME] != self.window[FRAME..]
        {
            self.features = None;
            self.window.copy_within(FRAME.., 0);
            self.window[WINDOW - FRAME..].copy_from_slice(frame);
        }
        // Retain up to 15.36 s of the most recent uncommitted microphone audio.
        if self.pending.len() == 96 * FRAME {
            self.pending.drain(..FRAME);
        }
        self.pending.extend_from_slice(frame);
        let quiet = self.vad.as_mut().is_some_and(|vad| vad.quiet(frame));
        quiet && playing && replying && !self.active && !self.prev_speaking && !self.speech_open
    }

    fn observe(
        &mut self,
        state: [f32; 8],
        playing: bool,
        reply: bool,
        events: &mut Vec<Event>,
    ) -> Option<Observation> {
        let speaking = matches!(argmax(&state[..6]), 1 | 4);
        if speaking {
            self.active = true;
            self.next_decision = 0;
        }
        if self.frames > 1 && self.prev_speaking == speaking && self.speech_open != speaking {
            self.speech_open = speaking;
            events.push(Event::Control(json!({"type":if speaking{"speech_started"}else{"speech_stopped"},"frame":self.frames-2})));
        }
        let endpoint = state[0] + state[2];
        self.silence = if endpoint >= 0.5 { self.silence + 1 } else { 0 };
        let due = if reply {
            playing && state[4] >= 0.7
        } else {
            self.active
                && self.frames >= self.next_decision
                && endpoint.min(self.prev_endpoint) >= 0.55
        };
        self.prev_speaking = speaking;
        self.prev_endpoint = endpoint;
        if !due {
            return None;
        }
        if !reply {
            self.next_decision = self.frames + 3;
        }
        Some(Observation {
            state,
            playing: reply,
            silence: self.silence,
            since_play: self.last_play.map_or(50, |f| self.frames - f),
        })
    }
}

pub struct Session {
    vision: Pipeline,
    visual: Option<Tip>,
    camera: crate::media::CameraWindow,
    speaker: Option<Box<Speaker>>,
    worker: Option<SpeechWorker>,
    pending: VecDeque<Step>,
    acoustic: AcousticModel,
    last_overlap: Duration,
    encoder: AudioEncoder,
    state: StateHead,
    decision: DecisionHead,
    mic: Microphone,
    reply: Option<Reply>,
    turn: usize,
    prebuffer: usize,
    playback_stride: usize,
}

impl Session {
    /// Hold the first N blocks per reply, then stream subsequent blocks
    /// immediately. The default of one preserves first-block delivery.
    pub fn with_prebuffer_blocks(mut self, blocks: usize) -> Result<Self> {
        ensure!(
            (1..=LEAD_BLOCKS).contains(&blocks),
            "prebuffer must be 1..={LEAD_BLOCKS}"
        );
        self.prebuffer = blocks;
        Ok(self)
    }

    /// Enable the optional CPU speech detector during playback. The default
    /// runs the full acoustic model for every frame, including quiet ones.
    pub fn with_playback_vad(mut self) -> Self {
        self.playback_stride = 1;
        self.mic.until_scan = 0;
        self.mic.vad = Some(PlaybackVad::default());
        self
    }

    /// Disable VAD and run full-window classification every N playback
    /// frames. Values above one may delay or miss brief interruptions.
    pub fn with_playback_stride(mut self, frames: usize) -> Result<Self> {
        ensure!(
            (1..=MAX_PLAYBACK_STRIDE).contains(&frames),
            "playback stride must be 1..={MAX_PLAYBACK_STRIDE}"
        );
        self.mic.vad = None;
        self.mic.until_scan = 0;
        self.playback_stride = frames;
        Ok(self)
    }

    pub fn open(path: &Path, max_new: usize) -> Result<Self> {
        Self::load(path, max_new, false)
    }

    /// Use independent queues for the full microphone model and generation.
    pub fn open_parallel(path: &Path, max_new: usize) -> Result<Self> {
        Self::load(path, max_new, true)
    }

    fn load(path: &Path, max_new: usize, parallel: bool) -> Result<Self> {
        ensure!((1..=896).contains(&max_new), "max-new must be 1..896");
        let device = Device::new()?;
        let listen = if parallel {
            Device::new()?
        } else {
            device.clone()
        };
        if parallel {
            device.reuse_compute_encoder();
            listen.reuse_compute_encoder();
        }
        let weights = |name: &str| Weights::open(&path.join(name), &device);
        let audio = Weights::open(&path.join("model-v2m-audio.safetensors"), &listen)?;
        let special = audio.get("audio_special.weight", &[3, 2048])?;
        let (thinker, acoustic) = Thinker::open(path, device.clone(), &special, listen.clone())?;
        let encoder = AudioEncoder::load(&audio)?;
        drop(audio);
        let duplex = weights("model-duplex.safetensors")?;
        let state = if parallel {
            StateHead::load(&Weights::open(
                &path.join("model-duplex.safetensors"),
                &listen,
            )?)?
        } else {
            StateHead::load(&duplex)?
        };
        Ok(Self {
            vision: Pipeline::new(path.join("model-lm-0.safetensors"), device.clone()),
            visual: None,
            camera: Default::default(),
            speaker: Some(Box::new(Speaker {
                thinker,
                talker: Talker::load(&duplex)?,
                codec: Codec::load(&duplex)?,
                max_new,
                ids: vec![],
                hidden: vec![],
            })),
            worker: parallel.then(SpeechWorker::new).transpose()?,
            pending: VecDeque::new(),
            acoustic,
            last_overlap: Duration::ZERO,
            encoder,
            state,
            decision: DecisionHead::load(&weights("decision.safetensors")?)?,
            mic: Microphone::default(),
            reply: None,
            turn: 0,
            prebuffer: 1,
            playback_stride: 1,
        })
    }

    pub fn ready(&self) -> bool {
        self.reply.as_ref().is_some_and(|r| r.playback.ready())
    }
    pub fn replying(&self) -> bool {
        self.reply.is_some()
    }

    pub fn can_attach_visual(&self) -> bool {
        !self.replying() && !self.mic.speech_open && !self.mic.prev_speaking && !self.mic.active
    }

    fn prefetch_camera(&mut self) {
        if self.worker.is_some() && !self.replying() {
            self.vision.prefetch(&self.camera.0);
        }
    }

    /// Stage a single image for the next accepted text or microphone turn.
    pub fn attach_image(&mut self, image: &image::RgbImage) -> Result<()> {
        ensure!(
            self.can_attach_visual(),
            "attach visuals before starting a turn"
        );
        let features = self.vision.image(image)?;
        self.visual = Some(
            self.speaker
                .as_mut()
                .unwrap()
                .thinker
                .stage_visual(&[features])?,
        );
        self.camera.0.clear();
        self.vision.clear();
        Ok(())
    }

    /// Supply sampled video or camera frames with relative presentation times.
    pub fn attach_video(&mut self, frames: &[(f64, image::RgbImage)]) -> Result<()> {
        ensure!(
            self.can_attach_visual(),
            "attach visuals before starting a turn"
        );
        self.stage_frames(frames)?;
        self.camera.0.clear();
        self.vision.clear();
        Ok(())
    }

    fn stage_frames<T: Borrow<image::RgbImage>>(&mut self, frames: &[(f64, T)]) -> Result<()> {
        ensure!(
            (1..=crate::media::MAX_SAMPLES).contains(&frames.len()),
            "expected 1..=8 frames"
        );
        ensure!(
            frames.iter().all(|(t, img)| t.is_finite()
                && *t >= 0.
                && img.borrow().dimensions() == frames[0].1.borrow().dimensions())
                && frames.windows(2).all(|p| p[0].0 < p[1].0),
            "expected equal frame sizes and increasing timestamps"
        );
        let features = self.vision.video(frames)?;
        self.visual = Some(
            self.speaker
                .as_mut()
                .unwrap()
                .thinker
                .stage_visual(&features)?,
        );
        Ok(())
    }

    /// Accept camera samples during playback. Parallel sessions prepare complete
    /// pairs only when the speaker is idle.
    /// The latest eight frames belong to the next accepted user turn.
    pub fn push_camera_frame(&mut self, seconds: f64, image: image::RgbImage) -> Result<usize> {
        let count = self.camera.push(seconds, image)?;
        self.visual = None;
        self.prefetch_camera();
        Ok(count)
    }

    fn prepare_camera(&mut self) -> Result<()> {
        if self.camera.0.is_empty() {
            return Ok(());
        }
        let pending = std::mem::take(&mut self.camera);
        if let Err(e) = self.stage_frames(&pending.0) {
            self.camera = pending;
            return Err(e);
        }
        self.vision.clear();
        Ok(())
    }

    pub fn clear_visual(&mut self) {
        self.camera.0.clear();
        self.vision.clear();
        self.visual = None;
    }

    /// Start a typed turn using the same history and playback protocol as speech.
    pub fn prompt(&mut self, text: &str) -> Result<Vec<Event>> {
        ensure!(
            !self.replying(),
            "finish or interrupt the current reply first"
        );
        ensure!(
            !self.mic.speech_open && !self.mic.prev_speaking && !self.mic.active,
            "speech in progress"
        );
        Thinker::validate_prompt(text)?;
        self.prepare_camera()?;
        let speaker = self.speaker.as_mut().unwrap();
        let live = speaker.thinker.snapshot()?;
        let result = speaker
            .thinker
            .prompt(text, self.visual.as_ref(), speaker.max_new)
            .and_then(|hidden| self.start_reply(hidden));
        match result {
            Ok(start) => Ok(vec![start]),
            Err(e) => {
                self.speaker.as_mut().unwrap().thinker.restore(&live)?;
                Err(e)
            }
        }
    }

    fn start_reply(&mut self, hidden: Vec<f32>) -> Result<Event> {
        let speaker = self.speaker.as_mut().unwrap();
        let start = speaker.thinker.snapshot()?;
        self.visual = None;
        self.turn += 1;
        speaker.talker.reset(42);
        speaker.codec.reset();
        speaker.ids.clear();
        speaker.hidden = hidden;
        self.reply = Some(Reply {
            start,
            playback: Playback::default(),
        });
        self.mic.pending.clear();
        self.mic.active = false;
        self.mic.until_scan = 0;
        Ok(Event::Control(json!({"type":"start","turn":self.turn})))
    }

    // Drain completed steps without blocking the listener. A decision or
    // rollback waits for all steps so the live model is back in Session.
    fn collect(&mut self, wait: Wait) -> Result<Option<Instant>> {
        if self.speaker.is_some() {
            return Ok(None);
        }
        let rx = &self.worker.as_ref().unwrap().results;
        loop {
            let progress = if matches!(wait, Wait::Speaker)
                || (matches!(wait, Wait::Step) && self.pending.is_empty())
            {
                rx.recv()
                    .map_err(|_| anyhow::anyhow!("speech worker stopped"))?
            } else {
                match rx.try_recv() {
                    Ok(progress) => progress,
                    Err(TryRecvError::Empty) => return Ok(None),
                    Err(TryRecvError::Disconnected) => anyhow::bail!("speech worker stopped"),
                }
            };
            match progress {
                Progress::Step(step) => self.pending.push_back(step),
                Progress::Finished(speaker, result, end) => {
                    self.speaker = Some(speaker);
                    result?;
                    return Ok(Some(end));
                }
            }
        }
    }

    pub fn has_pending_output(&self) -> bool {
        self.ready() && !self.pending.is_empty()
    }

    /// Refresh the running job's limit or start an idle worker. At most
    /// two blocks may be prepared ahead of publication at any time.
    pub fn prefetch(&mut self) -> Result<()> {
        self.schedule(false)
    }

    fn schedule(&mut self, listening: bool) -> Result<()> {
        self.collect(Wait::Poll)?;
        let Some(worker) = &self.worker else {
            return Ok(());
        };
        let Some(reply) = &self.reply else {
            return Ok(());
        };
        let window = reply.playback.production_window(&self.pending, listening);
        worker.ceiling.store(window.end, Ordering::Relaxed);
        if !window.is_empty()
            && let Some(speaker) = self.speaker.take()
        {
            worker.pause.store(false, Ordering::Relaxed);
            worker
                .jobs
                .as_ref()
                .unwrap()
                .send((speaker, window.start))
                .map_err(|_| anyhow::anyhow!("speech worker stopped"))?;
        }
        Ok(())
    }

    /// Schedule available work and check for publishable steps without waiting on the GPU.
    pub fn can_tick(&mut self) -> Result<bool> {
        self.prefetch()?;
        Ok(self.ready() && (self.worker.is_none() || !self.pending.is_empty()))
    }

    /// Wall time with both host tasks in flight, including their GPU waits.
    pub fn last_overlap(&self) -> Duration {
        self.last_overlap
    }

    fn record_overlap(&mut self, start: Instant) -> Result<()> {
        if self.speaker.is_none() {
            let end = Instant::now();
            let finished = self.collect(Wait::Poll)?.unwrap_or(end);
            self.last_overlap += finished.min(end).saturating_duration_since(start);
        }
        Ok(())
    }

    pub fn feed(&mut self, pcm: &[f32], playing: Option<bool>) -> Result<Vec<Event>> {
        ensure!(
            pcm.len() == FRAME && pcm.iter().all(|x| x.is_finite()),
            "expected one finite 160 ms frame"
        );
        let playing = playing.unwrap_or(self.mic.acked);
        self.last_overlap = Duration::ZERO;
        if self.mic.push(pcm, playing, self.replying()) {
            self.mic.silence += 1;
            // Never reuse an endpoint score across an unclassified interval.
            self.mic.prev_endpoint = 0.;
            return Ok(vec![Event::Control(json!({
                "type":"consumed", "frame":self.mic.frames-1, "vad_skipped":true
            }))]);
        }
        if self
            .mic
            .defer_state(playing, self.replying(), self.playback_stride)
        {
            return Ok(vec![Event::Control(json!({
                "type":"consumed", "frame":self.mic.frames-1, "state_deferred":true
            }))]);
        }
        let gap = self.mic.last_play.map_or(0, |f| self.mic.frames - f);
        self.schedule(true)?;
        self.vision.listening(true);
        let state = self.classify_frame(playing, gap);
        self.vision.listening(false);
        let state = state?;
        let mut events = vec![];
        let previous = self.mic.prev_speaking;
        let obs = self
            .mic
            .observe(state, playing, self.replying(), &mut events);
        if std::env::var_os("EDGEIN_TRACE").is_some() {
            eprintln!("frame {}: {state:.3?}", self.mic.frames - 1);
        }
        if let Some(r) = &self.reply
            && r.playback.played == 0
            && previous
            && self.mic.prev_speaking
        {
            events.extend(self.interrupt("speech_before_playback")?);
        } else if let Some(obs) = obs
            && self
                .reply
                .as_ref()
                .is_none_or(|r| r.playback.stopping.is_none())
        {
            self.decide(obs, &mut events)?;
        }
        events.push(Event::Control(
            json!({"type":"consumed","frame":self.mic.frames-1}),
        ));
        self.prefetch_camera();
        Ok(events)
    }

    fn classify_frame(&mut self, playing: bool, gap: usize) -> Result<[f32; 8]> {
        let mut start = Instant::now();
        let features = match &self.mic.features {
            Some(features) => features,
            None => {
                let audio = self.encoder.encode_state_array(&self.mic.window)?;
                // An ACK may have opened a second slot while a one-block
                // job was already running. Refill before the listener stack
                // instead of leaving speech idle until the state readback.
                if self.speaker.is_none() {
                    self.record_overlap(start)?;
                    if self.speaker.is_some() {
                        self.schedule(true)?;
                    }
                    start = Instant::now();
                }
                self.mic.features.insert(self.acoustic.classify(&audio)?)
            }
        };
        let state = self.state.run(features, playing, gap)?;
        self.record_overlap(start)?;
        Ok(state)
    }

    fn decide(&mut self, obs: Observation, events: &mut Vec<Event>) -> Result<()> {
        // Finish the current step while encoding the candidate. Keep its
        // output in case the decision is to continue the original reply.
        if let Some(worker) = &self.worker {
            worker.pause.store(true, Ordering::Relaxed);
        }
        let mut audio = vec![];
        for piece in self.mic.pending.chunks(48 * FRAME) {
            audio.extend(self.encoder.encode(piece)?);
        }
        self.collect(Wait::Speaker)?;
        let speaker = self.speaker.as_mut().unwrap();
        let live = speaker.thinker.snapshot()?;
        // Speculative activation taps must never become part of a live
        // reply, even if the candidate exceeds the context limit.
        let attempt = (|| -> Result<_> {
            if let Some(reply) = &self.reply {
                speaker
                    .thinker
                    .truncate(&reply.start, &speaker.ids[..reply.playback.heard()])?;
            }
            let candidate = speaker.thinker.candidate(&audio, speaker.max_new)?;
            let p =
                self.decision
                    .run(&candidate.first, &candidate.last, &candidate.suffix, &obs)?;
            Ok((candidate, p))
        })();
        let (candidate, p) = match attempt {
            Ok(pair) => pair,
            Err(e) => {
                speaker.thinker.restore(&live)?;
                return Err(e);
            }
        };
        let action = match (obs.playing, argmax(&p)) {
            (_, 2) => "ignore",
            (true, 0) => "yield",
            (true, _) => "continue",
            (false, 0) if p[0] >= 0.548 => "answer",
            _ => "listen",
        };
        events.push(Event::Control(
            json!({"type":"decision","frame":self.mic.frames-1,
            "action":action,"probabilities":p,"playback":obs.playing}),
        ));
        if action == "answer" {
            // Keep the classifier on its original audio-only distribution.
            if !self.camera.0.is_empty() {
                // Stage against the history before the speculative audio rows.
                speaker.thinker.restore(&live)?;
                self.prepare_camera()?;
            }
            let hidden = if let Some(tip) = &self.visual {
                let speaker = self.speaker.as_mut().unwrap();
                speaker.thinker.visual_audio(tip, &audio, speaker.max_new)
            } else {
                Ok(candidate.hidden)
            };
            match hidden.and_then(|h| self.start_reply(h)) {
                Ok(event) => events.push(event),
                Err(e) => {
                    self.speaker.as_mut().unwrap().thinker.restore(&live)?;
                    return Err(e);
                }
            }
        } else {
            speaker.thinker.restore(&live)?;
            if action == "ignore" {
                self.mic.active = false;
            }
            if action == "yield" {
                events.extend(self.interrupt("yield")?);
            }
        }
        Ok(())
    }

    /// Publish only after the microphone decision. Work done in parallel
    /// never increases the ACK ceiling or heard-token count before this point.
    pub fn tick(&mut self) -> Result<Vec<Event>> {
        if !self.ready() {
            return Ok(vec![]);
        }
        self.prefetch()?;
        if self.pending.is_empty() {
            self.collect(Wait::Step)?;
        }
        let r = self.reply.as_mut().unwrap();
        let step = match self.pending.pop_front() {
            Some(step) => step,
            None => self.speaker.as_mut().unwrap().generate()?,
        };
        match step {
            Step::Text(text) => Ok(vec![Event::Control(
                json!({"type":"text","turn":self.turn,"text":text}),
            )]),
            Step::EndText => Ok(vec![]),
            Step::Audio(pcm, completed) => {
                Ok(r.playback
                    .enqueue(self.turn, self.prebuffer, pcm, completed))
            }
            Step::EndAudio => {
                r.playback.done = true;
                if !r.playback.staged.is_empty() {
                    return Ok(r.playback.flush(self.turn));
                }
                self.settle(false)
            }
        }
    }

    pub fn acknowledge(
        &mut self,
        turn: usize,
        end: usize,
        confirm_stop: bool,
    ) -> Result<Vec<Event>> {
        if turn != self.turn || self.reply.is_none() {
            return Ok(vec![]);
        }
        let p = &mut self.reply.as_mut().unwrap().playback;
        let previous = p.played;
        p.acknowledge(end, confirm_stop)?;
        self.mic.acked |= end > previous;
        self.settle(confirm_stop)
    }

    pub fn interrupt(&mut self, reason: &'static str) -> Result<Vec<Event>> {
        let Some(r) = &mut self.reply else {
            return Ok(vec![]);
        };
        let p = &mut r.playback;
        if p.stopping.is_some() {
            return Ok(vec![]);
        }
        p.stopping = Some(reason);
        if let Some(worker) = &self.worker {
            worker.pause.store(true, Ordering::Relaxed);
        }

        if p.played == p.emitted {
            return self.settle(true);
        }
        Ok(vec![Event::Control(
            json!({"type":"stop_requested","turn":self.turn,"reason":reason,
        "played_samples":p.played,"emitted_samples":p.emitted}),
        )])
    }

    fn settle(&mut self, stop: bool) -> Result<Vec<Event>> {
        let p = &self.reply.as_ref().unwrap().playback;
        if !stop && (!p.done || p.stopping.is_some() || p.played != p.emitted) {
            return Ok(vec![]);
        }
        self.collect(Wait::Speaker)?;
        let speaker = self.speaker.as_mut().unwrap();
        self.pending.clear();
        let r = self.reply.take().unwrap();
        let mut end = json!({"turn":self.turn,"played_samples":r.playback.played});
        if let Some(reason) = r.playback.stopping {
            let heard = &speaker.ids[..r.playback.heard()];
            speaker.thinker.truncate(&r.start, heard)?;
            end["type"] = json!("stop");
            end["reason"] = json!(reason);
            end["text"] = json!(speaker.thinker.text(heard));
        } else {
            end["type"] = json!("end");
            end["text"] = json!(speaker.thinker.text(&speaker.ids));
        }
        self.prefetch_camera();
        Ok(vec![Event::Control(end)])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn active_worker_can_refill_after_ack_without_double_counting_pending_audio() {
        let mut p = Playback::default();
        let mut pending = VecDeque::from([Step::Text("a".into()), Step::Audio(vec![], 1)]);
        assert_eq!(p.production_window(&pending, false), 1..2);
        for _ in 0..5 {
            p.enqueue(1, 3, vec![], 1);
        }
        assert_eq!(p.production_window(&pending, false), 6..6);
        p.acknowledge(BLOCK - 1, false).unwrap();
        assert!(p.production_window(&pending, false).is_empty());
        p.acknowledge(BLOCK, false).unwrap();
        p.acknowledge(BLOCK, false).unwrap();
        assert_eq!(p.production_window(&pending, false), 6..7);
        assert_eq!(p.production_window(&pending, true), 6..6);
        p.acknowledge(5 * BLOCK, false).unwrap();
        assert_eq!(p.production_window(&pending, true), 6..7);
        pending.push_back(Step::EndAudio);
        assert!(p.production_window(&pending, false).is_empty());
    }

    #[test]
    fn listening_limit_counts_only_audio_released_to_the_player() {
        let mut p = Playback::default();
        let pending = VecDeque::new();
        for _ in 0..4 {
            p.enqueue(1, 5, vec![], 1);
        }
        assert_eq!(p.production_window(&pending, true), 4..6);
        p.flush(1);
        assert_eq!(p.production_window(&pending, true), 4..5);
        assert_eq!(p.production_window(&pending, false), 4..6);
        p.stopping = Some("yield");
        assert!(p.production_window(&pending, false).is_empty());
    }

    #[test]
    fn overlap_budget_includes_staged_and_unacknowledged_samples() {
        let mut p = Playback::default();
        assert_eq!(p.overlap_budget(), 2);
        for _ in 0..5 {
            p.enqueue(1, 6, vec![0.; BLOCK], 0);
        }
        assert_eq!(p.overlap_budget(), 1);
        p.enqueue(1, 6, vec![0.; BLOCK], 0);
        assert_eq!(p.overlap_budget(), 0);
        p.acknowledge(BLOCK - 1, false).unwrap();
        assert_eq!(p.overlap_budget(), 0);
        p.acknowledge(BLOCK, false).unwrap();
        assert_eq!(p.overlap_budget(), 1);
        p.stopping = Some("yield");
        assert_eq!(p.overlap_budget(), 0);
    }

    #[test]
    fn playback_stride_keeps_input_and_resumes_on_speech_or_pause() {
        let mut mic = Microphone::default();
        let mut runs = vec![];
        for i in 0..11 {
            let frame = [i as f32; FRAME];
            assert!(!mic.push(&frame, true, true));
            if !mic.defer_state(true, true, 4) {
                runs.push(i);
            }
        }
        assert_eq!(runs, [0, 4, 8]);
        assert_eq!(mic.pending.len(), 11 * FRAME);
        assert_eq!(&mic.window[WINDOW - mic.pending.len()..], mic.pending);
        assert_eq!(mic.last_play, Some(11));
        assert!(!mic.defer_state(false, true, 4));
        assert!(!mic.defer_state(true, true, 4));
        mic.prev_speaking = true;
        assert!(!mic.defer_state(true, true, 4));
        mic.prev_speaking = false;
        mic.speech_open = true;
        assert!(!mic.defer_state(true, true, 4));
        mic.speech_open = false;
        mic.active = true;
        assert!(!mic.defer_state(true, true, 4));
        mic.active = false;
        assert!(!mic.defer_state(true, false, 4));
        for _ in 0..8 {
            assert!(!mic.defer_state(true, true, 1));
        }
    }

    #[test]
    fn staged_pcm_cannot_be_acked_and_flushes_once_in_order() {
        let mut p = Playback::default();
        for i in 0..3 {
            assert!(p.enqueue(7, 4, vec![i as f32; BLOCK], i).is_empty());
            assert!(p.ready());
            assert!(p.acknowledge(1, false).is_err());
        }
        for (i, event) in p.enqueue(7, 4, vec![3.; BLOCK], 3).into_iter().enumerate() {
            let Event::Audio { turn, start, pcm } = event else {
                panic!()
            };
            assert_eq!((turn, start, pcm[0]), (7, i * BLOCK, i as f32));
        }
        assert_eq!(p.emitted, 4 * BLOCK);
        assert_eq!(p.heard(), 0);
        p.acknowledge(2 * BLOCK, false).unwrap();
        assert_eq!(p.heard(), 1);
        assert_eq!(p.enqueue(7, 4, vec![4.; BLOCK], 4).len(), 1);
        assert!(p.flush(7).is_empty());
    }

    #[test]
    fn short_and_full_preroll_do_not_deadlock() {
        let mut p = Playback::default();
        assert!(p.enqueue(1, LEAD_BLOCKS, vec![0.; BLOCK], 1).is_empty());
        assert_eq!(p.flush(1).len(), 1);
        assert_eq!(p.emitted, BLOCK);
        let mut p = Playback::default();
        for _ in 0..LEAD_BLOCKS {
            assert!(p.ready());
            p.enqueue(1, LEAD_BLOCKS, vec![0.; BLOCK], 1);
        }
        assert_eq!(p.emitted, LEAD);
        assert!(!p.ready());
    }

    #[test]
    fn playback_vad_only_gates_quiet_playback() {
        let mut mic = Microphone::default();
        let quiet = [0.; FRAME];
        assert!(!mic.push(&quiet, true, true));
        mic.vad = Some(PlaybackVad::default());
        assert!(!mic.push(&quiet, false, true));
        assert!(!mic.push(&quiet, true, false));
        assert!(mic.push(&quiet, true, true));
        assert_eq!(mic.last_play, Some(4));
        assert_eq!(mic.pending.len(), 4 * FRAME);
        mic.active = true;
        assert!(!mic.push(&quiet, true, true));
        mic.active = false;
        mic.speech_open = true;
        assert!(!mic.push(&quiet, true, true));
        mic.speech_open = false;
        mic.prev_speaking = true;
        assert!(!mic.push(&quiet, true, true));
        mic.prev_speaking = false;
        mic.vad.as_mut().unwrap().hold = 2;
        assert!(!mic.push(&quiet, true, true));
        assert!(!mic.push(&quiet, true, true));
        assert!(mic.push(&quiet, true, true));
    }

    #[test]
    fn only_identical_windows_reuse_acoustic_features() {
        let mut mic = Microphone::default();
        let quiet = [0.; FRAME];
        mic.push(&quiet, false, false);
        let d = Device::new().unwrap();
        let features = Array::from_f32(&d, 1, 1, &[42.]).unwrap();
        mic.features = Some(features.clone());
        mic.push(&quiet, true, true);
        assert_eq!(mic.features.as_ref().unwrap().to_f32().unwrap(), [42.]);
        assert_eq!(mic.last_play, Some(2));
        assert_eq!(mic.pending.len(), FRAME * 2);
        let mut voice = quiet;
        voice[10] = 0.5;
        mic.push(&voice, true, true);
        assert!(mic.features.is_none());
        // An identical new frame can still shift speech inside the window.
        for _ in 0..WINDOW / FRAME {
            mic.features = Some(features.clone());
            mic.push(&quiet, false, false);
            assert!(mic.features.is_none());
        }
        mic.features = Some(features);
        mic.push(&quiet, false, false);
        assert!(mic.features.is_some());
    }

    #[test]
    fn playback_never_commits_queued_audio() {
        let mut p = Playback {
            emitted: LEAD,
            markers: vec![0, 1, 1, 2, 2, 3],
            ..Default::default()
        };
        assert!(!p.ready());
        assert!(p.acknowledge(LEAD + 1, false).is_err());
        assert!(p.acknowledge(1, true).is_err());
        p.acknowledge(BLOCK * 2 - 1, false).unwrap();
        assert_eq!(p.heard(), 0);
        assert!(p.ready());
        p.stopping = Some("yield");
        assert!(!p.ready());
        p.acknowledge(BLOCK * 2, true).unwrap();
        assert_eq!(p.heard(), 1);
        assert!(p.acknowledge(1, false).is_err());
    }

    #[test]
    fn triggers_require_speech_then_two_endpoints_or_one_interrupt() {
        let mut mic = Microphone::default();
        let mut observe = |idx: usize, playing: bool| {
            mic.push(&[0.; FRAME], playing, playing);
            let mut state = [0.; 8];
            state[idx] = 1.;
            mic.observe(state, playing, playing, &mut vec![]).is_some()
        };
        assert!(!observe(0, false));
        assert!(!observe(0, false));
        assert!(!observe(1, false));
        assert!(!observe(2, false));
        assert!(observe(0, false));
        assert!(!observe(0, false));
        assert!(observe(4, true));
    }
}
