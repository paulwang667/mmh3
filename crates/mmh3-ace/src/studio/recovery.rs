//! Crash-safe song and project batch checkpoints. WAV previews are disposable.
//! File locks follow the active inode across atomic replacements.
use super::audio::{DiffusionJournal, Journal, Replayed, Stage};
use super::*;
use crate::engine::PreparedPlan;
use std::{
    cell::RefCell,
    os::unix::fs::{MetadataExt, OpenOptionsExt},
    sync::atomic::{AtomicU64, Ordering},
};

const LIMIT: u64 = 64 * 1024 * 1024;
const MAGIC: &[u8] = b"ACE-R1\n";
const BATCH_MAGIC: &[u8] = b"ACE-R2\n";

fn one() -> usize {
    1
}
fn song() -> String {
    "song".into()
}

/// Store the resolved edit geometry, not a path or a second copy of the base PCM.
#[derive(Clone, Serialize, Deserialize)]
pub(super) struct SavedEdit {
    pub session_crc32: u32,
    start: usize,
    suffix: usize,
    count: usize,
    insertion: Option<(usize, Section)>,
    matching: bool,
    fade_frames: usize,
}

impl SavedEdit {
    pub fn new(edit: &Edit<'_>, fade_frames: usize, session_crc32: u32) -> Self {
        Self {
            session_crc32,
            start: edit.range.start,
            suffix: edit.suffix_start(),
            count: edit.code_count(),
            insertion: edit.insertion.clone(),
            matching: edit.matching,
            fade_frames,
        }
    }

    pub fn restore<'a>(&self, base: &'a Take) -> Result<Edit<'a>> {
        let edit = if let Some((pos, section)) = &self.insertion {
            base.insert(
                pos.checked_add(1).ok_or("invalid insert position")?,
                section.clone(),
            )?
        } else if self.start == base.codes().len() {
            base.extend(self.count)?
        } else {
            let edit = base.repaint(self.start..self.suffix)?;
            if edit.code_count() == self.count {
                edit
            } else {
                edit.resize(self.count)?
            }
        };
        if edit.range.start != self.start
            || edit.suffix_start() != self.suffix
            || edit.code_count() != self.count
        {
            return Err("checkpoint edit does not match parent".into());
        }
        Ok(edit.match_loudness(self.matching))
    }
}

#[derive(Clone, Serialize, Deserialize)]
pub(super) struct Origin {
    pub id: String,
    pub parent: Option<u64>,
    pub label: String,
    pub first: bool,
    #[serde(default = "song")]
    pub operation: String,
    #[serde(default = "one")]
    pub candidate: usize,
    #[serde(default = "one")]
    pub total_takes: usize,
    #[serde(default)]
    pub edit: Option<SavedEdit>,
}

impl Origin {
    pub fn publication(&self) -> String {
        if self.candidate == 1 {
            self.id.clone()
        } else {
            format!("{}:{}", self.id, self.candidate)
        }
    }
}

#[derive(Serialize, Deserialize)]
struct State {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    origin: Option<Origin>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    audio_nonce: Option<u64>,
    options: SongOptions,
    music_seed: u64,
    nfe: usize,
    plan: Option<PreparedPlan>,
    codes: Vec<u64>,
}

impl State {
    fn composition<'a>(&self) -> Composition<'a> {
        Composition {
            options: self.options.clone(),
            edit: None,
            first_music_seed: self.music_seed,
            takes: 1,
            fade_frames: 0,
            nfe: self.nfe,
        }
    }
    fn validate(&self) -> Result<usize> {
        let origin = self.origin.as_ref();
        if let Some(o) = origin
            && (o.candidate == 0
                || o.candidate > o.total_takes
                || (o.candidate > 1 && o.first)
                || self
                    .music_seed
                    .checked_add((o.total_takes - o.candidate) as u64)
                    .is_none()
                || self.options.dspark)
        {
            return Err("invalid candidate sequence".into());
        }
        let composition = self.composition();
        let natural = origin.is_some_and(|o| o.operation == "generate");
        let total = if let Some(Origin {
            edit: Some(edit),
            parent,
            operation,
            ..
        }) = origin
        {
            composition.validate()?;
            if edit.count == 0
                || edit.count > MAX_CODES
                || parent.is_none()
                || !matches!(
                    operation.as_str(),
                    "extend" | "repaint" | "insert" | "reprise"
                )
            {
                return Err("invalid edit checkpoint".into());
            }
            edit.count
        } else if natural {
            composition.validate_take()?;
            self.options
                .duration
                .map_or(MAX_CODES, |d| (d * MUSIC_TOKEN_RATE_HZ).floor() as usize)
        } else {
            if origin.is_some_and(|o| !matches!(o.operation.as_str(), "song" | "render")) {
                return Err("invalid checkpoint operation".into());
            }
            composition.song_codes()?
        };
        if self.nfe > 128
            || self.codes.len() > total
            || self.codes.iter().any(|&c| c >= 32768)
            || (!self.codes.is_empty() && self.plan.is_none())
            || self.plan.as_ref().is_some_and(|p| {
                p.music_prefix_text.is_empty()
                    || (!natural && Some(p.condition.duration_seconds) != self.options.duration)
                    || (natural && (p.music_limit > MAX_CODES || p.music_limit < self.codes.len()))
            })
        {
            return Err("invalid recovery data".into());
        }
        Ok(total)
    }
}

/// An exclusive lease on one interrupted or running song candidate.
pub struct Recovery {
    path: PathBuf,
    file: RefCell<Option<fs::File>>,
    state: RefCell<State>,
    total: usize,
    replayed: Replayed,
}

fn io(e: std::io::Error) -> String {
    format!("recovery file: {e}")
}

impl Recovery {
    pub fn create(song: &Composition<'_>, index: usize, path: &Path) -> Result<Self> {
        Self::start(song, index, path, None)
    }

    pub(super) fn start(
        song: &Composition<'_>,
        index: usize,
        path: &Path,
        origin: Option<Origin>,
    ) -> Result<Self> {
        if origin.is_none() {
            song.song_codes()?;
        } else {
            song.validate()?;
        }
        let mut options = song.options.clone();
        if let Some(edit) = &song.edit {
            options.duration = Some(edit.seconds());
        }
        if index >= song.takes {
            return Err("invalid take index".into());
        }
        let state = State {
            origin,
            audio_nonce: None,
            options,
            music_seed: song.first_music_seed + index as u64,
            nfe: song.nfe,
            plan: None,
            codes: Vec::new(),
        };
        let total = state.validate()?;
        let checkpoint = Self {
            path: path.to_owned(),
            file: RefCell::new(None),
            state: RefCell::new(state),
            replayed: Replayed::default(),
            total,
        };
        checkpoint.commit(true)?;
        Ok(checkpoint)
    }

    pub fn open(path: &Path) -> Result<Self> {
        use std::io::Read;
        if !path.symlink_metadata().map_err(io)?.is_file() {
            return Err("expected a regular recovery file".into());
        }
        let mut file = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)
            .map_err(io)?;
        file.try_lock().map_err(|_| "recovery already in use")?;
        let mut bytes = Vec::new();
        (&mut file)
            .take(LIMIT + 1)
            .read_to_end(&mut bytes)
            .map_err(io)?;
        if bytes.len() as u64 > LIMIT
            || !(bytes.starts_with(MAGIC) || bytes.starts_with(BATCH_MAGIC))
            || bytes.len() < MAGIC.len() + 4
        {
            return Err("invalid recovery file".into());
        }
        let (crc, json) = bytes[MAGIC.len()..].split_at(4);
        if crc != crc32fast::hash(json).to_le_bytes() {
            return Err("damaged recovery file".into());
        }
        let state: State =
            serde_json::from_slice(json).map_err(|e| format!("invalid recovery: {e}"))?;
        let total = state.validate()?;
        let checkpoint = Self {
            path: path.to_owned(),
            file: RefCell::new(Some(file)),
            state: RefCell::new(state),
            replayed: Replayed::default(),
            total,
        };
        checkpoint.check_owner()?;
        Ok(checkpoint)
    }

    fn check_owner(&self) -> Result<()> {
        let current = self.path.symlink_metadata().map_err(io)?;
        let held = self.file.borrow();
        let expected = held
            .as_ref()
            .ok_or("closed recovery")?
            .metadata()
            .map_err(io)?;
        if (current.dev(), current.ino()) != (expected.dev(), expected.ino()) {
            return Err("recovery file changed".into());
        }
        Ok(())
    }

    fn commit(&self, create: bool) -> Result<()> {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let json = serde_json::to_vec(&*self.state.borrow()).map_err(|e| e.to_string())?;
        if (json.len() + MAGIC.len() + 4) as u64 > LIMIT {
            return Err("recovery data too large".into());
        }
        let tmp = self.path.with_file_name(format!(
            ".ace-{}-{}-{}.tmp",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&tmp)
            .map_err(io)?;
        let result = (|| -> Result<()> {
            file.try_lock().map_err(|e| e.to_string())?;
            let magic = if self.state.borrow().origin.is_some() {
                BATCH_MAGIC
            } else {
                MAGIC
            };
            file.write_all(magic)
                .and_then(|_| file.write_all(&crc32fast::hash(&json).to_le_bytes()))
                .and_then(|_| file.write_all(&json))
                .and_then(|_| file.sync_all())
                .map_err(io)?;
            if create {
                fs::hard_link(&tmp, &self.path).map_err(io)?;
            } else {
                self.check_owner()?;
                fs::rename(&tmp, &self.path).map_err(io)?;
            }
            *self.file.borrow_mut() = Some(file);
            Ok(())
        })();
        let _ = fs::remove_file(tmp);
        result
    }

    pub(super) fn origin(&self) -> Option<Origin> {
        self.state.borrow().origin.clone()
    }

    pub(super) fn belongs_to(&self, path: &Path) -> bool {
        self.path == path
    }

    pub fn checkpoint_id(&self) -> Option<String> {
        self.origin().map(|o| o.id)
    }

    fn audio_key(&self, nonce: u64) -> Result<u32> {
        let s = self.state.borrow();
        let key = serde_json::to_vec(&(nonce, &s.origin, &s.options, s.music_seed, s.nfe))
            .map_err(|e| e.to_string())?;
        Ok(crc32fast::hash(&key))
    }

    pub(crate) fn journals(&self) -> Result<(DiffusionJournal, Journal)> {
        self.check_owner()?;
        let nonce = self.state.borrow().audio_nonce;
        let nonce = match nonce {
            Some(n) => n,
            None => {
                let n = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_nanos() as u64;
                self.state.borrow_mut().audio_nonce = Some(n);
                self.commit(false)?;
                n
            }
        };
        let key = self.audio_key(nonce)?;
        let open = |stage: Stage, counter| {
            Journal::open(&stage.path(&self.path, nonce), stage, key, counter)
        };
        Ok((
            DiffusionJournal {
                windows: open(Stage::Dit, self.replayed.dit.clone())?,
                steps: open(Stage::Predict, self.replayed.steps.clone())?,
            },
            open(Stage::Pcm, self.replayed.pcm.clone())?,
        ))
    }

    /// Valid records on disk. The renderer also checks inputs before reuse.
    pub fn saved_audio(&self) -> Result<RenderProgress> {
        let Some(nonce) = self.state.borrow().audio_nonce else {
            return Ok(RenderProgress::default());
        };
        let key = self.audio_key(nonce)?;
        let progress =
            |stage: Stage, job| Journal::progress(&stage.path(&self.path, nonce), stage, job);
        let latent_frames = progress(Stage::Dit, key)?;
        Ok(RenderProgress {
            latent_frames,
            audio_frames: progress(Stage::Pcm, key)?,
            dit_evaluations: progress(
                Stage::Predict,
                DiffusionJournal::step_key(key, latent_frames),
            )?,
        })
    }

    /// Actual replay counts, excluding newly computed frames.
    pub fn restored_audio(&self) -> RenderProgress {
        RenderProgress {
            latent_frames: self.replayed.dit.load(Ordering::Relaxed),
            audio_frames: self.replayed.pcm.load(Ordering::Relaxed),
            dit_evaluations: self.replayed.steps.load(Ordering::Relaxed),
        }
    }

    pub(crate) fn flush_music(&self) -> Result<()> {
        self.commit(false)
    }

    pub fn candidate(&self) -> usize {
        self.state
            .borrow()
            .origin
            .as_ref()
            .map_or(1, |o| o.candidate)
    }

    pub fn total_takes(&self) -> usize {
        self.state
            .borrow()
            .origin
            .as_ref()
            .map_or(1, |o| o.total_takes)
    }

    /// The manifest is authoritative if publication preceded a process exit.
    pub(super) fn advance(&self, persist: bool) -> Result<bool> {
        let mut s = self.state.borrow_mut();
        let o = s.origin.as_mut().ok_or("missing project origin")?;
        if o.candidate == o.total_takes {
            return Ok(false);
        }
        o.candidate += 1;
        o.first = false;
        s.music_seed = s.music_seed.checked_add(1).ok_or("music seed overflow")?;
        s.codes.clear();
        drop(s);
        if persist {
            if let Some(nonce) = self.state.borrow().audio_nonce {
                self.check_owner()?;
                audio::remove(&self.path, nonce)?;
            }
            self.commit(false)?;
        }
        Ok(true)
    }

    pub fn target_codes(&self) -> usize {
        self.total
    }
    pub fn saved_codes(&self) -> usize {
        self.state.borrow().codes.len()
    }
    pub fn seed(&self) -> u64 {
        self.state.borrow().options.seed
    }
    pub fn music_seed(&self) -> u64 {
        self.state.borrow().music_seed
    }
    pub(crate) fn saved(&self) -> (Option<PreparedPlan>, Vec<u64>) {
        let data = self.state.borrow();
        (data.plan.clone(), data.codes.clone())
    }
    pub(crate) fn planned(&self, plan: &PreparedPlan) -> Result<()> {
        self.state.borrow_mut().plan = Some(plan.clone());
        self.commit(false)
    }
    pub(crate) fn record(&self, n: usize, code: u64) -> Result<()> {
        let mut data = self.state.borrow_mut();
        if let Some(old) = data.codes.get(n - 1) {
            return if *old == code {
                Ok(())
            } else {
                Err("saved music prefix changed".into())
            };
        }
        if n > self.total || n != data.codes.len() + 1 {
            return Err("non-contiguous recovery codes".into());
        }
        data.codes.push(code);
        drop(data);
        if n == 1 || n % 25 == 0 || n == self.total {
            self.commit(false)?;
        }
        Ok(())
    }
    pub fn discard(self) -> Result<()> {
        self.check_owner()?;
        if let Some(nonce) = self.state.borrow().audio_nonce {
            audio::remove(&self.path, nonce)?;
        }
        fs::remove_file(&self.path).map_err(io)
    }

    /// Consume the lease and write a fresh output pair. A cancelled or
    /// failed run leaves the most recent complete checkpoint available.
    pub fn run(
        self,
        session: &mut Session,
        cancel: &Cancellation,
        path: &Path,
        progress: impl Fn(SongProgress) + Sync,
    ) -> Result<()> {
        self.run_report(session, cancel, path, progress).map(|_| ())
    }

    pub fn run_report(
        self,
        session: &mut Session,
        cancel: &Cancellation,
        path: &Path,
        progress: impl Fn(SongProgress) + Sync,
    ) -> Result<RenderProgress> {
        if self.origin().is_some() {
            return Err("resume this checkpoint through its project".into());
        }
        self.render(session, cancel, path, progress)?;
        let restored = self.restored_audio();
        self.cleanup();
        Ok(restored)
    }

    /// Keep the lease until the caller has also committed the project version.
    pub fn render(
        &self,
        session: &mut Session,
        cancel: &Cancellation,
        path: &Path,
        progress: impl Fn(SongProgress) + Sync,
    ) -> Result<()> {
        if self
            .origin()
            .is_some_and(|o| o.edit.is_some() || o.operation == "generate")
        {
            return Err("use the project to render this candidate".into());
        }
        let song = self.state.borrow().composition();
        let result = song.write_inner(session, cancel, 0, path, Some(self), progress);
        if let Err(e) = result {
            self.commit(false).map_err(|err| format!("{e} ({err})"))?;
            return Err(e);
        }
        Ok(())
    }

    pub(super) fn render_take(
        &self,
        base: Option<&Take>,
        session: &mut Session,
        cancel: &Cancellation,
        path: &Path,
        progress: impl Fn(EditProgress) + Sync,
    ) -> Result<()> {
        let origin = self.origin().ok_or("missing project origin")?;
        let mut job = self.state.borrow().composition();
        if let Some(spec) = &origin.edit {
            let edit = spec.restore(base.ok_or("missing edit base")?)?;
            if Some(edit.seconds()) != job.options.duration {
                return Err("checkpoint duration mismatch".into());
            }
            job.edit = Some(edit);
            job.fade_frames = spec.fade_frames;
        }
        let result = job.run_inner(
            session,
            cancel,
            Some(self),
            |mut p| {
                p.take = origin.candidate;
                p.total_takes = origin.total_takes;
                progress(p)
            },
            |take| take.save(path),
        );
        if let Err(e) = result {
            self.commit(false).map_err(|err| format!("{e} ({err})"))?;
            return Err(e);
        }
        Ok(())
    }

    pub(super) fn cleanup(self) {
        // A published WAV/session pair remains a success if cleanup fails.
        if let Err(e) = self.discard() {
            eprintln!("song published but recovery cleanup failed: {e}");
        }
    }
}
