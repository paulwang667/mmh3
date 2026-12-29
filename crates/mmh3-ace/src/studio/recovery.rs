//! Crash-safe song and project batch checkpoints. WAV previews are disposable.
//! File locks follow the active inode across atomic replacements.
use super::audio::{DiffusionJournal, Journal, Replayed, Stage};
use super::*;
use crate::engine::PreparedPlan;
use std::{
    cell::{Cell, RefCell},
    os::unix::fs::{MetadataExt, OpenOptionsExt},
    sync::atomic::{AtomicU64, Ordering},
};

const LIMIT: u64 = 64 * 1024 * 1024;
const HISTORY_MAGIC: &[u8] = b"ACE-H1\n";
const BACKUP_MAGIC: &[u8] = b"ACE-B1\n";
const PAUSE_MAGIC: &[u8] = b"ACE-P1\n";
const PAUSE: usize = 4;
type Leases = [Option<fs::File>; PAUSE + 1];
const MAGIC: &[u8] = b"ACE-R1\n";
const BATCH_MAGIC: &[u8] = b"ACE-R2\n";

fn one() -> usize {
    1
}
fn song() -> String {
    "song".into()
}

/// Store the resolved edit geometry, not a path or a second copy of the base PCM.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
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
    // A desktop editor supplies its own immutable timeline, outside an ACE project.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    local_edit: Option<SavedEdit>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    stream: bool,
    #[serde(default)]
    generation: u64,
    #[serde(default)]
    mirrored: bool,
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
    fn history_slot(&self) -> usize {
        2 + (self.generation % 2) as usize
    }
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
        if self.stream
            && (origin.is_some() || self.options.dspark || self.options.duration.is_none())
        {
            return Err("invalid streaming checkpoint".into());
        }
        let natural = origin.is_some_and(|o| o.operation == "generate")
            || (self.stream
                && self
                    .options
                    .arrangement
                    .as_ref()
                    .is_none_or(|a| a.sections.is_empty()));
        let total = if let Some(edit) = &self.local_edit {
            composition.validate()?;
            if origin.is_some()
                || self.stream
                || self.options.dspark
                || self.options.duration.is_none()
                || edit.count == 0
                || edit.count > MAX_CODES
            {
                return Err("invalid local edit checkpoint".into());
            }
            edit.count
        } else if let Some(Origin {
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
    files: RefCell<Leases>,
    state: RefCell<State>,
    source: Cell<usize>,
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
            local_edit: None,
            stream: false,
            generation: 0,
            mirrored: false,
            origin,
            audio_nonce: None,
            options,
            music_seed: song.first_music_seed + index as u64,
            nfe: song.nfe,
            plan: None,
            codes: Vec::new(),
        };
        let total = state.validate()?;
        let checkpoint = Self::new(path, state, total);
        checkpoint.commit(true)?;
        Ok(checkpoint)
    }

    /// One draft candidate per path. Never attach a changed prompt or seed to
    /// an earlier prefix. Keep the lease until the caller publishes the result.
    pub fn open_stream(
        path: &Path,
        options: &SongOptions,
        music_seed: u64,
        nfe: usize,
    ) -> Result<Self> {
        Self::start_stream(path, options, music_seed, nfe, false)
    }

    /// Inspect without creating or repairing anything. None means absent or
    /// damaged. A different candidate, a busy file or an I/O error is fatal.
    pub fn inspect_stream(
        path: &Path,
        options: &SongOptions,
        music_seed: u64,
        nfe: usize,
    ) -> Result<Option<Self>> {
        Self::select_locked(
            path,
            &mut Self::lock_files(path)?,
            Some((options, music_seed, nfe)),
        )
    }

    /// The host has verified a separate draft and holds its directory lease.
    /// If no snapshot survives, start only this candidate with a new audio nonce.
    pub fn recover_stream(
        path: &Path,
        options: &SongOptions,
        music_seed: u64,
        nfe: usize,
    ) -> Result<Self> {
        Self::start_stream(path, options, music_seed, nfe, true)
    }

    fn start_stream(
        path: &Path,
        options: &SongOptions,
        music_seed: u64,
        nfe: usize,
        rebuild: bool,
    ) -> Result<Self> {
        let mut files = Self::lock_files(path)?;
        let existing = files.iter().any(Option::is_some);
        let saved = Self::select_locked(path, &mut files, Some((options, music_seed, nfe)))?;
        if let Some(record) = saved {
            return Ok(record);
        }
        if existing && !rebuild {
            return Err("no valid recovery snapshot, restore a project backup".into());
        }
        let state = State {
            local_edit: None,
            stream: true,
            generation: u64::from(existing),
            mirrored: existing,
            origin: None,
            audio_nonce: None,
            options: options.clone(),
            music_seed,
            nfe,
            plan: None,
            codes: Vec::new(),
        };
        Self::begin_candidate(path, state, files)
    }

    fn begin_candidate(path: &Path, state: State, files: Leases) -> Result<Self> {
        let total = state.validate()?;
        let create = files.iter().all(Option::is_none);
        let record = Self::new(path, state, total);
        *record.files.borrow_mut() = files;
        record.commit(create)?;
        Ok(record)
    }

    /// Unlike open(), distinguish an unreadable set of snapshots from a busy
    /// or unsafe path. The caller must still verify its own source timeline.
    pub fn inspect_edit(path: &Path) -> Result<Option<Self>> {
        let record = Self::select_locked(path, &mut Self::lock_files(path)?, None)?;
        if record
            .as_ref()
            .is_some_and(|r| r.state.borrow().local_edit.is_none())
        {
            return Err("expected an edit checkpoint".into());
        }
        Ok(record)
    }

    fn open_edit(path: &Path, song: &Composition<'_>) -> Result<Self> {
        song.validate_take()?;
        let edit = song.edit.as_ref().ok_or("expected an edit")?;
        if song.takes != 1 {
            return Err("use a separate checkpoint per candidate".into());
        }
        let mut options = song.options.clone();
        options.duration = Some(edit.seconds());
        let mut hash = crc32fast::Hasher::new();
        hash.update(&serde_json::to_vec(&edit.base.info).map_err(|e| e.to_string())?);
        for block in edit.base.pcm().chunks(4096) {
            let mut bytes = [0u8; 8192];
            for (sample, dst) in block.iter().zip(bytes.chunks_exact_mut(2)) {
                dst.copy_from_slice(&sample.to_le_bytes());
            }
            hash.update(&bytes[..2 * block.len()]);
        }
        let binding = SavedEdit::new(edit, song.fade_frames, hash.finalize());
        let mut files = Self::lock_files(path)?;
        let existing = files.iter().any(Option::is_some);
        if let Some(record) = Self::select_locked(path, &mut files, None)? {
            {
                let s = record.state.borrow();
                if s.local_edit.as_ref() != Some(&binding)
                    || s.options != options
                    || s.music_seed != song.first_music_seed
                    || s.nfe != song.nfe
                {
                    return Err("edit checkpoint does not match the source or selection".into());
                }
            }
            return Ok(record);
        }
        let state = State {
            local_edit: Some(binding),
            stream: false,
            generation: u64::from(existing),
            mirrored: existing,
            origin: None,
            audio_nonce: None,
            options,
            music_seed: song.first_music_seed,
            nfe: song.nfe,
            plan: None,
            codes: vec![],
        };
        Self::begin_candidate(path, state, files)
    }

    /// Resume one edit against the host's verified timeline. If no valid
    /// snapshot remains, regenerate this attempt from the supplied composition.
    /// Retain journals through selection and any vocal postprocessing.
    pub fn run_edit(
        path: &Path,
        song: &Composition<'_>,
        session: &mut Session,
        cancel: &Cancellation,
        progress: impl Fn(EditProgress) + Sync,
        mut publish: impl FnMut(Take) -> Result<()>,
    ) -> Result<RenderProgress> {
        let record = Self::open_edit(path, song)?;
        session.recover_checkpoint_prefill(cancel, |session, published| {
            let result = song.run_inner(session, cancel, Some(&record), &progress, |take| {
                *published = true;
                publish(take)
            });
            if let Err(error) = result {
                record.commit(false).map_err(|e| format!("{error} ({e})"))?;
                if cancel.cancelled() {
                    record.save_pause()?;
                }
                return Err(error);
            }
            record.save_pause()
        })?;
        Ok(record.restored_audio())
    }

    /// Replay the durable prefix to a fresh PCM sink, then append new audio.
    /// A graceful interruption also commits codes since the last periodic save.
    pub fn stream(
        &self,
        session: &mut Session,
        cancel: &Cancellation,
        progress: impl Fn(usize),
        on_tokens: impl FnOnce(&crate::engine::SongTokens) -> Result<()>,
        mut on_pcm: impl FnMut(&[f32]) -> Result<()> + Send,
    ) -> Result<Vec<f32>> {
        use crate::pipeline::Selection;
        if !self.state.borrow().stream {
            return Err("expected a streaming checkpoint".into());
        }
        let job = self.state.borrow().composition();
        let selection = if job
            .options
            .arrangement
            .as_ref()
            .is_some_and(|a| !a.sections.is_empty())
        {
            Selection::Song {
                codes: self.total,
                progress: &progress,
                recovery: Some(self),
            }
        } else {
            Selection::Generate(self, &progress)
        };
        let mut tokens = Some(on_tokens);
        let result = session.recover_checkpoint_prefill(cancel, |session, published| {
            let mut sent_audio = false;
            let output = session.run_selection(
                &job.options,
                false,
                job.nfe,
                Some(job.first_music_seed),
                Playback::Immediate,
                cancel,
                selection,
                |t| tokens.take().ok_or("tokens already delivered")?(t),
                |chunk| {
                    sent_audio = true;
                    on_pcm(chunk)
                },
            );
            *published = sent_audio || tokens.is_none();
            output
        });
        // A restart may damage both rotating history slots. Keep the last
        // explicit stop independently until the next durable stop or finish.
        if let Err(e) = &result {
            self.commit(false).map_err(|err| format!("{e} ({err})"))?;
        }
        if result.is_ok() || cancel.cancelled() {
            self.save_pause()?;
        }
        result
    }

    fn save_pause(&self) -> Result<()> {
        let json = self.snapshot()?;
        let missing = self.files.borrow()[PAUSE].is_none();
        let file = self.write_snapshot(&Self::paths(&self.path)[PAUSE], &json, missing, PAUSE)?;
        self.files.borrow_mut()[PAUSE] = Some(file);
        Ok(())
    }

    // The primary remains compatible with ACE-R1/R2. Each auxiliary copy
    // is bound to its file name. The two history slots alternate by generation.
    fn paths(path: &Path) -> [PathBuf; PAUSE + 1] {
        [
            path.to_owned(),
            path.with_added_extension("bak"),
            path.with_added_extension("history0"),
            path.with_added_extension("history1"),
            path.with_added_extension("pause"),
        ]
    }

    pub fn exists(path: &Path) -> bool {
        Self::paths(path)
            .iter()
            .any(|p| p.symlink_metadata().is_ok_and(|m| m.is_file()))
    }

    pub fn checkpoint_ids(dir: &Path) -> std::io::Result<std::collections::BTreeSet<String>> {
        let mut ids = std::collections::BTreeSet::new();
        for entry in fs::read_dir(dir)? {
            let name = entry?.file_name();
            if let Some((id, "" | ".bak" | ".history0" | ".history1")) =
                name.to_str().and_then(|n| n.rsplit_once(".ace-resume"))
            {
                ids.insert(id.to_owned());
            }
        }
        Ok(ids)
    }

    pub fn from_backup(&self) -> bool {
        self.source.get() != 0
    }

    pub fn recovery_source(&self) -> &'static str {
        match self.source.get() {
            0 => "primary",
            1 => "backup",
            PAUSE => "pause",
            _ => "history",
        }
    }

    fn checksum(path: &Path, json: &[u8], slot: usize) -> u32 {
        let mut hash = crc32fast::Hasher::new();
        if slot != 0 {
            hash.update(path.file_name().unwrap().as_encoded_bytes());
            hash.update(&[0]);
            if slot >= 2 {
                hash.update(&[slot as u8]);
            }
        }
        hash.update(json);
        hash.finalize()
    }

    fn decode(path: &Path, bytes: &[u8], slot: usize) -> Result<State> {
        if bytes.len() as u64 > LIMIT || bytes.len() < MAGIC.len() + 4 {
            return Err("invalid recovery file".into());
        }
        let (magic, rest) = bytes.split_at(MAGIC.len());
        let (crc, json) = rest.split_at(4);
        if crc != Self::checksum(path, json, slot).to_le_bytes() {
            return Err("damaged recovery file".into());
        }
        let state: State =
            serde_json::from_slice(json).map_err(|e| format!("invalid recovery: {e}"))?;
        let valid = match slot {
            0 => magic == MAGIC || magic == BATCH_MAGIC,
            1 => magic == BACKUP_MAGIC && state.mirrored,
            PAUSE => {
                magic == PAUSE_MAGIC
                    && (state.stream || state.local_edit.is_some())
                    && state.generation > 0
            }
            _ => magic == HISTORY_MAGIC && state.generation > 0 && state.history_slot() == slot,
        };
        if !valid {
            return Err("invalid recovery file".into());
        }
        state.validate()?;
        Ok(state)
    }

    fn new(path: &Path, state: State, total: usize) -> Self {
        Self {
            path: path.to_owned(),
            files: Default::default(),
            source: Cell::new(0),
            state: RefCell::new(state),
            total,
            replayed: Replayed::default(),
        }
    }

    pub fn open(path: &Path) -> Result<Self> {
        Self::select_locked(path, &mut Self::lock_files(path)?, None)?
            .ok_or_else(|| "no valid recovery snapshot, restore a project backup".into())
    }

    fn lock_files(path: &Path) -> Result<Leases> {
        let mut files: Leases = Default::default();
        // Acquire every existing inode in the same order. Even deleting both
        // named copies must not allow a second writer to take a history lease.
        for (slot, p) in Self::paths(path).iter().enumerate() {
            match p.symlink_metadata() {
                Ok(m) if m.is_file() => {}
                Ok(_) => return Err("expected a regular recovery file".into()),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
                Err(e) => return Err(io(e)),
            }
            let f = fs::File::open(p).map_err(io)?;
            f.try_lock().map_err(|_| "recovery already in use")?;
            files[slot] = Some(f);
        }
        Ok(files)
    }

    fn select_locked(
        path: &Path,
        files: &mut Leases,
        expected: Option<(&SongOptions, u64, usize)>,
    ) -> Result<Option<Self>> {
        use std::io::Read;
        let mut selected: Option<(usize, State)> = None;
        let mut foreign = false;
        for (slot, f) in files.iter().enumerate() {
            let Some(f) = f else { continue };
            let mut bytes = Vec::new();
            f.take(LIMIT + 1).read_to_end(&mut bytes).map_err(io)?;
            if let Ok(state) = Self::decode(path, &bytes, slot) {
                if let Some((options, seed, nfe)) = expected
                    && (!state.stream
                        || state.options != *options
                        || state.music_seed != seed
                        || state.nfe != nfe)
                {
                    foreign = true;
                    continue;
                }
                if selected
                    .as_ref()
                    .is_none_or(|(_, s)| state.generation > s.generation)
                {
                    selected = Some((slot, state));
                }
                if slot == 0
                    && expected.is_none()
                    && selected
                        .as_ref()
                        .is_some_and(|(_, s)| s.local_edit.is_none())
                {
                    break;
                }
            }
        }
        let Some((slot, state)) = selected else {
            if foreign {
                return Err("stream checkpoint does not match this candidate".into());
            }
            return Ok(None);
        };
        let total = state.validate()?;
        let r = Self::new(path, state, total);
        *r.files.borrow_mut() = std::mem::take(files);
        r.source.set(slot);
        r.check_owner()?;
        Ok(Some(r))
    }

    fn check_owner(&self) -> Result<()> {
        for (path, guard) in Self::paths(&self.path)
            .iter()
            .zip(self.files.borrow().iter())
        {
            match (path.symlink_metadata(), guard) {
                (Err(e), None) if e.kind() == std::io::ErrorKind::NotFound => continue,
                (Ok(current), Some(file)) => {
                    let expected = file.metadata().map_err(io)?;
                    if (current.dev(), current.ino()) == (expected.dev(), expected.ino()) {
                        continue;
                    }
                }
                _ => {}
            }
            return Err("recovery file changed".into());
        }
        Ok(())
    }

    fn commit(&self, create: bool) -> Result<()> {
        self.check_owner()?;
        let mut s = self.state.borrow_mut();
        if create && self.files.borrow().iter().any(Option::is_some)
            || !s.mirrored && self.files.borrow()[1].is_some()
            || s.generation == 0 && self.files.borrow()[2..].iter().any(Option::is_some)
        {
            return Err("unexpected recovery snapshot".into());
        }
        s.mirrored = true;
        s.generation = s
            .generation
            .checked_add(1)
            .ok_or("checkpoint generation exhausted")?;
        let history = s.history_slot();
        let json = serde_json::to_vec(&*s).map_err(|e| e.to_string())?;
        drop(s);
        if (json.len() + MAGIC.len() + 4) as u64 > LIMIT {
            return Err("recovery data too large".into());
        }
        // Publish the primary first. Never overwrite both history generations.
        let paths = Self::paths(&self.path);
        for slot in [0, history, 1] {
            let missing = self.files.borrow()[slot].is_none();
            let file = self.write_snapshot(&paths[slot], &json, missing, slot)?;
            self.files.borrow_mut()[slot] = Some(file);
        }
        Ok(())
    }

    pub(super) fn snapshot(&self) -> Result<Vec<u8>> {
        self.check_owner()?;
        serde_json::to_vec(&*self.state.borrow()).map_err(|e| e.to_string())
    }

    pub(super) fn import(dir: &Path, json: &[u8]) -> Result<Self> {
        let mut state: State = serde_json::from_slice(json).map_err(|e| e.to_string())?;
        let origin = state.origin.as_ref().ok_or("missing project origin")?;
        let path = Project::checkpoint_in(dir, &origin.id)?;
        state.generation = 0;
        let total = state.validate()?;
        let r = Self::new(&path, state, total);
        r.commit(true)?;
        Ok(r)
    }

    pub(super) fn render_paths(&self) -> Vec<PathBuf> {
        let Some(n) = self.state.borrow().audio_nonce else {
            return vec![];
        };
        [Stage::Dit, Stage::Predict, Stage::Pcm]
            .into_iter()
            .map(|s| s.path(&self.path, n))
            .collect()
    }

    fn write_snapshot(
        &self,
        path: &Path,
        json: &[u8],
        create: bool,
        slot: usize,
    ) -> Result<fs::File> {
        static SEQ: AtomicU64 = AtomicU64::new(0);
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
        let result = (|| -> Result<fs::File> {
            file.try_lock().map_err(|e| e.to_string())?;
            let magic = if slot == PAUSE {
                PAUSE_MAGIC
            } else if slot >= 2 {
                HISTORY_MAGIC
            } else if slot == 1 {
                BACKUP_MAGIC
            } else if self.state.borrow().origin.is_some() {
                BATCH_MAGIC
            } else {
                MAGIC
            };
            file.write_all(magic)
                .and_then(|_| file.write_all(&Self::checksum(&self.path, json, slot).to_le_bytes()))
                .and_then(|_| file.write_all(json))
                .and_then(|_| file.sync_all())
                .map_err(io)?;
            if create {
                fs::hard_link(&tmp, path).map_err(io)?;
            } else {
                self.check_owner()?;
                fs::rename(&tmp, path).map_err(io)?;
            }
            Ok(file)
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
            Some(n) => {
                // Heal either copy before starting the workers, even on fully saved edits.
                self.commit(false)?;
                n
            }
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
        Ok(self.inspect_audio()?.0)
    }

    /// The second field flags a damaged render tail, not an unfinished song.
    pub fn inspect_audio(&self) -> Result<(RenderProgress, bool)> {
        let Some(nonce) = self.state.borrow().audio_nonce else {
            return Ok((RenderProgress::default(), false));
        };
        let key = self.audio_key(nonce)?;
        let progress =
            |stage: Stage, job| Journal::inspect(&stage.path(&self.path, nonce), stage, job);
        let (latent_frames, dit_bad) = progress(Stage::Dit, key)?;
        let (audio_frames, pcm_bad) = progress(Stage::Pcm, key)?;
        let (dit_evaluations, _) = progress(
            Stage::Predict,
            DiffusionJournal::step_key(key, latent_frames),
        )?;
        Ok((
            RenderProgress {
                latent_frames,
                audio_frames,
                dit_evaluations,
            },
            dit_bad || pcm_bad,
        ))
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
            self.source.set(0);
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
        let state = self.state.borrow();
        for (slot, path) in Self::paths(&self.path).iter().enumerate().rev() {
            if self.files.borrow()[slot].is_some()
                && match slot {
                    0 => true,
                    1 => state.mirrored,
                    PAUSE => state.stream || state.local_edit.is_some(),
                    _ => state.generation > 0,
                }
            {
                fs::remove_file(path).map_err(io)?;
            }
        }
        Ok(())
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
        if self.state.borrow().local_edit.is_some() {
            return Err("use run_edit with the original timeline".into());
        }
        if self.state.borrow().stream {
            return Err("resume this checkpoint through stream".into());
        }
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
