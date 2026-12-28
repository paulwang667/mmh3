//! A portable project is a directory of immutable versions and a single
//! atomically replaced manifest. Only publication holds the writer lock.
mod archive;
use super::recovery::{Origin, SavedEdit};
use super::*;
pub use archive::BackupInfo;
use std::{
    collections::BTreeMap,
    time::{SystemTime, UNIX_EPOCH},
};

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProjectDraft {
    pub duration: f64,
    pub options: Creation,
}

impl ProjectDraft {
    pub fn composition(&self) -> Result<Composition<'static>> {
        let job = self.options.clone().compose(None, Some(self.duration), 0)?;
        job.song_codes()?;
        Ok(job)
    }
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum VersionData {
    Draft {
        draft: ProjectDraft,
    },
    Take {
        duration: f64,
        seed: u64,
        music_seed: u64,
        session_crc32: u32,
    },
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Version {
    pub id: u64,
    pub parent: Option<u64>,
    pub label: String,
    pub operation: String,
    pub created_ms: u64,
    // A committed checkpoint must not be offered again after a crash before unlink.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint: Option<String>,
    #[serde(flatten)]
    pub data: VersionData,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Autosave {
    pub parent: Option<u64>,
    pub updated_ms: u64,
    pub draft: ProjectDraft,
    // A running candidate can be published across autosaves alone.
    since_revision: u64,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProjectInfo {
    format: u32,
    pub name: String,
    pub revision: u64,
    pub head: Option<u64>,
    pub redo: Vec<u64>,
    pub updated_ms: u64,
    pub versions: Vec<Version>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub autosave: Option<Autosave>,
}

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

fn io(e: std::io::Error) -> String {
    format!("project storage: {e}")
}
fn label(text: &str) -> Result<()> {
    if text.trim().is_empty() || text.len() > 512 || text.chars().any(char::is_control) {
        return Err("expected a nonempty single-line name or label up to 512 bytes".into());
    }
    Ok(())
}

fn regular(path: &Path) -> Result<()> {
    if !path.symlink_metadata().map_err(io)?.is_file() {
        return Err("expected a regular project file".into());
    }
    Ok(())
}

impl ProjectInfo {
    fn validate(&self) -> Result<()> {
        if self.format != 1 {
            return Err("unsupported project format".into());
        }
        label(&self.name)?;
        let mut seen = BTreeMap::new();
        for v in &self.versions {
            if v.id == 0
                || seen.last_key_value().is_some_and(|(&prev, _)| prev >= v.id)
                || v.parent.is_some_and(|p| !seen.contains_key(&p))
            {
                return Err("invalid project ancestry".into());
            }
            label(&v.label)?;
            label(&v.operation)?;
            seen.insert(v.id, v.parent);
        }
        if self.head.is_some_and(|id| !seen.contains_key(&id)) {
            return Err("unknown current version".into());
        }
        if let Some(save) = &self.autosave
            && (save.parent.is_some_and(|id| !seen.contains_key(&id))
                || save.since_revision > self.revision)
        {
            return Err("invalid project autosave".into());
        }
        let mut parent = self.head;
        for &child in self.redo.iter().rev() {
            if seen.get(&child) != Some(&parent) {
                return Err("invalid redo history".into());
            }
            parent = Some(child);
        }
        Ok(())
    }

    pub fn version(&self, id: u64) -> Result<&Version> {
        self.versions
            .binary_search_by_key(&id, |v| v.id)
            .map(|i| &self.versions[i])
            .map_err(|_| "unknown version".into())
    }
}

#[derive(Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Comparison {
    pub a: u64,
    pub b: u64,
    #[serde(default)]
    pub start: f64,
    pub end: Option<f64>,
}

#[derive(Serialize)]
pub struct ProjectRecovery {
    pub checkpoint: String,
    pub operation: String,
    pub candidate: usize,
    pub total_takes: usize,
    pub completed_versions: Vec<u64>,
    pub from_backup: bool,
    pub recovery_source: &'static str,
    pub dit_evaluations: usize,
    pub latent_frames: usize,
    pub audio_frames: usize,
    pub music_seed: u64,
    pub parent: Option<u64>,
    pub label: String,
    pub music_codes: usize,
    pub target_codes: usize,
}

/// Reopen the project to refresh a stale view after a revision conflict.
pub struct Project {
    dir: PathBuf,
    info: ProjectInfo,
}

impl Project {
    pub fn create(dir: &Path, name: &str) -> Result<Self> {
        label(name)?;
        fs::create_dir(dir).map_err(io)?;
        let p = Self {
            dir: dir.to_owned(),
            info: ProjectInfo {
                format: 1,
                name: name.into(),
                revision: 0,
                head: None,
                redo: vec![],
                updated_ms: now(),
                versions: vec![],
                autosave: None,
            },
        };
        let lock = dir.join(".lock");
        let result = (|| {
            let file = fs::File::create_new(&lock).map_err(io)?;
            file.lock().map_err(io)?;
            p.write_manifest(&p.info)
        })();
        if let Err(e) = result {
            let _ = fs::remove_file(lock);
            let _ = fs::remove_dir(dir);
            return Err(e);
        }
        Ok(p)
    }

    pub fn open(dir: &Path) -> Result<Self> {
        if !dir.symlink_metadata().map_err(io)?.is_dir() {
            return Err("expected a project directory".into());
        }
        let path = dir.join("project.json");
        regular(&path)?;
        let info: ProjectInfo = serde_json::from_reader(fs::File::open(&path).map_err(io)?)
            .map_err(|e| format!("invalid project manifest: {e}"))?;
        info.validate()?;
        Ok(Self {
            dir: dir.to_owned(),
            info,
        })
    }

    pub fn info(&self) -> &ProjectInfo {
        &self.info
    }

    pub fn check_revision(&self, expected: u64) -> Result<()> {
        if self.info.revision != expected {
            return Err("project revision conflict".into());
        }
        Ok(())
    }

    fn write_manifest(&self, next: &ProjectInfo) -> Result<()> {
        let tmp = self.dir.join(format!(
            ".manifest-{}-{}.tmp",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        let mut f = fs::File::create_new(&tmp).map_err(io)?;
        let result = (|| {
            serde_json::to_writer(&mut f, next).map_err(|e| e.to_string())?;
            f.sync_all().map_err(io)?;
            fs::rename(&tmp, self.dir.join("project.json")).map_err(io)
        })();
        if result.is_err() {
            let _ = fs::remove_file(tmp);
        }
        result
    }

    fn commit(&mut self, next: ProjectInfo, take: Option<&Take>) -> Result<()> {
        self.write_change(next, take, false)
    }

    fn lock_writer(&self) -> Result<fs::File> {
        let lock = self.dir.join(".lock");
        regular(&lock)?;
        let file = fs::OpenOptions::new().write(true).open(lock).map_err(io)?;
        file.lock().map_err(io)?;
        Ok(file)
    }

    fn write_change(
        &mut self,
        mut next: ProjectInfo,
        take: Option<&Take>,
        autosaving: bool,
    ) -> Result<()> {
        let _writer = self.lock_writer()?;
        let current = Self::open(&self.dir)?.info;
        if current.revision != self.info.revision {
            // Never overwrite a newer working draft while publishing a finished take.
            if take.is_some()
                && self.info.revision < current.revision
                && current
                    .autosave
                    .as_ref()
                    .is_some_and(|s| s.since_revision <= self.info.revision)
            {
                next.autosave = current.autosave;
            } else {
                return Err("project revision conflict".into());
            }
        }
        next.revision = current
            .revision
            .checked_add(1)
            .ok_or("project revision exhausted")?;
        next.updated_ms = now();
        if !autosaving && let Some(save) = &mut next.autosave {
            save.since_revision = next.revision;
        }
        next.validate()?;
        if let Some(take) = take {
            let path = self.path(next.versions.last().ok_or("missing version")?.id);
            take.save(&path)?;
            let result = (|| {
                let session = sidecar(&path);
                for p in [&path, &session] {
                    fs::File::open(p).and_then(|f| f.sync_all()).map_err(io)?;
                }
                if let VersionData::Take { session_crc32, .. } =
                    &mut next.versions.last_mut().unwrap().data
                {
                    *session_crc32 = crc32fast::hash(&fs::read(session).map_err(io)?);
                }
                self.write_manifest(&next)
            })();
            if let Err(e) = result {
                let _ = fs::remove_file(&path);
                let _ = fs::remove_file(sidecar(&path));
                return Err(e);
            }
        } else {
            self.write_manifest(&next)?;
        }
        self.info = next;
        Ok(())
    }

    fn path(&self, id: u64) -> PathBuf {
        self.dir.join(format!("v{id}.wav"))
    }

    pub fn selected(&self, id: Option<u64>) -> Result<&Version> {
        self.info
            .version(id.or(self.info.head).ok_or("no current version")?)
    }

    pub fn draft(&self, id: Option<u64>) -> Result<&ProjectDraft> {
        match &self.selected(id)?.data {
            VersionData::Draft { draft } => Ok(draft),
            _ => Err("select a draft version".into()),
        }
    }

    fn checked_take(&self, id: Option<u64>) -> Result<(Take, PathBuf, PathBuf)> {
        let v = self.selected(id)?;
        let VersionData::Take {
            duration,
            seed,
            music_seed,
            session_crc32,
        } = &v.data
        else {
            return Err("select a rendered version".into());
        };
        let path = self.path(v.id);
        let json = sidecar(&path);
        regular(&path)?;
        regular(&json)?;
        if crc32fast::hash(&fs::read(&json).map_err(io)?) != *session_crc32 {
            return Err("project session checksum mismatch".into());
        }
        let take = Take::load(&path)?;
        // The session checksum doesn't cover the summary stored in project.json.
        if code_index(*duration).ok() != Some(take.codes().len())
            || *seed != take.seed()
            || *music_seed != take.music_seed()
        {
            return Err("project take metadata mismatch".into());
        }
        Ok((take, path, json))
    }

    /// Return the paths only after checking the version, session and PCM together.
    pub fn files(&self, id: Option<u64>) -> Result<(PathBuf, PathBuf)> {
        let (_, wav, session) = self.checked_take(id)?;
        Ok((wav, session))
    }

    pub fn load(&self, id: Option<u64>) -> Result<Take> {
        Ok(self.checked_take(id)?.0)
    }

    fn verify(&self, id: u64) -> Result<()> {
        match &self.info.version(id)?.data {
            VersionData::Take { .. } => {
                self.load(Some(id))?;
            }
            VersionData::Draft { draft } => {
                draft.composition()?;
            }
        }
        Ok(())
    }

    fn append(
        &mut self,
        parent: Option<u64>,
        select: bool,
        name: &str,
        op: &str,
        data: VersionData,
        take: Option<&Take>,
        checkpoint: Option<String>,
    ) -> Result<u64> {
        let mut next = self.info.clone();
        let mut id = next.versions.last().map_or(0, |v| v.id);
        loop {
            id = id.checked_add(1).ok_or("version numbers exhausted")?;
            let path = self.path(id);
            // Ignore unreferenced assets left by a process killed before commit.
            if !path.try_exists().map_err(io)? && !sidecar(&path).try_exists().map_err(io)? {
                break;
            }
        }
        if let VersionData::Draft { draft } = &data
            && let Some(save) = &next.autosave
            && save.parent == parent
            && serde_json::to_value(draft).map_err(|e| e.to_string())?
                == serde_json::to_value(&save.draft).map_err(|e| e.to_string())?
        {
            next.autosave = None;
        }
        next.versions.push(Version {
            checkpoint,
            id,
            parent,
            label: name.into(),
            operation: op.into(),
            created_ms: now(),
            data,
        });
        if select {
            next.head = Some(id);
            next.redo.clear();
        }
        self.commit(next, take)?;
        Ok(id)
    }

    /// Replace the single working draft without changing head, redo or versions.
    pub fn autosave(&mut self, draft: ProjectDraft) -> Result<()> {
        draft.composition()?;
        let mut next = self.info.clone();
        if let Some(save) = &next.autosave
            && save.parent != next.head
        {
            return Err("autosave belongs to another version".into());
        }
        next.autosave = Some(Autosave {
            parent: next.head,
            updated_ms: now(),
            draft,
            since_revision: next
                .autosave
                .as_ref()
                .map_or(next.revision, |s| s.since_revision),
        });
        self.write_change(next, None, true)
    }

    pub fn recover_draft(&mut self, name: &str) -> Result<u64> {
        let save = self.info.autosave.clone().ok_or("no autosave")?;
        save.draft.composition()?;
        self.append(
            save.parent,
            true,
            name,
            "recover",
            VersionData::Draft { draft: save.draft },
            None,
            None,
        )
    }

    pub fn discard_autosave(&mut self) -> Result<()> {
        let mut next = self.info.clone();
        next.autosave.take().ok_or("no autosave")?;
        self.commit(next, None)
    }

    pub fn save_draft(&mut self, draft: ProjectDraft, name: &str) -> Result<u64> {
        draft.composition()?;
        self.append(
            self.info.head,
            true,
            name,
            "draft",
            VersionData::Draft { draft },
            None,
            None,
        )
    }

    pub fn save(&mut self, take: &Take, name: &str) -> Result<u64> {
        self.append(
            self.info.head,
            true,
            name,
            "save",
            take_data(take),
            Some(take),
            None,
        )
    }

    pub fn rename(&mut self, version: Option<u64>, name: &str) -> Result<()> {
        label(name)?;
        let mut next = self.info.clone();
        if let Some(id) = version {
            next.versions
                .iter_mut()
                .find(|v| v.id == id)
                .ok_or("unknown version")?
                .label = name.into();
        } else {
            next.name = name.into();
        }
        self.commit(next, None)
    }

    pub fn undo(&mut self) -> Result<()> {
        let v = self.selected(None)?;
        if let Some(parent) = v.parent {
            self.verify(parent)?;
        }
        let mut next = self.info.clone();
        next.head = v.parent;
        next.redo.push(v.id);
        self.commit(next, None)
    }

    pub fn redo(&mut self, version: Option<u64>) -> Result<()> {
        let mut next = self.info.clone();
        let id = version
            .or_else(|| next.redo.last().copied())
            .ok_or("nothing to redo")?;
        if next.version(id)?.parent != next.head {
            return Err("redo requires a direct child".into());
        }
        self.verify(id)?;
        if next.redo.pop() != Some(id) {
            next.redo.clear();
        }
        next.head = Some(id);
        self.commit(next, None)
    }

    pub fn checkout(&mut self, id: u64) -> Result<()> {
        self.verify(id)?;
        let mut next = self.info.clone();
        next.head = Some(id);
        next.redo.clear();
        self.commit(next, None)
    }

    /// Both excerpts use the same sample boundaries. Leave the original levels intact.
    pub fn compare(&self, request: Comparison) -> Result<Vec<u8>> {
        if request.a == request.b {
            return Err("choose two different versions".into());
        }
        let duration = |id| match self.info.version(id)?.data {
            VersionData::Take { duration, .. } => code_index(duration),
            _ => Err("select a rendered version".into()),
        };
        let limit = duration(request.a)?.min(duration(request.b)?);
        let start = code_index(request.start)?;
        let end = request.end.map(code_index).transpose()?.unwrap_or(limit);
        if start >= end || end > limit {
            return Err("choose a nonempty range inside both versions".into());
        }
        const GAP: usize = 48000 * 4 / 4; // 250 ms of PCM16 stereo
        let bytes = (end - start) * STRIDE * 2;
        let mut wav = header((2 * bytes + GAP) as u32);
        wav.reserve(2 * bytes + GAP);
        for id in [request.a, request.b] {
            if id == request.b {
                wav.resize(wav.len() + GAP, 0);
            }
            let take = self.load(Some(id))?;
            let samples = take
                .pcm()
                .get(start * STRIDE..end * STRIDE)
                .ok_or("version duration mismatch")?;
            wav.extend(samples.iter().flat_map(|s| s.to_le_bytes()));
        }
        Ok(wav)
    }

    fn checkpoint_path(&self, id: &str) -> Result<PathBuf> {
        Self::checkpoint_in(&self.dir, id)
    }

    pub(super) fn checkpoint_in(dir: &Path, id: &str) -> Result<PathBuf> {
        if !id.starts_with("song-")
            || id.len() > 96
            || !id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
        {
            return Err("invalid project checkpoint".into());
        }
        Ok(dir.join(format!("{id}.ace-resume")))
    }

    pub fn recovery(&self, id: &str) -> Result<Recovery> {
        let path = self.checkpoint_path(id)?;
        if !Recovery::exists(&path) {
            if self
                .info
                .versions
                .iter()
                .any(|v| v.checkpoint.as_deref() == Some(id))
            {
                return Err("checkpoint already published".into());
            }
            return Err("unknown project checkpoint".into());
        }
        let checkpoint = Recovery::open(&path)?;
        let origin = checkpoint.origin().ok_or("missing project origin")?;
        if origin.id != id {
            return Err("project checkpoint ID mismatch".into());
        }
        if let Some(parent) = origin.parent {
            self.info.version(parent)?;
        }
        if let Some(spec) = &origin.edit
            && self.session_crc(origin.parent)? != spec.session_crc32
        {
            return Err("checkpoint parent session mismatch".into());
        }
        // A killed worker may have committed a version before rotating its checkpoint.
        // Only advance the in-memory lease here. Listing must never rewrite files.
        let mut current = origin;
        loop {
            let key = current.publication();
            if !self
                .info
                .versions
                .iter()
                .any(|v| v.checkpoint.as_ref() == Some(&key))
            {
                break;
            }
            if !checkpoint.advance(false)? {
                return Err("checkpoint already published".into());
            }
            current = checkpoint.origin().unwrap();
        }
        Ok(checkpoint)
    }

    fn session_crc(&self, id: Option<u64>) -> Result<u32> {
        match self.info.version(id.ok_or("missing edit parent")?)?.data {
            VersionData::Take { session_crc32, .. } => Ok(session_crc32),
            _ => Err("expected a rendered parent".into()),
        }
    }

    /// Only offer complete, idle checkpoints. Active leases stay with their writers.
    pub fn recoveries(&self) -> Result<Vec<ProjectRecovery>> {
        let mut items = Vec::new();
        for id in Recovery::checkpoint_ids(&self.dir).map_err(io)? {
            if let Ok(r) = self.recovery(&id) {
                let origin = r.origin().unwrap();
                let completed_versions = self
                    .info
                    .versions
                    .iter()
                    .filter_map(|v| {
                        let batch_id = v.checkpoint.as_deref()?.split(':').next()?;
                        (batch_id == id).then_some(v.id)
                    })
                    .collect();
                let render = r.saved_audio()?;
                items.push(ProjectRecovery {
                    from_backup: r.from_backup(),
                    recovery_source: r.recovery_source(),
                    dit_evaluations: render.dit_evaluations,
                    latent_frames: render.latent_frames,
                    audio_frames: render.audio_frames,
                    completed_versions,
                    operation: origin.operation,
                    candidate: origin.candidate,
                    total_takes: origin.total_takes,
                    music_seed: r.music_seed(),
                    checkpoint: origin.id,
                    parent: origin.parent,
                    label: origin.label,
                    music_codes: r.saved_codes(),
                    target_codes: r.target_codes(),
                });
            }
        }
        items.sort_by(|a, b| a.checkpoint.cmp(&b.checkpoint));
        Ok(items)
    }

    pub fn batch(self, operation: &str, name: Option<&str>) -> Result<ProjectBatch> {
        let use_original_label = name.is_none() && operation == "resume";
        let name = name.unwrap_or(operation);
        label(name)?;
        label(operation)?;
        Ok(ProjectBatch {
            parent: self.info.head,
            project: self,
            name: name.into(),
            operation: operation.into(),
            use_original_label,
            first: true,
        })
    }
}

fn take_data(take: &Take) -> VersionData {
    VersionData::Take {
        duration: take.seconds(),
        seed: take.seed(),
        music_seed: take.music_seed(),
        session_crc32: 0,
    }
}

/// All completed candidates share the parent selected at submission time.
pub struct ProjectBatch {
    project: Project,
    parent: Option<u64>,
    name: String,
    operation: String,
    use_original_label: bool,
    first: bool,
}
impl ProjectBatch {
    /// Create one lease covering the current and all unstarted candidates.
    pub fn start_job(&self, job: &Composition<'_>) -> Result<Recovery> {
        let edit = if let Some(edit) = &job.edit {
            let crc = self.project.session_crc(self.parent)?;
            let base = self.project.load(self.parent)?;
            if base.codes() != edit.base.codes() || base.pcm() != edit.base.pcm() {
                return Err("edit base differs from project parent".into());
            }
            Some(SavedEdit::new(edit, job.fade_frames, crc))
        } else {
            None
        };
        self.start(job, 0, job.takes, self.operation.clone(), edit)
    }

    pub fn start_song(&self, song: &Composition<'_>, index: usize) -> Result<Recovery> {
        song.song_codes()?;
        self.start(song, index, 1, "song".into(), None)
    }

    fn start(
        &self,
        song: &Composition<'_>,
        index: usize,
        total_takes: usize,
        operation: String,
        edit: Option<SavedEdit>,
    ) -> Result<Recovery> {
        let _lock = self.project.lock_writer()?;
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let id = format!("song-{nonce}-{}-{index}", std::process::id());
        let path = self.project.checkpoint_path(&id)?;
        Recovery::start(
            song,
            index,
            &path,
            Some(Origin {
                id,
                parent: self.parent,
                label: self.name.clone(),
                first: self.first,
                candidate: 1,
                total_takes,
                operation,
                edit,
            }),
        )
    }

    pub fn recovery(&self, id: &str) -> Result<Recovery> {
        self.project.recovery(id)
    }

    pub fn render_candidate(
        &self,
        checkpoint: &Recovery,
        session: &mut Session,
        cancel: &Cancellation,
        path: &Path,
        song_progress: impl Fn(SongProgress) + Sync,
        edit_progress: impl Fn(EditProgress) + Sync,
    ) -> Result<Take> {
        let origin = checkpoint.origin().ok_or("missing project origin")?;
        if !checkpoint.belongs_to(&self.project.checkpoint_path(&origin.id)?) {
            return Err("checkpoint belongs to another project".into());
        }
        if let Some(spec) = origin.edit {
            if self.project.session_crc(origin.parent)? != spec.session_crc32 {
                return Err("checkpoint parent session mismatch".into());
            }
            let base = self.project.load(origin.parent)?;
            checkpoint.render_take(Some(&base), session, cancel, path, edit_progress)?;
        } else if origin.operation == "generate" {
            checkpoint.render_take(None, session, cancel, path, edit_progress)?;
        } else {
            checkpoint.render(session, cancel, path, song_progress)?;
        }
        Take::load(path)
    }

    pub fn record_song(&mut self, take: &Take, checkpoint: Recovery) -> Result<u64> {
        if checkpoint.total_takes() != 1 {
            return Err("use record_candidate for a batch".into());
        }
        self.record_candidate(take, checkpoint).map(|r| r.0)
    }

    /// Commit the version first. A stale on-disk cursor is repaired from the manifest on reopen.
    pub fn record_candidate(
        &mut self,
        take: &Take,
        checkpoint: Recovery,
    ) -> Result<(u64, Option<Recovery>)> {
        let origin = checkpoint.origin().ok_or("missing project origin")?;
        let saved = checkpoint.saved().1;
        let expected = if let Some(spec) = &origin.edit {
            let base = self.project.load(origin.parent)?;
            spec.restore(&base)?.assemble(&saved)
        } else {
            saved
        };
        let key = origin.publication();
        if !checkpoint.belongs_to(&self.project.checkpoint_path(&origin.id)?)
            || self
                .project
                .info
                .versions
                .iter()
                .any(|v| v.checkpoint.as_ref() == Some(&key))
            || take.seed() != checkpoint.seed()
            || take.music_seed() != checkpoint.music_seed()
            || (origin.operation != "generate"
                && checkpoint.saved_codes() != checkpoint.target_codes())
            || take.codes() != expected
        {
            return Err("take does not match project checkpoint".into());
        }
        let name = if self.use_original_label {
            &origin.label
        } else {
            &self.name
        };
        let id = self.project.append(
            origin.parent,
            origin.first && self.project.info.head == origin.parent,
            name,
            &self.operation,
            take_data(take),
            Some(take),
            Some(key),
        )?;
        self.first = false;
        if checkpoint.advance(true)? {
            Ok((id, Some(checkpoint)))
        } else {
            checkpoint.cleanup();
            Ok((id, None))
        }
    }

    pub fn record(&mut self, take: &Take) -> Result<u64> {
        let id = self.project.append(
            self.parent,
            self.first,
            &self.name,
            &self.operation,
            take_data(take),
            Some(take),
            None,
        )?;
        self.first = false;
        Ok(id)
    }
}
