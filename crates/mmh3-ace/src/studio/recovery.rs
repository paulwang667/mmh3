//! Crash-safe per-take music checkpoints. WAV previews are disposable.
//! File locks follow the active inode across atomic replacements.
use super::*;
use crate::engine::PreparedPlan;
use std::{
    cell::RefCell,
    os::unix::fs::{MetadataExt, OpenOptionsExt},
    sync::atomic::{AtomicU64, Ordering},
};

const LIMIT: u64 = 64 * 1024 * 1024;
const MAGIC: &[u8] = b"ACE-R1\n";

#[derive(Clone, Serialize, Deserialize)]
pub(super) struct Origin {
    pub id: String,
    pub parent: Option<u64>,
    pub label: String,
    pub first: bool,
}

#[derive(Serialize, Deserialize)]
struct State {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    origin: Option<Origin>,
    options: SongOptions,
    music_seed: u64,
    nfe: usize,
    plan: Option<PreparedPlan>,
    codes: Vec<u64>,
}

impl State {
    fn composition(&self) -> Composition<'static> {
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
        let total = self.composition().song_codes()?;
        if self.nfe > 128
            || self.codes.len() > total
            || self.codes.iter().any(|&c| c >= 32768)
            || (!self.codes.is_empty() && self.plan.is_none())
            || self.plan.as_ref().is_some_and(|p| {
                p.music_prefix_text.is_empty()
                    || Some(p.condition.duration_seconds) != self.options.duration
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
        let total = song.song_codes()?;
        if index >= song.takes {
            return Err("invalid take index".into());
        }
        let state = State {
            origin,
            options: song.options.clone(),
            music_seed: song.first_music_seed + index as u64,
            nfe: song.nfe,
            plan: None,
            codes: Vec::new(),
        };
        state.validate()?;
        let checkpoint = Self {
            path: path.to_owned(),
            file: RefCell::new(None),
            state: RefCell::new(state),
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
        if bytes.len() as u64 > LIMIT || !bytes.starts_with(MAGIC) || bytes.len() < MAGIC.len() + 4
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
            file.write_all(MAGIC)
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
        if self.origin().is_some() {
            return Err("resume this checkpoint through its project".into());
        }
        self.render(session, cancel, path, progress)?;
        self.cleanup();
        Ok(())
    }

    /// Keep the lease until the caller has also committed the project version.
    pub fn render(
        &self,
        session: &mut Session,
        cancel: &Cancellation,
        path: &Path,
        progress: impl Fn(SongProgress) + Sync,
    ) -> Result<()> {
        let song = self.state.borrow().composition();
        let result = song.write_inner(session, cancel, 0, path, Some(self), progress);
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
