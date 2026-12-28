//! A portable project is a directory of immutable versions and a single
//! atomically replaced manifest. Only publication holds the writer lock.
use super::*;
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
    #[serde(flatten)]
    pub data: VersionData,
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

    fn commit(&mut self, mut next: ProjectInfo, take: Option<&Take>) -> Result<()> {
        let lock = self.dir.join(".lock");
        regular(&lock)?;
        let writer = fs::OpenOptions::new().write(true).open(lock).map_err(io)?;
        writer.lock().map_err(io)?;
        Self::open(&self.dir)?.check_revision(self.info.revision)?;
        next.revision = self
            .info
            .revision
            .checked_add(1)
            .ok_or("project revision exhausted")?;
        next.updated_ms = now();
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

    /// Return regular file paths after checking the immutable session checksum.
    pub fn files(&self, id: Option<u64>) -> Result<(PathBuf, PathBuf)> {
        let v = self.selected(id)?;
        let VersionData::Take { session_crc32, .. } = &v.data else {
            return Err("select a rendered version".into());
        };
        let path = self.path(v.id);
        let json = sidecar(&path);
        regular(&path)?;
        regular(&json)?;
        if crc32fast::hash(&fs::read(&json).map_err(io)?) != *session_crc32 {
            return Err("project session checksum mismatch".into());
        }
        Ok((path, json))
    }

    pub fn load(&self, id: Option<u64>) -> Result<Take> {
        Take::load(&self.files(id)?.0)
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
        next.versions.push(Version {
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

    pub fn save_draft(&mut self, draft: ProjectDraft, name: &str) -> Result<u64> {
        draft.composition()?;
        self.append(
            self.info.head,
            true,
            name,
            "draft",
            VersionData::Draft { draft },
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

    pub fn batch(self, operation: &str, name: Option<&str>) -> Result<ProjectBatch> {
        let name = name.unwrap_or(operation);
        label(name)?;
        label(operation)?;
        Ok(ProjectBatch {
            parent: self.info.head,
            project: self,
            name: name.into(),
            operation: operation.into(),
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
    first: bool,
}
impl ProjectBatch {
    pub fn record(&mut self, take: &Take) -> Result<u64> {
        let id = self.project.append(
            self.parent,
            self.first,
            &self.name,
            &self.operation,
            take_data(take),
            Some(take),
        )?;
        self.first = false;
        Ok(id)
    }
}
