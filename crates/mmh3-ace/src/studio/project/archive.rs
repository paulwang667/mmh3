//! A portable backup is a sequence of length-delimited, checksummed frames.
//! File names are derived from validated project and checkpoint metadata.
//! No paths, links, locks, scratch files or unreferenced takes are imported.
use super::*;
use std::{
    fs::File,
    io::{ErrorKind, Read, Seek},
    os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt},
};

const MAGIC: &[u8; 8] = b"ACE-PR1\n";
const META: u64 = 64 << 20;
const AUDIO: u64 = 256 << 20;

#[derive(Serialize)]
pub struct BackupInfo {
    pub name: String,
    pub revision: u64,
    pub versions: usize,
    pub checkpoints: usize,
    pub has_autosave: bool,
}

struct Staging(PathBuf);
impl Staging {
    fn new(target: &Path) -> Result<Self> {
        let name = format!(
            ".ace-stage-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        );
        let path = target.with_file_name(name);
        fs::DirBuilder::new()
            .mode(0o700)
            .create(&path)
            .map_err(io)?;
        Ok(Self(path))
    }
}

impl Drop for Staging {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn vacant(path: &Path) -> Result<()> {
    if path.file_name().is_none() {
        return Err("invalid backup destination".into());
    }
    match path.symlink_metadata() {
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(()),
        Ok(_) => Err("destination already exists".into()),
        Err(e) => Err(io(e)),
    }
}
fn create(path: &Path) -> Result<File> {
    fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path)
        .map_err(io)
}

fn frame_error(e: std::io::Error) -> String {
    if e.kind() == ErrorKind::UnexpectedEof {
        "truncated backup frame".into()
    } else {
        io(e)
    }
}

// Bind every frame (including the end marker) to its byte position. This
// detects removal of complete checkpoint records as well as damaged payloads.
fn transfer(
    input: &mut impl Read,
    out: &mut impl Write,
    mut len: u64,
    position: u64,
) -> Result<[u8; 4]> {
    let mut hash = crc32fast::Hasher::new();
    hash.update(&position.to_le_bytes());
    hash.update(&len.to_le_bytes());
    let mut buf = [0u8; 65536];
    while len != 0 {
        let n = len.min(buf.len() as u64) as usize;
        input.read_exact(&mut buf[..n]).map_err(frame_error)?;
        hash.update(&buf[..n]);
        out.write_all(&buf[..n]).map_err(io)?;
        len -= n as u64;
    }
    Ok(hash.finalize().to_le_bytes())
}
fn write_frame(out: &mut File, mut src: impl Read, len: u64, limit: u64) -> Result<()> {
    if len > limit {
        return Err("backup frame too large".into());
    }
    out.write_all(&len.to_le_bytes()).map_err(io)?;
    let pos = out.stream_position().map_err(io)?;
    let crc = transfer(&mut src, out, len, pos)?;
    out.write_all(&crc).map_err(io)
}
fn pack(out: &mut File, path: &Path, limit: u64, optional: bool) -> Result<()> {
    match path.symlink_metadata() {
        Err(e) if optional && e.kind() == ErrorKind::NotFound => {
            return write_frame(out, &[][..], 0, limit);
        }
        Err(e) => return Err(io(e)),
        Ok(m) if !m.is_file() || m.nlink() != 1 => {
            return Err("expected a private regular project file".into());
        }
        Ok(_) => {}
    }
    let f = File::open(path).map_err(io)?;
    let len = f.metadata().map_err(io)?.len();
    write_frame(out, f, len, limit)
}

fn read_frame(input: &mut File, out: &mut impl Write, limit: u64) -> Result<()> {
    let mut header = [0; 8];
    input.read_exact(&mut header).map_err(frame_error)?;
    let len = u64::from_le_bytes(header);
    if len > limit {
        return Err("invalid backup frame size".into());
    }
    let pos = input.stream_position().map_err(io)?;
    let expected = transfer(input, out, len, pos)?;
    let mut crc = [0; 4];
    input.read_exact(&mut crc).map_err(frame_error)?;
    if crc != expected {
        return Err("backup checksum mismatch".into());
    }
    Ok(())
}
fn unpack(input: &mut File, path: &Path, limit: u64) -> Result<()> {
    let mut f = create(path)?;
    read_frame(input, &mut f, limit)?;
    f.sync_all().map_err(io)
}

impl Project {
    fn summary(&self, checkpoints: usize) -> BackupInfo {
        BackupInfo {
            name: self.info.name.clone(),
            revision: self.info.revision,
            versions: self.info.versions.len(),
            checkpoints,
            has_autosave: self.info.autosave.is_some(),
        }
    }

    /// Back up a consistent revision. Refuse an active checkpoint instead of
    /// silently omitting it. No locks survive publication of the archive.
    pub fn backup(&self, out: &Path) -> Result<BackupInfo> {
        vacant(out)?;
        let stage = Staging::new(out)?;
        let temp = stage.0.join("snapshot");
        let _writer = self.lock_writer()?;
        let project = Self::open(&self.dir)?;
        project.check_revision(self.info.revision)?;
        let mut jobs = Vec::new();
        for id in Recovery::checkpoint_ids(&self.dir).map_err(io)? {
            match project.recovery(&id) {
                Ok(r) => jobs.push(r),
                Err(e) if e == "checkpoint already published" => continue,
                Err(e) => return Err(e),
            }
        }
        if let Some(a) = &project.info.autosave {
            a.draft.composition()?;
        }
        let mut f = create(&temp)?;
        f.write_all(MAGIC).map_err(io)?;
        pack(&mut f, &self.dir.join("project.json"), META, false)?;
        for v in &project.info.versions {
            project.verify(v.id)?;
            if matches!(v.data, VersionData::Take { .. }) {
                let wav = project.path(v.id);
                pack(&mut f, &wav, AUDIO, false)?;
                pack(&mut f, &sidecar(&wav), META, false)?;
            }
        }
        for r in &jobs {
            let json = r.snapshot()?;
            write_frame(&mut f, &json[..], json.len() as u64, META)?;
            for path in r.render_paths() {
                pack(&mut f, &path, AUDIO, true)?;
            }
        }
        write_frame(&mut f, &[][..], 0, META)?;
        f.sync_all().map_err(io)?;
        fs::hard_link(&temp, out).map_err(io)?;
        Ok(project.summary(jobs.len()))
    }

    fn extract(archive: &Path, dir: &Path) -> Result<(Self, BackupInfo)> {
        regular(archive)?;
        let mut f = File::open(archive).map_err(io)?;
        let mut magic = [0; 8];
        f.read_exact(&mut magic).map_err(frame_error)?;
        if &magic != MAGIC {
            return Err("unsupported ACE backup".into());
        }
        create(&dir.join(".lock"))?;
        unpack(&mut f, &dir.join("project.json"), META)?;
        let p = Self::open(dir)?;
        if let Some(a) = &p.info.autosave {
            a.draft.composition()?;
        }
        for v in &p.info.versions {
            if matches!(v.data, VersionData::Take { .. }) {
                let wav = p.path(v.id);
                unpack(&mut f, &wav, AUDIO)?;
                unpack(&mut f, &sidecar(&wav), META)?;
            }
            p.verify(v.id)?;
        }
        let mut count = 0;
        loop {
            let mut json = Vec::new();
            read_frame(&mut f, &mut json, META)?;
            if json.is_empty() {
                break;
            }
            let r = Recovery::import(dir, &json)?;
            let id = r.checkpoint_id().ok_or("missing checkpoint ID")?;
            for path in r.render_paths() {
                unpack(&mut f, &path, AUDIO)?;
            }
            drop(r);
            p.recovery(&id)?.saved_audio()?;
            count += 1;
        }
        if f.read(&mut [0]).map_err(io)? != 0 {
            return Err("unexpected trailing backup data".into());
        }
        let summary = p.summary(count);
        Ok((p, summary))
    }

    /// Run the same complete validation as a restore without publishing a project.
    pub fn verify_backup(archive: &Path) -> Result<BackupInfo> {
        let stage = Staging::new(&std::env::temp_dir().join("verify"))?;
        Ok(Self::extract(archive, &stage.0)?.1)
    }

    /// Stage on the destination volume, then publish only after validating
    /// every version, session, checkpoint and the final frame.
    pub fn restore(archive: &Path, dest: &Path) -> Result<Self> {
        vacant(dest)?;
        let stage = Staging::new(dest)?;
        let (mut p, _) = Self::extract(archive, &stage.0)?;
        vacant(dest)?;
        fs::rename(&stage.0, dest).map_err(io)?;
        p.dir = dest.to_owned();
        Ok(p)
    }
}
