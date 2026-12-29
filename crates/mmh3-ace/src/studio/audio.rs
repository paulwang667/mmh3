//! Per-candidate render journals. The recovery lease owns all files. Each
//! worker has its own append cursor, so the two queues need no shared lock.
use super::{Condition, FRAMES_PER_CODE, MAX_CODES, Result};
use crate::engine::{REDO, WINDOW_FRAMES};
use std::{
    fs::{self, File, OpenOptions},
    io::ErrorKind,
    os::unix::fs::{FileExt, MetadataExt, OpenOptionsExt},
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

/// Counts for one candidate. Evaluations refer only to the incomplete window.
#[derive(Default, Debug, Clone, Copy, serde::Serialize)]
pub struct RenderProgress {
    pub latent_frames: usize,
    pub audio_frames: usize,
    pub dit_evaluations: usize,
}

#[derive(Default)]
pub(crate) struct Replayed {
    pub steps: Arc<AtomicUsize>,
    pub dit: Arc<AtomicUsize>,
    pub pcm: Arc<AtomicUsize>,
}

#[derive(Clone, Copy)]
pub(crate) enum Stage {
    Predict,
    Dit,
    Pcm,
}

impl Stage {
    pub fn path(self, owner: &Path, nonce: u64) -> PathBuf {
        let kind = match self {
            Self::Predict => "steps",
            Self::Dit => "dit",
            Self::Pcm => "pcm",
        };
        owner.with_added_extension(format!("{nonce:016x}.{kind}"))
    }

    fn values(self, from: usize, to: usize) -> Option<usize> {
        if from >= to {
            return None;
        }
        match self {
            Self::Predict if to <= WINDOW_FRAMES * 128 && to - from <= WINDOW_FRAMES => {
                Some((to - from) * 128)
            }
            Self::Dit if to <= MAX_CODES => Some((to - from.saturating_sub(REDO)) * 128),
            Self::Pcm if to <= MAX_CODES * FRAMES_PER_CODE => Some((to - from) * 2),
            _ => None,
        }
    }
}

fn io(e: std::io::Error) -> String {
    format!("audio checkpoint: {e}")
}

fn open(path: &Path, write: bool) -> Result<Option<File>> {
    match path.symlink_metadata() {
        Ok(m) if !m.is_file() || m.nlink() != 1 => {
            return Err("expected private regular audio checkpoint".into());
        }
        Ok(_) => {}
        Err(e) if e.kind() == ErrorKind::NotFound => {
            if !write {
                return Ok(None);
            }
            return OpenOptions::new()
                .create_new(true)
                .mode(0o600)
                .read(true)
                .write(true)
                .open(path)
                .map(Some)
                .map_err(io);
        }
        Err(e) => return Err(io(e)),
    }
    OpenOptions::new()
        .read(true)
        .write(write)
        .open(path)
        .map(Some)
        .map_err(io)
}

pub(crate) struct DiffusionJournal {
    pub windows: Journal,
    pub steps: Journal,
}

impl DiffusionJournal {
    // If a process exits between committing a window and clearing its steps,
    // the old predictions no longer belong to the next window.
    pub fn step_key(job: u32, previous: usize) -> u32 {
        job.wrapping_add(previous as u32)
    }

    pub fn append(
        &mut self,
        cond: &Condition,
        codes: &[u64],
        latent: &mut Vec<f32>,
        compute: impl FnOnce(&mut Vec<f32>, &mut Journal, u32) -> Result<()>,
    ) -> Result<()> {
        let previous = latent.len() / 128;
        if codes.len() <= previous {
            return Ok(());
        }
        let from = previous.saturating_sub(REDO) * 128;
        let input =
            crc32fast::hash(&serde_json::to_vec(&(cond, codes)).map_err(|e| e.to_string())?);
        if let Some(rows) = self.windows.restore(codes.len(), input)? {
            // Keep the private overlap, and leave the next window's steps intact.
            latent.truncate(from);
            latent.extend(rows);
        } else {
            self.steps.job = Self::step_key(self.windows.job, previous);
            compute(latent, &mut self.steps, input)?;
            self.windows.save(codes.len(), input, &latent[from..])?;
            self.steps.clear_predictions()?;
        }
        Ok(())
    }
}

// Magic, candidate fingerprint, start, end, input CRC, payload CRC, header CRC.
// Latent records include the private overlap. PCM records contain only owned frames.
const HEADER: usize = 28;
pub(crate) struct Journal {
    file: File,
    stage: Stage,
    job: u32,
    records: usize,
    offset: u64,
    end: usize,
    replayed: Arc<AtomicUsize>,
}

impl Journal {
    pub fn open(path: &Path, stage: Stage, job: u32, replayed: Arc<AtomicUsize>) -> Result<Self> {
        let file = open(path, true)?.unwrap();
        replayed.store(0, Ordering::Relaxed);
        Ok(Self {
            file,
            stage,
            job,
            records: 0,
            offset: 0,
            end: 0,
            replayed,
        })
    }

    pub fn has_records(&self) -> bool {
        self.file.metadata().is_ok_and(|m| m.len() >= HEADER as u64)
    }

    #[cfg(test)]
    pub fn progress(path: &Path, stage: Stage, job: u32) -> Result<usize> {
        Ok(Self::inspect(path, stage, job)?.0)
    }

    /// Return the valid prefix and whether a tail needs repair. A clean
    /// pause exactly at a record boundary is not an error.
    pub fn inspect(path: &Path, stage: Stage, job: u32) -> Result<(usize, bool)> {
        let Some(file) = open(path, false)? else {
            return Ok((0, false));
        };
        let mut log = Self {
            file,
            stage,
            job,
            records: 0,
            offset: 0,
            end: 0,
            replayed: Default::default(),
        };
        while log.read(None)?.is_some() {}
        let incomplete = log.offset != log.file.metadata().map_err(io)?.len();
        let progress = match stage {
            Stage::Predict => log.records,
            _ => log.end,
        };
        Ok((progress, incomplete))
    }

    fn read(&mut self, expected: Option<(usize, u32)>) -> Result<Option<Vec<u8>>> {
        let mut header = [0u8; HEADER];
        match self.file.read_exact_at(&mut header, self.offset) {
            Ok(()) => {}
            Err(e) if e.kind() == ErrorKind::UnexpectedEof => return Ok(None),
            Err(e) => return Err(io(e)),
        }
        let field = |i: usize| u32::from_le_bytes(header[i..i + 4].try_into().unwrap());
        let end = field(12) as usize;
        if &header[..4] != b"ACR1"
            || field(4) != self.job
            || field(8) as usize != self.end
            || field(24) != crc32fast::hash(&header[..24])
            || expected.is_some_and(|key| key != (end, field(16)))
        {
            return Ok(None);
        }
        let Some(values) = self.stage.values(self.end, end) else {
            return Ok(None);
        };
        let offset = self.offset + HEADER as u64;
        if offset + (values * 4) as u64 > self.file.metadata().map_err(io)?.len() {
            return Ok(None);
        }
        let mut bytes = vec![0; values * 4];
        self.file.read_exact_at(&mut bytes, offset).map_err(io)?;
        if crc32fast::hash(&bytes) != field(20)
            || bytes
                .chunks_exact(4)
                .any(|v| !f32::from_le_bytes(v.try_into().unwrap()).is_finite())
        {
            return Ok(None);
        }
        self.offset = offset + bytes.len() as u64;
        self.end = end;
        self.records += 1;
        Ok(Some(bytes))
    }

    pub fn restore(&mut self, end: usize, input: u32) -> Result<Option<Vec<f32>>> {
        let previous = self.end;
        let Some(bytes) = self.read(Some((end, input)))? else {
            return Ok(None);
        };
        match self.stage {
            Stage::Predict => {
                self.replayed.fetch_add(1, Ordering::Relaxed);
            }
            _ => {
                self.replayed.fetch_add(end - previous, Ordering::Relaxed);
            }
        }
        Ok(Some(
            bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect(),
        ))
    }

    /// Rebuild AB3 history in its original order, including the initial midpoint.
    /// Only the current window needs its individual network evaluations.
    pub fn predict(
        &mut self,
        window: u32,
        t: f32,
        state: &[f32],
        compute: impl FnOnce() -> Result<Vec<f32>>,
    ) -> Result<Vec<f32>> {
        let end = self.end + state.len() / 128;
        let mut hash = crc32fast::Hasher::new();
        hash.update(&window.to_le_bytes());
        hash.update(&t.to_le_bytes());
        for v in state {
            hash.update(&v.to_le_bytes());
        }
        let input = hash.finalize();
        if let Some(velocity) = self.restore(end, input)? {
            return Ok(velocity);
        }
        let velocity = compute()?;
        self.save(end, input, &velocity)?;
        Ok(velocity)
    }

    pub fn clear_predictions(&mut self) -> Result<()> {
        self.file.set_len(0).map_err(io)?;
        self.offset = 0;
        self.end = 0;
        self.records = 0;
        Ok(())
    }

    pub fn save(&mut self, end: usize, input: u32, values: &[f32]) -> Result<()> {
        if self.stage.values(self.end, end) != Some(values.len())
            || values.iter().any(|x| !x.is_finite())
        {
            return Err("invalid audio checkpoint chunk".into());
        }
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut header = b"ACR1".to_vec();
        for v in [
            self.job,
            self.end as u32,
            end as u32,
            input,
            crc32fast::hash(&bytes),
        ] {
            header.extend(v.to_le_bytes());
        }
        header.extend(crc32fast::hash(&header).to_le_bytes());
        // A damaged payload can be repaired in place when the complete header,
        // including the recomputed payload CRC, matches. Later records still
        // have to pass their own input and content checks.
        let mut old = [0; HEADER];
        let same = match self.file.read_exact_at(&mut old, self.offset) {
            Ok(()) => old == header.as_slice(),
            Err(e) if e.kind() == ErrorKind::UnexpectedEof => false,
            Err(e) => return Err(io(e)),
        };
        if !same {
            // If only the header was torn, prove that the entire recomputed
            // payload still occupies this exact interval before keeping the tail.
            let data = self.offset + HEADER as u64;
            let mut identical =
                self.file.metadata().map_err(io)?.len() >= data + bytes.len() as u64;
            if identical {
                let mut buf = [0; 16384];
                for (i, chunk) in bytes.chunks(buf.len()).enumerate() {
                    let at = data + (i * buf.len()) as u64;
                    self.file
                        .read_exact_at(&mut buf[..chunk.len()], at)
                        .map_err(io)?;
                    if &buf[..chunk.len()] != chunk {
                        identical = false;
                        break;
                    }
                }
            }
            if !identical {
                self.file.set_len(self.offset).map_err(io)?;
            }
            self.file.write_all_at(&header, self.offset).map_err(io)?;
        }
        self.file
            .write_all_at(&bytes, self.offset + HEADER as u64)
            .map_err(io)?;
        self.file.sync_data().map_err(io)?;
        self.offset += (HEADER + bytes.len()) as u64;
        self.end = end;
        Ok(())
    }
}

pub(crate) fn remove(owner: &Path, nonce: u64) -> Result<()> {
    for stage in [Stage::Dit, Stage::Predict, Stage::Pcm] {
        let path = stage.path(owner, nonce);
        match fs::remove_file(path) {
            Ok(()) => {}
            Err(e) if e.kind() == ErrorKind::NotFound => {}
            Err(e) => return Err(io(e)),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dit_cpu::try_flow_sample;

    fn scratch(suffix: &str) -> PathBuf {
        std::env::temp_dir().join(format!("ace-journal-{}-{suffix}", std::process::id()))
    }

    #[test]
    fn only_a_validated_prediction_can_advance_the_journal() -> Result<()> {
        let device = mmh3_metal::Device::new().map_err(|e| e.to_string())?;
        let owner = scratch("retry");
        let path = Stage::Predict.path(&owner, 1);
        let count = Arc::new(AtomicUsize::new(0));
        let open = || Journal::open(&path, Stage::Predict, 1, count.clone());
        let state = [0.25; 128];
        let predict = |value| {
            open()?.predict(9, 1., &state, || {
                crate::pipeline::finite_readback(&device, "DiT", |retry| {
                    Ok(vec![if retry { value } else { f32::NAN }; 128])
                })
            })
        };
        assert!(predict(f32::INFINITY).is_err());
        assert_eq!(Journal::progress(&path, Stage::Predict, 1)?, 0);
        assert_eq!(predict(0.5)?, [0.5; 128]);
        assert_eq!(Journal::progress(&path, Stage::Predict, 1)?, 1);
        let restored =
            open()?.predict(9, 1., &state, || panic!("recomputed a valid prediction"))?;
        assert_eq!(restored, [0.5; 128]);
        assert_eq!(count.load(Ordering::Relaxed), 1);
        remove(&owner, 1)
    }

    #[test]
    fn pcm_recovers_only_the_valid_prefix_and_repairs_the_tail() {
        let owner = scratch("pcm");
        let file = Stage::Pcm.path(&owner, 17);
        let count = Arc::new(AtomicUsize::new(0));
        let start = || Journal::open(&file, Stage::Pcm, 5, count.clone()).unwrap();
        let progress = || Journal::progress(&file, Stage::Pcm, 5).unwrap();
        let pcm = [0.1, -0.0, -0.25, 1.1];
        let mut log = start();
        log.save(2, 42, &pcm).unwrap();
        log.save(4, 43, &pcm).unwrap();
        assert_eq!(progress(), 4);
        assert_eq!(Journal::progress(&file, Stage::Pcm, 6).unwrap(), 0);
        assert!(start().restore(2, 40).unwrap().is_none());
        for torn in [false, true] {
            let size = log.file.metadata().unwrap().len();
            if torn {
                log.file.set_len(size - 1).unwrap();
            } else {
                log.file.write_all_at(&[0xff], size - 1).unwrap();
            }
            assert_eq!(progress(), 2);
            log = start();
            let saved = log.restore(2, 42).unwrap().unwrap();
            assert!(
                saved
                    .iter()
                    .zip(pcm)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
            assert!(log.restore(4, 43).unwrap().is_none());
            log.save(4, 43, &pcm).unwrap();
            assert_eq!(count.load(Ordering::Relaxed), 2);
            assert_eq!(progress(), 4);
        }
        remove(&owner, 17).unwrap();
        assert_eq!(progress(), 0);
    }

    #[test]
    fn header_repair_preserves_following_blocks_and_rejects_nonfinite_data() {
        let owner = scratch("header");
        let path = Stage::Pcm.path(&owner, 17);
        let open = || Journal::open(&path, Stage::Pcm, 8, Default::default()).unwrap();
        let mut log = open();
        for i in 1..=3 {
            log.save(i * 2, i as u32, &[i as f32; 4]).unwrap();
        }
        let offset = (HEADER + 16) as u64;
        log.file.write_all_at(b"torn", offset).unwrap();
        assert_eq!(Journal::inspect(&path, Stage::Pcm, 8).unwrap(), (2, true));
        log = open();
        assert!(log.restore(2, 1).unwrap().is_some());
        assert!(log.restore(4, 2).unwrap().is_none());
        log.save(4, 2, &[2.; 4]).unwrap();
        assert_eq!(log.restore(6, 3).unwrap().unwrap(), [3.; 4]);
        assert_eq!(Journal::inspect(&path, Stage::Pcm, 8).unwrap(), (6, false));
        let mut bytes = fs::read(&path).unwrap();
        bytes[HEADER..HEADER + 4].copy_from_slice(&f32::NAN.to_le_bytes());
        let crc = crc32fast::hash(&bytes[HEADER..HEADER + 16]);
        bytes[20..24].copy_from_slice(&crc.to_le_bytes());
        let crc = crc32fast::hash(&bytes[..24]);
        bytes[24..28].copy_from_slice(&crc.to_le_bytes());
        fs::write(&path, bytes).unwrap();
        assert_eq!(Journal::inspect(&path, Stage::Pcm, 8).unwrap(), (0, true));
        assert!(open().restore(2, 1).unwrap().is_none());
        remove(&owner, 17).unwrap();
    }

    #[test]
    fn a_bad_middle_record_can_be_repaired_without_losing_valid_following_chunks() {
        let owner = scratch("middle");
        let path = Stage::Pcm.path(&owner, 12);
        let count = Arc::new(AtomicUsize::new(0));
        let open = || Journal::open(&path, Stage::Pcm, 9, count.clone()).unwrap();
        let mut log = open();
        for i in 1..=4 {
            log.save(i * 2, i as u32, &[i as f32; 4]).unwrap();
        }
        let damage = (HEADER + 16 + HEADER) as u64;
        log.file.write_all_at(&[0xff], damage).unwrap();
        assert_eq!(Journal::progress(&path, Stage::Pcm, 9).unwrap(), 2);
        log = open();
        assert!(log.restore(2, 1).unwrap().is_some());
        assert!(log.restore(4, 2).unwrap().is_none());
        log.save(4, 2, &[2.; 4]).unwrap();
        assert!(log.restore(6, 3).unwrap().is_some());
        assert!(log.restore(8, 4).unwrap().is_some());
        // Include only frames read from disk, even when there is a gap.
        assert_eq!(count.load(Ordering::Relaxed), 6);
        assert_eq!(Journal::progress(&path, Stage::Pcm, 9).unwrap(), 8);
        log.file.write_all_at(&[0xff], damage).unwrap();
        log = open();
        assert!(log.restore(2, 1).unwrap().is_some());
        assert!(log.restore(4, 2).unwrap().is_none());
        log.save(4, 2, &[0.; 4]).unwrap();
        assert!(log.restore(6, 3).unwrap().is_none());
        remove(&owner, 12).unwrap();
    }

    #[test]
    fn committed_windows_supersede_steps_and_restore_private_overlap() {
        let owner = scratch("dit");
        let windows = Stage::Dit.path(&owner, 8);
        let steps = Stage::Predict.path(&owner, 8);
        let open = || DiffusionJournal {
            windows: Journal::open(&windows, Stage::Dit, 5, Default::default()).unwrap(),
            steps: Journal::open(&steps, Stage::Predict, 5, Default::default()).unwrap(),
        };
        let cond = Condition {
            caption: "strings".into(),
            lyrics: String::new(),
            duration_seconds: 12.,
            bpm: None,
            timesignature: None,
            keyscale: None,
            language: None,
        };
        let mut log = open();
        let mut latent = Vec::new();
        log.append(&cond, &[1; 256], &mut latent, |out, _, _| {
            out.resize(256 * 128, 0.1);
            Ok(())
        })
        .unwrap();
        // Simulate exit after the window sync but before clearing its step file.
        log.steps.save(256, 0, &latent).unwrap();
        let key = DiffusionJournal::step_key(5, 256);
        assert_eq!(Journal::progress(&steps, Stage::Predict, key).unwrap(), 0);
        let mut log = open();
        latent.clear();
        log.append(&cond, &[1; 256], &mut latent, |_, _, _| {
            panic!("first window recomputed")
        })
        .unwrap();
        log.append(&cond, &[1; 300], &mut latent, |out, steps, input| {
            let state = vec![0.3; 300 * 128];
            let actual = steps.predict(input, 1., &state, || Ok(state.clone()))?;
            out.truncate((256 - REDO) * 128);
            out.extend_from_slice(&actual[out.len()..]);
            Ok(())
        })
        .unwrap();
        let mut log = open();
        let mut replay = Vec::new();
        for end in [256, 300] {
            log.append(&cond, &vec![1; end], &mut replay, |_, _, _| {
                panic!("window recomputed")
            })
            .unwrap();
        }
        assert_eq!(replay, latent);
        assert_eq!(replay[(256 - REDO) * 128 - 1], 0.1);
        assert_eq!(replay[(256 - REDO) * 128], 0.3);
        remove(&owner, 8).unwrap();
    }

    #[test]
    fn interrupted_ab3_replays_initial_midpoint_and_history_exactly() {
        let owner = scratch("ab3");
        let path = Stage::Predict.path(&owner, 1);
        let count = Arc::new(AtomicUsize::new(0));
        let mut calls = 0;
        let mut sample = |limit: usize| {
            let mut log = Journal::open(&path, Stage::Predict, 1, count.clone()).unwrap();
            let out = try_flow_sample(
                "ab3",
                &mut |x, eps, t| {
                    let state: Vec<_> = x
                        .iter()
                        .zip(eps)
                        .map(|(x, e)| (1. - t) * x + t * e)
                        .collect();
                    log.predict(9, t, &state, || {
                        if calls == limit {
                            return Err("interrupted".into());
                        }
                        calls += 1;
                        Ok(state.iter().map(|x| x * t + 0.001).collect())
                    })
                },
                &[0.7; 256],
                8,
                2.,
            )?;
            log.clear_predictions()?;
            Ok::<_, String>(out)
        };
        assert_eq!(sample(3).unwrap_err(), "interrupted");
        assert_eq!(Journal::progress(&path, Stage::Predict, 1).unwrap(), 3);
        let resumed = sample(8).unwrap();
        assert_eq!(count.load(Ordering::Relaxed), 3);
        assert_eq!(Journal::progress(&path, Stage::Predict, 1).unwrap(), 0);
        let fresh = sample(16).unwrap();
        assert_eq!(calls, 16);
        assert_eq!(resumed, fresh);
        remove(&owner, 1).unwrap();
    }
}
