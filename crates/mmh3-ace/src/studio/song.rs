//! Exact-duration generation. Keep a bounded PCM conversion buffer and
//! publish a pair only after the last sample and code have been verified.
use super::*;
use crate::pipeline::Selection;
use std::{io, os::unix::fs::FileExt, sync::Arc};

#[derive(Debug, Clone)]
pub enum SongProgress {
    MusicCodes(usize),
    Audio(SongPreview),
}

/// A playable, immutable prefix. Positional reads never move the decoder's
/// write cursor. A slow reader can finish even after the file is published.
#[derive(Debug, Clone)]
pub struct SongPreview {
    file: Arc<fs::File>,
    frames: usize,
}

impl SongPreview {
    pub fn frames(&self) -> usize {
        self.frames
    }
    pub fn wav_size(&self) -> usize {
        44 + self.frames * 4
    }

    pub fn write_wav(&self, out: &mut impl Write) -> io::Result<()> {
        out.write_all(&header((self.frames * 4) as u32))?;
        let mut offset = 44;
        let mut buffer = [0; 32768];
        while offset < self.wav_size() {
            let len = buffer.len().min(self.wav_size() - offset);
            self.file.read_exact_at(&mut buffer[..len], offset as u64)?;
            out.write_all(&buffer[..len])?;
            offset += len;
        }
        Ok(())
    }
}

struct Pending {
    path: PathBuf,
    file: Arc<fs::File>,
}

impl Pending {
    fn new(path: &Path) -> Result<Self> {
        let mut name = path.as_os_str().to_owned();
        name.push(".part");
        let path = PathBuf::from(name);
        let file = fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .read(true)
            .open(&path)
            .map_err(|e| format!("cannot create {}: {e}", path.display()))?;
        Ok(Self {
            file: Arc::new(file),
            path,
        })
    }
}
impl Drop for Pending {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

struct Writer {
    wav: Pending,
    target: usize,
    samples: usize,
    crc: crc32fast::Hasher,
    buffer: Vec<u8>,
}

impl Writer {
    fn new(path: &Path, codes: usize) -> Result<Self> {
        for p in [path, &sidecar(path)] {
            if p.try_exists().map_err(|e| e.to_string())? {
                return Err(format!("output already exists: {}", p.display()));
            }
        }
        let wav = Pending::new(path)?;
        let target = codes * STRIDE;
        wav.file
            .as_ref()
            .write_all(&header((target * 2) as u32))
            .map_err(|e| e.to_string())?;
        Ok(Self {
            wav,
            target,
            samples: 0,
            crc: crc32fast::Hasher::new(),
            buffer: Vec::with_capacity(65536),
        })
    }

    fn append(&mut self, pcm: &[f32]) -> Result<()> {
        if pcm.len() % 2 != 0 || pcm.len() > self.target - self.samples {
            return Err("invalid stereo chunk length".into());
        }
        for chunk in pcm.chunks(32768) {
            self.buffer.clear();
            for &sample in chunk {
                if !sample.is_finite() {
                    return Err("non-finite song audio".into());
                }
                let value = (sample.clamp(-1., 1.) * 32767.).round() as i16;
                self.buffer.extend_from_slice(&value.to_le_bytes());
            }
            self.wav
                .file
                .as_ref()
                .write_all(&self.buffer)
                .map_err(|e| e.to_string())?;
            self.crc.update(&self.buffer);
            self.samples += chunk.len();
        }
        Ok(())
    }

    fn preview(&self) -> SongPreview {
        SongPreview {
            file: self.wav.file.clone(),
            frames: self.samples / 2,
        }
    }

    fn finish(self, path: &Path, mut info: Checkpoint, cancel: &Cancellation) -> Result<()> {
        if self.samples != self.target || info.codes.len() * STRIDE != self.target {
            return Err("incomplete song audio or codes".into());
        }
        info.pcm_crc32 = Some(self.crc.finalize());
        let json = sidecar(path);
        let meta = Pending::new(&json)?;
        serde_json::to_writer(meta.file.as_ref(), &info).map_err(|e| e.to_string())?;
        self.wav
            .file
            .sync_all()
            .and_then(|_| meta.file.sync_all())
            .map_err(|e| e.to_string())?;
        if cancel.cancelled() {
            return Err("generation cancelled".into());
        }
        // Hard links give create-new semantics even if another writer races us.
        fs::hard_link(&meta.path, &json).map_err(|e| e.to_string())?;
        if let Err(e) = fs::hard_link(&self.wav.path, path) {
            let _ = fs::remove_file(json);
            return Err(e.to_string());
        }
        Ok(())
    }
}

impl Composition<'_> {
    pub fn song_codes(&self) -> Result<usize> {
        self.validate()?;
        if self.edit.is_some() || self.options.dspark {
            return Err("full songs require a fresh composition without DSpark".into());
        }
        code_index(self.options.duration.ok_or("song requires duration")?)
    }

    /// Generate one zero-based take to a new file. Progress callbacks may
    /// arrive concurrently from the LM and decoder threads.
    pub fn write_song(
        &self,
        session: &mut Session,
        cancel: &Cancellation,
        index: usize,
        path: &Path,
        progress: impl Fn(SongProgress) + Sync,
    ) -> Result<()> {
        self.write_inner(session, cancel, index, path, None, progress)
    }

    pub(super) fn write_inner(
        &self,
        session: &mut Session,
        cancel: &Cancellation,
        index: usize,
        path: &Path,
        recovery: Option<&Recovery>,
        progress: impl Fn(SongProgress) + Sync,
    ) -> Result<()> {
        let codes = self.song_codes()?;
        if index >= self.takes {
            return Err("invalid take index".into());
        }
        if cancel.cancelled() {
            return Err("generation cancelled".into());
        }
        let mut writer = Writer::new(path, codes)?;
        let music_seed = self.first_music_seed + index as u64;
        let mut checkpoint = None;
        session.run_selection(
            &self.options,
            false,
            self.nfe,
            Some(music_seed),
            Playback::Wav,
            cancel,
            Selection::Song {
                codes,
                recovery,
                progress: &|n| progress(SongProgress::MusicCodes(n)),
            },
            |tokens| {
                checkpoint = Some(Checkpoint {
                    arrangement: self.options.arrangement.clone(),
                    codes: tokens.codes.clone(),
                    condition: tokens.condition.clone(),
                    plan: tokens.plan.clone(),
                    abc: tokens.abc.clone(),
                    prompt: Some(self.options.caption.clone()),
                    seed: self.options.seed,
                    music_seed: Some(music_seed),
                    pcm_crc32: None,
                    loudness: None,
                });
                Ok(())
            },
            |pcm| {
                writer.append(pcm)?;
                progress(SongProgress::Audio(writer.preview()));
                Ok(())
            },
        )?;
        writer.finish(path, checkpoint.ok_or("missing song checkpoint")?, cancel)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Scratch(PathBuf);
    impl Scratch {
        fn new() -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let dir = std::env::temp_dir().join(format!(
                "ace-song-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&dir).unwrap();
            Self(dir)
        }
        fn path(&self) -> PathBuf {
            self.0.join("song.wav")
        }
        fn files(&self) -> usize {
            fs::read_dir(&self.0).unwrap().count()
        }
    }
    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    fn checkpoint(n: usize) -> Checkpoint {
        serde_json::from_value(serde_json::json!({
            "codes": vec![13;n],"duration_seconds":n as f64/25.,
            "caption":"piano","lyrics":"[Instrumental]","seed":42
        }))
        .unwrap()
    }
    #[test]
    fn edit_resume_rejects_changed_audio_selection_and_settings() {
        let dir = Scratch::new();
        let path = dir.0.join("repaint.ace-resume");
        let mut base = Take {
            info: checkpoint(100),
            pcm: vec![7; 100 * STRIDE],
        };
        let mut session = Session::new(&dir.0, true);
        let mut attempt = |base: &Take, start: usize, matching: bool| {
            let edit = base
                .repaint(start..start + 25)
                .unwrap()
                .match_loudness(matching);
            let song = Creation::default().compose(Some(edit), None, 1920).unwrap();
            let cancel = Cancellation::default();
            cancel.cancel();
            let error = Recovery::run_edit(
                &path,
                &song,
                &mut session,
                &cancel,
                |_| {},
                |_| panic!("published a cancelled edit"),
            )
            .err()
            .unwrap();
            if error.contains("cancelled") {
                true
            } else {
                assert!(error.contains("does not match"), "{error}");
                false
            }
        };
        assert!(attempt(&base, 10, true));
        assert!(!attempt(&base, 11, true));
        assert!(!attempt(&base, 10, false));
        base.pcm[0] += 1;
        assert!(!attempt(&base, 10, true));
        base.pcm[0] -= 1;
        base.info.codes[0] += 1;
        assert!(!attempt(&base, 10, true));
        base.info.codes[0] -= 1;
        fs::write(&path, b"truncated").unwrap();
        assert!(attempt(&base, 10, true));
        let record = Recovery::open(&path).unwrap();
        assert_eq!(record.target_codes(), 25);
        assert_eq!(record.saved_codes(), 0);
        record.discard().unwrap();
    }

    #[test]
    fn stream_prefers_newest_matching_state_and_rebuilds_only_unreadable_copies() {
        let dir = Scratch::new();
        let path = dir.0.join("take-1.ace-resume");
        let song = Creation {
            caption: Some("piano".into()),
            ..Default::default()
        }
        .compose(None, Some(4.), 0)
        .unwrap();
        let open = || Recovery::open_stream(&path, &song.options, 43, 16);
        let inspect = || Recovery::inspect_stream(&path, &song.options, 43, 16);
        let repair = || Recovery::recover_stream(&path, &song.options, 43, 16);
        assert!(inspect().unwrap().is_none());
        assert_eq!(dir.files(), 0);
        let r = open().unwrap();
        let stale = fs::read(&path).unwrap();
        r.planned(
            &serde_json::from_value(serde_json::json!({
                "music_prefix_text":"p","music_limit":100,"plan":"solo",
                "condition":{"caption":"piano","lyrics":"","duration_seconds":4.}
            }))
            .unwrap(),
        )
        .unwrap();
        for i in 1..=50 {
            r.record(i, i as u64).unwrap();
        }
        assert!(repair().is_err());
        drop(r);
        fs::write(&path, &stale).unwrap();
        assert_eq!(inspect().unwrap().unwrap().saved_codes(), 50);
        assert_eq!(fs::read(&path).unwrap(), stale);
        assert!(Recovery::recover_stream(&path, &song.options, 44, 16).is_err());
        assert_eq!(open().unwrap().saved_codes(), 50);
        for p in [
            path.clone(),
            path.with_added_extension("bak"),
            path.with_added_extension("history0"),
            path.with_added_extension("history1"),
        ] {
            fs::write(p, b"broken").unwrap();
        }
        assert!(inspect().unwrap().is_none());
        assert!(open().is_err());
        let lock = fs::File::open(&path).unwrap();
        lock.try_lock().unwrap();
        assert!(repair().is_err());
        drop(lock);
        assert_eq!(fs::read(&path).unwrap(), b"broken");
        let new = repair().unwrap();
        assert_eq!(new.saved_codes(), 0);
        assert_eq!(new.music_seed(), 43);
        assert_eq!(new.target_codes(), 100);
        drop(new);
        open().unwrap().discard().unwrap();
        assert_eq!(dir.files(), 0);
    }

    #[test]
    fn streaming_recovery_keeps_candidates_distinct_and_recovers_from_backup() {
        let dir = Scratch::new();
        let path = dir.0.join("stream.ace-resume");
        let song = Creation {
            caption: Some("piano".into()),
            ..Default::default()
        }
        .compose(None, Some(10.), 0)
        .unwrap();
        let open = || Recovery::open_stream(&path, &song.options, 43, 16);
        let record = open().unwrap();
        assert_eq!(record.target_codes(), 250);
        assert!(open().is_err());
        drop(record);
        assert!(Recovery::open_stream(&path, &song.options, 45, 16).is_err());
        assert!(Recovery::open_stream(&path, &song.options, 43, 8).is_err());
        let mut other = song.options.clone();
        other.seed = other.seed.wrapping_add(1);
        assert!(Recovery::open_stream(&path, &other, 43, 16).is_err());
        fs::write(&path, b"truncated").unwrap();
        let restored = open().unwrap();
        assert!(restored.from_backup());
        assert_eq!(restored.music_seed(), 43);
        restored.discard().unwrap();
        assert!(!Recovery::exists(&path));
        drop(Recovery::create(&song, 0, &path).unwrap());
        assert!(open().is_err());
    }

    #[test]
    fn recovery_is_exclusive_checked_and_survives_output_failure() {
        let dir = Scratch::new();
        let path = dir.0.join("a.ace-resume");
        let song = Creation {
            caption: Some("piano".into()),
            takes: Some(2),
            ..Default::default()
        }
        .compose(None, Some(2.), 0)
        .unwrap();
        let r = Recovery::create(&song, 1, &path).unwrap();
        assert_eq!(r.music_seed(), 44);
        assert!(Recovery::open(&path).is_err());
        assert!(Recovery::create(&song, 0, &path).is_err());
        let cancel = Cancellation::default();
        cancel.cancel();
        assert!(
            r.run(
                &mut Session::new(&dir.0, true),
                &cancel,
                &dir.path(),
                |_| {}
            )
            .is_err()
        );
        let r = Recovery::open(&path).unwrap();
        assert_eq!(r.saved_codes(), 0);
        assert_eq!(r.target_codes(), 50);
        fs::write(dir.path(), b"existing").unwrap();
        assert!(
            r.run(
                &mut Session::new(&dir.0, true),
                &Cancellation::default(),
                &dir.path(),
                |_| {}
            )
            .is_err()
        );
        assert_eq!(fs::read(dir.path()).unwrap(), b"existing");
        let link = dir.0.join("link");
        std::os::unix::fs::symlink(&path, &link).unwrap();
        assert!(Recovery::open(&link).is_err());
        let mut bytes = fs::read(&path).unwrap();
        *bytes.last_mut().unwrap() ^= 1;
        fs::write(&path, &bytes).unwrap();
        let backup = path.with_added_extension("bak");
        let recovered = Recovery::open(&path).unwrap();
        assert!(recovered.from_backup());
        assert_eq!(recovered.music_seed(), 44);
        assert_eq!(fs::read(&path).unwrap(), bytes);
        assert!(Recovery::open(&path).is_err());
        drop(recovered);
        fs::write(&backup, b"broken").unwrap();
        let r = Recovery::open(&path).unwrap();
        assert_eq!(r.recovery_source(), "history");
        assert_eq!(r.music_seed(), 44);
        drop(r);
        for name in ["history0", "history1"] {
            let slot = path.with_added_extension(name);
            if slot.exists() {
                fs::write(slot, b"torn").unwrap();
            }
        }
        assert!(Recovery::open(&path).is_err());
        assert_eq!(fs::read(&path).unwrap(), bytes);
        assert_eq!(fs::read(&backup).unwrap(), b"broken");
    }

    #[test]
    fn long_song_keeps_codes_through_repeated_missing_and_damaged_snapshots() {
        let dir = Scratch::new();
        let path = dir.0.join("long.ace-resume");
        let backup = path.with_added_extension("bak");
        let song = Creation {
            caption: Some("piano".into()),
            ..Default::default()
        }
        .compose(None, Some(600.), 0)
        .unwrap();
        let mut r = Recovery::create(&song, 0, &path).unwrap();
        let plan = serde_json::from_value(serde_json::json!({
            "music_prefix_text":"test", "music_limit":15000, "plan":"instrumental",
            "condition":{"caption":"test","lyrics":"","duration_seconds":600.0}
        }))
        .unwrap();
        r.planned(&plan).unwrap();
        // Exercise non-round window boundaries and a final partial window.
        let mut saved = vec![];
        for (i, end) in [256, 768, 1280, 4500, 7500, 14592, 15000]
            .into_iter()
            .enumerate()
        {
            for n in saved.len() + 1..=end {
                saved.push(n as u64);
                r.record(n, n as u64).unwrap();
            }
            r.flush_music().unwrap();
            drop(r);
            match i % 3 {
                0 => fs::remove_file(&path).unwrap(),
                1 => fs::write(&path, b"bad").unwrap(),
                _ => fs::write(&backup, b"bad").unwrap(),
            }
            assert_eq!(Recovery::checkpoint_ids(&dir.0).unwrap().len(), 1);
            r = Recovery::open(&path).unwrap();
            assert_eq!(r.from_backup(), i % 3 != 2);
            assert_eq!(r.saved().1, saved);
            assert!(Recovery::open(&path).is_err());
            r.flush_music().unwrap();
            drop(r);
            r = Recovery::open(&path).unwrap();
            assert!(!r.from_backup());
        }
        r.discard().unwrap();
        assert_eq!(dir.files(), 0);
    }

    #[test]
    fn history_uses_the_newest_valid_generation_and_repairs_the_pair() {
        let dir = Scratch::new();
        let path = dir.0.join("job.ace-resume");
        let backup = path.with_added_extension("bak");
        let song = Creation {
            caption: Some("piano".into()),
            ..Default::default()
        }
        .compose(None, Some(4.), 0)
        .unwrap();
        let r = Recovery::create(&song, 0, &path).unwrap();
        r.planned(
            &serde_json::from_value(serde_json::json!({
                "music_prefix_text":"p","music_limit":100,"plan":"solo",
                "condition":{"caption":"piano","lyrics":"","duration_seconds":4.}
            }))
            .unwrap(),
        )
        .unwrap();
        for n in 1..=50 {
            r.record(n, n as u64).unwrap();
        }
        fs::remove_file(&path).unwrap();
        fs::remove_file(&backup).unwrap();
        assert!(Recovery::open(&path).is_err());
        drop(r);
        assert_eq!(Recovery::checkpoint_ids(&dir.0).unwrap().len(), 1);
        let r = Recovery::open(&path).unwrap();
        assert_eq!(r.recovery_source(), "history");
        assert_eq!(r.saved_codes(), 50);
        drop(r);
        // Generation 5 contains 50 codes. Generation 4 still has 25.
        fs::write(path.with_added_extension("history1"), b"truncated").unwrap();
        let r = Recovery::open(&path).unwrap();
        assert_eq!(r.saved_codes(), 25);
        assert!(!path.exists() && !backup.exists());
        r.flush_music().unwrap();
        drop(r);
        assert_eq!(Recovery::open(&path).unwrap().recovery_source(), "primary");
        fs::remove_file(&path).unwrap();
        let r = Recovery::open(&path).unwrap();
        assert_eq!(r.recovery_source(), "backup");
        r.discard().unwrap();
        assert_eq!(dir.files(), 0);
    }

    #[test]
    fn backups_are_bound_to_the_job_and_cannot_bypass_a_lease() {
        let dir = Scratch::new();
        let path = dir.0.join("first.ace-resume");
        let backup = path.with_added_extension("bak");
        let other = dir.0.join("other.ace-resume");
        let song = Creation {
            caption: Some("piano".into()),
            ..Default::default()
        }
        .compose(None, Some(8.), 0)
        .unwrap();
        let r = Recovery::create(&song, 0, &path).unwrap();
        fs::remove_file(&path).unwrap();
        assert!(Recovery::open(&path).is_err());
        drop(r);
        fs::copy(&backup, other.with_added_extension("bak")).unwrap();
        assert!(Recovery::open(&other).is_err());
        assert!(Recovery::open(&backup).is_err());
        assert!(Recovery::create(&song, 0, &path).is_err());
        let r = Recovery::open(&path).unwrap();
        assert!(r.from_backup());
        r.discard().unwrap();
        assert!(!backup.exists());
    }

    #[test]
    fn duration_must_be_exact_and_explicit() {
        let job = |duration| {
            Creation {
                caption: Some("piano".into()),
                ..Default::default()
            }
            .compose(None, duration, 0)
            .unwrap()
            .song_codes()
        };
        for (seconds, codes) in [
            (0.08, 2),
            (10.24, 256),
            (30.72, 768),
            (180., 4500),
            (300., 7500),
            (600., 15000),
        ] {
            assert_eq!(job(Some(seconds)), Ok(codes));
        }
        for seconds in [
            None,
            Some(0.),
            Some(0.04),
            Some(1.01),
            Some(f64::INFINITY),
            Some(600.04),
        ] {
            assert!(job(seconds).is_err());
        }
    }

    #[test]
    fn snapshots_stay_readable_after_growth_and_publication() {
        let dir = Scratch::new();
        let path = dir.path();
        let mut writer = Writer::new(&path, 2).unwrap();
        writer.append(&[0., 1., -1., 0.5]).unwrap();
        let preview = writer.preview();
        let mut first = Vec::new();
        preview.write_wav(&mut first).unwrap();
        assert_eq!(&first[..44], &header(8));
        assert_eq!(&first[44..], &[0, 0, 255, 127, 1, 128, 0, 64]);
        assert!(!path.exists() && !sidecar(&path).exists());
        writer.append(&vec![0.25; 2 * STRIDE - 4]).unwrap();
        let full = writer.preview();
        writer
            .finish(&path, checkpoint(2), &Cancellation::default())
            .unwrap();
        assert_eq!(dir.files(), 2);
        let mut bytes = Vec::new();
        preview.write_wav(&mut bytes).unwrap();
        assert_eq!(first, bytes);
        bytes.clear();
        full.write_wav(&mut bytes).unwrap();
        assert!(bytes == fs::read(&path).unwrap());
        let take = Take::load(&path).unwrap();
        assert_eq!(take.pcm()[4], 8192);
        assert_eq!(take.codes(), [13, 13]);
        assert!(Writer::new(&path, 2).is_err());
    }

    #[test]
    fn failures_and_cancellation_publish_nothing() {
        let dir = Scratch::new();
        let path = dir.path();
        let mut writer = Writer::new(&path, 2).unwrap();
        assert!(Writer::new(&path, 2).is_err());
        assert!(writer.append(&[f32::NAN, 0.]).is_err());
        assert!(writer.append(&[1.]).is_err());
        assert!(writer.append(&vec![0.; 2 * STRIDE + 2]).is_err());
        assert!(
            writer
                .finish(&path, checkpoint(2), &Cancellation::default())
                .is_err()
        );
        assert_eq!(dir.files(), 0);
        for n in [1, 2] {
            let mut writer = Writer::new(&path, 2).unwrap();
            writer.append(&vec![0.; 2 * STRIDE]).unwrap();
            let cancel = Cancellation::default();
            if n == 2 {
                cancel.cancel();
            }
            assert!(writer.finish(&path, checkpoint(n), &cancel).is_err());
            assert_eq!(dir.files(), 0);
        }
        let mut writer = Writer::new(&path, 2).unwrap();
        writer.append(&vec![0.; 2 * STRIDE]).unwrap();
        fs::write(&path, b"other").unwrap();
        assert!(
            writer
                .finish(&path, checkpoint(2), &Cancellation::default())
                .is_err()
        );
        assert_eq!(dir.files(), 1);
        assert_eq!(fs::read(&path).unwrap(), b"other");
    }

    #[test]
    fn five_minutes_of_chunked_stereo_roundtrip() {
        let dir = Scratch::new();
        let path = dir.path();
        let codes = 7500;
        let mut writer = Writer::new(&path, codes).unwrap();
        let chunk = [-0.25, 0.5].repeat(96 * FRAMES_PER_CODE);
        let mut left = codes * STRIDE;
        while left > 0 {
            let n = left.min(chunk.len());
            writer.append(&chunk[..n]).unwrap();
            assert_eq!(writer.buffer.capacity(), 65536);
            left -= n;
        }
        writer
            .finish(&path, checkpoint(codes), &Cancellation::default())
            .unwrap();
        assert_eq!(fs::metadata(&path).unwrap().len(), 57600044);
        let take = Take::load(&path).unwrap();
        assert_eq!(take.seconds(), 300.);
        assert!(
            take.pcm()
                .chunks_exact(2)
                .all(|pair| pair == [-8192, 16384])
        );
    }
}
