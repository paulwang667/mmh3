//! ACE takes pair immutable 48 kHz stereo PCM with editable semantic codes.
//! Positions are zero-based code indices (25 per second), ends exclusive.

mod arrangement;
pub(crate) mod audio;
pub use arrangement::{Arrangement, Section};
pub use audio::RenderProgress;
mod loudness;
mod project;
pub use project::{
    Autosave, BackupInfo, Comparison, Project, ProjectBatch, ProjectDraft, ProjectInfo,
    ProjectRecovery, Version, VersionData,
};
mod recovery;
pub use recovery::Recovery;
mod song;
mod structure;
pub use loudness::Loudness;
pub use song::{SongPreview, SongProgress};
pub use structure::StructureOp;

use crate::engine::{Condition, MAX_DURATION_SECONDS, MUSIC_TOKEN_RATE_HZ, SongOptions};
use crate::pipeline::{Cancellation, Playback, Session};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    io::Write,
    ops::Range,
    path::{Path, PathBuf},
};

type Result<T> = std::result::Result<T, String>;
const FRAMES_PER_CODE: usize = 1920;
const STRIDE: usize = FRAMES_PER_CODE * 2;
const MAX_CODES: usize = (MAX_DURATION_SECONDS * MUSIC_TOKEN_RATE_HZ) as usize;

pub fn code_index(seconds: f64) -> Result<usize> {
    let pos = seconds * MUSIC_TOKEN_RATE_HZ;
    if !(0.0..=MAX_CODES as f64).contains(&pos) || (pos.round() - pos).abs() > 1e-6 {
        return Err("time must be a multiple of 0.04 seconds between 0 and 600".into());
    }
    Ok(pos.round() as usize)
}

// The flat field layout also accepts generate_song's original checkpoints.
#[derive(Clone, Serialize, Deserialize)]
struct Checkpoint {
    codes: Vec<u64>,
    #[serde(flatten)]
    condition: Condition,
    seed: u64,
    #[serde(default)]
    music_seed: Option<u64>,
    #[serde(default)]
    prompt: Option<String>,
    #[serde(default)]
    plan: String,
    #[serde(default)]
    abc: Option<String>,
    #[serde(default)]
    pcm_crc32: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    loudness: Option<Loudness>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    arrangement: Option<Arrangement>,
}

pub struct Take {
    info: Checkpoint,
    pcm: Vec<i16>,
}

fn sidecar(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(".session.json");
    name.into()
}

fn header(len: u32) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(44);
    bytes.extend(b"RIFF");
    bytes.extend((len + 36).to_le_bytes());
    bytes.extend(b"WAVEfmt ");
    bytes.extend(16u32.to_le_bytes());
    bytes.extend(1u16.to_le_bytes());
    bytes.extend(2u16.to_le_bytes());
    bytes.extend(48000u32.to_le_bytes());
    bytes.extend(192000u32.to_le_bytes());
    bytes.extend(4u16.to_le_bytes());
    bytes.extend(16u16.to_le_bytes());
    bytes.extend(b"data");
    bytes.extend(len.to_le_bytes());
    bytes
}

impl Take {
    /// Reassemble an edited timeline for a fixed-length repaint. The caller
    /// supplies one semantic code per 40 ms of interleaved 48 kHz stereo.
    pub fn from_timeline(
        codes: Vec<u64>,
        pcm: Vec<i16>,
        mut condition: Condition,
        seed: u64,
    ) -> Result<Self> {
        if codes.is_empty()
            || codes.len() > MAX_CODES
            || codes.iter().any(|&v| v >= 32768)
            || pcm.len() != codes.len() * STRIDE
        {
            return Err("invalid ACE timeline codes or PCM length".into());
        }
        condition.duration_seconds = codes.len() as f64 / MUSIC_TOKEN_RATE_HZ;
        Ok(Self {
            info: Checkpoint {
                codes,
                condition,
                seed,
                music_seed: None,
                prompt: None,
                plan: String::new(),
                abc: None,
                pcm_crc32: None,
                loudness: None,
                arrangement: None,
            },
            pcm,
        })
    }

    pub fn codes(&self) -> &[u64] {
        &self.info.codes
    }
    pub fn pcm(&self) -> &[i16] {
        &self.pcm
    }
    pub fn condition(&self) -> &Condition {
        &self.info.condition
    }
    pub fn loudness(&self) -> Option<Loudness> {
        self.info.loudness
    }
    pub fn seed(&self) -> u64 {
        self.info.seed
    }
    pub fn music_seed(&self) -> u64 {
        self.info
            .music_seed
            .unwrap_or_else(|| self.seed().wrapping_add(1))
    }
    pub fn seconds(&self) -> f64 {
        self.codes().len() as f64 / MUSIC_TOKEN_RATE_HZ
    }
    pub fn prompt(&self) -> &str {
        self.info
            .prompt
            .as_deref()
            .unwrap_or(&self.condition().caption)
    }

    pub fn load(path: &Path) -> Result<Self> {
        let json = sidecar(path);
        let info: Checkpoint = serde_json::from_reader(
            fs::File::open(&json).map_err(|e| format!("{}: {e}", json.display()))?,
        )
        .map_err(|e| format!("{}: {e}", json.display()))?;
        if info.codes.is_empty()
            || info.codes.len() > MAX_CODES
            || info.codes.iter().any(|&v| v >= 32768)
        {
            return Err("invalid music codes in session".into());
        }
        if let Some(a) = &info.arrangement {
            a.validate(Some(info.codes.len() as f64 / MUSIC_TOKEN_RATE_HZ), false)?;
        }
        let len = info.codes.len() * STRIDE * 2;
        if fs::metadata(path)
            .map_err(|e| format!("{}: {e}", path.display()))?
            .len()
            != (len + 44) as u64
        {
            return Err("session length does not match WAV".into());
        }
        let bytes = fs::read(path).map_err(|e| e.to_string())?;
        if bytes.len() != len + 44 || bytes[..44] != header(len as u32) {
            return Err("expected an ACE 48 kHz stereo PCM16 WAV".into());
        }
        if info
            .pcm_crc32
            .is_some_and(|crc| crc != crc32fast::hash(&bytes[44..]))
        {
            return Err("WAV samples do not match this session".into());
        }
        let pcm = bytes[44..]
            .chunks_exact(2)
            .map(|p| i16::from_le_bytes([p[0], p[1]]))
            .collect();
        Ok(Self { info, pcm })
    }

    /// Refuse to overwrite either a WAV or an existing checkpoint.
    pub fn save(&self, path: &Path) -> Result<()> {
        let samples: Vec<u8> = self.pcm.iter().flat_map(|s| s.to_le_bytes()).collect();
        let mut info = self.info.clone();
        info.pcm_crc32 = Some(crc32fast::hash(&samples));
        let json = serde_json::to_vec(&info).map_err(|e| e.to_string())?;
        let checkpoint = sidecar(path);
        let mut wave =
            fs::File::create_new(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let result = (|| -> std::io::Result<()> {
            wave.write_all(&header(samples.len() as u32))?;
            wave.write_all(&samples)?;
            let mut out = fs::File::create_new(&checkpoint)?;
            if let Err(err) = out.write_all(&json) {
                let _ = fs::remove_file(&checkpoint);
                return Err(err);
            }
            Ok(())
        })();
        if let Err(e) = result {
            let _ = fs::remove_file(path);
            return Err(format!("saving {}: {e}", path.display()));
        }
        Ok(())
    }

    pub fn repaint(&self, range: Range<usize>) -> Result<Edit<'_>> {
        if range.is_empty() || range.end > self.codes().len() {
            return Err("selection must be nonempty and inside the base audio".into());
        }
        Ok(Edit {
            base: self,
            range,
            matching: true,
            replaced: None,
            insertion: None,
        })
    }

    pub fn extend(&self, count: usize) -> Result<Edit<'_>> {
        let start = self.codes().len();
        if count == 0 || count > MAX_CODES - start {
            return Err("extension must be positive and total at most 600 seconds".into());
        }
        Ok(Edit {
            base: self,
            range: start..start + count,
            matching: true,
            replaced: None,
            insertion: None,
        })
    }
}

pub struct Edit<'a> {
    base: &'a Take,
    range: Range<usize>,
    matching: bool,
    insertion: Option<(usize, Section)>,
    replaced: Option<Range<usize>>,
}

impl Edit<'_> {
    /// Auto-match by default. Disable for a bit-exact splice with zero fade.
    pub fn match_loudness(mut self, enabled: bool) -> Self {
        self.matching = enabled;
        self
    }

    pub fn seconds(&self) -> f64 {
        (self.range.end + self.base.codes().len() - self.suffix_start()) as f64
            / MUSIC_TOKEN_RATE_HZ
    }

    /// Change the generated length, leaving the original suffix intact.
    /// Timed songs require an exact section selection.
    pub fn resize(mut self, count: usize) -> Result<Self> {
        if self.insertion.is_some() || self.range.start >= self.base.codes().len() {
            return Err("resize requires a repaint selection".into());
        }
        let old = self.replaced.clone().unwrap_or_else(|| self.range.clone());
        let outside = self.base.codes().len() - old.len();
        if count == 0 || count > MAX_CODES - outside || outside + count < 2 {
            return Err("resized selection must be positive and total 0.08..600 seconds".into());
        }
        if let Some(a) = self.base.arrangement()
            && !a.sections.is_empty()
            && !a.ranges()?.contains(&old)
        {
            return Err("select a complete section to change duration".into());
        }
        self.range.end = self.range.start + count;
        self.replaced = (count != old.len()).then_some(old);
        Ok(self)
    }

    fn suffix_start(&self) -> usize {
        if let Some(old) = &self.replaced {
            old.end
        } else if self.insertion.is_some() {
            self.range.start
        } else {
            self.range.end.min(self.base.codes().len())
        }
    }

    pub fn code_count(&self) -> usize {
        self.range.len()
    }
    pub(crate) fn left(&self) -> &[u64] {
        &self.base.codes()[..self.range.start]
    }
    pub(crate) fn assemble(&self, replacement: &[u64]) -> Vec<u64> {
        let original = self.base.codes();
        let mut out = self.left().to_vec();
        out.extend_from_slice(replacement);
        out.extend_from_slice(&original[self.suffix_start()..]);
        out
    }

    // Both channels use the same gain. All boundary work stays on the new side.
    fn blend(&self, pcm: &mut [i16], fade_frames: usize) -> Result<Option<Loudness>> {
        let original = self.base.pcm();
        let start = self.range.start * STRIDE;
        let end = self.range.end * STRIDE;
        pcm[..start].copy_from_slice(&original[..start]);
        let suffix = self.suffix_start() * STRIDE;
        pcm[end..].copy_from_slice(&original[suffix..]);
        let extending = start == original.len();
        let inserting = self.insertion.is_some();
        let report = if self.matching {
            let reference = if inserting && start == 0 {
                &original[..original.len().min(end).min(3 * 48000 * 2)]
            } else if extending || inserting {
                &original[..start]
            } else {
                &original[start..suffix]
            };
            Some(loudness::apply(
                reference,
                &mut pcm[start..end],
                extending || inserting,
            )?)
        } else {
            None
        };
        let fade = fade_frames.min((end - start) / 4);
        let delta = if start == original.len() {
            [0, 1].map(|ch| original[start - 2 + ch] as f64 - pcm[start + ch] as f64)
        } else {
            [0.; 2]
        };
        for i in 0..fade {
            let dry = 0.5 + 0.5 * (std::f64::consts::PI * i as f64 / fade as f64).cos();
            let mix = |a: i16, b: i16| (dry * a as f64 + (1. - dry) * b as f64).round() as i16;
            for (ch, offset) in delta.iter().enumerate() {
                if start > 0 {
                    let p = start + 2 * i + ch;
                    pcm[p] = if (extending && self.matching) || inserting || self.replaced.is_some()
                    {
                        mix(original[start - 2 + ch], pcm[p])
                    } else if extending {
                        (pcm[p] as f64 + dry * offset).round() as i16
                    } else {
                        mix(original[p], pcm[p])
                    };
                }
                if suffix < original.len() {
                    let p = end - 2 * (i + 1) + ch;
                    let anchor = if inserting || self.replaced.is_some() {
                        suffix + ch
                    } else {
                        p
                    };
                    pcm[p] = mix(original[anchor], pcm[p]);
                }
            }
        }
        Ok(report)
    }

    /// Replace the selected interval with an equal number of donor codes
    /// and PCM, applying the configured loudness and boundary fades.
    pub fn replace(&self, donor: &Take, from: usize, fade_frames: usize) -> Result<Take> {
        self.replace_cancellable(donor, from, fade_frames, &Cancellation::default())
    }

    pub fn replace_cancellable(
        &self,
        donor: &Take,
        from: usize,
        fade_frames: usize,
        cancel: &Cancellation,
    ) -> Result<Take> {
        if cancel.cancelled() {
            return Err("generation cancelled".into());
        }
        if self.replaced.is_some() {
            return Err("replacement requires an equal length selection".into());
        }
        if self.insertion.is_some() {
            return Err(
                "use insert with Creation to generate a new section or arrange to copy".into(),
            );
        }
        let end = from
            .checked_add(self.code_count())
            .ok_or("donor range overflow")?;
        let codes = donor.codes().get(from..end).ok_or("donor is too short")?;
        let mut info = self.base.info.clone();
        info.codes = self.assemble(codes);
        if let Some(a) = &mut info.arrangement
            && !a.sections.is_empty()
        {
            let source = if let Some(d) = donor.arrangement() {
                d.ranges()?
                    .iter()
                    .position(|r| *r == (from..end))
                    .map(|i| d.sections[i].clone())
            } else {
                None
            };
            if self.range.start == self.base.codes().len() {
                a.sections.push(source.unwrap_or_else(|| Section {
                    name: "Continuation".into(),
                    melody_abc: None,
                    melody_from: None,
                    seconds: self.code_count() as f64 / MUSIC_TOKEN_RATE_HZ,
                    style: None,
                    vocal: None,
                    lyrics: None,
                }));
            } else if let Some(section) = source
                && let Some(i) = a.ranges()?.iter().position(|r| r == &self.range)
            {
                a.sections[i] = section;
            }
            a.validate(Some(self.seconds()), false)?;
            info.condition.lyrics = a.lyrics().ok_or("missing sections")?;
        }
        info.condition.duration_seconds = self.seconds();
        let mut pcm = self.base.pcm.clone();
        pcm.resize(info.codes.len() * STRIDE, 0);
        pcm[self.range.start * STRIDE..self.range.end * STRIDE]
            .copy_from_slice(&donor.pcm[from * STRIDE..end * STRIDE]);
        info.loudness = cancel.enter(|| self.blend(&mut pcm, fade_frames))?;
        Ok(Take { info, pcm })
    }
}

/// Sampling settings shared by the command line and the HTTP service.
#[derive(Default, Clone, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Creation {
    pub vocal: Option<String>,
    pub section_melody_abc: Option<String>,
    pub arrangement: Option<Arrangement>,
    pub caption: Option<String>,
    pub lyrics: Option<String>,
    pub seed: Option<u64>,
    pub music_seed: Option<u64>,
    pub abc: bool,
    pub bpm: Option<String>,
    pub keyscale: Option<String>,
    pub timesignature: Option<String>,
    pub takes: Option<usize>,
    pub nfe: Option<usize>,
}

impl Creation {
    pub fn compose<'a>(
        self,
        edit: Option<Edit<'a>>,
        duration: Option<f64>,
        fade_frames: usize,
    ) -> Result<Composition<'a>> {
        let prior = edit.as_ref().map(|e| e.base);
        let cond = prior.map(Take::condition);
        let caption = self
            .caption
            .or_else(|| prior.map(|t| t.prompt().into()))
            .filter(|v| !v.trim().is_empty())
            .ok_or("supply a nonempty caption")?;
        let seed = self.seed.unwrap_or_else(|| prior.map_or(42, Take::seed));
        let first_music_seed = self
            .music_seed
            .unwrap_or_else(|| prior.map_or(seed, Take::music_seed).wrapping_add(1));
        let (arrangement, lyrics) = Arrangement::resolve(
            self.arrangement,
            edit.as_ref(),
            self.lyrics,
            self.abc,
            self.vocal,
            self.section_melody_abc,
        )?;
        let options = SongOptions {
            arrangement,
            caption,
            seed,
            duration,
            abc: self.abc,
            lyrics,
            bpm: self.bpm.or_else(|| cond.and_then(|c| c.bpm.clone())),
            keyscale: self
                .keyscale
                .or_else(|| cond.and_then(|c| c.keyscale.clone())),
            timesignature: self
                .timesignature
                .or_else(|| cond.and_then(|c| c.timesignature.clone())),
            greedy: false,
            dspark: false,
            temp_override: None,
            top_p_override: None,
        };
        Ok(Composition {
            options,
            edit,
            first_music_seed,
            fade_frames,
            takes: self.takes.unwrap_or(1),
            nfe: self.nfe.unwrap_or(16),
        })
    }
}

/// Progress for a generated edit. Music counts refer to the new selection,
/// audio counts to the entire rendered take, including retained material.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct EditProgress {
    pub take: usize,
    pub total_takes: usize,
    pub target_codes: usize,
    pub music_codes: usize,
    pub target_audio_frames: usize,
    pub audio_frames: usize,
}

pub struct Composition<'a> {
    pub options: SongOptions,
    pub edit: Option<Edit<'a>>,
    pub first_music_seed: u64,
    pub takes: usize,
    pub fade_frames: usize,
    pub nfe: usize,
}

impl Composition<'_> {
    /// Validate before a job enters the GPU queue.
    pub fn validate(&self) -> Result<()> {
        if let Some(a) = &self.options.arrangement {
            a.validate(
                self.edit
                    .as_ref()
                    .map(Edit::seconds)
                    .or(self.options.duration),
                self.options.abc,
            )?;
        }
        if self.nfe < 2 {
            return Err("AB3 requires at least two evaluations".into());
        }
        if self.takes == 0 {
            return Err("takes must be positive".into());
        }
        if self.takes > 1 && self.options.greedy {
            return Err("greedy sampling cannot vary by seed".into());
        }
        if self.options.dspark && self.edit.is_some() {
            return Err("DSpark is unsupported for fixed edits".into());
        }
        self.first_music_seed
            .checked_add((self.takes - 1) as u64)
            .ok_or("music seed overflow")?;
        if let Some(duration) = self
            .edit
            .as_ref()
            .map(Edit::seconds)
            .or(self.options.duration)
            && (!duration.is_finite() || !(0.08..=MAX_DURATION_SECONDS).contains(&duration))
        {
            return Err("duration must be 0.08..600 seconds".into());
        }
        Ok(())
    }

    pub fn validate_take(&self) -> Result<()> {
        self.validate()?;
        if self.edit.is_none()
            && self
                .options
                .arrangement
                .as_ref()
                .is_some_and(|a| !a.sections.is_empty())
        {
            return Err("timed sections require song mode".into());
        }
        Ok(())
    }

    /// Publish one complete take at a time. The caller may stop the batch
    /// between takes, or cancel the current one with the supplied handle.
    pub fn run(
        &self,
        session: &mut Session,
        cancel: &Cancellation,
        publish: impl FnMut(Take) -> Result<()>,
    ) -> Result<()> {
        self.run_with_progress(session, cancel, |_| {}, publish)
    }

    pub fn run_with_progress(
        &self,
        session: &mut Session,
        cancel: &Cancellation,
        progress: impl Fn(EditProgress) + Sync,
        publish: impl FnMut(Take) -> Result<()>,
    ) -> Result<()> {
        self.run_inner(session, cancel, None, progress, publish)
    }

    fn run_inner(
        &self,
        session: &mut Session,
        cancel: &Cancellation,
        recovery: Option<&Recovery>,
        progress: impl Fn(EditProgress) + Sync,
        mut publish: impl FnMut(Take) -> Result<()>,
    ) -> Result<()> {
        self.validate_take()?;
        let mut opts = self.options.clone();
        if let Some(edit) = &self.edit {
            opts.duration = Some(edit.seconds());
        }
        for index in 0..self.takes {
            let music_seed = self.first_music_seed + index as u64;
            let mut info = None;
            let mut pcm = Vec::new();
            let edit_progress = self.edit.as_ref().map(|edit| EditProgress {
                take: index + 1,
                total_takes: self.takes,
                target_codes: edit.code_count(),
                music_codes: 0,
                target_audio_frames: (edit.range.end + edit.base.codes().len()
                    - edit.suffix_start())
                    * FRAMES_PER_CODE,
                audio_frames: 0,
            });
            let edit_progress = edit_progress.or_else(|| {
                recovery.map(|r| EditProgress {
                    take: 1,
                    total_takes: 1,
                    target_codes: r.target_codes(),
                    music_codes: 0,
                    target_audio_frames: 0,
                    audio_frames: 0,
                })
            });
            let saved = recovery.map_or(0, Recovery::saved_codes);
            let produced = std::sync::atomic::AtomicUsize::new(saved);
            let music = |music_codes: usize| {
                produced.store(music_codes.max(saved), std::sync::atomic::Ordering::Relaxed);
                if let Some(p) = edit_progress {
                    progress(EditProgress {
                        music_codes: music_codes.max(saved),
                        ..p
                    });
                }
            };
            music(0);
            session.run_selection(
                &opts,
                false,
                self.nfe,
                Some(music_seed),
                Playback::Wav,
                cancel,
                match (&self.edit, recovery) {
                    (Some(edit), r) => crate::pipeline::Selection::Edit(edit, &music, r),
                    (None, Some(r)) => crate::pipeline::Selection::Generate(r, &music),
                    _ => crate::pipeline::Selection::Natural,
                },
                |tokens| {
                    info = Some(Checkpoint {
                        arrangement: opts.arrangement.clone(),
                        codes: tokens.codes.clone(),
                        condition: tokens.condition.clone(),
                        plan: tokens.plan.clone(),
                        abc: tokens.abc.clone(),
                        prompt: Some(opts.caption.clone()),
                        seed: opts.seed,
                        music_seed: Some(music_seed),
                        pcm_crc32: None,
                        loudness: None,
                    });
                    Ok(())
                },
                |samples| {
                    if samples.iter().any(|v| !v.is_finite()) {
                        return Err("non-finite take audio".into());
                    }
                    pcm.extend(
                        samples
                            .iter()
                            .map(|v| (v.clamp(-1., 1.) * 32767.).round() as i16),
                    );
                    if let Some(p) = edit_progress {
                        let count = if p.target_audio_frames == 0 {
                            produced.load(std::sync::atomic::Ordering::Relaxed)
                        } else {
                            p.target_codes
                        };
                        progress(EditProgress {
                            music_codes: count,
                            audio_frames: pcm.len() / 2,
                            ..p
                        });
                    }
                    Ok(())
                },
            )?;
            let mut info = info.ok_or("missing music checkpoint")?;
            if pcm.len() != info.codes.len() * STRIDE {
                return Err("unexpected PCM length".into());
            }
            if let Some(edit) = &self.edit {
                info.loudness = cancel.enter(|| edit.blend(&mut pcm, self.fade_frames))?;
            }
            if cancel.cancelled() {
                return Err("generation cancelled".into());
            }
            publish(Take { info, pcm })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod timeline_tests {
    use super::*;

    #[test]
    fn timeline_requires_one_valid_code_per_stereo_cell() {
        let condition = Condition {
            caption: "test".into(),
            lyrics: "rain".into(),
            duration_seconds: 30.,
            bpm: None,
            timesignature: None,
            keyscale: None,
            language: None,
        };
        let make = |codes, samples| {
            Take::from_timeline(codes, vec![1; samples], condition.clone(), 17)
        };
        assert!(make(vec![], 0).is_err());
        assert!(make(vec![32768], STRIDE).is_err());
        assert!(make(vec![1], STRIDE - 1).is_err());
        let take = make(vec![2, 1, 32767], STRIDE * 3).unwrap();
        assert_eq!(take.condition().duration_seconds, 0.12);
        assert_eq!(take.repaint(1..2).unwrap().code_count(), 1);
        assert!(take.repaint(2..4).is_err());
    }
}
