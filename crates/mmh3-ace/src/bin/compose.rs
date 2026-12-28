//! Non-destructive ACE composition. See `compose --help`.
#[path = "compose/project.rs"]
mod project;
use mmh3_ace::pipeline::{Cancellation, Session};
use mmh3_ace::studio::{
    Arrangement, Creation, ProjectBatch, Recovery, SongProgress, StructureOp, Take, code_index,
};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    str::FromStr,
};

const USAGE: &str = "\
compose project create --project NEW_DIR --name NAME
compose project backup --project DIR --out FILE.ace-backup [--revision N]
compose project verify-backup --backup FILE.ace-backup
compose project restore --backup FILE.ace-backup --project NEW_DIR
compose project show|undo|redo|checkout --project DIR [--version N]
compose project save --project DIR --base TAKE.wav --label NAME
compose project draft --project DIR --draft-file FILE.json --label NAME
compose project autosave --project DIR --draft-file FILE.json [--watch]
compose project recover --project DIR [--label NAME]
compose project discard --project DIR [--checkpoint ID]
compose project compare --project DIR --a N --b N [--start SEC] [--end SEC] --out FILE.wav
compose resume --project DIR --checkpoint ID [--models-root DIR] --out-dir NEW_DIR
compose project rename --project DIR --name NAME [--version N]
compose project export --project DIR [--version N] --out-dir NEW_DIR
compose render --project DIR --out-dir NEW_DIR [--recoverable]
Use --project DIR instead of --base on edits. Generation and edits accept
--project DIR [--label NAME] [--revision N] to save completed candidates.
compose generate --caption TEXT [--duration SECONDS] [--takes N] --out-dir NEW_DIR
compose song --caption TEXT --duration SECONDS [--takes N] [--recoverable] --out-dir NEW_DIR
compose resume --checkpoint TAKE.ace-resume [--models-root DIR] --out-dir NEW_DIR
compose arrange --base BASE.wav --operations-file OPS.json --out-dir NEW_DIR
compose insert --base BASE.wav --at N --section-file SECTION.json --out-dir NEW_DIR
compose reprise --base BASE.wav --section N --at N [--lyrics TEXT] --out-dir NEW_DIR
compose extend --base BASE.wav --seconds SECONDS --out-dir NEW_DIR
compose repaint --base BASE.wav --start SEC --end SEC --out-dir NEW_DIR
compose replace --base BASE.wav --start SEC --end SEC --donor TAKE.wav
                [--donor-start SEC] --out-dir NEW_DIR

Edit times are multiples of 0.04 s. End is exclusive. Every input requires
its .wav.session.json. Edits except arrange accept --fade-ms MS (20 by default).
Edit loudness is matched by default. Use --no-match-loudness to disable it.
Song fills the full duration on the 0.04 s grid. Generation commands
(song, generate, extend, repaint, insert and reprise) accept --takes N, --seed N, --music-seed N,
--caption TEXT, --lyrics TEXT or --lyrics-file PATH, --abc, --bpm N,
--keyscale KEY, --timesignature METER, --nfe N and --models-root DIR.
Use --style TEXT, --language CODE, --melody-file SCORE.abc or
--arrangement-file FILE.json. Timed sections require song mode.
Use --seconds SEC on repaint to resize the interval (whole section for timed takes).
For repaint or replace, --section N (1-based) can replace --start and --end.
Timed edits accept --vocal TEXT and --section-melody-file SCORE.abc.
Arrange applies move, copy and delete operations without inference.
ABC is off by default. Replace copies an existing excerpt without inference.";

type Result<T> = std::result::Result<T, String>;

struct Args(BTreeMap<String, String>);
impl Args {
    fn parse(mut iter: impl Iterator<Item = String>) -> Result<Self> {
        let mut args = BTreeMap::new();
        while let Some(key) = iter.next() {
            if !key.starts_with("--") {
                return Err(format!("expected option, got {key}"));
            }
            let val = if matches!(
                key.as_str(),
                "--watch" | "--abc" | "--recoverable" | "--no-match-loudness"
            ) {
                String::new()
            } else {
                iter.next()
                    .filter(|v| !v.starts_with("--"))
                    .ok_or_else(|| format!("missing value for {key}"))?
            };
            if args.insert(key.clone(), val).is_some() {
                return Err(format!("duplicate {key}"));
            }
        }
        Ok(Self(args))
    }
    fn take(&mut self, key: &str) -> Option<String> {
        self.0.remove(key)
    }
    fn required(&mut self, key: &str) -> Result<String> {
        self.take(key).ok_or_else(|| format!("{key} is required"))
    }
    fn number<T: FromStr>(&mut self, key: &str) -> Result<Option<T>> {
        self.take(key)
            .map(|s| s.parse().map_err(|_| format!("invalid {key}")))
            .transpose()
    }
    fn time(&mut self, key: &str) -> Result<usize> {
        code_index(
            self.number(key)?
                .ok_or_else(|| format!("{key} is required"))?,
        )
        .map_err(|e| format!("{key}: {e}"))
    }
    fn finish(&self) -> Result<()> {
        if let Some(key) = self.0.keys().next() {
            return Err(format!("unexpected option {key}"));
        }
        Ok(())
    }
}

fn publish(
    directory: &Path,
    number: usize,
    take: Take,
    batch: &mut Option<ProjectBatch>,
) -> Result<()> {
    let name = format!("take-{number:03}.wav");
    let path = directory.join(name);
    take.save(&path)?;
    project::record(
        batch,
        &path,
        serde_json::json!({"take":number,"wav":path,"seed":take.seed(),
        "music_seed":take.music_seed(),"duration":take.seconds(),"loudness":take.loudness()}),
    )
}

fn read_json<T: serde::de::DeserializeOwned>(file: String) -> Result<T> {
    serde_json::from_slice(&fs::read(&file).map_err(|e| format!("{file}: {e}"))?)
        .map_err(|e| format!("{file}: {e}"))
}

fn report(number: usize, codes: usize, event: SongProgress) {
    match event {
        SongProgress::MusicCodes(n) if n == 1 || n % 25 == 0 || n == codes => {
            eprintln!("take {number} music {n}/{codes}")
        }
        SongProgress::Audio(preview) => eprintln!(
            "take {number} audio {:.2}s",
            preview.frames() as f64 / 48000.
        ),
        _ => {}
    }
}

fn report_edit(p: mmh3_ace::studio::EditProgress) {
    if p.target_audio_frames == 0 {
        // Free-length generation has a code cap but no fixed audio length.
        if p.audio_frames > 0 {
            eprintln!("take {} audio frames {}", p.take, p.audio_frames);
        } else {
            report(
                p.take,
                p.target_codes,
                SongProgress::MusicCodes(p.music_codes),
            );
        }
    } else if p.audio_frames == 0 {
        eprintln!(
            "take {} edit music {}/{}",
            p.take, p.music_codes, p.target_codes
        );
    } else {
        eprintln!(
            "take {} audio frames {}/{}",
            p.take, p.audio_frames, p.target_audio_frames
        );
    }
}

fn run() -> Result<()> {
    let mut iter = std::env::args().skip(1);
    let command = iter.next().unwrap_or_default();
    match command.as_str() {
        "-h" | "--help" | "" => {
            println!("{USAGE}");
            return Ok(());
        }
        "project" => return project::run(iter),
        "render" | "generate" | "song" | "extend" | "repaint" | "replace" | "arrange"
        | "insert" | "reprise" | "resume" => {}
        _ => return Err(format!("unknown command {command}\n{USAGE}")),
    }
    let mut args = Args::parse(iter)?;
    let out = PathBuf::from(args.required("--out-dir")?);
    if out.try_exists().map_err(|e| e.to_string())? {
        return Err(format!(
            "output directory already exists: {}",
            out.display()
        ));
    }
    if let Some(parent) = out.parent()
        && !parent.as_os_str().is_empty()
        && !parent.is_dir()
    {
        return Err(format!(
            "missing output parent directory: {}",
            parent.display()
        ));
    }
    let create = || {
        fs::create_dir(&out)
            .map_err(|e| format!("cannot create new directory {}: {e}", out.display()))
    };
    let project = args
        .0
        .contains_key("--project")
        .then(|| project::open(&mut args))
        .transpose()?;
    let draft = if command == "render" {
        Some(
            project
                .as_ref()
                .ok_or("render requires --project")?
                .draft(None)?
                .clone(),
        )
    } else {
        None
    };
    let base = if matches!(command.as_str(), "generate" | "song" | "resume" | "render") {
        None
    } else if let Some(p) = &project {
        Some(p.load(None)?)
    } else {
        Some(Take::load(Path::new(&args.required("--base")?))?)
    };
    let mut batch = project
        .map(|p| p.batch(&command, args.take("--label").as_deref()))
        .transpose()?;
    let recoverable =
        matches!(command.as_str(), "song" | "render") && args.take("--recoverable").is_some();
    if command == "resume" {
        let id = args.required("--checkpoint")?;
        let checkpoint = match &batch {
            Some(b) if id.starts_with("song-") && !id.contains('.') => b.recovery(&id)?,
            _ => {
                let r = Recovery::open(Path::new(&id))?;
                if r.checkpoint_id().is_some() {
                    return Err("resume with --project and its checkpoint ID".into());
                }
                r
            }
        };
        let root = PathBuf::from(
            args.take("--models-root")
                .unwrap_or_else(|| "ace-music/models".into()),
        );
        args.finish()?;
        create()?;
        if checkpoint.checkpoint_id().is_some() {
            return project::run_pending(batch.unwrap(), checkpoint, &root, &out);
        }
        let path = out.join("take-001.wav");
        let total = checkpoint.target_codes();
        let restored = checkpoint.saved_codes();
        let seed = checkpoint.seed();
        let music_seed = checkpoint.music_seed();
        eprintln!("resuming {restored}/{total} music codes");
        let recovery_source = checkpoint.recovery_source();
        let from_backup = checkpoint.from_backup();
        let render = checkpoint.run_report(
            &mut Session::new(&root, false),
            &Cancellation::default(),
            &path,
            |event| report(1, total, event),
        )?;
        return project::record(
            &mut batch,
            &path,
            serde_json::json!({"take":1,"wav":path,"duration":total as f64/25.,"seed":seed,"music_seed":music_seed,"restored_codes":restored,
                "from_backup":from_backup,"recovery_source":recovery_source,"restored_dit_evaluations":render.dit_evaluations,
                "restored_latent_frames":render.latent_frames,"restored_audio_frames":render.audio_frames}),
        );
    }
    if command == "arrange" {
        let ops: Vec<StructureOp> = read_json(args.required("--operations-file")?)?;
        args.finish()?;
        let take = base.unwrap().arrange(&ops, &Cancellation::default())?;
        create()?;
        return publish(&out, 1, take, &mut batch);
    }
    let fade_frames = if base.is_some() {
        let ms: usize = args.number("--fade-ms")?.unwrap_or(20);
        ms.checked_mul(48).ok_or("fade too long")?
    } else {
        0
    };
    let edit = match &base {
        None => None,
        Some(t) if command == "insert" => Some(t.insert(
            args.number("--at")?.ok_or("--at is required")?,
            read_json(args.required("--section-file")?)?,
        )?),
        Some(t) if command == "reprise" => Some(t.reprise(
            args.number("--section")?.ok_or("--section is required")?,
            args.number("--at")?.ok_or("--at is required")?,
        )?),
        Some(t) if command == "extend" => Some(t.extend(args.time("--seconds")?)?),
        Some(t) => {
            let range = match args.number("--section")? {
                Some(n) => t.section_range(n)?,
                None => args.time("--start")?..args.time("--end")?,
            };
            let edit = t.repaint(range)?;
            Some(
                if command == "repaint" && args.0.contains_key("--seconds") {
                    edit.resize(args.time("--seconds")?)?
                } else {
                    edit
                },
            )
        }
    }
    .map(|e| e.match_loudness(args.take("--no-match-loudness").is_none()));
    if command == "replace" {
        let from = code_index(args.number("--donor-start")?.unwrap_or(0.0))?;
        let donor = Take::load(Path::new(&args.required("--donor")?))?;
        args.finish()?;
        let take = edit.unwrap().replace(&donor, from, fade_frames)?;
        create()?;
        return publish(&out, 1, take, &mut batch);
    }

    let job = if let Some(draft) = draft {
        draft.composition()?
    } else {
        let lyrics = match (args.take("--lyrics-file"), args.take("--lyrics")) {
            (Some(_), Some(_)) => return Err("choose --lyrics or --lyrics-file".into()),
            (Some(f), _) => Some(fs::read_to_string(&f).map_err(|e| format!("{f}: {e}"))?),
            (_, text) => text,
        };
        let duration = if base.is_none() {
            args.number("--duration")?
        } else {
            None
        };
        let mut arrangement: Arrangement = match args.take("--arrangement-file") {
            Some(f) => read_json(f)?,
            None => Arrangement::default(),
        };
        for (flag, field) in [
            ("--language", &mut arrangement.language),
            ("--style", &mut arrangement.style),
            ("--melody-file", &mut arrangement.melody_abc),
        ] {
            if let Some(value) = args.take(flag) {
                if field.is_some() {
                    return Err(format!("{flag} already supplied in arrangement"));
                }
                *field = Some(if flag == "--melody-file" {
                    fs::read_to_string(&value).map_err(|e| format!("{value}: {e}"))?
                } else {
                    value
                });
            }
        }
        let settings = Creation {
            vocal: args.take("--vocal"),
            section_melody_abc: args
                .take("--section-melody-file")
                .map(|f| fs::read_to_string(&f).map_err(|e| format!("{f}: {e}")))
                .transpose()?,
            arrangement: (arrangement != Arrangement::default()).then_some(arrangement),
            caption: args.take("--caption"),
            lyrics,
            seed: args.number("--seed")?,
            music_seed: args.number("--music-seed")?,
            abc: args.take("--abc").is_some(),
            bpm: args.take("--bpm"),
            keyscale: args.take("--keyscale"),
            timesignature: args.take("--timesignature"),
            takes: args.number("--takes")?,
            nfe: args.number("--nfe")?,
        };
        settings.compose(edit, duration, fade_frames)?
    };
    let root = PathBuf::from(
        args.take("--models-root")
            .unwrap_or_else(|| "ace-music/models".into()),
    );
    args.finish()?;
    if let Some(batch) = batch.take() {
        let checkpoint = batch.start_job(&job)?;
        create()?;
        return project::run_pending(batch, checkpoint, &root, &out);
    }
    let mut session = Session::new(&root, job.takes > 1);
    if matches!(command.as_str(), "song" | "render") {
        let codes = job.song_codes()?;
        create()?;
        let cancel = Cancellation::default();
        for index in 0..job.takes {
            let number = index + 1;
            let path = out.join(format!("take-{number:03}.wav"));
            let progress = |event| report(number, codes, event);
            if recoverable {
                let file = path.with_extension("ace-resume");
                let checkpoint = Recovery::create(&job, index, &file)?;
                eprintln!("recovery {}", file.display());
                checkpoint.run(&mut session, &cancel, &path, progress)?;
            } else {
                job.write_song(&mut session, &cancel, index, &path, progress)?;
            }
            project::record(
                &mut batch,
                &path,
                serde_json::json!({"take":number,"wav":path,"duration":codes as f64/25.,"seed":job.options.seed,"music_seed":job.first_music_seed+index as u64}),
            )?;
        }
        return Ok(());
    }
    let mut index = 0;
    job.run_with_progress(
        &mut session,
        &Cancellation::default(),
        report_edit,
        |take| {
            if index == 0 {
                create()?;
            }
            index += 1;
            publish(&out, index, take, &mut batch)
        },
    )
}

fn main() {
    if let Err(error) = run() {
        eprintln!("compose: {error}");
        std::process::exit(1);
    }
}
