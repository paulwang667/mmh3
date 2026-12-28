//! Non-destructive ACE composition. See `compose --help`.
use mmh3_ace::pipeline::{Cancellation, Session};
use mmh3_ace::studio::{Arrangement, Creation, SongProgress, Take, code_index};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    str::FromStr,
};

const USAGE: &str = "\
compose generate --caption TEXT [--duration SECONDS] [--takes N] --out-dir NEW_DIR
compose song --caption TEXT --duration SECONDS [--takes N] --out-dir NEW_DIR
compose extend --base BASE.wav --seconds SECONDS --out-dir NEW_DIR
compose repaint --base BASE.wav --start SEC --end SEC --out-dir NEW_DIR
compose replace --base BASE.wav --start SEC --end SEC --donor TAKE.wav
                [--donor-start SEC] --out-dir NEW_DIR

Edit times are multiples of 0.04 s. End is exclusive. Every input requires
its .wav.session.json. Edits accept --fade-ms MS (20 by default).
Edit loudness is matched by default. Use --no-match-loudness to disable it.
Song fills the full duration on the 0.04 s grid. Generate, song, extend and repaint accept --takes N, --seed N, --music-seed N,
--caption TEXT, --lyrics TEXT or --lyrics-file PATH, --abc, --bpm N,
--keyscale KEY, --timesignature METER, --nfe N and --models-root DIR.
Use --style TEXT, --language CODE, --melody-file SCORE.abc or
--arrangement-file FILE.json. Timed sections require song mode.
For repaint or replace, --section N (1-based) can replace --start and --end.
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
            let val = if matches!(key.as_str(), "--abc" | "--no-match-loudness") {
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

fn publish(directory: &Path, number: usize, take: Take) -> Result<()> {
    let name = format!("take-{number:03}.wav");
    let path = directory.join(name);
    take.save(&path)?;
    println!(
        "{}",
        serde_json::json!({"take":number,"wav":path,"seed":take.seed(),
        "music_seed":take.music_seed(),"duration":take.seconds(),"loudness":take.loudness()})
    );
    Ok(())
}

fn run() -> Result<()> {
    let mut iter = std::env::args().skip(1);
    let command = iter.next().unwrap_or_default();
    match command.as_str() {
        "-h" | "--help" | "" => {
            println!("{USAGE}");
            return Ok(());
        }
        "generate" | "song" | "extend" | "repaint" | "replace" => {}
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
    let base = if matches!(command.as_str(), "generate" | "song") {
        None
    } else {
        Some(Take::load(Path::new(&args.required("--base")?))?)
    };
    let fade_frames = if base.is_some() {
        let ms: usize = args.number("--fade-ms")?.unwrap_or(20);
        ms.checked_mul(48).ok_or("fade too long")?
    } else {
        0
    };
    let edit = match &base {
        None => None,
        Some(t) if command == "extend" => Some(t.extend(args.time("--seconds")?)?),
        Some(t) => {
            let range = match args.number("--section")? {
                Some(n) => t.section_range(n)?,
                None => args.time("--start")?..args.time("--end")?,
            };
            Some(t.repaint(range)?)
        }
    }
    .map(|e| e.match_loudness(args.take("--no-match-loudness").is_none()));
    if command == "replace" {
        let from = code_index(args.number("--donor-start")?.unwrap_or(0.0))?;
        let donor = Take::load(Path::new(&args.required("--donor")?))?;
        args.finish()?;
        let take = edit.unwrap().replace(&donor, from, fade_frames)?;
        create()?;
        return publish(&out, 1, take);
    }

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
        Some(f) => serde_json::from_slice(&fs::read(&f).map_err(|e| format!("{f}: {e}"))?)
            .map_err(|e| format!("{f}: {e}"))?,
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
    let root = PathBuf::from(
        args.take("--models-root")
            .unwrap_or_else(|| "ace-music/models".into()),
    );
    let job = settings.compose(edit, duration, fade_frames)?;
    args.finish()?;
    let mut session = Session::new(&root, job.takes > 1);
    if command == "song" {
        let codes = job.song_codes()?;
        create()?;
        let cancel = Cancellation::default();
        for index in 0..job.takes {
            let number = index + 1;
            let path = out.join(format!("take-{number:03}.wav"));
            job.write_song(&mut session, &cancel, index, &path, |event| match event {
                SongProgress::MusicCodes(n) if n % 250 == 0 || n == codes => {
                    eprintln!("take {number} music {n}/{codes}")
                }
                SongProgress::Audio(preview) => {
                    eprintln!(
                        "take {number} audio {:.2}s",
                        preview.frames() as f64 / 48000.
                    )
                }
                _ => {}
            })?;
            println!(
                "{}",
                serde_json::json!({"take":number,"wav":path,"duration":codes as f64/25.,"seed":job.options.seed,"music_seed":job.first_music_seed+index as u64})
            );
        }
        return Ok(());
    }
    let mut index = 0;
    job.run(&mut session, &Cancellation::default(), |take| {
        if index == 0 {
            create()?;
        }
        index += 1;
        publish(&out, index, take)
    })
}

fn main() {
    if let Err(error) = run() {
        eprintln!("compose: {error}");
        std::process::exit(1);
    }
}
