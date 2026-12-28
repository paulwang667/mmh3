//! Local take store and asynchronous composition jobs. Only the model
//! stages use the same exclusive session as chat completions.
#[path = "projects.rs"]
mod projects;
use super::{State, make_id, write_http};
use mmh3_ace::{
    pipeline::Cancellation,
    studio::{
        Composition, Creation, Edit, Loudness, Project, ProjectBatch, Recovery, Section,
        SongPreview, SongProgress, StructureOp, Take, code_index,
    },
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::VecDeque,
    fs,
    io::{self, Write},
    net::TcpStream,
    path::PathBuf,
    sync::{Arc, Mutex},
};

fn file_header(stream: &mut TcpStream, mime: &str, bytes: u64) -> io::Result<()> {
    write!(
        stream,
        "HTTP/1.1 200 OK\r\nContent-Type: {mime}\r\nContent-Length: {bytes}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n"
    )
}

type Failure = (u32, String);
type Result<T> = std::result::Result<T, Failure>;
fn invalid(message: String) -> Failure {
    (400, message)
}
fn missing() -> Failure {
    (404, "take not found".into())
}
fn internal(_: std::io::Error) -> Failure {
    (500, "studio storage error".into())
}

#[derive(Deserialize)]
#[serde(tag = "action", rename_all = "lowercase", deny_unknown_fields)]
enum Request {
    Arrange {
        base: String,
        operations: Vec<StructureOp>,
    },
    Insert {
        base: String,
        at: usize,
        section: Section,
        fade_ms: Option<usize>,
        match_loudness: Option<bool>,
        #[serde(default)]
        options: Creation,
    },
    Reprise {
        base: String,
        at: usize,
        section: usize,
        fade_ms: Option<usize>,
        match_loudness: Option<bool>,
        #[serde(default)]
        options: Creation,
    },
    Resume {
        checkpoint: String,
    },
    Song {
        #[serde(default)]
        recoverable: bool,
        duration: f64,
        options: Creation,
    },
    Generate {
        duration: Option<f64>,
        options: Creation,
    },
    Extend {
        base: String,
        seconds: f64,
        fade_ms: Option<usize>,
        match_loudness: Option<bool>,
        #[serde(default)]
        options: Creation,
    },
    Repaint {
        seconds: Option<f64>,
        base: String,
        start: Option<f64>,
        end: Option<f64>,
        section: Option<usize>,
        fade_ms: Option<usize>,
        match_loudness: Option<bool>,
        #[serde(default)]
        options: Creation,
    },
    Replace {
        base: String,
        start: Option<f64>,
        end: Option<f64>,
        section: Option<usize>,
        donor: String,
        #[serde(default)]
        donor_start: f64,
        fade_ms: Option<usize>,
        match_loudness: Option<bool>,
    },
}

enum Selection {
    Insert(usize, Section),
    Reprise(usize, usize),
    Append(usize),
    Interval(std::ops::Range<usize>),
    Section(usize),
}

impl Selection {
    fn parse(start: Option<f64>, end: Option<f64>, section: Option<usize>) -> Result<Self> {
        match (start, end, section) {
            (Some(s), Some(e), None) => Ok(Self::Interval(
                code_index(s).map_err(invalid)?..code_index(e).map_err(invalid)?,
            )),
            (None, None, Some(n)) => Ok(Self::Section(n)),
            _ => Err(invalid(
                "specify either start and end or a section number".into(),
            )),
        }
    }
}

struct Work {
    resume: Option<(String, Recovery)>,
    recoverable: bool,
    resize: Option<usize>,
    structure: Option<(Take, Vec<StructureOp>)>,
    song_codes: Option<usize>,
    options: Creation,
    duration: Option<f64>,
    source: Option<(Take, Selection)>,
    donor: Option<(Take, usize)>,
    fade: usize,
    matching: bool,
}

impl Work {
    fn prepare(studio: &Studio, req: Request, project: Option<&Project>) -> Result<Self> {
        let load_base = |id: &str| match project {
            Some(p) => p.load(None).map_err(invalid),
            None => studio.load(id),
        };
        let pos = |time| code_index(time).map_err(invalid);
        let mut work = Self {
            resume: None,
            recoverable: false,
            resize: None,
            structure: None,
            song_codes: None,
            options: Creation::default(),
            duration: None,
            source: None,
            donor: None,
            fade: 0,
            matching: true,
        };
        let (base, selection, fade, matching) = match req {
            Request::Arrange { base, operations } => {
                let take = load_base(&base)?;
                take.validate_structure(&operations).map_err(invalid)?;
                work.structure = Some((take, operations));
                return Ok(work);
            }
            Request::Insert {
                base,
                at,
                section,
                fade_ms,
                match_loudness,
                options,
            } => {
                work.options = options;
                (
                    base,
                    Selection::Insert(at, section),
                    fade_ms,
                    match_loudness,
                )
            }
            Request::Reprise {
                base,
                at,
                section,
                fade_ms,
                match_loudness,
                options,
            } => {
                work.options = options;
                (
                    base,
                    Selection::Reprise(section, at),
                    fade_ms,
                    match_loudness,
                )
            }
            Request::Resume { checkpoint } => {
                let recovery = match project {
                    Some(p) if checkpoint.starts_with("song-") => {
                        p.recovery(&checkpoint).map_err(projects::error)?
                    }
                    _ => studio.recovery(&checkpoint)?,
                };
                work.song_codes = Some(recovery.target_codes());
                work.resume = Some((checkpoint, recovery));
                return Ok(work);
            }
            Request::Song {
                duration,
                options,
                recoverable,
            } => {
                work.recoverable = recoverable;
                work.options = options;
                work.duration = Some(duration);
                work.song_codes = Some(work.composition()?.song_codes().map_err(invalid)?);
                return Ok(work);
            }
            Request::Generate { duration, options } => {
                work.options = options;
                work.duration = duration;
                work.composition()?.validate_take().map_err(invalid)?;
                return Ok(work);
            }
            Request::Extend {
                base,
                seconds,
                options,
                fade_ms,
                match_loudness,
            } => {
                work.options = options;
                (
                    base,
                    Selection::Append(pos(seconds)?),
                    fade_ms,
                    match_loudness,
                )
            }
            Request::Repaint {
                seconds,
                base,
                start,
                end,
                section,
                options,
                fade_ms,
                match_loudness,
            } => {
                work.resize = seconds.map(pos).transpose()?;
                work.options = options;
                (
                    base,
                    Selection::parse(start, end, section)?,
                    fade_ms,
                    match_loudness,
                )
            }
            Request::Replace {
                base,
                start,
                end,
                section,
                donor,
                donor_start,
                fade_ms,
                match_loudness,
            } => {
                let selection = Selection::parse(start, end, section)?;
                let from = pos(donor_start)?;
                let take = studio.load(&donor)?;
                work.donor = Some((take, from));
                (base, selection, fade_ms, match_loudness)
            }
        };
        work.source = Some((load_base(&base)?, selection));
        work.fade = fade
            .unwrap_or(20)
            .checked_mul(48)
            .ok_or_else(|| invalid("fade too long".into()))?;
        work.matching = matching.unwrap_or(true);
        if let Some((donor, from)) = &work.donor {
            let edit = work.edit()?.ok_or_else(|| invalid("missing base".into()))?;
            if from + edit.code_count() > donor.codes().len() {
                return Err(invalid("donor is too short".into()));
            }
        } else {
            work.composition()?;
        }
        Ok(work)
    }

    fn edit(&self) -> Result<Option<Edit<'_>>> {
        let Some((base, selection)) = &self.source else {
            return Ok(None);
        };
        let edit = match selection {
            Selection::Insert(at, section) => base.insert(*at, section.clone()),
            Selection::Reprise(section, at) => base.reprise(*section, *at),
            Selection::Append(count) => base.extend(*count),
            Selection::Interval(range) => base.repaint(range.clone()),
            Selection::Section(n) => base.section_range(*n).and_then(|r| base.repaint(r)),
        }
        .map_err(invalid)?;
        let edit = if let Some(count) = self.resize {
            edit.resize(count).map_err(invalid)?
        } else {
            edit
        };
        Ok(Some(edit.match_loudness(self.matching)))
    }

    fn composition(&self) -> Result<Composition<'_>> {
        let job = self
            .options
            .clone()
            .compose(self.edit()?, self.duration, self.fade)
            .map_err(invalid)?;
        job.validate().map_err(invalid)?;
        if job.takes > 16 || job.nfe > 128 {
            return Err(invalid(
                "HTTP limits are 16 takes and 128 evaluations".into(),
            ));
        }
        Ok(job)
    }

    fn run(
        &mut self,
        state: &State,
        job: &Shared,
        mut batch: Option<ProjectBatch>,
    ) -> std::result::Result<(), String> {
        let store = state.studio.as_ref().unwrap();
        // Retain the standalone take even on a stale project revision.
        let record =
            |batch: &mut Option<ProjectBatch>, id: &str| -> std::result::Result<(), String> {
                if let Some(batch) = batch {
                    let take = store.load(id).map_err(|e| e.1)?;
                    let version = batch.record(&take)?;
                    job.lock().unwrap().takes.last_mut().unwrap()["version"] = json!(version);
                }
                Ok(())
            };
        let cancel = job.lock().unwrap().cancel.clone();
        let mut publish = |take: Take| {
            if cancel.cancelled() {
                return Err("cancelled".to_owned());
            }
            let id = make_id("take");
            let _writing = store.writing.lock().unwrap();
            if cancel.cancelled() {
                return Err("cancelled".to_owned());
            }
            take.save(&store.dir.join(format!("{id}.wav")))
                .map_err(|_| "cannot save take".to_owned())?;
            job.lock().unwrap().published(
                &id,
                take.seconds(),
                take.seed(),
                take.music_seed(),
                take.loudness(),
            );
            drop(_writing);
            record(&mut batch, &id)
        };
        if let Some((base, operations)) = &self.structure {
            job.lock().unwrap().status = Status::Running;
            return publish(base.arrange(operations, &cancel)?);
        }
        if let Some((donor, from)) = &self.donor {
            job.lock().unwrap().status = Status::Running;
            if cancel.cancelled() {
                return Err("cancelled".into());
            }
            let edit = self.edit().map_err(|e| e.1)?.unwrap();
            return publish(edit.replace_cancellable(donor, *from, self.fade, &cancel)?);
        }
        let mut session = state.acquire(&cancel)?;
        job.lock().unwrap().status = Status::Running;
        let progress = |event| {
            if let Some(p) = &mut job.lock().unwrap().progress {
                p.record(event);
            }
        };
        if let Some((_, mut checkpoint)) = self.resume.take() {
            if checkpoint.checkpoint_id().is_some() {
                let batch = batch.as_mut().ok_or("missing project")?;
                let total = checkpoint.total_takes();
                loop {
                    if cancel.cancelled() {
                        return Err("generation cancelled".into());
                    }
                    let number = checkpoint.candidate();
                    let restored = checkpoint.saved_codes();
                    let mut p = Progress::new(number, total, checkpoint.target_codes());
                    p.music_codes = restored;
                    job.lock().unwrap().progress = Some(p);
                    let id = make_id("take");
                    let path = store.dir.join(format!("{id}.wav"));
                    let take = batch.render_candidate(
                        &checkpoint,
                        &mut session,
                        &cancel,
                        &path,
                        progress,
                        |p| {
                            let mut j = job.lock().unwrap();
                            if let Some(current) = &mut j.progress {
                                current.music_codes = current.music_codes.max(p.music_codes);
                                current.audio_frames = current.audio_frames.max(p.audio_frames);
                                current.target_audio_frames =
                                    (p.target_audio_frames > 0).then_some(p.target_audio_frames);
                            }
                        },
                    )?;
                    {
                        let mut j = job.lock().unwrap();
                        j.published(
                            &id,
                            take.seconds(),
                            take.seed(),
                            take.music_seed(),
                            take.loudness(),
                        );
                        let item = j.takes.last_mut().unwrap();
                        item["take"] = json!(number);
                        item["restored_codes"] = json!(restored);
                        item["from_backup"] = json!(checkpoint.from_backup());
                        item["recovery_source"] = json!(checkpoint.recovery_source());
                        let render = checkpoint.restored_audio();
                        item["restored_dit_evaluations"] = json!(render.dit_evaluations);
                        item["restored_latent_frames"] = json!(render.latent_frames);
                        item["restored_audio_frames"] = json!(render.audio_frames);
                    }
                    let (version, next) = batch.record_candidate(&take, checkpoint)?;
                    let mut j = job.lock().unwrap();
                    j.takes.last_mut().unwrap()["version"] = json!(version);
                    match next {
                        Some(r) => checkpoint = r,
                        None => {
                            j.checkpoint = None;
                            return Ok(());
                        }
                    }
                }
            }
            let id = make_id("take");
            let seed = checkpoint.seed();
            let music_seed = checkpoint.music_seed();
            let duration = checkpoint.target_codes() as f64 / 25.;
            let path = store.dir.join(format!("{id}.wav"));
            let restored = checkpoint.saved_codes();
            let recovery_source = checkpoint.recovery_source();
            let from_backup = checkpoint.from_backup();
            let render = checkpoint.run_report(&mut session, &cancel, &path, progress)?;
            {
                let mut j = job.lock().unwrap();
                j.published(&id, duration, seed, music_seed, None);
                let item = j.takes.last_mut().unwrap();
                item["restored_codes"] = json!(restored);
                item["from_backup"] = json!(from_backup);
                item["recovery_source"] = json!(recovery_source);
                item["restored_dit_evaluations"] = json!(render.dit_evaluations);
                item["restored_latent_frames"] = json!(render.latent_frames);
                item["restored_audio_frames"] = json!(render.audio_frames);
            }
            record(&mut batch, &id)?;
            job.lock().unwrap().checkpoint = None;
            return Ok(());
        }
        let composition = self.composition().map_err(|e| e.1)?;
        let Some(codes) = self.song_codes else {
            return composition.run_with_progress(
                &mut session,
                &cancel,
                |p| {
                    job.lock().unwrap().progress = Some(Progress {
                        take: p.take,
                        total_takes: p.total_takes,
                        target_codes: p.target_codes,
                        music_codes: p.music_codes,
                        audio_frames: p.audio_frames,
                        target_audio_frames: Some(p.target_audio_frames),
                        preview: None,
                    });
                },
                publish,
            );
        };
        for index in 0..composition.takes {
            let id = make_id("take");
            let path = store.dir.join(format!("{id}.wav"));
            job.lock().unwrap().progress = Some(Progress::new(index + 1, composition.takes, codes));
            if self.recoverable {
                let file = store.dir.join(format!("{id}.ace-resume"));
                let checkpoint = Recovery::create(&composition, index, &file)?;
                job.lock().unwrap().checkpoint = Some(id.clone());
                checkpoint.run(&mut session, &cancel, &path, progress)?;
            } else {
                composition.write_song(&mut session, &cancel, index, &path, progress)?;
            }
            job.lock().unwrap().published(
                &id,
                codes as f64 / 25.,
                composition.options.seed,
                composition.first_music_seed + index as u64,
                None,
            );
            record(&mut batch, &id)?;
            job.lock().unwrap().checkpoint = None;
        }
        Ok(())
    }
}

#[derive(Serialize, Clone, Copy, PartialEq)]
#[serde(rename_all = "lowercase")]
enum Status {
    Queued,
    Running,
    Completed,
    Cancelled,
    Failed,
}
#[derive(Serialize)]
struct Progress {
    take: usize,
    total_takes: usize,
    target_codes: usize,
    music_codes: usize,
    audio_frames: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    target_audio_frames: Option<usize>,
    #[serde(skip)]
    preview: Option<SongPreview>,
}

impl Progress {
    fn new(take: usize, total_takes: usize, target_codes: usize) -> Self {
        Self {
            take,
            total_takes,
            target_codes,
            music_codes: 0,
            audio_frames: 0,
            target_audio_frames: None,
            preview: None,
        }
    }
    fn record(&mut self, event: SongProgress) {
        match event {
            SongProgress::MusicCodes(n) => self.music_codes = self.music_codes.max(n),
            SongProgress::Audio(prefix) => {
                self.audio_frames = prefix.frames();
                self.preview = Some(prefix);
            }
        }
    }
}

#[derive(Serialize)]
struct Job {
    #[serde(skip_serializing_if = "Option::is_none")]
    checkpoint: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    progress: Option<Progress>,
    id: String,
    status: Status,
    takes: Vec<Value>,
    error: Option<String>,
    #[serde(skip)]
    cancel: Cancellation,
}
impl Job {
    fn published(
        &mut self,
        id: &str,
        duration: f64,
        seed: u64,
        music_seed: u64,
        loudness: Option<Loudness>,
    ) {
        self.takes.push(
            json!({"id":id,"duration":duration,"seed":seed,"music_seed":music_seed,
            "loudness":loudness,"wav":format!("/v1/takes/{id}.wav"),
            "session":format!("/v1/takes/{id}.wav.session.json")}),
        );
    }
    fn active(&self) -> bool {
        matches!(self.status, Status::Queued | Status::Running)
    }
}
type Shared = Arc<Mutex<Job>>;

pub(super) struct Studio {
    dir: PathBuf,
    preparing: Mutex<()>,
    writing: Mutex<()>,
    jobs: Mutex<VecDeque<Shared>>,
}

impl Studio {
    pub(super) fn open(dir: PathBuf) -> std::io::Result<Self> {
        fs::create_dir_all(&dir)?;
        Ok(Self {
            dir,
            preparing: Mutex::new(()),
            writing: Mutex::new(()),
            jobs: Mutex::new(VecDeque::new()),
        })
    }

    fn valid_id(id: &str) -> Result<()> {
        if id.is_empty()
            || id.len() > 128
            || !id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
        {
            return Err(invalid("invalid take id".into()));
        }
        Ok(())
    }
    fn recovery(&self, id: &str) -> Result<Recovery> {
        Self::valid_id(id)?;
        let path = self.dir.join(format!("{id}.ace-resume"));
        if !Recovery::exists(&path) {
            return Err((404, "unknown recovery".into()));
        }
        Recovery::open(&path).map_err(|e| {
            if e == "recovery already in use" {
                (409, e)
            } else {
                invalid(e)
            }
        })
    }
    fn recoveries(&self) -> Result<Value> {
        let mut items = Vec::new();
        for id in Recovery::checkpoint_ids(&self.dir).map_err(internal)? {
            if let Ok(r) = self.recovery(&id) {
                let render = r.saved_audio().map_err(invalid)?;
                items.push(json!({"checkpoint":id,"from_backup":r.from_backup(),"recovery_source":r.recovery_source(),"music_codes":r.saved_codes(),"target_codes":r.target_codes(),
                    "dit_evaluations":render.dit_evaluations,"latent_frames":render.latent_frames,"audio_frames":render.audio_frames}));
            }
        }
        items.sort_by_key(|x| x["checkpoint"].as_str().unwrap().to_owned());
        Ok(json!({"recoveries":items}))
    }

    // Only flat, complete ACE pairs under the explicitly configured root.
    fn pair(&self, id: &str) -> Result<(PathBuf, PathBuf)> {
        Self::valid_id(id)?;
        let wav = self.dir.join(format!("{id}.wav"));
        let session = self.dir.join(format!("{id}.wav.session.json"));
        for p in [&wav, &session] {
            if !p.symlink_metadata().is_ok_and(|m| m.is_file()) {
                return Err(missing());
            }
        }
        Ok((wav, session))
    }
    fn load(&self, id: &str) -> Result<Take> {
        let (wav, _) = self.pair(id)?;
        Take::load(&wav).map_err(|_| invalid("invalid or mismatched ACE pair".into()))
    }
    fn list(&self) -> Result<Value> {
        let _reading = self.writing.lock().unwrap();
        let mut ids = Vec::new();
        for entry in fs::read_dir(&self.dir).map_err(internal)? {
            let name = entry.map_err(internal)?.file_name();
            if let Some(id) = name.to_str().and_then(|n| n.strip_suffix(".wav"))
                && self.pair(id).is_ok()
            {
                ids.push(id.to_owned());
            }
        }
        ids.sort();
        Ok(json!({"takes":ids}))
    }

    fn submit(&self, state: &Arc<State>, body: &[u8]) -> Result<Value> {
        let request = serde_json::from_slice(body).map_err(|e| invalid(e.to_string()))?;
        self.enqueue(state, request, None)
    }

    fn enqueue(
        &self,
        state: &Arc<State>,
        request: Request,
        project: Option<(Project, String, Option<String>)>,
    ) -> Result<Value> {
        // Serialize input loading without blocking polling or cancellation.
        let _preparing = self.preparing.lock().unwrap();
        if self
            .jobs
            .lock()
            .unwrap()
            .iter()
            .filter(|j| j.lock().unwrap().active())
            .count()
            >= 8
        {
            return Err((429, "studio queue full".into()));
        }
        let mut work = Work::prepare(self, request, project.as_ref().map(|p| &p.0))?;
        let batch = project
            .map(|(p, op, name)| p.batch(&op, name.as_deref()))
            .transpose()
            .map_err(invalid)?;
        if let Some(b) = &batch
            && work.resume.is_none()
            && work.donor.is_none()
            && work.structure.is_none()
        {
            // Persist the full request before acknowledging it, even if the GPU is busy.
            let r = b.start_job(&work.composition()?).map_err(projects::error)?;
            work.resume = Some((r.checkpoint_id().unwrap(), r));
        }
        let mut remaining = work.options.takes.unwrap_or(1);
        if let Some((_, r)) = &work.resume {
            remaining = r.total_takes() - r.candidate() + 1;
            if remaining > 16 {
                return Err(invalid("HTTP limit is 16 remaining takes".into()));
            }
            work.song_codes = Some(r.target_codes());
        }
        let mut jobs = self.jobs.lock().unwrap();
        if jobs.len() >= 128
            && let Some(i) = jobs.iter().position(|j| !j.lock().unwrap().active())
        {
            jobs.remove(i);
        }
        let job = Job {
            checkpoint: work.resume.as_ref().map(|(id, _)| id.clone()),
            progress: work.song_codes.map(|codes| {
                let mut p = Progress::new(1, work.options.takes.unwrap_or(1), codes);
                if let Some((_, r)) = &work.resume {
                    p.take = r.candidate();
                    p.total_takes = r.total_takes();
                    p.music_codes = r.saved_codes();
                }
                p
            }),
            id: make_id("composition"),
            takes: Vec::new(),
            status: Status::Queued,
            error: None,
            cancel: Cancellation::default(),
        };
        let response = json!(&job);
        let shared = Arc::new(Mutex::new(job));
        jobs.push_back(shared.clone());
        let state = state.clone();
        std::thread::spawn(move || {
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                work.run(&state, &shared, batch)
            }));
            // Drop a queued resume lease before publishing a terminal status.
            work.resume.take();
            let mut job = shared.lock().unwrap();
            if let Some(progress) = &mut job.progress {
                progress.preview = None;
            }
            job.status = if job.cancel.cancelled() && job.takes.len() < remaining {
                Status::Cancelled
            } else {
                match outcome.unwrap_or_else(|_| Err("composition worker failed".into())) {
                    Ok(()) => Status::Completed,
                    Err(message) => {
                        job.error = Some(message);
                        Status::Failed
                    }
                }
            };
        });
        Ok(response)
    }

    fn lookup(&self, id: &str) -> Result<Shared> {
        self.jobs
            .lock()
            .unwrap()
            .iter()
            .find(|j| j.lock().unwrap().id == id)
            .cloned()
            .ok_or_else(|| (404, "unknown composition".into()))
    }

    fn preview(&self, id: &str) -> Result<SongPreview> {
        let shared = self.lookup(id)?;
        let job = shared.lock().unwrap();
        job.progress
            .as_ref()
            .and_then(|p| p.preview.clone())
            .ok_or_else(|| (409, "no active song audio available".into()))
    }

    fn status(&self, id: &str, cancel: bool) -> Result<Value> {
        let shared = self.lookup(id)?;
        let job = shared.lock().unwrap();
        if cancel {
            if !job.active() {
                return Err((409, "composition already finished".into()));
            }
            job.cancel.cancel();
            return Ok(json!({"id":id,"cancel_requested":true}));
        }
        Ok(json!(&*job))
    }

    pub(super) fn handle(
        &self,
        state: &Arc<State>,
        stream: &mut TcpStream,
        method: &str,
        path: &str,
        body: &[u8],
    ) -> bool {
        let (status, result) = if let Some(route) = path
            .strip_prefix("/v1/project-backups/")
            .or_else(|| (path == "/v1/project-backups").then_some(""))
        {
            if method == "GET" && !route.is_empty() {
                match self.backup_path(route).and_then(|p| {
                    let f = fs::File::open(p).map_err(internal)?;
                    let len = f.metadata().map_err(internal)?.len();
                    Ok((f, len))
                }) {
                    Ok((mut file, len)) => {
                        if file_header(stream, "application/octet-stream", len).is_ok() {
                            let _ = io::copy(&mut file, stream);
                        }
                        return true;
                    }
                    Err(e) => (e.0, Err(e)),
                }
            } else {
                (200, self.backups(method, route, body))
            }
        } else if let Some(route) = path
            .strip_prefix("/v1/projects/")
            .or_else(|| (path == "/v1/projects").then_some(""))
        {
            if let Some(id) = route.strip_suffix("/compare")
                && method == "GET"
            {
                match self.project(id) {
                    Ok(_) => {
                        write_http(
                            stream,
                            200,
                            "text/html; charset=utf-8",
                            include_bytes!("compare.html"),
                        );
                        return true;
                    }
                    Err(e) => (e.0, Err(e)),
                }
            } else if let Some(id) = route.strip_suffix("/compare.wav")
                && method == "POST"
            {
                match self.comparison(id, body) {
                    Ok(wav) => {
                        if file_header(stream, "audio/wav", wav.len() as u64).is_ok() {
                            let _ = stream.write_all(&wav);
                        }
                        return true;
                    }
                    Err(e) => (e.0, Err(e)),
                }
            } else if method == "GET"
                && let Some((id, name)) = route.split_once("/versions/")
            {
                match self.project_file(id, name).and_then(|(file, mime)| {
                    let len = file.metadata().map_err(internal)?.len();
                    Ok((file, mime, len))
                }) {
                    Ok((mut file, mime, len)) => {
                        if file_header(stream, mime, len).is_ok() {
                            let _ = io::copy(&mut file, stream);
                        }
                        return true;
                    }
                    Err(e) => (e.0, Err(e)),
                }
            } else {
                let status = if method == "POST" && route.ends_with("/compositions") {
                    202
                } else {
                    200
                };
                (status, self.projects(state, method, route, body))
            }
        } else if method == "POST" && path == "/v1/compositions" {
            (202, self.submit(state, body))
        } else if method == "GET" && path == "/v1/recoveries" {
            (200, self.recoveries())
        } else if method == "POST"
            && let Some(id) = path
                .strip_prefix("/v1/recoveries/")
                .and_then(|s| s.strip_suffix("/discard"))
        {
            (
                200,
                self.recovery(id)
                    .and_then(|r| r.discard().map_err(invalid))
                    .map(|_| json!({"discarded":id})),
            )
        } else if method == "GET" && path == "/v1/takes" {
            (200, self.list())
        } else if method == "GET"
            && let Some(id) = path
                .strip_prefix("/v1/compositions/")
                .and_then(|s| s.strip_suffix("/preview.wav"))
        {
            match self.preview(id) {
                Ok(prefix) => {
                    if file_header(stream, "audio/wav", prefix.wav_size() as u64).is_ok() {
                        let _ = prefix.write_wav(stream);
                    }
                    return true;
                }
                Err(err) => (err.0, Err(err)),
            }
        } else if let Some(rest) = path.strip_prefix("/v1/compositions/") {
            match (method, rest.strip_suffix("/cancel")) {
                ("POST", Some(id)) => (200, self.status(id, true)),
                ("GET", None) => (200, self.status(rest, false)),
                _ => return false,
            }
        } else if method == "GET"
            && let Some(name) = path.strip_prefix("/v1/takes/")
        {
            let (id, session) = if let Some(id) = name.strip_suffix(".wav.session.json") {
                (id, true)
            } else if let Some(id) = name.strip_suffix(".wav") {
                (id, false)
            } else {
                return false;
            };
            match self.pair(id).and_then(|(wav, json)| {
                let file = fs::File::open(if session { json } else { wav }).map_err(internal)?;
                let size = file.metadata().map_err(internal)?.len();
                Ok((file, size))
            }) {
                Ok((mut file, size)) => {
                    if file_header(
                        stream,
                        if session {
                            "application/json"
                        } else {
                            "audio/wav"
                        },
                        size,
                    )
                    .is_ok()
                    {
                        let _ = io::copy(&mut file, stream);
                    }
                    return true;
                }
                Err(err) => (err.0, Err(err)),
            }
        } else {
            return false;
        };
        let (status, data) = match result {
            Ok(data) => (status, data),
            Err((code, msg)) => (code, json!({"error":{"code":code,"message":msg}})),
        };
        write_http(
            stream,
            status,
            "application/json",
            data.to_string().as_bytes(),
        );
        true
    }
}
