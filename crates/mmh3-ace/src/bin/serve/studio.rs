//! Local take store and asynchronous composition jobs. Only the model
//! stages use the same exclusive session as chat completions.
use super::{State, make_id, write_http};
use mmh3_ace::{
    pipeline::Cancellation,
    studio::{Composition, Creation, Edit, Take, code_index},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::VecDeque,
    fs,
    net::TcpStream,
    path::PathBuf,
    sync::{Arc, Mutex},
};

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
        base: String,
        start: f64,
        end: f64,
        fade_ms: Option<usize>,
        match_loudness: Option<bool>,
        #[serde(default)]
        options: Creation,
    },
    Replace {
        base: String,
        start: f64,
        end: f64,
        donor: String,
        #[serde(default)]
        donor_start: f64,
        fade_ms: Option<usize>,
        match_loudness: Option<bool>,
    },
}

enum Selection {
    Append(usize),
    Interval(std::ops::Range<usize>),
}

struct Work {
    options: Creation,
    duration: Option<f64>,
    source: Option<(Take, Selection)>,
    donor: Option<(Take, usize)>,
    fade: usize,
    matching: bool,
}

impl Work {
    fn prepare(studio: &Studio, req: Request) -> Result<Self> {
        let pos = |time| code_index(time).map_err(invalid);
        let mut work = Self {
            options: Creation::default(),
            duration: None,
            source: None,
            donor: None,
            fade: 0,
            matching: true,
        };
        let (base, selection, fade, matching) = match req {
            Request::Generate { duration, options } => {
                work.options = options;
                work.duration = duration;
                work.composition()?;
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
                base,
                start,
                end,
                options,
                fade_ms,
                match_loudness,
            } => {
                work.options = options;
                (
                    base,
                    Selection::Interval(pos(start)?..pos(end)?),
                    fade_ms,
                    match_loudness,
                )
            }
            Request::Replace {
                base,
                start,
                end,
                donor,
                donor_start,
                fade_ms,
                match_loudness,
            } => {
                let range = pos(start)?..pos(end)?;
                let from = pos(donor_start)?;
                let take = studio.load(&donor)?;
                if from + range.len() > take.codes().len() {
                    return Err(invalid("donor is too short".into()));
                }
                work.donor = Some((take, from));
                (base, Selection::Interval(range), fade_ms, match_loudness)
            }
        };
        work.source = Some((studio.load(&base)?, selection));
        work.fade = fade
            .unwrap_or(20)
            .checked_mul(48)
            .ok_or_else(|| invalid("fade too long".into()))?;
        work.matching = matching.unwrap_or(true);
        if work.donor.is_some() {
            work.edit()?;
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
            Selection::Append(count) => base.extend(*count),
            Selection::Interval(range) => base.repaint(range.clone()),
        }
        .map_err(invalid)?;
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

    fn run(&self, state: &State, job: &Shared) -> std::result::Result<(), String> {
        let cancel = job.lock().unwrap().cancel.clone();
        let publish = |take: Take| {
            if cancel.cancelled() {
                return Err("cancelled".to_owned());
            }
            let id = make_id("take");
            let store = state.studio.as_ref().unwrap();
            let _writing = store.writing.lock().unwrap();
            if cancel.cancelled() {
                return Err("cancelled".to_owned());
            }
            take.save(&store.dir.join(format!("{id}.wav")))
                .map_err(|_| "cannot save take".to_owned())?;
            let item = json!({"id":id, "duration":take.seconds(),"seed":take.seed(),
                "music_seed":take.music_seed(),"loudness":take.loudness(),
                "wav":format!("/v1/takes/{id}.wav"), "session":format!("/v1/takes/{id}.wav.session.json")});
            job.lock().unwrap().takes.push(item);
            Ok(())
        };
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
        self.composition()
            .map_err(|e| e.1)?
            .run(&mut session, &cancel, publish)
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
struct Job {
    id: String,
    status: Status,
    takes: Vec<Value>,
    error: Option<String>,
    #[serde(skip)]
    cancel: Cancellation,
}
impl Job {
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

    // Only flat, complete ACE pairs under the explicitly configured root.
    fn pair(&self, id: &str) -> Result<(PathBuf, PathBuf)> {
        if id.is_empty()
            || id.len() > 128
            || !id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
        {
            return Err(invalid("invalid take id".into()));
        }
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
        let work = Work::prepare(self, request)?;
        let mut jobs = self.jobs.lock().unwrap();
        if jobs.len() >= 128
            && let Some(i) = jobs.iter().position(|j| !j.lock().unwrap().active())
        {
            jobs.remove(i);
        }
        let job = Job {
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
                work.run(&state, &shared)
            }));
            let mut job = shared.lock().unwrap();
            job.status =
                if job.cancel.cancelled() && job.takes.len() < work.options.takes.unwrap_or(1) {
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

    fn status(&self, id: &str, cancel: bool) -> Result<Value> {
        let jobs = self.jobs.lock().unwrap();
        let shared = jobs
            .iter()
            .find(|j| j.lock().unwrap().id == id)
            .ok_or_else(|| (404, "unknown composition".into()))?;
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
        let (status, result) = if method == "POST" && path == "/v1/compositions" {
            (202, self.submit(state, body))
        } else if method == "GET" && path == "/v1/takes" {
            (200, self.list())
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
                fs::read(if session { json } else { wav }).map_err(internal)
            }) {
                Ok(data) => {
                    write_http(
                        stream,
                        200,
                        if session {
                            "application/json"
                        } else {
                            "audio/wav"
                        },
                        &data,
                    );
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
