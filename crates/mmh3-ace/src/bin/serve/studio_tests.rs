use super::{tests::http_state, *};
use serde_json::{Value, json};

struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Self {
        let path = std::env::temp_dir().join(make_id("studio-test"));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn state(&self) -> Arc<State> {
        let mut state = http_state(true);
        Arc::get_mut(&mut state).unwrap().studio =
            Some(studio::Studio::open(self.0.clone()).unwrap());
        state
    }
    fn tone(&self, id: &str, amplitude: f64, code: u64) {
        let mut bytes = wav_header(48000 * 4);
        for i in 0..48000 {
            let val = (amplitude * (std::f64::consts::TAU * i as f64 / 48.).sin()).round() as i16;
            bytes.extend(val.to_le_bytes());
            bytes.extend((-val).to_le_bytes());
        }
        let json = json!({"codes":vec![code;25],"caption":"test","lyrics":"","seed":42,"duration_seconds":1.});
        std::fs::write(self.0.join(format!("{id}.wav")), bytes).unwrap();
        std::fs::write(
            self.0.join(format!("{id}.wav.session.json")),
            json.to_string(),
        )
        .unwrap();
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn request(state: &Arc<State>, path: &str, body: Option<Value>, status: u32) -> Vec<u8> {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    client
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    let method = if body.is_some() { "POST" } else { "GET" };
    let payload = body.map(|val| val.to_string()).unwrap_or_default();
    write!(
        client,
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{payload}",
        payload.len()
    )
    .unwrap();
    let socket = listener.accept().unwrap().0;
    let state = state.clone();
    let worker = std::thread::spawn(move || handle_client(socket, state));
    let mut bytes = Vec::new();
    client.read_to_end(&mut bytes).unwrap();
    worker.join().unwrap();
    let end = find_subslice(&bytes, b"\r\n\r\n").unwrap() + 4;
    let head = std::str::from_utf8(&bytes[..end]).unwrap();
    assert!(head.starts_with(&format!("HTTP/1.1 {status} ")), "{head}");
    bytes.split_off(end)
}
fn json_request(state: &Arc<State>, path: &str, body: Option<Value>, status: u32) -> Value {
    serde_json::from_slice(&request(state, path, body, status)).unwrap()
}
const JOBS: &str = "/v1/compositions";
fn submit(state: &Arc<State>, body: Value) -> String {
    let job = json_request(state, JOBS, Some(body), 202);
    format!("{JOBS}/{}", job["id"].as_str().unwrap())
}

fn wait(state: &Arc<State>, path: &str, expected: &str) -> Value {
    let start = std::time::Instant::now();
    loop {
        let job = json_request(state, path, None, 200);
        if job["status"] == expected {
            return job;
        }
        assert!(start.elapsed() < Duration::from_secs(5), "{job}");
        std::thread::sleep(Duration::from_millis(10));
    }
}

fn new_project(state: &Arc<State>) -> String {
    let created = json_request(state, "/v1/projects", Some(json!({"name":"春潮"})), 200);
    assert!(created["head"].is_null());
    format!("/v1/projects/{}", created["id"].as_str().unwrap())
}

#[test]
fn autosaved_draft_survives_a_restart_and_conflicting_writes() {
    let dir = Fixture::new();
    let state = dir.state();
    let url = new_project(&state);
    let save = |revision, caption: &str| {
        json!({"action":"autosave","revision":revision,
        "draft":{"duration":4,"options":{"caption":caption}}})
    };
    request(&state, &url, Some(save(0, "one")), 200);
    request(&state, &url, Some(save(1, "two")), 200);
    request(&state, &url, Some(save(1, "stale")), 409);
    let mut invalid = save(2, "oversized");
    invalid["draft"]["options"]["nfe"] = json!(129);
    request(&state, &url, Some(invalid), 400);
    drop(state);
    let state = dir.state();
    let p = json_request(&state, &url, None, 200);
    assert_eq!(p["autosave"]["draft"]["options"]["caption"], "two");
    assert_eq!(p["versions"], json!([]));
    assert_eq!(p["revision"], 2);
    assert_eq!(
        json_request(&state, "/v1/projects", None, 200)["projects"][0]["has_autosave"],
        true
    );
    let r = json_request(
        &state,
        &url,
        Some(json!({"action":"recover","label":"Recovered","revision":2})),
        200,
    );
    assert!(r["autosave"].is_null());
    assert_eq!(r["versions"][0]["draft"], p["autosave"]["draft"]);
    request(&state, &url, Some(json!({"action":"recover"})), 409);
    request(&state, &url, Some(save(3, "discard me")), 200);
    let done = json_request(
        &state,
        &url,
        Some(json!({"action":"discard","revision":4})),
        200,
    );
    assert_eq!(done["head"], 1);
    assert!(done["autosave"].is_null());
}

#[test]
fn project_comparison_uses_identical_ranges_and_preserves_history() {
    let dir = Fixture::new();
    dir.tone("a", 2000., 3);
    dir.tone("b", 5000., 7);
    let state = dir.state();
    let url = new_project(&state);
    for id in ["a", "b"] {
        request(
            &state,
            &url,
            Some(json!({"action":"save","take":id,"label":id})),
            200,
        );
    }
    request(&state, &url, Some(json!({"action":"undo"})), 200);
    let before = json_request(&state, &url, None, 200);
    let html = request(&state, before["compare"].as_str().unwrap(), None, 200);
    assert!(String::from_utf8(html).unwrap().contains("AudioContext"));
    let endpoint = format!("{url}/compare.wav");
    let wav = request(
        &state,
        &endpoint,
        Some(json!({"a":1,"b":2,"start":0.2,"end":0.6})),
        200,
    );
    let mut expected = wav_header(2 * 76800 + 48000);
    for id in ["a", "b"] {
        if id == "b" {
            expected.resize(expected.len() + 48000, 0);
        }
        let data = request(&state, &format!("/v1/takes/{id}.wav"), None, 200);
        expected.extend(&data[44 + 38400..44 + 115200]);
    }
    assert!(wav == expected);
    for body in [
        json!({"a":1,"b":1}),
        json!({"a":1,"b":2,"start":0.11}),
        json!({"a":1,"b":2,"end":1.04}),
        json!({"a":1,"b":2,"end":0.}),
    ] {
        request(&state, &endpoint, Some(body), 400);
    }
    request(&state, &endpoint, Some(json!({"a":2,"b":99})), 404);
    assert_eq!(json_request(&state, &url, None, 200), before);
}

#[test]
fn archive_routes_are_scoped_and_restore_independent_projects() {
    let dir = Fixture::new();
    let state = dir.state();
    let url = new_project(&state);
    dir.tone("take", 0.2, 42);
    request(
        &state,
        &url,
        Some(json!({"action":"save","take":"take","label":"Original"})),
        200,
    );
    let route = format!("{url}/backups");
    request(&state, &route, Some(json!({"path":"../outside"})), 400);
    request(&state, &route, Some(json!({"revision":0})), 409);
    let backup = json_request(&state, &route, Some(json!({"revision":1})), 200);
    let download = backup["download"].as_str().unwrap();
    let body = request(&state, download, None, 200);
    let list = json_request(&state, "/v1/project-backups", None, 200);
    assert_eq!(list["backups"][0]["bytes"], body.len());
    assert_eq!(list["backups"][0]["id"], backup["id"]);
    assert_eq!(
        json_request(&state, &format!("{download}/verify"), Some(json!({})), 200)["versions"],
        1
    );
    let restore = format!("{download}/restore");
    request(&state, &restore, Some(json!({"project":"../bad"})), 400);
    request(
        &state,
        "/v1/project-backups/../restore",
        Some(json!({})),
        400,
    );
    let restored = json_request(&state, &restore, Some(json!({})), 200);
    let fork = format!("/v1/projects/{}", restored["id"].as_str().unwrap());
    assert_ne!(fork, url);
    assert_eq!(
        request(
            &state,
            restored["versions"][0]["wav"].as_str().unwrap(),
            None,
            200
        ),
        request(&state, "/v1/takes/take.wav", None, 200)
    );
    request(&state, &fork, Some(json!({"action":"undo"})), 200);
    assert_eq!(json_request(&state, &url, None, 200)["head"], 1);
    assert!(json_request(&state, &fork, None, 200)["head"].is_null());
}

#[test]
fn project_checkpoint_lease_is_private_and_survives_queued_cancellation() {
    use mmh3_ace::studio::{Creation, Project};
    let dir = Fixture::new();
    let state = dir.state();
    let url = new_project(&state);
    let id = url.split('/').next_back().unwrap();
    let p = Project::open(&dir.0.join(format!("{id}.ace-project"))).unwrap();
    let batch = p.batch("song", Some("pending")).unwrap();
    let song = Creation {
        caption: Some("piano".into()),
        ..Default::default()
    }
    .compose(None, Some(4.), 0)
    .unwrap();
    let pending = batch.start_song(&song, 0).unwrap();
    let key = pending.checkpoint_id().unwrap();
    let resume = json!({"action":"resume","checkpoint":key});
    let jobs = format!("{url}/compositions");
    request(&state, &jobs, Some(resume.clone()), 409);
    assert_eq!(
        json_request(&state, &url, None, 200)["recoveries"],
        json!([])
    );
    drop(pending);
    let file = dir.0.join(format!("{id}.ace-project/{key}.ace-resume"));
    std::fs::write(&file, b"torn").unwrap();
    let state = dir.state();
    let info = json_request(&state, &url, None, 200);
    assert_eq!(info["recoveries"][0]["checkpoint"], key);
    assert_eq!(info["recoveries"][0]["from_backup"], true);
    assert_eq!(std::fs::read(&file).unwrap(), b"torn");
    request(
        &state,
        &format!("{}/compositions", new_project(&state)),
        Some(resume.clone()),
        404,
    );
    request(&state, JOBS, Some(resume.clone()), 404);
    let _busy = state.session.lock().unwrap();
    let job = json_request(&state, &jobs, Some(resume), 202);
    let path = format!("{JOBS}/{}", job["id"].as_str().unwrap());
    let discard = json!({"action":"discard","checkpoint":key});
    request(&state, &url, Some(discard.clone()), 409);
    request(&state, &format!("{path}/cancel"), Some(json!({})), 200);
    wait(&state, &path, "cancelled");
    request(&state, &url, Some(discard), 200);
    assert_eq!(
        json_request(&state, &url, None, 200)["recoveries"],
        json!([])
    );
}

#[test]
fn queued_project_edits_survive_cancellation_before_planning() {
    let dir = Fixture::new();
    dir.tone("base", 1500., 7);
    let state = dir.state();
    let url = new_project(&state);
    request(
        &state,
        &url,
        Some(json!({"action":"save","take":"base","label":"Base"})),
        200,
    );
    let jobs = format!("{url}/compositions");
    for (action, mut body, codes) in [
        ("repaint", json!({"start":0.2,"end":0.8,"seconds":1.2}), 30),
        ("extend", json!({"seconds":2}), 50),
        ("song", json!({"duration":4}), 100),
        ("generate", json!({"duration":4}), 100),
    ] {
        body["action"] = json!(action);
        body["options"] = json!({"caption":"instrumental","takes":3,"music_seed":91});
        let state = dir.state();
        let busy = state.session.lock().unwrap();
        let queued = json_request(&state, &jobs, Some(body), 202);
        let id = queued["checkpoint"].as_str().unwrap();
        let path = format!("{JOBS}/{}", queued["id"].as_str().unwrap());
        assert_eq!(queued["progress"]["total_takes"], 3);
        assert_eq!(queued["progress"]["target_codes"], codes);
        request(
            &state,
            &jobs,
            Some(json!({"action":"resume","checkpoint":id})),
            409,
        );
        request(&state, &format!("{path}/cancel"), Some(json!({})), 200);
        wait(&state, &path, "cancelled");
        drop(busy);
        drop(state);
        let state = dir.state();
        let p = json_request(&state, &url, None, 200);
        let r = &p["recoveries"][0];
        assert_eq!(r["checkpoint"], id);
        assert_eq!(r["operation"], action);
        assert_eq!(r["parent"], 1);
        assert_eq!(r["candidate"], 1);
        assert_eq!(r["total_takes"], 3);
        assert_eq!(r["music_codes"], 0);
        assert_eq!(r["target_codes"], codes);
        assert_eq!(r["music_seed"], 91);
        request(
            &state,
            &url,
            Some(json!({"action":"discard","checkpoint":id})),
            200,
        );
        assert_eq!(
            json_request(&state, &url, None, 200)["recoveries"],
            json!([])
        );
    }
}

#[test]
fn project_history_survives_restart_and_branches_without_models() {
    let dir = Fixture::new();
    let state = dir.state();
    dir.tone("a", 2000., 3);
    dir.tone("b", 3000., 7);
    request(&http_state(false), "/v1/projects", None, 404);
    request(&state, "/v1/projects/../versions/1.wav", None, 400);
    let url = new_project(&state);
    request(&state, &url, Some(json!({"action":"undo"})), 409);
    request(
        &state,
        &url,
        Some(json!({"action":"save","take":"a","label":"v1","revision":0})),
        200,
    );
    request(
        &state,
        &url,
        Some(
            json!({"action":"draft","label":"oversized","draft":{"duration":4,"options":{"caption":"x","takes":17}}}),
        ),
        400,
    );
    let bytes = request(&state, "/v1/takes/a.wav", None, 200);
    std::fs::remove_file(dir.0.join("a.wav")).unwrap();
    std::fs::remove_file(dir.0.join("a.wav.session.json")).unwrap();
    let state = dir.state();
    let _busy = state.session.lock().unwrap();
    let list = json_request(&state, "/v1/projects", None, 200);
    assert_eq!(list["projects"][0]["version_count"], 1);
    let jobs = format!("{url}/compositions");
    let replace = json!({"action":"replace","start":0,"end":1,"donor":"b","fade_ms":0,"match_loudness":false,"label":"test","revision":1});
    let queued = json_request(&state, &jobs, Some(replace.clone()), 202);
    let job = wait(
        &state,
        &format!("{JOBS}/{}", queued["id"].as_str().unwrap()),
        "completed",
    );
    assert_eq!(job["takes"][0]["version"], 2);
    request(&state, &jobs, Some(replace), 409);
    request(
        &state,
        &jobs,
        Some(json!({"action":"extend","base":"b","seconds":1})),
        400,
    );
    let undo = json_request(&state, &url, Some(json!({"action":"undo"})), 200);
    assert_eq!(undo["head"], 1);
    assert!(
        request(
            &state,
            undo["versions"][0]["wav"].as_str().unwrap(),
            None,
            200
        ) == bytes
    );
    let redo = json_request(&state, &url, Some(json!({"action":"redo"})), 200);
    assert_eq!(redo["head"], 2);
    let saved = json_request(
        &state,
        redo["versions"][1]["session"].as_str().unwrap(),
        None,
        200,
    );
    assert_eq!(saved["codes"], json!(vec![7; 25]));
    request(&state, &url, Some(json!({"action":"undo"})), 200);
    let fork = json_request(
        &state,
        &url,
        Some(
            json!({"action":"draft","label":"idea","draft":{"duration":2,"options":{"caption":"piano"}}}),
        ),
        200,
    );
    assert_eq!(fork["versions"][2]["parent"], 1);
    assert_eq!(fork["versions"][1]["parent"], 1);
    assert_eq!(fork["redo"], json!([]));
    request(
        &state,
        &url,
        Some(json!({"action":"redo","version":2})),
        400,
    );
    request(
        &state,
        &url,
        Some(json!({"action":"checkout","version":2})),
        200,
    );
    let cancelled = json_request(
        &state,
        &jobs,
        Some(json!({"action":"extend","seconds":1})),
        202,
    );
    let path = format!("{JOBS}/{}", cancelled["id"].as_str().unwrap());
    request(&state, &format!("{path}/cancel"), Some(json!({})), 200);
    wait(&state, &path, "cancelled");
    let current = json_request(&state, &url, None, 200);
    assert_eq!(current["head"], 2);
    assert_eq!(current["versions"].as_array().unwrap().len(), 3);
}

#[test]
fn studio_is_opt_in_and_accepts_only_valid_pairs_and_options() {
    let dir = Fixture::new();
    let state = dir.state();
    dir.tone("a", 2000., 1);
    std::os::unix::fs::symlink(dir.0.join("a.wav"), dir.0.join("link.wav")).unwrap();
    std::fs::write(dir.0.join("link.wav.session.json"), "{}").unwrap();
    request(&http_state(true), "/v1/takes", None, 404);
    request(&state, "/v1/takes/link.wav", None, 404);
    request(&state, "/v1/takes/../a.wav", None, 400);
    request(&state, "/v1/takes/a.wav.session.json/extra", None, 404);
    assert_eq!(
        json_request(&state, "/v1/takes", None, 200)["takes"],
        json!(["a"])
    );
    for invalid in [
        json!({"action":"song","duration":1,"options":{"caption":"x","arrangement":{"language":"xyz"}}}),
        json!({"action":"song","duration":1,"options":{"caption":"x","arrangement":{"melody_abc":"K:C\nCDEF"}}}),
        json!({"action":"song","duration":1,"options":{"caption":"x","abc":true,"arrangement":{"melody_abc":"K:C\nCDEF|"}}}),
        json!({"action":"song","duration":1,"options":{"caption":"x","arrangement":{"sections":[{"name":"Intro","seconds":0.5},{"name":"Chorus","seconds":0.5}]}}}),
        json!({"action":"song","duration":1,"options":{"caption":"x","arrangement":{"sections":[{"name":"Intro","seconds":2}]}}}),
        json!({"action":"generate","duration":1,"options":{"caption":"x","arrangement":{"sections":[{"name":"Intro","seconds":1}]}}}),
        json!({"action":"repaint","base":"a","section":1,"start":0,"end":1}),
        json!({"action":"replace","base":"a","donor":"a","section":1}),
        json!({"action":"song","options":{"caption":"x"}}),
        json!({"action":"song","duration":1.01,"options":{"caption":"x"}}),
        json!({"action":"song","duration":601,"options":{"caption":"x"}}),
        json!({"action":"generate","options":{"caption":"x","takes":0}}),
        json!({"action":"generate","options":{"caption":"x","takes":17}}),
        json!({"action":"generate","options":{"caption":"x","nfe":1}}),
        json!({"action":"generate","options":{"caption":"x","lyrics_file":"/tmp/file"}}),
        json!({"action":"extend","base":"../a","seconds":1}),
        json!({"action":"extend","base":"a","seconds":0.01}),
        json!({"action":"repaint","base":"a","start":1,"end":2}),
        json!({"action":"replace","base":"a","donor":"a","start":0,"end":1,"donor_start":0.1}),
        json!({"action":"replace","base":"a","donor":"a","start":0,"end":1,"donor_start":0.4}),
        json!({"action":"replace","base":"a","donor":"a","start":0,"end":1,"options":{}}),
    ] {
        request(&state, JOBS, Some(invalid), 400);
    }
    request(
        &state,
        JOBS,
        Some(json!({"action":"extend","base":"unknown","seconds":1})),
        404,
    );
}

#[test]
fn timed_structure_edits_skip_the_gpu_queue_and_reject_invalid_requests() {
    let dir = Fixture::new();
    dir.tone("a", 2000., 3);
    let path = dir.0.join("a.wav.session.json");
    let mut meta: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    meta["arrangement"] = json!({"sections":[{"name":"A","seconds":0.4},{"name":"B","seconds":0.6,"melody_abc":"K:C\nGAB|"}]});
    std::fs::write(&path, meta.to_string()).unwrap();
    let state = dir.state();
    let _busy = state.session.lock().unwrap();
    for body in [
        json!({"action":"arrange","base":"a","operations":[]}),
        json!({"action":"arrange","base":"a","operations":[{"op":"delete","section":1},{"op":"delete","section":1}]}),
        json!({"action":"arrange","base":"a","operations":[{"op":"move","section":2,"at":3}]}),
        json!({"action":"arrange","base":"a","operations":[{"op":"copy","section":0,"at":2}]}),
        json!({"action":"insert","base":"a","at":4,"section":{"name":"X","seconds":1}}),
        json!({"action":"insert","base":"a","at":1,"section":{"name":"X","seconds":0.1}}),
        json!({"action":"insert","base":"a","at":1,"section":{"name":"X","seconds":600}}),
        json!({"action":"reprise","base":"a","at":1,"section":1}),
        json!({"action":"reprise","base":"a","at":2,"section":2,"options":{"arrangement":{"sections":[{"name":"X","seconds":1.6}]}}}),
        json!({"action":"repaint","base":"a","section":2,"options":{"section_melody_abc":"K:C\nCD"}}),
        json!({"action":"repaint","base":"a","start":0.4,"end":0.8,"options":{"vocal":"duet"}}),
        json!({"action":"song","duration":1,"options":{"caption":"x","arrangement":{"sections":[{"name":"A","seconds":1,"melody_from":1}]}}}),
    ] {
        request(&state, JOBS, Some(body), 400);
    }
    for body in [
        json!({"action":"insert","base":"a","at":3,"section":{"name":"C","seconds":1,"melody_from":2}}),
        json!({"action":"reprise","base":"a","at":1,"section":2,"options":{"lyrics":"hello"}}),
    ] {
        let job = submit(&state, body);
        request(&state, &format!("{job}/cancel"), Some(json!({})), 200);
        assert_eq!(wait(&state, &job, "cancelled")["takes"], json!([]));
    }
    let job = submit(
        &state,
        json!({"action":"arrange","base":"a","operations":[
            {"op":"copy","section":2,"at":1},{"op":"move","section":3,"at":2},{"op":"delete","section":3}
        ]}),
    );
    let result = wait(&state, &job, "completed");
    let saved = json_request(
        &state,
        result["takes"][0]["session"].as_str().unwrap(),
        None,
        200,
    );
    assert_eq!(saved["codes"].as_array().unwrap().len(), 30);
    assert_eq!(saved["arrangement"]["sections"][0]["name"], "B");
    assert_eq!(
        saved["arrangement"]["sections"][0],
        saved["arrangement"]["sections"][1]
    );
    assert_eq!(
        json_request(&state, "/v1/takes/a.wav.session.json", None, 200),
        meta
    );
}

#[test]
fn queue_cancel_and_replace_work_while_chat_holds_the_model() {
    let dir = Fixture::new();
    let state = dir.state();
    dir.tone("a", 4000., 1);
    dir.tone("b", 8000., 2);
    let _busy = state.session.lock().unwrap();
    let song = submit(
        &state,
        json!({"action":"song","duration":180,"options":{"caption":"test","takes":2}}),
    );
    let status = json_request(&state, &song, None, 200);
    assert_eq!(
        status["progress"],
        json!({"take":1,"total_takes":2,"target_codes":4500,"audio_frames":0,"music_codes":0})
    );
    request(&state, &format!("{song}/preview.wav"), None, 409);
    request(&state, &format!("{song}/cancel"), Some(json!({})), 200);
    assert_eq!(wait(&state, &song, "cancelled")["takes"], json!([]));
    for body in [
        json!({"action":"generate","options":{"caption":"x","takes":2}}),
        json!({"action":"extend","base":"a","seconds":2}),
        json!({"action":"repaint","base":"a","start":0.2,"end":0.8,"options":{"music_seed":13}}),
    ] {
        let path = submit(&state, body);
        assert_eq!(json_request(&state, &path, None, 200)["status"], "queued");
        let cancel = format!("{path}/cancel");
        request(&state, &cancel, Some(json!({})), 200);
        assert_eq!(wait(&state, &path, "cancelled")["takes"], json!([]));
        request(&state, &cancel, Some(json!({})), 409);
    }
    let mut splice =
        json!({"action":"replace","base":"a","donor":"b","start":0.2,"end":0.8,"fade_ms":0});
    for matching in [true, false] {
        if !matching {
            splice["match_loudness"] = json!(false);
        }
        let path = submit(&state, splice.clone());
        let result = wait(&state, &path, "completed");
        let take = &result["takes"][0];
        let wav = request(&state, take["wav"].as_str().unwrap(), None, 200);
        let meta = json_request(&state, take["session"].as_str().unwrap(), None, 200);
        assert_eq!(meta["codes"][4], 1);
        assert_eq!(meta["codes"][5], 2);
        assert_eq!(meta["codes"][20], 1);
        assert_eq!(take["loudness"], meta["loudness"]);
        let a = request(&state, "/v1/takes/a.wav", None, 200);
        let b = request(&state, "/v1/takes/b.wav", None, 200);
        let (lo, hi) = (44 + 5 * 7680, 44 + 20 * 7680);
        assert!(wav[..lo] == a[..lo] && wav[hi..] == a[hi..]);
        if matching {
            let gain = take["loudness"]["gain_db"].as_f64().unwrap();
            assert!((gain + 6.02).abs() < 0.03);
            assert!(wav[lo..hi] != b[lo..hi]);
        } else {
            assert!(take["loudness"].is_null());
            assert!(wav[lo..hi] == b[lo..hi]);
        }
    }
    let restarted = dir.state();
    assert_eq!(
        json_request(&restarted, "/v1/takes", None, 200)["takes"]
            .as_array()
            .unwrap()
            .len(),
        4
    );
}

#[test]
fn queued_resume_is_exclusive_and_can_be_discarded_after_restart() {
    use mmh3_ace::studio::{Creation, Recovery};
    let dir = Fixture::new();
    let state = dir.state();
    let song = Creation {
        caption: Some("solo".into()),
        ..Default::default()
    }
    .compose(None, Some(4.), 0)
    .unwrap();
    let file = dir.0.join("saved.ace-resume");
    drop(Recovery::create(&song, 0, &file).unwrap());
    let list = "/v1/recoveries";
    let discard = "/v1/recoveries/saved/discard";
    std::fs::remove_file(&file).unwrap();
    assert_eq!(
        json_request(&state, list, None, 200)["recoveries"][0]["from_backup"],
        true
    );
    assert!(!file.exists());
    let resume = json!({"action":"resume","checkpoint":"saved"});
    assert_eq!(
        json_request(&state, list, None, 200)["recoveries"][0]["target_codes"],
        100
    );
    let _busy = state.session.lock().unwrap();
    let path = submit(&state, resume.clone());
    request(&state, JOBS, Some(resume.clone()), 409);
    request(
        &state,
        JOBS,
        Some(json!({"action":"resume","checkpoint":"../saved"})),
        400,
    );
    request(&state, discard, Some(json!({})), 409);
    request(&state, &format!("{path}/cancel"), Some(json!({})), 200);
    wait(&state, &path, "cancelled");
    let restarted = dir.state();
    assert_eq!(
        json_request(&restarted, list, None, 200)["recoveries"][0]["checkpoint"],
        "saved"
    );
    request(&restarted, discard, Some(json!({})), 200);
    request(&restarted, JOBS, Some(resume), 404);
    assert!(!file.exists());
    assert!(!file.with_added_extension("bak").exists());
}

#[test]
fn poisoned_session_can_be_replaced_without_restarting_server() {
    let state = http_state(true);
    let busy = state.clone();
    assert!(
        std::thread::spawn(move || {
            let _lock = busy.session.lock().unwrap();
            panic!("simulated worker panic");
        })
        .join()
        .is_err()
    );
    assert!(state.acquire(&pipeline::Cancellation::default()).is_ok());
    assert!(!state.session.is_poisoned());
}

fn resident_state(dir: &Fixture) -> Arc<State> {
    let root = std::env::var_os("MMH3_ACE_MODELS")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../ace-music/models")
        });
    Arc::new(State {
        studio: Some(studio::Studio::open(dir.0.clone()).unwrap()),
        resident: true,
        session: Mutex::new(pipeline::Session::new(&root, true)),
        root,
        active: Mutex::new(HashMap::new()),
    })
}

#[test]
#[ignore = "requires local ACE weights and Metal"]
fn project_render_reopen_and_edit() {
    let dir = Fixture::new();
    let state = resident_state(&dir);
    let url = new_project(&state);
    let run = |state: &Arc<State>, body| {
        let j = json_request(state, &format!("{url}/compositions"), Some(body), 202);
        let path = format!("{JOBS}/{}", j["id"].as_str().unwrap());
        let start = std::time::Instant::now();
        loop {
            let result = json_request(state, &path, None, 200);
            if result["status"] == "completed" {
                return result;
            }
            assert!(
                matches!(result["status"].as_str(), Some("queued" | "running"))
                    && start.elapsed() < Duration::from_secs(900),
                "{result}"
            );
            std::thread::sleep(Duration::from_millis(100));
        }
    };
    let draft = json!({"duration":4,"options":{"caption":"Piano and acoustic guitar","takes":2,
        "seed":47,"bpm":"120","keyscale":"C major","timesignature":"4",
        "arrangement":{"sections":[{"name":"Intro","seconds":2,"melody_abc":"K:C\nEGAC|"},
        {"name":"Theme","seconds":2,"melody_from":1}]}}});
    request(
        &state,
        &url,
        Some(json!({"action":"draft","label":"主题","draft":draft})),
        200,
    );
    let takes = run(
        &state,
        json!({"action":"render","revision":1,"label":"候选"}),
    );
    assert_eq!(takes["takes"][0]["version"], 2);
    assert_eq!(takes["takes"][1]["version"], 3);
    let original = request(
        &state,
        takes["takes"][0]["wav"].as_str().unwrap(),
        None,
        200,
    );
    drop(state);
    let state = resident_state(&dir);
    let info = json_request(&state, &url, None, 200);
    assert_eq!(info["head"], 2);
    assert_eq!(info["versions"][1]["parent"], 1);
    assert_eq!(info["versions"][2]["parent"], 1);
    assert_eq!(
        info["versions"][0]["draft"]["options"]["arrangement"]["sections"][1]["melody_from"],
        1
    );
    let edited = run(
        &state,
        json!({"action":"repaint","section":2,"seconds":3,"label":"变奏","options":{"arrangement":{"style":"strings"}}}),
    );
    assert_eq!(edited["takes"][0]["version"], 4);
    let wav = request(
        &state,
        edited["takes"][0]["wav"].as_str().unwrap(),
        None,
        200,
    );
    assert_eq!(wav.len(), 44 + 5 * 192000);
    assert!(wav[44..2 * 192000 + 44] == original[44..2 * 192000 + 44]);
    let undo = json_request(&state, &url, Some(json!({"action":"undo"})), 200);
    assert_eq!(undo["head"], 2);
    assert!(
        request(
            &state,
            undo["versions"][1]["wav"].as_str().unwrap(),
            None,
            200
        ) == original
    );
    let redo = json_request(&state, &url, Some(json!({"action":"redo"})), 200);
    assert_eq!(redo["head"], 4);
    assert!(
        request(
            &state,
            redo["versions"][3]["wav"].as_str().unwrap(),
            None,
            200
        ) == wav
    );
}

#[test]
#[ignore = "requires local ACE weights and Metal"]
fn recover_across_restarts_and_keep_creating() {
    let dir = Fixture::new();
    let body = json!({"action":"song","duration":8,"recoverable":true,"options":{
        "caption":"Warm piano solo", "bpm":"120", "keyscale":"C major", "timesignature":"4",
        "arrangement":{"sections":[{"name":"A","seconds":4,"melody_abc":"K:C\nE2G2|ABc2|]"},
        {"name":"B","seconds":4,"melody_from":1}]}
    }});
    let run = |state: &Arc<State>, input: Value, stop: Option<u64>| {
        let path = submit(state, input);
        let started = std::time::Instant::now();
        let mut cancelled = false;
        let mut n = 0;
        loop {
            let job = json_request(state, &path, None, 200);
            assert!(started.elapsed() < Duration::from_secs(900), "{job}");
            let count = job["progress"]["music_codes"].as_u64().unwrap_or(0);
            assert!(count >= n);
            n = count;
            match job["status"].as_str().unwrap() {
                "completed" => {
                    assert!(stop.is_none());
                    assert!(job["checkpoint"].is_null());
                    return job;
                }
                "cancelled" => {
                    assert!(cancelled);
                    assert_eq!(job["takes"], json!([]));
                    return job;
                }
                "running" if !cancelled && stop.is_some_and(|limit| n >= limit) => {
                    request(state, &format!("{path}/cancel"), Some(json!({})), 200);
                    cancelled = true;
                }
                "queued" | "running" => {}
                _ => panic!("{job}"),
            }
            std::thread::sleep(Duration::from_millis(30));
        }
    };
    let state = resident_state(&dir);
    let failed = run(&state, body.clone(), Some(125));
    let id = failed["checkpoint"].clone();
    assert!(id.is_string());
    assert!(failed["progress"]["music_codes"].as_u64().unwrap() < 200);
    drop(state);
    let state = resident_state(&dir);
    let saved = json_request(&state, "/v1/recoveries", None, 200);
    assert_eq!(saved["recoveries"][0]["checkpoint"], id);
    assert_eq!(
        saved["recoveries"][0]["music_codes"],
        failed["progress"]["music_codes"]
    );
    let resume = json!({"action":"resume","checkpoint":id});
    let rendered = run(&state, resume.clone(), Some(200));
    assert_eq!(rendered["checkpoint"], id);
    drop(state);
    let state = resident_state(&dir);
    let resumed = run(&state, resume, None);
    assert_eq!(
        json_request(&state, "/v1/recoveries", None, 200)["recoveries"],
        json!([])
    );
    let original = run(&state, body, None);
    let read = |job: &Value, field: &str| {
        request(&state, job["takes"][0][field].as_str().unwrap(), None, 200)
    };
    assert!(
        read(&resumed, "session") == read(&original, "session"),
        "session mismatch"
    );
    assert!(
        read(&resumed, "wav") == read(&original, "wav"),
        "PCM mismatch"
    );
    let edit = run(
        &state,
        json!({"action":"repaint","base":resumed["takes"][0]["id"],"section":1,
        "seconds":2,"options":{"arrangement":{"style":"strings"}}}),
        None,
    );
    let wav = read(&edit, "wav");
    assert_eq!(edit["progress"]["target_codes"], 50);
    assert_eq!(edit["progress"]["music_codes"], 50);
    assert_eq!(edit["progress"]["target_audio_frames"], 288000);
    assert_eq!(edit["progress"]["audio_frames"], 288000);
    assert_eq!(wav.len(), 44 + 6 * 192000);
    assert!(wav[44 + 2 * 192000..] == read(&original, "wav")[44 + 4 * 192000..]);
    let meta: Value = serde_json::from_slice(&read(&edit, "session")).unwrap();
    assert_eq!(meta["arrangement"]["sections"][0]["seconds"], 2.);
    assert!(
        std::fs::read_dir(&dir.0).unwrap().all(|e| !e
            .unwrap()
            .file_name()
            .to_string_lossy()
            .ends_with(".part"))
    );
}

#[test]
#[ignore = "requires local ACE weights and Metal"]
fn arranged_song_and_section_edits() {
    let dir = Fixture::new();
    let state = resident_state(&dir);
    let run = |body| {
        let path = submit(&state, body);
        let started = std::time::Instant::now();
        loop {
            let job = json_request(&state, &path, None, 200);
            if job["status"] == "completed" {
                let take = &job["takes"][0];
                let meta = json_request(&state, take["session"].as_str().unwrap(), None, 200);
                let wav = request(&state, take["wav"].as_str().unwrap(), None, 200);
                return (take["id"].clone(), meta, wav);
            }
            assert!(
                matches!(job["status"].as_str(), Some("running" | "queued"))
                    && started.elapsed() < Duration::from_secs(900),
                "{job}"
            );
            std::thread::sleep(Duration::from_millis(150));
        }
    };
    let score = "X:1\nM:4/4\nL:1/4\nK:C\nC E G E | D F A F | G A G E | D2 C2 |]";
    let (base, meta, wav) = run(json!({"action":"song","duration":8,"options":{
        "caption":"Mandarin pop ballad", "bpm":"120", "keyscale":"C major", "timesignature":"4",
        "arrangement":{"language":"zh","style":"acoustic","melody_abc":score,
        "sections":[{"name":"Intro","seconds":4,"style":"solo piano"},
        {"name":"Chorus","seconds":4,"vocal":"soft voice","lyrics":"风吹过海岸"}]}
    }}));
    assert_eq!(meta["abc"], score);
    assert_eq!(meta["language"], "zh");
    assert!(meta["lyrics"].as_str().unwrap().contains("风吹过海岸"));
    assert_eq!(meta["codes"].as_array().unwrap().len(), 200);
    assert_eq!(wav.len(), 44 + 8 * 192000);
    let (edited, changed, other) = run(json!({"action":"repaint","base":base,"section":2,
        "options":{"lyrics":"雨落在窗前","arrangement":{"style":"guitar"}}}));
    assert_eq!(changed["abc"], score);
    assert_eq!(changed["arrangement"]["sections"][1]["style"], "guitar");
    assert!(changed["lyrics"].as_str().unwrap().contains("雨落在窗前"));
    assert!(wav[..44 + 4 * 192000] == other[..44 + 4 * 192000]);
    assert!(wav[44 + 4 * 192000..] != other[44 + 4 * 192000..]);
    assert_eq!(
        &meta["codes"].as_array().unwrap()[..100],
        &changed["codes"].as_array().unwrap()[..100]
    );
    let (_, restored_meta, restored) = run(
        json!({"action":"replace","base":edited,"section":2,"donor":base,
        "donor_start":4,"match_loudness":false,"fade_ms":0}),
    );
    assert!(restored == wav);
    assert_eq!(restored_meta["arrangement"], meta["arrangement"]);
    assert_eq!(restored_meta["lyrics"], meta["lyrics"]);

    // Keep plan, left context, lyrics and seeds unchanged. Only the second
    // section's ABC input changes, and must affect the sampled music codes.
    let local = "X:1\nM:4/4\nL:1/4\nK:C\nE G A B | c2 A2 |]";
    let (scored, variant, variant_wav) = run(json!({"action":"repaint","base":base,"section":2,
        "options":{"music_seed":meta["music_seed"],"section_melody_abc":local}}));
    assert_eq!(variant["abc"], score);
    assert_eq!(variant["arrangement"]["sections"][1]["melody_abc"], local);
    assert_eq!(variant["plan"], meta["plan"]);
    let before = meta["codes"].as_array().unwrap();
    let after = variant["codes"].as_array().unwrap();
    assert_eq!(&before[..100], &after[..100]);
    assert_ne!(&before[100..], &after[100..]);
    let bar = 4 * 192000;
    assert!(wav[44..44 + bar] == variant_wav[44..44 + bar]);

    let (longer, reprise, audio) = run(json!({"action":"reprise","base":scored,"section":2,"at":2,
        "options":{"lyrics":"月光照着归航","vocal":"duet","arrangement":{"style":"strings"}}}));
    assert_eq!(audio.len(), 44 + 3 * bar);
    assert!(audio[44..44 + bar] == variant_wav[44..44 + bar]);
    assert!(audio[44 + 2 * bar..] == variant_wav[44 + bar..]);
    let sections = &reprise["arrangement"]["sections"];
    assert_eq!(sections[1]["melody_abc"], local);
    assert_eq!(sections[1]["lyrics"], "月光照着归航");
    assert_eq!(sections[1]["style"], "strings");
    assert_eq!(sections[1]["vocal"], "duet");
    assert_eq!(sections[2], variant["arrangement"]["sections"][1]);
    let codes = reprise["codes"].as_array().unwrap();
    assert_eq!(codes.len(), 300);
    assert_eq!(&codes[..100], &after[..100]);
    assert_eq!(&codes[200..], &after[100..]);
    let (inserted, intro, expanded) = run(json!({"action":"insert","base":longer,"at":1,
        "section":{"name":"Prelude","seconds":2,"style":"flute","melody_abc":"K:C\nE2 G2 |]"}}));
    assert_eq!(intro["duration_seconds"], 14.);
    assert!(expanded[44 + 2 * 192000..] == audio[44..]);
    let (_, final_meta, final_pcm) = run(json!({"action":"arrange","base":inserted,
        "operations":[{"op":"delete","section":1},{"op":"delete","section":2},
        {"op":"copy","section":2,"at":1},{"op":"move","section":1,"at":3}]}));
    assert_eq!(final_meta["duration_seconds"], 12.);
    assert!(final_pcm[44..44 + 2 * bar] == variant_wav[44..]);
    assert!(final_pcm[44 + 2 * bar..] == variant_wav[44 + bar..]);
    assert_eq!(final_meta["arrangement"]["sections"][2], sections[2]);
}

#[test]
#[ignore = "requires local ACE weights and Metal, generates two songs in one resident session"]
fn resident_song_previews_match_completed_audio() {
    let dir = Fixture::new();
    let state = resident_state(&dir);
    let body = json!({"action":"song","duration":10,"options":{"caption":"Solo piano, gentle flowing arpeggios",
        "seed":42,"bpm":"96","keyscale":"C major","timesignature":"4"}});
    let mut previous = None;
    // Repeat the same song after cancelling a new request in the resident LM.
    for cancel in [false, true, false] {
        let path = submit(&state, body.clone());
        let started = std::time::Instant::now();
        let (mut codes, mut frames) = (0, 0);
        let mut preview = None;
        let mut stopped = false;
        loop {
            let job = json_request(&state, &path, None, 200);
            assert!(started.elapsed() < Duration::from_secs(900), "{job}");
            let p = &job["progress"];
            let n = p["music_codes"].as_u64().unwrap();
            let m = p["audio_frames"].as_u64().unwrap();
            assert!(n >= codes && m >= frames && n <= 250 && m <= 480000);
            (codes, frames) = (n, m);
            if job["status"] == "failed" {
                panic!("{job}")
            }
            if cancel && codes > 0 && !stopped {
                request(&state, &format!("{path}/cancel"), Some(json!({})), 200);
                stopped = true;
            }
            if job["status"] == "cancelled" {
                assert!(cancel && stopped && job["takes"] == json!([]));
                assert!(
                    std::fs::read_dir(&dir.0).unwrap().all(|e| !e
                        .unwrap()
                        .file_name()
                        .to_string_lossy()
                        .ends_with(".part"))
                );
                break;
            }
            if job["status"] == "completed" {
                assert!(!cancel);
                assert_eq!((codes, frames), (250, 480000));
                let take = &job["takes"][0];
                let wav = request(&state, take["wav"].as_str().unwrap(), None, 200);
                let meta = json_request(&state, take["session"].as_str().unwrap(), None, 200);
                assert_eq!(meta["codes"].as_array().unwrap().len(), 250);
                assert_eq!(wav.len(), 1920044);
                let prefix: Vec<u8> = preview.expect("no preview before completion");
                assert!(prefix[44..] == wav[44..prefix.len()]);
                if let Some(first) = &previous {
                    assert!(&wav == first)
                }
                previous = Some(wav);
                break;
            }
            if !cancel && preview.is_none() && frames > 0 && frames < 480000 {
                let bytes = request(&state, &format!("{path}/preview.wav"), None, 200);
                assert_eq!(&bytes[..44], &wav_header((bytes.len() - 44) as u32));
                assert!(bytes.len() >= 44 + frames as usize * 4);
                preview = Some(bytes);
            }
            std::thread::sleep(Duration::from_millis(150));
        }
    }
    assert_eq!(
        json_request(&state, "/v1/takes", None, 200)["takes"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
}
