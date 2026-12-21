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
#[ignore = "requires local ACE weights and Metal, generates two songs in one resident session"]
fn resident_song_previews_match_completed_audio() {
    let dir = Fixture::new();
    let root = std::env::var_os("MMH3_ACE_MODELS")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../ace-music/models")
        });
    let state = Arc::new(State {
        studio: Some(studio::Studio::open(dir.0.clone()).unwrap()),
        resident: true,
        session: Mutex::new(pipeline::Session::new(&root, true)),
        root,
        active: Mutex::new(HashMap::new()),
    });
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
