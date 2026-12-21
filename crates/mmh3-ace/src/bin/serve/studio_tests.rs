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
