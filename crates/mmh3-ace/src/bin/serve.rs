//! OpenAI-compatible HTTP service for the ACE Music engine.
//!
//! Endpoints:
//! - `GET  /v1/models`            — model list (ace-music-v1-flash)
//! - `GET  /v1/models/{id}`       — single model
//! - `POST /v1/chat/completions`  — chat completion with audio output
//!   (`modalities: ["text","audio"]`, `audio.format: "wav"`); supports
//!   `stream: true` SSE with `delta.audio.data` base64 chunks.
//! - `POST /v1/chat/completions/{id}/cancel` — cancel one queued or running request
//! - `GET/POST /v1/projects` — saved projects and version history with --studio-dir DIR
//! - `POST /v1/compositions` — asynchronous studio jobs with --studio-dir DIR
//! - `GET  /health`               — liveness probe
//!
//! Prompt convention in the user message: either a free-form
//! description (first paragraph = caption, rest = lyrics), or marked
//! sections `Caption:` / `Lyrics:`. Extension fields (ignored by
//! strict OpenAI clients, accepted here): `caption`, `lyrics`,
//! `duration`, `seed`, `abc`, `greedy`. `temperature: 0` means greedy.
//!
//! Usage: serve [--host 127.0.0.1] [--port 8000] [--models-root DIR] [--resident [--preload]]

#[path = "serve/studio.rs"]
mod studio;

use mmh3_ace::config::{DecoderConfig, read_json};
use mmh3_ace::engine::SongOptions;
use mmh3_ace::pipeline;
use mmh3_core::json::Value;
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const MODEL_ID: &str = "ace-music-v1-flash";

fn arg_value(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn make_id(prefix: &str) -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let t = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    format!("{prefix}-{:x}{:x}", t ^ (n.wrapping_mul(0x9e3779b97f4a7c15)), n)
}

fn b64_encode(data: &[u8]) -> String {
    const ALPHA: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let b = [chunk[0], *chunk.get(1).unwrap_or(&0), *chunk.get(2).unwrap_or(&0)];
        let n = ((b[0] as u32) << 16) | ((b[1] as u32) << 8) | b[2] as u32;
        out.push(ALPHA[(n >> 18) as usize & 63] as char);
        out.push(ALPHA[(n >> 12) as usize & 63] as char);
        out.push(if chunk.len() > 1 { ALPHA[(n >> 6) as usize & 63] as char } else { '=' });
        out.push(if chunk.len() > 2 { ALPHA[n as usize & 63] as char } else { '=' });
    }
    out
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn wav_header(data_len: u32) -> Vec<u8> {
    let (sample_rate, channels) = (48000u32, 2u16);
    let mut out = Vec::with_capacity(44);
    let byte_rate = sample_rate * channels as u32 * 2;
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&(channels * 2).to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    out
}

// PCM may be ready before the LM determines the true length. Hold only
// that prefix. Once the header is known, emit complete base64 groups.
#[derive(Default)]
struct WavStream {
    pending: Vec<u8>,
    expected: Option<usize>,
    written: usize,
}

impl WavStream {
    fn begin(&mut self, bytes: usize) {
        self.expected = Some(bytes);
        self.pending.splice(..0, wav_header(bytes as u32));
    }

    fn push(&mut self, pcm: &[f32]) {
        for v in pcm {
            let s = (v.clamp(-1.0, 1.0) * 32767.0).round() as i16;
            self.pending.extend_from_slice(&s.to_le_bytes());
        }
        self.written += pcm.len() * 2;
    }

    // A complete base64 group and a complete stereo frame both divide 12.
    fn take_pcm(&mut self) -> Option<Vec<u8>> {
        let end = self.pending.len() / 12 * 12;
        if end == 0 { return None; }
        let tail = self.pending.split_off(end);
        Some(std::mem::replace(&mut self.pending, tail))
    }

    fn take(&mut self, finish: bool) -> Option<Vec<u8>> {
        self.expected?;
        // A paced decoder may still be waiting on its first spectrum.
        // Keep the WAV header with the first playable stereo samples.
        if !finish && self.written == 0 {
            return None;
        }
        let len = if finish {
            self.pending.len()
        } else {
            self.pending.len() / 3 * 3
        };
        if len == 0 {
            return None;
        }
        let tail = self.pending.split_off(len);
        Some(std::mem::replace(&mut self.pending, tail))
    }
}

#[derive(Clone)]
struct GenRequest {
    pcm: bool,
    playback: pipeline::Playback,
    prepare_only: bool,
    music_seed: Option<u64>,
    request_id: Option<String>,
    caption: String,
    lyrics: String,
    duration: Option<f64>,
    seed: u64,
    abc: bool,
    greedy: bool,
    dspark: bool,
    dspark_light: bool,
    temp_override: Option<f64>,
    top_p_override: Option<f64>,
    stream: bool,
    model: String,
}

enum GenEvent {
    Prepared(String),
    Transcript { plan: String },
    Audio(Vec<u8>),
    Done { codes: usize },
    Error(String),
}

struct State {
    studio: Option<studio::Studio>,
    resident: bool,
    root: PathBuf,
    session: Mutex<pipeline::Session>,
    active: Mutex<HashMap<String, pipeline::Cancellation>>,
}

struct RequestGuard<'a> {
    state: &'a State,
    id: String,
    cancel: pipeline::Cancellation,
}

impl Drop for RequestGuard<'_> {
    fn drop(&mut self) {
        self.cancel.cancel();
        self.state.active.lock().unwrap().remove(&self.id);
    }
}

impl State {
    fn acquire(&self, cancel: &pipeline::Cancellation) -> Result<std::sync::MutexGuard<'_, pipeline::Session>, String> {
        loop {
            if cancel.cancelled() { return Err("generation cancelled".into()); }
            match self.session.try_lock() {
                Ok(session) => return Ok(session),
                Err(std::sync::TryLockError::WouldBlock) => std::thread::sleep(Duration::from_millis(25)),
                Err(std::sync::TryLockError::Poisoned(error)) => {
                    let mut session = error.into_inner();
                    *session = pipeline::Session::new(&self.root, self.resident);
                    self.session.clear_poison();
                    return Ok(session);
                }
            }
        }
    }
}

fn run_generation(
    state: &State,
    req: &GenRequest,
    tx: std::sync::mpsc::SyncSender<GenEvent>,
    cancel: pipeline::Cancellation,
) {

    let root = &state.root;
    let go = || -> Result<(), String> {
        // Only the worker holds the model lock. Cancellation and HTTP
        // responses stay available while another request owns the GPU.
        let mut session = state.acquire(&cancel)?;
        let opts = SongOptions {
            arrangement: None,
            caption: req.caption.clone(),
            lyrics: req.lyrics.clone(),
            duration: req.duration,
            abc: req.abc,
            seed: req.seed,
            bpm: None,
            keyscale: None,
            timesignature: None,
            greedy: req.greedy,
            dspark: req.dspark || req.dspark_light,
            temp_override: req.temp_override,
            top_p_override: req.top_p_override,
        };
        let audio = Mutex::new(WavStream::default());
        let send = |ev| {
            if cancel.cancelled() { return Err("generation cancelled".to_owned()); }
            tx.send(ev).map_err(|_| "client disconnected".to_owned())
        };
        if req.prepare_only {
            return send(GenEvent::Prepared(session.prepare(&opts, &cancel)?));
        }
        let cfg = DecoderConfig::parse(&read_json(&root.join("decoder/config.json"))?)?;
        let flush = |wav: &mut WavStream, finish| -> Result<(), String> {
            if (req.stream || finish)
                && let Some(piece) = wav.take(finish)
            {
                send(GenEvent::Audio(piece))?;
            }
            Ok(())
        };
        let latent = session.run(
            &opts,
            req.dspark_light,
            16,
            req.music_seed,
            req.playback,
            &cancel,
            |tokens| {
                let mut wav = audio.lock().unwrap();
                let codes = tokens.codes.len();
                send(GenEvent::Transcript {
                    plan: tokens.plan.clone(),
                })?;
                let len = codes * cfg.samples_per_latent * 4;
                if req.pcm {
                    wav.expected = Some(len);
                    Ok(())
                } else {
                    wav.begin(len);
                    flush(&mut wav, false)
                }
            },
            |pcm| {
                let mut wav = audio.lock().unwrap();
                wav.push(pcm);
                if req.pcm {
                    if let Some(bytes) = wav.take_pcm() { send(GenEvent::Audio(bytes))?; }
                    Ok(())
                } else { flush(&mut wav, false) }
            },
        )?;
        let mut wav = audio.into_inner().unwrap();
        if wav.expected != Some(wav.written) {
            return Err("incomplete PCM stream".into());
        }
        flush(&mut wav, true)?;
        send(GenEvent::Done {
            codes: latent.len() / 128,
        })?;
        Ok(())
    };
    let started = std::time::Instant::now();
    if let Err(e) = go() {
        if cancel.cancelled() && std::env::var_os("MMH3_ACE_PROFILE").is_some() {
            eprintln!("request cancelled, worker released after {:.3}s", started.elapsed().as_secs_f64());
        }
        let _ = tx.send(GenEvent::Error(e));
    }
}

fn parse_gen_request(body: &Value) -> Result<GenRequest, String> {
    let model = body
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or(MODEL_ID)
        .to_owned();
    let mut caption = body.get("caption").and_then(Value::as_str).unwrap_or_default().to_owned();
    let mut lyrics = body.get("lyrics").and_then(Value::as_str).unwrap_or_default().to_owned();
    // Collect user message text.
    let mut user_text = String::new();
    if let Some(msgs) = body.get("messages").and_then(Value::as_array) {
        for m in msgs {
            let role = m.get("role").and_then(Value::as_str).unwrap_or("");
            let mut text = String::new();
            match m.get("content") {
                Some(v) if v.as_str().is_some() => text.push_str(v.as_str().unwrap()),
                Some(v) => {
                    if let Some(parts) = v.as_array() {
                        for part in parts {
                            if let Some(t) = part.get("text").and_then(Value::as_str) {
                                text.push_str(t);
                                text.push('\n');
                            }
                        }
                    }
                }
                None => {}
            }
            if role == "user" {
                if !user_text.is_empty() {
                    user_text.push('\n');
                }
                user_text.push_str(&text);
            }
        }
    }
    if caption.is_empty() && lyrics.is_empty() && !user_text.is_empty() {
        // Prompt convention: [CAPTION] ... [LYRICS] ... sections.
        // Without markers, the whole user text is the caption.
        let mut cap = String::new();
        let mut lyr = String::new();
        let mut mode = 0u8; // 0 caption, 1 lyrics
        for line in user_text.lines() {
            let t = line.trim();
            if t.eq_ignore_ascii_case("[CAPTION]") || t.eq_ignore_ascii_case("Caption:") {
                mode = 0;
            } else if t.eq_ignore_ascii_case("[LYRICS]") || t.eq_ignore_ascii_case("Lyrics:") {
                mode = 1;
            } else if mode == 0 {
                cap.push_str(line);
                cap.push('\n');
            } else {
                lyr.push_str(line);
                lyr.push('\n');
            }
        }
        caption = cap.trim().to_owned();
        lyrics = lyr.trim().to_owned();
    }
    if caption.is_empty() {
        caption = "song".to_owned();
    }
    let temperature = body.get("temperature").and_then(Value::as_f64);
    let greedy = body.get("greedy").and_then(Value::as_bool).unwrap_or(false)
        || temperature == Some(0.0);
    let stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let pcm = body.get("audio").and_then(|v| v.get("format")).and_then(Value::as_str) == Some("pcm16");
    if pcm && !stream { return Err("audio.format pcm16 requires stream=true".into()); }
    let playback = match body.get("audio").and_then(|v| v.get("playback")) {
        None => pipeline::Playback::from(pcm),
        Some(mode) => match (pcm, mode.as_str()) {
            (true, Some("continuous")) => pipeline::Playback::Continuous,
            (true, Some("immediate")) => pipeline::Playback::Immediate,
            _ => return Err("audio.playback requires streaming pcm16 and continuous or immediate".into()),
        },
    };
    let prepare_only = match body.get("prepare_only") {
        None => false,
        Some(v) => v.as_bool().ok_or("prepare_only must be boolean")?,
    };
    if prepare_only && stream { return Err("prepare_only requires stream=false".into()); }
    let request_id = body.get("request_id")
        .map(|v| v.as_str().ok_or("invalid request_id"))
        .transpose()?
        .map(str::to_owned);
    if let Some(id) = &request_id
        && (id.is_empty() || id.len() > 128 || !id.bytes().all(|v| v.is_ascii_alphanumeric() || matches!(v, b'-' | b'_'))) {
        return Err("invalid request_id".into());
    }
    Ok(GenRequest {
        pcm,
        playback,
        prepare_only,
        request_id,
        music_seed: body.get("music_seed").and_then(Value::as_u64),
        caption,
        lyrics,
        duration: body.get("duration").and_then(Value::as_f64),
        seed: body.get("seed").and_then(Value::as_u64).unwrap_or(42),
        abc: body.get("abc").and_then(Value::as_bool).unwrap_or(true),
        greedy,
        dspark_light: body.get("dspark_light").and_then(Value::as_bool).unwrap_or(false),
        dspark: body.get("dspark").and_then(Value::as_bool).unwrap_or(false),
        temp_override: if greedy { None } else { temperature },
        top_p_override: body.get("top_p").and_then(Value::as_f64),
        stream,
        model,
    })
}

fn error_json(message: &str, code: u32) -> (u32, String) {
    let body = format!(
        "{{\"error\":{{\"message\":\"{}\",\"type\":\"server_error\",\"param\":null,\"code\":{}}}}}",
        json_escape(message),
        code
    );
    (code, body)
}

fn model_obj(id: &str) -> String {
    format!(
        "{{\"id\":\"{id}\",\"object\":\"model\",\"created\":{},\"owned_by\":\"mmh3\"}}",
        now_secs()
    )
}

fn write_http(stream: &mut TcpStream, status: u32, content_type: &str, body: &[u8]) {
    let reason = match status {
        200 => "OK",
        202 => "Accepted",
        413 => "Content Too Large",
        429 => "Too Many Requests",
        400 => "Bad Request",
        409 => "Conflict",
        404 => "Not Found",
        500 => "Internal Server Error",
        _ => "OK",
    };
    let head = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(head.as_bytes());
    let _ = stream.write_all(body);
    let _ = stream.flush();
}

fn handle_chat(stream: &mut TcpStream, state: &Arc<State>, body: &[u8]) {
    let parsed = mmh3_core::json::parse(std::str::from_utf8(body).unwrap_or(""));
    let req_value = match parsed {
        Ok(v) => v,
        Err(e) => {
            let (code, b) = error_json(&format!("invalid JSON: {e}"), 400);
            write_http(stream, code, "application/json", b.as_bytes());
            return;
        }
    };
    let req = match parse_gen_request(&req_value) {
        Ok(r) => r,
        Err(e) => {
            let (code, b) = error_json(&e, 400);
            write_http(stream, code, "application/json", b.as_bytes());
            return;
        }
    };
    if req.prepare_only && !state.resident {
        let (code, b) = error_json("prepare_only requires --resident", 400);
        write_http(stream, code, "application/json", b.as_bytes());
        return;
    }
    let id = req.request_id.clone().unwrap_or_else(|| make_id("chatcmpl"));
    let cancel = pipeline::Cancellation::default();
    {
        let mut active = state.active.lock().unwrap();
        if active.contains_key(&id) {
            drop(active);
            let (code, b) = error_json("request already active", 409);
            write_http(stream, code, "application/json", b.as_bytes());
            return;
        }
        active.insert(id.clone(), cancel.clone());
    }
    let _guard = RequestGuard { state, id: id.clone(), cancel: cancel.clone() };
    let (tx, rx) = std::sync::mpsc::sync_channel::<GenEvent>(2);
    let state2 = state.clone();
    let req2 = req.clone();
    let worker_cancel = cancel.clone();
    std::thread::spawn(move || run_generation(&state2, &req2, tx, worker_cancel));
    let created = now_secs();
    let model = if req.model.is_empty() { MODEL_ID.to_owned() } else { req.model.clone() };
    if req.stream {
        let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
        if stream.write_all(head.as_bytes()).is_err() {
            return;
        }
        let chunk = |delta: &str, finish: &str| -> String {
            format!(
                "data: {{\"id\":\"{id}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{delta},\"finish_reason\":{finish}}}]}}\n\n",
                json_escape(&model)
            )
        };
        if stream.write_all(chunk("{\"role\":\"assistant\",\"content\":\"\"}", "null").as_bytes()).is_err() {return;}
        loop {
            if cancel.cancelled() {
                let _ = stream.write_all(chunk("{}", "\"cancelled\"").as_bytes());
                let _ = stream.write_all(b"data: [DONE]\n\n");
                return;
            }
            match rx.recv_timeout(Duration::from_millis(200)) {
                Ok(GenEvent::Prepared(_)) => unreachable!("preparation is non-streaming"),
                Ok(GenEvent::Transcript { plan, .. }) => {
                    let _ = stream.write_all(chunk(&format!("{{\"content\":\"{}\"}}", json_escape(&plan)), "null").as_bytes());
                    let _ = stream.flush();
                }
                Ok(GenEvent::Audio(bytes)) => {
                    for piece in bytes.chunks(48 * 1024) {
                        if cancel.cancelled() {break;}
                        let d = format!("{{\"audio\":{{\"data\":\"{}\"}}}}", b64_encode(piece));
                        if stream.write_all(chunk(&d, "null").as_bytes()).is_err() {
                            return;
                        }
                        let _ = stream.flush();
                    }
                }
                Ok(GenEvent::Done { .. }) => {
                    if cancel.cancelled() { continue; }
                    let _ = stream.write_all(chunk("{}", "\"stop\"").as_bytes());
                    let _ = stream.write_all(b"data: [DONE]\n\n");
                    let _ = stream.flush();
                    return;
                }
                Ok(GenEvent::Error(e)) => {
                    if cancel.cancelled() {continue;}
                    let _ = stream.write_all(
                        chunk(&format!("{{\"content\":\"error: {}\"}}", json_escape(&e)), "\"stop\"").as_bytes(),
                    );
                    let _ = stream.write_all(b"data: [DONE]\n\n");
                    let _ = stream.flush();
                    return;
                }
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    if stream.write_all(b": keepalive\n\n").is_err() {
                        return;
                    }
                    let _ = stream.flush();
                }
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => return,
            }
        }
    } else {
        // Collect the full generation, then one JSON response.
        let mut audio_b64 = String::new();
        let mut transcript = String::new();
        let codes = loop {
            if cancel.cancelled() {
                let (code, b) = error_json("generation cancelled", 409);
                write_http(stream, code, "application/json", b.as_bytes());
                return;
            }
            let ev = match rx.recv_timeout(Duration::from_millis(100)) {
                Ok(v) => v,
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => continue,
                Err(_) => GenEvent::Error("generation worker stopped before completion".into()),
            };
            if cancel.cancelled() { continue; }
            match ev {
                GenEvent::Prepared(plan) => {
                    let b = format!(r#"{{"id":"{id}","prepared":true,"plan":"{}"}}"#, json_escape(&plan));
                    write_http(stream, 200, "application/json", b.as_bytes());
                    return;
                }
                GenEvent::Transcript { plan } => transcript = plan,
                GenEvent::Audio(bytes) => {
                    audio_b64 = b64_encode(&bytes);
                }
                GenEvent::Done { codes } => break codes,
                GenEvent::Error(e) => {
                    let (code, b) = error_json(&e, 500);
                    write_http(stream, code, "application/json", b.as_bytes());
                    return;
                }
            }
        };
        let audio_id = make_id("audio");
        let mut body = String::new();
        body.push_str("{\"id\":\"");
        body.push_str(&id);
        body.push_str("\",\"object\":\"chat.completion\",\"created\":");
        body.push_str(&created.to_string());
        body.push_str(",\"model\":\"");
        body.push_str(&json_escape(&model));
        body.push_str("\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"\",\"audio\":{\"id\":\"");
        body.push_str(&audio_id);
        body.push_str("\",\"expires_at\":");
        body.push_str(&(created + 3600).to_string());
        body.push_str(",\"data\":\"");
        body.push_str(&audio_b64);
        body.push_str("\",\"format\":\"wav\",\"transcript\":\"");
        body.push_str(&json_escape(&transcript));
        body.push_str("\"}},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":0,\"completion_tokens\":");
        body.push_str(&codes.to_string());
        body.push_str(",\"total_tokens\":");
        body.push_str(&codes.to_string());
        body.push_str("}}");
        write_http(stream, 200, "application/json", body.as_bytes());
    }
}

fn read_request(stream: &mut TcpStream) -> Option<(String, String, Vec<u8>)> {
    let mut buf = Vec::new();
    let mut tmp = [0u8; 8192];
    let header_end;
    loop {
        let n = stream.read(&mut tmp).ok()?;
        if n == 0 {
            return None;
        }
        buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = find_subslice(&buf, b"\r\n\r\n") {
            header_end = pos + 4;
            break;
        }
        if buf.len() > 1 << 20 {
            return None;
        }
    }
    let head = String::from_utf8_lossy(&buf[..header_end]).to_owned();
    let mut content_length = 0usize;
    let mut expect_continue = false;
    for line in head.lines() {
        let lower = line.to_lowercase();
        if let Some(v) = lower.strip_prefix("content-length:") {
            content_length = v.trim().parse().unwrap_or(0);
        }
        if lower.starts_with("expect:") && lower.contains("100-continue") {
            expect_continue = true;
        }
    }
    if content_length > 1 << 20 && head.split_whitespace().nth(1).is_some_and(|p|p.starts_with("/v1/compositions") || p.starts_with("/v1/projects")) {
        let (_, body) = error_json("composition request exceeds 1 MiB", 413);
        write_http(stream, 413, "application/json", body.as_bytes());
        return None;
    }
    if expect_continue {
        let _ = stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
        let _ = stream.flush();
    }
    let mut body = buf[header_end..].to_vec();
    while body.len() < content_length {
        let n = stream.read(&mut tmp).ok()?;
        if n == 0 {
            break;
        }
        body.extend_from_slice(&tmp[..n]);
    }
    body.truncate(content_length);
    let mut parts = head.split_whitespace();
    let method = parts.next().unwrap_or("").to_owned();
    let path = parts.next().unwrap_or("/").to_owned();
    Some((method, path, body))
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn handle_client(mut stream: TcpStream, state: Arc<State>) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
    let Some((method, path, body)) = read_request(&mut stream) else {
        return;
    };
    let path_only = path.split('?').next().unwrap_or("/");
    if let Some(studio) = &state.studio
        && studio.handle(&state, &mut stream, &method, path_only, &body)
    {
        return;
    }
    if method == "GET" && path_only == "/v1/models" {
        let body = format!("{{\"object\":\"list\",\"data\":[{}]}}", model_obj(MODEL_ID));
        write_http(&mut stream, 200, "application/json", body.as_bytes());
    } else if method == "GET" && path_only.starts_with("/v1/models/") {
        let id = &path_only["/v1/models/".len()..];
        if id == MODEL_ID {
            write_http(&mut stream, 200, "application/json", model_obj(MODEL_ID).as_bytes());
        } else {
            let (code, b) = error_json("model not found", 404);
            write_http(&mut stream, code, "application/json", b.as_bytes());
        }
    } else if method == "GET" && (path_only == "/health" || path_only == "/") {
        write_http(&mut stream, 200, "application/json", br#"{"status":"ok"}"#);
    } else if method == "POST"
        && let Some(id) = path_only.strip_prefix("/v1/chat/completions/").and_then(|s| s.strip_suffix("/cancel"))
    {
        let cancel = state.active.lock().unwrap().get(id).cloned();
        if let Some(cancel) = cancel {
            cancel.cancel();
            write_http(&mut stream, 200, "application/json", br#"{"cancelled":true}"#);
        } else {
            let (code, b) = error_json("no active request", 404);
            write_http(&mut stream, code, "application/json", b.as_bytes());
        }
    } else if method == "POST" && path_only == "/v1/chat/completions" {
        handle_chat(&mut stream, &state, &body);
    } else {
        let (code, b) = error_json("not found", 404);
        write_http(&mut stream, code, "application/json", b.as_bytes());
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let host = arg_value(&args, "--host").unwrap_or_else(|| "127.0.0.1".to_owned());
    let port: u16 = arg_value(&args, "--port").and_then(|v| v.parse().ok()).unwrap_or(8000);
    let root = PathBuf::from(
        arg_value(&args, "--models-root").unwrap_or_else(|| "ace-music/models".to_owned()),
    );
    let resident = args.iter().any(|s| s == "--resident");
    let mut session = pipeline::Session::new(&root, resident);
    if args.iter().any(|s| s == "--preload") {
        let started = std::time::Instant::now();
        if let Err(e) = session.preload() {
            eprintln!("Cannot preload planning weights: {e}");
            std::process::exit(1);
        }
        eprintln!("LM preload {:.3}s", started.elapsed().as_secs_f64());
    }
    let studio = arg_value(&args, "--studio-dir").map(|path| {
        studio::Studio::open(path.into()).expect("open studio directory")
    });
    let state = Arc::new(State {
        studio,
        resident,
        session: Mutex::new(session),
        root,
        active: Mutex::new(HashMap::new()),
    });
    let listener = TcpListener::bind((host.as_str(), port)).expect("bind HTTP listener");
    eprintln!("ACE Music OpenAI-compatible server listening on http://{host}:{port} (model {MODEL_ID})");
    for stream in listener.incoming() {
        match stream {
            Ok(s) => {
                let st = state.clone();
                std::thread::spawn(move || handle_client(s, st));
            }
            Err(e) => eprintln!("accept error: {e}"),
        }
    }
}

#[cfg(test)]
#[path = "serve/studio_tests.rs"]
mod studio_tests;

#[cfg(test)]
mod tests {
    use super::*;

    pub(super) fn http_state(resident: bool) -> Arc<State> {
        let root = PathBuf::from("/missing");
        Arc::new(State {
            studio: None,
            resident,
            session: Mutex::new(pipeline::Session::new(&root, resident)),
            root,
            active: Mutex::new(HashMap::new()),
        })
    }

    fn post(state: Arc<State>, suffix: &str, body: &str) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        client.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        write!(client, "POST /v1/chat/completions{suffix} HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
        handle_client(listener.accept().unwrap().0, state);
        let mut response = String::new();
        client.read_to_string(&mut response).unwrap();
        response
    }

    #[test]
    fn preparation_rejects_stateless_server_before_loading_models() {
        let response = post(http_state(false), "", r#"{"prepare_only":true}"#);
        assert!(response.starts_with("HTTP/1.1 400"));
        assert!(response.contains("--resident"));
    }

    #[test]
    fn queued_preparation_can_be_cancelled_without_the_model_lock() {
        let state = http_state(true);
        let _busy = state.session.lock().unwrap();
        let request = r#"{"request_id":"prep","prepare_only":true}"#;
        let worker = state.clone();
        let response = std::thread::spawn(move || post(worker, "", request));
        let start = std::time::Instant::now();
        while !state.active.lock().unwrap().contains_key("prep") {
            assert!(start.elapsed() < Duration::from_secs(5));
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(post(state.clone(), "", request).starts_with("HTTP/1.1 409"));
        assert!(post(state.clone(), "/prep/cancel", "").starts_with("HTTP/1.1 200"));
        let stopped = response.join().unwrap();
        assert!(stopped.starts_with("HTTP/1.1 409"));
        assert!(stopped.contains("cancelled"));
        assert!(!stopped.contains("prepared"));
        assert!(post(state.clone(), "/prep/cancel", "").starts_with("HTTP/1.1 404"));
    }

    #[test]
    fn prepare_and_playback_modes_are_explicit() {
        let request = |s| parse_gen_request(&mmh3_core::json::parse(s).unwrap());
        assert!(request(r#"{"prepare_only":true}"#).unwrap().prepare_only);
        assert!(request(r#"{"prepare_only":"false"}"#).is_err());
        assert!(request(r#"{"stream":true,"prepare_only":true}"#).is_err());
        assert!(request(r#"{"stream":true,"audio":{"playback":"continuous"}}"#).is_err());
        assert!(request(r#"{"stream":true,"audio":{"format":"pcm16","playback":"bad"}}"#).is_err());
        let playback = |s| request(s).unwrap().playback;
        assert_eq!(playback("{}"), pipeline::Playback::Wav);
        assert_eq!(playback(r#"{"stream":true,"audio":{"format":"pcm16"}}"#), pipeline::Playback::Immediate);
        assert_eq!(playback(r#"{"stream":true,"audio":{"format":"pcm16","playback":"continuous"}}"#), pipeline::Playback::Continuous);
    }

    #[test]
    fn supplied_request_ids_are_never_silently_replaced() {
        let request = |s: &str| parse_gen_request(&mmh3_core::json::parse(s).unwrap());
        for id in ["123", "{}", "false", "null"] {
            let body = format!(r#"{{"request_id":{id},"stream":true}}"#);
            assert!(matches!(request(&body), Err(e) if e == "invalid request_id"));
        }
        assert!(request("{}").unwrap().request_id.is_none());
        assert_eq!(request(r#"{"request_id":"123"}"#).unwrap().request_id.as_deref(), Some("123"));
    }

    #[test]
    fn preview_is_opt_in_and_frame_aligned() {
        let request = |s| parse_gen_request(&mmh3_core::json::parse(s).unwrap());
        assert!(!request(r#"{"stream":true}"#).unwrap().pcm);
        assert!(request(r#"{"audio":{"format":"pcm16"}}"#).is_err());
        assert!(request(r#"{"request_id":"bad/id"}"#).is_err());
        let req = request(r#"{"request_id":"take-2","music_seed":44,"stream":true,"audio":{"format":"pcm16"}}"#).unwrap();
        assert!(req.pcm);
        assert_eq!(req.music_seed, Some(44));
        let mut audio = WavStream::default();
        audio.push(&[0., 1.]);
        assert!(audio.take_pcm().is_none());
        audio.push(&[0., -1., 1., 0., 1., 0.]);
        let mut bytes = audio.take_pcm().unwrap();
        assert_eq!(bytes.len(), 12);
        audio.expected = Some(16);
        bytes.extend(audio.take(true).unwrap());
        assert_eq!(bytes.len(),16);
        assert_eq!(&bytes[..4], &[0,0,255,127]);
    }

    #[test]
    fn first_audio_event_contains_pcm_when_length_arrives_first() {
        let mut stream = WavStream::default();
        stream.begin(4);
        assert!(stream.take(false).is_none());
        stream.push(&[0.0, 1.0]);
        let mut expected = wav_header(4);
        expected.extend([0, 0, 255, 127]);
        assert_eq!(stream.take(false).unwrap(), expected);
        assert!(stream.take(true).is_none());
    }

    #[test]
    fn streaming_preserves_a_single_wav_even_when_pcm_arrives_first() {
        let mut stream = WavStream::default();
        stream.push(&[0.0, -1.0]);
        assert!(stream.take(false).is_none());
        stream.begin(12);
        let mut chunks = vec![stream.take(false).unwrap()];
        stream.push(&[1.0, 0.0, 0.25, -0.5]);
        chunks.push(stream.take(false).unwrap());
        if let Some(last) = stream.take(true) {
            chunks.push(last);
        }
        let mut expected = wav_header(12);
        for sample in [0i16, -32767, 32767, 0, 8192, -16384] {
            expected.extend(sample.to_le_bytes());
        }
        assert_eq!(chunks.concat(), expected);
        assert_eq!(
            chunks.iter().map(|c| b64_encode(c)).collect::<String>(),
            b64_encode(&expected)
        );
    }
}
