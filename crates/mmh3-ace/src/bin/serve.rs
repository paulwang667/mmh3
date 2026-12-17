//! OpenAI-compatible HTTP service for the ACE Music engine.
//!
//! Endpoints:
//! - `GET  /v1/models`            — model list (ace-music-v1-flash)
//! - `GET  /v1/models/{id}`       — single model
//! - `POST /v1/chat/completions`  — chat completion with audio output
//!   (`modalities: ["text","audio"]`, `audio.format: "wav"`); supports
//!   `stream: true` SSE with `delta.audio.data` base64 chunks.
//! - `GET  /health`               — liveness probe
//!
//! Prompt convention in the user message: either a free-form
//! description (first paragraph = caption, rest = lyrics), or marked
//! sections `Caption:` / `Lyrics:`. Extension fields (ignored by
//! strict OpenAI clients, accepted here): `caption`, `lyrics`,
//! `duration`, `seed`, `abc`, `greedy`. `temperature: 0` means greedy.
//!
//! Usage: serve [--host 127.0.0.1] [--port 8000] [--models-root DIR]

use mmh3_ace::config::{read_json, DecoderConfig, DitConfig, LmTextConfig, LoopConfig};
use mmh3_ace::decoder_metal::SpecDecoderMetal;
use mmh3_ace::dit_metal::DitMetal;
use mmh3_ace::engine::{generate_tokens, render_windows, Condition, SongOptions};
use mmh3_ace::lm_metal::LmMetal;
use mmh3_ace::text::{format_condition_texts, load_hf_tokenizer};
use mmh3_ace::weights::WeightFile;
use mmh3_core::json::Value;
use mmh3_metal::Device;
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

fn wav_bytes(interleaved: &[f32], sample_rate: u32, channels: u16) -> Vec<u8> {
    let mut out = Vec::with_capacity(44 + interleaved.len() * 2);
    let data_len = (interleaved.len() * 2) as u32;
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
    for v in interleaved {
        let s = (v.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

fn dit_language(planned: &Option<String>, lyrics: &str) -> String {
    const KNOWN: [&str; 12] = [
        "en", "zh", "yue", "ja", "ko", "es", "fr", "de", "it", "pt", "ru", "ar",
    ];
    if let Some(l) = planned {
        let l = l.trim().to_lowercase();
        if KNOWN.contains(&l.as_str()) {
            return l;
        }
    }
    if lyrics.chars().any(|c| ('\u{4e00}'..='\u{9fff}').contains(&c)) {
        "zh".to_owned()
    } else if lyrics.chars().any(|c| c.is_alphabetic()) {
        "en".to_owned()
    } else {
        "zxx".to_owned()
    }
}

struct GenRequest {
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
    Transcript { plan: String, codes: usize },
    Audio(Vec<u8>),
    Done { codes: usize },
    Error(String),
}

struct State {
    root: PathBuf,
    gen_lock: Mutex<()>,
}

fn run_generation(
    state: &State,
    req: &GenRequest,
    tx: std::sync::mpsc::Sender<GenEvent>,
) {
    let _guard = state.gen_lock.lock().unwrap();
    let root = &state.root;
    let go = || -> Result<(), String> {
        let device = Device::shared().map_err(|e| e.to_string())?;
        let lm_cfg = LmTextConfig::parse(&read_json(&root.join("lm/config.json")).unwrap()).unwrap();
        let loop_cfg = LoopConfig::parse(&read_json(&root.join("lm/loop/config.json")).unwrap()).unwrap();
        let lm_tok = load_hf_tokenizer(&root.join("lm/tokenizer.json")).unwrap();
        let opts = SongOptions {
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
        let tokens = {
            let mut lm = LmMetal::open(
                device.clone(),
                &root.join("lm/model.safetensors"),
                lm_cfg.clone(),
                &loop_cfg,
                loop_cfg.depth,
            )
            .map_err(|e| e.to_string())?;
            let bounds = lm_cfg.music_token_range();
            let mut drafter = if opts.dspark {
                let light = req.dspark_light;
                use mmh3_ace::drafter_metal::DrafterMetal;
                let open = if light { DrafterMetal::open_light } else { DrafterMetal::open };
                Some(
                    open(
                        device.clone(),
                        &root.join("drafter/model.safetensors"),
                        &root.join("lm/model.safetensors"),
                    )
                    .map_err(|e| e.to_string())?,
                )
            } else {
                None
            };
            generate_tokens(&mut lm, drafter.as_mut(), &lm_tok, bounds, &opts)
                .map_err(|e| e.to_string())?
        };
        let codes_n = tokens.codes.len();
        let _ = tx.send(GenEvent::Transcript {
            plan: tokens.plan.clone(),
            codes: codes_n,
        });
        // DiT render
        let dit_cfg = DitConfig::parse(&read_json(&root.join("dit/config.json")).unwrap()).unwrap();
        let dit_tok = load_hf_tokenizer(&root.join("dit/tokenizer/tokenizer.json")).unwrap();
        let c: &Condition = &tokens.condition;
        let language = dit_language(&c.language, &c.lyrics);
        let (prompt_text, lyric_text) = format_condition_texts(
            &c.caption,
            &c.lyrics,
            c.bpm.as_deref(),
            c.timesignature.as_deref(),
            c.keyscale.as_deref(),
            c.duration_seconds,
            &language,
        );
        let mut prompt_ids: Vec<u64> = dit_tok.encode(&prompt_text).iter().map(|&i| i as u64).collect();
        prompt_ids.truncate(512);
        let mut lyric_ids: Vec<u64> = dit_tok.encode(&lyric_text).iter().map(|&i| i as u64).collect();
        lyric_ids.truncate(2048);
        let latent = {
            let int8 = root.join("dit/weights_int8.safetensors");
            let dit_path = if int8.is_file() { int8 } else { root.join("dit/weights.safetensors") };
            let dit = DitMetal::open(device.clone(), &dit_path, dit_cfg.clone()).map_err(|e| e.to_string())?;
            let prompt_h = dit.encode_text(0, &prompt_ids).map_err(|e| e.to_string())?;
            let lyric_h = dit.encode_text(1, &lyric_ids).map_err(|e| e.to_string())?;
            let dw = WeightFile::open(&dit_path).map_err(|e| e.to_string())?;
            let silence = dw.f32_tensor("silence_latents").map_err(|e| e.to_string())?;
            render_windows(&dit, &tokens.codes, &silence, &prompt_h, &lyric_h, req.seed, 16, dit_cfg.sampler.shift as f32)
                .map_err(|e| e.to_string())?
        };
        // Decode
        let dec_cfg = DecoderConfig::parse(&read_json(&root.join("decoder/config.json")).unwrap()).unwrap();
        let decoder = SpecDecoderMetal::open(
            device.clone(),
            &root.join("decoder/weights.safetensors"),
            dec_cfg.width,
            dec_cfg.chunk_frames,
            dec_cfg.chunk_overlap,
            dec_cfg.samples_per_latent,
        )
        .map_err(|e| e.to_string())?;
        let wav = decoder.decode(&latent).map_err(|e| e.to_string())?;
        let _ = tx.send(GenEvent::Audio(wav_bytes(&wav, 48000, 2)));
        let _ = tx.send(GenEvent::Done { codes: codes_n });
        Ok(())
    };
    if let Err(e) = go() {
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
    Ok(GenRequest {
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
        stream: body.get("stream").and_then(Value::as_bool).unwrap_or(false),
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
        400 => "Bad Request",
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
    let (tx, rx) = std::sync::mpsc::channel::<GenEvent>();
    let state2 = state.clone();
    let req2 = GenRequest {
        caption: req.caption.clone(),
        lyrics: req.lyrics.clone(),
        duration: req.duration,
        seed: req.seed,
        abc: req.abc,
        greedy: req.greedy,
        dspark: req.dspark,
        dspark_light: req.dspark_light,
        temp_override: req.temp_override,
        top_p_override: req.top_p_override,
        stream: req.stream,
        model: req.model.clone(),
    };
    std::thread::spawn(move || run_generation(&state2, &req2, tx));
    let id = make_id("chatcmpl");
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
        let _ = stream.write_all(chunk("{\"role\":\"assistant\",\"content\":\"\"}", "null").as_bytes());
        let _ = stream.flush();
        loop {
            match rx.recv_timeout(Duration::from_secs(5)) {
                Ok(GenEvent::Transcript { plan, .. }) => {
                    let _ = stream.write_all(chunk(&format!("{{\"content\":\"{}\"}}", json_escape(&plan)), "null").as_bytes());
                    let _ = stream.flush();
                }
                Ok(GenEvent::Audio(bytes)) => {
                    for piece in bytes.chunks(48 * 1024) {
                        let d = format!("{{\"audio\":{{\"data\":\"{}\"}}}}", b64_encode(piece));
                        if stream.write_all(chunk(&d, "null").as_bytes()).is_err() {
                            return;
                        }
                        let _ = stream.flush();
                    }
                }
                Ok(GenEvent::Done { .. }) => {
                    let _ = stream.write_all(chunk("{}", "\"stop\"").as_bytes());
                    let _ = stream.write_all(b"data: [DONE]\n\n");
                    let _ = stream.flush();
                    return;
                }
                Ok(GenEvent::Error(e)) => {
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
        let mut codes = 0usize;
        let mut err_msg: Option<String> = None;
        for ev in rx.iter() {
            match ev {
                GenEvent::Transcript { plan, codes: n } => {
                    transcript = plan;
                    codes = n;
                }
                GenEvent::Audio(bytes) => {
                    audio_b64 = b64_encode(&bytes);
                }
                GenEvent::Done { codes: n } => codes = n,
                GenEvent::Error(e) => err_msg = Some(e),
            }
        }
        if let Some(e) = err_msg {
            let (code, b) = error_json(&e, 500);
            write_http(stream, code, "application/json", b.as_bytes());
            return;
        }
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
    let Some((method, path, body)) = read_request(&mut stream) else {
        return;
    };
    let path_only = path.split('?').next().unwrap_or("/");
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
    let state = Arc::new(State {
        root,
        gen_lock: Mutex::new(()),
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
