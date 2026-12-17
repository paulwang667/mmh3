//! A simulated playback clock drives the actual JSON Lines binary.
//! The macOS system voice only produces test inputs. All inference uses mmh3.
use anyhow::{Context, Result, ensure};
use base64::{Engine, engine::general_purpose::STANDARD};
use mmh3_edgein::session::{BLOCK, Event, FRAME, Session};
use serde_json::{Value, json};
use std::{
    io::{BufRead, BufReader, Write},
    path::Path,
    process::{ChildStdin, Command, Stdio},
    sync::mpsc,
    time::Duration,
};

fn fixture(text: &str) -> Result<impl Iterator<Item = String>> {
    let file = std::env::temp_dir().join(format!(
        "edgein-samantha-{}-{:?}.wav",
        std::process::id(),
        std::thread::current().id()
    ));
    let status = Command::new("say")
        .args([
            "-v",
            "Samantha",
            "--file-format=WAVE",
            "--data-format=LEI16@16000",
            "-o",
        ])
        .arg(&file)
        .arg(text)
        .status()?;
    ensure!(status.success(), "macOS Samantha voice unavailable");
    let reader = hound::WavReader::open(&file)?;
    let pcm = reader
        .into_samples::<i16>()
        .collect::<Result<Vec<_>, _>>()?;
    ensure!(!pcm.is_empty(), "empty test fixture");
    std::fs::remove_file(file)?;
    let mut bytes: Vec<_> = pcm.iter().flat_map(|x| x.to_le_bytes()).collect();
    bytes.resize((pcm.len().div_ceil(FRAME) + 14) * FRAME * 2, 0);
    Ok(bytes
        .chunks_exact(FRAME * 2)
        .map(|b| STANDARD.encode(b))
        .collect::<Vec<_>>()
        .into_iter())
}

fn feed(
    input: &mut ChildStdin,
    source: &mut dyn Iterator<Item = String>,
    playing: bool,
) -> Result<()> {
    let pcm = source.next().context("end of fixture before decision")?;
    writeln!(
        input,
        "{}",
        json!({"type":"input","playing":playing,"pcm":pcm})
    )?;
    Ok(())
}

#[test]
#[ignore = "requires Apple Metal, EdgeIn weights and macOS Samantha"]
fn interrupt_during_prebuffer_discards_unheard_audio() -> Result<()> {
    prebuffer_stop(false)
}

#[test]
#[ignore = "requires Apple Metal, EdgeIn weights and macOS Samantha"]
fn parallel_interrupt_discards_in_flight_audio() -> Result<()> {
    prebuffer_stop(true)
}

fn prebuffer_stop(parallel: bool) -> Result<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/edgein");
    let mut session = if parallel {
        Session::open_parallel(&root, 32)?
    } else {
        Session::open(&root, 32)?
    }
    .with_prebuffer_blocks(3)?;
    for packet in fixture("What is the capital of France?")? {
        let frame = STANDARD
            .decode(packet)?
            .chunks_exact(2)
            .map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.)
            .collect::<Vec<_>>();
        session.feed(&frame, Some(false))?;
        if session.ready() {
            break;
        }
    }
    assert!(matches!(session.tick()?.as_slice(), [Event::Control(v)] if v["type"] == "text"));
    // The first codec step has generated a block, but it is still local.
    assert!(session.tick()?.is_empty());
    session.prefetch()?;
    session.prefetch()?; // Repeated polls must not allocate another job.
    assert!(session.acknowledge(1, BLOCK, false).is_err());
    let stopped = session.interrupt("requested")?;
    assert!(matches!(stopped.as_slice(), [Event::Control(v)]
        if v["type"] == "stop" && v["played_samples"] == 0 && v["text"] == ""));
    assert!(!session.replying());
    assert!(session.tick()?.is_empty());
    assert!(!session.has_pending_output());
    Ok(())
}

#[test]
#[ignore = "requires Apple Metal, EdgeIn weights and macOS Samantha"]
fn semantic_interruption() -> Result<()> {
    run_interruption(false, 1, false)
}

#[test]
#[ignore = "requires Apple Metal, EdgeIn weights and macOS Samantha"]
fn parallel_semantic_interruption() -> Result<()> {
    run_interruption(false, 1, true)
}

#[test]
#[ignore = "requires Apple Metal, EdgeIn weights and macOS Samantha"]
fn interruption_after_quiet_playback() -> Result<()> {
    run_interruption(true, 1, false)
}

#[test]
#[ignore = "requires Apple Metal, EdgeIn weights and macOS Samantha"]
fn interruption_between_playback_scans() -> Result<()> {
    run_interruption(false, 5, false)
}

fn launch(
    mut command: Command,
    max_new: usize,
) -> Result<(
    std::process::Child,
    ChildStdin,
    mpsc::Receiver<std::io::Result<String>>,
)> {
    let mut child = command
        .current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."))
        .args(["--stdio", "--max-new"])
        .arg(max_new.to_string())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    let input = child.stdin.take().unwrap();
    let output = child.stdout.take().unwrap();
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        for line in BufReader::new(output).lines() {
            if tx.send(line).is_err() {
                break;
            }
        }
    });
    Ok((child, input, rx))
}

fn run_interruption(vad: bool, stride: usize, parallel: bool) -> Result<()> {
    let mut first = fixture("What is the capital of France?")?;
    let mut second = fixture("Wait, stop! What is the capital of Japan instead?")?;
    // Start the interruption immediately after a scan, maximizing the
    // delay before the next complete window in strided playback.
    let mut background = if vad { 6 } else { usize::from(stride > 1) };
    let mut skipped = 0;
    let mut deferred = 0;
    let mut command = Command::new(env!("CARGO_BIN_EXE_mmh3-edgein"));
    if parallel {
        command.arg("--parallel-listen");
    }
    if vad {
        command.args(["--playback-vad", "--prebuffer-blocks", "4"]);
    } else if stride > 1 {
        command.args([
            "--playback-stride",
            &stride.to_string(),
            "--prebuffer-blocks",
            "5",
        ]);
    }
    let (mut child, mut input, rx) = launch(command, 40)?;
    let mut offsets = [0; 3];
    let mut ack = 0;
    let mut speaking = false;
    let mut stopped = false;
    let mut yielded = false;
    let mut stopping = false;
    let mut recovered = false;
    loop {
        let line = rx
            .recv_timeout(Duration::from_secs(90))
            .context("missing voice event")??;
        let e: Value = serde_json::from_str(&line)?;
        let turn = e["turn"].as_u64().unwrap_or(0) as usize;
        let kind = e["type"].as_str().unwrap();
        if !matches!(kind, "audio" | "consumed" | "text") {
            eprintln!("{line}");
        }
        match kind {
            "ready" => writeln!(input, "bad-json")?,
            "error" if !recovered && e["operation"] == "input" => {
                recovered = true;
                feed(&mut input, &mut first, false)?;
            }
            "error" => anyhow::bail!("{line}"),
            "consumed" if e["vad_skipped"] == true => {
                assert!(vad && speaking && !stopped);
                skipped += 1;
            }
            "consumed" if e["state_deferred"] == true => {
                assert!(stride > 1 && !vad && speaking && !stopped);
                deferred += 1;
            }
            "consumed" if !speaking => {
                if stopped {
                    feed(&mut input, &mut second, false)?;
                } else {
                    feed(&mut input, &mut first, false)?;
                }
            }
            "start" => speaking = true,
            "decision" if e["action"] == "yield" => {
                assert_eq!(e["playback"], true);
                assert_eq!(background, 0);
                if vad {
                    assert!(skipped > 0 && skipped <= 6);
                } else if stride > 1 {
                    assert!(deferred >= stride - 1);
                    assert_eq!(skipped, 0);
                }
                yielded = true;
            }
            "audio" => {
                assert!(!stopping || turn == 2, "audio after stop request");
                assert_eq!(e["rate"], 24000);
                assert_eq!(e["sample_start"], offsets[turn]);
                let bytes = STANDARD.decode(e["pcm"].as_str().unwrap())?;
                assert_eq!(bytes.len(), BLOCK * 2);
                offsets[turn] += BLOCK;
                assert_eq!(e["sample_end"], offsets[turn]);
                if turn == 1
                    && !stopping
                    && offsets[1] >= 6 * BLOCK
                    && offsets[1] % (2 * BLOCK) == 0
                {
                    ack = offsets[1] - 4 * BLOCK;
                    writeln!(input, "{}", json!({"type":"ack","turn":1,"sample_end":ack}))?;
                    if background > 0 {
                        background -= 1;
                        let silence = STANDARD.encode([0; FRAME * 2]);
                        feed(&mut input, &mut std::iter::once(silence), true)?;
                    } else {
                        feed(&mut input, &mut second, true)?;
                    }
                } else if turn == 2 {
                    writeln!(
                        input,
                        "{}",
                        json!({"type":"ack","turn":2,"sample_end":offsets[2]})
                    )?;
                }
            }
            "stop_requested" => {
                assert_eq!(e["reason"], "yield");
                assert!(yielded);
                stopping = true;
                writeln!(
                    input,
                    "{}",
                    json!({"type":"confirm_stop","turn":1,"sample_end":ack})
                )?;
            }
            "stop" => {
                assert!(stopping && ack > 0 && ack < offsets[1]);
                assert_eq!(e["played_samples"], ack);
                stopped = true;
                speaking = false;
                feed(&mut input, &mut second, false)?;
            }
            "end" => {
                assert!(stopped && recovered && turn == 2 && offsets[2] > 0);
                assert_eq!(e["played_samples"], offsets[2]);
                assert!(e["text"].as_str().unwrap().to_lowercase().contains("tokyo"));
                break;
            }
            _ => {}
        }
    }
    drop(input);
    assert!(child.wait()?.success());
    Ok(())
}

/// Drive real stdin/stdout with independent 80 ms speaker and 160 ms
/// microphone deadlines. Timing is reported, never asserted on a shared host.
#[test]
#[ignore = "requires Apple Metal, EdgeIn weights and macOS Samantha"]
fn playback_wall_clock() -> Result<()> {
    clocked(false)
}

#[test]
#[ignore = "requires Apple Metal, EdgeIn weights and macOS Samantha"]
fn parallel_playback_wall_clock() -> Result<()> {
    clocked(true)
}

fn clocked(parallel: bool) -> Result<()> {
    use std::{collections::VecDeque, time::Instant};
    const STEP: Duration = Duration::from_millis(80);
    let (question, max_new) = if std::env::var("EDGEIN_CLOCK_LONG").as_deref() == Ok("1") {
        (
            "Tell me a long bedtime story about a brave little fox who visits Paris.",
            96,
        )
    } else {
        ("What is the capital of France?", 40)
    };
    let mut source = fixture(question)?;
    let stride = if parallel {
        "1".to_string()
    } else {
        std::env::var("EDGEIN_CLOCK_STRIDE").unwrap_or_else(|_| "5".into())
    };
    let mut cmd = Command::new(
        std::env::var_os("EDGEIN_CLOCK_BINARY")
            .unwrap_or_else(|| env!("CARGO_BIN_EXE_mmh3-edgein").into()),
    );
    let video = std::env::var_os("EDGEIN_CLOCK_VIDEO").map(std::path::PathBuf::from);
    if parallel {
        cmd.arg("--parallel-listen");
    }
    let prebuffer = std::env::var("EDGEIN_CLOCK_PREBUFFER")
        .unwrap_or_else(|_| if parallel { "3" } else { "5" }.into());
    cmd.args([
        "--playback-stride",
        &stride,
        "--prebuffer-blocks",
        &prebuffer,
    ]);
    let (mut child, mut input, rx) = launch(cmd, max_new)?;
    let mut noise = mmh3_ace::generate::Rng::new(123);
    let mut deadlines = VecDeque::<Instant>::new();
    let mut mic_due = None;
    let mut end = None;
    let mut stalls = Duration::ZERO;
    let mut worst_gap = Duration::ZERO;
    let mut gaps = 0;
    let mut max_lag = Duration::ZERO;
    let mut mic_start = None;
    let mut first_frame = None;
    let mut durations = Vec::new();
    let mut late = 0;
    let mut played = 0;
    let mut emitted = 0;
    let mut frames = 0;
    let mut deferred = 0;
    let mut reply_start = None;
    let mut first_delivery = None;
    let mut replying = false;
    let mut waiting = false;
    let mut played_since_input = false;
    let mut finished = false;
    let deadline = Instant::now() + Duration::from_secs(120);
    loop {
        let now = Instant::now();
        ensure!(now < deadline, "clocked playback timed out");
        while deadlines.front().is_some_and(|&at| at <= now) {
            deadlines.pop_front();
            played += BLOCK;
            played_since_input = true;
            writeln!(
                input,
                "{}",
                json!({"type":"ack","turn":1,"sample_end":played})
            )?;
        }
        // The last ACK and a 160 ms microphone deadline can coincide. The
        // binary may send end before consumed for that last frame. Drain the
        // actual response and count its latency before checking coverage.
        if finished && !waiting && mic_due > end {
            break;
        }
        if !waiting
            && let Some(at) = mic_due
            && at <= now
        {
            max_lag = max_lag.max(now.duration_since(at));
            let pcm: Vec<_> = (0..FRAME)
                .flat_map(|_| ((noise.next_f64() * 65.).floor() as i16 - 32).to_le_bytes())
                .collect();
            let playing = played_since_input || !deadlines.is_empty();
            feed(
                &mut input,
                &mut std::iter::once(STANDARD.encode(pcm)),
                playing,
            )?;
            played_since_input = false;
            mic_start = Some(now);
            waiting = true;
            mic_due = Some(at + 2 * STEP);
        }
        let next = deadlines
            .front()
            .copied()
            .into_iter()
            .chain(mic_due.filter(|_| !waiting))
            .min()
            .unwrap_or(deadline);
        let line = match rx.recv_timeout(next.saturating_duration_since(Instant::now())) {
            Ok(line) => line?,
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(e) => return Err(e.into()),
        };
        let event: Value = serde_json::from_str(&line)?;
        match event["type"].as_str().unwrap() {
            "ready" if video.is_some() => {
                writeln!(input, "{}", json!({"type":"video","path":video}))?
            }
            "ready" | "visual_ready" => feed(&mut input, &mut source, false)?,
            "start" => {
                replying = true;
                reply_start = Some(Instant::now());
            }
            "consumed" if !replying => feed(&mut input, &mut source, false)?,
            "consumed" if waiting => {
                assert_ne!(event["vad_skipped"], true);
                if stride == "1" {
                    assert_ne!(event["state_deferred"], true);
                }
                let now = Instant::now();
                durations.push(now.duration_since(mic_start.take().unwrap()));
                let frame = event["frame"].as_u64().context("missing frame number")? as usize;
                assert_eq!(frame, *first_frame.get_or_insert(frame) + frames);
                if now > mic_due.unwrap() {
                    eprintln!(
                        "late input #{} by {:?} after {} played blocks",
                        frames + 1,
                        now - mic_due.unwrap(),
                        played / BLOCK
                    );
                    late += 1;
                }
                frames += 1;
                deferred += usize::from(event["state_deferred"] == true);
                waiting = false;
            }
            "audio" => {
                assert_eq!(event["sample_start"], emitted);
                emitted += BLOCK;
                assert!(emitted - played <= 6 * BLOCK);
                let now = Instant::now();
                if emitted == BLOCK {
                    first_delivery =
                        Some(now.duration_since(reply_start.context("audio before start")?));
                }
                mic_due.get_or_insert(now + 2 * STEP);
                let previous = end.unwrap_or(now);
                let gap = now.saturating_duration_since(previous);
                if !gap.is_zero() {
                    gaps += 1;
                    worst_gap = worst_gap.max(gap);
                    stalls += gap;
                    eprintln!(
                        "gap before block {} after {frames} classifications: {gap:?}",
                        emitted / BLOCK
                    );
                }
                let finish = now.max(previous) + STEP;
                deadlines.push_back(finish);
                end = Some(finish);
            }
            "error" | "stop_requested" | "stop" => anyhow::bail!("{line}"),
            "end" => {
                assert_eq!(played, emitted);
                assert_eq!(event["played_samples"], played);
                finished = true;
            }
            _ => {}
        }
    }
    ensure!(
        frames > 0 && frames > deferred,
        "no playback classifications"
    );
    durations.sort_unstable();
    let p95 = durations[(frames * 95).div_ceil(100) - 1];
    let delivery = first_delivery.context("missing first audio")?;
    let due = (stalls + STEP * (played / BLOCK) as u32).as_millis() / 160;
    eprintln!(
        "parallel={parallel} stride={stride} prebuffer={prebuffer} first_delivery={delivery:?} played={played} frames={frames} due={due} deferred={deferred} gaps={stalls:?} count={gaps} worst={worst_gap:?} max_input_lag={max_lag:?} p95={p95:?} late={late}"
    );
    ensure!(frames >= due as usize, "unprocessed microphone frames");
    drop(input);
    assert!(child.wait()?.success());
    Ok(())
}

#[test]
#[ignore = "requires Apple Metal and EdgeIn weights"]
fn visual_turns_share_the_voice_protocol() -> Result<()> {
    use image::{Rgb, RgbImage};
    let dir = std::env::temp_dir().join(format!("edgein-visual-{}", std::process::id()));
    std::fs::create_dir(&dir)?;
    let red = dir.join("red.png");
    let blue = dir.join("blue.jpg");
    RgbImage::from_pixel(256, 256, Rgb([255, 0, 0])).save(&red)?;
    RgbImage::from_pixel(256, 256, Rgb([0, 0, 255])).save(&blue)?;
    let mut command = Command::new(env!("CARGO_BIN_EXE_mmh3-edgein"));
    command.arg("--parallel-listen");
    let (mut child, mut input, rx) = launch(command, 40)?;
    let read = || -> Result<Value> {
        let line = rx.recv_timeout(Duration::from_secs(90))??;
        Ok(serde_json::from_str(&line)?)
    };
    assert_eq!(read()?["type"], "ready");
    let sample = STANDARD.encode(std::fs::read(&blue)?);
    writeln!(input, "{}", json!({"type":"image","path":red}))?;
    assert_eq!(read()?["type"], "visual_ready");
    for (index, color) in ["红", "蓝"].into_iter().enumerate() {
        // A rejected prompt must leave the staged picture available.
        writeln!(input, "{}", json!({"type":"text","text":"<|im_end|>"}))?;
        assert_eq!(read()?["type"], "error");
        writeln!(
            input,
            "{}",
            json!({"type":"text","text":"这张图片是什么颜色？请只回答颜色名称。"})
        )?;
        let first = read()?;
        assert_eq!(first["type"], "start");
        assert_eq!(first["turn"], index + 1);
        let mut offset = 0;
        let mut audible = false;
        let mut buffered = false;
        let mut cumulative = String::new();
        loop {
            let e = read()?;
            match e["type"].as_str() {
                Some("text") => cumulative = e["text"].as_str().unwrap().into(),
                Some("audio") => {
                    if index == 0 && offset == 0 {
                        // A camera sample arriving during red playback belongs to the next turn.
                        writeln!(
                            input,
                            "{}",
                            json!({"type":"camera","seconds":0.5,"data":sample})
                        )?;
                    }
                    assert_eq!(e["rate"], 24000);
                    assert_eq!(e["sample_start"], offset);
                    let bytes = STANDARD.decode(e["pcm"].as_str().unwrap())?;
                    assert_eq!(bytes.len(), BLOCK * 2);
                    audible |= bytes
                        .chunks_exact(2)
                        .any(|p| i16::from_le_bytes([p[0], p[1]]).unsigned_abs() > 1);
                    offset += BLOCK;
                    writeln!(
                        input,
                        "{}",
                        json!({"type":"ack","turn":index+1,"sample_end":offset})
                    )?;
                }
                Some("end") => {
                    eprintln!("{e}");
                    assert_eq!(e["played_samples"], offset);
                    assert_eq!(buffered, index == 0);
                    assert!(audible && cumulative.contains(color), "{cumulative}");
                    assert_eq!(e["text"], cumulative);
                    break;
                }
                Some("camera_buffered") => {
                    assert_eq!(e["frames"], 1);
                    buffered = true;
                }
                _ => anyhow::bail!("unexpected event {e}"),
            }
        }
    }
    writeln!(
        input,
        "{}",
        json!({"type":"frames","frames":[{"path":red,"seconds":0.},{"path":blue,"seconds":0.5}]})
    )?;
    assert_eq!(read()?["frames"], 2);
    writeln!(input, "{}", json!({"type":"clear_visual"}))?;
    assert_eq!(read()?["frames"], 0);
    // Start a complete camera pair while the microphone is being evaluated.
    for i in 0..2 {
        writeln!(
            input,
            "{}",
            json!({"type":"camera","seconds":i,"data":sample})
        )?;
        assert_eq!(read()?["frames"], i + 1);
    }
    for i in 0..4 {
        let mut bytes = vec![0u8; FRAME * 2];
        bytes[0] = i;
        writeln!(
            input,
            "{}",
            json!({"type":"input","playing":false,"pcm":STANDARD.encode(bytes)})
        )?;
        let event = read()?;
        assert_eq!(event["type"], "consumed");
        assert_eq!(event["frame"], i);
        assert_ne!(event["state_deferred"], true);
        assert_ne!(event["vad_skipped"], true);
    }
    writeln!(
        input,
        "{}",
        json!({"type":"text","text":"请只说出这张图的颜色。"})
    )?;
    assert_eq!(read()?["type"], "start");
    let mut answer = String::new();
    loop {
        let e = read()?;
        match e["type"].as_str() {
            Some("audio") => writeln!(
                input,
                "{}",
                json!({"type":"ack","turn":3,"sample_end":e["sample_end"]})
            )?,
            Some("text") => answer = e["text"].as_str().unwrap().to_owned(),
            Some("end") => {
                assert!(answer.contains("蓝"), "{answer}");
                break;
            }
            _ => anyhow::bail!("unexpected camera turn event {e}"),
        }
    }
    drop(input);
    ensure!(child.wait()?.success(), "stream failed");
    std::fs::remove_file(red)?;
    std::fs::remove_file(blue)?;
    std::fs::remove_dir(dir)?;
    Ok(())
}
