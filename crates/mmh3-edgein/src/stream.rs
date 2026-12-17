//! JSON Lines transport. Keep the blocking reader separate from the Metal
//! owner. A bounded queue applies backpressure while an inference step runs.
use crate::to_i16;
use anyhow::{Context, Result, bail, ensure};
use base64::{Engine, engine::general_purpose::STANDARD};
use mmh3_edgein::media::{MAX_SAMPLES, load_image, load_video};
use mmh3_edgein::session::{Event, FRAME, Session};
use serde_json::{Value, json};
use std::path::PathBuf;
use std::{
    io::{self, BufRead, Read, Write},
    sync::mpsc::{Receiver, RecvTimeoutError, TryRecvError, sync_channel},
    time::Duration,
};

const QUEUE: usize = 32;

enum Attachment {
    Image(PathBuf),
    Video(PathBuf),
    Frames(Vec<(f64, PathBuf)>),
    Clear,
}

impl Attachment {
    fn stage(self, session: &mut Session) -> Result<Vec<Event>> {
        ensure!(
            matches!(self, Self::Clear) || session.can_attach_visual(),
            "attach visuals before starting a turn"
        );
        let count = match self {
            Self::Image(path) => {
                session.attach_image(&load_image(&path)?)?;
                1
            }
            Self::Video(path) => {
                let frames = load_video(&path)?;
                session.attach_video(&frames)?;
                frames.len()
            }
            Self::Frames(paths) => {
                let frames = paths
                    .into_iter()
                    .map(|(t, path)| Ok((t, load_image(&path)?)))
                    .collect::<Result<Vec<_>>>()?;
                session.attach_video(&frames)?;
                frames.len()
            }
            Self::Clear => {
                session.clear_visual();
                0
            }
        };
        Ok(vec![Event::Control(
            json!({"type":"visual_ready","frames":count}),
        )])
    }
}

fn media_path(v: &Value) -> Result<PathBuf> {
    Ok(v["path"]
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .context("missing media path")?
        .into())
}

enum Command {
    Visual(Attachment),
    Camera(f64, image::RgbImage),
    Text(String),
    Input(Vec<f32>, Option<bool>),
    Ack(usize, usize, bool),
    Interrupt,
}

// An ACK may free space while a stop or a microphone frame is already
// waiting behind it. Preserve FIFO order and bound work between ticks.
fn service(
    rx: &Receiver<Result<Command>>,
    first: Result<Command>,
    mut handle: impl FnMut(Result<Command>) -> Result<()>,
) -> Result<()> {
    for cmd in std::iter::once(first).chain(rx.try_iter()).take(QUEUE) {
        let input = matches!(
            cmd,
            Ok(Command::Input(..) | Command::Text(_) | Command::Visual(_))
        );
        handle(cmd)?;
        if input {
            break;
        }
    }
    Ok(())
}

fn parse(line: &[u8]) -> Result<Command> {
    let v: Value = serde_json::from_slice(line)?;
    let packet = v["type"].as_str().context("missing command type")?;
    match packet {
        "camera" => {
            let seconds = v["seconds"]
                .as_f64()
                .filter(|s| s.is_finite() && *s >= 0.)
                .context("invalid timestamp")?;
            let bytes = STANDARD.decode(v["data"].as_str().context("missing camera data")?)?;
            Ok(Command::Camera(
                seconds,
                mmh3_edgein::media::camera_sample(&bytes)?,
            ))
        }
        "image" => Ok(Command::Visual(Attachment::Image(media_path(&v)?))),
        "video" => Ok(Command::Visual(Attachment::Video(media_path(&v)?))),
        "clear_visual" => Ok(Command::Visual(Attachment::Clear)),
        "frames" => {
            let frames = v["frames"]
                .as_array()
                .filter(|f| (1..=MAX_SAMPLES).contains(&f.len()))
                .context("expected 1..=8 frames")?;
            let mut paths = Vec::with_capacity(frames.len());
            let mut last = -1.;
            for f in frames {
                let t = f["seconds"]
                    .as_f64()
                    .filter(|t| t.is_finite() && *t >= 0. && *t > last)
                    .context("expected increasing timestamps")?;
                paths.push((t, media_path(f)?));
                last = t;
            }
            Ok(Command::Visual(Attachment::Frames(paths)))
        }
        "text" => Ok(Command::Text(
            v["text"].as_str().context("missing text")?.to_owned(),
        )),
        "input" => {
            let playing = v
                .get("playing")
                .map(|p| p.as_bool().context("playing must be boolean"))
                .transpose()?;
            let pcm = STANDARD.decode(v["pcm"].as_str().context("missing pcm")?)?;
            ensure!(pcm.len() == FRAME * 2, "expected 2560 PCM16 samples");
            let frame = pcm
                .chunks_exact(2)
                .map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.)
                .collect();
            Ok(Command::Input(frame, playing))
        }
        "ack" | "confirm_stop" => {
            let turn = v["turn"]
                .as_u64()
                .filter(|&n| n > 0)
                .context("invalid turn")? as usize;
            let end = v["sample_end"].as_u64().context("invalid sample_end")? as usize;
            Ok(Command::Ack(turn, end, packet == "confirm_stop"))
        }
        "interrupt" => Ok(Command::Interrupt),
        _ => bail!("unknown command"),
    }
}

fn send(out: &mut impl Write, events: Vec<Event>) -> Result<()> {
    for event in events {
        let v = match event {
            Event::Control(value) => value,
            Event::Audio { turn, start, pcm } => {
                let bytes: Vec<_> = pcm.iter().flat_map(|&s| to_i16(s).to_le_bytes()).collect();
                json!({"type":"audio","turn":turn,"rate":24000,"pcm":STANDARD.encode(bytes),
                       "sample_start":start,"sample_end":start+pcm.len()})
            }
        };
        writeln!(out, "{v}")?;
    }
    out.flush()?;
    Ok(())
}

pub fn stream(session: &mut Session) -> Result<()> {
    let (tx, rx) = sync_channel(QUEUE);
    std::thread::spawn(move || {
        let mut input = io::stdin().lock();
        loop {
            let mut line = Vec::new();
            match (&mut input).take(32769).read_until(b'\n', &mut line) {
                Ok(0) => break,
                Ok(_) if line.len() <= 32768 && line.ends_with(b"\n") => {
                    if tx.send(parse(&line)).is_err() {
                        break;
                    }
                }
                _ => {
                    let _ = tx.send(Err(anyhow::anyhow!("oversized or unterminated command")));
                    break;
                }
            }
        }
    });
    let mut out = io::stdout().lock();
    send(
        &mut out,
        vec![Event::Control(
            json!({"type":"ready","input_rate":16000,"frame_samples":FRAME,"format":"s16le","channels":1}),
        )],
    )?;
    loop {
        let cmd = if session.ready() && !session.can_tick()? {
            match rx.recv_timeout(Duration::from_millis(1)) {
                Ok(c) => Some(c),
                Err(RecvTimeoutError::Timeout) => None,
                Err(RecvTimeoutError::Disconnected) => break,
            }
        } else if session.ready() {
            match rx.try_recv() {
                Ok(c) => Some(c),
                Err(TryRecvError::Empty) => None,
                Err(TryRecvError::Disconnected) => break,
            }
        } else {
            match rx.recv() {
                Ok(c) => Some(c),
                Err(_) => break,
            }
        };
        if let Some(cmd) = cmd {
            service(&rx, cmd, |cmd| {
                let events = match cmd {
                    Ok(Command::Camera(seconds, image)) => {
                        session.push_camera_frame(seconds, image).map(|frames| {
                            vec![Event::Control(
                                json!({"type":"camera_buffered","seconds":seconds,"frames":frames}),
                            )]
                        })
                    }
                    Ok(Command::Visual(input)) => input.stage(session),
                    Ok(Command::Text(text)) => session.prompt(&text),
                    Ok(Command::Input(frame, playing)) => Ok(session.feed(&frame, playing)?),
                    Ok(Command::Interrupt) => Ok(session.interrupt("requested")?),
                    Ok(Command::Ack(turn, end, confirm)) => session.acknowledge(turn, end, confirm),
                    Err(e) => Err(e),
                }
                .unwrap_or_else(|e| {
                    vec![Event::Control(
                        json!({"type":"error","operation":"input","message":e.to_string()}),
                    )]
                });
                send(&mut out, events)
            })?;
        }
        if session.can_tick()? {
            send(&mut out, session.tick()?)?;
            while session.has_pending_output() {
                send(&mut out, session.tick()?)?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pending_controls_precede_generation_and_limit_input_work() {
        let (tx, rx) = sync_channel(5);
        tx.send(Ok(Command::Interrupt)).unwrap();
        tx.send(Ok(Command::Ack(2, 1920, true))).unwrap();
        tx.send(Ok(Command::Input(vec![], None))).unwrap();
        tx.send(Ok(Command::Input(vec![], None))).unwrap();
        let mut order = vec![];
        service(&rx, Ok(Command::Ack(2, 0, false)), |cmd| {
            order.push(match cmd.unwrap() {
                Command::Ack(_, _, false) => "ack",
                Command::Interrupt => "stop",
                Command::Ack(_, _, true) => "confirm",
                Command::Input(..) => "input",
                Command::Text(_) => "text",
                Command::Visual(_) => "visual",
                Command::Camera(..) => "camera",
            });
            Ok(())
        })
        .unwrap();
        assert_eq!(order, ["ack", "stop", "confirm", "input"]);
        assert!(matches!(rx.try_recv(), Ok(Ok(Command::Input(..)))));
    }
    #[test]
    fn visual_and_text_commands() {
        let mut png = std::io::Cursor::new(Vec::new());
        image::RgbImage::new(32, 32)
            .write_to(&mut png, image::ImageFormat::Png)
            .unwrap();
        let line = json!({"type":"camera","seconds":1.25,"data":STANDARD.encode(png.into_inner())})
            .to_string();
        assert!(
            matches!(parse(line.as_bytes()),Ok(Command::Camera(t,img)) if t==1.25 && img.dimensions()==(32,32))
        );
        assert!(
            matches!(parse(br#"{"type":"text","text":"hello"}"#),Ok(Command::Text(t)) if t=="hello")
        );
        assert!(
            matches!(parse(br#"{"type":"frames","frames":[{"seconds":0,"path":"a.png"},{"seconds":0.25,"path":"b.png"}]}"#),Ok(Command::Visual(Attachment::Frames(f))) if f.len()==2)
        );
        for bad in [
            r#"{"type":"image","path":" "}"#,
            r#"{"type":"video"}"#,
            r#"{"type":"frames","frames":[]}"#,
            r#"{"type":"frames","frames":[{"seconds":1,"path":"a"},{"seconds":1,"path":"b"}]}"#,
            r#"{"type":"frames","frames":[{"seconds":-0.1,"path":"a"}]}"#,
        ] {
            assert!(parse(bad.as_bytes()).is_err());
        }
    }

    #[test]
    fn pcm_and_commands() {
        let mut data = vec![0; 2 * FRAME];
        data[..4].copy_from_slice(&[0, 128, 0, 64]);
        let line = json!({"type":"input","pcm":STANDARD.encode(data),"playing":true}).to_string();
        let Command::Input(p, Some(true)) = parse(line.as_bytes()).unwrap() else {
            panic!()
        };
        assert_eq!(p[..2], [-1., 0.5]);
        for bad in [
            r#"{"type":"ack","turn":1,"sample_end":-1}"#,
            r#"{"type":"input","pcm":"AA=="}"#,
            "[]",
            "bad",
        ] {
            assert!(parse(bad.as_bytes()).is_err());
        }
        let mut out = Vec::new();
        send(
            &mut out,
            vec![Event::Audio {
                turn: 1,
                start: 1920,
                pcm: vec![-2., 0., 2.],
            }],
        )
        .unwrap();
        let v: Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(v["sample_end"], 1923);
        assert_eq!(
            STANDARD.decode(v["pcm"].as_str().unwrap()).unwrap(),
            [0, 128, 0, 0, 255, 127]
        );
    }
}
