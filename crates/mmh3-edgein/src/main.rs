use anyhow::{Context, Result, bail, ensure};
use mmh3_ace::generate::Rng;
use mmh3_edgein::session::{BLOCK, Event, FRAME, LEAD_BLOCKS, MAX_PLAYBACK_STRIDE, Session};
use serde_json::json;
use std::{
    path::{Path, PathBuf},
    time::Instant,
};

#[derive(Default)]
struct ReplayTimes {
    warmed_up: bool,
    listen_ms: f64,
    frames: usize,
    buffer_ms: f64,
    arrivals_ms: Vec<f64>,
}

impl ReplayTimes {
    fn listen(&mut self, ms: f64, decision: bool) {
        if self.warmed_up && !decision {
            self.listen_ms += ms;
            self.frames += 1;
        }
        self.warmed_up = true;
    }

    fn mean_listen_ms(&self) -> Option<f64> {
        (self.frames > 0).then(|| self.listen_ms / self.frames as f64)
    }

    fn arrival(&mut self, offset: usize, since_first_ms: f64) {
        // At 24 kHz each 24 samples buy one millisecond before this block
        // is needed. A later burst cannot undo an earlier underrun.
        self.buffer_ms = self.buffer_ms.max(since_first_ms - offset as f64 / 24.);
        self.arrivals_ms.push(since_first_ms);
    }

    // Replay measured production intervals against a continuous sample
    // clock. At the lead limit the producer must wait for one free slot
    // before starting the next block. Silence never advances the ACK.
    fn playout(&self, blocks: usize, end_ms: f64) -> (f64, f64) {
        let Some(&start) = self.arrivals_ms.get(blocks - 1) else {
            return (end_ms, 0.);
        };
        let block_ms = BLOCK as f64 / 24.;
        let available = (LEAD_BLOCKS - 1) as f64 * block_ms;
        let mut queued = blocks as f64 * block_ms;
        let mut stalled = 0.;
        for pair in self.arrivals_ms[blocks - 1..].windows(2) {
            let after = queued.min(available) - (pair[1] - pair[0]);
            stalled += (-after).max(0.);
            queued = after.max(0.) + block_ms;
        }
        (start, stalled)
    }
}

// Measurement starts on arrival of the first block and includes finalization.
fn mean_output_ms(ms: f64, samples: usize) -> Option<f64> {
    let blocks = samples / BLOCK;
    (blocks > 1).then(|| ms / (blocks - 1) as f64)
}

fn read_wav(path: &Path) -> Result<Vec<f32>> {
    let mut file = hound::WavReader::open(path)?;
    let spec = file.spec();
    ensure!(
        spec.sample_rate == 16000
            && spec.channels == 1
            && spec.bits_per_sample == 16
            && spec.sample_format == hound::SampleFormat::Int,
        "expected 16 kHz mono PCM16 WAV"
    );
    let mut pcm = file
        .samples::<i16>()
        .map(|x| x.map(|x| x as f32 / 32768.))
        .collect::<Result<Vec<_>, _>>()?;
    ensure!(!pcm.is_empty(), "empty input");
    pcm.resize((pcm.len().div_ceil(FRAME) + 12) * FRAME, 0.);
    Ok(pcm)
}

enum Question<'a> {
    Speech(&'a Path),
    Text(&'a str),
}

fn replay(
    session: &mut Session,
    question: Question<'_>,
    output: &Path,
    duplex: bool,
    prebuffer: usize,
) -> Result<()> {
    let mut times = ReplayTimes::default();
    let start = Instant::now();
    match question {
        Question::Text(text) => {
            for e in session.prompt(text)? {
                if let Event::Control(v) = e {
                    println!("{v}");
                }
            }
        }
        Question::Speech(path) => {
            for frame in read_wav(path)?.chunks_exact(FRAME) {
                let before = Instant::now();
                let events = session.feed(frame, Some(false))?;
                times.listen(
                    before.elapsed().as_secs_f64() * 1000.,
                    events
                        .iter()
                        .any(|e| matches!(e, Event::Control(v) if v["type"] == "decision")),
                );
                for event in events {
                    if let Event::Control(v) = event
                        && v["type"] != "consumed"
                    {
                        println!("{v}");
                    }
                }
                if session.replying() {
                    break;
                }
            }
        }
    }
    ensure!(session.replying(), "no answer triggered");
    let mut samples = vec![];
    let mut first = None;
    let mut playback_frames = 0;
    let mut evaluated = 0;
    let mut vad_skipped = 0;
    let mut deferred = 0;
    let mut playback_listen_ms = 0.;
    let mut overlap_ms = 0.;
    let mut overlap_frames = 0;
    let mut noise = Rng::new(123);
    while session.ready() {
        for event in session.tick()? {
            match event {
                Event::Audio {
                    turn,
                    start: offset,
                    pcm,
                } => {
                    let now = Instant::now();
                    if let Some(origin) = first {
                        times.arrival(offset, now.duration_since(origin).as_secs_f64() * 1000.);
                    } else {
                        times.arrival(offset, 0.);
                        first = Some(now);
                        println!(
                            "{}",
                            json!({"type":"first_audio","seconds":(now-start).as_secs_f64()})
                        );
                    }
                    ensure!(offset == samples.len(), "audio gap");
                    samples.extend(pcm.into_iter().map(to_i16));
                    session.acknowledge(turn, samples.len(), false)?;
                    // Simulate a playback clock. Vary the background so the
                    // rolling encoder sees a fresh 160 ms of input each time.
                    if duplex && samples.len().is_multiple_of(2 * BLOCK) {
                        let frame: [f32; FRAME] = std::array::from_fn(|_| {
                            ((noise.next_f64() * 65.).floor() as f32 - 32.) / 32768.
                        });
                        let before = Instant::now();
                        let events = session.feed(&frame, Some(true))?;
                        playback_listen_ms += before.elapsed().as_secs_f64() * 1000.;
                        overlap_ms += session.last_overlap().as_secs_f64() * 1000.;
                        overlap_frames += usize::from(!session.last_overlap().is_zero());
                        for event in events {
                            if let Event::Control(v) = event {
                                if v["type"] != "consumed" {
                                    println!("{v}");
                                } else if v["vad_skipped"] == true {
                                    vad_skipped += 1;
                                } else if v["state_deferred"] == true {
                                    deferred += 1;
                                } else {
                                    evaluated += 1;
                                }
                            }
                        }
                        ensure!(session.ready(), "reply interrupted during duplex benchmark");
                        playback_frames += 1;
                        ensure!(
                            evaluated + deferred + vad_skipped == playback_frames,
                            "missing or duplicate frame acknowledgement"
                        );
                    }
                }
                Event::Control(v) if v["type"] != "text" => println!("{v}"),
                _ => {}
            }
        }
    }
    ensure!(
        !session.replying() && samples.iter().any(|x| x.unsigned_abs() > 1),
        "incomplete or silent answer"
    );
    let first = first.context("no audio block")?;
    let end_ms = first.elapsed().as_secs_f64() * 1000.;
    let block_ms = mean_output_ms(end_ms, samples.len());
    let (delay, stalled) = times.playout(prebuffer, end_ms);
    let mut writer = hound::WavWriter::create(
        output,
        hound::WavSpec {
            sample_rate: 24000,
            channels: 1,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        },
    )?;
    for &s in &samples {
        writer.write_sample(s)?;
    }
    writer.finalize()?;
    println!(
        "{}",
        json!({
            "type":"saved", "samples":samples.len(), "file":output,
            "elapsed":start.elapsed().as_secs_f64(), "first_audio_s":(first-start).as_secs_f64(),
            "mean_listen_ms":times.mean_listen_ms(), "listen_frames":times.frames,
            "mean_output_block_ms":block_ms, "rtf":block_ms.map(|ms| ms / 80.),
            "playback_input_frames":playback_frames,
            "playback_overlap_ms":overlap_ms,
            "playback_overlap_frames":overlap_frames,
            "state_deferred_frames":deferred,
            "playback_state_frames":evaluated,
            "vad_skipped_frames":vad_skipped, "playback_listen_ms":playback_listen_ms,
            "min_start_buffer_ms":times.buffer_ms,
            "prebuffer_blocks":prebuffer, "prebuffer_delay_ms":delay,
            "immediate_stall_ms":times.playout(1, end_ms).1, "buffered_stall_ms":stalled,
        })
    );
    Ok(())
}

fn to_i16(sample: f32) -> i16 {
    (sample * 32768.).round() as i16
}

fn main() -> Result<()> {
    let mut checkpoint = PathBuf::from("models/edgein");
    let mut output = PathBuf::from("target/edgein-native.wav");
    let mut max_new = 64;
    let mut wav = None;
    let mut prompt = None;
    let mut image = None;
    let mut video = None;
    let mut stdio = false;
    let mut duplex = false;
    let mut playback_vad = false;
    let mut parallel = false;
    let mut playback_stride = None;
    let mut prebuffer = None;
    let mut args = std::env::args_os().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || args.next().context("missing option value");
        match arg.to_str() {
            Some("--checkpoint") => checkpoint = value()?.into(),
            Some("--output") => output = value()?.into(),
            Some("--max-new") => max_new = value()?.to_string_lossy().parse()?,
            Some("--prompt") => {
                prompt = Some(
                    value()?
                        .into_string()
                        .map_err(|_| anyhow::anyhow!("prompt must be UTF-8"))?,
                )
            }
            Some("--image") => image = Some(PathBuf::from(value()?)),
            Some("--video") => video = Some(PathBuf::from(value()?)),
            Some("--wav") => wav = Some(PathBuf::from(value()?)),
            Some("--stdio") => stdio = true,
            Some("--duplex-bench") => duplex = true,
            Some("--playback-vad") => playback_vad = true,
            Some("--parallel-listen") => parallel = true,
            Some("--playback-stride") => {
                playback_stride = Some(value()?.to_string_lossy().parse::<usize>()?)
            }
            Some("--prebuffer-blocks") => {
                prebuffer = Some(value()?.to_string_lossy().parse::<usize>()?)
            }
            Some("--help" | "-h") => {
                println!(
                    "mmh3-edgein (--stdio | --wav INPUT [--duplex-bench] | --prompt TEXT) [--image FILE | --video MP4] [--output OUTPUT] [--parallel-listen] [--playback-vad | --playback-stride 1..={MAX_PLAYBACK_STRIDE}] [--prebuffer-blocks 1..={LEAD_BLOCKS}] [--checkpoint DIR] [--max-new N]"
                );
                return Ok(());
            }
            _ => bail!("unknown option {arg:?}"),
        }
    }
    ensure!(
        [stdio, wav.is_some(), prompt.is_some()]
            .into_iter()
            .filter(|x| *x)
            .count()
            == 1,
        "choose one of --stdio, --wav INPUT or --prompt TEXT"
    );
    ensure!(
        image.is_none() || video.is_none(),
        "choose either --image or --video"
    );
    ensure!(
        !stdio || (image.is_none() && video.is_none()),
        "send visuals via JSON in --stdio mode"
    );
    for path in [&wav, &image, &video].into_iter().flatten() {
        use std::os::unix::fs::MetadataExt;
        let source = path.metadata()?;
        if let Ok(dest) = output.metadata() {
            ensure!(
                (source.dev(), source.ino()) != (dest.dev(), dest.ino()),
                "same input and output"
            );
        }
    }
    ensure!(!duplex || wav.is_some(), "--duplex-bench requires --wav");
    ensure!(
        !playback_vad || stdio || duplex,
        "--playback-vad requires --stdio or --duplex-bench"
    );
    let prebuffer = prebuffer.unwrap_or(if stdio {
        1
    } else if parallel && duplex {
        3
    } else {
        4
    });
    if let Some(n) = playback_stride {
        ensure!(
            stdio || duplex,
            "--playback-stride requires --stdio or --duplex-bench"
        );
        ensure!(
            !playback_vad,
            "--playback-stride and --playback-vad are mutually exclusive"
        );
        ensure!(
            (1..=MAX_PLAYBACK_STRIDE).contains(&n),
            "playback stride must be 1..={MAX_PLAYBACK_STRIDE}"
        );
    }
    ensure!(
        (1..=LEAD_BLOCKS).contains(&prebuffer),
        "prebuffer must be 1..={LEAD_BLOCKS}"
    );
    let mut session = if parallel {
        Session::open_parallel(&checkpoint, max_new)?
    } else {
        Session::open(&checkpoint, max_new)?
    };
    if playback_vad {
        session = session.with_playback_vad();
    } else if let Some(n) = playback_stride {
        session = session.with_playback_stride(n)?;
    }
    let visual_start = Instant::now();
    let has_visual = image.is_some() || video.is_some();
    if let Some(path) = image {
        session.attach_image(&mmh3_edgein::media::load_image(&path)?)?;
    }
    if let Some(path) = video {
        session.attach_video(&mmh3_edgein::media::load_video(&path)?)?;
    }
    if has_visual {
        println!(
            "{}",
            json!({"type":"visual_ready","seconds":visual_start.elapsed().as_secs_f64()})
        );
    }
    if let Some(wav) = wav {
        replay(
            &mut session,
            Question::Speech(&wav),
            &output,
            duplex,
            prebuffer,
        )
    } else if let Some(text) = prompt {
        replay(
            &mut session,
            Question::Text(&text),
            &output,
            false,
            prebuffer,
        )
    } else {
        stream::stream(&mut session.with_prebuffer_blocks(prebuffer)?)
    }
}
mod stream;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_playout_accounts_for_startup_and_late_bursts() {
        let mut times = ReplayTimes::default();
        for (i, ms) in [0., 130., 180., 245., 375., 410.].into_iter().enumerate() {
            times.arrival(i * BLOCK, ms);
        }
        assert_eq!(times.playout(1, 420.), (0., 55.));
        assert_eq!(times.playout(4, 420.), (245., 0.));
        let mut times = ReplayTimes::default();
        for i in 0..8 {
            times.arrival(i * BLOCK, 0.);
        }
        times.arrival(8 * BLOCK, 430.);
        assert_eq!(times.playout(4, 440.), (0., 30.));
        let mut short = ReplayTimes::default();
        short.arrival(0, 0.);
        assert_eq!(short.playout(4, 35.), (35., 0.));
    }

    #[test]
    fn replay_buffer_covers_the_worst_late_block() {
        let mut times = ReplayTimes::default();
        times.arrival(BLOCK, 54.);
        assert_eq!(times.buffer_ms, 0.);
        times.arrival(2 * BLOCK, 205.);
        times.arrival(3 * BLOCK, 238.);
        assert_eq!(times.buffer_ms, 45.);
    }

    #[test]
    fn replay_excludes_warmup_and_decisions() {
        let mut times = ReplayTimes::default();
        times.listen(520., false);
        times.listen(140., false);
        times.listen(160., false);
        times.listen(700., true);
        assert_eq!(times.mean_listen_ms(), Some(150.));
        assert_eq!(mean_output_ms(320., 5 * BLOCK), Some(80.));
        assert_eq!(mean_output_ms(80., BLOCK), None);
        assert_eq!(mean_output_ms(0., 0), None);
        assert_eq!(ReplayTimes::default().mean_listen_ms(), None);
    }
}
