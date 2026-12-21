//! Read an ACE PCM16 streaming request from stdin. Write raw stereo s16le
//! to stdout and the request ID and playback timing to stderr.
use mmh3_core::json::{Value, parse};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::time::{Duration, Instant};

fn decode(data: &str) -> Result<Vec<u8>, String> {
    let mut pcm = Vec::with_capacity(data.len() / 4 * 3);
    let mut acc = 0u32;
    let mut bits = 0;
    for c in data.bytes().take_while(|&c| c != b'=') {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return Err("bad base64 audio".into()),
        };
        acc = (acc << 6) | u32::from(v);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            pcm.push((acc >> bits) as u8);
        }
    }
    if !pcm.len().is_multiple_of(4) {
        return Err("partial stereo frame".into());
    }
    Ok(pcm)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let addr = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "127.0.0.1:8000".into());
    let mut body = String::new();
    io::stdin().read_to_string(&mut body)?;
    let input = parse(&body)?;
    if input.get("stream").and_then(Value::as_bool) != Some(true)
        || input
            .get("audio")
            .and_then(|v| v.get("format"))
            .and_then(Value::as_str)
            != Some("pcm16")
    {
        return Err("expected stream=true and audio.format=pcm16".into());
    }
    let mut s = TcpStream::connect(&addr)?;
    s.set_read_timeout(Some(Duration::from_secs(60)))?;
    let start = Instant::now();
    write!(
        s,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )?;
    let mut lines = BufReader::new(s).lines();
    let status = lines.next().ok_or("missing HTTP status")??;
    if !status.starts_with("HTTP/1.1 200 ") {
        return Err(status.into());
    }
    let mut out = io::stdout().lock();
    let mut bytes = 0usize;
    let mut first = None;
    let mut continuous = 0f64;
    let mut registered = false;
    let mut min_slack = f64::INFINITY;
    for line in lines {
        let line = line?;
        let Some(event) = line.strip_prefix("data: ") else {
            continue;
        };
        if event == "[DONE]" {
            let first = first.ok_or("no audio")?;
            if min_slack.is_finite() {
                eprintln!("playout_margin={min_slack:.3} stall={:.3}", continuous - first);
            }
            eprintln!(
                "bytes={bytes} first={first:.3} continuous={continuous:.3} total={:.3}",
                start.elapsed().as_secs_f64()
            );
            return Ok(());
        }
        let event = parse(event)?;
        if !registered {
            eprintln!(
                "request_id={}",
                event
                    .get("id")
                    .and_then(Value::as_str)
                    .ok_or("missing id")?
            );
            registered = true;
        }
        let choice = event
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|a| a.first())
            .ok_or("missing choice")?;
        if choice.get("finish_reason").and_then(Value::as_str) == Some("cancelled") {
            return Err("generation cancelled".into());
        }
        let delta = choice.get("delta").ok_or("missing delta")?;
        if let Some(error) = delta
            .get("content")
            .and_then(Value::as_str)
            .filter(|s| s.starts_with("error:"))
        {
            return Err(error.to_owned().into());
        }
        if let Some(data) = delta
            .get("audio")
            .and_then(|a| a.get("data"))
            .and_then(Value::as_str)
        {
            let pcm = decode(data)?;
            let now = start.elapsed().as_secs_f64();
            if let Some(origin) = first {
                // Every packet must arrive before the preceding PCM runs out.
                let deadline = origin + bytes as f64 / 192000.;
                min_slack = min_slack.min(deadline - now);
            } else {
                first = Some(now);
                eprintln!("first_pcm={now:.3}");
            }
            continuous = continuous.max(now - bytes as f64 / 192000.);
            out.write_all(&pcm)?;
            out.flush()?;
            bytes += pcm.len();
        }
    }
    Err("incomplete stream".into())
}

#[cfg(test)]
mod tests {
    #[test]
    fn stereo_frames() {
        assert_eq!(super::decode("AAAAAA==").unwrap(), [0; 4]);
        assert_eq!(
            super::decode("AQIDBAUGBwg=").unwrap(),
            [1, 2, 3, 4, 5, 6, 7, 8]
        );
        assert!(super::decode("AQI=").is_err());
    }
}
