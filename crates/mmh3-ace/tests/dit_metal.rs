//! Metal DiT single-step vs official golden (macOS only).
//! Inputs/outputs from `ace-music/ref_dit.py` (dit_inputs.bin /
//! dit_official.bin); skipped when absent.

#![cfg(target_os = "macos")]

use mmh3_ace::config::{read_json, DitConfig};
use mmh3_ace::dit_metal::DitMetal;
use mmh3_metal::Device;
use std::path::{Path, PathBuf};

fn ace_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("MMH3_ACE_MODELS") {
        // models root is <ace>/models; inputs live in <ace>.
        return PathBuf::from(dir).parent().unwrap().to_path_buf();
    }
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../ace-music")
}

fn cos(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    dot / (na * nb + 1e-12)
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn u32(&mut self) -> u32 {
        let v = u32::from_le_bytes(self.bytes[self.pos..self.pos + 4].try_into().unwrap());
        self.pos += 4;
        v
    }
    fn f32(&mut self) -> f32 {
        let v = f32::from_le_bytes(self.bytes[self.pos..self.pos + 4].try_into().unwrap());
        self.pos += 4;
        v
    }
    fn i64s(&mut self, n: usize) -> Vec<u64> {
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let v = i64::from_le_bytes(self.bytes[self.pos..self.pos + 8].try_into().unwrap());
            self.pos += 8;
            out.push(v as u64);
        }
        out
    }
    fn f32s(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.f32()).collect()
    }
    fn stages(&mut self) -> Vec<Vec<f32>> {
        let n = self.u32() as usize;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let m = self.u32() as usize;
            out.push(self.f32s(m));
        }
        out
    }
}

#[test]
fn metal_dit_step_matches_official_golden() {
    let ace = ace_dir();
    let inputs_path = ace.join("dit_inputs.bin");
    let official_path = ace.join("dit_official.bin");
    if !inputs_path.is_file() || !official_path.is_file() {
        return;
    }
    let models = ace.join("models");
    let bytes = std::fs::read(&inputs_path).unwrap();
    let mut r = Reader { bytes: &bytes, pos: 0 };
    let frames = r.u32() as usize;
    let prompt_len = r.u32() as usize;
    let lyric_len = r.u32() as usize;
    let t = r.f32();
    let codes = r.i64s(frames);
    let prompt_ids = r.i64s(prompt_len);
    let lyric_ids = r.i64s(lyric_len);
    let value = r.f32s(frames * 128);
    let source = r.f32s(frames * 128);

    let official_bytes = std::fs::read(&official_path).unwrap();
    let mut ordr = Reader {
        bytes: &official_bytes,
        pos: 0,
    };
    let official = ordr.stages();
    assert_eq!(official.len(), 3);

    let cfg = DitConfig::parse(&read_json(&models.join("dit/config.json")).unwrap()).unwrap();
    let device = Device::shared().unwrap();
    let int8_path = models.join("dit/weights_int8.safetensors");
    let weights_path = if int8_path.is_file() { int8_path } else { models.join("dit/weights.safetensors") };
    let dit = DitMetal::open(device, &weights_path, cfg).unwrap();

    let prompt_h = dit.encode_text(0, &prompt_ids).unwrap();
    let lyric_h = dit.encode_text(1, &lyric_ids).unwrap();
    let cp = cos(&prompt_h, &official[0]);
    let cl = cos(&lyric_h, &official[1]);
    assert!(cp > 0.999, "prompt_h cos={cp}");
    assert!(cl > 0.999, "lyric_h cos={cl}");

    let mask = vec![1u64; frames];
    let velocity = dit
        .forward(&value, &source, &mask, &codes, t, &prompt_h, &lyric_h)
        .unwrap();
    let cv = cos(&velocity, &official[2]);
    assert!(cv > 0.998, "velocity cos={cv}");
}
