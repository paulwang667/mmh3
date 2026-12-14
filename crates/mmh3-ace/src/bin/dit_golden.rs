//! DiT single-step golden probe: reads the shared input binary
//! produced by `ace-music/ref_dit.py`, runs encoders + one flow
//! forward, dumps [prompt_h, lyric_h, velocity] stages binary.

use mmh3_ace::config::{read_json, DitConfig};
use mmh3_ace::dit_cpu::{encode_text, DitModel, TowerDims};
use mmh3_ace::weights::WeightFile;
use std::path::PathBuf;

fn arg_value(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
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
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(self.f32());
        }
        out
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let models = PathBuf::from(arg_value(&args, "--models").expect("--models required"));
    let inputs_path = arg_value(&args, "--inputs").expect("--inputs required");
    let out_path = arg_value(&args, "--out").unwrap_or_else(|| "dit_rust.bin".to_owned());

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

    let cfg = DitConfig::parse(&read_json(&models.join("config.json")).unwrap()).unwrap();
    let w = WeightFile::open(&models.join("weights.safetensors")).unwrap();
    let dims = TowerDims::text(&cfg);
    let prompt_h = encode_text(&w, "prompt_encoder.", &dims, &cfg.text_layer_types, &prompt_ids).unwrap();
    let lyric_h = encode_text(&w, "lyrics_encoder.", &dims, &cfg.text_layer_types, &lyric_ids).unwrap();
    let model = DitModel::open(&models.join("weights.safetensors"), cfg).unwrap();
    let mask = vec![1u64; frames];
    let velocity = model
        .forward(&value, &source, &mask, &codes, t, &prompt_h, &lyric_h)
        .unwrap();

    let stages: Vec<&[f32]> = vec![&prompt_h, &lyric_h, &velocity];
    let mut blob = Vec::new();
    blob.extend_from_slice(&(stages.len() as u32).to_le_bytes());
    for v in &stages {
        blob.extend_from_slice(&(v.len() as u32).to_le_bytes());
        for x in *v {
            blob.extend_from_slice(&x.to_le_bytes());
        }
    }
    std::fs::write(&out_path, blob).unwrap();
    eprintln!("wrote {out_path}; prompt_len={prompt_len} lyric_len={lyric_len} frames={frames}");
}
