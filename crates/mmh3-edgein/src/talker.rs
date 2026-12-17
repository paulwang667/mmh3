//! EdgeIn 2.0.1 speech-code generation on mmh3 Metal.
//! The 12-layer decoder persists across a reply. The 2-layer residual decoder
//! starts a new sequence for every frame and predicts 15 codes in five groups.
use crate::weights::{Linear, Packed, Weights};
use anyhow::{Result, ensure};
use mmh3_ace::cpu_ops::{add_in_place, sigmoid};
use mmh3_ace::generate::Rng;
use mmh3_metal::{ops::Array, voice::VoiceCache};
use std::collections::VecDeque;

const WIDTH: usize = 1024;
const FEATURES: usize = 6144;
const HEADS: usize = 16;
const KV_HEADS: usize = 8;
const DIM: usize = 128;
const EPS: f32 = 1e-6;
const VOCAB: usize = 2048;
const BOOKS: usize = 16;
const PREFIX: usize = 9;
const FRAME_LIMIT: usize = 1536;
// Exclusive codebook boundary and sampling temperature, starting at codebook 1.
const GROUPS: [(usize, f32); 5] = [(2, 0.3), (4, 0.3), (7, 0.3), (11, 0.2), (16, 0.2)];

struct Block {
    input_norm: Array,
    qkv: Packed,
    o: Packed,
    post_norm: Array,
    gate_up: Packed,
    down: Packed,
    cache: VoiceCache,
}

fn gain(w: &Weights, prefix: &str, width: usize) -> Result<Array> {
    // Qwen3 stores direct RMS gains, unlike the Thinker's offset gains.
    let values = w.get(&format!("{prefix}.weight"), &[width])?;
    Ok(Array::from_f32(w.device(), 1, width, &values)?)
}

impl Block {
    fn load(w: &Weights, prefix: &str, inner: usize) -> Result<Self> {
        let attn = format!("{prefix}.self_attn");
        let mlp = format!("{prefix}.mlp");
        Ok(Self {
            input_norm: gain(w, &format!("{prefix}.input_layernorm"), WIDTH)?,
            qkv: w.packed(
                WIDTH,
                &[
                    (&format!("{attn}.q_proj"), HEADS * DIM),
                    (&format!("{attn}.k_proj"), KV_HEADS * DIM),
                    (&format!("{attn}.v_proj"), KV_HEADS * DIM),
                ],
            )?,
            o: w.packed(HEADS * DIM, &[(&format!("{attn}.o_proj"), WIDTH)])?,
            post_norm: gain(w, &format!("{prefix}.post_attention_layernorm"), WIDTH)?,
            gate_up: w.packed(
                WIDTH,
                &[
                    (&format!("{mlp}.gate_proj"), inner),
                    (&format!("{mlp}.up_proj"), inner),
                ],
            )?,
            down: w.packed(inner, &[(&format!("{mlp}.down_proj"), WIDTH)])?,
            cache: VoiceCache::talker(
                gain(w, &format!("{attn}.q_norm"), DIM)?,
                gain(w, &format!("{attn}.k_norm"), DIM)?,
            )?,
        })
    }

    fn forward(&mut self, x: &Array, angles: &Array) -> Result<Array> {
        let qkv = self
            .qkv
            .forward_array(&x.norm(&self.input_norm, EPS, false)?)?;
        let attention = self.cache.forward(&qkv, angles)?;
        let x = x.add(&self.o.forward_array(&attention)?)?;
        let y = x.norm(&self.post_norm, EPS, false)?;
        let act = self.gate_up.forward_array(&y)?.swiglu()?;
        Ok(x.add(&self.down.forward_array(&act)?)?)
    }
}

struct Decoder {
    layers: Vec<Block>,
    norm: Array,
    frequencies: Vec<f32>,
    position: usize,
}

impl Decoder {
    fn load(w: &Weights, prefix: &str, depth: usize, inner: usize) -> Result<Self> {
        let layers = (0..depth)
            .map(|i| Block::load(w, &format!("{prefix}.layers.{i}"), inner))
            .collect::<Result<_>>()?;
        Ok(Self {
            layers,
            norm: gain(w, &format!("{prefix}.norm"), WIDTH)?,
            frequencies: w.get(&format!("{prefix}.rotary_emb.inv_freq"), &[DIM / 2])?,
            position: 0,
        })
    }

    fn reset(&mut self) {
        self.position = 0;
        for layer in &mut self.layers {
            layer.cache.reset();
        }
    }

    fn last(&mut self, mut x: Array) -> Result<Array> {
        let rows = x.shape()[0];
        let mut angles = Vec::with_capacity(rows * DIM / 2);
        for pos in self.position..self.position + rows {
            angles.extend(self.frequencies.iter().map(|freq| *freq * pos as f32));
        }
        let angles = Array::from_f32(x.device(), rows, DIM / 2, &angles)?;
        for layer in &mut self.layers {
            x = layer.forward(&x, &angles)?;
        }
        self.position += rows;
        if rows > 1 {
            x = x.slice(rows - 1, 1, 0, WIDTH)?;
        }
        Ok(x.norm(&self.norm, EPS, false)?)
    }
}

/// Draw from top-50 logits, keeping all ties at the cutoff.
fn sample(rng: &mut Rng, logits: &[f32], temperature: f32) -> Result<usize> {
    ensure!(
        logits.iter().all(|x| x.is_finite()),
        "non-finite Talker logits"
    );
    let mut ranked = logits.to_vec();
    let k = 50.min(ranked.len());
    ensure!(k != 0, "empty Talker logits");
    let cutoff = *ranked
        .select_nth_unstable_by(k - 1, |a, b| b.total_cmp(a))
        .1;
    let maximum = ranked[..k]
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    let mut total = 0.;
    let mut cdf = Vec::with_capacity(k);
    for (index, &logit) in logits.iter().enumerate() {
        if logit >= cutoff {
            total += ((logit - maximum) / temperature).exp();
            cdf.push((total, index));
        }
    }
    let draw = rng.next_f64() as f32 * total;
    let index = cdf.partition_point(|&(sum, _)| sum <= draw);
    Ok(cdf[index.min(cdf.len() - 1)].1)
}

/// Project all heads of a residual group in one Metal dispatch.
fn residual_heads(w: &Weights) -> Result<Vec<Packed>> {
    let mut heads = Vec::with_capacity(GROUPS.len());
    let mut start = 1;
    for (end, _) in GROUPS {
        let names: Vec<_> = (start..end)
            .map(|i| format!("talker.residual_predictor.heads.{}", i - 1))
            .collect();
        let parts: Vec<_> = names.iter().map(|s| (s.as_str(), VOCAB)).collect();
        heads.push(w.packed(WIDTH, &parts)?);
        start = end;
    }
    Ok(heads)
}

struct Reply {
    pending: VecDeque<Vec<f32>>,
    rng: Rng,
    input_ended: bool,
    read_next: bool,
    text_eos: bool,
    ended: bool,
    read: usize,
    completed: usize,
    frames: usize,
    seen: [bool; VOCAB],
    previous: [u32; BOOKS],
}

impl Reply {
    fn new(seed: u64) -> Self {
        Self {
            pending: VecDeque::new(),
            rng: Rng::new(seed),
            input_ended: false,
            read_next: true,
            text_eos: false,
            ended: false,
            read: 0,
            completed: 0,
            frames: 0,
            seen: [false; VOCAB],
            previous: [0; BOOKS],
        }
    }
}

pub struct Talker {
    main: Decoder,
    residual: Decoder,
    prefix: Array,
    bos: Array,
    pad: Array,
    eos: Array,
    text_proj: Linear,
    embeddings: Vec<Vec<f32>>,
    heads: Packed,
    read_bias: f32,
    residual_heads: Vec<Packed>,
    state: Reply,
}

impl Talker {
    /// Load from the root of model-duplex.safetensors.
    pub fn load(w: &Weights) -> Result<Self> {
        let row = |name: &str, shape: &[usize]| -> Result<Array> {
            let v = w.get(&format!("talker.{name}"), shape)?;
            Ok(Array::from_f32(w.device(), v.len() / WIDTH, WIDTH, &v)?)
        };
        // The residual predictor shares these lookup tables with code history.
        let embeddings = (0..BOOKS)
            .map(|i| {
                w.get(
                    &format!("talker.codec_history_embeddings.{i}.weight"),
                    &[VOCAB, WIDTH],
                )
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            main: Decoder::load(w, "talker.backbone", 12, 3072)?,
            residual: Decoder::load(w, "talker.residual_predictor.backbone", 2, 1664)?,
            prefix: row("prefix", &[1, PREFIX, WIDTH])?,
            bos: row("codec_bos", &[WIDTH])?,
            pad: row("tts_pad", &[1, 1, WIDTH])?,
            eos: row("tts_eos", &[1, 1, WIDTH])?,
            text_proj: w.linear("talker.text_embedding.proj", FEATURES, WIDTH, true)?,
            embeddings,
            heads: w.packed(
                WIDTH,
                &[
                    ("talker.q0_head", VOCAB),
                    ("talker.codec_eos_head", 1),
                    ("talker.read_head", 1),
                ],
            )?,
            read_bias: w.get("talker.read_head.bias", &[1])?[0],
            residual_heads: residual_heads(w)?,
            state: Reply::new(42),
        })
    }

    pub fn reset(&mut self, seed: u64) {
        self.main.reset();
        self.residual.reset();
        self.state = Reply::new(seed);
    }

    /// Supply a concatenated, per-layer RMS-normalized 0/16/24 feature.
    pub fn push(&mut self, feature: Vec<f32>) {
        self.state.pending.push_back(feature);
    }

    pub fn end_input(&mut self) {
        self.state.input_ended = true;
    }

    pub fn needs_input(&self) -> bool {
        let s = &self.state;
        s.read_next && !s.input_ended && s.pending.is_empty()
    }

    fn text(&mut self) -> Result<Array> {
        let s = &mut self.state;
        if s.text_eos || !s.read_next {
            return Ok(self.pad.clone());
        }
        // A marker covers the previous token only once another token (or
        // the text terminator) is consumed by the speech model.
        s.completed = s.read;
        if let Some(row) = s.pending.pop_front() {
            let x = Array::from_f32(self.prefix.device(), 1, FEATURES, &row)?;
            s.read += 1;
            self.text_proj.forward_array(&x)
        } else {
            ensure!(s.input_ended, "Talker needs another text feature");
            s.text_eos = true;
            Ok(self.eos.clone())
        }
    }

    fn history(&self, first: usize, end: usize) -> Result<Array> {
        let mut sum = vec![0.; WIDTH];
        for i in first..end {
            let offset = self.state.previous[i] as usize * WIDTH;
            add_in_place(&mut sum, &self.embeddings[i][offset..offset + WIDTH]);
        }
        Ok(Array::from_f32(self.prefix.device(), 1, WIDTH, &sum)?)
    }

    fn residual_codes(&mut self, hidden: Array) -> Result<()> {
        self.residual.reset();
        let mut x = Array::concat(&[hidden, self.history(0, 1)?], false)?;
        let mut start = 1;
        for (i, (end, temp)) in GROUPS.into_iter().enumerate() {
            let out = self.residual.last(x)?;
            let logits = self.residual_heads[i].forward_array(&out)?.to_f32()?;
            for (book, row) in (start..end).zip(logits.chunks_exact(VOCAB)) {
                self.state.previous[book] = sample(&mut self.state.rng, row, temp)? as u32;
            }
            if end == BOOKS {
                break;
            }
            x = self.history(start, end)?;
            start = end;
        }
        Ok(())
    }

    /// Emit one 80 ms frame and the number of completed input tokens.
    /// Call only when !needs_input(). None means the speech EOS was sampled.
    pub fn advance(&mut self) -> Result<Option<([u32; BOOKS], usize)>> {
        if self.state.ended {
            return Ok(None);
        }
        ensure!(
            self.state.frames < FRAME_LIMIT,
            "Talker exceeded {FRAME_LIMIT} frames"
        );
        ensure!(!self.needs_input(), "Talker needs another text feature");
        let text = self.text()?;
        let input = if self.state.frames == 0 {
            Array::concat(&[self.prefix.clone(), self.bos.add(&text)?], false)?
        } else {
            self.history(0, BOOKS)?.add(&text)?
        };
        let hidden = self.main.last(input)?;
        let mut logits = self.heads.forward_array(&hidden)?.to_f32()?;
        let s = &mut self.state;
        let read = logits[VOCAB + 1] + self.read_bias;
        ensure!(read.is_finite(), "non-finite Talker read score");
        s.read_next = s.rng.next_f64() < f64::from(sigmoid(read));
        for (logit, seen) in logits.iter_mut().zip(s.seen.iter()) {
            if *seen {
                *logit = if *logit < 0. {
                    *logit * 1.05
                } else {
                    *logit / 1.05
                };
            }
        }
        let classes = VOCAB + usize::from(s.text_eos);
        let q0 = sample(&mut s.rng, &logits[..classes], 0.9)?;
        if q0 == VOCAB {
            s.ended = true;
            return Ok(None);
        }
        s.seen[q0] = true;
        s.previous[0] = q0 as u32;
        self.residual_codes(hidden)?;
        self.state.frames += 1;
        Ok(Some((self.state.previous, self.state.completed)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampler_respects_cutoff_and_rejects_corrupt_scores() -> Result<()> {
        let mut rng = Rng::new(42);
        let scores = (0..100).map(|i| i as f32 / 100.).collect::<Vec<_>>();
        for _ in 0..200 {
            assert!(sample(&mut rng, &scores, 0.9)? >= 50);
        }
        assert!(sample(&mut rng, &[], 0.9).is_err());
        assert!(sample(&mut rng, &[0., f32::NAN], 0.9).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "requires the EdgeIn duplex checkpoint and Metal"]
    fn reply_reset_replays_the_same_codes() -> Result<()> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../models/edgein/model-duplex.safetensors");
        let weights = Weights::open(&path, &mmh3_metal::Device::new()?)?;
        let mut talker = Talker::load(&weights)?;
        // The prefix and first step are normally evaluated together.
        // Splitting at the step boundary must preserve causal attention.
        let prefix = talker.prefix.clone();
        let first = talker.bos.clone();
        let batch = Array::concat(&[prefix.clone(), first.clone()], false)?;
        let packed = talker.main.last(batch)?.to_f32()?;
        talker.main.reset();
        talker.main.last(prefix)?;
        let streamed = talker.main.last(first)?.to_f32()?;
        let max_error = packed
            .iter()
            .zip(&streamed)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_error < 1e-3, "Talker KV error {max_error}");
        let mut start = || -> Result<_> {
            talker.reset(42);
            assert!(talker.needs_input());
            assert!(talker.advance().is_err());
            talker.push(vec![1.; FEATURES]);
            talker.push(vec![-1.; FEATURES]);
            assert!(!talker.needs_input());
            let first = talker.advance()?.expect("cannot finish before text EOS");
            assert_eq!(first.1, 0);
            assert!(first.0.iter().all(|&code| code < VOCAB as u32));
            let second = talker.advance()?.expect("cannot finish before text EOS");
            assert!(second.1 <= 1);
            Ok((first, second))
        };
        assert_eq!(start()?, start()?);
        Ok(())
    }
}
