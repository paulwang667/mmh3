//! The two trained heads use different views of the same Thinker.
//! Acoustic state sees an independent 48-token window. Decision features
//! come from the live conversation, including the proposed microphone turn.
use crate::weights::{Linear, Norm, Weights};
use anyhow::{Result, ensure};
use mmh3_ace::cpu_ops::{add_in_place, sigmoid, softmax_in_place};
use mmh3_metal::ops::Array;

struct Block {
    norm1: Norm,
    qkv: Linear,
    out: Linear,
    norm2: Norm,
    up: Linear,
    down: Linear,
}

impl Block {
    fn load(w: &Weights, i: usize) -> Result<Self> {
        let p = format!("enc.layers.{i}");
        let root = format!("state_head.{p}");
        let qkv = format!("{root}.self_attn.in_proj");
        Ok(Self {
            norm1: Norm::load(w, &format!("{root}.norm1"), 256)?,
            qkv: Linear::new(
                w.device(),
                256,
                768,
                w.get(&format!("{qkv}_weight"), &[768, 256])?,
                Some(w.get(&format!("{qkv}_bias"), &[768])?),
            )?,
            out: w.linear(&format!("{root}.self_attn.out_proj"), 256, 256, true)?,
            norm2: Norm::load(w, &format!("{root}.norm2"), 256)?,
            up: w.linear(&format!("{root}.linear1"), 256, 1024, true)?,
            down: w.linear(&format!("{root}.linear2"), 1024, 256, true)?,
        })
    }
    fn run(&self, x: &Array) -> Result<Array> {
        let qkv = self.qkv.forward_array(&self.norm1.forward(x)?)?;
        let a = qkv.acoustic_attention()?;
        let x = x.add(&self.out.forward_array(&a)?)?;
        let y = self
            .up
            .forward_array(&self.norm2.forward(&x)?)?
            .gelu(false)?;
        Ok(x.add(&self.down.forward_array(&y)?)?)
    }
}

pub struct StateHead {
    pre: Norm,
    input: Linear,
    pos: Array,
    flag: Vec<f32>,
    since: Vec<f32>,
    blocks: [Block; 2],
    norm: Norm,
    out: Linear,
}

impl StateHead {
    pub fn load(w: &Weights) -> Result<Self> {
        let mut pos = w.get("state_head.pos", &[49, 256])?;
        add_in_place(&mut pos[..256], &w.get("state_head.cls", &[1, 1, 256])?);
        // This runner does not inject backchannel clips. The elapsed
        // backchannel index is always zero, as in the released classifier.
        let bc = w.get("state_head.since_bc.weight", &[51, 256])?;
        for row in pos.chunks_exact_mut(256) {
            add_in_place(row, &bc[..256]);
        }
        Ok(Self {
            pre: Norm::load(w, "state_head.inp.0", 2048)?,
            input: w.linear("state_head.inp.1", 2048, 256, true)?,
            pos: Array::from_f32(w.device(), 49, 256, &pos)?,
            flag: w.get("state_head.flag.weight", &[2, 256])?,
            since: w.get("state_head.since.weight", &[52, 256])?,
            blocks: [Block::load(w, 0)?, Block::load(w, 1)?],
            norm: Norm::load(w, "state_head.out.0", 256)?,
            out: w.linear("state_head.out.1", 256, 8, true)?,
        })
    }
    pub fn run(&self, states: &Array, playing: bool, since: usize) -> Result<[f32; 8]> {
        let device = self.pos.device();
        ensure!(states.shape() == [48, 2048], "invalid state features");
        let x = self.input.forward_array(&self.pre.forward(states)?)?;
        let mut offset = self
            .flag
            .chunks_exact(256)
            .nth(playing as usize)
            .unwrap()
            .to_vec();
        let idx = if playing {
            51
        } else if since <= 50 {
            since
        } else {
            0
        };
        add_in_place(&mut offset, &self.since[idx * 256..(idx + 1) * 256]);
        let cls = Array::zeros(device, 1, 256)?;
        let mut x = Array::concat(&[cls, x], false)?
            .add(&self.pos)?
            .add(&Array::from_f32(device, 1, 256, &offset)?)?;
        for block in &self.blocks {
            x = block.run(&x)?;
        }
        let mut y = self
            .out
            .forward_array(&self.norm.forward(&x.slice(0, 1, 0, 256)?)?)?
            .to_f32()?;
        softmax_in_place(&mut y[..6]);
        y[6] = sigmoid(y[6]);
        y[7] = sigmoid(y[7]);
        ensure!(
            y.iter().all(|x| x.is_finite()),
            "non-finite acoustic classifier"
        );
        Ok(std::array::from_fn(|i| y[i]))
    }
}

pub fn rms(x: &[f32]) -> Vec<f32> {
    let r = (x.iter().map(|a| a * a).sum::<f32>() / x.len() as f32 + 1e-6)
        .sqrt()
        .recip();
    x.iter().map(|v| v * r).collect()
}

pub struct DecisionHead {
    projections: Vec<Linear>,
    up: Linear,
    down: Linear,
    temperature: Vec<f32>,
    device: mmh3_metal::Device,
}

pub struct Observation {
    pub state: [f32; 8],
    pub silence: usize,
    pub since_play: usize,
    pub playing: bool,
}

impl DecisionHead {
    pub fn load(w: &Weights) -> Result<Self> {
        let projections = (0..6)
            .map(|i| w.linear(&format!("projections.{i}"), 4096, 24, true))
            .collect::<Result<_>>()?;
        Ok(Self {
            projections,
            up: w.linear("mixer.0", 154, 48, true)?,
            down: w.linear("mixer.2", 48, 6, true)?,
            temperature: w.get("temperature", &[2])?,
            device: w.device().clone(),
        })
    }
    pub fn run(
        &self,
        first: &[Vec<f32>],
        last: &[Vec<f32>],
        suffix: &[Vec<f32>],
        obs: &Observation,
    ) -> Result<[f32; 3]> {
        let mut inputs = Vec::with_capacity(154);
        for (i, row) in suffix.iter().chain(last).enumerate() {
            let diff: Vec<_> = row.iter().zip(&first[i % 3]).map(|(x, a)| x - a).collect();
            let mut feature = rms(row);
            feature.extend(rms(&diff));
            inputs.extend(self.projections[i].forward(&feature)?);
        }
        inputs.extend(obs.state);
        inputs.push((obs.silence.min(80) as f32).ln_1p());
        inputs.push(obs.since_play.min(50) as f32 / 50.);
        let x = Array::from_f32(&self.device, 1, 154, &inputs)?;
        let hidden = self.up.forward_array(&x)?.gelu(false)?;
        let scores = self.down.forward_array(&hidden)?.to_f32()?;
        let p = obs.playing as usize;
        let mut y = std::array::from_fn(|i| scores[3 * p + i] / self.temperature[p]);
        softmax_in_place(&mut y);
        ensure!(y.iter().all(|x| x.is_finite()), "non-finite decision");
        Ok(y)
    }
}
