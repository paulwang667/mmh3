//! Causal EdgeIn waveform decoding, one 12.5 Hz frame at a time.
//! The checkpoint uses the Qwen3-TTS residual vector quantizer and Code2Wav
//! decoder. Activations stay on mmh3 Metal in (samples, channels) order.

use crate::weights::{Linear, Packed, Weights};
use anyhow::{Result, ensure};
use mmh3_ace::cpu_ops::add_in_place;
use mmh3_metal::{
    ops::Array,
    voice::{CodecWeight, VoiceCache},
};

#[cfg(test)]
mod tests;

fn vector(w: &Weights, name: &str, n: usize) -> Result<Array> {
    Ok(Array::from_f32(w.device(), 1, n, &w.get(name, &[n])?)?)
}

/// Convert a convolution's [outer, channel, tap] to [outer, tap, channel].
fn time_major(src: &[f32], channels: usize, taps: usize) -> Vec<f32> {
    let mut out = vec![0.; src.len()];
    let size = channels * taps;
    for (input, output) in src.chunks_exact(size).zip(out.chunks_exact_mut(size)) {
        for (ch, row) in input.chunks_exact(taps).enumerate() {
            for (k, &v) in row.iter().enumerate() {
                output[k * channels + ch] = v;
            }
        }
    }
    out
}

fn history<'a>(
    slot: &'a mut Option<Array>,
    x: &Array,
    rows: usize,
    cols: usize,
) -> Result<&'a Array> {
    Ok(match slot {
        Some(tail) => tail,
        None => slot.insert(Array::zeros(x.device(), rows, cols)?),
    })
}

struct Projection {
    weight: CodecWeight,
    bias: Array,
}

impl Projection {
    fn pointwise(
        w: &Weights,
        name: &str,
        input: usize,
        output: usize,
        rows: usize,
    ) -> Result<Self> {
        let data = w.get(&format!("{name}.weight"), &[output, input])?;
        Ok(Self {
            weight: CodecWeight::from_f32(w.device(), input, output, &data, rows, false)?,
            bias: vector(w, &format!("{name}.bias"), output)?,
        })
    }

    fn forward_array(&self, x: &Array) -> Result<Array> {
        Ok(self.weight.project(x)?.add(&self.bias)?)
    }
}

struct Conv {
    proj: Projection,
    taps: usize,
    dilation: usize,
    tail: Option<Array>,
}

impl Conv {
    fn load(
        w: &Weights,
        name: &str,
        input: usize,
        output: usize,
        taps: usize,
        dilation: usize,
        rows: usize,
    ) -> Result<Self> {
        let weight = w.get(&format!("{name}.conv.weight"), &[output, input, taps])?;
        let bias = vector(w, &format!("{name}.conv.bias"), output)?;
        let weight = if taps == 1 {
            weight
        } else {
            time_major(&weight, input, taps)
        };
        Ok(Self {
            proj: Projection {
                weight: CodecWeight::from_f32(
                    w.device(),
                    input * taps,
                    output,
                    &weight,
                    rows,
                    false,
                )?,
                bias,
            },
            taps,
            dilation,
            tail: None,
        })
    }

    fn forward(&mut self, x: &Array) -> Result<Array> {
        Ok(self.project(x)?.add(&self.proj.bias)?)
    }

    fn project(&mut self, x: &Array) -> Result<Array> {
        if self.taps == 1 {
            return Ok(self.proj.weight.project(x)?);
        }
        let tail = history(
            &mut self.tail,
            x,
            (self.taps - 1) * self.dilation,
            x.shape()[1],
        )?;
        let (windows, next) = x.causal_windows(tail, self.taps, self.dilation)?;
        self.tail = Some(next);
        Ok(self.proj.weight.project(&windows)?)
    }
}

/// A transposed convolution maps each step to one or two blocks of stride
/// rows. Carry the second block forward, adding bias only after overlap.
struct Upsample {
    weight: CodecWeight,
    bias: Array,
    overlap: bool,
    carry: Option<Array>,
}

impl Upsample {
    fn load(
        w: &Weights,
        name: &str,
        input: usize,
        output: usize,
        stride: usize,
        overlap: bool,
        rows: usize,
    ) -> Result<Self> {
        let taps = if overlap { stride * 2 } else { stride };
        let weight = w.get(&format!("{name}.conv.weight"), &[input, output, taps])?;
        let weight = time_major(&weight, output, taps);
        Ok(Self {
            weight: CodecWeight::from_f32(w.device(), input, output * taps, &weight, rows, true)?,
            bias: vector(w, &format!("{name}.conv.bias"), output)?,
            overlap,
            carry: None,
        })
    }

    fn forward(&mut self, x: &Array) -> Result<Array> {
        let y = self.weight.project(x)?;
        if self.overlap {
            let carry = history(&mut self.carry, &y, 1, y.shape()[1] / 2)?;
            let (out, next) = y.overlap_add_bias(carry, &self.bias)?;
            self.carry = Some(next);
            return Ok(out);
        }
        let channels = self.bias.len();
        Ok(y.reshape(y.len() / channels, channels)?.add(&self.bias)?)
    }
}

struct Snake {
    alpha: Array,
    inv_beta: Array,
}

impl Snake {
    fn load(w: &Weights, name: &str, n: usize) -> Result<Self> {
        let mut alpha = w.get(&format!("{name}.alpha"), &[n])?;
        let mut beta = w.get(&format!("{name}.beta"), &[n])?;
        for (a, b) in alpha.iter_mut().zip(&mut beta) {
            *a = a.exp();
            *b = (b.exp() + 1e-9).recip();
        }
        Ok(Self {
            alpha: Array::from_f32(w.device(), 1, n, &alpha)?,
            inv_beta: Array::from_f32(w.device(), 1, n, &beta)?,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        Ok(x.snake_beta(&self.alpha, &self.inv_beta, 0)?)
    }
}

struct Residual {
    act1: Snake,
    conv1: Conv,
    act2: Snake,
    conv2: Conv,
}

impl Residual {
    fn load(w: &Weights, name: &str, n: usize, dilation: usize, rows: usize) -> Result<Self> {
        Ok(Self {
            act1: Snake::load(w, &format!("{name}.act1"), n)?,
            conv1: Conv::load(w, &format!("{name}.conv1"), n, n, 7, dilation, rows)?,
            act2: Snake::load(w, &format!("{name}.act2"), n)?,
            conv2: Conv::load(w, &format!("{name}.conv2"), n, n, 1, 1, rows)?,
        })
    }

    fn forward(&mut self, x: &Array) -> Result<Array> {
        let h = self.conv1.project(&self.act1.forward(x)?)?;
        let h = h.bias_snake(&self.conv1.proj.bias, &self.act2.alpha, &self.act2.inv_beta)?;
        Ok(self
            .conv2
            .project(&h)?
            .bias_residual(&self.conv2.proj.bias, x)?)
    }
}

struct Stage {
    act: Snake,
    up: Upsample,
    residuals: Vec<Residual>,
}

impl Stage {
    fn load(w: &Weights, index: usize, stride: usize, rows: usize) -> Result<Self> {
        let name = format!("codec.decoder.{}.block", index + 1);
        let n = 1536 >> index;
        let mut residuals = Vec::new();
        for (i, d) in [1, 3, 9].into_iter().enumerate() {
            residuals.push(Residual::load(
                w,
                &format!("{name}.{}", i + 2),
                n / 2,
                d,
                rows * stride,
            )?);
        }
        Ok(Self {
            act: Snake::load(w, &format!("{name}.0"), n)?,
            up: Upsample::load(w, &format!("{name}.1"), n, n / 2, stride, true, rows)?,
            residuals,
        })
    }

    fn forward(&mut self, x: &Array) -> Result<Array> {
        let mut y = self.up.forward(&self.act.forward(x)?)?;
        for r in &mut self.residuals {
            y = r.forward(&y)?;
        }
        Ok(y)
    }
}

/// Two x2 latent upsampling blocks with a depthwise ConvNeXt residual.
struct LatentUp {
    up: Upsample,
    kernel: Array,
    bias: Array,
    tail: Option<Array>,
    norm: Array,
    norm_bias: Array,
    expand: Projection,
    reduce: Projection,
    gamma: Array,
}

impl LatentUp {
    fn load(w: &Weights, index: usize) -> Result<Self> {
        let base = format!("codec.upsample.{index}");
        let rows = 1 << index;
        let name = format!("{base}.1");
        let weight = w.get(&format!("{name}.dwconv.conv.weight"), &[1024, 1, 7])?;
        let kernel = Array::from_f32(w.device(), 7, 1024, &time_major(&weight, 1024, 7))?;
        Ok(Self {
            up: Upsample::load(w, &format!("{base}.0"), 1024, 1024, 2, false, rows)?,
            kernel,
            bias: vector(w, &format!("{name}.dwconv.conv.bias"), 1024)?,
            tail: None,
            norm: vector(w, &format!("{name}.norm.weight"), 1024)?,
            norm_bias: vector(w, &format!("{name}.norm.bias"), 1024)?,
            expand: Projection::pointwise(w, &format!("{name}.pwconv1"), 1024, 4096, 2 * rows)?,
            reduce: Projection::pointwise(w, &format!("{name}.pwconv2"), 4096, 1024, 2 * rows)?,
            gamma: vector(w, &format!("{name}.gamma"), 1024)?,
        })
    }

    fn forward(&mut self, x: &Array) -> Result<Array> {
        let y = self.up.forward(x)?;
        let tail = history(&mut self.tail, &y, self.kernel.shape()[0] - 1, y.shape()[1])?;
        let (h, next) = y.causal_depthwise(tail, &self.kernel, &self.bias)?;
        self.tail = Some(next);
        let h = h.norm(&self.norm, 1e-6, true)?.add(&self.norm_bias)?;
        let h = self.expand.forward_array(&h)?.gelu(false)?;
        Ok(y.add_scaled(&self.reduce.forward_array(&h)?, &self.gamma)?)
    }
}

struct AttentionBlock {
    norm: Array,
    qkv: Packed,
    out: Packed,
    attn_scale: Array,
    ffn_norm: Array,
    gate_up: Packed,
    down: Packed,
    ffn_scale: Array,
    kv: VoiceCache,
}

impl AttentionBlock {
    fn load(w: &Weights, index: usize) -> Result<Self> {
        let name = format!("codec.pre_transformer.layers.{index}");
        let fused = |prefixes: &[&str]| {
            let names: Vec<_> = prefixes.iter().map(|s| format!("{name}.{s}")).collect();
            let parts: Vec<_> = names.iter().map(|s| (s.as_str(), 1024)).collect();
            w.packed(512, &parts)
        };
        Ok(Self {
            norm: vector(w, &format!("{name}.input_layernorm.weight"), 512)?,
            qkv: fused(&["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"])?,
            out: w.packed(1024, &[(&format!("{name}.self_attn.o_proj"), 512)])?,
            attn_scale: vector(w, &format!("{name}.self_attn_layer_scale.scale"), 512)?,
            ffn_norm: vector(w, &format!("{name}.post_attention_layernorm.weight"), 512)?,
            gate_up: fused(&["mlp.gate_proj", "mlp.up_proj"])?,
            down: w.packed(1024, &[(&format!("{name}.mlp.down_proj"), 512)])?,
            ffn_scale: vector(w, &format!("{name}.mlp_layer_scale.scale"), 512)?,
            kv: VoiceCache::codec(w.device())?,
        })
    }

    fn forward(&mut self, x: &Array, angles: &Array) -> Result<Array> {
        let qkv = self.qkv.forward_array(&x.norm(&self.norm, 1e-5, false)?)?;
        let attention = self.kv.forward(&qkv, angles)?;
        let h = x.add_scaled(&self.out.forward_array(&attention)?, &self.attn_scale)?;
        let ff = self
            .gate_up
            .forward_array(&h.norm(&self.ffn_norm, 1e-5, false)?)?
            .swiglu()?;
        Ok(h.add_scaled(&self.down.forward_array(&ff)?, &self.ffn_scale)?)
    }
}

struct Quantizer {
    books: Vec<Vec<f32>>,
    projection: Linear,
}

impl Quantizer {
    fn load(w: &Weights, name: &str, count: usize) -> Result<Self> {
        let mut books = Vec::new();
        for i in 0..count {
            let prefix = format!("{name}.vq.layers.{i}._codebook");
            let usage = w.get(&format!("{prefix}.cluster_usage"), &[2048])?;
            let mut table = w.get(&format!("{prefix}.embedding_sum"), &[2048, 256])?;
            for (row, n) in table.chunks_exact_mut(256).zip(usage) {
                for value in row {
                    *value /= n.max(1e-5);
                }
            }
            books.push(table);
        }
        let weight = w.get(&format!("{name}.output_proj.weight"), &[512, 256, 1])?;
        Ok(Self {
            books,
            projection: Linear::new(w.device(), 256, 512, weight, None)?,
        })
    }

    fn forward(&self, codes: &[u32], device: &mmh3_metal::Device) -> Result<Array> {
        let mut row = [0.; 256];
        for (&code, table) in codes.iter().zip(&self.books) {
            let offset = code as usize * 256;
            add_in_place(&mut row, &table[offset..offset + 256]);
        }
        self.projection
            .forward_array(&Array::from_f32(device, 1, 256, &row)?)
    }
}

pub struct Codec {
    first: Quantizer,
    rest: Quantizer,
    pre: Conv,
    input: Linear,
    layers: Vec<AttentionBlock>,
    norm: Array,
    output: Linear,
    latent: Vec<LatentUp>,
    start: Conv,
    stages: Vec<Stage>,
    act: Snake,
    finish: Conv,
    position: usize,
}

impl Codec {
    pub fn load(w: &Weights) -> Result<Self> {
        let mut stages = Vec::new();
        // Two latent x2 steps precede the four waveform upsamplers.
        let mut rows = 4;
        for (i, stride) in [8, 5, 4, 3].into_iter().enumerate() {
            stages.push(Stage::load(w, i, stride, rows)?);
            rows *= stride;
        }
        Ok(Self {
            first: Quantizer::load(w, "codec.quantizer.rvq_first", 1)?,
            rest: Quantizer::load(w, "codec.quantizer.rvq_rest", 15)?,
            pre: Conv::load(w, "codec.pre_conv", 512, 1024, 3, 1, 1)?,
            input: w.linear("codec.pre_transformer.input_proj", 1024, 512, true)?,
            layers: (0..8)
                .map(|i| AttentionBlock::load(w, i))
                .collect::<Result<_>>()?,
            norm: vector(w, "codec.pre_transformer.norm.weight", 512)?,
            output: w.linear("codec.pre_transformer.output_proj", 512, 1024, true)?,
            latent: vec![LatentUp::load(w, 0)?, LatentUp::load(w, 1)?],
            start: Conv::load(w, "codec.decoder.0", 1024, 1536, 7, 1, 4)?,
            stages,
            act: Snake::load(w, "codec.decoder.5", 96)?,
            finish: Conv::load(w, "codec.decoder.6", 96, 1, 7, 1, rows)?,
            position: 0,
        })
    }

    /// Discard all audio history while retaining the model weights.
    pub fn reset(&mut self) {
        self.position = 0;
        self.pre.tail = None;
        for layer in &mut self.layers {
            layer.kv.reset();
        }
        for block in &mut self.latent {
            block.tail = None;
        }
        self.start.tail = None;
        for stage in &mut self.stages {
            stage.up.carry = None;
            for block in &mut stage.residuals {
                block.conv1.tail = None;
            }
        }
        self.finish.tail = None;
    }

    /// Decode 16 codebooks into 80 ms of mono audio at 24 kHz.
    pub fn decode(&mut self, codes: &[u32; 16]) -> Result<Vec<f32>> {
        ensure!(codes.iter().all(|&c| c < 2048), "invalid codec frame");
        let d = self.norm.device();
        let x = self
            .first
            .forward(&codes[..1], d)?
            .add(&self.rest.forward(&codes[1..], d)?)?;
        let mut h = self.input.forward_array(&self.pre.forward(&x)?)?;
        let angles: [f32; 32] =
            std::array::from_fn(|i| self.position as f32 / 10000f32.powf(i as f32 / 32.));
        let angles = Array::from_f32(d, 1, 32, &angles)?;
        for layer in &mut self.layers {
            h = layer.forward(&h, &angles)?;
        }
        h = self
            .output
            .forward_array(&h.norm(&self.norm, 1e-5, false)?)?;
        for block in &mut self.latent {
            h = block.forward(&h)?;
        }
        h = self.start.forward(&h)?;
        for stage in &mut self.stages {
            h = stage.forward(&h)?;
        }
        let mut pcm = self.finish.forward(&self.act.forward(&h)?)?.to_f32()?;
        ensure!(
            pcm.len() == 1920 && pcm.iter().all(|s| s.is_finite()),
            "invalid decoded audio"
        );
        for s in &mut pcm {
            *s = s.clamp(-1., 1.);
        }
        self.position += 1;
        Ok(pcm)
    }
}
