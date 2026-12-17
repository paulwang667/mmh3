//! EdgeIn 2B microphone encoder. PCM and STFT stay on the host, then all
//! convolution, attention and projection stages run in mmh3's Metal context.
use crate::weights::{Linear, Norm, Weights};
use anyhow::{Result, ensure};
use mmh3_metal::{
    Device,
    ops::Array,
    voice::{AcousticFinish, AcousticWeight},
};
use rustfft::{Fft, FftPlanner, num_complex::Complex32};
use std::collections::VecDeque;
use std::sync::Arc;

const FFT: usize = 400;
const HOP: usize = 160;
const BANDS: usize = 128;
const CHANNELS: usize = 480;
const WIDTH: usize = 1024;
const OUTPUT: usize = 2048;
const CHUNK: usize = 100;
const STATE_CHUNK: usize = 48;
const STATE_ROWS: usize = STATE_CHUNK / 8;
const WINDOW: usize = 8;
const SHIFT: usize = crate::session::FRAME / HOP;

#[derive(Default)]
struct SpectrumCache {
    overlap: Vec<f32>,
    raw: Vec<f32>,
}

struct Mel {
    fft: Arc<dyn Fft<f32>>,
    hann: [f32; FFT],
    bands: Vec<Vec<(usize, f32)>>,
}

impl Mel {
    fn new() -> Self {
        // Whisper's area-normalized triangular filters in the Slaney scale.
        let step = 6.4_f64.ln() / 27.;
        let max_mel = 15. + 8_f64.ln() / step;
        let edges = (0..BANDS + 2)
            .map(|i| {
                let mel = max_mel * i as f64 / (BANDS + 1) as f64;
                if mel <= 15. {
                    mel * (1000. / 15.)
                } else {
                    1000. * ((mel - 15.) * step).exp()
                }
            })
            .collect::<Vec<_>>();
        let bands = edges
            .windows(3)
            .map(|e| {
                (0..=FFT / 2)
                    .filter_map(|k| {
                        let hz = k as f64 * (16000. / FFT as f64);
                        let w = ((hz - e[0]) / (e[1] - e[0])).min((e[2] - hz) / (e[2] - e[1]));
                        (w > 0.).then_some((k, (w * 2. / (e[2] - e[0])) as f32))
                    })
                    .collect()
            })
            .collect();
        let hann = std::array::from_fn(|i| {
            0.5 - 0.5 * (std::f32::consts::TAU * i as f32 / FFT as f32).cos()
        });
        Self {
            fft: FftPlanner::new().plan_fft_forward(FFT),
            hann,
            bands,
        }
    }

    /// Frame-major, with reflected left context and three silent hops on the right.
    /// The extra context influences the last running peak but does not emit tokens.
    fn features(&self, pcm: &[f32]) -> Vec<f32> {
        self.extract(pcm, None)
    }

    fn extract(&self, pcm: &[f32], cache: Option<&mut SpectrumCache>) -> Vec<f32> {
        let frames = pcm.len().div_ceil(HOP);
        let mut raw = Vec::with_capacity((frames + 3) * BANDS);
        let mut block = [Complex32::default(); FFT];
        let mut scratch = vec![Complex32::default(); self.fft.get_inplace_scratch_len()];
        // Only complete FFT windows inside the shared PCM are reusable.
        // Reflection and right padding depend on this frame's boundaries.
        let overlap = pcm.len().saturating_sub(SHIFT * HOP);
        let reused = cache.as_deref().filter(|c| c.overlap == pcm[..overlap]);
        for f in 0..frames + 3 {
            if let Some(prev) = reused
                && f * HOP >= FFT / 2
                && f * HOP + FFT / 2 <= overlap
            {
                let at = (f + SHIFT) * BANDS;
                raw.extend_from_slice(&prev.raw[at..at + BANDS]);
                continue;
            }
            for (i, x) in block.iter_mut().enumerate() {
                let t = (f * HOP + i).abs_diff(FFT / 2);
                *x = Complex32::from(self.hann[i] * pcm.get(t).copied().unwrap_or_default());
            }
            self.fft.process_with_scratch(&mut block, &mut scratch);
            for band in &self.bands {
                let energy: f32 = band.iter().map(|&(k, w)| block[k].norm_sqr() * w).sum();
                raw.push(energy.max(1e-10).log10());
            }
        }
        // The running floor depends on the new alignment and peak, so
        // cache log energies before normalization, never after it.
        if let Some(cache) = cache {
            cache.overlap.clear();
            cache.overlap.extend_from_slice(&pcm[pcm.len() - overlap..]);
            cache.raw.clone_from(&raw);
        }
        let mut peak = f32::NEG_INFINITY;
        for chunk in raw.chunks_mut(BANDS * CHUNK) {
            peak = chunk.iter().copied().fold(peak, f32::max);
            for y in chunk {
                *y = (y.max(peak - 8.) + 4.) * 0.25;
            }
        }
        raw.truncate(frames * BANDS);
        raw
    }
}

pub(crate) struct Projection {
    weight: AcousticWeight,
    bias: Array,
}

impl Projection {
    fn qkv(w: &Weights, prefix: &str) -> Result<Self> {
        let mut weight = Vec::with_capacity(3 * WIDTH * WIDTH);
        let mut bias = Vec::with_capacity(3 * WIDTH);
        for axis in ["q", "k", "v"] {
            let name = format!("{prefix}.self_attn.{axis}_proj");
            weight.extend(w.get(&format!("{name}.weight"), &[WIDTH, WIDTH])?);
            bias.extend(w.get(&format!("{name}.bias"), &[WIDTH])?);
        }
        Ok(Self {
            weight: AcousticWeight::from_f32(w.device(), 3 * WIDTH, WIDTH, &weight)?,
            bias: Array::from_f32(w.device(), 1, 3 * WIDTH, &bias)?,
        })
    }

    pub(crate) fn load(w: &Weights, name: &str, input: usize, output: usize) -> Result<Self> {
        let weight = w.get(&format!("{name}.weight"), &[output, input])?;
        let bias = w.get(&format!("{name}.bias"), &[output])?;
        Ok(Self {
            weight: AcousticWeight::from_f32(w.device(), output, input, &weight)?,
            bias: Array::from_f32(w.device(), 1, output, &bias)?,
        })
    }

    pub(crate) fn visual(w: &Weights, name: &str, input: usize, output: usize) -> Result<Self> {
        let data = w.bf16(&format!("{name}.weight"), &[output, input])?;
        let bias = w.get(&format!("{name}.bias"), &[output])?;
        Ok(Self {
            weight: AcousticWeight::from_bf16(w.device(), output, input, data)?,
            bias: Array::from_f32(w.device(), 1, output, &bias)?,
        })
    }

    pub(crate) fn gelu_tanh(&self, x: &Array) -> Result<Array> {
        Ok(self
            .weight
            .project_with(x, AcousticFinish::GeluTanh(&self.bias))?)
    }

    pub(crate) fn forward_array(&self, x: &Array) -> Result<Array> {
        Ok(self
            .weight
            .project_with(x, AcousticFinish::Bias(&self.bias))?)
    }

    pub(crate) fn gelu(&self, x: &Array) -> Result<Array> {
        Ok(self
            .weight
            .project_with(x, AcousticFinish::Gelu(&self.bias))?)
    }

    pub(crate) fn residual(&self, x: &Array, residual: &Array) -> Result<Array> {
        Ok(self
            .weight
            .project_with(x, AcousticFinish::Residual(&self.bias, residual))?)
    }
}

struct Layer {
    attn_norm: Norm,
    qkv: Projection,
    out: Projection,
    final_norm: Norm,
    fc1: Projection,
    fc2: Projection,
}

impl Layer {
    fn load(w: &Weights, i: usize) -> Result<Self> {
        let name = format!("audio_tower.layers.{i}");
        Ok(Self {
            attn_norm: Norm::load(w, &format!("{name}.self_attn_layer_norm"), WIDTH)?,
            qkv: Projection::qkv(w, &name)?,
            out: Projection::load(w, &format!("{name}.self_attn.out_proj"), WIDTH, WIDTH)?,
            final_norm: Norm::load(w, &format!("{name}.final_layer_norm"), WIDTH)?,
            fc1: Projection::load(w, &format!("{name}.fc1"), WIDTH, 4096)?,
            fc2: Projection::load(w, &format!("{name}.fc2"), 4096, WIDTH)?,
        })
    }
    fn forward(&self, x: &Array) -> Result<Array> {
        let h = self.attn_norm.forward(x)?;
        let attn = self.qkv.forward_array(&h)?.acoustic_attention()?;
        let x = self.out.residual(&attn, x)?;
        let f = self.fc1.gelu(&self.final_norm.forward(&x)?)?;
        self.fc2.residual(&f, &x)
    }
}

/// For each output pixel, nine input rows in [frequency tap, time tap]
/// order. The extra row at index batch*time*freq supplies all padding.
fn patches(batch: usize, time: usize, freq: usize) -> Vec<u32> {
    let pad = (batch * time * freq) as u32;
    let mut idx = Vec::with_capacity(batch * time.div_ceil(2) * freq.div_ceil(2) * 9);
    for b in 0..batch {
        for t in (0..time).step_by(2) {
            for f in (0..freq).step_by(2) {
                for df in 0..3 {
                    for dt in 0..3 {
                        let y = (f + df).wrapping_sub(1);
                        let x = (t + dt).wrapping_sub(1);
                        idx.push(if x < time && y < freq {
                            ((b * time + x) * freq + y) as u32
                        } else {
                            pad
                        });
                    }
                }
            }
        }
    }
    idx
}

/// Convert the two inner weight axes [channels, spatial] once at load
/// time so all activation tensors can stay channels-last on Metal.
fn channels_last(mut weight: Vec<f32>, channels: usize, spatial: usize) -> Vec<f32> {
    let mut tmp = vec![0.; channels * spatial];
    for row in weight.chunks_exact_mut(channels * spatial) {
        for (c, taps) in row.chunks_exact(spatial).enumerate() {
            for (k, &v) in taps.iter().enumerate() {
                tmp[k * channels + c] = v;
            }
        }
        row.copy_from_slice(&tmp);
    }
    weight
}

struct Conv2d {
    weight: Array,
    bias: Array,
}

struct CachedChunk {
    mel: Vec<f32>,
    conv: Array,
    positioned: Array,
}

pub struct AudioEncoder {
    device: Device,
    spectrum: SpectrumCache,
    state_cache: VecDeque<CachedChunk>,
    mel: Mel,
    conv: [Conv2d; 3],
    conv_out: Linear,
    layers: Vec<Layer>,
    post_norm: Norm,
    proj1: Projection,
    proj2: Projection,
    align_norm: Norm,
    align1: Projection,
    align2: Projection,
    scale: f32,
}

impl AudioEncoder {
    pub fn load(w: &Weights) -> Result<Self> {
        let conv = |i: usize, inputs: usize| -> Result<Conv2d> {
            let name = format!("audio_tower.conv2d{i}");
            let weight = w.get(&format!("{name}.weight"), &[CHANNELS, inputs, 3, 3])?;
            let bias = w.get(&format!("{name}.bias"), &[CHANNELS])?;
            Ok(Conv2d {
                weight: Array::from_f32(
                    w.device(),
                    CHANNELS,
                    inputs * 9,
                    &channels_last(weight, inputs, 9),
                )?,
                bias: Array::from_f32(w.device(), 1, CHANNELS, &bias)?,
            })
        };
        let features = BANDS / 8 * CHANNELS;
        let output = w.get("audio_tower.conv_out.weight", &[WIDTH, features])?;
        Ok(Self {
            device: w.device().clone(),
            spectrum: SpectrumCache::default(),
            state_cache: VecDeque::new(),
            mel: Mel::new(),
            conv: [conv(1, 1)?, conv(2, CHANNELS)?, conv(3, CHANNELS)?],
            conv_out: Linear::new(
                w.device(),
                features,
                WIDTH,
                channels_last(output, CHANNELS, BANDS / 8),
                None,
            )?,
            layers: (0..24).map(|i| Layer::load(w, i)).collect::<Result<_>>()?,
            post_norm: Norm::load(w, "audio_tower.ln_post", WIDTH)?,
            proj1: Projection::load(w, "audio_tower.proj1", WIDTH, WIDTH)?,
            proj2: Projection::load(w, "audio_tower.proj2", WIDTH, OUTPUT)?,
            align_norm: Norm::load(w, "align.norm", OUTPUT)?,
            align1: Projection::load(w, "align.proj", OUTPUT, 16384)?,
            align2: Projection::load(w, "align.proj2", 16384, OUTPUT)?,
            scale: w.get("align.out_scale", &[])?[0],
        })
    }

    /// One projected vector per 8 mel frames, rounded up separately
    /// inside each one-second convolution chunk.
    pub fn encode(&self, pcm: &[f32]) -> Result<Vec<f32>> {
        self.encode_with(pcm, CHUNK)
    }

    /// State detection uses its own convolution boundaries. Feed a rolling
    /// 3.84-second window, left-padded with silence at the start of a turn.
    pub fn encode_state(&mut self, pcm: &[f32]) -> Result<Vec<f32>> {
        Ok(self.encode_state_array(pcm)?.to_f32()?)
    }

    pub(crate) fn encode_state_array(&mut self, pcm: &[f32]) -> Result<Array> {
        ensure!(
            pcm.len() == WINDOW * STATE_CHUNK * HOP,
            "expected 24 microphone frames"
        );
        ensure!(
            pcm.iter().all(|x| x.is_finite()),
            "nonfinite microphone input"
        );
        let mel = self.mel.extract(pcm, Some(&mut self.spectrum));
        let chunks = mel.chunks_exact(STATE_CHUNK * BANDS);
        let mut missing = Vec::new();
        // Window stride is 16 mel hops, so chunks realign after three
        // microphone frames. Compare *normalized* features: reflected
        // boundaries and the running peak can change overlapping chunks.
        for chunk in chunks.clone() {
            if !self.state_cache.iter().any(|entry| entry.mel == chunk) && !missing.contains(&chunk)
            {
                missing.push(chunk);
            }
        }
        if !missing.is_empty() {
            let conv = self.state_convolutions(&missing)?;
            self.device.submit()?;
            let rows = STATE_ROWS;
            let new = self.positioned(&conv, rows)?;
            for (i, chunk) in missing.into_iter().enumerate() {
                self.state_cache.push_back(CachedChunk {
                    mel: chunk.to_vec(),
                    positioned: new.slice(i * rows, rows, 0, WIDTH)?,
                    conv: conv.slice(i * rows, rows, 0, conv.shape()[1])?,
                });
            }
        }
        let mut parts = Vec::with_capacity(WINDOW);
        for chunk in chunks {
            let idx = self
                .state_cache
                .iter()
                .position(|entry| entry.mel == chunk)
                .unwrap();
            let entry = self.state_cache.remove(idx).unwrap();
            parts.push(entry.positioned.clone());
            self.state_cache.push_back(entry);
        }
        while self.state_cache.len() > 3 * WINDOW {
            self.state_cache.pop_front();
        }
        // Attention is bidirectional, so only the convolutional front end
        // can be reused when any part of the window changes.
        self.project(Array::concat(&parts, false)?)
    }

    fn encode_with(&self, pcm: &[f32], chunk: usize) -> Result<Vec<f32>> {
        ensure!(
            !pcm.is_empty() && pcm.iter().all(|x| x.is_finite()),
            "empty or nonfinite microphone input"
        );
        let mel = self.mel.features(pcm);
        let time = chunk.min(mel.len() / BANDS);
        let mut output = Vec::new();
        // Each attention window spans up to eight convolution chunks.
        for window in mel.chunks(time * BANDS * WINDOW) {
            output.extend(self.project(self.downsample(window, time)?)?.to_f32()?);
        }
        Ok(output)
    }

    fn project(&self, mut x: Array) -> Result<Array> {
        for (i, layer) in self.layers.iter().enumerate() {
            x = layer.forward(&x)?;
            // Give the speech queue a submission boundary before another
            // pair of large projection matrices starts reading weights.
            if (i + 1) % 2 == 0 {
                self.device.submit()?;
            }
        }
        let x = self.proj1.gelu(&self.post_norm.forward(&x)?)?;
        let x = self.proj2.forward_array(&x)?;
        let x = self.align1.gelu(&self.align_norm.forward(&x)?)?;
        let x = self.align2.forward_array(&x)?.unary(0, self.scale)?;
        Ok(x)
    }

    // Three stride-two 3x3 convolutions have a 15-hop receptive field.
    // Row zero has left padding at all three stages. Its shorter key
    // can only match another row zero, even for constant mel inputs.
    fn cached_center(&self, chunk: &[f32], row: usize) -> Option<(&Array, usize)> {
        let field = |i: usize| (8 * i).saturating_sub(7) * BANDS..(8 * i + 8) * BANDS;
        let key = &chunk[field(row)];
        self.state_cache.iter().rev().find_map(|entry| {
            (0..STATE_ROWS)
                .find(|&i| key == &entry.mel[field(i)])
                .map(|i| (&entry.conv, i))
        })
    }

    // Group consecutive misses by length for batched Metal products.
    // Start interior runs one row early and discard that row, so padding
    // cannot reach any of the retained centers. Reapply positions only
    // after restoring the original order of the six rows per chunk.
    fn state_convolutions(&self, missing: &[&[f32]]) -> Result<Array> {
        const DEPTH: usize = BANDS / 8 * CHANNELS;
        let mut parts = Vec::new();
        let mut batches: [Vec<_>; STATE_ROWS] = Default::default();
        for &chunk in missing {
            let mut first: usize = 0;
            for row in 0..=STATE_ROWS {
                let hit = if row == STATE_ROWS {
                    None
                } else if let Some(hit) = self.cached_center(chunk, row) {
                    Some(hit)
                } else {
                    continue;
                };
                if first < row {
                    let start = first.saturating_sub(1);
                    let input = &chunk[start * 8 * BANDS..row * 8 * BANDS];
                    batches[row - start - 1].push((parts.len(), input, first - start));
                    parts.push(None);
                }
                if let Some((source, from)) = hit {
                    parts.push(Some(source.slice(from, 1, 0, DEPTH)?));
                }
                first = row + 1;
            }
        }
        for (idx, batch) in batches.iter().enumerate() {
            if batch.is_empty() {
                continue;
            }
            let rows = idx + 1;
            let data: Vec<_> = batch
                .iter()
                .flat_map(|(_, x, _)| x.iter().copied())
                .collect();
            let fresh = self.convolutions(&data, rows * 8)?;
            for (i, &(slot, _, skip)) in batch.iter().enumerate() {
                parts[slot] = Some(fresh.slice(i * rows + skip, rows - skip, 0, DEPTH)?);
            }
        }
        let parts = parts
            .into_iter()
            .map(|x| x.expect("unfilled convolution run"))
            .collect::<Vec<_>>();
        Ok(Array::concat(&parts, false)?)
    }

    fn downsample(&self, mel: &[f32], time: usize) -> Result<Array> {
        self.positioned(&self.convolutions(mel, time)?, time.div_ceil(8))
    }

    fn convolutions(&self, mel: &[f32], mut time: usize) -> Result<Array> {
        let frames = mel.len() / BANDS;
        let batch = frames.div_ceil(time);
        let valid = (frames / time) * time.div_ceil(8) + (frames % time).div_ceil(8);
        // First input has just one channel. Gather it on the CPU, padding
        // the final chunk to match its neighbors before applying any bias.
        let values: Vec<_> = patches(batch, time, BANDS)
            .into_iter()
            .map(|i| mel.get(i as usize).copied().unwrap_or_default())
            .collect();
        let cols = Array::from_f32(&self.device, values.len() / 9, 9, &values)?;
        let [first, second, third] = &self.conv;
        time = time.div_ceil(2);
        let cols = cols.audio_patches(time, BANDS / 2, &first.bias, Some(&first.weight))?;
        let x = cols.audio_conv(&second.weight)?;
        time = time.div_ceil(2);
        let cols = x.audio_patches(time, BANDS / 4, &second.bias, None)?;
        let x = cols
            .audio_conv(&third.weight)?
            .add(&third.bias)?
            .gelu(false)?;
        time = time.div_ceil(2);
        let x = x.reshape(batch * time, BANDS / 8 * CHANNELS)?;
        let x = if valid == batch * time {
            x
        } else {
            x.slice(0, valid, 0, BANDS / 8 * CHANNELS)?
        };
        Ok(x)
    }

    fn positioned(&self, x: &Array, time: usize) -> Result<Array> {
        let valid = x.shape()[0];
        let x = self.conv_out.forward_array(x)?;
        // Sinusoidal positions restart at zero for each convolution chunk.
        let mut pos = vec![0.; valid * WIDTH];
        let step = 10000_f32.ln() / (WIDTH / 2 - 1) as f32;
        for (i, row) in pos.chunks_exact_mut(WIDTH).enumerate() {
            for j in 0..WIDTH / 2 {
                let angle = (i % time) as f32 * (-step * j as f32).exp();
                (row[j], row[j + WIDTH / 2]) = angle.sin_cos();
            }
        }
        Ok(x.add(&Array::from_f32(&self.device, valid, WIDTH, &pos)?)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn convolution_layout_and_padding() {
        let idx = patches(2, 3, 2);
        // Last pixel of chunk zero and first pixel of chunk one are
        // separated by padding, even though they share the same array.
        assert_eq!(&idx[9..18], &[12, 12, 12, 2, 4, 12, 3, 5, 12]);
        assert_eq!(&idx[18..27], &[12, 12, 12, 12, 6, 8, 12, 7, 9]);
        assert_eq!(
            channels_last(vec![0., 1., 2., 3., 4., 5.], 2, 3),
            [0., 3., 1., 4., 2., 5.]
        );
    }

    #[test]
    #[ignore = "requires Metal"]
    fn fused_frontend_matches_ordered_convolution_and_padding() -> Result<()> {
        let device = Device::new()?;
        let values = |n| (0..n).map(|i| (i as f32 * 0.037).sin()).collect::<Vec<_>>();
        let weights = values(CHANNELS * 9);
        let w = Array::from_f32(&device, CHANNELS, 9, &weights)?;
        let bias = Array::from_f32(&device, 1, CHANNELS, &values(CHANNELS))?;
        // Include the four-chunk failure shape and partial final chunks.
        for (batch, time, freq) in [(4, 24, 64), (2, 25, 32), (2, 1, 1)] {
            let rows = batch * time * freq;
            let input = values(rows * 9);
            let mel = Array::from_f32(&device, rows, 9, &input)?;
            let projected: Vec<_> = input
                .chunks_exact(9)
                .flat_map(|patch| {
                    weights.chunks_exact(9).map(move |w| {
                        patch
                            .iter()
                            .zip(w)
                            .fold(0f32, |sum, (&x, &y)| x.mul_add(y, sum))
                    })
                })
                .collect();
            let x = Array::from_f32(&device, rows, CHANNELS, &projected)?;
            let padded = Array::concat(
                &[
                    x.add(&bias)?.gelu(false)?,
                    Array::zeros(&device, 1, CHANNELS)?,
                ],
                false,
            )?;
            let reference = padded.gather_rows(&patches(batch, time, freq))?.to_f32()?;
            for (src, weight) in [(&mel, Some(&w)), (&x, None)] {
                let actual = src.audio_patches(time, freq, &bias, weight)?.to_f32()?;
                assert_eq!(actual.len(), reference.len());
                for (i, (&a, &b)) in actual.iter().zip(&reference).enumerate() {
                    assert!(
                        a.is_finite() && a.to_bits() == b.to_bits(),
                        "pixel {i}: {a} vs {b}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires EdgeIn 2B audio weights and an idle Metal GPU"]
    fn tower_matches_separate_fp32_projections() -> Result<()> {
        use std::time::{Duration, Instant};
        let device = Device::new()?;
        let file = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../models/edgein/model-v2m-audio.safetensors");
        let w = Weights::open(&file, &device)?;
        let input: Vec<_> = (0..48 * WIDTH).map(|i| (i as f32 * 0.017).sin()).collect();
        let mut x = Array::from_f32(&device, 48, WIDTH, &input)?;
        let mut totals = [Duration::ZERO; 2];
        for i in 0..24 {
            let layer = Layer::load(&w, i)?;
            let projection = |name: &str, cols, rows| -> Result<_> {
                let prefix = format!("audio_tower.layers.{i}.{name}");
                let weight = w.get(&format!("{prefix}.weight"), &[rows, cols])?;
                let bias = w.get(&format!("{prefix}.bias"), &[rows])?;
                let dense = Array::from_f32(&device, rows, cols, &weight)?;
                let packed = AcousticWeight::new(&dense)?;
                let b = Array::from_f32(&device, 1, rows, &bias)?;
                Ok(move |a: &Array| packed.project(a)?.add(&b))
            };
            let q = projection("self_attn.q_proj", WIDTH, WIDTH)?;
            let k = projection("self_attn.k_proj", WIDTH, WIDTH)?;
            let v = projection("self_attn.v_proj", WIDTH, WIDTH)?;
            let out = projection("self_attn.out_proj", WIDTH, WIDTH)?;
            let fc1 = projection("fc1", WIDTH, 4096)?;
            let fc2 = projection("fc2", 4096, WIDTH)?;
            let separate = || -> Result<Array> {
                let h = layer.attn_norm.forward(&x)?;
                let a = q(&h)?.attention(&k(&h)?, &v(&h)?, 16, 16, false)?;
                let stream = x.add(&out(&a)?)?;
                let f = fc1(&layer.final_norm.forward(&stream)?)?.gelu(false)?;
                Ok(stream.add(&fc2(&f)?)?)
            };
            let reference = separate()?.to_f32()?;
            let next = layer.forward(&x)?;
            for (j, (got, want)) in next.to_f32()?.iter().zip(reference).enumerate() {
                assert_eq!(got.to_bits(), want.to_bits(), "layer {i}, element {j}");
            }
            // Alternate order after warmup. Timings are diagnostic only.
            for mode in [0, 1, 1, 0] {
                let start = Instant::now();
                for _ in 0..4 {
                    if mode == 0 {
                        separate()?;
                    } else {
                        layer.forward(&x)?;
                    }
                }
                device.synchronize()?;
                totals[mode] += start.elapsed();
            }
            x = next;
        }
        eprintln!(
            "24 layers, separate {:?}, fused {:?}",
            totals[0] / 8,
            totals[1] / 8
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires EdgeIn 2B audio weights and a Metal GPU"]
    fn audio_vectors() -> Result<()> {
        let device = Device::new()?;
        let file = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../models/edgein/model-v2m-audio.safetensors");
        let w = Weights::open(&file, &device)?;
        let mut encoder = AudioEncoder::load(&w)?;
        let mut packed_bytes = 0;
        let mut dense_bytes = 0;
        for layer in &encoder.layers {
            for (projection, inputs) in [
                (&layer.qkv, WIDTH),
                (&layer.out, WIDTH),
                (&layer.fc1, WIDTH),
                (&layer.fc2, 4096),
            ] {
                packed_bytes += projection.weight.storage_bytes();
                dense_bytes += inputs * projection.bias.len() * size_of::<f32>();
            }
        }
        assert!(packed_bytes <= dense_bytes);
        eprintln!("tower projection bytes: {packed_bytes} vs {dense_bytes} dense");
        // Check both boundaries, an interior run and changes just
        // inside the convolution halo against a cold Metal pass.
        let mel: Vec<_> = (0..(STATE_CHUNK + SHIFT) * BANDS)
            .map(|i| (i as f32 * 0.017).sin())
            .collect();
        let old = &mel[..STATE_CHUNK * BANDS];
        let conv = encoder.convolutions(old, STATE_CHUNK)?;
        encoder.state_cache.push_back(CachedChunk {
            mel: old.to_vec(),
            positioned: encoder.positioned(&conv, STATE_ROWS)?,
            conv,
        });
        let mut shifted = mel[SHIFT * BANDS..].to_vec();
        assert!(encoder.cached_center(&shifted, 0).is_none());
        assert_eq!(encoder.cached_center(&shifted, 1).unwrap().1, 3);
        let mut inputs = vec![shifted.clone()];
        shifted[BANDS] += 0.25;
        assert!(encoder.cached_center(&shifted, 1).is_none());
        assert!(encoder.cached_center(&shifted, 2).is_some());
        inputs.push(shifted);
        for i in 0..STATE_ROWS {
            let mut changed = old.to_vec();
            changed[(8 * i + 7) * BANDS] -= 0.5;
            assert!(encoder.cached_center(&changed, i).is_none());
            inputs.push(changed);
        }
        let chunks: Vec<_> = inputs.iter().map(Vec::as_slice).collect();
        let got = encoder.state_convolutions(&chunks)?.to_f32()?;
        let want = encoder
            .convolutions(&inputs.concat(), STATE_CHUNK)?
            .to_f32()?;
        assert!(
            got.iter()
                .zip(&want)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        encoder.state_cache.clear();
        let pcm = vec![0.; 24 * 2560];
        assert!(encoder.encode_state(&pcm[1..]).is_err());
        assert!(encoder.encode(&[f32::NAN]).is_err());
        let state = encoder.encode_state(&pcm)?;
        let speech = encoder.encode(&pcm)?;
        for (v, n) in [(&state, 48), (&speech, 50)] {
            assert_eq!(v.len(), n * OUTPUT);
            assert!(v.iter().all(|x| x.is_finite()));
            assert!(v.iter().any(|x| x.abs() > 1e-4));
        }
        // With silent, repeated convolution chunks and no causal mask,
        // positions at equal offsets must produce the same vectors.
        for (a, b) in state.iter().zip(&state[6 * OUTPUT..]) {
            assert!((a - b).abs() < 1e-4, "nonperiodic silence: {a}, {b}");
        }
        // Repeated chunks share the convolution output, but an updated
        // running mel floor must invalidate that match.
        assert_eq!(encoder.state_cache.len(), 1);
        let mut window = pcm;
        for i in 0..6 {
            window.rotate_left(2560);
            for (j, sample) in window[23 * 2560..].iter_mut().enumerate() {
                *sample = (j as f32 * 0.13).sin() * if i == 3 { 1. } else { 0.001 };
            }
            let cached = encoder.encode_state(&window)?;
            let full = encoder.encode_with(&window, STATE_CHUNK)?;
            let error = cached
                .iter()
                .zip(full)
                .map(|(a, b)| (a - b).abs())
                .fold(0., f32::max);
            assert!(error < 1e-3, "window {i}, cached vs full: {error}");
        }
        Ok(())
    }

    #[test]
    fn sliding_spectrum_matches_full_fft_at_edges_and_after_a_discontinuity() {
        let mel = Mel::new();
        let mut cache = SpectrumCache::default();
        let mut pcm = vec![0.; WINDOW * STATE_CHUNK * HOP];
        for i in 0..32 {
            pcm.rotate_left(SHIFT * HOP);
            if i == 16 {
                pcm[3 * HOP] = -0.75;
            }
            let gain = if i % 7 == 0 { 1.0 } else { 0.0001 };
            let start = pcm.len() - SHIFT * HOP;
            for (j, value) in pcm[start..].iter_mut().enumerate() {
                *value = gain * ((i * 53 + j) as f32 * 0.085).sin();
            }
            let got = mel.extract(&pcm, Some(&mut cache));
            let want = mel.features(&pcm);
            assert!(
                got.iter()
                    .zip(&want)
                    .all(|(x, y)| x.to_bits() == y.to_bits()),
                "frame {i}"
            );
        }
    }

    #[test]
    fn mel_silence_and_1khz_tone() {
        let extract = Mel::new();
        let silence = extract.features(&[0.; 2560]);
        assert_eq!(silence.len(), 16 * BANDS);
        assert!(silence.iter().all(|&x| x == -1.5));
        // A 1 kHz sinusoid lands exactly in FFT bin 25. Periodic Hann
        // spreads it across three bins with powers 2500, 10000, 2500.
        let tone: Vec<_> = (0..2560)
            .map(|i| (std::f64::consts::TAU * i as f64 / 16.).sin() as f32)
            .collect();
        let features = extract.features(&tone);
        for (y, expected) in features[8 * BANDS + 40..]
            .iter()
            .zip([1.501017, 1.508334, 1.624961, 1.446985, 1.395865])
        {
            assert!((y - expected).abs() < 1e-5, "{y} != {expected}");
        }
    }

    #[test]
    fn running_floor_never_rewrites_previous_blocks() {
        let extract = Mel::new();
        let mut input = vec![0.; 16000 * 3];
        input[24000] = 1.;
        let features = extract.features(&input);
        assert!(features[..100 * BANDS].iter().all(|&x| x == -1.5));
        assert!(features[100 * BANDS] > -1.5);
        assert_eq!(features[100 * BANDS], features[200 * BANDS]);
    }
}
