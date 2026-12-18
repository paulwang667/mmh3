//! CPU reference for the ACE spectral audio decoder (SpecDecoder):
//! 1-D bottleneck → pre-split block → per-channel DecoderBlocks
//! (Conv2d + ConvTranspose2d + SnakeBeta) → 7x7 head → centered ISTFT.
//! Chunk ownership mirrors the official streaming decoder
//! (chunk_frames=128, overlap=32, stable midpoint handover).
//! Semantics: `ace-music/P2_DIT_SPEC.md` §decoder, verified against
//! `audio_decoder_model.py` / `audio_decoder.py`.

use crate::weights::WeightFile;
use std::path::Path;

pub struct SpecDecoder {
    w: WeightFile,
    c0: usize,
    chunk: usize,
    overlap: usize,
    samples_per_latent: usize,
}

/// [C][H][W] flat tensor.
struct Tensor3 {
    c: usize,
    h: usize,
    wdt: usize,
    data: Vec<f32>,
}

impl Tensor3 {
    fn zeros(c: usize, h: usize, wdt: usize) -> Self {
        Self {
            c,
            h,
            wdt,
            data: vec![0.0; c * h * wdt],
        }
    }
    fn idx(&self, ch: usize, y: usize, x: usize) -> usize {
        (ch * self.h + y) * self.wdt + x
    }
}

fn snake1d(x: &mut [f32], channels: usize, time: usize, alpha: &[f32], inv_beta: &[f32]) {
    for c in 0..channels {
        let a = alpha[c];
        let ib = inv_beta[c];
        for t in 0..time {
            let v = x[c * time + t];
            let s = (v * a).sin();
            x[c * time + t] = v + s * s * ib;
        }
    }
}

fn snake2d(x: &mut Tensor3, alpha: &[f32], inv_beta: &[f32]) {
    let freqs = x.wdt;
    debug_assert_eq!(alpha.len(), freqs);
    for c in 0..x.c {
        for h in 0..x.h {
            for f in 0..freqs {
                let i = x.idx(c, h, f);
                let v = x.data[i];
                let s = (v * alpha[f]).sin();
                x.data[i] = v + s * s * inv_beta[f];
            }
        }
    }
}

/// Conv2d with bundle weight layout [out][kh][kw][in], zero padding.
fn conv2d(
    w: &WeightFile,
    name: &str,
    x: &Tensor3,
    out_ch: usize,
    kh: usize,
    kw: usize,
    pad_h: usize,
    pad_w: usize,
) -> Result<Tensor3, String> {
    let weight = w.f32_tensor(&format!("{name}.weight"))?;
    let bias = w.f32_tensor(&format!("{name}.bias"))?;
    let out_h = x.h + 2 * pad_h + 1 - kh;
    let out_w = x.wdt + 2 * pad_w + 1 - kw;
    let mut y = Tensor3::zeros(out_ch, out_h, out_w);
    // Tap-major accumulation: innermost loop walks one input plane and
    // one output plane contiguously (vectorisable), weights streaming
    // once per (out, tap, in) instead of per pixel.
    let plane = out_h * out_w;
    let weight = &weight;
    let bias = &bias;
    let nthreads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(4);
    let chunk_ch = out_ch.div_ceil(nthreads.max(1)).max(1);
    std::thread::scope(|scope| {
        for (ci, y_chunk) in y.data.chunks_mut(plane * chunk_ch).enumerate() {
            let o_start = ci * chunk_ch;
            let o_end = (o_start + chunk_ch).min(out_ch);
            scope.spawn(move || {
            for o in o_start..o_end {
        let o_base = (o - o_start) * plane;
        for v in &mut y_chunk[o_base..o_base + plane] {
            *v = bias[o];
        }
        for dy in 0..kh {
            for dx in 0..kw {
                let w_row = ((o * kh + dy) * kw + dx) * x.c;
                for i in 0..x.c {
                    let wv = weight[w_row + i];
                    if wv == 0.0 {
                        continue;
                    }
                    let x_base = i * x.h * x.wdt;
                    for oy in 0..out_h {
                        let iy = oy as isize + dy as isize - pad_h as isize;
                        if iy < 0 || iy as usize >= x.h {
                            continue;
                        }
                        let iy = iy as usize;
                        let x_row = x_base + iy * x.wdt;
                        let y_row = o_base + oy * out_w;
                        // ox range where ix = ox+dx-pad_w in [0, x.wdt).
                        let ox_lo = (pad_w as isize - dx as isize).max(0) as usize;
                        let ox_hi = (x.wdt as isize + pad_w as isize - dx as isize)
                            .clamp(0, out_w as isize) as usize;
                        if ox_lo >= ox_hi {
                            continue;
                        }
                        let x_off = x_row + (ox_lo + dx - pad_w);
                        for ox in ox_lo..ox_hi {
                            y_chunk[y_row + ox] += wv * x.data[x_off + (ox - ox_lo)];
                        }
                    }
                }
            }
        }
            }
            });
        }
    });
    Ok(y)
}

/// ConvTranspose2d with bundle weight layout [out][kh][kw][in]
/// (PyTorch ConvTranspose2d weight is [in][out][kh][kw]; the bundle
/// stores [out][kh][kw][in], undone by permute(3,0,1,2) officially).
fn conv_transpose2d(
    w: &WeightFile,
    name: &str,
    x: &Tensor3,
    out_ch: usize,
    kh: usize,
    kw: usize,
    stride_h: usize,
    stride_w: usize,
    pad_h: usize,
    pad_w: usize,
) -> Result<Tensor3, String> {
    let weight = w.f32_tensor(&format!("{name}.weight"))?;
    let bias = w.f32_tensor(&format!("{name}.bias"))?;
    let out_h = (x.h - 1) * stride_h + kh - 2 * pad_h;
    let out_w = (x.wdt - 1) * stride_w + kw - 2 * pad_w;
    let mut y = Tensor3::zeros(out_ch, out_h, out_w);
    let plane = out_h * out_w;
    let weight = &weight;
    let bias = &bias;
    let nthreads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(4);
    let chunk_ch = out_ch.div_ceil(nthreads.max(1)).max(1);
    std::thread::scope(|scope| {
        for (ci, y_chunk) in y.data.chunks_mut(plane * chunk_ch).enumerate() {
            let o_start = ci * chunk_ch;
            let o_end = (o_start + chunk_ch).min(out_ch);
            scope.spawn(move || {
            for o in o_start..o_end {
        let o_base = (o - o_start) * plane;
        for v in &mut y_chunk[o_base..o_base + plane] {
            *v = bias[o];
        }
        // Gather form: y[o][oy][ox] sums x[i][(oy+pad-dy)/st][...] over
        // taps where (oy+pad-dy) is a multiple of the stride.
        for dy in 0..kh {
            for dx in 0..kw {
                let w_row = ((o * kh + dy) * kw + dx) * x.c;
                for i in 0..x.c {
                    let wv = weight[w_row + i];
                    if wv == 0.0 {
                        continue;
                    }
                    let x_base = i * x.h * x.wdt;
                    for oy in 0..out_h {
                        let numer_y = oy as isize + pad_h as isize - dy as isize;
                        if numer_y < 0 || numer_y as usize % stride_h != 0 {
                            continue;
                        }
                        let iy = (numer_y as usize) / stride_h;
                        if iy >= x.h {
                            continue;
                        }
                        let x_row = x_base + iy * x.wdt;
                        let y_row = o_base + oy * out_w;
                        for ox in 0..out_w {
                            let numer_x = ox as isize + pad_w as isize - dx as isize;
                            if numer_x < 0 || numer_x as usize % stride_w != 0 {
                                continue;
                            }
                            let ix = (numer_x as usize) / stride_w;
                            if ix >= x.wdt {
                                continue;
                            }
                            y_chunk[y_row + ox] += wv * x.data[x_row + ix];
                        }
                    }
                }
            }
        }
            }
            });
        }
    });
    Ok(y)
}

/// 1x1 conv over a [C][T] tensor with a [out][in] bundle weight.
fn conv1x1(
    w: &WeightFile,
    name: &str,
    x: &[f32],
    in_ch: usize,
    time: usize,
    out_ch: usize,
) -> Result<Vec<f32>, String> {
    let weight = w.f32_tensor(&format!("{name}.weight"))?;
    let bias = w.f32_tensor(&format!("{name}.bias"))?;
    let mut y = vec![0.0f32; out_ch * time];
    let weight = &weight;
    let bias = &bias;
    let nthreads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(4);
    let chunk_ch = out_ch.div_ceil(nthreads.max(1)).max(1);
    std::thread::scope(|scope| {
        for (ci, y_chunk) in y.chunks_mut(time * chunk_ch).enumerate() {
            let o_start = ci * chunk_ch;
            let o_end = (o_start + chunk_ch).min(out_ch);
            scope.spawn(move || {
                for o in o_start..o_end {
                    let base = (o - o_start) * time;
                    for t in 0..time {
                        let mut acc = bias[o];
                        for i in 0..in_ch {
                            acc += weight[o * in_ch + i] * x[i * time + t];
                        }
                        y_chunk[base + t] = acc;
                    }
                }
            });
        }
    });
    Ok(y)
}

fn kernel_and_padding(stride: usize) -> (usize, usize) {
    let k = (2 * stride).max(3);
    (k, (k - stride) / 2)
}

impl SpecDecoder {
    pub fn tensor_count(&self) -> usize {
        self.w.tensor_count()
    }

    pub fn open(weights_path: &Path, c0: usize, chunk: usize, overlap: usize, samples_per_latent: usize) -> Result<Self, String> {
        Ok(Self {
            w: WeightFile::open(weights_path)?,
            c0,
            chunk,
            overlap,
            samples_per_latent,
        })
    }

    fn snake1(&self, prefix: &str, x: &mut [f32], channels: usize, time: usize) -> Result<(), String> {
        let alpha = self.w.f32_tensor(&format!("{prefix}.alpha"))?;
        let inv_beta = self.w.f32_tensor(&format!("{prefix}.inverse_beta"))?;
        snake1d(x, channels, time, &alpha, &inv_beta);
        Ok(())
    }

    fn snake2(&self, prefix: &str, x: &mut Tensor3) -> Result<(), String> {
        let alpha = self.w.f32_tensor(&format!("{prefix}.alpha"))?;
        let inv_beta = self.w.f32_tensor(&format!("{prefix}.inverse_beta"))?;
        snake2d(x, &alpha, &inv_beta);
        Ok(())
    }

    fn decoder_block(
        &self,
        prefix: &str,
        x: &Tensor3,
        in_ch: usize,
        out_ch: usize,
        stride: (usize, usize),
    ) -> Result<Tensor3, String> {
        // shortcut: 1x1 projection (if channels differ) + nearest upsample.
        let has_shortcut = in_ch != out_ch || stride != (1, 1);
        let shortcut: Tensor3 = if has_shortcut {
            let mut s = Tensor3::zeros(out_ch, x.h, x.wdt);
            let wp = self.w.f32_tensor(&format!("{prefix}projection.weight"))?;
            let bp = self.w.f32_tensor(&format!("{prefix}projection.bias"))?;
            for o in 0..out_ch {
                for y in 0..x.h {
                    for xx in 0..x.wdt {
                        let mut acc = bp[o];
                        for i in 0..in_ch {
                            acc += wp[o * in_ch + i] * x.data[x.idx(i, y, xx)];
                        }
                        let si = s.idx(o, y, xx);
                        s.data[si] = acc;
                    }
                }
            }
            if stride != (1, 1) {
                let up = Tensor3::zeros(out_ch, x.h * stride.0, x.wdt * stride.1);
                let mut up = up;
                for o in 0..out_ch {
                    for y in 0..x.h {
                        for xx in 0..x.wdt {
                            let v = s.data[s.idx(o, y, xx)];
                            for dy in 0..stride.0 {
                                for dx in 0..stride.1 {
                                    let i = up.idx(o, y * stride.0 + dy, xx * stride.1 + dx);
                                    up.data[i] = v;
                                }
                            }
                        }
                    }
                }
                up
            } else {
                s
            }
        } else {
            Tensor3 {
                c: x.c,
                h: x.h,
                wdt: x.wdt,
                data: x.data.clone(),
            }
        };

        // act -> conv1(3x3 pad1) -> act -> transposed conv
        let mut a = Tensor3 {
            c: x.c,
            h: x.h,
            wdt: x.wdt,
            data: x.data.clone(),
        };
        self.snake2(&format!("{prefix}act"), &mut a)?;
        let mut y = conv2d(&self.w, &format!("{prefix}conv1"), &a, out_ch, 3, 3, 1, 1)?;
        self.snake2(&format!("{prefix}act"), &mut y)?;
        let (kt, pt) = kernel_and_padding(stride.0);
        let (kf, pf) = kernel_and_padding(stride.1);
        let mut out = conv_transpose2d(
            &self.w,
            &format!("{prefix}transposed_conv"),
            &y,
            out_ch,
            kt,
            kf,
            stride.0,
            stride.1,
            pt,
            pf,
        )?;
        // Center-crop guard to shortcut size.
        if out.h != shortcut.h || out.wdt != shortcut.wdt {
            let start_h = (out.h - shortcut.h) / 2;
            let start_f = (out.wdt - shortcut.wdt) / 2;
            let mut cropped = Tensor3::zeros(out.c, shortcut.h, shortcut.wdt);
            for c in 0..out.c {
                for yy in 0..shortcut.h {
                    for xx in 0..shortcut.wdt {
                        let ci = cropped.idx(c, yy, xx);
                        let oi = out.idx(c, start_h + yy, start_f + xx);
                        cropped.data[ci] = out.data[oi];
                    }
                }
            }
            out = cropped;
        }
        for (a, b) in out.data.iter_mut().zip(&shortcut.data) {
            *a += b;
        }
        Ok(out)
    }

    fn branch(&self, z: &Tensor3) -> Result<Tensor3, String> {
        let c0 = self.c0;
        let specs: [(usize, usize, (usize, usize)); 7] = [
            (8, 8, (2, 2)),
            (8, 4, (2, 2)),
            (4, 4, (1, 2)),
            (4, 4, (1, 2)),
            (4, 2, (1, 4)),
            (2, 2, (1, 2)),
            (2, 1, (1, 2)),
        ];
        let mut cur = Tensor3 {
            c: z.c,
            h: z.h,
            wdt: z.wdt,
            data: z.data.clone(),
        };
        for (i, (im, om, st)) in specs.iter().enumerate() {
            cur = self.decoder_block(
                &format!("decoder_stream.{i}."),
                &cur,
                im * c0,
                om * c0,
                *st,
            )?;
        }
        conv2d(&self.w, "output_conv", &cur, 2, 7, 7, 3, 3)
    }

    /// Network forward: latent [frames][128] -> per-channel spectra
    /// [2][frames_out][freq] real/imag pairs per ear.
    fn network(&self, latent: &[f32]) -> Result<(Tensor3, Tensor3), String> {
        let frames = latent.len() / 128;
        let c0 = self.c0;
        // bottleneck: [128][T] -> act -> conv1 [64*C0][128] -> act2 -> conv2
        let mut z: Vec<f32> = vec![0.0; 128 * frames];
        for t in 0..frames {
            for c in 0..128 {
                z[c * frames + t] = latent[t * 128 + c];
            }
        }
        let shortcut = conv1x1(&self.w, "bottleneck_block.shortcut", &z, 128, frames, 64 * c0)?;
        self.snake1("bottleneck_block.act", &mut z, 128, frames)?;
        let mut z = conv1x1(&self.w, "bottleneck_block.conv1", &z, 128, frames, 64 * c0)?;
        self.snake1("bottleneck_block.act2", &mut z, 64 * c0, frames)?;
        let mut z = conv1x1(&self.w, "bottleneck_block.conv2", &z, 64 * c0, frames, 64 * c0)?;
        for (a, b) in z.iter_mut().zip(&shortcut) {
            *a += b;
        }
        // Reshape [64*C0][T] -> [8*C0][T][8]: channel c*8+f.
        let mut t3 = Tensor3::zeros(8 * c0, frames, 8);
        for ch in 0..8 * c0 {
            for f in 0..8 {
                for t in 0..frames {
                    let ti = t3.idx(ch, t, f);
                    t3.data[ti] = z[(ch * 8 + f) * frames + t];
                }
            }
        }
        let z = self.decoder_block("pre_split_block.", &t3, 8 * c0, 16 * c0, (1, 1))?;
        // Split channels into halves (left/right branches).
        let half = z.c / 2;
        let left = Tensor3 {
            c: half,
            h: z.h,
            wdt: z.wdt,
            data: z.data[..half * z.h * z.wdt].to_vec(),
        };
        let right = Tensor3 {
            c: half,
            h: z.h,
            wdt: z.wdt,
            data: z.data[half * z.h * z.wdt..].to_vec(),
        };
        Ok((self.branch(&left)?, self.branch(&right)?))
    }

    fn decode_chunk(&self, latent: &[f32]) -> Result<Vec<f32>, String> {
        // latent: [frames][128] -> interleaved stereo [samples][2]
        let frames = latent.len() / 128;
        let (left, right) = self.network(latent)?;
        let original = frames * self.samples_per_latent;
        let lw = istft_channel_flat(&left.data, left.h, left.wdt, original);
        let rw = istft_channel_flat(&right.data, right.h, right.wdt, original);
        let mut out = Vec::with_capacity(original * 2);
        for i in 0..original {
            out.push(lw[i]);
            out.push(rw[i]);
        }
        Ok(out)
    }

    /// Full decode with chunk ownership (no crossfade; stable
    /// midpoint handover between overlapping chunks).
    pub fn decode(&self, latent: &[f32]) -> Result<Vec<f32>, String> {
        let total = latent.len() / 128;
        let spl = self.samples_per_latent;
        if total == 0 {
            return Ok(Vec::new());
        }
        let last = total.saturating_sub(self.chunk);
        let mut starts: Vec<usize> = (0..last).step_by((self.chunk - self.overlap).max(1)).collect();
        if starts.last() != Some(&last) {
            starts.push(last);
        }
        let mut out: Vec<f32> = Vec::new();
        let mut position = 0usize; // in samples
        for &start in &starts {
            let end = (start + self.chunk).min(total);
            let stable_end = if start == last {
                end
            } else {
                end - self.overlap / 2
            };
            if stable_end * spl <= position {
                continue;
            }
            let chunk_latent = &latent[start * 128..end * 128];
            let audio = self.decode_chunk(chunk_latent)?;
            let from = position - start * spl;
            let to = (stable_end - start) * spl;
            out.extend_from_slice(&audio[from * 2..to * 2]);
            position = stable_end * spl;
        }
        Ok(out)
    }
}

// ---- Centered ISTFT (4096-point, hop 480, Hann periodic) ----

const FFT_SIZE: usize = 4096;
type Complex = (f64, f64);

// Generate twiddles by the same FP64 recurrence as the original FFT.
// Evaluating sin/cos independently for every entry changes rounding.
static TWIDDLES: std::sync::LazyLock<Vec<Complex>> = std::sync::LazyLock::new(|| {
    let mut table = Vec::with_capacity(FFT_SIZE - 1);
    let mut len = 2;
    while len <= FFT_SIZE {
        let angle = 2.0 * std::f64::consts::PI / len as f64;
        let step = (angle.cos(), angle.sin());
        let mut w = (1.0, 0.0);
        for _ in 0..len / 2 {
            table.push(w);
            w = (w.0 * step.0 - w.1 * step.1, w.0 * step.1 + w.1 * step.0);
        }
        len *= 2;
    }
    table
});

// Input is already bit reversed. Only the real inverse is consumed.
fn inverse_fft(frame: &mut [Complex]) {
    let mut half = 1;
    let table = &*TWIDDLES;
    while half < FFT_SIZE {
        let twiddles = &table[half - 1..2 * half - 1];
        for chunk in frame.chunks_exact_mut(2 * half) {
            let (left, right) = chunk.split_at_mut(half);
            for ((u, v), w) in left.iter_mut().zip(right).zip(twiddles) {
                let t = (v.0 * w.0 - v.1 * w.1, v.0 * w.1 + v.1 * w.0);
                *v = (u.0 - t.0, u.1 - t.1);
                *u = (u.0 + t.0, u.1 + t.1);
            }
        }
        half *= 2;
    }
}

/// One ear spectrum [2][time][freq=2048] (real plane, then imag
/// plane, flattened) -> samples. Shared by the CPU and Metal decoders.
pub(crate) fn istft_channel_flat(
    data: &[f32],
    frames: usize,
    bins: usize,
    original_length: usize,
) -> Vec<f32> {
    let n_fft = FFT_SIZE;
    let hop = 480usize;
    let window: Vec<f64> = (0..n_fft)
        .map(|n| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * n as f64 / n_fft as f64).cos())
        .collect();
    let buf_len = (frames - 1) * hop + n_fft;
    let mut buf = vec![0.0f64; buf_len];
    let mut env = vec![0.0f64; buf_len];
    let mut frame = vec![(0.0, 0.0); n_fft];
    let reversed = |i: usize| i.reverse_bits() >> (usize::BITS - FFT_SIZE.ilog2());
    for t in 0..frames {
        // The output overwrites the entire scratch buffer. Rebuild both
        // halves and reset the padded Nyquist bin on every iteration.
        if bins != n_fft / 2 {
            frame.fill((0.0, 0.0));
        }
        frame[reversed(n_fft / 2)] = (0.0, 0.0);
        for f in 0..bins {
            let re = data[t * bins + f] as f64;
            let im = data[frames * bins + t * bins + f] as f64;
            frame[reversed(f)] = (re, im);
            if f != 0 {
                frame[reversed(n_fft - f)] = (re, -im);
            }
        }
        inverse_fft(&mut frame);
        let base = t * hop;
        for n in 0..n_fft {
            buf[base + n] += (frame[n].0 / n_fft as f64) * window[n];
            env[base + n] += window[n] * window[n];
        }
    }
    let mut out = vec![0.0f32; original_length];
    for k in 0..original_length {
        let idx = k + n_fft / 2;
        if idx < buf_len && env[idx] > 1e-10 {
            out[k] = (buf[idx] / env[idx]) as f32;
        }
    }
    out
}
