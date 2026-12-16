//! Metal spectral decoder (macOS). Activations stay on device through
//! the bottleneck/pre-split/decoder-stream stack (mmh3-metal
//! `spec_*` kernels); only the per-ear spectrum returns to host for
//! the (shared) CPU centered ISTFT.

#![cfg(target_os = "macos")]

use crate::decoder_cpu::istft_channel_flat;
use crate::weights::WeightFile;
use mmh3_metal::ops::Array;
use mmh3_metal::Device;

type MR<T> = Result<T, String>;

fn err<T>(r: mmh3_metal::Result<T>) -> MR<T> {
    r.map_err(|e| e.to_string())
}

// NOTE: 3x3 convs use the im2col path (MPS GEMM), whose summation
// order differs from the CPU reference; the per-slice sync in
// conv2d_im2col keeps it deterministic and matching (cos vs CPU
// reference > 0.99999 at 128-frame chunks).

struct BlockWeights {
    alpha: Array,
    inv_beta: Array,
    conv1_w: Array,
    conv1_b: Array,
    trans_w: Array,
    trans_b: Array,
    proj_w: Option<Array>,
    proj_b: Option<Array>,
}

fn up(w: &WeightFile, device: &Device, name: &str, rows: usize, cols: usize) -> MR<Array> {
    let data = w.f32_tensor(name)?;
    if data.len() != rows * cols {
        return Err(format!("{name}: {} elements, expected {rows}x{cols}", data.len()));
    }
    err(Array::from_f32(device, rows, cols, &data))
}

fn up_vec(w: &WeightFile, device: &Device, name: &str) -> MR<Array> {
    let data = w.f32_tensor(name)?;
    let n = data.len();
    err(Array::from_f32(device, 1, n, &data))
}

fn load_block(
    w: &WeightFile,
    device: &Device,
    prefix: &str,
    cin: usize,
    cout: usize,
    stride: (usize, usize),
) -> MR<BlockWeights> {
    let kt = (2 * stride.0).max(3);
    let kf = (2 * stride.1).max(3);
    let has_proj = w.has(&format!("{prefix}projection.weight"));
    Ok(BlockWeights {
        alpha: up_vec(w, device, &format!("{prefix}act.alpha"))?,
        inv_beta: up_vec(w, device, &format!("{prefix}act.inverse_beta"))?,
        conv1_w: up(w, device, &format!("{prefix}conv1.weight"), cout, 9 * cin)?,
        conv1_b: up_vec(w, device, &format!("{prefix}conv1.bias"))?,
        trans_w: {
            // Flip kernel taps so the transposed conv runs as a
            // regular conv on the zero-upsampled input (im2col path).
            let raw = w.f32_tensor(&format!("{prefix}transposed_conv.weight"))?;
            if raw.len() != cout * kt * kf * cout {
                return Err(format!("{prefix}transposed_conv.weight: bad size"));
            }
            let mut flipped = vec![0.0f32; raw.len()];
            for o in 0..cout {
                for dy in 0..kt {
                    for dx in 0..kf {
                        for ic in 0..cout {
                            flipped[((o * kt + (kt - 1 - dy)) * kf + (kf - 1 - dx)) * cout + ic] =
                                raw[((o * kt + dy) * kf + dx) * cout + ic];
                        }
                    }
                }
            }
            err(Array::from_f32(device, cout, kt * kf * cout, &flipped))?
        },
        trans_b: up_vec(w, device, &format!("{prefix}transposed_conv.bias"))?,
        proj_w: if has_proj {
            Some(up(w, device, &format!("{prefix}projection.weight"), cout, cin)?)
        } else {
            None
        },
        proj_b: if has_proj {
            Some(up_vec(w, device, &format!("{prefix}projection.bias"))?)
        } else {
            None
        },
    })
}

pub struct SpecDecoderMetal {
    device: Device,
    c0: usize,
    chunk: usize,
    overlap: usize,
    samples_per_latent: usize,
    // bottleneck
    bn_act: (Array, Array),
    bn_conv1_w: Array,
    bn_conv1_b: Array,
    bn_act2: (Array, Array),
    bn_conv2_w: Array,
    bn_conv2_b: Array,
    bn_short_w: Array,
    bn_short_b: Array,
    pre_split: BlockWeights,
    stream: Vec<BlockWeights>,
    out_w: Array,
    out_b: Array,
}

const STREAM_SPECS: [(usize, usize, (usize, usize)); 7] = [
    (8, 8, (2, 2)),
    (8, 4, (2, 2)),
    (4, 4, (1, 2)),
    (4, 4, (1, 2)),
    (4, 2, (1, 4)),
    (2, 2, (1, 2)),
    (2, 1, (1, 2)),
];

impl SpecDecoderMetal {
    pub fn open(
        device: Device,
        weights_path: &std::path::Path,
        c0: usize,
        chunk: usize,
        overlap: usize,
        samples_per_latent: usize,
    ) -> MR<Self> {
        let w = WeightFile::open(weights_path)?;
        let bn_out = 64 * c0;
        let pre_split = load_block(&w, &device, "pre_split_block.", 8 * c0, 16 * c0, (1, 1))?;
        let mut stream = Vec::with_capacity(7);
        for (i, (im, om, st)) in STREAM_SPECS.iter().enumerate() {
            stream.push(load_block(
                &w,
                &device,
                &format!("decoder_stream.{i}."),
                im * c0,
                om * c0,
                *st,
            )?);
        }
        Ok(Self {
            device: device.clone(),
            c0,
            chunk,
            overlap,
            samples_per_latent,
            bn_act: (
                up_vec(&w, &device, "bottleneck_block.act.alpha")?,
                up_vec(&w, &device, "bottleneck_block.act.inverse_beta")?,
            ),
            bn_conv1_w: up(&w, &device, "bottleneck_block.conv1.weight", bn_out, 128)?,
            bn_conv1_b: up_vec(&w, &device, "bottleneck_block.conv1.bias")?,
            bn_act2: (
                up_vec(&w, &device, "bottleneck_block.act2.alpha")?,
                up_vec(&w, &device, "bottleneck_block.act2.inverse_beta")?,
            ),
            bn_conv2_w: up(&w, &device, "bottleneck_block.conv2.weight", bn_out, bn_out)?,
            bn_conv2_b: up_vec(&w, &device, "bottleneck_block.conv2.bias")?,
            bn_short_w: up(&w, &device, "bottleneck_block.shortcut.weight", bn_out, 128)?,
            bn_short_b: up_vec(&w, &device, "bottleneck_block.shortcut.bias")?,
            pre_split,
            stream,
            out_w: up(&w, &device, "output_conv.weight", 2, 49 * c0)?,
            out_b: up_vec(&w, &device, "output_conv.bias")?,
        })
    }

    /// 1x1 conv over a [C][T] activation via the plane conv kernel
    /// (viewed as [C][T][1]).
    fn conv1x1(&self, x: &Array, cin: usize, t: usize, cout: usize, wgt: &Array, bias: &Array) -> MR<Array> {
        let plane = err(x.reshape(cin * t, 1))?;
        let y = err(plane.conv2d_im2col(wgt, bias, cin, t, 1, cout, 1, 1, 0, 0))?;
        err(y.reshape(cout, t))
    }

    fn decoder_block(
        &self,
        bw: &BlockWeights,
        x: &Array,
        cin: usize,
        h: usize,
        freq: usize,
        cout: usize,
        stride: (usize, usize),
    ) -> MR<Array> {
        // Shortcut: 1x1 projection (when present) + nearest upsample.
        let mut shortcut = match (&bw.proj_w, &bw.proj_b) {
            (Some(pw), Some(pb)) => err(x.conv2d_im2col(pw, pb, cin, h, freq, cout, 1, 1, 0, 0))?,
            _ => {
                if cin != cout || stride != (1, 1) {
                    return Err("decoder_block missing projection weight".into());
                }
                err(x.reshape(cin * h, freq))?
            }
        };
        if stride != (1, 1) {
            shortcut = err(shortcut.upsample_nearest(cout, h, freq, stride.0, stride.1))?;
        }
        let a = err(x.snake_beta(&bw.alpha, &bw.inv_beta, 0))?;
        let y = err(a.conv2d_im2col(&bw.conv1_w, &bw.conv1_b, cin, h, freq, cout, 3, 3, 1, 1))?;
        let y2 = err(y.snake_beta(&bw.alpha, &bw.inv_beta, 0))?;
        let kt = (2 * stride.0).max(3);
        let kf = (2 * stride.1).max(3);
        let pt = (kt - stride.0) / 2;
        let pf = (kf - stride.1) / 2;
        let out = err(y2.conv_transpose2d_im2col(
            &bw.trans_w,
            &bw.trans_b,
            cout,
            h,
            freq,
            cout,
            kt,
            kf,
            stride.0,
            stride.1,
            pt,
            pf,
        ))?;
        if out.shape() != shortcut.shape() {
            return Err(format!(
                "decoder_block output {:?} != shortcut {:?}",
                out.shape(),
                shortcut.shape()
            ));
        }
        err(out.add(&shortcut))
    }

    fn branch(&self, z: &Array, t_latent: usize) -> MR<Array> {
        let c0 = self.c0;
        let mut cur = err(z.reshape(8 * c0 * t_latent, 8))?;
        let mut h = t_latent;
        let mut freq = 8usize;
        let prof = std::env::var("ACE_DEC_PROFILE").is_ok();
        for (si, (bw, (im, om, st))) in self.stream.iter().zip(STREAM_SPECS.iter()).enumerate() {
            let cin = im * c0;
            let cout = om * c0;
            let t_stage = std::time::Instant::now();
            cur = self.decoder_block(bw, &cur, cin, h, freq, cout, *st)?;
            if prof {
                let _ = self.device.synchronize();
                eprintln!(
                    "[dec-profile] stage{si} cin={cin} h={h} f={freq} cout={cout}: {:.3}s",
                    t_stage.elapsed().as_secs_f32()
                );
            }
            h *= st.0;
            freq *= st.1;
        }
        err(cur.conv2d(&self.out_w, &self.out_b, c0, h, freq, 2, 7, 7, 3, 3))
    }

    fn network(&self, latent: &[f32]) -> MR<(Vec<f32>, Vec<f32>, usize)> {
        let frames = latent.len() / 128;
        let c0 = self.c0;
        let mut z_host = vec![0.0f32; 128 * frames];
        for t in 0..frames {
            for c in 0..128 {
                z_host[c * frames + t] = latent[t * 128 + c];
            }
        }
        let z0 = err(Array::from_f32(&self.device, 128, frames, &z_host))?;
        let shortcut = self.conv1x1(&z0, 128, frames, 64 * c0, &self.bn_short_w, &self.bn_short_b)?;
        let z1 = err(z0.snake_beta(&self.bn_act.0, &self.bn_act.1, 1))?;
        let z2 = self.conv1x1(&z1, 128, frames, 64 * c0, &self.bn_conv1_w, &self.bn_conv1_b)?;
        let z3 = err(z2.snake_beta(&self.bn_act2.0, &self.bn_act2.1, 1))?;
        let z4 = self.conv1x1(&z3, 64 * c0, frames, 64 * c0, &self.bn_conv2_w, &self.bn_conv2_b)?;
        let z5 = err(z4.add(&shortcut))?;
        let prof = std::env::var("ACE_DEC_PROFILE").is_ok();
        let t_bn = std::time::Instant::now();
        let _ = self.device.synchronize();
        let t3 = err(z5.split_freq(8 * c0, frames))?;
        let z = self.decoder_block(&self.pre_split, &t3, 8 * c0, frames, 8, 16 * c0, (1, 1))?;
        let half_rows = 8 * c0 * frames;
        let left = err(z.slice(0, half_rows, 0, 8))?;
        let right = err(z.slice(half_rows, half_rows, 0, 8))?;
        if prof {
            eprintln!("[dec-profile] bottleneck+pre_split: {:.2}s", t_bn.elapsed().as_secs_f32());
        }
        let t_br = std::time::Instant::now();
        let ls = err(self.branch(&left, frames)?.to_f32())?;
        if prof {
            eprintln!("[dec-profile] branch_left(+sync): {:.2}s", t_br.elapsed().as_secs_f32());
        }
        let t_br2 = std::time::Instant::now();
        let rs = err(self.branch(&right, frames)?.to_f32())?;
        if prof {
            eprintln!("[dec-profile] branch_right(+sync): {:.2}s", t_br2.elapsed().as_secs_f32());
        }
        let t_out = ls.len() / (2 * 2048);
        Ok((ls, rs, t_out))
    }

    fn decode_chunk(&self, latent: &[f32]) -> MR<Vec<f32>> {
        let frames = latent.len() / 128;
        let (ls, rs, t_out) = self.network(latent)?;
        let original = frames * self.samples_per_latent;
        let lw = istft_channel_flat(&ls, t_out, 2048, original);
        let rw = istft_channel_flat(&rs, t_out, 2048, original);
        let mut out = Vec::with_capacity(original * 2);
        for i in 0..original {
            out.push(lw[i]);
            out.push(rw[i]);
        }
        Ok(out)
    }

    pub fn decode(&self, latent: &[f32]) -> MR<Vec<f32>> {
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
        let mut position = 0usize;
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
