//! Metal spectral decoder (macOS). Activations stay on device through
//! the bottleneck/pre-split/decoder-stream stack (mmh3-metal
//! `spec_*` kernels); only the per-ear spectrum returns to host for
//! the (shared) CPU centered ISTFT.

#![cfg(target_os = "macos")]

use crate::decoder_cpu::istft_channel_flat;
use crate::weights::WeightFile;
use mmh3_metal::Device;
use mmh3_metal::ops::{Array, FiniteTrace};
use mmh3_metal::spectral::{SpectralUpsample, SpectralWeight};
use std::ops::Range;

type MR<T> = Result<T, String>;

fn err<T>(r: mmh3_metal::Result<T>) -> MR<T> {
    r.map_err(|e| e.to_string())
}

struct BlockWeights {
    alpha: Array,
    inv_beta: Array,
    conv1_w: SpectralWeight,
    conv1_b: Array,
    trans_w: SpectralUpsample,
    trans_b: Array,
    proj_w: Option<Array>,
    proj_b: Option<Array>,
}

fn up(w: &WeightFile, device: &Device, name: &str, rows: usize, cols: usize) -> MR<Array> {
    let data = w.f32_tensor(name)?;
    if data.len() != rows * cols {
        return Err(format!(
            "{name}: {} elements, expected {rows}x{cols}",
            data.len()
        ));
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
    let has_proj = w.has(&format!("{prefix}projection.weight"));
    let trans_w = err(SpectralUpsample::new(
        device,
        &w.f32_tensor(&format!("{prefix}transposed_conv.weight"))?,
        cout,
        stride,
    ))?;
    Ok(BlockWeights {
        alpha: up_vec(w, device, &format!("{prefix}act.alpha"))?,
        inv_beta: up_vec(w, device, &format!("{prefix}act.inverse_beta"))?,
        conv1_w: SpectralWeight::new(up(w, device, &format!("{prefix}conv1.weight"), cout, 9 * cin)?),
        conv1_b: up_vec(w, device, &format!("{prefix}conv1.bias"))?,
        trans_w,
        trans_b: up_vec(w, device, &format!("{prefix}transposed_conv.bias"))?,
        proj_w: if has_proj {
            Some(up(
                w,
                device,
                &format!("{prefix}projection.weight"),
                cout,
                cin,
            )?)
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
        if chunk == 0 || overlap >= chunk || samples_per_latent == 0 {
            return Err("invalid decoder chunk, overlap or sample count".into());
        }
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
    fn conv1x1(
        &self,
        x: &Array,
        cin: usize,
        t: usize,
        cout: usize,
        wgt: &Array,
        bias: &Array,
    ) -> MR<Array> {
        let plane = err(x.reshape(cin * t, 1))?;
        let y = err(plane.conv2d_im2col(wgt, bias, cin, t, 1, cout, 1, 1, 0, 0))?;
        err(y.reshape(cout, t))
    }

    fn decoder_block(
        &self,
        bw: &BlockWeights,
        x: &Array,
        stride: (usize, usize),
        time: Range<usize>,
        project: bool,
    ) -> MR<Array> {
        let projection = match (&bw.proj_w, &bw.proj_b) {
            (Some(w), Some(b)) => Some((err(x.linear(w))?, b)),
            (None, None) if stride == (1, 1) && !project => None,
            _ => return Err("decoder_block missing projection weight".into()),
        };
        let inner = time.start.saturating_sub(1)..(time.end + 1).min(x.shape()[0] / bw.alpha.len());
        let activated =
            err(x.spectral_conv_snake(&bw.alpha, &bw.inv_beta, &bw.conv1_w, &bw.conv1_b, inner))?;
        if let Some((skip, bias)) = projection {
            err(activated.spectral_upsample_projected(
                bw.alpha.len(),
                &bw.trans_w,
                &bw.trans_b,
                (&skip, bias),
                time,
                project.then_some((&self.out_w, &self.out_b)),
            ))
        } else {
            err(activated.spectral_upsample(bw.alpha.len(), &bw.trans_w, &bw.trans_b, x, time))
        }
    }

    fn branch(
        &self,
        z: &Array,
        t_latent: usize,
        keep: Range<usize>,
        trace: &mut Option<FiniteTrace>,
    ) -> MR<Array> {
        let c0 = self.c0;
        let mut cur = z.clone();
        let mut h = t_latent;
        let mut freq = 8usize;
        let prof = std::env::var("ACE_DEC_PROFILE").is_ok();
        for (si, (bw, (im, om, st))) in self.stream.iter().zip(STREAM_SPECS.iter()).enumerate() {
            crate::pipeline::check_cancelled()?;
            let cin = im * c0;
            let cout = om * c0;
            let t_stage = std::time::Instant::now();
            // After the two time upsamplers each remaining block expands
            // the time dependency by two rows (3x3 and transposed 3xK).
            let halo = 2 * (self.stream.len() - 1 - si);
            let time = if si < 2 {
                0..h
            } else {
                keep.start.saturating_sub(halo)..(keep.end + halo).min(h)
            };
            cur = self.decoder_block(bw, &cur, *st, time, si + 1 == self.stream.len())?;
            if let Some(checks) = trace {
                err(checks.push(&cur))?;
            }
            if prof {
                err(self.device.synchronize())?;
                eprintln!(
                    "[dec-profile] stage{si} cin={cin} h={h} f={freq} cout={cout}: {:.3}s",
                    t_stage.elapsed().as_secs_f32()
                );
            }
            h *= st.0;
            freq *= st.1;
        }
        Ok(cur)
    }

    fn network(
        &self,
        latent: &[f32],
        keep: Range<usize>,
        trace: bool,
    ) -> MR<(Vec<f32>, Vec<f32>, usize)> {
        let _encoder = self.device.reuse_compute_encoder();
        let frames = latent.len() / 128;
        let c0 = self.c0;
        let mut z_host = vec![0.0f32; 128 * frames];
        for t in 0..frames {
            for c in 0..128 {
                z_host[c * frames + t] = latent[t * 128 + c];
            }
        }
        let z0 = err(Array::from_f32(&self.device, 128, frames, &z_host))?;
        let shortcut = self.conv1x1(
            &z0,
            128,
            frames,
            64 * c0,
            &self.bn_short_w,
            &self.bn_short_b,
        )?;
        let z1 = err(z0.snake_beta(&self.bn_act.0, &self.bn_act.1, 1))?;
        let z2 = self.conv1x1(
            &z1,
            128,
            frames,
            64 * c0,
            &self.bn_conv1_w,
            &self.bn_conv1_b,
        )?;
        let z3 = err(z2.snake_beta(&self.bn_act2.0, &self.bn_act2.1, 1))?;
        let z4 = self.conv1x1(
            &z3,
            64 * c0,
            frames,
            64 * c0,
            &self.bn_conv2_w,
            &self.bn_conv2_b,
        )?;
        let z5 = err(z4.add(&shortcut))?;
        let mut checks = if trace {
            let mut checks = err(FiniteTrace::new(&self.device, 2 + 2 * self.stream.len()))?;
            err(checks.push(&z5))?;
            Some(checks)
        } else {
            None
        };
        let prof = std::env::var("ACE_DEC_PROFILE").is_ok();
        let t_bn = std::time::Instant::now();
        err(self.device.synchronize())?;
        let split = err(z5.split_freq(8 * c0, frames))?;
        let planes = err(split.reshape(8 * c0, frames * 8))?;
        let t3 = err(planes.transpose())?;
        let z = self.decoder_block(&self.pre_split, &t3, (1, 1), 0..frames, false)?;
        if let Some(trace) = &mut checks {
            err(trace.push(&z))?;
        }
        let left = err(z.slice(0, frames * 8, 0, 8 * c0))?;
        let right = err(z.slice(0, frames * 8, 8 * c0, 8 * c0))?;
        if prof {
            eprintln!(
                "[dec-profile] bottleneck+pre_split: {:.2}s",
                t_bn.elapsed().as_secs_f32()
            );
        }
        let t_br = std::time::Instant::now();
        let ls = err(self
            .branch(&left, frames, keep.clone(), &mut checks)?
            .to_f32())?;
        if prof {
            eprintln!(
                "[dec-profile] branch_left(+sync): {:.2}s",
                t_br.elapsed().as_secs_f32()
            );
        }
        let t_br2 = std::time::Instant::now();
        let rs = err(self.branch(&right, frames, keep, &mut checks)?.to_f32())?;
        if let Some(checks) = checks
            && let Some((slot, i)) = err(checks.finish())?
        {
            let n = self.stream.len();
            let part = match slot {
                0 => "bottleneck".to_owned(),
                1 => "pre-split".to_owned(),
                _ if slot < 2 + n => format!("left block {}", slot - 2),
                _ => format!("right block {}", slot - 2 - n),
            };
            eprintln!("ACE decoder {part}: first invalid activation at {i}");
        }
        if prof {
            eprintln!(
                "[dec-profile] branch_right(+sync): {:.2}s",
                t_br2.elapsed().as_secs_f32()
            );
        }
        let t_out = ls.len() / (2 * 2048);
        Ok((ls, rs, t_out))
    }

    pub fn decode(&self, latent: &[f32]) -> MR<Vec<f32>> {
        if !latent.len().is_multiple_of(128) {
            return Err("incomplete decoder latent frame".into());
        }
        let total = latent.len() / 128;
        let spl = self.samples_per_latent;
        if total == 0 {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(total * spl * 2);
        self.decode_ready(latent, true, &mut DecodeCursor::default(), &mut |pcm| {
            out.extend_from_slice(pcm);
            Ok(())
        })?;
        Ok(out)
    }

    /// Decode only complete, owned chunks. Until EOF a window ending
    /// exactly at the current boundary might still be the last window.
    pub(crate) fn decode_ready(
        &self,
        latent: &[f32],
        eof: bool,
        cursor: &mut DecodeCursor,
        on_pcm: &mut dyn FnMut(&[f32]) -> MR<()>,
    ) -> MR<()> {
        let total = latent.len() / 128;
        let spl = self.samples_per_latent;
        while let Some((start, end, owned)) = cursor.next(total, self.chunk, self.overlap, eof) {
            crate::pipeline::check_cancelled()?;
            let chunk_latent = &latent[start * 128..end * 128];
            if let Some(i) = chunk_latent.iter().position(|v| !v.is_finite()) {
                return Err(format!(
                    "non-finite decoder input at frame {}",
                    start + i / 128
                ));
            }
            let mut input = 0;
            if let Some(log) = &mut cursor.journal {
                let mut hash = crc32fast::Hasher::new();
                hash.update(&((owned.start - start) as u64).to_le_bytes());
                for v in chunk_latent {
                    hash.update(&v.to_le_bytes());
                }
                input = hash.finalize();
                if let Some(pcm) = log.restore(owned.end * spl, input)? {
                    on_pcm(&pcm)?;
                    continue;
                }
            }
            let from = (owned.start - start) * spl;
            let to = (owned.end - start) * spl;
            // Centered ISTFT needs ceil(2048 / 480) neighboring rows.
            // Keep three more on both sides for the final 7x7 convolution.
            let halo = 2048usize.div_ceil(480) + 3;
            let first = (from / 480).saturating_sub(halo).min((end - start) * 4 - 1);
            let limit = (to.div_ceil(480) + halo).min((end - start) * 4);
            let stage = format!("decoder frames {start}..{end}");
            let out = crate::pipeline::finite_readback(&self.device, &stage, |replay| {
                let trace = replay || std::env::var_os("MMH3_ACE_CHECK_LAYERS").is_some();
                let (ls, rs, t_out) = self.network(chunk_latent, first..limit, trace)?;
                let offset = first * 480;
                let (lw, rw) = std::thread::scope(|scope| -> MR<_> {
                    let left = scope.spawn(|| istft_channel_flat(&ls, t_out, 2048, to - offset));
                    let right = istft_channel_flat(&rs, t_out, 2048, to - offset);
                    Ok((
                        left.join().map_err(|_| "left ISTFT worker panicked")?,
                        right,
                    ))
                })?;
                let mut out = Vec::with_capacity((to - from) * 2);
                for i in from - offset..to - offset {
                    out.extend_from_slice(&[lw[i], rw[i]]);
                }
                if out.iter().any(|x| !x.is_finite()) {
                    let left = ls.iter().position(|x| !x.is_finite());
                    let right = rs.iter().position(|x| !x.is_finite());
                    eprintln!(
                        "ACE {stage} replay={replay}: first invalid pre-ISTFT indices left={left:?} right={right:?}"
                    );
                }
                Ok(out)
            })?;
            if let Some(log) = &mut cursor.journal {
                log.save(owned.end * spl, input, &out)?;
            }
            on_pcm(&out)?;
        }
        Ok(())
    }
}

#[derive(Default)]
pub(crate) struct DecodeCursor {
    journal: Option<crate::studio::audio::Journal>,
    start: usize,
    written: usize,
}

impl DecodeCursor {
    pub(crate) fn with_journal(journal: Option<crate::studio::audio::Journal>) -> Self {
        Self {
            journal,
            ..Self::default()
        }
    }

    fn next(
        &mut self,
        total: usize,
        chunk: usize,
        overlap: usize,
        eof: bool,
    ) -> Option<(usize, usize, Range<usize>)> {
        if self.written >= total {
            return None;
        }
        let last = total.saturating_sub(chunk);
        let (start, end, stable_end) = if self.start < last {
            let end = self.start + chunk;
            (self.start, end, end - overlap / 2)
        } else if eof {
            // The very last window is right-aligned, even for an uneven hop.
            (last, total, total)
        } else {
            return None;
        };
        let owned = self.written..stable_end;
        self.written = stable_end;
        self.start = start + chunk - overlap;
        Some((start, end, owned))
    }
}

#[cfg(test)]
mod cursor_tests {
    use super::*;

    #[test]
    fn arbitrary_arrivals_preserve_offline_chunk_ownership() {
        for (chunk, overlap) in [(128, 32), (48, 13), (12, 0), (9, 8)] {
            // Include full songs and uneven final windows on both sides of DiT hops.
            let boundaries = (256..=15000).step_by(512).flat_map(|n| [n - 1, n, n + 1]);
            for total in (1usize..=800).chain(boundaries).chain([4500, 7500, 15000]) {
                let last = total.saturating_sub(chunk);
                let mut written = 0;
                let expected: Vec<_> = (0..last)
                    .step_by(chunk - overlap)
                    .chain(std::iter::once(last))
                    .map(|start| {
                        let end = (start + chunk).min(total);
                        let stable = if start == last {
                            end
                        } else {
                            end - overlap / 2
                        };
                        let from = std::mem::replace(&mut written, stable);
                        (start, end, from..stable)
                    })
                    .collect();
                let mut cursor = DecodeCursor::default();
                let mut actual = Vec::new();
                for n in (1..=total).step_by(11).chain(std::iter::once(total)) {
                    while let Some(window) = cursor.next(n, chunk, overlap, false) {
                        actual.push(window);
                    }
                }
                while let Some(window) = cursor.next(total, chunk, overlap, true) {
                    actual.push(window);
                }
                assert_eq!(actual, expected);
            }
        }
    }
}
