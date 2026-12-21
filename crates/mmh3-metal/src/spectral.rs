//! FP32 convolutions on [time * frequency, channels] spectra.
use crate::{Device, Error, Result, ops::Array};
use std::ops::Range;
use std::sync::OnceLock;

// Same 64 MiB im2col limit as Array::conv2d_im2col. Short final
// products may use a different MPS reduction, so preserve their shape.
const PATCH_FLOATS: usize = 16 * 1024 * 1024;

struct Direct<'a> {
    edges: &'a Array,
    out: &'a Array,
    bias: &'a Array,
    finish: DirectFinish<'a>,
}

enum DirectFinish<'a> {
    Snake {
        alpha: &'a Array,
        inv_beta: &'a Array,
    },
    Phase {
        skip: &'a Array,
        skip_bias: Option<&'a Array>,
        stride: usize,
        phase: usize,
        plane_pixels: usize,
    },
}

struct Patch {
    kernel: (usize, usize),
    padding: (usize, usize),
    stride: (usize, usize),
    compact: bool,
}

/// Keep the original MPS matrix for tails. Only wide convolutions need a
/// second layout, shared by both stereo branches and every decoder window.
pub struct SpectralWeight {
    matrix: Array,
    tiles: OnceLock<Array>,
}

impl SpectralWeight {
    pub fn new(matrix: Array) -> Self {
        Self {
            matrix,
            tiles: OnceLock::new(),
        }
    }

    fn tiled(&self) -> Result<&Array> {
        if let Some(tiles) = self.tiles.get() {
            return Ok(tiles);
        }
        let w = &self.matrix;
        let tiles = Array::empty(w.device(), w.rows, w.cols)?;
        w.device().run(
            "spec_weight_tiles",
            &[&w.buffer, &tiles.buffer],
            &[w.cols as u32],
            w.len(),
            false,
        )?;
        // Concurrent first users submit to the same ordered Metal queue.
        let _ = self.tiles.set(tiles);
        Ok(self.tiles.get().unwrap())
    }
}

/// Flipped transposed-convolution weights and compact stride phases.
pub struct SpectralUpsample {
    stride: (usize, usize),
    dense: SpectralWeight,
    phases: Vec<SpectralWeight>,
}

impl SpectralUpsample {
    /// Input layout is [out, kernel time, kernel frequency, in].
    pub fn new(device: &Device, raw: &[f32], cout: usize, stride: (usize, usize)) -> Result<Self> {
        if !matches!(stride, (1, 1 | 2 | 4) | (2, 2)) || cout == 0 || !cout.is_multiple_of(4) {
            return Err(Error::new(
                "unsupported spectral upsampling geometry".into(),
            ));
        }
        let kt = (2 * stride.0).max(3);
        let kf = (2 * stride.1).max(3);
        if cout.checked_mul(cout).and_then(|n| n.checked_mul(kt * kf)) != Some(raw.len()) {
            return Err(Error::new(
                "transposed convolution weight shape mismatch".into(),
            ));
        }
        let mut flipped = Vec::with_capacity(raw.len());
        for plane in raw.chunks_exact(kt * kf * cout) {
            for tap in plane.chunks_exact(cout).rev() {
                flipped.extend_from_slice(tap);
            }
        }
        let mut phases = Vec::new();
        if stride == (2, 2) && cout == 512 {
            // The 1024-channel product needs the dense MPS reduction.
            // A 4x4 filter on a zero-inserted plane uses only 2x2 taps
            // for each output parity. Keep their original reduction order.
            for phase in 0..4 {
                let mut compact = Vec::with_capacity(flipped.len() / 4);
                for plane in flipped.chunks_exact(16 * cout) {
                    for y in (phase / 2..4).step_by(2) {
                        for x in (phase % 2..4).step_by(2) {
                            let i = (y * 4 + x) * cout;
                            compact.extend_from_slice(&plane[i..i + cout]);
                        }
                    }
                }
                phases.push(Array::from_f32(device, cout, 4 * cout, &compact)?);
            }
        } else if stride.0 == 1 && stride.1 > 1 {
            // For output frequency i*s + phase only taps whose index is
            // (pad-phase) mod s see actual input. Preserve their order.
            let s = stride.1;
            let pad = kf - 1 - (kf - s) / 2;
            for phase in 0..s {
                let mut compact = Vec::with_capacity(flipped.len() / s);
                for row in flipped.chunks_exact(kf * cout) {
                    for j in ((pad - phase) % s..kf).step_by(s) {
                        compact.extend_from_slice(&row[j * cout..(j + 1) * cout]);
                    }
                }
                phases.push(Array::from_f32(device, cout, kt * 2 * cout, &compact)?);
            }
        }

        let dense = Array::from_f32(device, cout, kt * kf * cout, &flipped)?;
        Ok(Self {
            stride,
            dense: SpectralWeight::new(dense),
            phases: phases.into_iter().map(SpectralWeight::new).collect(),
        })
    }
}

impl Array {
    // Wide FP32 convolutions share just the edge stripes instead of materializing
    // every overlapping patch. One tile never crosses a frequency row.
    fn spectral_halo(&self, width: usize, cout: usize) -> Result<Option<Self>> {
        if !cfg!(target_arch = "aarch64")
            || width < 32
            || !width.is_multiple_of(32)
            || !matches!(self.cols, 128 | 256 | 512)
            || !matches!(cout, 128 | 256 | 512)
            || self.rows < 4096
            || !self.rows.is_multiple_of(128)
            || !self.device().supports_tensor_ops()
        {
            return Ok(None);
        }
        let h = self.rows / width;
        if self.rows > u32::MAX as usize / self.cols.max(cout * 4) {
            return Ok(None);
        }
        let halo = Self::empty(self.device(), h * 16, self.cols)?;
        self.device().run(
            "spec_edges",
            &[&self.buffer, &halo.buffer],
            &[(self.cols / 4) as u32, width as u32],
            halo.len() / 4,
            false,
        )?;
        Ok(Some(halo))
    }

    fn spectral_product(
        &self,
        width: usize,
        patch: Patch,
        direct: Option<Direct<'_>>,
        filter: &SpectralWeight,
        range: Range<usize>,
        mut finish: impl FnMut(&Self, usize) -> Result<()>,
    ) -> Result<()> {
        let weight = &filter.matrix;
        let [pixels, cin] = self.shape();
        let Patch {
            kernel: (kh, kw),
            padding,
            stride,
            compact,
        } = patch;
        if width == 0
            || !pixels.is_multiple_of(width)
            || !cin.is_multiple_of(4)
            || weight.cols != kh * kw * cin
        {
            return Err(Error::new("spectral patch shape mismatch".into()));
        }
        let slice = (PATCH_FLOATS / weight.cols).max(1);
        let slice = if compact { slice / 128 * 128 } else { slice };
        let end = pixels * stride.0 * stride.1;
        let mut range = range;
        if let Some(d) = direct {
            debug_assert!(stride == (1, 1) && kh == 3 && (kw == 2 || kw == 3));
            // Phases reuse the inverse beta slot for the skip projection
            // bias. Limit dispatch length to let other queues run between tiles.
            let (extra, beta, stride, phase, plane_pixels, add_skip_bias) = match d.finish {
                DirectFinish::Snake { alpha, inv_beta } => (alpha, inv_beta, 1, 0, 0, false),
                DirectFinish::Phase {
                    skip,
                    skip_bias,
                    stride,
                    phase,
                    plane_pixels,
                } => (
                    skip,
                    skip_bias.unwrap_or(skip),
                    stride,
                    phase,
                    plane_pixels,
                    skip_bias.is_some(),
                ),
            };
            let tiles = filter.tiled()?;
            let batch = 16384.min(range.len());
            for start in (range.start..range.end).step_by(batch) {
                let count = batch.min(range.end - start);
                self.device().run(
                    "spec_direct",
                    &[
                        &self.buffer,
                        &d.edges.buffer,
                        &tiles.buffer,
                        &d.out.buffer,
                        &d.bias.buffer,
                        &extra.buffer,
                        &beta.buffer,
                    ],
                    &[
                        cin as u32,
                        weight.rows as u32,
                        width as u32,
                        kw as u32,
                        padding.1 as u32,
                        start as u32,
                        (pixels / width) as u32,
                        stride as u32,
                        phase as u32,
                        plane_pixels as u32,
                        range.start as u32,
                        add_skip_bias as u32,
                    ],
                    count / 32 * (weight.rows / 128),
                    true,
                )?;
            }
            // A short tail can trigger a split reduction in MPS. Redo
            // precisely that original slice before exposing the output.
            let tail = end % slice;
            if tail == 0 || tail >= 1024 || range.end <= end - tail {
                return Ok(());
            }
            range.start = end - tail;
        }
        // Keep MPS dimensions and positions identical for retained slices.
        for first in (range.start / slice * slice..range.end).step_by(slice) {
            let n = slice.min(end - first);
            let cols = Self::empty(self.device(), n, weight.cols)?;
            self.device().run(
                "spec_patch",
                &[&self.buffer, &cols.buffer],
                &[
                    (cin / 4) as u32,
                    (pixels / width) as u32,
                    width as u32,
                    kh as u32,
                    kw as u32,
                    padding.0 as u32,
                    padding.1 as u32,
                    first as u32,
                    stride.0 as u32,
                    stride.1 as u32,
                ],
                cols.len() / 4,
                false,
            )?;
            finish(&cols.linear(weight)?, first)?;
            // As in conv2d_im2col, drain each product before the next
            // scratch allocation. A failed drain must reach the caller.
            self.device().synchronize()?;
        }
        Ok(())
    }

    /// Frequency-wise SnakeBeta, same-padded 3x3 convolution and SnakeBeta.
    pub fn spectral_conv_snake(
        &self,
        alpha: &Self,
        inv_beta: &Self,
        filter: &SpectralWeight,
        bias: &Self,
        time: Range<usize>,
    ) -> Result<Self> {
        let weight = &filter.matrix;
        let width = alpha.len();
        if width == 0
            || !self.rows.is_multiple_of(width)
            || time.start >= time.end
            || time.end > self.rows / width
            || inv_beta.len() != width
            || bias.len() != weight.rows
            || !self.cols.is_multiple_of(4)
            || !weight.rows.is_multiple_of(4)
        {
            return Err(Error::new("spectral_conv_snake shape mismatch".into()));
        }
        // One additional time row on each side covers every 3x3 tap.
        let row_vectors = width * (self.cols / 4);
        let begin = time.start.saturating_sub(1) * row_vectors;
        let end = (time.end + 1).min(self.rows / width) * row_vectors;
        let activate = |x: &Self, out: &Self, first: usize, add: bool| {
            self.device().run(
                "spec_activate",
                &[
                    &x.buffer,
                    &bias.buffer,
                    &alpha.buffer,
                    &inv_beta.buffer,
                    &out.buffer,
                ],
                &[
                    (x.cols / 4) as u32,
                    width as u32,
                    first as u32,
                    add as u32,
                    begin as u32,
                    end as u32,
                ],
                x.len() / 4,
                false,
            )
        };
        let input = Self::empty(self.device(), self.rows, self.cols)?;
        activate(self, &input, 0, false)?;
        let active = time.start * width..time.end * width;
        let out = self.spectral_buffer(weight.rows, 1, &active)?;
        input.spectral_product(
            width,
            Patch {
                kernel: (3, 3),
                padding: (1, 1),
                stride: (1, 1),
                compact: false,
            },
            input
                .spectral_halo(width, weight.rows)?
                .as_ref()
                .map(|edges| Direct {
                    edges,
                    out: &out,
                    bias,
                    finish: DirectFinish::Snake { alpha, inv_beta },
                }),
            filter,
            active,
            |y, first| activate(y, &out, first, true),
        )?;
        Ok(out)
    }

    /// Each phase contains the nonzero taps for one output offset in
    /// row-major stride order. Add the bias and nearest-neighbor skip
    /// directly into the interleaved result.
    pub fn spectral_upsample(
        &self,
        width: usize,
        filter: &SpectralUpsample,
        bias: &Self,
        skip: &Self,
        time: Range<usize>,
    ) -> Result<Self> {
        self.upsample_layout(width, filter, bias, (skip, None), time, false)
    }

    /// Apply a skip bias during upsampling. Optionally finish the last
    /// frequency upsampler with the real/imaginary projection.
    /// For wide spectra write only the retained float4 planes, avoiding a
    /// full HWC output and its transpose. Keep short MPS products intact.
    pub fn spectral_upsample_projected(
        &self,
        width: usize,
        filter: &SpectralUpsample,
        bias: &Self,
        skip: (&Self, &Self),
        time: Range<usize>,
        projection: Option<(&Self, &Self)>,
    ) -> Result<Self> {
        let skip = (skip.0, Some(skip.1));
        let Some((w, b)) = projection else {
            return self.upsample_layout(width, filter, bias, skip, time, false);
        };
        let (sy, sx) = filter.stride;
        if sy != 1 || w.shape() != [2, 49 * self.cols] || b.len() != 2 {
            return Err(Error::new(
                "spectral_upsample_projected shape mismatch".into(),
            ));
        }
        let wide = sx > 1 && width * sx >= 512;
        let result = self.upsample_layout(width, filter, bias, skip, time.clone(), wide)?;
        if wide {
            result.project_planes(width * sx, time.len(), w, b, true)
        } else {
            result.spectral_output(width * sx, w, b, time)
        }
    }

    fn upsample_layout(
        &self,
        width: usize,
        filter: &SpectralUpsample,
        bias: &Self,
        (skip, skip_bias): (&Self, Option<&Self>),
        time: Range<usize>,
        planar: bool,
    ) -> Result<Self> {
        let stride = filter.stride;
        let weight = &filter.dense.matrix;
        let phases = &filter.phases;
        let (sy, sx) = stride;
        if width == 0
            || !self.rows.is_multiple_of(width)
            || time.start >= time.end
            || time.end > self.rows / width
            || skip.shape() != self.shape()
            || skip_bias.is_some_and(|b| b.len() != self.cols)
            || bias.len() != self.cols
            || weight.rows != self.cols
        {
            return Err(Error::new("spectral_upsample shape mismatch".into()));
        }
        let active = time.start * width..time.end * width;
        let skip_buffer = &skip_bias.unwrap_or(skip).buffer;
        let plane_pixels = if planar { active.len() * sx } else { 0 };
        let out = if planar {
            Self::empty(self.device(), self.cols, plane_pixels)?
        } else {
            self.spectral_buffer(self.cols, sy * sx, &active)?
        };
        let kh = (2 * sy).max(3);
        let kw = (2 * sx).max(3);
        let mut first_dense = active.start * sy * sx;
        // Use the time phases only for full MPS tiles. Short products
        // can switch reduction order and must keep the dense dimensions.
        if sy == 2 && !phases.is_empty() && self.rows.is_multiple_of(4096) {
            for (phase, packed) in phases.iter().enumerate() {
                self.spectral_product(
                    width,
                    Patch {
                        kernel: (2, 2),
                        padding: (1 - phase / 2, 1 - phase % 2),
                        stride: (1, 1),
                        compact: true,
                    },
                    None,
                    packed,
                    active.clone(),
                    |y, first| {
                        self.device().run(
                            "spec_time_phase_add",
                            &[
                                &y.buffer,
                                &bias.buffer,
                                &skip.buffer,
                                &out.buffer,
                                skip_buffer,
                            ],
                            &[
                                (self.cols / 4) as u32,
                                first as u32,
                                width as u32,
                                phase as u32,
                                skip_bias.is_some() as u32,
                            ],
                            y.len() / 4,
                            false,
                        )
                    },
                )?;
            }
            return Ok(out);
        }
        // Keep dense products for small and unaligned inputs.
        if sy == 1
            && sx > 1
            && self.rows >= 4096
            && self.rows.is_multiple_of(128)
            && self.cols <= 512
        {
            let halo = self.spectral_halo(width, self.cols)?;
            for (phase, packed) in phases.iter().enumerate() {
                self.spectral_product(
                    width,
                    Patch {
                        kernel: (3, 2),
                        padding: (1, usize::from(phase < sx / 2)),
                        stride: (1, 1),
                        compact: true,
                    },
                    halo.as_ref().map(|edges| Direct {
                        edges,
                        out: &out,
                        bias,
                        finish: DirectFinish::Phase {
                            skip,
                            skip_bias,
                            stride: sx,
                            phase,
                            plane_pixels,
                        },
                    }),
                    packed,
                    active.clone(),
                    |y, first| {
                        self.device().run(
                            "spec_phase_add",
                            &[
                                &y.buffer,
                                &bias.buffer,
                                &skip.buffer,
                                &out.buffer,
                                skip_buffer,
                            ],
                            &[
                                (self.cols / 4) as u32,
                                first as u32,
                                sx as u32,
                                phase as u32,
                                plane_pixels as u32,
                                active.start as u32,
                                skip_bias.is_some() as u32,
                            ],
                            y.len() / 4,
                            false,
                        )
                    },
                )?;
            }
            // MPS may split the reduction for a short final slice. Restore
            // that slice with its original dense dimensions and zero taps.
            let slice = (PATCH_FLOATS / weight.cols).max(1);
            let full_pixels = self.rows * sx;
            let tail = full_pixels % slice;
            if tail == 0 || tail >= 1024 || active.end * sx <= full_pixels - tail {
                return Ok(out);
            }
            first_dense = full_pixels - tail;
        }
        self.spectral_product(
            width,
            Patch {
                kernel: (kh, kw),
                padding: (kh - 1 - (kh - sy) / 2, kw - 1 - (kw - sx) / 2),
                stride,
                compact: false,
            },
            None,
            &filter.dense,
            first_dense..active.end * sy * sx,
            |y, first| {
                self.device().run(
                    "spec_shuffle_add",
                    &[
                        &y.buffer,
                        &bias.buffer,
                        &skip.buffer,
                        &out.buffer,
                        skip_buffer,
                    ],
                    &[
                        (self.cols / 4) as u32,
                        width as u32,
                        first as u32,
                        sy as u32,
                        sx as u32,
                        plane_pixels as u32,
                        (active.start * sx) as u32,
                        skip_bias.is_some() as u32,
                    ],
                    y.len() / 4,
                    false,
                )
            },
        )?;
        Ok(out)
    }

    fn spectral_buffer(
        &self,
        channels: usize,
        factor: usize,
        active: &Range<usize>,
    ) -> Result<Self> {
        if active.start >= active.end || active.end > self.rows {
            return Err(Error::new("invalid spectral time range".into()));
        }
        let out = Self::empty(self.device(), self.rows * factor, channels)?;
        // Every active pixel is written by the convolution. Clear only
        // the margins that later layers may read as zero padding.
        if active.start != 0 || active.end != self.rows {
            let prefix = active.start * factor * channels;
            let written = active.len() * factor * channels;
            self.device().run(
                "spec_clear_margins",
                &[&out.buffer],
                &[prefix as u32, written as u32],
                out.len() - written,
                false,
            )?;
        }
        Ok(out)
    }

    /// Same-padded 7x7 real and imaginary projection on an HWC time slice.
    pub fn spectral_output(
        &self,
        width: usize,
        weight: &Self,
        bias: &Self,
        time: Range<usize>,
    ) -> Result<Self> {
        if width == 0
            || time.start >= time.end
            || time.end > self.rows / width
            || weight.shape() != [2, 49 * self.cols]
            || bias.len() != 2
        {
            return Err(Error::new("spectral_output shape mismatch".into()));
        }
        let h = time.len();
        let pixels = h * width;
        let wide = width >= 512 && self.cols.is_multiple_of(4);
        let planes = if wide { self.cols / 4 } else { self.cols };
        let x = Self::empty(self.device(), self.cols, pixels)?;
        self.device().run(
            if wide { "spec_planes4" } else { "spec_planes" },
            &[&self.buffer, &x.buffer],
            &[planes as u32, pixels as u32, (time.start * width) as u32],
            planes.div_ceil(16) * pixels.div_ceil(16),
            true,
        )?;
        x.project_planes(width, h, weight, bias, wide)
    }

    fn project_planes(
        &self,
        width: usize,
        h: usize,
        weight: &Self,
        bias: &Self,
        wide: bool,
    ) -> Result<Self> {
        let pixels = h * width;
        let planes = if wide { self.rows / 4 } else { self.rows };
        let out = Self::empty(self.device(), 2 * h, width)?;
        self.device().run(
            if wide { "spec_output4" } else { "spec_output" },
            &[&self.buffer, &weight.buffer, &bias.buffer, &out.buffer],
            &[planes as u32, h as u32, width as u32],
            // spec_output4 shares each read across three consecutive times.
            if wide { h.div_ceil(3) * width } else { pixels },
            false,
        )?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn values(n: usize, seed: u32) -> Vec<f32> {
        let mut state = seed;
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                (state as i32) as f32 / 4294967296.0
            })
            .collect()
    }

    fn exact(a: &Array, b: &Array) {
        assert_eq!(a.shape(), b.shape());
        let a = a.to_f32().unwrap();
        let b = b.to_f32().unwrap();
        for (i, (&u, &v)) in a.iter().zip(&b).enumerate() {
            assert_eq!(u.to_bits(), v.to_bits(), "element {i}: {u} vs {v}");
        }
    }

    #[test]
    fn upsample_planes_match_separate_projection() -> Result<()> {
        let device = Device::new()?;
        // Small dense, partial phase tiles, and a two-pixel dense tail.
        for (h, width, c) in [(7, 256, 8), (24, 256, 16), (32, 512, 128)] {
            let array =
                |rows, cols, seed| Array::from_f32(&device, rows, cols, &values(rows * cols, seed));
            let x = array(h * width, c, 1)?;
            let skip = array(h * width, c, 2)?;
            let up = SpectralUpsample::new(&device, &values(12 * c * c, 3), c, (1, 2))?;
            let bias = array(1, c, 4)?;
            let skip_bias = array(1, c, 7)?;
            let residual = skip.add(&skip_bias)?;
            let w = array(2, 49 * c, 5)?;
            let b = array(1, 2, 6)?;
            for time in [0..h, 2..h - 1, h - 1..h] {
                let reference = x
                    .spectral_upsample(width, &up, &bias, &residual, time.clone())?
                    .spectral_output(width * 2, &w, &b, time.clone())?;
                let actual = x.spectral_upsample_projected(
                    width,
                    &up,
                    &bias,
                    (&skip, &skip_bias),
                    time,
                    Some((&w, &b)),
                )?;
                exact(&actual, &reference);
            }
        }
        Ok(())
    }

    #[test]
    fn partial_spectrum_clears_both_margins() -> Result<()> {
        let device = Device::new()?;
        let x = Array::zeros(&device, 10, 4)?;
        for span in [0..7, 3..10, 2..6] {
            let prior = Array::from_f32(&device, 40, 4, &[1.0; 160])?;
            device.synchronize()?;
            drop(prior);
            let out = x.spectral_buffer(4, 4, &span)?.to_f32()?;
            assert!(
                out[..span.start * 16]
                    .iter()
                    .chain(&out[span.end * 16..])
                    .all(|&v| v == 0.0)
            );
        }
        Ok(())
    }

    #[test]
    fn direct_tiles_match_mps_including_boundaries() -> Result<()> {
        let device = Device::new()?;
        if !cfg!(target_arch = "aarch64") || !device.supports_tensor_ops() {
            return Ok(());
        }
        // 14848 pixels leaves a 286-row final MPS slice for the 3x3
        // filter. 17408 spans two direct dispatches. A nonzero start
        // checks that the output offset also selects the input rows.
        for (h, w, cin, cout, sx) in [
            (128, 32, 512, 512, 2),
            (64, 64, 512, 512, 2),
            (32, 128, 128, 128, 4),
            (29, 512, 256, 128, 2),
            (17, 1024, 128, 128, 2),
        ] {
            let pixels = h * w;
            let input = Array::from_f32(&device, pixels, cin, &values(pixels * cin, 1))?;
            assert!(input.spectral_halo(w, cout)?.is_some());
            let alpha = Array::from_f32(&device, 1, w, &values(w, 2))?;
            let beta = Array::from_f32(&device, 1, w, &values(w, 3))?;
            let filter = Array::from_f32(&device, cout, 9 * cin, &values(9 * cin * cout, 4))?;
            let bias = Array::from_f32(&device, 1, cout, &values(cout, 5))?;
            let start = if h == 32 { 0 } else { 1 };
            let got = input.spectral_conv_snake(
                &alpha,
                &beta,
                &SpectralWeight::new(filter.clone()),
                &bias,
                start..h,
            )?;
            let planes = input
                .transpose()?
                .reshape(cin * h, w)?
                .snake_beta(&alpha, &beta, 0)?;
            let expected = planes
                .conv2d_im2col(&filter, &bias, cin, h, w, cout, 3, 3, 1, 1)?
                .snake_beta(&alpha, &beta, 0)?
                .reshape(cout, pixels)?
                .transpose()?;
            let active = |x: &Array, s| x.slice(start * w * s, (h - start) * w * s, 0, cout);
            exact(&active(&got, 1)?, &active(&expected, 1)?);
            let up = SpectralUpsample::new(
                &device,
                &values(cout * 3 * 2 * sx * cout, 6),
                cout,
                (1, sx),
            )?;
            let skip = Array::from_f32(&device, pixels, cout, &values(pixels * cout, 7))?;
            let actual = got.spectral_upsample(w, &up, &bias, &skip, start..h)?;
            let reference = got
                .transpose()?
                .reshape(cout * h, w)?
                .conv_transpose2d_im2col(
                    &up.dense.matrix,
                    &bias,
                    cout,
                    h,
                    w,
                    cout,
                    3,
                    2 * sx,
                    1,
                    sx,
                    1,
                    sx / 2,
                )?;
            let residual = skip
                .transpose()?
                .reshape(cout * h, w)?
                .upsample_nearest(cout, h, w, 1, sx)?;
            let expected = reference
                .add(&residual)?
                .reshape(cout, pixels * sx)?
                .transpose()?;
            exact(&active(&actual, sx)?, &active(&expected, sx)?);
        }
        Ok(())
    }

    #[test]
    fn phases_match_zero_inserted_convolution() -> Result<()> {
        let device = Device::shared()?;
        // Include small dense products, both frequency phase counts, and
        // borders where the packed patch is partly outside the image.
        for (h, w, c, sy, sx) in [
            (5, 9, 8, 1, 1),
            (7, 9, 8, 2, 2),
            (128, 8, 1024, 2, 2),
            (256, 16, 512, 2, 2),
            (32, 128, 16, 1, 2),
            (64, 64, 16, 1, 4),
        ] {
            let (kh, kw) = ((2 * sy).max(3), (2 * sx).max(3));
            let raw = values(c * kh * kw * c, 1);
            let filter = SpectralUpsample::new(&device, &raw, c, (sy, sx))?;
            let x = Array::from_f32(&device, h * w, c, &values(h * w * c, 2))?;
            let skip = Array::from_f32(&device, h * w, c, &values(h * w * c, 3))?;
            let bias = Array::from_f32(&device, 1, c, &values(c, 4))?;
            let skip_bias = Array::from_f32(&device, 1, c, &values(c, 5))?;
            let actual =
                x.spectral_upsample_projected(w, &filter, &bias, (&skip, &skip_bias), 0..h, None)?;
            let dense = x.transpose()?.reshape(c * h, w)?.conv_transpose2d_im2col(
                &filter.dense.matrix,
                &bias,
                c,
                h,
                w,
                c,
                kh,
                kw,
                sy,
                sx,
                (kh - sy) / 2,
                (kw - sx) / 2,
            )?;
            let residual = skip
                .add(&skip_bias)?
                .transpose()?
                .reshape(c * h, w)?
                .upsample_nearest(c, h, w, sy, sx)?;
            let expected = dense
                .add(&residual)?
                .reshape(c, h * w * sy * sx)?
                .transpose()?;
            exact(&actual, &expected);
        }
        Ok(())
    }

    #[test]
    fn wide_projection_matches_whole_plane_with_partial_groups() -> Result<()> {
        let device = Device::new()?;
        let (h, w, c) = (13, 512, 128);
        let x = Array::from_f32(&device, h * w, c, &values(h * w * c, 8))?;
        let weights = Array::from_f32(&device, 2, c * 49, &values(c * 98, 9))?;
        let bias = Array::from_f32(&device, 1, 2, &values(2, 10))?;
        // Check each three-row remainder and both ends of a very short crop.
        for rows in [1, 2, 7, 8, 9] {
            let got = x.spectral_output(w, &weights, &bias, 2..2 + rows)?;
            let plane = x
                .slice(w * 2, w * rows, 0, c)?
                .transpose()?
                .reshape(c * rows, w)?;
            exact(
                &got,
                &plane.conv2d(&weights, &bias, c, rows, w, 2, 7, 7, 3, 3)?,
            );
        }
        Ok(())
    }

    #[test]
    fn fused_activation_and_cropped_projection_match_plane_ops() -> Result<()> {
        let device = Device::shared()?;
        let (h, w, cin, cout) = (13, 19, 8, 12);
        let input = Array::from_f32(&device, h * w, cin, &values(h * w * cin, 10))?;
        let alpha = Array::from_f32(&device, 1, w, &values(w, 11))?;
        let beta = Array::from_f32(&device, 1, w, &values(w, 12))?;
        let kernel = Array::from_f32(&device, cout, 9 * cin, &values(cout * 9 * cin, 13))?;
        let bias = Array::from_f32(&device, 1, cout, &values(cout, 14))?;
        let actual = input.spectral_conv_snake(
            &alpha,
            &beta,
            &SpectralWeight::new(kernel.clone()),
            &bias,
            0..h,
        )?;
        let reference = input
            .transpose()?
            .reshape(cin * h, w)?
            .snake_beta(&alpha, &beta, 0)?
            .conv2d_im2col(&kernel, &bias, cin, h, w, cout, 3, 3, 1, 1)?
            .snake_beta(&alpha, &beta, 0)?;
        exact(&actual, &reference.reshape(cout, h * w)?.transpose()?);

        // Both ends of each crop need the adjacent input row, even for
        // a single retained row inside a larger MPS product.
        let filter = SpectralWeight::new(kernel);
        for span in [0..2, 4..5, 3..10, h - 2..h] {
            let clipped = input.spectral_conv_snake(&alpha, &beta, &filter, &bias, span.clone())?;
            let owned = |x: &Array| x.slice(span.start * w, span.len() * w, 0, cout);
            exact(&owned(&clipped)?, &owned(&actual)?);
        }

        let out = Array::from_f32(&device, 2, 49 * cout, &values(98 * cout, 15))?;
        let offset = Array::from_f32(&device, 1, 2, &values(2, 16))?;
        let cropped = actual.spectral_output(w, &out, &offset, 2..11)?;
        let planes = actual
            .slice(2 * w, 9 * w, 0, cout)?
            .transpose()?
            .reshape(cout * 9, w)?;
        exact(
            &cropped,
            &planes.conv2d(&out, &offset, cout, 9, w, 2, 7, 7, 3, 3)?,
        );
        assert!(actual.spectral_output(w, &out, &offset, 2..h + 1).is_err());
        Ok(())
    }
}
