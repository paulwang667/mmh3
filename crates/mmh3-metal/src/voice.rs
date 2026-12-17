//! Reusable attention state for the EdgeIn Talker and waveform decoder.
use crate::{Device, Error, Result, ops::Array};

const KV: usize = 1024;
const HEADS: usize = 16;
const WINDOW: usize = 72;

/// Fixed-rate waveform convolutions. Keep the short, bandwidth-bound
/// projections in checkpoint precision and accumulate in FP32.
pub struct CodecWeight {
    storage: CodecStorage,
    inputs: usize,
    outputs: usize,
}

enum CodecStorage {
    Dense(Array, bool),
    Packed(crate::Buffer, usize),
}

impl CodecWeight {
    /// The source is [outputs, inputs] for convolution and [inputs, outputs]
    /// for transposed convolution. The codec has already flattened the taps.
    pub fn from_f32(
        device: &Device,
        inputs: usize,
        outputs: usize,
        values: &[f32],
        rows: usize,
        transposed: bool,
    ) -> Result<Self> {
        let source = if transposed {
            Array::from_f32(device, inputs, outputs, values)?
        } else {
            Array::from_f32(device, outputs, inputs, values)?
        };
        let short = matches!(rows, 4 | 32) || (transposed && matches!(rows, 1 | 2));
        let storage = if cfg!(target_arch = "aarch64")
            && short
            && inputs.is_multiple_of(32)
            && outputs.is_multiple_of(64)
            && values.iter().all(|v| v.to_bits() & 0xffff == 0)
        {
            let packed = device.alloc(values.len() * 2, None)?;
            device.run(
                "codec_pack",
                &[&source.buffer, &packed],
                &[
                    outputs as u32,
                    inputs as u32,
                    rows as u32,
                    transposed as u32,
                ],
                values.len(),
                false,
            )?;
            CodecStorage::Packed(packed, rows)
        } else {
            CodecStorage::Dense(
                if transposed {
                    source.transpose()?
                } else {
                    source
                },
                transposed,
            )
        };
        Ok(Self {
            storage,
            inputs,
            outputs,
        })
    }

    pub fn project(&self, x: &Array) -> Result<Array> {
        if x.cols != self.inputs {
            return Err(Error::new("invalid codec projection width".into()));
        }
        let (weight, rows) = match &self.storage {
            CodecStorage::Dense(w, _) if x.rows >= 160 => return x.audio_conv(w),
            CodecStorage::Dense(w, true) => return x.linear(w),
            CodecStorage::Dense(w, false) => return x.linear_small_batch(w),
            CodecStorage::Packed(weight, rows) => (weight, *rows),
        };
        if x.rows != rows {
            return Err(Error::new("invalid codec projection block length".into()));
        }
        let out = Array::empty(x.device(), rows, self.outputs)?;
        let (kernel, count, groups) = if rows == 4 {
            ("codec_four_rows", self.outputs, false)
        } else {
            ("codec_tile", self.outputs / 64, true)
        };
        x.device().run(
            kernel,
            &[weight, &x.buffer, &out.buffer],
            &[self.outputs as u32, self.inputs as u32, rows as u32],
            count,
            groups,
        )?;
        Ok(out)
    }
}

/// Work to apply while a tile is still in threadgroup memory.
pub enum AcousticFinish<'a> {
    Plain,
    Bias(&'a Array),
    Gelu(&'a Array),
    GeluTanh(&'a Array),
    Residual(&'a Array, &'a Array),
}

/// The first audio tower layers contain FP32 values within a few ULPs of
/// BF16. When *every* element fits, the 16-bit code keeps sign, 5 exponent
/// bits (biased exponents 96..127), 7 mantissa bits and a -4..3 ULP offset.
/// This is storage only. Both matrix products use the original FP32 values.
pub struct AcousticWeight {
    buffer: crate::Buffer,
    rows: usize,
    cols: usize,
    format: TileFormat,
}

enum TileFormat {
    Float,
    Compact(u32),
    BFloat,
}

impl AcousticWeight {
    /// Tile checkpoint bytes directly. Unlike the near-BF16 audio weights,
    /// visual projections have no low-bit residuals or exponent restrictions.
    pub fn from_bf16(device: &Device, rows: usize, cols: usize, data: &[u8]) -> Result<Self> {
        if rows.checked_mul(cols).and_then(|n| n.checked_mul(2)) != Some(data.len())
            || data.is_empty()
            || data.len() / 2 > u32::MAX as usize
            || !rows.is_multiple_of(64)
            || !cols.is_multiple_of(32)
        {
            return Err(Error::new("invalid visual BF16 matrix".into()));
        }
        if !cfg!(target_arch = "aarch64") {
            let values = data
                .chunks_exact(2)
                .map(|v| f32::from_le_bytes([0, 0, v[0], v[1]]))
                .collect::<Vec<_>>();
            return Self::from_f32(device, rows, cols, &values);
        }
        let mut packed = Vec::with_capacity(data.len());
        for block in data.chunks_exact(64 * cols * 2) {
            for start in (0..cols * 2).step_by(64) {
                for row in block.chunks_exact(cols * 2) {
                    packed.extend_from_slice(&row[start..start + 64]);
                }
            }
        }
        Ok(Self {
            buffer: device.buffer_from_bytes(&packed)?,
            rows,
            cols,
            format: TileFormat::BFloat,
        })
    }

    pub fn from_f32(device: &Device, rows: usize, cols: usize, data: &[f32]) -> Result<Self> {
        if rows.checked_mul(cols) != Some(data.len())
            || data.is_empty()
            || data.len() > u32::MAX as usize
            || !rows.is_multiple_of(64)
            || !cols.is_multiple_of(32)
        {
            return Err(Error::new("invalid acoustic weight shape".into()));
        }
        // Five exponent bits cover any contiguous range of 32 exponents.
        // Include the carry from shifting the signed residual to 0..7.
        let mut low = 255;
        let mut high = 0;
        for v in data {
            let bits = v.to_bits().wrapping_add(4);
            let exponent = (bits >> 23) & 255;
            low = low.min(exponent);
            high = high.max(exponent);
            if !cfg!(target_arch = "aarch64")
                || bits & 0xfff8 != 0
                || low == 0
                || high == 255
                || high - low >= 32
            {
                return Self::new(&Array::from_f32(device, rows, cols, data)?);
            }
        }
        let base = low << 23;
        let mut bytes = Vec::with_capacity(data.len() * 2);
        for block in data.chunks_exact(64 * cols) {
            for start in (0..cols).step_by(32) {
                for row in block.chunks_exact(cols) {
                    for v in &row[start..start + 32] {
                        let b = v.to_bits().wrapping_add(4) - base;
                        let code = (b >> 16 & 0x8000) | (b >> 13 & 0x7ff8) | (b & 7);
                        bytes.extend_from_slice(&(code as u16).to_le_bytes());
                    }
                }
            }
        }
        Ok(Self {
            buffer: device.buffer_from_bytes(&bytes)?,
            rows,
            cols,
            format: TileFormat::Compact(base),
        })
    }

    pub fn storage_bytes(&self) -> usize {
        self.buffer.0.bytes
    }

    pub fn new(weight: &Array) -> Result<Self> {
        if !weight.rows.is_multiple_of(64) || !weight.cols.is_multiple_of(32) {
            return Err(Error::new("invalid acoustic tile shape".into()));
        }
        let buffer = if cfg!(target_arch = "aarch64") {
            let packed = Array::empty(weight.device(), weight.rows, weight.cols)?;
            weight.device().run(
                "acoustic_pack",
                &[&weight.buffer, &packed.buffer],
                &[(weight.len() / 4) as u32, weight.cols as u32],
                weight.len() / 4,
                false,
            )?;
            packed.buffer
        } else {
            weight.buffer.clone()
        };
        Ok(Self {
            buffer,
            rows: weight.rows,
            cols: weight.cols,
            format: TileFormat::Float,
        })
    }

    pub fn project(&self, x: &Array) -> Result<Array> {
        self.project_with(x, AcousticFinish::Plain)
    }

    pub fn project_with(&self, x: &Array, finish: AcousticFinish<'_>) -> Result<Array> {
        use AcousticFinish::*;
        if self.cols != x.cols {
            return Err(Error::new("invalid acoustic input width".into()));
        }
        if let Bias(b) | Gelu(b) | GeluTanh(b) | Residual(b, _) = finish
            && b.shape() != [1, self.rows]
        {
            return Err(Error::new("invalid acoustic bias".into()));
        }
        if let Residual(_, residual) = finish
            && residual.shape() != [x.rows, self.rows]
        {
            return Err(Error::new("invalid acoustic residual".into()));
        }
        if !cfg!(target_arch = "aarch64") {
            let y = x.linear(&Array {
                buffer: self.buffer.clone(),
                rows: self.rows,
                cols: self.cols,
            })?;
            return match finish {
                Plain => Ok(y),
                Bias(b) => y.add(b),
                Gelu(b) => y.add(b)?.gelu(false),
                GeluTanh(b) => y.add(b)?.gelu(true),
                Residual(b, r) => r.add(&y.add(b)?),
            };
        }
        // Reuse an existing binding for optional inputs the kernel ignores.
        let (mode, bias, residual) = match finish {
            Plain => (0, x, x),
            Bias(b) => (1, b, x),
            Gelu(b) => (2, b, x),
            GeluTanh(b) => (4, b, x),
            Residual(b, r) => (3, b, r),
        };
        let out = Array::empty(x.device(), x.rows, self.rows)?;
        let (kernel, height, base) = match self.format {
            TileFormat::Float => ("acoustic_packed_f32", 48, 0),
            TileFormat::Compact(base) => ("acoustic_compact", 48, base),
            TileFormat::BFloat => ("vision_bf16", 64, 0),
        };
        x.device().run(
            kernel,
            &[
                &self.buffer,
                &x.buffer,
                &out.buffer,
                &bias.buffer,
                &residual.buffer,
            ],
            &[out.cols as u32, x.cols as u32, x.rows as u32, mode, base],
            x.rows.div_ceil(height) * (out.cols / 64),
            true,
        )?;
        Ok(out)
    }
}

/// Each layer exclusively owns its K/V buffers. Only populated rows are
/// visible to attention, including after a reset or a capacity change.
pub struct VoiceCache {
    gains: Option<(Array, Array)>,
    keys: Array,
    values: Array,
    len: usize,
    cursor: usize,
}

impl VoiceCache {
    pub fn talker(q_gain: Array, k_gain: Array) -> Result<Self> {
        if q_gain.len() != 128 || k_gain.len() != 128 {
            return Err(Error::new("expected 128-channel Talker gains".into()));
        }
        let mut cache = Self::new(q_gain.device(), 16)?;
        cache.gains = Some((q_gain, k_gain));
        Ok(cache)
    }

    pub fn codec(device: &Device) -> Result<Self> {
        Self::new(device, WINDOW)
    }

    fn new(device: &Device, capacity: usize) -> Result<Self> {
        Ok(Self {
            gains: None,
            keys: Array::empty(device, capacity, KV)?,
            values: Array::empty(device, capacity, KV)?,
            len: 0,
            cursor: 0,
        })
    }

    pub fn reset(&mut self) {
        self.len = 0;
        self.cursor = 0;
    }

    pub fn valid_rows(&self) -> usize {
        self.len
    }

    fn grow(&self, src: &Array, capacity: usize) -> Result<Array> {
        let dst = Array::empty(src.device(), capacity, KV)?;
        let count = self.len * KV;
        src.device().run(
            "copy_rows",
            &[&src.buffer, &dst.buffer],
            &[count as u32, KV as u32, KV as u32, 0, 0],
            count,
            false,
        )?;
        Ok(dst)
    }

    /// The Talker appends a causal batch. The codec appends one frame and
    /// overwrites only the oldest slot once its window is full.
    pub fn forward(&mut self, qkv: &Array, angles: &Array) -> Result<Array> {
        let codec = self.gains.is_none();
        let dim = if codec { 64 } else { 128 };
        let rows = qkv.rows;
        if qkv.cols != HEADS * dim + 2 * KV
            || angles.shape() != [rows, dim / 2]
            || (codec && rows != 1)
        {
            return Err(Error::new("invalid voice QKV or rotary shape".into()));
        }
        let len = if codec {
            (self.len + 1).min(WINDOW)
        } else {
            self.len + rows
        };
        if len > self.keys.rows {
            let capacity = len.next_power_of_two();
            let keys = self.grow(&self.keys, capacity)?;
            self.values = self.grow(&self.values, capacity)?;
            self.keys = keys;
        }
        let device = qkv.device();
        let query = Array::empty(device, rows, HEADS * dim)?;
        let out = Array::empty(device, rows, HEADS * dim)?;
        let (q_gain, k_gain) = self
            .gains
            .as_ref()
            .map_or((angles, angles), |(q, k)| (q, k));
        device.run(
            "voice_append",
            &[
                &qkv.buffer,
                &angles.buffer,
                &q_gain.buffer,
                &k_gain.buffer,
                &query.buffer,
                &self.keys.buffer,
                &self.values.buffer,
            ],
            &[dim as u32, self.cursor as u32],
            rows * (HEADS + KV / dim),
            true,
        )?;
        let cursor = if codec {
            (self.cursor + 1) % WINDOW
        } else {
            len
        };
        let origin = if codec && len == WINDOW { cursor } else { 0 };
        device.run(
            if codec {
                "codec_attention"
            } else {
                "attention_128"
            },
            &[
                &query.buffer,
                &self.keys.buffer,
                &self.values.buffer,
                &out.buffer,
            ],
            &[
                len as u32,
                HEADS as u32,
                (KV / dim) as u32,
                dim as u32,
                (rows > 1) as u32,
                rows as u32,
                origin as u32,
            ],
            rows.div_ceil(8) * HEADS,
            true,
        )?;
        self.len = len;
        self.cursor = cursor;
        Ok(out)
    }
}

impl Array {
    /// FP32 convolution over flattened windows. The last output tile may
    /// use only 32 of its 64 channels (e.g. 480 in the encoder, 96 in Codec).
    pub fn audio_conv(&self, weight: &Self) -> Result<Self> {
        if !cfg!(target_arch = "aarch64")
            || !self.rows.is_multiple_of(8)
            || !self.cols.is_multiple_of(32)
            || !weight.rows.is_multiple_of(32)
        {
            return self.linear(weight);
        }
        if self.cols != weight.cols {
            return Err(Error::new("invalid convolution input width".into()));
        }
        let out = Self::empty(self.device(), self.rows, weight.rows)?;
        self.device().run(
            "audio_conv",
            &[&weight.buffer, &self.buffer, &out.buffer],
            &[weight.rows as u32, self.cols as u32, self.rows as u32],
            self.rows.div_ceil(64) * weight.rows.div_ceil(64),
            true,
        )?;
        Ok(out)
    }

    /// Add channel bias, apply GELU, zero pad, and gather the next 3x3
    /// stride-two convolution. For the first layer, project the nine mel
    /// values directly, avoiding a narrow MPS product and a full image write.
    pub fn audio_patches(
        &self,
        time: usize,
        freq: usize,
        bias: &Self,
        mel_weight: Option<&Self>,
    ) -> Result<Self> {
        let channels = bias.cols;
        if time == 0
            || freq == 0
            || bias.rows != 1
            || !self.rows.is_multiple_of(time)
            || !(self.rows / time).is_multiple_of(freq)
            || match mel_weight {
                Some(w) => self.cols != 9 || w.shape() != [channels, 9],
                None => self.cols != channels,
            }
        {
            return Err(Error::new("invalid audio patch layout".into()));
        }
        let batch = self.rows / time / freq;
        let (rows, cols) = (time.div_ceil(2), freq.div_ceil(2));
        let out = Self::empty(self.device(), batch * rows * cols, 9 * channels)?;
        // Including the one-pixel boundary never exceeds the nine taps per output.
        let threads = batch * (2 * rows + 1) * (2 * cols + 1) * channels;
        self.device().run(
            "audio_patches",
            &[
                &self.buffer,
                &mel_weight.unwrap_or(self).buffer,
                &bias.buffer,
                &out.buffer,
            ],
            &[
                time as u32,
                freq as u32,
                channels as u32,
                mel_weight.is_some() as u32,
            ],
            threads,
            false,
        )?;
        Ok(out)
    }

    /// Add channel bias and apply the waveform decoder's SnakeBeta activation.
    pub fn bias_snake(&self, bias: &Array, alpha: &Array, inv_beta: &Array) -> Result<Self> {
        if [bias, alpha, inv_beta]
            .iter()
            .any(|v| v.shape() != [1, self.cols])
        {
            return Err(Error::new("invalid codec activation channels".into()));
        }
        let out = Self::empty(self.device(), self.rows, self.cols)?;
        self.device().run(
            "codec_bias_snake",
            &[
                &self.buffer,
                &bias.buffer,
                &alpha.buffer,
                &inv_beta.buffer,
                &out.buffer,
            ],
            &[self.len() as u32, self.cols as u32],
            self.len(),
            false,
        )?;
        Ok(out)
    }

    /// Add channel bias before the skip connection.
    pub fn bias_residual(&self, bias: &Array, residual: &Array) -> Result<Self> {
        if bias.shape() != [1, self.cols] || residual.shape() != self.shape() {
            return Err(Error::new("invalid codec residual shape".into()));
        }
        let out = Self::empty(self.device(), self.rows, self.cols)?;
        self.device().run(
            "codec_bias_residual",
            &[&self.buffer, &bias.buffer, &residual.buffer, &out.buffer],
            &[self.len() as u32, self.cols as u32],
            self.len(),
            false,
        )?;
        Ok(out)
    }

    /// Bidirectional self-attention over [time, Q | K | V] with 64 channels per head.
    pub fn acoustic_attention(&self) -> Result<Self> {
        if !self.cols.is_multiple_of(3 * 64) {
            return Err(Error::new("invalid packed acoustic QKV".into()));
        }
        let heads = self.cols / (3 * 64);
        let out = Self::empty(self.device(), self.rows, self.cols / 3)?;
        self.device().run(
            "acoustic_attention",
            &[&self.buffer, &out.buffer],
            &[
                self.rows as u32,
                heads as u32,
                heads as u32,
                64,
                0,
                self.rows as u32,
            ],
            self.rows.div_ceil(8) * heads,
            true,
        )?;
        Ok(out)
    }

    /// Channel-wise causal convolution. The kernel rows are ordered from
    /// oldest to newest, matching the incremental decoder's accumulation.
    pub fn causal_depthwise(
        &self,
        tail: &Self,
        kernel: &Self,
        bias: &Self,
    ) -> Result<(Self, Self)> {
        if kernel.shape() != [tail.rows + 1, self.cols]
            || tail.cols != self.cols
            || bias.shape() != [1, self.cols]
            || self.len() + tail.len() > u32::MAX as usize
        {
            return Err(Error::new("invalid depthwise convolution shape".into()));
        }
        let out = Self::empty(self.device(), self.rows, self.cols)?;
        let next = Self::empty(self.device(), tail.rows, self.cols)?;
        self.device().run(
            "voice_depthwise",
            &[
                &self.buffer,
                &tail.buffer,
                &kernel.buffer,
                &bias.buffer,
                &out.buffer,
                &next.buffer,
            ],
            &[self.len() as u32, self.cols as u32, tail.len() as u32],
            self.len().max(tail.len()),
            false,
        )?;
        Ok((out, next))
    }

    /// Gather a causal convolution's patches and save its next history in
    /// one pass, including when the block is shorter than the history.
    pub fn causal_windows(
        &self,
        tail: &Self,
        taps: usize,
        dilation: usize,
    ) -> Result<(Self, Self)> {
        if taps < 2
            || dilation == 0
            || (taps - 1).checked_mul(dilation) != Some(tail.rows)
            || self.cols != tail.cols
            || self.len() + tail.len() > u32::MAX as usize
        {
            return Err(Error::new("invalid causal convolution history".into()));
        }
        let windows = Self::empty(self.device(), self.rows, self.cols * taps)?;
        let next = Self::empty(self.device(), tail.rows, self.cols)?;
        let lanes = if self.cols.is_multiple_of(4) { 4 } else { 1 };
        self.device().run(
            "voice_windows",
            &[&self.buffer, &tail.buffer, &windows.buffer, &next.buffer],
            &[
                (windows.len() / lanes) as u32,
                (self.cols / lanes) as u32,
                taps as u32,
                dilation as u32,
                (tail.len() / lanes) as u32,
                (self.len() / lanes) as u32,
                lanes as u32,
            ],
            windows.len().max(tail.len()) / lanes,
            false,
        )?;
        Ok((windows, next))
    }

    /// Add the preceding transposed-convolution overlap and channel bias,
    /// retaining only the second half of the final row for the next call.
    pub fn overlap_add_bias(&self, carry: &Self, bias: &Self) -> Result<(Self, Self)> {
        let half = self.cols / 2;
        if !self.cols.is_multiple_of(2)
            || carry.shape() != [1, half]
            || bias.rows != 1
            || !half.is_multiple_of(bias.cols)
        {
            return Err(Error::new("invalid waveform overlap or bias".into()));
        }
        let out = Self::empty(self.device(), self.len() / 2 / bias.cols, bias.cols)?;
        let next = Self::empty(self.device(), 1, half)?;
        self.device().run(
            "voice_overlap",
            &[
                &self.buffer,
                &carry.buffer,
                &bias.buffer,
                &out.buffer,
                &next.buffer,
            ],
            &[out.len() as u32, half as u32, bias.cols as u32],
            out.len(),
            false,
        )?;
        Ok((out, next))
    }
}
