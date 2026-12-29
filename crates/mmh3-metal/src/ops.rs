//! FP32 tensor operations, with packed low-precision inputs used inside matrix products.
use crate::{
    AttentionPrecision, Buffer, Device, Error, LinearPrecision, Result, check, mmh3_metal_matmul,
};
use mmh3_core::safetensors::DType;

#[derive(Clone)]
pub struct Array {
    pub(crate) buffer: Buffer,
    pub(crate) rows: usize,
    pub(crate) cols: usize,
}

/// Queue one small integer reduction per activation, then read the group
/// together. A fence after every layer can hide a scheduling-dependent fault.
pub struct FiniteTrace {
    slots: Buffer,
    count: usize,
}

impl FiniteTrace {
    pub fn new(device: &Device, capacity: usize) -> Result<Self> {
        let bytes = size(capacity, 1)?;
        Ok(Self {
            slots: device.buffer_from_bytes(&vec![0xff; bytes])?,
            count: 0,
        })
    }

    pub fn push(&mut self, x: &Array) -> Result<()> {
        if self.count >= self.slots.0.bytes / 4 {
            return Err(Error::new("finite trace is full".into()));
        }
        let n = u32::try_from(x.len()).map_err(|_| Error::new("matrix too large".into()))?;
        x.device().run(
            "first_nonfinite",
            &[&x.buffer, &self.slots],
            &[n, self.count as u32],
            x.len(),
            false,
        )?;
        self.count += 1;
        Ok(())
    }

    /// Earliest failing activation in submission order and its first bad lane.
    pub fn finish(self) -> Result<Option<(usize, usize)>> {
        Ok(self
            .slots
            .to_bytes()?
            .chunks_exact(4)
            .take(self.count)
            .enumerate()
            .find_map(|(slot, bytes)| {
                let i = u32::from_ne_bytes(bytes.try_into().unwrap());
                (i != u32::MAX).then_some((slot, i as usize))
            }))
    }
}

pub(crate) struct RowMap {
    buffer: Buffer,
    len: usize,
    maximum: usize,
}

impl RowMap {
    pub fn new(device: &Device, rows: &[usize]) -> Result<Self> {
        let maximum = *rows
            .iter()
            .max()
            .ok_or_else(|| Error::new("empty row map".into()))?;
        if maximum > u32::MAX as usize {
            return Err(Error::new("row index too large".into()));
        }

        let bytes: Vec<_> = rows
            .iter()
            .flat_map(|&i| (i as u32).to_ne_bytes())
            .collect();
        Ok(Self {
            buffer: device.alloc(bytes.len(), Some(&bytes))?,
            len: rows.len(),
            maximum,
        })
    }
}

fn size(rows: usize, cols: usize) -> Result<usize> {
    let n = rows
        .checked_mul(cols)
        .filter(|&n| n > 0 && n <= u32::MAX as usize)
        .ok_or_else(|| Error::new("Metal array shape is empty or too large".into()))?;
    n.checked_mul(4)
        .ok_or_else(|| Error::new("Metal allocation size overflow".into()))
}

/// Queries one threadgroup of `flash_attention` answers.
const TENSOR_ATTENTION_QUERIES: usize = 64;

/// Output rows and columns one threadgroup of `mpp_int8` or `mpp_fp16` answers.
const PRODUCT_TILE: (usize, usize) = (128, 64);

/// What a product of INT8 weights does to its result besides restoring the rows' scales. Each
/// step is a pass over the whole output when it runs on its own, so the products on the matrix
/// units and the MPS product's one pass after it take them all at once.
#[derive(Default)]
pub(crate) struct Finish<'a> {
    /// One scale an output: the weight's own.
    pub scales: Option<&'a Array>,
    /// One bias an output.
    pub bias: Option<&'a Array>,
    /// A result of the product's shape to add, such as a LoRA's. The products on the matrix units
    /// write theirs over it.
    pub addend: Option<Array>,
    /// A LoRA whose up projection is still to run. The products on the matrix units run it a tile
    /// at a time, so its output is never written whole.
    pub lora: Option<Lora<'a>>,
    /// SwiGLU of the result, whose outputs alternate 16 gates and their 16 up values, as
    /// `Weights::interleave_swiglu` orders a layer's: half as many outputs, and only the INT8
    /// product on the matrix units takes it.
    pub swiglu: bool,
}

/// The result of a LoRA's down projection, `mid`, and the FP16 weights of its up projection, with
/// the adapter's scale in them.
pub(crate) struct Lora<'a> {
    pub mid: Array,
    pub up: &'a Buffer,
}

impl Finish<'_> {
    fn check(&self, rows: usize, outputs: usize) -> Result<()> {
        let vector = |v: Option<&Array>| v.is_none_or(|v| v.shape() == [1, outputs]);
        if !vector(self.scales)
            || !vector(self.bias)
            || self
                .addend
                .as_ref()
                .is_some_and(|a| a.shape() != [rows, outputs])
            || self
                .lora
                .as_ref()
                .is_some_and(|l| l.mid.rows != rows || l.up.0.bytes != outputs * l.mid.cols * 2)
            || (self.swiglu
                && (self.addend.is_some()
                    || self.lora.is_some()
                    || !outputs.is_multiple_of(INT8_GROUP.1)))
        {
            return Err(Error::new("product finish shapes mismatch".into()));
        }
        Ok(())
    }

    fn flags(&self) -> u32 {
        self.scales.is_some() as u32
            | (self.bias.is_some() as u32) << 1
            | (self.addend.is_some() as u32) << 2
            | (self.lora.is_some() as u32) << 3
            | (self.swiglu as u32) << 4
    }

    /// The LoRA's up projection run whole and added to the addend, for a product that cannot run
    /// it a tile at a time.
    fn lora_into_addend(mut self, outputs: usize) -> Result<Self> {
        if let Some(lora) = self.lora.take() {
            let part = lora.mid.linear_half(lora.up, outputs)?;
            self.addend = Some(match self.addend.take() {
                Some(addend) => addend.add(&part)?,
                None => part,
            });
        }
        Ok(self)
    }

    /// The same steps, a pass each, for a product that cannot take them itself.
    pub(crate) fn apply(self, mut result: Array) -> Result<Array> {
        self.check(result.rows, result.cols)?;
        if self.swiglu {
            return Err(Error::new("SwiGLU is the INT8 product's own".into()));
        }
        let this = self.lora_into_addend(result.cols)?;
        if let Some(scales) = this.scales {
            result = result.mul(scales)?;
        }
        if let Some(bias) = this.bias {
            result = result.add(bias)?;
        }
        if let Some(addend) = &this.addend {
            result = result.add(addend)?;
        }
        Ok(result)
    }
}

impl Array {
    pub fn shape(&self) -> [usize; 2] {
        [self.rows, self.cols]
    }

    pub fn from_f32(device: &Device, rows: usize, cols: usize, data: &[f32]) -> Result<Self> {
        let bytes = size(rows, cols)?;
        if data.len() != bytes / 4 {
            return Err(Error::new("array data does not match its shape".into()));
        }

        // SAFETY: every f32 consists of four initialized bytes, read only during allocation.
        let data = unsafe { std::slice::from_raw_parts(data.as_ptr().cast(), bytes) };
        Ok(Self {
            buffer: device.alloc(bytes, Some(data))?,
            rows,
            cols,
        })
    }

    pub fn zeros(device: &Device, rows: usize, cols: usize) -> Result<Self> {
        let out = Self::empty(device, rows, cols)?;
        device.run(
            "fill_zero",
            &[&out.buffer],
            &[out.len() as u32],
            out.len(),
            false,
        )?;
        Ok(out)
    }

    pub(crate) fn empty(device: &Device, rows: usize, cols: usize) -> Result<Self> {
        Ok(Self {
            buffer: device.alloc(size(rows, cols)?, None)?,
            rows,
            cols,
        })
    }

    pub fn to_f32(&self) -> Result<Vec<f32>> {
        self.buffer.read_f32(self.len())
    }

    /// Diagnostic fence. Read only the first invalid index, even for a large activation.
    pub fn first_nonfinite(&self) -> Result<Option<usize>> {
        let mut trace = FiniteTrace::new(self.device(), 1)?;
        trace.push(self)?;
        Ok(trace.finish()?.map(|(_, i)| i))
    }

    pub fn len(&self) -> usize {
        self.rows * self.cols
    }

    pub fn is_empty(&self) -> bool {
        false
    }

    pub fn device(&self) -> &Device {
        &self.buffer.0.device
    }

    pub fn reshape(&self, rows: usize, cols: usize) -> Result<Self> {
        if size(rows, cols)? / 4 != self.len() {
            return Err(Error::new("reshape changes the number of values".into()));
        }

        Ok(Self {
            buffer: self.buffer.clone(),
            rows,
            cols,
        })
    }

    pub fn linear(&self, weight: &Self) -> Result<Self> {
        if self.cols != weight.cols || !std::sync::Arc::ptr_eq(&self.device().0, &weight.device().0)
        {
            return Err(Error::new("matrix product shapes or devices differ".into()));
        }

        let out = Self::empty(self.device(), self.rows, weight.rows)?;
        // SAFETY: input, weight and output extents match M×K, N×K, M×N. All share a device.
        check(unsafe {
            mmh3_metal_matmul(
                self.device().0.0.as_ptr(),
                self.buffer.0.pointer.as_ptr(),
                weight.buffer.0.pointer.as_ptr(),
                out.buffer.0.pointer.as_ptr(),
                self.rows,
                weight.rows,
                self.cols,
                weight.rows,
                0,
                false,
            )
        })?;
        Ok(out)
    }

    /// Matrix-vector product with GGUF Q4_K weights held in `weights` (one thread per
    /// output row, dequantizing on the fly): `self` is a single row of `cols` inputs and
    /// the result is `[1, rows]`. `cols` must be a multiple of the 256-value block size
    /// and `weights` must hold exactly `rows * (cols / 256) * 144` bytes.
    pub fn linear_q4k(&self, weights: &Buffer, rows: usize, cols: usize) -> Result<Self> {
        if self.rows != 1 || self.cols != cols {
            return Err(Error::new(
                "q4k_matvec needs a single activation row matching the weight width".into(),
            ));
        }
        if cols % 256 != 0 {
            return Err(Error::new("q4k_matvec needs a block-aligned width".into()));
        }
        let expected = rows * (cols / 256) * 144;
        if weights.0.bytes != expected {
            return Err(Error::new(format!(
                "q4k weights hold {} bytes, expected {expected}",
                weights.0.bytes
            )));
        }
        if !std::sync::Arc::ptr_eq(&self.device().0, &weights.0.device.0) {
            return Err(Error::new("q4k weights belong to a different device".into()));
        }
        let out = Self::empty(self.device(), 1, rows)?;
        self.device().run(
            "q4k_matvec",
            &[weights, &self.buffer, &out.buffer],
            &[rows as u32, cols as u32],
            rows,
            false,
        )?;
        Ok(out)
    }

    /// Matrix-vector product with GGUF Q8_0 weights held in `weights` (one
    /// thread per output row, dequantizing on the fly): `self` is a single
    /// row of `cols` inputs and the result is `[1, rows]`. `cols` must be a
    /// multiple of 32 and `weights` must hold exactly
    /// `rows * (cols / 32) * 34` bytes. This keeps dense weights quantized
    /// on device (~2.5x less traffic than the f32 upload).
    pub fn linear_q8_0(&self, weights: &Buffer, rows: usize, cols: usize) -> Result<Self> {
        if self.rows != 1 || self.cols != cols {
            return Err(Error::new(
                "q8_0_matvec needs a single activation row matching the weight width".into(),
            ));
        }
        if cols % 32 != 0 {
            return Err(Error::new("q8_0_matvec needs a 32-aligned width".into()));
        }
        let expected = rows * (cols / 32) * 34;
        if weights.0.bytes != expected {
            return Err(Error::new(format!(
                "q8_0 weights hold {} bytes, expected {expected}",
                weights.0.bytes
            )));
        }
        if !std::sync::Arc::ptr_eq(&self.device().0, &weights.0.device.0) {
            return Err(Error::new("q8_0 weights belong to a different device".into()));
        }
        let out = Self::empty(self.device(), 1, rows)?;
        self.device().run(
            "q8_0_matvec",
            &[weights, &self.buffer, &out.buffer],
            &[rows as u32, cols as u32],
            rows,
            false,
        )?;
        Ok(out)
    }

    /// SIMD-group cooperative variant of [`Self::linear_q8_0`];
    /// 32 lanes share each output row. Requires cols%32==0 and
    /// the same Q8_0 weight layout.
    pub fn linear_q8_0_simd(&self, weights: &Buffer, rows: usize, cols: usize) -> Result<Self> {
        self.linear_q8_0_range(weights, rows, cols, 0..rows)
    }

    fn check_tiled(&self, weights: &Buffer, rows: usize, cols: usize) -> Result<u32> {
        if !std::sync::Arc::ptr_eq(&self.device().0, &weights.0.device.0)
            || self.cols != cols
            || !cols.is_multiple_of(1024)
            || !rows.is_multiple_of(32)
        {
            return Err(Error::new("invalid tiled Q8 projection".into()));
        }
        let tiles = (rows / 4)
            .checked_mul(cols / 1024)
            .ok_or_else(|| Error::new("Q8 tile count overflow".into()))?;
        if tiles.checked_mul(4352) == Some(weights.0.bytes) {
            return Ok(0);
        }
        if tiles.checked_mul(4256).and_then(|n| n.checked_add(2048)) == Some(weights.0.bytes) {
            return u32::try_from(2048 + tiles * 160)
                .map_err(|_| Error::new("Q8 dictionary offset overflow".into()));
        }
        Err(Error::new("invalid Q8 tile buffer length".into()))
    }

    /// Q8 in 4 × 1024 tiles. The buffer length distinguishes inline FP16
    /// scales from a 2 KiB dictionary and 160 bytes of indices per tile.
    pub fn linear_q8_0_tiled(&self, weights: &Buffer, rows: usize, cols: usize) -> Result<Self> {
        let offset = self.check_tiled(weights, rows, cols)?;
        let kernel = match self.rows {
            1 => "q8_0_tiled",
            2 => "q8_0_verify",
            _ => return Err(Error::new("expected one or two Q8 token rows".into())),
        };
        let out = Self::empty(self.device(), self.rows, rows)?;
        self.device().run(
            kernel,
            &[weights, &self.buffer, &out.buffer],
            &[rows as u32, cols as u32, offset],
            rows / 32,
            true,
        )?;
        Ok(out)
    }

    /// Two independent projections in one grid. No intermediate weight concatenation.
    pub fn tiled_parallel(&self, a: (&Buffer, usize), b: (&Buffer, usize)) -> Result<(Self, Self)> {
        let left_offset = self.check_tiled(a.0, a.1, self.cols)?;
        let right_offset = self.check_tiled(b.0, b.1, self.cols)?;
        if self.rows != 1 {
            return Err(Error::new("parallel Q8 expects one row".into()));
        }
        let left = Self::empty(self.device(), 1, a.1)?;
        let right = Self::empty(self.device(), 1, b.1)?;
        self.device().run(
            "q8_0_parallel",
            &[a.0, &self.buffer, &left.buffer, b.0, &right.buffer],
            &[a.1 as u32, self.cols as u32, left_offset, right_offset],
            (a.1 + b.1) / 32,
            true,
        )?;
        Ok((left, right))
    }

    /// Single-token Q8 projections and two narrow FP32 GDN gates.
    pub fn tiled_gdn(
        &self,
        qkv: (&Buffer, usize),
        z: (&Buffer, usize),
        a: &Self,
        b: &Self,
    ) -> Result<(Self, Self, Self, Self)> {
        if self.shape() != [1, 2048] || a.shape() != [16, 2048] || b.shape() != a.shape() {
            return Err(Error::new("invalid GDN projection dimensions".into()));
        }
        self.tiled_gdn_impl(qkv, z, &a.buffer, &b.buffer, false)
    }

    /// Single-token GDN gates from interleaved BF16 [512, 32, 4] weights.
    /// The 32 lanes read four consecutive input weights per gate and head.
    pub fn tiled_gdn_bf16(
        &self,
        qkv: (&Buffer, usize),
        z: (&Buffer, usize),
        gates: &Buffer,
    ) -> Result<(Self, Self, Self, Self)> {
        if self.shape() != [1, 2048] || gates.0.bytes != 32 * 2048 * 2
            || !std::sync::Arc::ptr_eq(&self.device().0, &gates.0.device.0)
        {
            return Err(Error::new("invalid BF16 GDN gates".into()));
        }
        self.tiled_gdn_impl(qkv, z, gates, gates, true)
    }

    fn tiled_gdn_impl(
        &self,
        qkv: (&Buffer, usize),
        z: (&Buffer, usize),
        a: &Buffer,
        b: &Buffer,
        packed: bool,
    ) -> Result<(Self, Self, Self, Self)> {
        let q_offset = self.check_tiled(qkv.0, qkv.1, self.cols)?;
        let z_offset = self.check_tiled(z.0, z.1, self.cols)?;
        let q = Self::empty(self.device(), 1, qkv.1)?;
        let gate = Self::empty(self.device(), 1, z.1)?;
        let av = Self::empty(self.device(), 1, 16)?;
        let bv = Self::empty(self.device(), 1, 16)?;
        self.device().run(
            "q8_0_gdn",
            &[
                qkv.0, &self.buffer, &q.buffer, z.0, &gate.buffer,
                a, b, &av.buffer, &bv.buffer,
            ],
            &[qkv.1 as u32, q_offset, z_offset, packed as u32],
            1 + (qkv.1 + z.1) / 32,
            true,
        )?;
        Ok((q, gate, av, bv))
    }

    /// Single-row Q8 gate and up projections with a shared SwiGLU epilogue.
    pub fn tiled_swiglu(&self, gate: &Buffer, up: &Buffer, rows: usize) -> Result<Self> {
        if self.rows != 1 {
            return Err(Error::new("tiled SwiGLU expects one row".into()));
        }
        let g = self.check_tiled(gate, rows, self.cols)?;
        let u = self.check_tiled(up, rows, self.cols)?;
        let out = Self::empty(self.device(), 1, rows)?;
        self.device().run(
            "q8_0_swiglu",
            &[gate, up, &self.buffer, &out.buffer],
            &[(self.cols / 32) as u32, g, u],
            rows / 32,
            true,
        )?;
        Ok(out)
    }

    /// Fold the residual addition into the last projection of the MLP.
    pub fn tiled_add(&self, weights: &Buffer, rows: usize, residual: &Self) -> Result<Self> {
        let offset = self.check_tiled(weights, rows, self.cols)?;
        if self.rows != 1
            || residual.shape() != [1, rows]
            || !std::sync::Arc::ptr_eq(&self.device().0, &residual.device().0)
        {
            return Err(Error::new("invalid Q8 residual shape".into()));
        }
        let out = Self::empty(self.device(), 1, rows)?;
        self.device().run(
            "q8_0_add",
            &[weights, &self.buffer, &out.buffer, &residual.buffer],
            &[rows as u32, self.cols as u32, offset],
            rows / 32,
            true,
        )?;
        Ok(out)
    }

    /// Return both the updated residual stream and its RMS-normalized projection input.
    pub fn add_rms(&self, delta: &Self, gain: &Self, epsilon: f32) -> Result<(Self, Self)> {
        if self.shape() != delta.shape() || gain.len() != self.cols {
            return Err(Error::new("invalid residual normalization shape".into()));
        }
        if self.cols != 2048 {
            let stream = self.add(delta)?;
            let y = stream.norm(gain, epsilon, false)?;
            return Ok((stream, y));
        }
        let stream = Self::empty(self.device(), self.rows, self.cols)?;
        let y = Self::empty(self.device(), self.rows, self.cols)?;
        self.device().run(
            "add_rms_2048",
            &[
                &self.buffer,
                &delta.buffer,
                &gain.buffer,
                &stream.buffer,
                &y.buffer,
            ],
            &[epsilon.to_bits()],
            self.rows,
            true,
        )?;
        Ok((stream, y))
    }

    /// Add a scaled attention update only to the audio suffix. Keep the
    /// original product rounding and avoid constructing a padded matrix.
    pub fn add_scaled_suffix(&self, update: &Self, scale: &Self) -> Result<Self> {
        if update.rows > self.rows || update.cols != self.cols || scale.shape() != [1, self.cols] {
            return Err(Error::new("invalid scaled suffix shape".into()));
        }
        let out = Self::empty(self.device(), self.rows, self.cols)?;
        self.device().run(
            "add_scaled_suffix",
            &[&self.buffer, &update.buffer, &scale.buffer, &out.buffer],
            &[(self.len() - update.len()) as u32, self.cols as u32],
            self.len(),
            false,
        )?;
        Ok(out)
    }

    /// Project a contiguous range of output rows without slicing or copying
    /// the underlying Q8_0 weight buffer. Output indices start at zero.
    pub fn linear_q8_0_range(
        &self,
        weights: &Buffer,
        rows: usize,
        cols: usize,
        range: std::ops::Range<usize>,
    ) -> Result<Self> {
        if self.rows != 1
            || self.cols != cols
            || !cols.is_multiple_of(32)
            || range.is_empty()
            || range.end > rows
            || rows > u32::MAX as usize
            || cols > u32::MAX as usize
            || rows.checked_mul((cols / 32) * 34) != Some(weights.0.bytes)
        {
            return Err(Error::new("q8_0_matvec_simd shape mismatch".into()));
        }
        let count = range.len();
        let out = Self::empty(self.device(), 1, count)?;
        let (kernel, tile) = if cfg!(target_arch = "aarch64") && cols >= 1024 {
            ("q8_0_decode4", 32)
        } else {
            ("q8_0_matvec_simd", 8)
        };
        self.device().run(
            kernel,
            &[weights, &self.buffer, &out.buffer],
            &[count as u32, cols as u32, range.start as u32],
            count.div_ceil(tile),
            true,
        )?;
        Ok(out)
    }

    /// Fused gate+up Q4_K projections with SwiGLU:
    /// `silu(self @ gate) * (self @ up)` in one dispatch.
    pub fn swiglu_q4k(&self, gate: &Buffer, up: &Buffer, rows: usize, cols: usize) -> Result<Self> {
        if self.rows != 1 || self.cols != cols {
            return Err(Error::new(
                "swiglu_q4k needs a single activation row matching the weight width".into(),
            ));
        }
        if cols % 256 != 0 {
            return Err(Error::new("swiglu_q4k needs a block-aligned width".into()));
        }
        let expected = rows * (cols / 256) * 144;
        for weights in [gate, up] {
            if weights.0.bytes != expected {
                return Err(Error::new(format!(
                    "swiglu_q4k weights hold {} bytes, expected {expected}",
                    weights.0.bytes
                )));
            }
            if !std::sync::Arc::ptr_eq(&self.device().0, &weights.0.device.0) {
                return Err(Error::new("swiglu_q4k weights belong to a different device".into()));
            }
        }
        let out = Self::empty(self.device(), 1, rows)?;
        self.device().run(
            "q4k_swiglu",
            &[gate, up, &self.buffer, &out.buffer],
            &[rows as u32, cols as u32],
            rows,
            false,
        )?;
        Ok(out)
    }

    /// `linear` written into `out` from its row `row` on, for a product whose input rows are built
    /// a slice at a time, such as the im2col rows of a long signal.
    pub(crate) fn linear_into(&self, weight: &Self, out: &Self, row: usize) -> Result<()> {
        if self.cols != weight.cols
            || out.cols != weight.rows
            || row.checked_add(self.rows).is_none_or(|end| end > out.rows)
            || !std::sync::Arc::ptr_eq(&self.device().0, &weight.device().0)
            || !std::sync::Arc::ptr_eq(&self.device().0, &out.device().0)
        {
            return Err(Error::new("matrix product shapes or devices differ".into()));
        }

        // SAFETY: input, weight and output extents match M×K, N×K and the M×N rows of the output
        // from `row`. All share a device.
        check(unsafe {
            mmh3_metal_matmul(
                self.device().0.0.as_ptr(),
                self.buffer.0.pointer.as_ptr(),
                weight.buffer.0.pointer.as_ptr(),
                out.buffer.0.pointer.as_ptr(),
                self.rows,
                weight.rows,
                self.cols,
                out.cols,
                row * out.cols,
                false,
            )
        })
    }

    /// Expand BF16 checkpoint weights in each FP32 matrix tile on Apple Silicon.
    pub fn linear_bf16_tiles(&self, weight: &Buffer, rows: usize) -> Result<Self> {
        if !cfg!(target_arch = "aarch64")
            || !rows.is_multiple_of(64)
            || !self.cols.is_multiple_of(32)
            || size(rows, self.cols)? / 2 != weight.0.bytes
        {
            return Err(Error::new("invalid BF16 checkpoint matrix".into()));
        }
        let out = Self::empty(self.device(), self.rows, rows)?;
        self.device().run(
            "lm_prefill_bf16",
            &[weight, &self.buffer, &out.buffer],
            &[rows as u32, self.cols as u32, self.rows as u32],
            self.rows.div_ceil(64) * (rows / 64),
            true,
        )?;
        Ok(out)
    }

    /// Expand packed weights in reusable FP32 slabs of at most 32 MiB (or one weight row).
    /// Consecutive encoders on the same queue order scratch writes after the previous MPS read.
    pub(crate) fn linear_packed(
        &self,
        weight: &Buffer,
        outputs: usize,
        dtype: DType,
    ) -> Result<Self> {
        self.linear_packed_slab(
            weight,
            outputs,
            dtype,
            (32 * 1024 * 1024 / 4 / self.cols).max(1),
        )
    }

    pub(crate) fn linear_packed_slab(
        &self,
        weight: &Buffer,
        outputs: usize,
        dtype: DType,
        slab_rows: usize,
    ) -> Result<Self> {
        if !std::sync::Arc::ptr_eq(&self.device().0, &weight.0.device.0)
            || outputs
                .checked_mul(self.cols)
                .and_then(|n| n.checked_mul(dtype.size_in_bytes()))
                != Some(weight.0.bytes)
            || slab_rows == 0
        {
            return Err(Error::new("packed matrix shape or device mismatch".into()));
        }

        size(outputs, self.cols)?;
        let out = Self::empty(self.device(), self.rows, outputs)?;
        let scratch = Self::empty(self.device(), slab_rows.min(outputs), self.cols)?;
        for first in (0..outputs).step_by(slab_rows) {
            let count = slab_rows.min(outputs - first);
            self.device().run(
                "convert_float",
                &[weight, &scratch.buffer],
                &[
                    (count * self.cols) as u32,
                    dtype_code(dtype)?,
                    (first * self.cols) as u32,
                ],
                count * self.cols,
                false,
            )?;
            // SAFETY: each product writes a disjoint column slab in the full output matrix.
            // The command buffer retains scratch until all encoded reads complete.
            check(unsafe {
                mmh3_metal_matmul(
                    self.device().0.0.as_ptr(),
                    self.buffer.0.pointer.as_ptr(),
                    scratch.buffer.0.pointer.as_ptr(),
                    out.buffer.0.pointer.as_ptr(),
                    self.rows,
                    count,
                    self.cols,
                    outputs,
                    first,
                    false,
                )
            })?;
        }

        Ok(out)
    }

    /// MPP reads checkpoint INT8 bytes directly; only the current activation is packed.
    pub(crate) fn linear_int8(
        &self,
        weight: &Buffer,
        outputs: usize,
        precision: LinearPrecision,
        finish: Finish,
    ) -> Result<Self> {
        self.packed_product(Packing::Plain, weight, outputs, precision, finish)
    }

    /// `linear_int8` of these rows rotated by ConvRot's Hadamard transform, which a ConvRot
    /// layer's weights expect. The rotation happens as the rows are packed.
    pub(crate) fn rotate_linear_int8(
        &self,
        weight: &Buffer,
        outputs: usize,
        precision: LinearPrecision,
        finish: Finish,
    ) -> Result<Self> {
        self.packed_product(Packing::Rotate, weight, outputs, precision, finish)
    }

    /// ConvRot INT8 linear for external callers: `weight` holds the
    /// checkpoint's rotated INT8 bytes `[outputs][cols]`, `scales` the
    /// per-output FP32 scales (`[1, outputs]`), `bias` an optional
    /// `[1, outputs]` bias applied in the epilogue. Activations are
    /// Hadamard-rotated (256 groups) and dynamically quantized as they
    /// are packed; `precision` must not be `Fp32`.
    pub fn linear_convrot(
        &self,
        weight: &Buffer,
        scales: &Self,
        bias: Option<&Self>,
        outputs: usize,
        precision: LinearPrecision,
    ) -> Result<Self> {
        if precision == LinearPrecision::Fp32 {
            return Err(Error::new("linear_convrot needs Int8 or Fp16 precision".into()));
        }
        self.rotate_linear_int8(
            weight,
            outputs,
            precision,
            Finish {
                scales: Some(scales),
                bias,
                addend: None,
                lora: None,
                swiglu: false,
            },
        )
    }

    /// DiT MLP with alternating groups of 16 gate and 16 up rows.
    /// Finish SwiGLU in the INT8 matrix kernel before writing activations.
    pub fn linear_convrot_swiglu(&self, weight: &Buffer, scales: &Self) -> Result<Self> {
        self.rotate_linear_int8(
            weight,
            scales.len(),
            LinearPrecision::Int8,
            Finish {
                scales: Some(scales),
                swiglu: true,
                ..Default::default()
            },
        )
    }

    fn add_rms_pack_2048(&self, delta: &Self, gain: &Self, epsilon: f32) -> Result<(Self, PackedRows)> {
        if self.cols != 2048 || self.shape() != delta.shape() || gain.len() != self.cols {
            return Err(Error::new("invalid packed residual normalization shape".into()));
        }
        let device = self.device();
        let stream = Self::empty(device, self.rows, self.cols)?;
        let packed = PackedRows {
            buffer: device.alloc(self.len(), None)?,
            scales: Self::empty(device, self.rows, 1)?,
            rows: self.rows,
            cols: self.cols,
            precision: LinearPrecision::Int8,
        };
        device.run(
            "add_rms_pack_2048",
            &[
                &self.buffer, &delta.buffer, &gain.buffer, &stream.buffer,
                &packed.buffer, &packed.scales.buffer,
            ],
            &[epsilon.to_bits()],
            self.rows,
            true,
        )?;
        Ok((stream, packed))
    }

    /// Residual, RMS and ConvRot packing for an interleaved DiT SwiGLU.
    /// Avoid a full FP32 intermediate between the residual and the product.
    pub fn add_rms_convrot_swiglu(
        &self,
        delta: &Self,
        gain: &Self,
        epsilon: f32,
        weight: &Buffer,
        scales: &Self,
    ) -> Result<(Self, Self)> {
        if self.cols != 2048 {
            let (stream, normed) = self.add_rms(delta, gain, epsilon)?;
            return Ok((stream, normed.linear_convrot_swiglu(weight, scales)?));
        }
        let (stream, packed) = self.add_rms_pack_2048(delta, gain, epsilon)?;
        let act = packed.product(weight, scales.len(), Finish {
            scales: Some(scales),
            swiglu: true,
            ..Default::default()
        })?;
        Ok((stream, act))
    }

    /// Two bias-free INT8 projections of the same input. Pack the rotated
    /// rows once, retaining the exact MPP product and scale application.
    pub fn linear_convrot_pair(
        &self,
        left: (&Buffer, &Self, usize),
        right: (&Buffer, &Self, usize),
    ) -> Result<(Self, Self)> {
        let [a, b] = self.linear_convrot_group([left, right])?;
        Ok((a, b))
    }

    /// Share a single rotation and activation quantization across a group
    /// of bias-free INT8 products (e.g. all three DiT Q/K/V matrices).
    pub fn linear_convrot_group<const N: usize>(
        &self,
        projections: [(&Buffer, &Self, usize); N],
    ) -> Result<[Self; N]> {
        let precision = LinearPrecision::Int8;
        let separate = self.cols > i32::MAX as usize / (127 * 128)
            || self.len() > i32::MAX as usize
            || projections.iter().any(|&(_, _, n)| {
                n.checked_mul(self.cols.max(self.rows))
                    .is_none_or(|v| v > i32::MAX as usize)
            });
        let packed = if separate { None } else { Some(self.pack(Packing::Rotate, precision)?) };
        let mut result = Vec::with_capacity(N);
        for (weight, scales, outputs) in projections {
            result.push(match &packed {
                Some(p) => p.product(weight, outputs, Finish {
                    scales: Some(scales),
                    ..Default::default()
                })?,
                None => self.linear_convrot(weight, scales, None, outputs, precision)?,
            });
        }
        Ok(result.try_into().unwrap_or_else(|_| unreachable!()))
    }

    /// `rotate_linear_int8` of SwiGLU of these rows, an MLP's gate and up halves side by side.
    /// SwiGLU happens as the rows are packed, so the gated rows are never written out.
    pub(crate) fn swiglu_rotate_linear_int8(
        &self,
        weight: &Buffer,
        outputs: usize,
        precision: LinearPrecision,
        finish: Finish,
    ) -> Result<Self> {
        self.packed_product(Packing::GatedRotate, weight, outputs, precision, finish)
    }

    fn packed_product(
        &self,
        packing: Packing,
        weight: &Buffer,
        outputs: usize,
        precision: LinearPrecision,
        finish: Finish,
    ) -> Result<Self> {
        if packing == Packing::GatedRotate && !self.cols.is_multiple_of(2) {
            return Err(Error::new("SwiGLU requires two equal halves".into()));
        }
        let cols = if packing == Packing::GatedRotate {
            self.cols / 2
        } else {
            self.cols
        };
        if !std::sync::Arc::ptr_eq(&self.device().0, &weight.0.device.0)
            || outputs.checked_mul(cols) != Some(weight.0.bytes)
        {
            return Err(Error::new("packed matrix shape or device mismatch".into()));
        }

        size(outputs, cols)?;
        // TensorOps uses signed extents/indices. Bound the INT32 worst-case sum too:
        // quantized input is [-127,127], checkpoint weights can contain -128.
        if precision == LinearPrecision::Fp32
            || self.len() > i32::MAX as usize
            || outputs * cols > i32::MAX as usize
            || self
                .rows
                .checked_mul(outputs)
                .is_none_or(|n| n > i32::MAX as usize)
            || (precision == LinearPrecision::Int8 && cols > i32::MAX as usize / (127 * 128))
        {
            let input = match packing {
                Packing::Plain => self.clone(),
                Packing::Rotate => self.rotate()?,
                Packing::GatedRotate => self.swiglu()?.rotate()?,
            };
            return finish.apply(input.linear_packed(weight, outputs, DType::I8)?);
        }
        if packing != Packing::Plain && !cols.is_multiple_of(256) {
            return Err(Error::new(
                "ConvRot requires a multiple of 256 features".into(),
            ));
        }

        self.pack(packing, precision)?
            .product(weight, outputs, finish)
    }

    /// The product of an input that another rank already rotated and quantized: INT8 values with
    /// one FP32 scale a row, as the exchange carries them. A rank must not quantize these again.
    /// The rounding is not idempotent, so two ranks projecting the same tokens would disagree
    /// about them, and a block's attention would see two different sequences.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn linear_quantized(
        device: &Device,
        input: &Buffer,
        scales: &Self,
        weight: &Buffer,
        rows: usize,
        cols: usize,
        outputs: usize,
        precision: LinearPrecision,
        finish: Finish,
    ) -> Result<Self> {
        let values = size(rows, cols)? / 4;
        if input.0.bytes < values
            || scales.rows != rows
            || scales.cols != 1
            || outputs.checked_mul(cols) != Some(weight.0.bytes)
        {
            return Err(Error::new("quantized input shape mismatch".into()));
        }

        // The packed roads take the INT8 values as they are: a value in [-127, 127] is exact as a
        // half, and the scale is applied to the rows of the result either way.
        if precision != LinearPrecision::Fp32 {
            let packed = if precision == LinearPrecision::Int8 {
                input.clone()
            } else {
                let halves = device.alloc(values * 2, None)?;
                device.run(
                    "int8_to_half",
                    &[input, &halves],
                    &[values as u32, 0],
                    values,
                    false,
                )?;
                halves
            };
            return Self::product_of_packed(
                device, &packed, scales, weight, rows, cols, outputs, precision, finish,
            );
        }

        finish.apply(
            Self::from_quantized(device, input, scales, rows, cols)?.linear_packed(
                weight,
                outputs,
                DType::I8,
            )?,
        )
    }

    /// An input another rank rotated and quantized, back in FP32 and still rotated. Rotated is
    /// what a rotated weight wants: rotating one side alone is a different product, and one that
    /// runs.
    pub(crate) fn from_quantized(
        device: &Device,
        input: &Buffer,
        scales: &Self,
        rows: usize,
        cols: usize,
    ) -> Result<Self> {
        let values = size(rows, cols)? / 4;
        if input.0.bytes < values || scales.rows != rows || scales.cols != 1 {
            return Err(Error::new("quantized input shape mismatch".into()));
        }

        let restored = Self::empty(device, rows, cols)?;
        device.run(
            "dequantize_rows",
            &[input, &scales.buffer, &restored.buffer],
            &[values as u32, cols as u32],
            values,
            false,
        )?;
        Ok(restored)
    }

    /// The product once the input is packed for `precision`: INT8 values where it is INT8 and
    /// halves otherwise, with one scale a row beside them. The scale is applied to the rows of the
    /// result, so either packing answers with the same values.
    #[allow(clippy::too_many_arguments)]
    fn product_of_packed(
        device: &Device,
        packed: &Buffer,
        scales: &Self,
        weight: &Buffer,
        rows: usize,
        cols: usize,
        outputs: usize,
        precision: LinearPrecision,
        finish: Finish,
    ) -> Result<Self> {
        finish.check(rows, outputs)?;
        if finish.swiglu && precision != LinearPrecision::Int8 {
            return Err(Error::new("SwiGLU is the INT8 product's own".into()));
        }
        let finish = if precision == LinearPrecision::MpsFp16 {
            finish.lora_into_addend(outputs)?
        } else {
            finish
        };
        let flags = finish.flags();
        // An absent vector binds the row scales in its place, which the flags then never read.
        let output_scales = finish.scales.map_or(&scales.buffer, |v| &v.buffer);
        let bias = finish.bias.map_or(&scales.buffer, |v| &v.buffer);
        if precision == LinearPrecision::MpsFp16 {
            let out = Self::empty(device, rows, outputs)?;
            let slab_rows = (32 * 1024 * 1024 / 2 / cols).max(1);
            let scratch = device.alloc(slab_rows.min(outputs) * cols * 2, None)?;
            for first in (0..outputs).step_by(slab_rows) {
                let count = slab_rows.min(outputs - first);
                device.run(
                    "int8_to_half",
                    &[weight, &scratch],
                    &[(count * cols) as u32, (first * cols) as u32],
                    count * cols,
                    false,
                )?;
                // SAFETY: FP16 inputs cover M×K and the current N×K slab; output is FP32.
                check(unsafe {
                    mmh3_metal_matmul(
                        device.0.0.as_ptr(),
                        packed.0.pointer.as_ptr(),
                        scratch.0.pointer.as_ptr(),
                        out.buffer.0.pointer.as_ptr(),
                        rows,
                        count,
                        cols,
                        outputs,
                        first,
                        true,
                    )
                })?;
            }

            let addend = finish.addend.as_ref().map_or(&out.buffer, |a| &a.buffer);
            device.run(
                "finish_linear",
                &[&out.buffer, &scales.buffer, output_scales, bias, addend],
                &[out.len() as u32, outputs as u32, flags],
                out.len(),
                false,
            )?;
            return Ok(out);
        }

        // The products on the matrix units add what their output holds, so an addend is theirs.
        let (mid, up, rank) = match &finish.lora {
            Some(lora) => (&lora.mid.buffer, lora.up, lora.mid.cols),
            None => (&scales.buffer, &scales.buffer, 0),
        };
        let out = match finish.addend {
            Some(addend) => addend,
            None if finish.swiglu => Self::empty(device, rows, outputs / 2)?,
            None => Self::empty(device, rows, outputs)?,
        };
        device.run(
            if precision != LinearPrecision::Int8 {
                "mpp_fp16"
            } else if rows >= INT8_GROUP.0
                && outputs >= INT8_GROUP.1
                && cols.is_multiple_of(INT8_PRODUCT_DEPTH)
            {
                "mpp_int8_inside"
            } else {
                "mpp_int8"
            },
            &[
                packed,
                weight,
                &out.buffer,
                &scales.buffer,
                output_scales,
                bias,
                mid,
                up,
            ],
            &[
                rows as u32,
                outputs as u32,
                cols as u32,
                flags,
                rank as u32,
                if precision == LinearPrecision::Int8 {
                    INT8_PRODUCT_BAND
                } else {
                    product_band(rows, outputs, cols)
                },
            ],
            if precision == LinearPrecision::Int8 {
                rows.div_ceil(INT8_PRODUCT_TILE) * outputs.div_ceil(INT8_PRODUCT_TILE)
            } else {
                rows.div_ceil(PRODUCT_TILE.0) * outputs.div_ceil(PRODUCT_TILE.1)
            },
            true,
        )?;
        Ok(out)
    }

    /// `self · weightᵀ` on the matrix units for `outputs` rows of FP16 weights, `self.cols` each,
    /// with the FP32 rows as they are: the two products of a LoRA.
    pub(crate) fn linear_half(&self, weight: &Buffer, outputs: usize) -> Result<Self> {
        if !std::sync::Arc::ptr_eq(&self.device().0, &weight.0.device.0)
            || outputs.checked_mul(self.cols * 2) != Some(weight.0.bytes)
        {
            return Err(Error::new("FP16 weight shape or device mismatch".into()));
        }
        // TensorOps uses signed extents and indices.
        if [self.len(), outputs * self.cols, self.rows * outputs]
            .iter()
            .any(|&n| n > i32::MAX as usize)
        {
            return Err(Error::new("FP16 weight product too large".into()));
        }

        let out = Self::empty(self.device(), self.rows, outputs)?;
        self.device().run(
            "mpp_lora",
            &[&self.buffer, weight, &out.buffer],
            &[self.rows as u32, outputs as u32, self.cols as u32],
            self.rows.div_ceil(64) * outputs.div_ceil(64),
            true,
        )?;
        Ok(out)
    }

    pub fn add(&self, rhs: &Self) -> Result<Self> {
        self.binary(rhs, 0)
    }

    /// `self + delta × scale`, `scale` a row of `self.cols` values, in one pass.
    pub fn add_scaled(&self, delta: &Self, scale: &Self) -> Result<Self> {
        if delta.shape() != self.shape() || scale.len() != self.cols {
            return Err(Error::new("incompatible elementwise shapes".into()));
        }

        let out = Self::empty(self.device(), self.rows, self.cols)?;
        self.device().run(
            "add_scaled",
            &[&self.buffer, &delta.buffer, &scale.buffer, &out.buffer],
            &[self.len() as u32, self.cols as u32],
            self.len(),
            false,
        )?;
        Ok(out)
    }

    pub fn mul(&self, rhs: &Self) -> Result<Self> {
        self.binary(rhs, 1)
    }

    fn binary(&self, rhs: &Self, operation: u32) -> Result<Self> {
        if rhs.cols != self.cols || !(rhs.rows == 1 || rhs.rows == self.rows) {
            return Err(Error::new("incompatible elementwise shapes".into()));
        }

        let out = Self::empty(self.device(), self.rows, self.cols)?;
        self.device().run(
            "binary_op",
            &[&self.buffer, &rhs.buffer, &out.buffer],
            &[self.len() as u32, rhs.len() as u32, operation],
            self.len(),
            false,
        )?;
        Ok(out)
    }

    pub fn unary(&self, operation: u32, scale: f32) -> Result<Self> {
        let out = Self::empty(self.device(), self.rows, self.cols)?;
        self.device().run(
            "unary_op",
            &[&self.buffer, &out.buffer],
            &[self.len() as u32, operation, scale.to_bits()],
            self.len(),
            false,
        )?;
        Ok(out)
    }

    /// `1 / (1 + exp(-x))` elementwise (unary op 5).
    pub fn sigmoid(&self) -> Result<Self> {
        self.unary(5, 1.0)
    }

    /// Rows selected by `indices` (zero-copy gather over uint4 lanes).
    pub fn gather_rows(&self, indices: &[u32]) -> Result<Self> {
        if self.cols % 4 != 0 {
            return Err(Error::new("gather_rows needs a multiple-of-4 width".into()));
        }
        let mut bytes = Vec::with_capacity(indices.len() * 4);
        for &i in indices {
            bytes.extend_from_slice(&i.to_le_bytes());
        }
        let index_buffer = self.device().buffer_from_bytes(&bytes)?;
        let out = Self::empty(self.device(), indices.len(), self.cols)?;
        let vectors = (self.cols / 4) as u32;
        self.device().run(
            "gather_indexed_rows",
            &[&self.buffer, &index_buffer, &out.buffer],
            &[indices.len() as u32, vectors],
            indices.len() * vectors as usize,
            false,
        )?;
        Ok(out)
    }

    /// HF softplus (threshold 20) elementwise (unary op 6).
    pub fn softplus(&self) -> Result<Self> {
        self.unary(6, 1.0)
    }

    /// One depthwise causal conv step (kernel 4, dilation 1, single token):
    /// `self` is `[1, channels]`, `state` is `[channels, 3]` (mutated in
    /// place: last 3 inputs, oldest first), `weight` is `[channels, 4]`.
    /// Returns the silu-activated conv output `[1, channels]`.
    pub fn conv1d_step(&self, state: &Self, weight: &Self) -> Result<Self> {
        if self.rows != 1 || state.cols != 3 || weight.cols != 4
            || state.rows != self.cols || weight.rows != self.cols
        {
            return Err(Error::new("conv1d_step shape mismatch".into()));
        }
        let out = Self::empty(self.device(), 1, self.cols)?;
        self.device().run(
            "conv1d_step",
            &[&self.buffer, &state.buffer, &weight.buffer, &out.buffer],
            &[self.cols as u32],
            self.cols,
            false,
        )?;
        Ok(out)
    }

    /// Conv2d over a channel-plane activation `self` `[cin*h, w]`
    /// (flat [C][H][W]), weight `[cout][kh][kw][cin]` flattened to
    /// `[cout, kh*kw*cin]`, bias `[cout]`. Zero padding.
    #[allow(clippy::too_many_arguments)]
    pub fn conv2d(
        &self,
        weight: &Self,
        bias: &Self,
        cin: usize,
        h: usize,
        w: usize,
        cout: usize,
        kh: usize,
        kw: usize,
        pad_h: usize,
        pad_w: usize,
    ) -> Result<Self> {
        if self.rows != cin * h
            || self.cols != w
            || weight.len() != cout * kh * kw * cin
            || bias.len() != cout
            || kh > h + 2 * pad_h
            || kw > w + 2 * pad_w
        {
            return Err(Error::new("conv2d shape mismatch".into()));
        }
        let out_h = h + 2 * pad_h + 1 - kh;
        let out_w = w + 2 * pad_w + 1 - kw;
        let out = Self::empty(self.device(), cout * out_h, out_w)?;
        self.device().run(
            "spec_conv2d",
            &[&self.buffer, &weight.buffer, &bias.buffer, &out.buffer],
            &[
                out.len() as u32, cin as u32, h as u32, w as u32, cout as u32,
                out_h as u32, out_w as u32, kh as u32, kw as u32, pad_h as u32, pad_w as u32,
            ],
            out.len(),
            false,
        )?;
        Ok(out)
    }

    /// Conv2d via im2col + MPS linear (same layouts as [`Self::conv2d`]):
    /// the column matrix is built in 64 MiB row slices, multiplied by
    /// the `[cout, kh*kw*cin]` weight, biased, and transposed back to
    /// channel-plane layout. Faster than the gather kernel when
    /// `kh*kw` and the channel count are both large.
    #[allow(clippy::too_many_arguments)]
    pub fn conv2d_im2col(
        &self,
        weight: &Self,
        bias: &Self,
        cin: usize,
        h: usize,
        w: usize,
        cout: usize,
        kh: usize,
        kw: usize,
        pad_h: usize,
        pad_w: usize,
    ) -> Result<Self> {
        if self.rows != cin * h
            || self.cols != w
            || weight.len() != cout * kh * kw * cin
            || bias.len() != cout
            || kh > h + 2 * pad_h
            || kw > w + 2 * pad_w
        {
            return Err(Error::new("conv2d_im2col shape mismatch".into()));
        }
        let out_h = h + 2 * pad_h + 1 - kh;
        let out_w = w + 2 * pad_w + 1 - kw;
        let pixels = out_h * out_w;
        let tapcin = kh * kw * cin;
        let slice_pixels = ((64 * 1024 * 1024 / 4) / tapcin.max(1)).max(1).min(pixels);
        let mut parts: Vec<Self> = Vec::new();
        let sync_point = if std::env::var("ACE_NO_SYNC_SLICE").is_ok() {
            "none".to_owned()
        } else {
            "add".to_owned()
        };
        let mut row0 = 0usize;
        while row0 < pixels {
            let n = slice_pixels.min(pixels - row0);
            let cols = Self::empty(self.device(), n, tapcin)?;
            self.device().run(
                "spec_columns2d",
                &[&self.buffer, &cols.buffer],
                &[
                    n as u32, cin as u32, h as u32, w as u32,
                    out_h as u32, out_w as u32, kh as u32, kw as u32,
                    pad_h as u32, pad_w as u32, row0 as u32,
                ],
                n,
                false,
            )?;
            let y = cols.linear(weight)?;
            let y = y.add(bias)?;
            // Synchronize per slice: without it, large in-network
            // im2col chains corrupt outputs (cos vs CPU reference
            // drops to ~0.97 at 128-frame chunks; any per-slice
            // drain point fixes it, stride>=4 does not). Root cause
            // unidentified despite testing recycle-path variants
            // (direct-reusable removal, drain-all flush, alloc-flush
            // removal) and hold-cols buffering, none of which fixed
            // it; isolated im2col calls are correct even unsynced.
            // Keep the drain (measured cost is small vs MPS GEMM).
            if sync_point == "add" {
                self.device().synchronize()?;
            }
            parts.push(y);
            row0 += n;
        }
        let both = if parts.len() == 1 {
            parts.pop().unwrap()
        } else {
            Self::concat(&parts, false)?
        };
        let t = both.transpose()?;
        t.reshape(cout * out_h, out_w)
    }

    /// Tiled direct Conv2d (same layouts as [`Self::conv2d`]): 16x16
    /// output tiles x 8 output channels per threadgroup, input tiles
    /// staged in threadgroup memory. No im2col materialization and
    /// no per-slice host synchronization.
    #[allow(clippy::too_many_arguments)]
    pub fn conv2d_tiled(
        &self,
        weight: &Self,
        bias: &Self,
        cin: usize,
        h: usize,
        w: usize,
        cout: usize,
        kh: usize,
        kw: usize,
        pad_h: usize,
        pad_w: usize,
    ) -> Result<Self> {
        if self.rows != cin * h
            || self.cols != w
            || weight.len() != cout * kh * kw * cin
            || bias.len() != cout
            || kh > h + 2 * pad_h
            || kw > w + 2 * pad_w
            || kh > 7
            || kw > 7
        {
            return Err(Error::new("conv2d_tiled shape mismatch".into()));
        }
        let out_h = h + 2 * pad_h + 1 - kh;
        let out_w = w + 2 * pad_w + 1 - kw;
        let pixels = out_h * out_w;
        let out = Self::empty(self.device(), cout * out_h, out_w)?;
        let ntb = out_h.div_ceil(16) * out_w.div_ceil(16);
        let groups = ntb * cout.div_ceil(8);
        self.device().run(
            "spec_conv2d_tiled",
            &[&self.buffer, &weight.buffer, &bias.buffer, &out.buffer],
            &[
                cout as u32, pixels as u32, cin as u32, h as u32, w as u32,
                out_h as u32, out_w as u32, kh as u32, kw as u32,
                pad_h as u32, pad_w as u32, ntb as u32,
            ],
            groups,
            true,
        )?;
        Ok(out)
    }

    /// Transposed Conv2d (gather form) over a channel-plane activation
    /// `[cin*h, w]`; weight `[cout][kh][kw][cin]` flattened. Output
    /// size `(h-1)*sh + kh - 2*pad_h` by `(w-1)*sw + kw - 2*pad_w`.
    #[allow(clippy::too_many_arguments)]
    pub fn conv_transpose2d(
        &self,
        weight: &Self,
        bias: &Self,
        cin: usize,
        h: usize,
        w: usize,
        cout: usize,
        kh: usize,
        kw: usize,
        stride_h: usize,
        stride_w: usize,
        pad_h: usize,
        pad_w: usize,
    ) -> Result<Self> {
        if self.rows != cin * h
            || self.cols != w
            || weight.len() != cout * kh * kw * cin
            || bias.len() != cout
            || h == 0
            || w == 0
        {
            return Err(Error::new("conv_transpose2d shape mismatch".into()));
        }
        let out_h = (h - 1) * stride_h + kh;
        let out_w = (w - 1) * stride_w + kw;
        if out_h <= 2 * pad_h || out_w <= 2 * pad_w {
            return Err(Error::new("conv_transpose2d output size".into()));
        }
        let out_h = out_h - 2 * pad_h;
        let out_w = out_w - 2 * pad_w;
        let out = Self::empty(self.device(), cout * out_h, out_w)?;
        self.device().run(
            "spec_conv_transpose2d",
            &[&self.buffer, &weight.buffer, &bias.buffer, &out.buffer],
            &[
                out.len() as u32, cin as u32, h as u32, w as u32, cout as u32,
                out_h as u32, out_w as u32, kh as u32, kw as u32, pad_h as u32, pad_w as u32,
                stride_h as u32, stride_w as u32,
            ],
            out.len(),
            false,
        )?;
        Ok(out)
    }

    /// SnakeBeta `v + sin^2(alpha*v) * inv_beta`, elementwise.
    /// `axis == 0`: parameters indexed by column (per frequency bin);
    /// `axis == 1`: by row (per channel). Parameters are used as
    /// stored (already folded; no exp applied).
    pub fn snake_beta(&self, alpha: &Self, inv_beta: &Self, axis: u32) -> Result<Self> {
        let want = match axis {
            0 => self.cols,
            1 => self.rows,
            _ => return Err(Error::new("snake_beta axis must be 0 or 1".into())),
        };
        if alpha.len() != want || inv_beta.len() != want {
            return Err(Error::new("snake_beta parameter shape mismatch".into()));
        }
        let out = Self::empty(self.device(), self.rows, self.cols)?;
        self.device().run(
            "spec_snake_beta",
            &[&self.buffer, &alpha.buffer, &inv_beta.buffer, &out.buffer],
            &[self.len() as u32, self.rows as u32, self.cols as u32, axis],
            self.len(),
            false,
        )?;
        Ok(out)
    }

    /// Nearest-neighbour upsample of a channel-plane activation
    /// `[cin*h, w]` by integer factors.
    pub fn upsample_nearest(&self, cin: usize, h: usize, w: usize, sy: usize, sx: usize) -> Result<Self> {
        if self.rows != cin * h || self.cols != w {
            return Err(Error::new("upsample_nearest shape mismatch".into()));
        }
        let out_h = h * sy;
        let out_w = w * sx;
        let out = Self::empty(self.device(), cin * out_h, out_w)?;
        self.device().run(
            "spec_upsample_nearest",
            &[&self.buffer, &out.buffer],
            &[
                out.len() as u32, cin as u32, h as u32, w as u32,
                sy as u32, sx as u32, out_h as u32, out_w as u32,
            ],
            out.len(),
            false,
        )?;
        Ok(out)
    }

    /// Zero-insert upsample of a channel-plane activation
    /// `[cin*h, w]` by integer factors (zeros between source samples).
    pub fn upsample_zeros(&self, cin: usize, h: usize, w: usize, sy: usize, sx: usize) -> Result<Self> {
        if self.rows != cin * h || self.cols != w {
            return Err(Error::new("upsample_zeros shape mismatch".into()));
        }
        let out_h = (h - 1) * sy + 1;
        let out_w = (w - 1) * sx + 1;
        let out = Self::empty(self.device(), cin * out_h, out_w)?;
        self.device().run(
            "spec_upsample_zeros",
            &[&self.buffer, &out.buffer],
            &[
                out.len() as u32, cin as u32, h as u32, w as u32,
                sy as u32, sx as u32, out_h as u32, out_w as u32,
            ],
            out.len(),
            false,
        )?;
        Ok(out)
    }

    /// Transposed Conv2d as a regular conv on the zero-upsampled
    /// input: `weight` is the caller-flipped kernel
    /// `[cout][kh-1-dy][kw-1-dx][cin]` (layout `[cout, kh*kw*cin]`).
    /// Output size `(h-1)*sh + kh - 2*pad_h` by `(w-1)*sw + kw - 2*pad_w`,
    /// matching [`Self::conv_transpose2d`].
    #[allow(clippy::too_many_arguments)]
    pub fn conv_transpose2d_im2col(
        &self,
        weight: &Self,
        bias: &Self,
        cin: usize,
        h: usize,
        w: usize,
        cout: usize,
        kh: usize,
        kw: usize,
        stride_h: usize,
        stride_w: usize,
        pad_h: usize,
        pad_w: usize,
    ) -> Result<Self> {
        if h == 0 || w == 0 || kh <= pad_h || kw <= pad_w {
            return Err(Error::new("conv_transpose2d_im2col geometry".into()));
        }
        let up = self.upsample_zeros(cin, h, w, stride_h, stride_w)?;
        let h_up = (h - 1) * stride_h + 1;
        let w_up = (w - 1) * stride_w + 1;
        up.conv2d_im2col(
            weight,
            bias,
            cin,
            h_up,
            w_up,
            cout,
            kh,
            kw,
            kh - 1 - pad_h,
            kw - 1 - pad_w,
        )
    }

    /// Decode one token or verify two consecutive tokens. The first state goes to
    /// `s_out, conv_out`. With two rows the second state replaces `s, conv` in
    /// place, leaving the anchor available for rollback. Use distinct state buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_step_fused(
        &self,
        a: &Self,
        b: &Self,
        z: &Self,
        conv_w: &Self,
        dt_bias: &Self,
        neg_exp_a: &Self,
        norm_w: &Self,
        s: &Self,
        conv: &Self,
        s_out: &Self,
        conv_out: &Self,
        vh: usize,
        dk: usize,
        dv: usize,
        kh: usize,
        channels: usize,
    ) -> Result<Self> {
        let n = self.rows;
        if !matches!(n, 1 | 2)
            || dk != 128
            || dv != 128
            || self.cols != channels
            || (n == 2 && (std::sync::Arc::ptr_eq(&s.buffer.0, &s_out.buffer.0)
                || std::sync::Arc::ptr_eq(&conv.buffer.0, &conv_out.buffer.0)))
            || s.len() != vh * dk * dv
            || vh != kh
            || vh != channels / 384
            || channels % 384 != 0
            || s_out.len() != s.len()
            || conv_out.len() != conv.len()
            || dt_bias.len() != vh
            || neg_exp_a.len() != vh
            || norm_w.len() != dv
            || conv.len() != channels * 3
            || a.len() != n * vh
            || b.len() != n * vh
            || z.len() != n * vh * dv
            || conv_w.len() != channels * 4
        {
            return Err(Error::new("gdn_step_fused shape mismatch".into()));
        }
        let gated = Self::empty(self.device(), n, vh * dv)?;
        self.device().run(
            "spec_gdn_step_fused",
            &[
                &self.buffer,
                &a.buffer,
                &b.buffer,
                &z.buffer,
                &conv_w.buffer,
                &dt_bias.buffer,
                &neg_exp_a.buffer,
                &norm_w.buffer,
                &s.buffer,
                &conv.buffer,
                &gated.buffer,
                &s_out.buffer,
                &conv_out.buffer,
            ],
            &[
                vh as u32,
                dk as u32,
                dv as u32,
                kh as u32,
                channels as u32,
                n as u32,
            ],
            vh,
            true,
        )?;
        Ok(gated)
    }

    /// Stateful FP32 LM prefill scan. Each row of `self` is a token's QKV.
    /// Reads the previous recurrent and convolution states, writes their
    /// final values to the alternate buffers and returns [tokens, vh*dv].
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_prefill(
        &self,
        a: &Self,
        b: &Self,
        z: &Self,
        conv_w: &Self,
        dt_bias: &Self,
        neg_exp_a: &Self,
        norm_w: &Self,
        s: &Self,
        conv: &Self,
        s_out: &Self,
        conv_out: &Self,
        vh: usize,
        dk: usize,
        dv: usize,
        kh: usize,
        channels: usize,
    ) -> Result<Self> {
        if dk != 128 || dv != 128 || self.cols != channels
            || vh != kh || vh != channels / 384 || channels % 384 != 0
            || s.len() != vh * dk * dv || s_out.len() != s.len()
            || conv.len() != channels * 3 || conv_out.len() != conv.len()
            || a.len() != self.rows * vh || b.len() != a.len()
            || z.len() != self.rows * vh * dv || conv_w.len() != channels * 4
            || dt_bias.len() != vh || neg_exp_a.len() != vh || norm_w.len() != dv
        {
            return Err(Error::new("gdn_prefill shape mismatch".into()));
        }
        let gated = Self::empty(self.device(), self.rows, vh * dv)?;
        self.device().run(
            "spec_gdn_prefill",
            &[
                &self.buffer, &a.buffer, &b.buffer, &z.buffer,
                &conv_w.buffer, &dt_bias.buffer, &neg_exp_a.buffer, &norm_w.buffer,
                &s.buffer, &conv.buffer, &gated.buffer, &s_out.buffer, &conv_out.buffer,
            ],
            &[vh as u32, dk as u32, dv as u32, kh as u32, channels as u32, self.rows as u32],
            vh,
            true,
        )?;
        Ok(gated)
    }

    /// Sequence GDN scan. Long windows on Apple silicon
    /// run convolution and normalization outside the recurrent loop. `self` is qkv_all [len, channels]; a/b are [len, vh],
    /// z is [len, vh*dv]. Returns (gated [len, vh*dv], post-conv q
    /// [len, kh*dk]). Requires dk=dv=128.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_scan_fused(
        &self,
        a: &Self,
        b: &Self,
        z: &Self,
        conv_w: &Self,
        dt_bias: &Self,
        neg_exp_a: &Self,
        norm_w: &Self,
        vh: usize,
        dk: usize,
        dv: usize,
        kh: usize,
        len: usize,
        reverse: bool,
    ) -> Result<(Self, Self)> {
        let (gated, queries) = self.gdn_scan_suffix(
            a, b, z, conv_w, dt_bias, neg_exp_a, norm_w, vh, dk, dv, kh, len, reverse, 0,
        )?;
        Ok((gated, queries.ok_or_else(|| Error::new("empty GDN scan".into()))?))
    }

    /// Scan the entire sequence, emitting only the unnormalized query rows
    /// used by a refiner. A start equal to len omits the query buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_scan_suffix(
        &self,
        a: &Self,
        b: &Self,
        z: &Self,
        conv_w: &Self,
        dt_bias: &Self,
        neg_exp_a: &Self,
        norm_w: &Self,
        vh: usize,
        dk: usize,
        dv: usize,
        kh: usize,
        len: usize,
        reverse: bool,
        query_start: usize,
    ) -> Result<(Self, Option<Self>)> {
        self.gdn_scan_impl(
            a,
            b,
            z,
            conv_w,
            dt_bias,
            neg_exp_a,
            norm_w,
            vh,
            dk,
            dv,
            kh,
            len,
            reverse,
            query_start,
            len >= 64 && cfg!(target_arch = "aarch64"),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn gdn_scan_impl(
        &self,
        a: &Self,
        b: &Self,
        z: &Self,
        conv_w: &Self,
        dt_bias: &Self,
        neg_exp_a: &Self,
        norm_w: &Self,
        vh: usize,
        dk: usize,
        dv: usize,
        kh: usize,
        len: usize,
        reverse: bool,
        query_start: usize,
        parallel: bool,
    ) -> Result<(Self, Option<Self>)> {
        let channels = self.cols;
        if query_start > len
            || dk != 128
            || dv != 128
            || self.rows != len
            || channels != kh * dk * 3
            || vh != kh
            || conv_w.len() != 4 * channels
            || dt_bias.len() != vh
            || neg_exp_a.len() != vh
            || norm_w.len() != dv
            || z.shape() != [len, vh * dv]
            || a.shape() != [len, vh]
            || b.shape() != [len, vh]
        {
            return Err(Error::new("gdn_scan_fused shape mismatch".into()));
        }
        let gated = Self::empty(self.device(), len, vh * dv)?;
        let q_out = (query_start < len)
            .then(|| Self::empty(self.device(), len - query_start, kh * dk))
            .transpose()?;
        // Bind an existing output when the kernel skips every query store.
        let queries = q_out.as_ref().map_or(&gated.buffer, |q| &q.buffer);
        let params = [vh as u32, len as u32, reverse as u32, dk as u32, query_start as u32];
        if parallel {
            let mixed = Self::empty(self.device(), len, channels)?;
            let constants = Self::empty(self.device(), len * vh, 2)?;
            let values = Self::empty(self.device(), len, vh * dv)?;
            self.device().run(
                "spec_scan_conv",
                &[&self.buffer, &conv_w.buffer, &mixed.buffer, queries],
                &params,
                self.len(),
                false,
            )?;
            self.device().run(
                "spec_scan_params",
                &[
                    &mixed.buffer,
                    &a.buffer,
                    &b.buffer,
                    &dt_bias.buffer,
                    &neg_exp_a.buffer,
                    &constants.buffer,
                ],
                &params,
                len * vh,
                false,
            )?;
            self.device().run(
                "spec_scan_recur",
                &[&mixed.buffer, &constants.buffer, &values.buffer],
                &params,
                vh * 8,
                true,
            )?;
            self.device().run(
                "spec_scan_gate",
                &[&values.buffer, &z.buffer, &norm_w.buffer, &gated.buffer],
                &params,
                len * vh,
                false,
            )?;
            return Ok((gated, q_out));
        }
        self.device().run(
            "spec_gdn_scan_fused",
            &[
                &self.buffer, &a.buffer, &b.buffer, &z.buffer,
                &conv_w.buffer, &dt_bias.buffer, &neg_exp_a.buffer,
                &norm_w.buffer, &gated.buffer, queries,
            ],
            &[
                vh as u32, dk as u32, dv as u32, kh as u32,
                channels as u32, len as u32, reverse as u32, query_start as u32,
            ],
            vh,
            true,
        )?;
        Ok((gated, q_out))
    }

    /// Bottleneck split `[8*c8, t]` -> `[c8*t, 8]`:
    /// `out[c][t][f] = in[c*8 + f][t]`.
    pub fn split_freq(&self, c8: usize, t: usize) -> Result<Self> {
        if self.rows != 8 * c8 || self.cols != t {
            return Err(Error::new("split_freq shape mismatch".into()));
        }
        let out = Self::empty(self.device(), c8 * t, 8)?;
        self.device().run(
            "spec_split_freq",
            &[&self.buffer, &out.buffer],
            &[out.len() as u32, c8 as u32, t as u32],
            out.len(),
            false,
        )?;
        Ok(out)
    }

    /// ACE loop injection for each state/write pair, sharing a decay vector. Returns
    /// `state*decay - coeff*write + write` with
    /// `coeff = (retained·write)/(write·write+eps)` when `ortho`.
    pub fn loop_inject(&self, decay: &Self, write: &Self, eps: f32, ortho: bool) -> Result<Self> {
        if decay.len() != self.cols || write.shape() != self.shape() {
            return Err(Error::new("loop_inject shape mismatch".into()));
        }
        let out = Self::empty(self.device(), self.rows, self.cols)?;
        self.device().run(
            "spec_loop_inject",
            &[&self.buffer, &decay.buffer, &write.buffer, &out.buffer],
            &[self.cols as u32, eps.to_bits(), ortho as u32],
            self.rows,
            true,
        )?;
        Ok(out)
    }

    /// Expand post-conv `[q | k | v]` (single token row) to per-value-head
    /// q/k/v with head repeat + l2norm (q pre-scaled by 1/sqrt(head_k)).
    /// Returns `(q, k, v)` shaped `[value_heads, head_k]`, `[value_heads,
    /// head_k]`, `[value_heads, head_v]`.
    pub fn expand_qkv(
        &self,
        key_heads: usize,
        value_heads: usize,
        head_k: usize,
        head_v: usize,
    ) -> Result<(Self, Self, Self)> {
        let expected = key_heads * head_k * 2 + value_heads * head_v;
        if self.rows != 1 || self.cols != expected {
            return Err(Error::new("expand_qkv input shape mismatch".into()));
        }
        let dev = self.device();
        let q = Self::empty(dev, value_heads, head_k)?;
        let k = Self::empty(dev, value_heads, head_k)?;
        let v = Self::empty(dev, value_heads, head_v)?;
        self.device().run(
            "expand_qkv",
            &[&self.buffer, &q.buffer, &k.buffer, &v.buffer],
            &[
                key_heads as u32,
                value_heads as u32,
                head_k as u32,
                head_v as u32,
            ],
            3 * value_heads,
            false,
        )?;
        Ok((q, k, v))
    }

    /// One recurrent GatedDeltaNet step: `self` is the state
    /// `[value_heads * dk * dv]` (mutated in place); `q`/`k` are
    /// `[value_heads, dk]` (normalized), `v` is `[value_heads, dv]`,
    /// `g`/`beta` are `[1, value_heads]`. Returns `[value_heads, dv]`.
    pub fn delta_step(
        &self,
        q: &Self,
        k: &Self,
        v: &Self,
        g: &Self,
        beta: &Self,
        heads: usize,
        dk: usize,
        dv: usize,
    ) -> Result<Self> {
        if dv > 256
            || self.len() != heads * dk * dv
            || q.shape() != [heads, dk]
            || k.shape() != [heads, dk]
            || v.shape() != [heads, dv]
            || g.len() != heads
            || beta.len() != heads
        {
            return Err(Error::new("delta_step shape mismatch".into()));
        }
        let out = Self::empty(self.device(), heads, dv)?;
        self.device().run(
            "delta_step",
            &[&self.buffer, &q.buffer, &k.buffer, &v.buffer, &g.buffer, &beta.buffer, &out.buffer],
            &[heads as u32, dk as u32, dv as u32],
            heads,
            true,
        )?;
        Ok(out)
    }

    /// Mean over the HC stream axis: `self` is `[tokens, hc * hidden]`,
    /// result is `[tokens, hidden]`.
    pub fn hc_mean(&self, hc: usize) -> Result<Self> {
        if hc == 0 || self.cols % hc != 0 {
            return Err(Error::new("hc_mean needs a width divisible by hc".into()));
        }
        let hidden = self.cols / hc;
        let out = Self::empty(self.device(), self.rows, hidden)?;
        self.device().run(
            "hc_mean",
            &[&self.buffer, &out.buffer],
            &[self.rows as u32, hidden as u32, hc as u32],
            self.rows * hidden,
            false,
        )?;
        Ok(out)
    }

    /// In-place `self[t, s, j] += out[t, j] * inject[t, s]` where `self` is
    /// `[tokens, hc * hidden]`, `out` is `[tokens, hidden]`, `inject` is
    /// `[tokens, hc]`.
    pub fn hc_combine_into(&self, out: &Self, inject: &Self, hc: usize) -> Result<()> {
        if hc == 0 || self.cols % hc != 0 || out.cols * hc != self.cols
            || inject.cols != hc || out.rows != self.rows || inject.rows != self.rows
        {
            return Err(Error::new("hc_combine_into shape mismatch".into()));
        }
        let hidden = out.cols;
        self.device().run(
            "hc_combine",
            &[&self.buffer, &out.buffer, &inject.buffer],
            &[self.rows as u32, hidden as u32, hc as u32],
            self.len(),
            false,
        )?;
        Ok(())
    }

    /// `apply * sigmoid(dot(self, w))` per row, computed on device in one
    /// threadgroup-per-row reduction. All three inputs share one shape.
    /// Saves a host roundtrip when only the scalar gate would cross.
    pub fn sigmoid_dot_scale_apply(&self, w: &Self, apply: &Self) -> Result<Self> {
        if w.shape() != self.shape() || apply.shape() != self.shape() {
            return Err(Error::new("sigmoid_dot_scale_apply shape mismatch".into()));
        }
        let dev = self.device();
        if !std::sync::Arc::ptr_eq(&dev.0, &w.device().0) || !std::sync::Arc::ptr_eq(&dev.0, &apply.device().0) {
            return Err(Error::new("sigmoid_dot_scale_apply devices differ".into()));
        }
        let out = Self::empty(dev, self.rows, self.cols)?;
        dev.run(
            "sigmoid_dot_scale",
            &[&self.buffer, &w.buffer, &apply.buffer, &out.buffer],
            &[self.cols as u32, self.rows as u32],
            self.rows,
            true,
        )?;
        Ok(out)
    }

    /// GELU, with the tanh approximation or the exact error function.
    pub fn gelu(&self, tanh_approximation: bool) -> Result<Self> {
        self.unary(if tanh_approximation { 3 } else { 4 }, 1.0)
    }

    pub fn slice(&self, row: usize, rows: usize, col: usize, cols: usize) -> Result<Self> {
        if row.checked_add(rows).is_none_or(|end| end > self.rows)
            || col.checked_add(cols).is_none_or(|end| end > self.cols)
        {
            return Err(Error::new("slice is outside the array".into()));
        }

        let out = Self::empty(self.device(), rows, cols)?;
        self.device().run(
            "slice_rows",
            &[&self.buffer, &out.buffer],
            &[
                out.len() as u32,
                self.cols as u32,
                cols as u32,
                row as u32,
                col as u32,
            ],
            out.len(),
            false,
        )?;
        Ok(out)
    }

    /// Shorten a live history without copying its prefix or giving up spare capacity.
    pub fn truncate_rows(&mut self, rows: usize) -> Result<()> {
        if rows == 0 || rows > self.rows {
            return Err(Error::new("invalid row truncation".into()));
        }
        self.rows = rows;
        Ok(())
    }

    /// Append to the live KV history, preserving any cloned snapshots. Logical
    /// length is independent of spare capacity, including for readback.
    pub fn append_rows(&mut self, tail: &Self) -> Result<()> {
        if self.cols != tail.cols || !std::sync::Arc::ptr_eq(&self.device().0, &tail.device().0) {
            return Err(Error::new("incompatible row append".into()));
        }
        let rows = self
            .rows
            .checked_add(tail.rows)
            .ok_or_else(|| Error::new("row overflow".into()))?;
        let bytes = size(rows, self.cols)?;
        let copy = |src: &Self, dst: &Buffer, start: usize| {
            src.device().run(
                "copy_rows",
                &[&src.buffer, dst],
                &[
                    src.len() as u32,
                    src.cols as u32,
                    src.cols as u32,
                    start as u32,
                    0,
                ],
                src.len(),
                false,
            )
        };
        // Native commands retain their Metal resources. Rust clones here are
        // logical owners (snapshots, speculative branches or reshaped views).
        if bytes > self.buffer.0.bytes || std::sync::Arc::strong_count(&self.buffer.0) != 1 {
            let capacity = rows
                .next_power_of_two()
                .min(rows + 512)
                .min(u32::MAX as usize / self.cols);
            let fresh = Self::empty(self.device(), capacity, self.cols)?;
            copy(self, &fresh.buffer, 0)?;
            self.buffer = fresh.buffer;
        }
        copy(tail, &self.buffer, self.rows)?;
        self.rows = rows;
        Ok(())
    }

    pub fn concat(parts: &[Self], columns: bool) -> Result<Self> {
        let first = parts
            .first()
            .ok_or_else(|| Error::new("cannot concatenate no arrays".into()))?;
        let (rows, cols) = if columns {
            if parts.iter().any(|p| p.rows != first.rows) {
                return Err(Error::new("concat row mismatch".into()));
            }

            (first.rows, parts.iter().map(|p| p.cols).sum())
        } else {
            if parts.iter().any(|p| p.cols != first.cols) {
                return Err(Error::new("concat column mismatch".into()));
            }

            (parts.iter().map(|p| p.rows).sum(), first.cols)
        };

        let out = Self::empty(first.device(), rows, cols)?;
        let mut offset = 0;
        for p in parts {
            first.device().run(
                "copy_rows",
                &[&p.buffer, &out.buffer],
                &[
                    p.len() as u32,
                    p.cols as u32,
                    cols as u32,
                    if columns { 0 } else { offset },
                    if columns { offset } else { 0 },
                ],
                p.len(),
                false,
            )?;
            offset += if columns {
                p.cols as u32
            } else {
                p.rows as u32
            };
        }

        Ok(out)
    }

    /// Pack [text and vocal prefix, timestep, input + music] in one pass.
    pub fn dit_pack(&self, prefix: &Self, time: &Self, music: &Self) -> Result<Self> {
        if prefix.cols != self.cols || time.shape() != [1, self.cols] || music.shape() != self.shape() {
            return Err(Error::new("dit_pack shape mismatch".into()));
        }
        let out = Self::empty(self.device(), prefix.rows + 1 + self.rows, self.cols)?;
        self.device().run(
            "dit_pack",
            &[&prefix.buffer, &time.buffer, &self.buffer, &music.buffer, &out.buffer],
            &[prefix.len() as u32, (prefix.len() + self.cols) as u32, out.len() as u32],
            out.len(),
            false,
        )?;
        Ok(out)
    }

    /// ACE attention with 256-channel heads and quarter-width RoPE.
    /// Returns rotated Q/K and the sigmoid of the query gate.
    pub fn decode_qk_256(
        &self,
        key: &Self,
        q_gain: &Self,
        k_gain: &Self,
        angles: &Self,
    ) -> Result<(Self, Self, Self)> {
        if key.rows != self.rows
            || !self.cols.is_multiple_of(512)
            || !key.cols.is_multiple_of(256)
            || q_gain.len() != 256
            || k_gain.len() != 256
            || angles.shape() != [self.rows, 32]
        {
            return Err(Error::new("invalid ACE QK decode shape".into()));
        }
        let heads = self.cols / 512;
        let kv = key.cols / 256;
        let q = Self::empty(self.device(), self.rows, self.cols / 2)?;
        let k = Self::empty(self.device(), self.rows, key.cols)?;
        let gate = Self::empty(self.device(), q.rows, q.cols)?;
        self.device().run(
            "ace_decode_qk",
            &[
                &self.buffer, &key.buffer, &q_gain.buffer, &k_gain.buffer,
                &angles.buffer, &q.buffer, &k.buffer, &gate.buffer,
            ],
            &[heads as u32, kv as u32],
            self.rows * (heads + kv),
            true,
        )?;
        Ok((q, k, gate))
    }

    /// Split per-head `[q | gate]` rows: `self` is `[tokens, heads * 2 * dim]`,
    /// returns `(q, gate)` each `[tokens, heads * dim]`.
    pub fn deinterleave_qg(&self, heads: usize, dim: usize) -> Result<(Self, Self)> {
        if heads == 0 || self.cols != heads * 2 * dim {
            return Err(Error::new("deinterleave_qg shape mismatch".into()));
        }
        let q = Self::empty(self.device(), self.rows, heads * dim)?;
        let g = Self::empty(self.device(), self.rows, heads * dim)?;
        self.device().run(
            "deinterleave_qg",
            &[&self.buffer, &q.buffer, &g.buffer],
            &[self.rows as u32, heads as u32, dim as u32],
            self.rows * heads * dim,
            false,
        )?;
        Ok((q, g))
    }

    /// Grouped RMSNorm with per-group weights: `self` is `[rows, cols]`,
    /// `weight` holds `hc * cols` values (one row of gammas per group,
    /// group of row `r` is `r % hc`); stored gammas are applied as-is
    /// (callers pass already-folded `1 + w` weights).
    pub fn grouped_norm(&self, weight: &Self, hc: usize, epsilon: f32) -> Result<Self> {
        if hc == 0 || weight.len() != hc * self.cols {
            return Err(Error::new("grouped_norm weight must hold hc * cols values".into()));
        }
        let inv = Self::empty(self.device(), self.rows, 1)?;
        self.device().run(
            "row_inv_rms",
            &[&self.buffer, &inv.buffer],
            &[self.rows as u32, self.cols as u32, epsilon.to_bits()],
            self.rows,
            false,
        )?;
        let out = Self::empty(self.device(), self.rows, self.cols)?;
        self.device().run(
            "grouped_norm_apply",
            &[&self.buffer, &inv.buffer, &weight.buffer, &out.buffer],
            &[self.rows as u32, self.cols as u32, hc as u32],
            self.len(),
            false,
        )?;
        Ok(out)
    }

    /// RMS normalization, or LayerNorm when center is true.
    pub fn norm(&self, weight: &Self, epsilon: f32, center: bool) -> Result<Self> {
        if weight.len() != self.cols {
            return Err(Error::new(
                "normalization weight has the wrong width".into(),
            ));
        }

        let out = Self::empty(self.device(), self.rows, self.cols)?;
        self.device().run(
            "normalize",
            &[&self.buffer, &weight.buffer, &out.buffer],
            &[self.cols as u32, epsilon.to_bits(), center as u32],
            self.rows,
            true,
        )?;
        Ok(out)
    }

    /// softmax(scale · row) of each row.
    pub fn softmax(&self, scale: f32) -> Result<Self> {
        let out = Self::empty(self.device(), self.rows, self.cols)?;
        self.device().run(
            "softmax_rows",
            &[&self.buffer, &out.buffer],
            &[self.cols as u32, scale.to_bits()],
            self.rows,
            true,
        )?;
        Ok(out)
    }

    pub fn transpose(&self) -> Result<Self> {
        let out = Self::empty(self.device(), self.cols, self.rows)?;
        self.device().run(
            "transpose",
            &[&self.buffer, &out.buffer],
            &[self.len() as u32, self.rows as u32, self.cols as u32],
            self.len(),
            false,
        )?;
        Ok(out)
    }

    pub fn rope(&self, heads: usize, angles: &Self) -> Result<Self> {
        if heads == 0
            || !self.cols.is_multiple_of(heads)
            || angles.rows != self.rows
            || angles.cols * 2 > self.cols / heads
        {
            return Err(Error::new("invalid rotary embedding shape".into()));
        }

        let out = Self::empty(self.device(), self.rows, self.cols)?;
        self.device().run(
            "rotary",
            &[&self.buffer, &angles.buffer, &out.buffer],
            &[
                self.len() as u32,
                self.cols as u32,
                (self.cols / heads) as u32,
                angles.cols as u32,
            ],
            self.len(),
            false,
        )?;
        Ok(out)
    }

    /// Online softmax: memory is O(tokens × heads × head_dim), never O(tokens²).
    /// Causal queries align with the last rows of the supplied KV cache.
    pub fn attention(
        &self,
        key: &Self,
        value: &Self,
        heads: usize,
        kv_heads: usize,
        causal: bool,
    ) -> Result<Self> {
        if heads == 0
            || kv_heads == 0
            || !heads.is_multiple_of(kv_heads)
            || !self.cols.is_multiple_of(heads)
            || self.cols / heads > 256
            || key.rows != value.rows
            || key.cols != value.cols
            || key.cols != kv_heads * (self.cols / heads)
            || (causal && self.rows > key.rows)
        {
            return Err(Error::new("unsupported attention layout".into()));
        }

        float_attention(
            self.device(),
            [&self.buffer, &key.buffer, &value.buffer],
            [self.rows, key.rows, 1],
            heads,
            kv_heads,
            self.cols / heads,
            causal,
        )
    }

    /// `attention` at `precision`. FP16 takes the matrix units for heads of up to 128 where the
    /// device has them, and anything else is the FP32 attention.
    pub fn attention_at(
        &self,
        key: &Self,
        value: &Self,
        heads: usize,
        kv_heads: usize,
        causal: bool,
        precision: AttentionPrecision,
    ) -> Result<Self> {
        if precision.on_matrix_units()
            && heads > 0
            && kv_heads > 0
            && heads.is_multiple_of(kv_heads)
            && self.cols.is_multiple_of(heads)
            && self.cols / heads <= 128
            && key.cols == kv_heads * (self.cols / heads)
            && key.shape() == value.shape()
            && !(causal && self.rows != key.rows)
            && self.device().supports_tensor_ops()
        {
            return self.tensor_attention(key, value, heads, kv_heads, causal);
        }
        self.attention(key, value, heads, kv_heads, causal)
    }

    /// Attention over heads of up to 128 on the matrix units: FP16 copies of the inputs, FP32
    /// softmax and accumulation. See `flash_attention`, which takes heads of 64, 96 or 128, so a
    /// head of another width goes in padded with zeros to the next of them. The zeros add nothing
    /// to the scores or the output, and the queries take the scale of the padded width off.
    fn tensor_attention(
        &self,
        key: &Self,
        value: &Self,
        heads: usize,
        kv_heads: usize,
        causal: bool,
    ) -> Result<Self> {
        let dim = self.cols / heads;
        let Some(&padded) = [64, 96, 128].iter().find(|&&width| width >= dim) else {
            return Err(Error::new(format!(
                "no attention on the matrix units for heads of {dim}"
            )));
        };
        if padded == dim {
            let (q, k, v) = (self.to_half()?, key.to_half()?, value.to_half()?);
            return half_attention(
                self.device(),
                [&q, &k, &v],
                [self.rows, key.rows, 1],
                heads,
                kv_heads,
                dim,
                causal,
            );
        }
        let scale = (padded as f32 / dim as f32).sqrt();
        let (q, k, v) = (
            self.pad_heads(dim, padded, scale)?,
            key.pad_heads(dim, padded, 1.0)?,
            value.pad_heads(dim, padded, 1.0)?,
        );
        let out = half_attention(
            self.device(),
            [&q, &k, &v],
            [self.rows, key.rows, 1],
            heads,
            kv_heads,
            padded,
            causal,
        )?;
        let unpadded = Self::empty(self.device(), self.rows, self.cols)?;
        self.device().run(
            "unpad_heads",
            &[&out.buffer, &unpadded.buffer],
            &[unpadded.len() as u32, dim as u32, padded as u32],
            unpadded.len(),
            false,
        )?;
        Ok(unpadded)
    }

    /// The FP16 copy of an attention input with each head of `dim` values padded with zeros to
    /// `padded` and multiplied by `scale`.
    fn pad_heads(&self, dim: usize, padded: usize, scale: f32) -> Result<Buffer> {
        let values = self.len() / dim * padded;
        let copy = self.device().alloc(values * 2, None)?;
        self.device().run(
            "pad_heads_to_half",
            &[&self.buffer, &copy],
            &[values as u32, dim as u32, padded as u32, scale.to_bits()],
            values,
            false,
        )?;
        Ok(copy)
    }

    /// A block's attention inputs from its qkv projection's output, rows of `[3][heads][dim]`, or
    /// of `[heads][3][dim]` with `per_head`, for heads of up to 256:
    /// the queries and keys RMS-normalized per head by `q_norm` and `k_norm` and rotated by
    /// `angles`, and all three in FP16 for the matrix units with `half`. With `int8`, which takes
    /// `half`, the queries and keys are also quantized to INT8 for the scores, one scale a token
    /// and head. One pass reads the projection and writes what the attention reads.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attention_inputs(
        &self,
        heads: usize,
        (q_norm, k_norm): (&Self, &Self),
        epsilon: f32,
        angles: Option<&Self>,
        half: bool,
        per_head: bool,
        int8: bool,
    ) -> Result<AttentionInputs> {
        let dim = self.cols / 3 / heads.max(1);
        let inner = heads * dim;
        let pairs = angles.map_or(0, |angles| angles.cols);
        if heads == 0
            || self.cols != 3 * inner
            || dim > 256
            || q_norm.len() != dim
            || k_norm.len() != dim
            || angles.is_some_and(|angles| angles.rows != self.rows || 2 * pairs > dim)
            || (int8 && !half)
        {
            return Err(Error::new("invalid attention input shapes".into()));
        }

        let device = self.device();
        let bytes = self.rows * inner * if half { 2 } else { 4 };
        let (query, key, value) = (
            device.alloc(bytes, None)?,
            device.alloc(bytes, None)?,
            device.alloc(bytes, None)?,
        );
        let quantized = int8
            .then(|| -> Result<QuantizedQueryKeys> {
                Ok(QuantizedQueryKeys {
                    query: device.alloc(self.rows * inner, None)?,
                    key: device.alloc(self.rows * inner, None)?,
                    scales: device.alloc(2 * self.rows * heads * 4, None)?,
                })
            })
            .transpose()?;
        device.run(
            "attention_inputs",
            &[
                &self.buffer,
                &q_norm.buffer,
                &k_norm.buffer,
                &angles.unwrap_or(q_norm).buffer,
                &query,
                &key,
                &value,
                quantized.as_ref().map_or(&value, |q| &q.query),
                quantized.as_ref().map_or(&value, |q| &q.key),
                quantized.as_ref().map_or(&value, |q| &q.scales),
            ],
            &[
                heads as u32,
                pairs as u32,
                half as u32,
                epsilon.to_bits(),
                dim as u32,
                per_head as u32,
                int8 as u32,
                self.rows as u32,
            ],
            self.rows,
            true,
        )?;
        Ok(AttentionInputs {
            query,
            key,
            value,
            rows: self.rows,
            heads,
            dim,
            half,
            quantized,
        })
    }

    /// The FP16 copy of an input that the attention on the matrix units reads.
    pub(crate) fn to_half(&self) -> Result<Buffer> {
        let copy = self.device().alloc(self.len() * 2, None)?;
        self.device().run(
            "float_to_half",
            &[&self.buffer, &copy],
            &[self.len() as u32],
            self.len(),
            false,
        )?;
        Ok(copy)
    }

    /// `swiglu` of rows whose values alternate 16 gates and their 16 up values.
    pub(crate) fn swiglu_interleaved(&self) -> Result<Self> {
        if !self.cols.is_multiple_of(32) {
            return Err(Error::new(
                "interleaved SwiGLU needs whole groups of 32".into(),
            ));
        }

        let out = Self::empty(self.device(), self.rows, self.cols / 2)?;
        self.device().run(
            "swiglu_interleaved",
            &[&self.buffer, &out.buffer],
            &[out.len() as u32, out.cols as u32],
            out.len(),
            false,
        )?;
        Ok(out)
    }

    /// Decay and update projections for the recurrent LM layers.
    pub fn gdn_gates(&self, a: &Self, b: &Self) -> Result<(Self, Self)> {
        // Only dispatch shapes verified against the M1 dense reduction.
        // In particular, four input rows use a different summation order.
        if !cfg!(target_arch = "aarch64")
            || self.cols != 2048
            || a.shape() != [16, 2048]
            || b.shape() != a.shape()
            || !matches!(self.rows, 1 | 2)
        {
            return Ok((self.linear(a)?, self.linear(b)?));
        }
        let av = Self::empty(self.device(), self.rows, 16)?;
        let bv = Self::empty(self.device(), self.rows, 16)?;
        self.device().run(
            "gdn_gates",
            &[&self.buffer, &a.buffer, &b.buffer, &av.buffer, &bv.buffer],
            &[self.rows as u32],
            self.rows * 32,
            false,
        )?;
        Ok((av, bv))
    }

    /// Apply SwiGLU to separate gate and up projections of equal shape.
    pub fn swiglu_with(&self, up: &Self) -> Result<Self> {
        if self.shape() != up.shape() {
            return Err(Error::new("SwiGLU projection shapes differ".into()));
        }
        let out = Self::empty(self.device(), self.rows, self.cols)?;
        self.device().run(
            "swiglu_split",
            &[&self.buffer, &up.buffer, &out.buffer],
            &[out.len() as u32],
            out.len(),
            false,
        )?;
        Ok(out)
    }

    pub fn swiglu(&self) -> Result<Self> {
        if !self.cols.is_multiple_of(2) {
            return Err(Error::new("SwiGLU requires two equal halves".into()));
        }

        let out = Self::empty(self.device(), self.rows, self.cols / 2)?;
        self.device().run(
            "swiglu",
            &[&self.buffer, &out.buffer],
            &[out.len() as u32, out.cols as u32],
            out.len(),
            false,
        )?;
        Ok(out)
    }

    /// A residual stream's next block input in one pass, as `add_gated`, `norm_modulate` and the
    /// packing of `rotate_linear_int8` would make it: `self`, plus `delta` gated by chunk `gate` of
    /// its row of `gates` when there is one, normalized without centering by `weight`, modulated by
    /// chunks `shift` and `scale` of its row of `m`, rotated and packed for `precision`. Returns
    /// the new residual when there was a delta, the rows before rotation with `keep`, which a
    /// LoRA's down projection reads, and the packed rows.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn add_norm_pack(
        &self,
        delta: Option<(&Self, &Self, usize)>,
        weight: &Self,
        epsilon: f32,
        (m, rows, shift, scale): (&Self, &RowMap, usize, usize),
        precision: LinearPrecision,
        keep: bool,
    ) -> Result<(Option<Self>, Option<Self>, PackedRows)> {
        let chunks = |table: &Self| table.cols / self.cols;
        if !PackedRows::fit(self.cols, precision)
            || weight.len() != self.cols
            || rows.len != self.rows
            || rows.maximum >= m.rows
            || !m.cols.is_multiple_of(self.cols)
            || shift.max(scale) >= chunks(m)
            || delta.is_some_and(|(delta, gates, gate)| {
                delta.shape() != self.shape()
                    || rows.maximum >= gates.rows
                    || !gates.cols.is_multiple_of(self.cols)
                    || gate >= chunks(gates)
            })
        {
            return Err(Error::new("invalid add_norm_pack shapes".into()));
        }

        let device = self.device();
        let int8 = precision == LinearPrecision::Int8;
        let hidden = delta
            .map(|_| Self::empty(device, self.rows, self.cols))
            .transpose()?;
        let normed = keep
            .then(|| Self::empty(device, self.rows, self.cols))
            .transpose()?;
        let packed = device.alloc(self.len() * if int8 { 1 } else { 2 }, None)?;
        let scales = Self::empty(device, self.rows, 1)?;
        let (delta_buffer, gates, gate) = match delta {
            Some((delta, gates, gate)) => (&delta.buffer, gates, gate),
            None => (&self.buffer, m, 0),
        };
        device.run(
            "add_norm_pack",
            &[
                &self.buffer,
                delta_buffer,
                &gates.buffer,
                &m.buffer,
                &rows.buffer,
                &weight.buffer,
                hidden.as_ref().map_or(&self.buffer, |h| &h.buffer),
                normed.as_ref().map_or(&self.buffer, |n| &n.buffer),
                &packed,
                &scales.buffer,
            ],
            &[
                self.cols as u32,
                epsilon.to_bits(),
                m.cols as u32,
                shift as u32,
                scale as u32,
                delta.is_some() as u32,
                gate as u32,
                gates.cols as u32,
                int8 as u32,
                keep as u32,
                delta.is_some() as u32,
            ],
            self.rows,
            true,
        )?;
        Ok((
            hidden,
            normed,
            PackedRows {
                buffer: packed,
                scales,
                rows: self.rows,
                cols: self.cols,
                precision,
            },
        ))
    }

    /// These rows packed for a product at `precision`, INT8 or FP16 with one scale a row, as
    /// `packing` has them: as they are, rotated, or SwiGLU of their halves rotated.
    pub(crate) fn pack(&self, packing: Packing, precision: LinearPrecision) -> Result<PackedRows> {
        let cols = if packing == Packing::GatedRotate {
            self.cols / 2
        } else {
            self.cols
        };
        if precision == LinearPrecision::Fp32
            || (packing == Packing::GatedRotate && !self.cols.is_multiple_of(2))
            || (packing != Packing::Plain && !cols.is_multiple_of(256))
        {
            return Err(Error::new("rows that cannot be packed".into()));
        }
        let int8 = precision == LinearPrecision::Int8;
        let packed = self
            .device()
            .alloc(self.rows * cols * if int8 { 1 } else { 2 }, None)?;
        let scales = Self::empty(self.device(), self.rows, 1)?;
        self.device().run(
            if packing == Packing::Plain {
                "pack_linear_input"
            } else {
                "rotate_pack_linear_input"
            },
            &[&self.buffer, &packed, &scales.buffer],
            &[
                cols as u32,
                int8 as u32,
                (packing == Packing::GatedRotate) as u32,
            ],
            self.rows,
            true,
        )?;
        Ok(PackedRows {
            buffer: packed,
            scales,
            rows: self.rows,
            cols,
            precision,
        })
    }

    /// `norm` without centering followed by `modulate`, in one pass.
    pub(crate) fn norm_modulate(
        &self,
        weight: &Self,
        epsilon: f32,
        m: &Self,
        rows: &RowMap,
        shift: usize,
        scale: usize,
    ) -> Result<Self> {
        if weight.len() != self.cols
            || rows.len != self.rows
            || rows.maximum >= m.rows
            || !m.cols.is_multiple_of(self.cols)
            || shift >= m.cols / self.cols
            || scale >= m.cols / self.cols
        {
            return Err(Error::new("invalid modulation shapes".into()));
        }

        let out = Self::empty(self.device(), self.rows, self.cols)?;
        self.device().run(
            "normalize_modulate",
            &[
                &self.buffer,
                &weight.buffer,
                &m.buffer,
                &rows.buffer,
                &out.buffer,
            ],
            &[
                self.cols as u32,
                epsilon.to_bits(),
                m.cols as u32,
                shift as u32,
                scale as u32,
            ],
            self.rows,
            true,
        )?;
        Ok(out)
    }

    pub(crate) fn modulate(
        &self,
        m: &Self,
        rows: &RowMap,
        shift: usize,
        scale: usize,
    ) -> Result<Self> {
        self.modulation(m, rows, None, shift, scale)
    }

    pub(crate) fn add_gated(
        &self,
        delta: &Self,
        m: &Self,
        rows: &RowMap,
        gate: usize,
    ) -> Result<Self> {
        self.modulation(m, rows, Some(delta), gate, gate)
    }

    fn modulation(
        &self,
        m: &Self,
        rows: &RowMap,
        delta: Option<&Self>,
        a: usize,
        b: usize,
    ) -> Result<Self> {
        if rows.len != self.rows
            || rows.maximum >= m.rows
            || !m.cols.is_multiple_of(self.cols)
            || a >= m.cols / self.cols
            || b >= m.cols / self.cols
            || delta.is_some_and(|d| d.shape() != self.shape())
        {
            return Err(Error::new("invalid modulation shapes".into()));
        }

        let out = Self::empty(self.device(), self.rows, self.cols)?;
        self.device().run(
            "modulation",
            &[
                &self.buffer,
                &m.buffer,
                &rows.buffer,
                &delta.unwrap_or(self).buffer,
                &out.buffer,
            ],
            &[
                self.len() as u32,
                self.cols as u32,
                m.cols as u32,
                a as u32,
                b as u32,
                delta.is_some() as u32,
            ],
            self.len(),
            false,
        )?;
        Ok(out)
    }

    pub(crate) fn rotate(&self) -> Result<Self> {
        if !self.cols.is_multiple_of(256) {
            return Err(Error::new(
                "ConvRot requires a multiple of 256 features".into(),
            ));
        }

        let out = Self::empty(self.device(), self.rows, self.cols)?;
        self.device().run(
            "hadamard",
            &[&self.buffer, &out.buffer],
            &[0],
            self.len() / 256,
            true,
        )?;
        Ok(out)
    }
}
/// Outputs a side of one threadgroup of the INT8 product, `PRODUCT_TILE` in matmul.metal.
const INT8_PRODUCT_TILE: usize = 128;
/// The rows and weights one SIMD group of the INT8 product answers, `PRODUCT_GROUP_ROWS` and
/// `PRODUCT_GROUP_COLS`, and the depth its groups take together, `PRODUCT_DEPTH`. A product of at
/// least one group's outputs and whole depths runs `mpp_int8_inside`, which needs no checked loads.
const INT8_GROUP: (usize, usize) = (64, 32);
const INT8_PRODUCT_DEPTH: usize = 256;
/// The row tiles the threadgroups of the INT8 product go down before taking the next column tile.
/// Bands of 4 were the fastest for every product of a MiniMax H3 block.
const INT8_PRODUCT_BAND: u32 = 4;

/// How many row tiles the threadgroups of `packed_product`, which runs the FP16 products, go down
/// before taking the next column tile, which decides what the ones running together share in the
/// cache. Tuned at MiniMax H3's shapes while it also ran the INT8 ones: at a DiT block's rows,
/// bands of 16 suit the wide qkv projection and fc1 and bands of 2 the deep out projection and fc2,
/// where bands of 24 or 4 are slower than taking a row tile's columns in turn; a video VAE tile's
/// few rows take bands of 4.
fn product_band(rows: usize, outputs: usize, inputs: usize) -> u32 {
    if rows <= 4096 {
        4
    } else if outputs >= 2 * inputs {
        16
    } else {
        2
    }
}

/// Rows rotated and packed for a ConvRot layer's product, INT8 or FP16 as its precision takes them,
/// with one scale a row, which `add_norm_pack` makes.
pub(crate) struct PackedRows {
    buffer: Buffer,
    scales: Array,
    rows: usize,
    cols: usize,
    precision: LinearPrecision,
}

impl PackedRows {
    /// Whether rows of `width` values at `precision` can be packed by `add_norm_pack`.
    pub(crate) fn fit(width: usize, precision: LinearPrecision) -> bool {
        precision != LinearPrecision::Fp32
            && width.is_multiple_of(256)
            && width <= ADD_NORM_PACK_WIDTH
    }

    /// The rows as INT8 weights of a product and one scale an output, which is what a LoRA's
    /// down projection packed at INT8 is to the rows of its layer.
    pub(crate) fn as_weight(&self) -> Result<(&Buffer, Array)> {
        if self.precision != LinearPrecision::Int8 {
            return Err(Error::new("only INT8 rows are a product's weights".into()));
        }
        Ok((&self.buffer, self.scales.reshape(1, self.rows)?))
    }

    /// The product of these rows with a ConvRot layer's INT8 `weight` of `outputs` rows.
    pub(crate) fn product(&self, weight: &Buffer, outputs: usize, finish: Finish) -> Result<Array> {
        if outputs.checked_mul(self.cols) != Some(weight.0.bytes)
            || [
                self.rows * self.cols,
                outputs * self.cols,
                self.rows * outputs,
            ]
            .iter()
            .any(|&n| n > i32::MAX as usize)
        {
            return Err(Error::new("packed matrix shape mismatch".into()));
        }
        Array::product_of_packed(
            self.scales.device(),
            &self.buffer,
            &self.scales,
            weight,
            self.rows,
            self.cols,
            outputs,
            self.precision,
            finish,
        )
    }

    /// The product of these FP16 rows with FP16 `weight` of `outputs` rows, plus `bias`, on the
    /// matrix units: `mpp_fp16` for a model whose weights are FP16 rather than INT8.
    pub(crate) fn product_half(
        &self,
        weight: &Buffer,
        outputs: usize,
        bias: Option<&Array>,
    ) -> Result<Array> {
        if self.precision != LinearPrecision::Fp16
            || outputs.checked_mul(self.cols * 2) != Some(weight.0.bytes)
            || bias.is_some_and(|bias| bias.shape() != [1, outputs])
            || [
                self.rows * self.cols,
                outputs * self.cols,
                self.rows * outputs,
            ]
            .iter()
            .any(|&n| n > i32::MAX as usize)
        {
            return Err(Error::new("FP16 product shape mismatch".into()));
        }
        let device = self.scales.device();
        let out = Array::empty(device, self.rows, outputs)?;
        // An absent vector binds the row scales in its place, which the flags then never read.
        let unused = &self.scales.buffer;
        device.run(
            "mpp_fp16_weights",
            &[
                &self.buffer,
                weight,
                &out.buffer,
                unused,
                unused,
                bias.map_or(unused, |bias| &bias.buffer),
                unused,
                unused,
            ],
            &[
                self.rows as u32,
                outputs as u32,
                self.cols as u32,
                Finish {
                    bias,
                    ..Default::default()
                }
                .flags(),
                0,
                product_band(self.rows, outputs, self.cols),
            ],
            self.rows.div_ceil(PRODUCT_TILE.0) * outputs.div_ceil(PRODUCT_TILE.1),
            true,
        )?;
        Ok(out)
    }
}

/// The widest rows `add_norm_pack` keeps in registers: three 256-value blocks for each of eight SIMD
/// groups, `PACK_BLOCKS` in ops.metal.
const ADD_NORM_PACK_WIDTH: usize = 3 * 8 * 256;

/// What a packed product does to its rows as it packs them.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Packing {
    Plain,
    /// ConvRot's Hadamard rotation.
    Rotate,
    /// SwiGLU of the rows' two halves, then the rotation.
    GatedRotate,
}

/// Whether attention at `precision` over heads of `dim` runs on the matrix units, which read FP16
/// inputs.
pub(crate) fn attends_in_half(device: &Device, precision: AttentionPrecision, dim: usize) -> bool {
    precision.on_matrix_units() && [64, 128].contains(&dim) && device.supports_tensor_ops()
}

/// FP32 attention over independent windows in packed query, key and value buffers.
fn float_attention(
    device: &Device,
    [q, k, v]: [&Buffer; 3],
    [queries, keys, windows]: [usize; 3],
    heads: usize,
    kv_heads: usize,
    dim: usize,
    causal: bool,
) -> Result<Array> {
    let out = Array::empty(device, queries * windows, heads * dim)?;
    device.run(
        &if queries == 1 && dim == 256 && windows == 1 && cfg!(target_arch = "aarch64") {
            "attention_decode_256".to_owned()
        } else {
            format!("attention_{}", dim.next_power_of_two().max(32))
        },
        &[q, k, v, &out.buffer],
        &[
            keys as u32,
            heads as u32,
            kv_heads as u32,
            dim as u32,
            causal as u32,
            queries as u32,
        ],
        queries.div_ceil(8) * heads * windows,
        true,
    )?;
    Ok(out)
}

/// `flash_attention` over independent windows in packed FP16 query, key and value buffers.
fn half_attention(
    device: &Device,
    [q, k, v]: [&Buffer; 3],
    [queries, keys, windows]: [usize; 3],
    heads: usize,
    kv_heads: usize,
    dim: usize,
    causal: bool,
) -> Result<Array> {
    let out = Array::empty(device, queries * windows, heads * dim)?;
    device.run(
        &format!("mpp_attention_{dim}"),
        &[q, k, v, &out.buffer],
        &[
            keys as u32,
            heads as u32,
            kv_heads as u32,
            dim as u32,
            causal as u32,
            queries as u32,
        ],
        queries.div_ceil(TENSOR_ATTENTION_QUERIES) * heads * windows,
        true,
    )?;
    Ok(out)
}

/// A block's queries and keys in INT8, `[tokens, heads × dim]`, with one FP32 scale a token and
/// head, the queries' first.
pub(crate) struct QuantizedQueryKeys {
    pub(crate) query: Buffer,
    pub(crate) key: Buffer,
    pub(crate) scales: Buffer,
}

/// A block's query, key and value, `[tokens, heads × dim]` each, in FP16 for the attention on the
/// matrix units or in FP32 for the FP32 attention. The scores take INT8 queries and keys when
/// they are quantized.
pub struct AttentionInputs {
    pub(crate) query: Buffer,
    pub(crate) key: Buffer,
    pub(crate) value: Buffer,
    pub(crate) rows: usize,
    pub(crate) heads: usize,
    pub(crate) dim: usize,
    pub(crate) half: bool,
    pub(crate) quantized: Option<QuantizedQueryKeys>,
}

impl AttentionInputs {
    /// The inputs of FP32 arrays, converted to FP16 with `half`.
    pub fn from_arrays(
        query: &Array,
        key: &Array,
        value: &Array,
        heads: usize,
        half: bool,
    ) -> Result<Self> {
        if heads == 0
            || !query.cols.is_multiple_of(heads)
            || key.shape() != query.shape()
            || value.shape() != query.shape()
        {
            return Err(Error::new("invalid attention input shapes".into()));
        }
        let buffer = |x: &Array| {
            if half {
                x.to_half()
            } else {
                Ok(x.buffer.clone())
            }
        };
        Ok(Self {
            query: buffer(query)?,
            key: buffer(key)?,
            value: buffer(value)?,
            rows: query.rows,
            heads,
            dim: query.cols / heads,
            half,
            quantized: None,
        })
    }

    pub fn width(&self) -> usize {
        self.heads * self.dim
    }

    /// Dense attention of every row over every row.
    pub(crate) fn attend(&self) -> Result<Array> {
        let device = &self.query.0.device;
        if let Some(quantized) = &self.quantized {
            if self.dim != 128 {
                return Err(Error::new("INT8 scores take heads of 128".into()));
            }
            let out = Array::empty(device, self.rows, self.width())?;
            device.run(
                "mpp_attention_int8_128",
                &[
                    &self.query,
                    &self.key,
                    &self.value,
                    &out.buffer,
                    &quantized.query,
                    &quantized.key,
                    &quantized.scales,
                ],
                &[
                    self.rows as u32,
                    self.heads as u32,
                    self.heads as u32,
                    self.dim as u32,
                    0,
                    self.rows as u32,
                ],
                self.rows.div_ceil(TENSOR_ATTENTION_QUERIES) * self.heads,
                true,
            )?;
            return Ok(out);
        }
        if self.half {
            return half_attention(
                device,
                [&self.query, &self.key, &self.value],
                [self.rows, self.rows, 1],
                self.heads,
                self.heads,
                self.dim,
                false,
            );
        }
        let array = |buffer: &Buffer| Array {
            buffer: buffer.clone(),
            rows: self.rows,
            cols: self.width(),
        };
        array(&self.query).attention(
            &array(&self.key),
            &array(&self.value),
            self.heads,
            self.heads,
            false,
        )
    }

    /// Packs equal-sized rectangular windows and scatters their results back to the query rows.
    pub(crate) fn attend_windows(
        &self,
        (queries, query): (usize, &RowMap),
        (keys, key): (usize, &RowMap),
        output: &Array,
    ) -> Result<()> {
        let width = self.width();
        let stride = width * if self.half { 2 } else { 4 };
        if queries == 0
            || keys == 0
            || !query.len.is_multiple_of(queries)
            || !key.len.is_multiple_of(keys)
            || query.len / queries != key.len / keys
            || query.maximum >= self.rows
            || key.maximum >= self.rows
            || !stride.is_multiple_of(16)
            || output.shape() != [self.rows, width]
            || self.quantized.is_some()
        {
            return Err(Error::new("invalid attention windows".into()));
        }
        let device = output.device();
        let gather = |input, indices: &RowMap| -> Result<Buffer> {
            size(indices.len, width)?;
            let packed = device.alloc(indices.len * stride, None)?;
            let vectors = stride / 16;
            device.run(
                "gather_indexed_rows",
                &[input, &indices.buffer, &packed],
                &[indices.len as u32, vectors as u32],
                indices.len * vectors,
                false,
            )?;
            Ok(packed)
        };
        let q = gather(&self.query, query)?;
        let k = gather(&self.key, key)?;
        let v = gather(&self.value, key)?;
        let attend = if self.half {
            half_attention
        } else {
            float_attention
        };
        let attended = attend(
            device,
            [&q, &k, &v],
            [queries, keys, query.len / queries],
            self.heads,
            self.heads,
            self.dim,
            false,
        )?;
        let vectors = width / 4;
        device.run(
            "scatter_indexed_rows",
            &[&attended.buffer, &query.buffer, &output.buffer],
            &[query.len as u32, vectors as u32],
            query.len * vectors,
            false,
        )
    }
}

pub(crate) fn dtype_code(dtype: DType) -> Result<u32> {
    match dtype {
        DType::F32 => Ok(0),
        DType::F16 => Ok(1),
        DType::BF16 => Ok(2),
        DType::I8 => Ok(3),
        _ => Err(Error::new(format!(
            "unsupported Metal tensor dtype {dtype}"
        ))),
    }
}
pub(crate) fn convert(
    device: &Device,
    buffer: &Buffer,
    rows: usize,
    cols: usize,
    dtype: DType,
) -> Result<Array> {
    let count = size(rows, cols)? / 4;
    if count.checked_mul(dtype.size_in_bytes()) != Some(buffer.0.bytes) {
        return Err(Error::new(
            "weight shape does not match its allocation".into(),
        ));
    }

    if dtype == DType::F32 {
        return Ok(Array {
            buffer: buffer.clone(),
            rows,
            cols,
        });
    }

    let out = Array::empty(device, rows, cols)?;
    device.run(
        "convert_float",
        &[buffer, &out.buffer],
        &[out.len() as u32, dtype_code(dtype)?, 0],
        out.len(),
        false,
    )?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mmh3_core::numeric::{f32_to_bf16, f32_to_f16};

    /// The Q8_0 matvec must produce the same values as dequantizing each row
    /// on the host (GGUF Q8_0: f16 scale + 32 signed bytes per 34-byte block).
    #[test]
    fn q8_0_matvec_matches_dequantized_dot() {
        let device = Device::new().unwrap();
        let (rows, cols) = (16usize, 64usize);
        let mut bytes = vec![0u8; rows * (cols / 32) * 34];
        let mut st = 1u32;
        for b in bytes.iter_mut() {
            st = st.wrapping_mul(1664525).wrapping_add(1013904223);
            *b = (st >> 24) as u8;
        }
        // Sane f16 scales (1.0) so values stay in range.
        for r in 0..rows {
            for blk in 0..(cols / 32) {
                let at = (r * (cols / 32) + blk) * 34;
                bytes[at..at + 2].copy_from_slice(&0x3C00u16.to_le_bytes());
            }
        }
        let weights = device.buffer_from_bytes(&bytes).unwrap();
        let x: Vec<f32> = (0..cols).map(|i| ((i % 7) as f32 - 3.0) * 0.1).collect();
        let xa = Array::from_f32(&device, 1, cols, &x).unwrap();
        let got = xa.linear_q8_0(&weights, rows, cols).unwrap().to_f32().unwrap();
        for r in 0..rows {
            let per_row = (cols / 32) * 34;
            let mut deq = vec![0.0f32; cols];
            let row = &bytes[r * per_row..(r + 1) * per_row];
            for (bi, blk) in row.chunks_exact(34).enumerate() {
                let d = mmh3_core::numeric::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                for j in 0..32 {
                    deq[bi * 32 + j] = (blk[2 + j] as i8) as f32 * d;
                }
            }
            let want: f32 = deq.iter().zip(&x).map(|(a, b)| a * b).sum();
            assert!(
                (got[r] - want).abs() <= 2e-3 * (1.0 + want.abs()),
                "row {r}: q8_0 kernel {} vs reference {want}",
                got[r]
            );
        }
    }

    /// The sigmoid-dot-scale kernel must match the host reference:
    /// `b * sigmoid(a . w)` per row (tree reduction order, ~1ulp tolerance).
    #[test]
    fn sigmoid_dot_scale_matches_host_reference() {
        let device = Device::new().unwrap();
        let (rows, cols) = (3usize, 300usize);
        let fill = |seed: usize| -> Vec<f32> {
            (0..rows * cols)
                .map(|i| (((i * 37 + seed * 101) % 89) as f32 - 44.0) * 0.03)
                .collect()
        };
        let a = fill(1);
        let w = fill(2);
        let b = fill(3);
        let aa = Array::from_f32(&device, rows, cols, &a).unwrap();
        let ww = Array::from_f32(&device, rows, cols, &w).unwrap();
        let bb = Array::from_f32(&device, rows, cols, &b).unwrap();
        let got = aa.sigmoid_dot_scale_apply(&ww, &bb).unwrap().to_f32().unwrap();
        for r in 0..rows {
            let dot: f32 = (0..cols).map(|j| a[r * cols + j] * w[r * cols + j]).sum();
            let scale = 1.0 / (1.0 + (-dot).exp());
            for j in 0..cols {
                let want = b[r * cols + j] * scale;
                let g = got[r * cols + j];
                assert!(
                    (g - want).abs() <= 1e-4 * (1.0 + want.abs()),
                    "row {r} col {j}: {g} vs reference {want}"
                );
            }
        }
    }

    /// The fused pass gives what slicing the projection, normalizing, rotating and attending give
    /// one step at a time, in both precisions and with and without angles.
    #[test]
    fn attention_inputs_match_the_steps_they_fuse() {
        let device = Device::new().unwrap();
        let (rows, heads, dim, pairs) = (150, 3, 128, 48);
        let inner = heads * dim;
        let fill = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| ((i * seed + 7) % 89) as f32 / 44.0 - 1.0)
                .collect()
        };
        let qkv = Array::from_f32(&device, rows, 3 * inner, &fill(rows * 3 * inner, 31)).unwrap();
        let q_norm = Array::from_f32(&device, 1, dim, &fill(dim, 17)).unwrap();
        let k_norm = Array::from_f32(&device, 1, dim, &fill(dim, 13)).unwrap();
        let angles = Array::from_f32(&device, rows, pairs, &fill(rows * pairs, 7)).unwrap();
        for angles in [None, Some(&angles)] {
            let step = |offset: usize, weight: &Array| {
                let x = qkv
                    .slice(0, rows, offset, inner)
                    .unwrap()
                    .reshape(rows * heads, dim)
                    .unwrap()
                    .norm(weight, 1e-5, false)
                    .unwrap()
                    .reshape(rows, inner)
                    .unwrap();
                angles.map_or(x.clone(), |angles| x.rope(heads, angles).unwrap())
            };
            let (q, k) = (step(0, &q_norm), step(inner, &k_norm));
            let v = qkv.slice(0, rows, 2 * inner, inner).unwrap();
            let per_head: Vec<f32> = {
                let values = qkv.to_f32().unwrap();
                (0..rows * 3 * inner)
                    .map(|i| {
                        let (row, rest) = (i / (3 * inner), i % (3 * inner));
                        let (head, tensor, d) = (rest / (3 * dim), rest / dim % 3, rest % dim);
                        values[row * 3 * inner + tensor * inner + head * dim + d]
                    })
                    .collect()
            };
            let per_head = Array::from_f32(&device, rows, 3 * inner, &per_head).unwrap();
            for half in [false, true]
                .into_iter()
                .take(1 + device.supports_tensor_ops() as usize)
            {
                let precision = if half {
                    AttentionPrecision::Fp16
                } else {
                    AttentionPrecision::Fp32
                };
                let expected = q
                    .attention_at(&k, &v, heads, heads, false, precision)
                    .unwrap()
                    .to_f32()
                    .unwrap();
                for (layout, input) in [(false, &qkv), (true, &per_head)] {
                    let got = input
                        .attention_inputs(
                            heads,
                            (&q_norm, &k_norm),
                            1e-5,
                            angles,
                            half,
                            layout,
                            false,
                        )
                        .unwrap()
                        .attend()
                        .unwrap()
                        .to_f32()
                        .unwrap();
                    let worst = got
                        .iter()
                        .zip(&expected)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0, f32::max);
                    assert!(
                        worst < 1e-4,
                        "FP16 {half}, angles {}, per head {layout}: {worst}",
                        angles.is_some()
                    );
                }
                // INT8 scores round the queries and keys to 127 steps of each token's and head's
                // largest value, which moves the output further, but not far.
                if half {
                    let got = qkv
                        .attention_inputs(
                            heads,
                            (&q_norm, &k_norm),
                            1e-5,
                            angles,
                            true,
                            false,
                            true,
                        )
                        .unwrap()
                        .attend()
                        .unwrap()
                        .to_f32()
                        .unwrap();
                    let worst = got
                        .iter()
                        .zip(&expected)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0, f32::max);
                    assert!(worst < 2e-2, "INT8, angles {}: {worst}", angles.is_some());
                }
            }
        }
    }

    #[test]
    fn rectangular_attention_windows_stay_independent() {
        let device = Device::shared().unwrap();
        let (rows, heads, dim) = (130, 2, 64);
        let width = heads * dim;
        let zeros = Array::zeros(&device, rows, width).unwrap();
        let values: Vec<_> = (0..rows)
            .flat_map(|row| std::iter::repeat_n(row as f32, width))
            .collect();
        let value = Array::from_f32(&device, rows, width, &values).unwrap();
        let query_order: Vec<_> = (0..rows).rev().collect();
        let key_order: Vec<_> = (0..67).chain(63..130).collect();
        let queries = RowMap::new(&device, &query_order).unwrap();
        let keys = RowMap::new(&device, &key_order).unwrap();
        for half in [false, true] {
            if half && !device.supports_tensor_ops() {
                continue;
            }
            let inputs = AttentionInputs::from_arrays(&zeros, &zeros, &value, heads, half).unwrap();
            let output = Array::empty(&device, rows, width).unwrap();
            inputs
                .attend_windows((65, &queries), (67, &keys), &output)
                .unwrap();
            for (index, row) in output.to_f32().unwrap().chunks_exact(width).enumerate() {
                let mean = if index < 65 { 96.0 } else { 33.0 };
                assert!(row.iter().all(|x| (x - mean).abs() < 1e-4));
            }
        }
    }

    #[test]
    fn tensor_attention_matches_reference() {
        let device = Device::new().unwrap();
        if !device.supports_tensor_ops() {
            return;
        }
        // Ragged tiles on both sides, grouped heads, and both masks. With a slope, scores climb
        // key by key far past the margin the kernel lets a row's maximum grow before rescaling.
        for (rows, keys, heads, kv_heads, causal, slope) in [
            (150, 200, 4, 2, false, 0.0),
            (150, 150, 4, 2, true, 0.0),
            (1, 70, 2, 2, false, 0.0),
            (64, 64, 1, 1, true, 0.0),
            (130, 300, 2, 1, false, 0.1),
            (200, 200, 2, 2, true, 0.1),
        ] {
            // 72 and 40 go in padded, to 96 and 64.
            for dim in [40, 64, 72, 96, 128] {
                let fill = |n: usize, seed: usize| -> Vec<f32> {
                    (0..n)
                        .map(|i| ((i * seed + 7) % 89) as f32 / 44.0 - 1.0)
                        .collect()
                };
                let q = fill(rows * heads * dim, 31);
                let mut k = fill(keys * kv_heads * dim, 17);
                // Every query has a positive first feature, so a key's score grows with its own.
                let q: Vec<f32> = q
                    .iter()
                    .enumerate()
                    .map(|(i, &x)| if i % dim == 0 { 1.0 } else { x })
                    .collect();
                for (i, x) in k.iter_mut().enumerate() {
                    if i % dim == 0 {
                        *x += slope * (i / (kv_heads * dim)) as f32 * (dim as f32).sqrt();
                    }
                }
                let v = fill(keys * kv_heads * dim, 53);
                let got = Array::from_f32(&device, rows, heads * dim, &q)
                    .unwrap()
                    .attention_at(
                        &Array::from_f32(&device, keys, kv_heads * dim, &k).unwrap(),
                        &Array::from_f32(&device, keys, kv_heads * dim, &v).unwrap(),
                        heads,
                        kv_heads,
                        causal,
                        AttentionPrecision::Fp16,
                    )
                    .unwrap()
                    .to_f32()
                    .unwrap();

                for row in 0..rows {
                    for head in 0..heads {
                        let kh = head / (heads / kv_heads);
                        let seen = if causal { row + 1 } else { keys };
                        let scores: Vec<f64> = (0..seen)
                            .map(|t| {
                                (0..dim)
                                    .map(|c| {
                                        q[(row * heads + head) * dim + c] as f64
                                            * k[(t * kv_heads + kh) * dim + c] as f64
                                    })
                                    .sum::<f64>()
                                    / (dim as f64).sqrt()
                            })
                            .collect();
                        let top = scores.iter().cloned().fold(f64::MIN, f64::max);
                        let weights: Vec<f64> = scores.iter().map(|s| (s - top).exp()).collect();
                        let total: f64 = weights.iter().sum();
                        for c in 0..dim {
                            let expected = (0..seen)
                                .map(|t| weights[t] * v[(t * kv_heads + kh) * dim + c] as f64)
                                .sum::<f64>()
                                / total;
                            let actual = got[(row * heads + head) * dim + c] as f64;
                            assert!(
                                (actual - expected).abs() < 1e-2,
                                "{rows}×{keys}×{dim} causal {causal} slope {slope}: row {row} head {head} col {c}: {actual} != {expected}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "real-model-size product timing; run alone on an idle GPU in release mode"]
    fn profile_packed_products() {
        use std::time::Instant;
        let device = Device::new().unwrap();
        eprintln!(
            "{}; includes input packing, weight expansion and scale restoration",
            device.name()
        );
        for (rows, outputs, cols) in [(1510, 21504, 5376), (1510, 5376, 14336), (1510, 5376, 7168)]
        {
            let input: Vec<f32> = (0..rows * cols)
                .map(|i| (i % 101) as f32 / 100.0 - 0.5)
                .collect();
            let x = Array::from_f32(&device, rows, cols, &input).unwrap();
            let bytes: Vec<u8> = (0..outputs * cols).map(|i| (i % 256) as u8).collect();
            let weights = device.alloc(bytes.len(), Some(&bytes)).unwrap();

            for precision in [
                LinearPrecision::Fp32,
                LinearPrecision::MpsFp16,
                LinearPrecision::Fp16,
                LinearPrecision::Int8,
            ] {
                if matches!(precision, LinearPrecision::Fp16 | LinearPrecision::Int8)
                    && !device.supports_tensor_ops()
                {
                    continue;
                }

                let mut times = Vec::new();
                for trial in 0..6 {
                    device.synchronize().unwrap();
                    let start = Instant::now();
                    let result = x
                        .linear_int8(&weights, outputs, precision, Finish::default())
                        .unwrap();
                    device.synchronize().unwrap();
                    let elapsed = start.elapsed().as_secs_f64() * 1000.0;
                    std::hint::black_box(result);

                    if trial > 0 {
                        times.push(elapsed);
                    }
                }

                times.sort_by(f64::total_cmp);
                eprintln!(
                    "{precision:?} [{rows},{outputs},{cols}]: median {:.3} ms",
                    times[2]
                );
            }
        }
    }

    /// ConvRot is orthogonal, so rotating both sides of a product leaves the product alone. That
    /// is what lets a rank hold rotated weights and feed them the rotated activations the exchange
    /// delivers. Rotating one side alone would still run and still produce numbers.
    #[test]
    fn rotating_both_sides_of_a_product_leaves_it_alone() {
        let device = Device::new().unwrap();
        let (rows, cols, outputs) = (4usize, 512usize, 8usize);
        let x = Array::from_f32(
            &device,
            rows,
            cols,
            &(0..rows * cols)
                .map(|i| ((i * 31) % 251) as f32 / 251.0 - 0.5)
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let w = Array::from_f32(
            &device,
            outputs,
            cols,
            &(0..outputs * cols)
                .map(|i| ((i * 17) % 173) as f32 / 173.0 - 0.5)
                .collect::<Vec<_>>(),
        )
        .unwrap();

        let plain = x.linear(&w).unwrap().to_f32().unwrap();
        let both = x
            .rotate()
            .unwrap()
            .linear(&w.rotate().unwrap())
            .unwrap()
            .to_f32()
            .unwrap();
        let largest = plain.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        for (index, (&found, &want)) in both.iter().zip(plain.iter()).enumerate() {
            assert!(
                (found - want).abs() <= largest * 1e-5,
                "value {index}: {found} against {want}"
            );
        }

        // Rotating one side alone is a different product, which is the failure this guards.
        let one = x.rotate().unwrap().linear(&w).unwrap().to_f32().unwrap();
        assert!(
            one.iter()
                .zip(plain.iter())
                .any(|(&found, &want)| (found - want).abs() > largest * 1e-3),
            "rotating one side changed nothing, so this test proves nothing"
        );
    }

    /// Taking SwiGLU as the rows are packed is the same arithmetic as the swiglu kernel first.
    #[test]
    fn gating_while_packing_matches_gating_first() {
        let device = Device::new().unwrap();
        if !device.supports_tensor_ops() {
            return;
        }
        let (rows, cols, outputs) = (37usize, 1280usize, 96usize);
        let x = Array::from_f32(
            &device,
            rows,
            2 * cols,
            &(0..rows * 2 * cols)
                .map(|i| ((i * 31) % 251) as f32 / 25.0 - 5.0)
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let bytes: Vec<u8> = (0..outputs * cols).map(|i| (i * 37 % 251) as u8).collect();
        let weight = device.alloc(bytes.len(), Some(&bytes)).unwrap();
        for precision in [LinearPrecision::Int8, LinearPrecision::Fp16] {
            let first = x
                .swiglu()
                .unwrap()
                .rotate_linear_int8(&weight, outputs, precision, Finish::default())
                .unwrap()
                .to_f32()
                .unwrap();
            let fused = x
                .swiglu_rotate_linear_int8(&weight, outputs, precision, Finish::default())
                .unwrap()
                .to_f32()
                .unwrap();
            assert_eq!(first, fused, "{precision:?}");
        }
    }

    /// The INT8 product of a SwiGLU layer whose rows alternate 16 gates and their 16 up rows
    /// writes, to the bit, SwiGLU of the product of the layer as it was, whether its rows fill
    /// whole groups or not; so does swiglu_interleaved after the product without it.
    #[test]
    fn a_product_of_interleaved_rows_takes_swiglu_itself() {
        let device = Device::new().unwrap();
        if !device.supports_tensor_ops() {
            return;
        }
        let (cols, outputs) = (1280usize, 96usize);
        let order: Vec<usize> = (0..outputs)
            .map(|row| {
                let (pair, k) = (row / 32, row % 32);
                (if k < 16 { 0 } else { outputs / 2 }) + pair * 16 + k % 16
            })
            .collect();
        let bytes: Vec<u8> = (0..outputs * cols).map(|i| (i * 37 % 251) as u8).collect();
        let interleaved: Vec<u8> = order
            .iter()
            .flat_map(|&row| bytes[row * cols..(row + 1) * cols].to_vec())
            .collect();
        let weight = device.alloc(bytes.len(), Some(&bytes)).unwrap();
        let reordered = device.alloc(bytes.len(), None).unwrap();
        device
            .run(
                "interleave_swiglu_rows",
                &[&weight, &reordered],
                &[outputs as u32, cols as u32],
                bytes.len(),
                false,
            )
            .unwrap();
        assert_eq!(reordered.to_bytes().unwrap(), interleaved);

        let vector = |values: Vec<f32>| Array::from_f32(&device, 1, outputs, &values).unwrap();
        let scale: Vec<f32> = (0..outputs)
            .map(|i| 0.01 + (i % 7) as f32 * 0.003)
            .collect();
        let bias: Vec<f32> = (0..outputs).map(|i| (i % 5) as f32 * 0.2 - 0.4).collect();
        let (scales, biases) = (vector(scale.clone()), vector(bias.clone()));
        let (scales_in, biases_in) = (
            vector(order.iter().map(|&row| scale[row]).collect()),
            vector(order.iter().map(|&row| bias[row]).collect()),
        );
        for rows in [37usize, 200] {
            let x = Array::from_f32(
                &device,
                rows,
                cols,
                &(0..rows * cols)
                    .map(|i| ((i * 31) % 251) as f32 / 25.0 - 5.0)
                    .collect::<Vec<_>>(),
            )
            .unwrap();
            let finish = |scales, bias, swiglu| Finish {
                scales: Some(scales),
                bias: Some(bias),
                swiglu,
                ..Finish::default()
            };
            let expected = x
                .rotate_linear_int8(
                    &weight,
                    outputs,
                    LinearPrecision::Int8,
                    finish(&scales, &biases, false),
                )
                .unwrap()
                .swiglu()
                .unwrap()
                .to_f32()
                .unwrap();
            let fused = x
                .pack(Packing::Rotate, LinearPrecision::Int8)
                .unwrap()
                .product(&reordered, outputs, finish(&scales_in, &biases_in, true))
                .unwrap()
                .to_f32()
                .unwrap();
            assert_eq!(fused, expected, "{rows} rows");
            let separate = x
                .rotate_linear_int8(
                    &reordered,
                    outputs,
                    LinearPrecision::Int8,
                    finish(&scales_in, &biases_in, false),
                )
                .unwrap()
                .swiglu_interleaved()
                .unwrap()
                .to_f32()
                .unwrap();
            assert_eq!(separate, expected, "{rows} rows");
        }
    }

    /// Adding, normalizing and packing in one pass gives what add_gated, norm_modulate and the
    /// packing product give in three. The residual is the same to the bit; the norm sums in
    /// another order, so a packed value can land on the other side of a rounding edge.
    #[test]
    fn adding_normalizing_and_packing_match_the_three_passes() {
        let device = Device::new().unwrap();
        if !device.supports_tensor_ops() {
            return;
        }
        let (rows, width, outputs, chunks) = (37usize, 1280usize, 96usize, 6usize);
        let fill = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| ((i * seed + 7) % 89) as f32 / 44.0 - 1.0)
                .collect()
        };
        let x = Array::from_f32(&device, rows, width, &fill(rows * width, 31)).unwrap();
        let delta = Array::from_f32(&device, rows, width, &fill(rows * width, 23)).unwrap();
        let weight = Array::from_f32(&device, 1, width, &fill(width, 17)).unwrap();
        let m = Array::from_f32(&device, 3, chunks * width, &fill(3 * chunks * width, 13)).unwrap();
        let gates =
            Array::from_f32(&device, 3, chunks * width, &fill(3 * chunks * width, 11)).unwrap();
        let map = RowMap::new(&device, &(0..rows).map(|row| row % 3).collect::<Vec<_>>()).unwrap();
        let bytes: Vec<u8> = (0..outputs * width).map(|i| (i * 37 % 251) as u8).collect();
        let layer = device.alloc(bytes.len(), Some(&bytes)).unwrap();
        for precision in [LinearPrecision::Int8, LinearPrecision::Fp16] {
            let hidden = x.add_gated(&delta, &gates, &map, 5).unwrap();
            let normed = hidden.norm_modulate(&weight, 1e-5, &m, &map, 0, 1).unwrap();
            let expected = normed
                .rotate_linear_int8(&layer, outputs, precision, Finish::default())
                .unwrap()
                .to_f32()
                .unwrap();
            let (fused_hidden, fused_normed, packed) = x
                .add_norm_pack(
                    Some((&delta, &gates, 5)),
                    &weight,
                    1e-5,
                    (&m, &map, 0, 1),
                    precision,
                    true,
                )
                .unwrap();
            assert_eq!(
                fused_hidden.unwrap().to_f32().unwrap(),
                hidden.to_f32().unwrap()
            );
            let close = |a: &[f32], b: &[f32], tolerance: f32| {
                let largest = b.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                let worst = a
                    .iter()
                    .zip(b)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    worst <= largest * tolerance,
                    "{precision:?}: {worst} of {largest}"
                );
            };
            close(
                &fused_normed.unwrap().to_f32().unwrap(),
                &normed.to_f32().unwrap(),
                1e-5,
            );
            let got = packed
                .product(&layer, outputs, Finish::default())
                .unwrap()
                .to_f32()
                .unwrap();
            close(&got, &expected, 1e-2);
        }
    }

    /// Normalizing and modulating in one pass is the same arithmetic as the two passes.
    #[test]
    fn normalizing_while_modulating_matches_the_two_passes() {
        let device = Device::new().unwrap();
        let (rows, width, chunks) = (9usize, 640usize, 6usize);
        let fill = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| ((i * seed + 7) % 89) as f32 / 44.0 - 1.0)
                .collect()
        };
        let x = Array::from_f32(&device, rows, width, &fill(rows * width, 31)).unwrap();
        let weight = Array::from_f32(&device, 1, width, &fill(width, 17)).unwrap();
        let m = Array::from_f32(&device, 3, chunks * width, &fill(3 * chunks * width, 13)).unwrap();
        let map = RowMap::new(&device, &(0..rows).map(|row| row % 3).collect::<Vec<_>>()).unwrap();
        let two = x
            .norm(&weight, 1e-5, false)
            .unwrap()
            .modulate(&m, &map, 3, 4)
            .unwrap()
            .to_f32()
            .unwrap();
        let one = x
            .norm_modulate(&weight, 1e-5, &m, &map, 3, 4)
            .unwrap()
            .to_f32()
            .unwrap();
        assert_eq!(one, two);
    }

    /// Rotating as the rows are packed is the same arithmetic as rotating first: the Hadamard
    /// stages add the same values in the same order, so the products agree to the bit.
    #[test]
    fn rotating_while_packing_matches_rotating_first() {
        let device = Device::new().unwrap();
        if !device.supports_tensor_ops() {
            return;
        }
        let (rows, cols, outputs) = (37usize, 1280usize, 96usize);
        let x = Array::from_f32(
            &device,
            rows,
            cols,
            &(0..rows * cols)
                .map(|i| ((i * 31) % 251) as f32 / 25.0 - 5.0)
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let bytes: Vec<u8> = (0..outputs * cols).map(|i| (i * 37 % 251) as u8).collect();
        let weight = device.alloc(bytes.len(), Some(&bytes)).unwrap();
        for precision in [LinearPrecision::Int8, LinearPrecision::Fp16] {
            let first = x
                .rotate()
                .unwrap()
                .linear_int8(&weight, outputs, precision, Finish::default())
                .unwrap()
                .to_f32()
                .unwrap();
            let fused = x
                .rotate_linear_int8(&weight, outputs, precision, Finish::default())
                .unwrap()
                .to_f32()
                .unwrap();
            assert_eq!(first, fused, "{precision:?}");
        }
    }

    /// A LoRA's down projection runs on the rows the exchange delivers, which arrive rotated, so
    /// its weights are rotated to meet them. Both sides use the same quantized rows here, so the
    /// quantization cancels out of the comparison and what is left is the rotation alone: turning
    /// the rows back and using the plain weights has to give what the rotated weights give.
    #[test]
    fn an_adapter_meets_the_exchanged_rows_in_the_rotated_frame() {
        let device = Device::new().unwrap();
        let (rows, cols, rank, outputs) = (4usize, 512usize, 8usize, 16usize);
        let make = |r: usize, c: usize, step: usize, modulus: usize| {
            Array::from_f32(
                &device,
                r,
                c,
                &(0..r * c)
                    .map(|i| ((i * step) % modulus) as f32 / modulus as f32 - 0.5)
                    .collect::<Vec<_>>(),
            )
            .unwrap()
        };
        let x = make(rows, cols, 31, 251);
        let down = make(rank, cols, 17, 173);
        let up = make(outputs, rank, 11, 97);

        // NOTE: both sides below go through the same quantization so that it cancels out and only
        // the rotation is under test. Do not turn this into a measurement of what quantizing
        // costs: ConvRot spreads a row towards its largest value, which helps real activations
        // and hurts flat values like these, so on this data it makes INT8 several times worse.
        let rotated = x.rotate().unwrap();
        let packed = device.alloc(rows * cols, None).unwrap();
        let scales = Array::empty(&device, rows, 1).unwrap();
        device
            .run(
                "pack_linear_input",
                &[&rotated.buffer, &packed, &scales.buffer],
                &[cols as u32, 1],
                rows,
                true,
            )
            .unwrap();
        let delivered = Array::from_quantized(&device, &packed, &scales, rows, cols).unwrap();

        let through_rotated_weights = delivered
            .linear(&down.rotate().unwrap())
            .unwrap()
            .linear(&up)
            .unwrap()
            .to_f32()
            .unwrap();
        // The same rows turned back, against the weights as they are. ConvRot is its own inverse.
        let through_plain_weights = delivered
            .rotate()
            .unwrap()
            .linear(&down)
            .unwrap()
            .linear(&up)
            .unwrap()
            .to_f32()
            .unwrap();

        let largest = through_plain_weights
            .iter()
            .fold(0.0f32, |m, v| m.max(v.abs()));
        for (index, (&found, &want)) in through_rotated_weights
            .iter()
            .zip(through_plain_weights.iter())
            .enumerate()
        {
            assert!(
                (found - want).abs() <= largest * 1e-4,
                "value {index}: {found} against {want}, largest {largest}"
            );
        }

        // What the quantization costs, reported rather than asserted: it is the same INT8 the
        // exchange carries every row in, and CUDA's adapter consumes it too.
        let exact = x
            .linear(&down)
            .unwrap()
            .linear(&up)
            .unwrap()
            .to_f32()
            .unwrap();
        let worst = through_rotated_weights
            .iter()
            .zip(exact.iter())
            .fold(0.0f32, |m, (&found, &want)| m.max((found - want).abs()));
        eprintln!("quantization costs {worst:.6} of {largest:.6}");
    }

    /// The exchange carries a block's input already rotated and quantized, so a rank projecting a
    /// peer's rows works from INT8 values it did not produce. Every road has to agree about what
    /// those values mean, or two ranks would see two different sequences.
    #[test]
    fn a_quantized_input_projects_the_same_on_every_road() {
        let device = Device::new().unwrap();
        let (rows, cols, outputs) = (5usize, 128usize, 64usize);

        let values: Vec<f32> = (0..rows * cols)
            .map(|i| ((i * 37) % 211) as f32 / 211.0 - 0.5)
            .collect();
        let x = Array::from_f32(&device, rows, cols, &values).unwrap();
        let packed = device.alloc(rows * cols, None).unwrap();
        let scales = Array::empty(&device, rows, 1).unwrap();
        device
            .run(
                "pack_linear_input",
                &[&x.buffer, &packed, &scales.buffer],
                &[cols as u32, 1],
                rows,
                true,
            )
            .unwrap();

        let weight_bytes: Vec<u8> = (0..outputs * cols)
            .map(|i| (((i * 53) % 255) as i32 - 127) as i8 as u8)
            .collect();
        let weight = device
            .alloc(weight_bytes.len(), Some(&weight_bytes))
            .unwrap();

        // What the INT8 values mean: the integer product of a row and a column, times the row's
        // scale. Read the quantized rows back rather than recomputing what the kernel chose.
        let quantized: Vec<f32> = packed.to_f32().unwrap();
        let bytes: Vec<i8> = quantized
            .iter()
            .flat_map(|value| value.to_bits().to_le_bytes())
            .map(|byte| byte as i8)
            .collect();
        let row_scales = scales.to_f32().unwrap();
        let mut expected = Vec::with_capacity(rows * outputs);
        for row in 0..rows {
            for output in 0..outputs {
                let mut sum = 0i32;
                for column in 0..cols {
                    sum += bytes[row * cols + column] as i32
                        * weight_bytes[output * cols + column] as i8 as i32;
                }
                expected.push(sum as f32 * row_scales[row]);
            }
        }

        for precision in [
            LinearPrecision::Fp32,
            LinearPrecision::MpsFp16,
            LinearPrecision::Fp16,
            LinearPrecision::Int8,
        ] {
            if matches!(precision, LinearPrecision::Fp16 | LinearPrecision::Int8)
                && !device.supports_tensor_ops()
            {
                continue;
            }

            let found = Array::linear_quantized(
                &device,
                &packed,
                &scales,
                &weight,
                rows,
                cols,
                outputs,
                precision,
                Finish::default(),
            )
            .unwrap()
            .to_f32()
            .unwrap();
            let largest = expected.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            for (index, &want) in expected.iter().enumerate() {
                assert!(
                    (found[index] - want).abs() <= largest * 2e-3,
                    "{precision:?} at {index}: {} against {want}",
                    found[index]
                );
            }
        }
    }

    #[test]
    fn tensor_ops_match_independent_quantized_products() {
        use mmh3_core::numeric::f16_to_f32;
        let device = Device::new().unwrap();
        if !device.supports_tensor_ops() {
            return;
        }

        for (rows, outputs, cols) in [(3, 5, 37), (65, 73, 257), (3, 7, 5376)] {
            let input: Vec<f32> = (0..rows * cols)
                .map(|i| {
                    let r = i / cols;
                    if r == 0 {
                        0.0
                    } else {
                        let range = if r == 1 { 1e8 } else { 1e-8 };
                        (((i * 19 + 7) % 997) as f32 - 498.0) / 498.0 * range
                    }
                })
                .collect();
            let weights: Vec<i8> = (0..outputs * cols)
                .map(|i| ((i * 29 % 256) as i32 - 128) as i8)
                .collect();
            let bytes: Vec<u8> = weights.iter().map(|&v| v as u8).collect();
            let weight = device.alloc(bytes.len(), Some(&bytes)).unwrap();
            let x = Array::from_f32(&device, rows, cols, &input).unwrap();

            for precision in [
                LinearPrecision::Fp16,
                LinearPrecision::Int8,
                LinearPrecision::MpsFp16,
            ] {
                let actual = x
                    .linear_int8(&weight, outputs, precision, Finish::default())
                    .unwrap()
                    .to_f32()
                    .unwrap();
                let mut error = 0.0;
                let mut norm = 0.0;
                for r in 0..rows {
                    let maximum = input[r * cols..(r + 1) * cols]
                        .iter()
                        .fold(0.0f32, |a, v| a.max(v.abs()));
                    let scale = if maximum == 0.0 { 1.0 } else { maximum };
                    for n in 0..outputs {
                        let mut expected = 0.0f64;
                        let mut reference = 0.0f64;
                        let mut magnitude = 0.0f64;
                        for k in 0..cols {
                            let normalized = input[r * cols + k] / scale;
                            let q = if precision == LinearPrecision::Int8 {
                                (normalized * 127.0).clamp(-127.0, 127.0).round_ties_even()
                            } else {
                                f16_to_f32(f32_to_f16(normalized))
                            };

                            let term = q as f64 * weights[n * cols + k] as f64;
                            expected += term;
                            magnitude += term.abs();
                            reference += input[r * cols + k] as f64 * weights[n * cols + k] as f64;
                        }

                        let multiplier = if precision == LinearPrecision::Int8 {
                            scale / 127.0
                        } else {
                            scale
                        };

                        expected *= multiplier as f64;
                        magnitude *= multiplier as f64;
                        let value = actual[r * outputs + n] as f64;
                        assert!(value.is_finite());
                        assert!(
                            (value - expected).abs() <= magnitude * 3e-6 + 1e-15,
                            "{precision:?} [{rows},{outputs},{cols}] [{r},{n}]: {value} != {expected}"
                        );
                        error += (value - reference).powi(2);
                        norm += reference.powi(2);
                    }
                }

                let relative = (error / norm).sqrt();
                eprintln!("{precision:?} [{rows},{outputs},{cols}]: relative L2 {relative:.6}");
                assert!(
                    relative
                        < if precision == LinearPrecision::Int8 {
                            0.02
                        } else {
                            0.001
                        }
                );
            }
        }
    }

    /// The INT8 product's finish, which runs on its registers: the outputs' scales, a bias, an
    /// addend and a LoRA of a rank that does not fill a fragment, over tiles its edges cut.
    #[test]
    fn the_int8_product_finishes_as_the_host_would() {
        let device = Device::new().unwrap();
        if !device.supports_tensor_ops() {
            return;
        }
        let (rows, outputs, cols, rank) = (150usize, 200usize, 272usize, 20usize);
        let fill = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| ((i * seed + 7) % 89) as f32 / 44.0 - 1.0)
                .collect()
        };
        let x = Array::from_f32(&device, rows, cols, &fill(rows * cols, 31)).unwrap();
        let bytes: Vec<u8> = (0..outputs * cols).map(|i| (i * 37 % 251) as u8).collect();
        let weight = device.alloc(bytes.len(), Some(&bytes)).unwrap();
        let plain = x
            .linear_int8(&weight, outputs, LinearPrecision::Int8, Finish::default())
            .unwrap()
            .to_f32()
            .unwrap();

        let (output_scales, bias) = (fill(outputs, 13), fill(outputs, 11));
        let (addend, mid, up) = (
            fill(rows * outputs, 17),
            fill(rows * rank, 19),
            fill(outputs * rank, 23),
        );
        let upload =
            |values: &[f32], r: usize, c: usize| Array::from_f32(&device, r, c, values).unwrap();
        let up_bytes: Vec<u8> = up
            .iter()
            .flat_map(|&v| f32_to_f16(v).to_le_bytes())
            .collect();
        let up_buffer = device.alloc(up_bytes.len(), Some(&up_bytes)).unwrap();
        let (scales_array, bias_array) = (
            upload(&output_scales, 1, outputs),
            upload(&bias, 1, outputs),
        );
        let finished = x
            .linear_int8(
                &weight,
                outputs,
                LinearPrecision::Int8,
                Finish {
                    scales: Some(&scales_array),
                    bias: Some(&bias_array),
                    addend: Some(upload(&addend, rows, outputs)),
                    lora: Some(Lora {
                        mid: upload(&mid, rows, rank),
                        up: &up_buffer,
                    }),
                    swiglu: false,
                },
            )
            .unwrap()
            .to_f32()
            .unwrap();

        let half = |v: f32| mmh3_core::numeric::f16_to_f32(f32_to_f16(v));
        let mut worst = 0.0f32;
        for r in 0..rows {
            for n in 0..outputs {
                let lora: f32 = (0..rank)
                    .map(|k| mid[r * rank + k] * half(up[n * rank + k]))
                    .sum();
                let expected = plain[r * outputs + n] * output_scales[n]
                    + bias[n]
                    + lora
                    + addend[r * outputs + n];
                worst = worst
                    .max((finished[r * outputs + n] - expected).abs() / expected.abs().max(1.0));
            }
        }
        // The LoRA's FP32 products on the matrix units round the mantissas of `mid` about as
        // FP16 does, though not its range.
        assert!(worst < 2e-3, "{worst}");
    }

    /// The INT8 product's tiles are 128 rows of eight SIMD groups, so rows past the first 64 of
    /// a tile are another group's. A product that ran on too few groups left them unwritten, and
    /// every smaller test here fits in one group's rows.
    #[test]
    fn the_int8_product_covers_whole_tiles() {
        let device = Device::new().unwrap();
        if !device.supports_tensor_ops() {
            return;
        }
        let (rows, outputs, cols) = (300usize, 384usize, 512usize);
        let values: Vec<f32> = (0..rows * cols)
            .map(|i| ((i * 7919 % 2001) as f32) / 1000.0 - 1.0)
            .collect();
        let x = Array::from_f32(&device, rows, cols, &values).unwrap();
        let bytes: Vec<u8> = (0..outputs * cols).map(|i| (i * 131 % 251) as u8).collect();
        let weight = device.alloc(bytes.len(), Some(&bytes)).unwrap();
        let product = |precision| {
            x.linear_int8(&weight, outputs, precision, Finish::default())
                .unwrap()
                .to_f32()
                .unwrap()
        };
        let (int8, fp16) = (
            product(LinearPrecision::Int8),
            product(LinearPrecision::Fp16),
        );
        let largest = fp16.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let worst = int8
            .iter()
            .zip(&fp16)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(worst <= largest * 0.02, "{worst} of {largest}");
    }

    #[test]
    fn packed_products_match_dense_across_partial_slabs() {
        let device = Device::new().unwrap();
        // More than 64 encoders with one-row slabs crosses a batch boundary.
        let (rows, outputs, cols) = (7, 73, 37);
        let values: Vec<_> = (0..outputs * cols).map(|i| (i % 17) as f32 - 8.0).collect();
        let input: Vec<_> = (0..rows * cols).map(|i| (i % 13) as f32 / 16.0).collect();
        let x = Array::from_f32(&device, rows, cols, &input).unwrap();
        let dense = Array::from_f32(&device, outputs, cols, &values).unwrap();
        let expected = x.linear(&dense).unwrap().to_f32().unwrap();

        for dtype in [DType::F16, DType::BF16, DType::I8] {
            let bytes: Vec<u8> = match dtype {
                DType::F16 => values
                    .iter()
                    .flat_map(|&v| f32_to_f16(v).to_ne_bytes())
                    .collect(),
                DType::BF16 => values
                    .iter()
                    .flat_map(|&v| f32_to_bf16(v).to_ne_bytes())
                    .collect(),
                _ => values.iter().map(|&v| v as i8 as u8).collect(),
            };

            let weight = device.alloc(bytes.len(), Some(&bytes)).unwrap();
            for slab in [1, 4, 13, 32] {
                let actual = x
                    .linear_packed_slab(&weight, outputs, dtype, slab)
                    .unwrap()
                    .to_f32()
                    .unwrap();
                assert_eq!(actual, expected, "{dtype:?}, slab={slab}");
            }
        }
    }
}

#[cfg(test)]
mod ace_scan_tests {
    use super::*;

    #[test]
    fn decode_qk_matches_separate_ops() -> Result<()> {
        let device = Device::new()?;
        let make = |rows, cols, seed| {
            let host: Vec<_> = (0..rows * cols)
                .map(|i| ((i * seed % 1979usize) as f32 - 859.0) / 129.0)
                .collect();
            Array::from_f32(&device, rows, cols, &host)
        };
        let q_gain = make(1, 256, 7usize)?;
        let k_gain = make(1, 256, 31)?;
        for rows in [1, 2, 447, 941] {
            let qg = make(rows, 8 * 512, 89)?;
            let key = make(rows, 2 * 256, 127)?;
            let angles = make(rows, 32, 91)?;
            let (q, k, gate) = qg.decode_qk_256(&key, &q_gain, &k_gain, &angles)?;
            let (raw, g) = qg.deinterleave_qg(8, 256)?;
            assert_eq!(gate.to_f32()?, g.sigmoid()?.to_f32()?);
            for (a, b, gain, heads) in [(q, raw, &q_gain, 8), (k, key, &k_gain, 2)] {
                let expected = b.reshape(rows * heads, 256)?.norm(gain, 1e-6, false)?
                    .reshape(rows, heads * 256)?.rope(heads, &angles)?;
                for (x, y) in a.to_f32()?.iter().zip(expected.to_f32()?) {
                    assert_eq!(x.to_bits(), y.to_bits());
                }
            }
        }
        Ok(())
    }

    #[test]
    fn shared_rotation_matches_separate_tensor_products() -> Result<()> {
        let device = Device::new()?;
        if !device.supports_tensor_ops() {
            return Ok(());
        }
        let input = Array::from_f32(
            &device,
            131,
            256,
            &(0..131 * 256)
                .map(|i| (i % 17) as f32 - 8.0)
                .collect::<Vec<_>>(),
        )?;
        let weights = |rows| {
            device.buffer_from_bytes(&(0..rows * 256).map(|i| (i * 47) as u8).collect::<Vec<_>>())
        };
        let w1 = weights(128)?;
        let w2 = weights(64)?;
        let s1 = Array::from_f32(&device, 1, 128, &[0.07; 128])?;
        let s2 = Array::from_f32(&device, 1, 64, &[0.08; 64])?;
        let (a, b) = input.linear_convrot_pair((&w1, &s1, 128), (&w2, &s2, 64))?;
        let [q, k, v] = input.linear_convrot_group([
            (&w1, &s1, 128), (&w2, &s2, 64), (&w1, &s1, 128)
        ])?;
        assert_eq!(q.to_f32()?, a.to_f32()?);
        assert_eq!(k.to_f32()?, b.to_f32()?);
        assert_eq!(v.to_f32()?, a.to_f32()?);
        for (out, w, scale) in [(a, &w1, &s1), (b, &w2, &s2)] {
            let expected =
                input.linear_convrot(w, scale, None, scale.len(), LinearPrecision::Int8)?;
            for (x, y) in out.to_f32()?.into_iter().zip(expected.to_f32()?) {
                assert_eq!(x.to_bits(), y.to_bits());
            }
        }
        Ok(())
    }

    #[test]
    fn scaled_suffix_preserves_refiner_rounding() -> Result<()> {
        let device = Device::new()?;
        let array = |n, seed: usize| Array::from_f32(&device, n, 2048, &(0..n * 2048)
            .map(|i| ((i * seed % 1979) as f32 - 859.0) / 129.0).collect::<Vec<_>>());
        let x = array(447, 89)?;
        let scale = array(1, 7)?;
        let update = array(256, 31)?;
        let expected = x.add(&Array::concat(&[
            Array::zeros(&device, 191, 2048)?, update.mul(&scale)?
        ], false)?)?;
        let actual = x.add_scaled_suffix(&update, &scale)?;
        for (a, b) in actual.to_f32()?.iter().zip(expected.to_f32()?) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        Ok(())
    }

    #[test]
    fn residual_pack_matches_separate_passes() -> Result<()> {
        let device = Device::new()?;
        let input = |rows: usize, seed: usize| {
            let host: Vec<_> = (0..rows * 2048)
                .map(|i| ((i * seed % 2003) as f32 - 991.0) / 127.0)
                .collect();
            Array::from_f32(&device, rows, 2048, &host)
        };
        let gain = input(1, 31)?;
        for rows in [1, 127, 447] {
            let (x, delta) = if rows == 1 {
                (Array::zeros(&device, 1, 2048)?, Array::zeros(&device, 1, 2048)?)
            } else {
                (input(rows, 67)?, input(rows, 73)?)
            };
            let (stream, normed) = x.add_rms(&delta, &gain, 1e-6)?;
            let reference = normed.pack(Packing::Rotate, LinearPrecision::Int8)?;
            let (actual, packed) = x.add_rms_pack_2048(&delta, &gain, 1e-6)?;
            assert_eq!(actual.to_f32()?, stream.to_f32()?);
            assert_eq!(packed.scales.to_f32()?, reference.scales.to_f32()?);
            assert_eq!(packed.buffer.to_bytes()?, reference.buffer.to_bytes()?);
        }
        Ok(())
    }

    #[test]
    fn pack_matches_separate_add_and_concat() {
        let device = Device::new().unwrap();
        let make = |rows, cols, offset| {
            let data: Vec<_> = (0..rows * cols).map(|i| (i as f32 - offset) / 17.0).collect();
            Array::from_f32(&device, rows, cols, &data).unwrap()
        };
        let prefix = make(5, 37, 20.0);
        let time = make(1, 37, 9.0);
        let input = make(11, 37, 87.0);
        let music = make(11, 37, 66.0);
        let packed = input.dit_pack(&prefix, &time, &music).unwrap();
        assert!(input.dit_pack(&prefix, &prefix, &music).is_err());
        assert!(input.dit_pack(&prefix, &time, &time).is_err());
        let reference = Array::concat(&[prefix, time, input.add(&music).unwrap()], false).unwrap();
        assert_eq!(packed.shape(), reference.shape());
        assert_eq!(packed.to_f32().unwrap(), reference.to_f32().unwrap());
    }

    #[test]
    fn scan_matches_serial_order_both_directions() -> Result<()> {
        let device = Device::new()?;
        let mut rng = 1234u32;
        let mut make = |rows, cols| {
            let host: Vec<_> = (0..rows * cols)
                .map(|_| {
                    rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                    (rng as i32) as f32 * 4.0e-10
                })
                .collect();
            Array::from_f32(&device, rows, cols, &host)
        };
        let heads = 16;
        let width = heads * 128;
        let conv = make(3 * width, 4)?;
        let bias = make(1, heads)?;
        let decay = Array::from_f32(&device, 1, heads, &vec![-0.25; heads])?;
        let norm = make(1, 128)?;
        for len in [3, 127, 945] {
            let qkv = make(len, 3 * width)?;
            let a = make(len, heads)?;
            let b = make(len, heads)?;
            let z = make(len, width)?;
            for reverse in [false, true] {
                let run = |parallel| {
                    qkv.gdn_scan_impl(
                        &a, &b, &z, &conv, &bias, &decay, &norm, heads, 128, 128, heads, len,
                        reverse, 0, parallel,
                    )
                    .map(|(y, q)| (y, q.unwrap()))
                };
                let (old, old_q) = run(false)?;
                device.synchronize()?;
                let now = std::time::Instant::now();
                let _ = run(false)?;
                device.synchronize()?;
                let serial = now.elapsed();
                let (new, new_q) = run(true)?;
                device.synchronize()?;
                let now = std::time::Instant::now();
                let _ = run(true)?;
                device.synchronize()?;
                eprintln!(
                    "len={len} reverse={reverse} serial={serial:?} parallel={:?}",
                    now.elapsed()
                );
                if len < 200 {
                    for parallel in [false, true] {
                        for start in [1, len] {
                            let (y, q) = qkv.gdn_scan_impl(
                                &a, &b, &z, &conv, &bias, &decay, &norm, heads, 128, 128, heads,
                                len, reverse, start, parallel,
                            )?;
                            assert_eq!(old.to_f32()?, y.to_f32()?);
                            if start == len {
                                assert!(q.is_none());
                            } else {
                                assert_eq!(q.unwrap().to_f32()?, &old_q.to_f32()?[start * width..]);
                            }
                        }
                    }
                }
                for (label, left, right) in [("q", old_q, new_q), ("gated", old, new)] {
                    for (i, (x, y)) in left.to_f32()?.iter().zip(right.to_f32()?).enumerate() {
                        assert_eq!(
                            x.to_bits(),
                            y.to_bits(),
                            "{label} i={i} len={len} reverse={reverse} {x} != {y}"
                        );
                    }
                }
            }
        }
        Ok(())
    }
}
