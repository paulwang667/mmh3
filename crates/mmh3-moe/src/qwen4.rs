//! Qwen4-35B-A3B (`qwen4exp`) text backbone, reference implementation.
//!
//! This module ports the text-only path of HuggingFace's `modeling_qwen4_exp.py` (Apache-2.0)
//! and cross-checks tensor/algorithm details against llama.cpp's `src/models/qwen4exp.cpp` (MIT).
//! All math is f32 with the operation order of the reference, so that a tiny f32 fixture produces
//! bit-identical logits. The routed experts remain on disk and are supplied by `ExpertStream`;
//! nothing here depends on a GPU backend.
//!
//! Scope: Hyper-Connections, RMSNorm variants, GatedDeltaNet (SSM), QSA sparse full attention,
//! sigmoid-gated shared expert MoE, and PLE n-gram embeddings. Vision tower and MTP are out of
//! scope as agreed.

use crate::dequant::{row_bytes, Quant};
use crate::gguf::{GgmlType, GgufSet, TensorInfo};
use crate::model::Qwen4Config;

/// Storage of a dense matrix. Block-quantized matrices keep their GGUF bytes
/// (`[out][in]` quantized rows) and dequantize one row at a time in `matmul`,
/// mirroring mmh3's H3 INT8 handling: the weights stay quantized in memory
/// instead of expanding to f32. On macOS a matrix can instead be resident on
/// the GPU as an f32 `Array`; `matmul` then dispatches to Metal and only the
/// activation is uploaded per call.
#[derive(Clone)]
pub enum MatrixData {
    F32(Vec<f32>),
    Quant { quant: Quant, bytes: Vec<u8> },
    #[cfg(target_os = "macos")]
    Gpu { device: mmh3_metal::Device, weight: mmh3_metal::ops::Array },
    /// Dense weights kept quantized (Q8_0) in a Metal buffer. On device the
    /// `q8_0_matvec` kernel dequantizes per row, so resident decode avoids
    /// the 4.3 GiB f32 upload of `Gpu` while producing the same values.
    #[cfg(target_os = "macos")]
    GpuQuant {
        device: mmh3_metal::Device,
        weight: mmh3_metal::Buffer,
        rows: usize,
        cols: usize,
    },
    /// Dense weights kept quantized in a CUDA buffer (Linux hybrid path):
    /// `matmul` uploads the activation row, launches the fused block-quant
    /// kernel, and reads the result back, per call. Scratch buffers are
    /// shared behind a mutex (matmul takes `&self`).
    #[cfg(target_os = "linux")]
    CudaQuant {
        buffer: std::sync::Arc<mmh3_cuda::DeviceBuffer>,
        quant: Quant,
        scratch: std::sync::Arc<std::sync::Mutex<CudaScratch>>,
    },
}

/// Per-matrix CUDA scratch (activation in / result out), grown on demand.
#[cfg(target_os = "linux")]
pub struct CudaScratch {
    x: Option<mmh3_cuda::DeviceBuffer>,
    y: Option<mmh3_cuda::DeviceBuffer>,
}

#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn mmh3_cuda_q4k_matvec(w: *const std::ffi::c_void, x: *const f32, y: *mut f32, rows: std::ffi::c_int, cols: std::ffi::c_int, stream: *mut std::ffi::c_void) -> std::ffi::c_int;
    fn mmh3_cuda_q5k_matvec(w: *const std::ffi::c_void, x: *const f32, y: *mut f32, rows: std::ffi::c_int, cols: std::ffi::c_int, stream: *mut std::ffi::c_void) -> std::ffi::c_int;
    fn mmh3_cuda_q6k_matvec(w: *const std::ffi::c_void, x: *const f32, y: *mut f32, rows: std::ffi::c_int, cols: std::ffi::c_int, stream: *mut std::ffi::c_void) -> std::ffi::c_int;
    fn mmh3_cuda_q8_0_matvec(w: *const std::ffi::c_void, x: *const f32, y: *mut f32, rows: std::ffi::c_int, cols: std::ffi::c_int, stream: *mut std::ffi::c_void) -> std::ffi::c_int;
    fn mmh3_cuda_f32_matvec(w: *const f32, x: *const f32, y: *mut f32, rows: std::ffi::c_int, cols: std::ffi::c_int, stream: *mut std::ffi::c_void) -> std::ffi::c_int;
}

/// Cumulative CPU SSM forward time (ns), for `MMH3_TIMING` reports.
pub static SSM_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Cumulative GPU matmul time (ns) and call count, for `MMH3_TIMING` reports.
pub static GPU_MATMUL_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static GPU_MATMUL_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

impl std::fmt::Debug for MatrixData {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::F32(v) => write!(f, "F32({} values)", v.len()),
            Self::Quant { quant, bytes } => write!(f, "Quant({quant:?}, {} bytes)", bytes.len()),
            #[cfg(target_os = "macos")]
            Self::Gpu { weight, .. } => write!(f, "Gpu({}x{})", weight.shape()[0], weight.shape()[1]),
            #[cfg(target_os = "macos")]
            Self::GpuQuant { rows, cols, .. } => write!(f, "GpuQuant({rows}x{cols})"),
            #[cfg(target_os = "linux")]
            Self::CudaQuant { quant, .. } => write!(f, "CudaQuant({quant:?})"),
        }
    }
}

/// One dense matrix in row-major `[out][in]` order. `rows` is the output
/// dimension, `cols` the input dimension.
#[derive(Clone, Debug)]
pub struct Matrix {
    pub rows: usize,
    pub cols: usize,
    pub data: MatrixData,
}

/// Minimum elements (rows x cols x tokens) for parallel matmul rows.
/// Below this, thread spawn overhead exceeds the streaming win.
const PAR_MIN_ELEMS: usize = 1 << 20;

fn par_threads() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1))
}

/// Dot product with four partial sums (breaks the FP reduction chain so the
/// loop pipelines instead of serializing on one accumulator).
pub(crate) fn dot_f32(row: &[f32], xv: &[f32]) -> f32 {
    let mut p = [0.0f32; 4];
    let mut chunks = row.chunks_exact(4).zip(xv.chunks_exact(4));
    for (a4, b4) in &mut chunks {
        p[0] += a4[0] * b4[0];
        p[1] += a4[1] * b4[1];
        p[2] += a4[2] * b4[2];
        p[3] += a4[3] * b4[3];
    }
    let mut sum = (p[0] + p[1]) + (p[2] + p[3]);
    let done = row.len() / 4 * 4;
    for (a, b) in row[done..].iter().zip(xv[done..].iter()) {
        sum += a * b;
    }
    sum
}

impl Matrix {
    pub fn new(rows: usize, cols: usize, data: Vec<f32>) -> Result<Self, String> {
        if data.len() != rows * cols {
            return Err(format!("matrix {rows}x{cols} needs {} values, got {}", rows * cols, data.len()));
        }
        Ok(Self { rows, cols, data: MatrixData::F32(data) })
    }

    /// Build a lazily dequantized matrix from GGUF `[in, out]` bytes. `bytes`
    /// holds `output` quantized rows of `input` values each.
    pub fn from_quant(quant: Quant, bytes: Vec<u8>, input: usize, output: usize) -> Result<Self, String> {
        let per_row = row_bytes(quant, input)
            .ok_or("the quantized input width is not block-aligned")?;
        if bytes.len() != per_row * output {
            return Err(format!(
                "a {quant:?} matrix of {input}x{output} needs {} bytes, got {}",
                per_row * output, bytes.len()
            ));
        }
        Ok(Self { rows: output, cols: input, data: MatrixData::Quant { quant, bytes } })
    }

    /// `out = self * x` where `x` has shape `[cols, tokens]`. Quantized rows
    /// use the fused dequantize+dot kernel (see `Quant::dot_row`); per-row
    /// accumulation order matches the F32 path up to the documented
    /// partial-sum reassociation.
    pub fn matmul(&self, x: &[f32], tokens: usize) -> Result<Vec<f32>, String> {
        if x.len() != self.cols * tokens {
            return Err(format!(
                "matmul input has {} values, expected {} ({} cols x {tokens} tokens)",
                x.len(), self.cols * tokens, self.cols
            ));
        }
        let mut out = vec![0.0f32; self.rows * tokens];
        match &self.data {
            MatrixData::F32(data) => {
                let threads = if tokens * self.rows * self.cols >= PAR_MIN_ELEMS {
                    par_threads()
                } else {
                    1
                };
                let cols = self.cols;
                for t in 0..tokens {
                    let xv = &x[t * cols..(t + 1) * cols];
                    let ov = &mut out[t * self.rows..(t + 1) * self.rows];
                    if threads <= 1 {
                        for (r, o) in ov.iter_mut().enumerate() {
                            *o = dot_f32(&data[r * cols..(r + 1) * cols], xv);
                        }
                    } else {
                        // Rows are independent: split across cores so the
                        // weight stream saturates DRAM bandwidth instead of
                        // one core's load throughput. Per-row accumulation
                        // order is unchanged, so results are identical.
                        let rows_per = (self.rows + threads - 1) / threads;
                        std::thread::scope(|scope| {
                            for (ci, chunk) in ov.chunks_mut(rows_per).enumerate() {
                                let data: &Vec<f32> = data;
                                scope.spawn(move || {
                                    for (i, o) in chunk.iter_mut().enumerate() {
                                        let r = ci * rows_per + i;
                                        *o = dot_f32(&data[r * cols..(r + 1) * cols], xv);
                                    }
                                });
                            }
                        });
                    }
                }
            }
            MatrixData::Quant { quant, bytes } => {
                let per_row = row_bytes(*quant, self.cols).ok_or("the quantized input width is not block-aligned")?;
                let threads = if tokens * self.rows * self.cols >= PAR_MIN_ELEMS {
                    par_threads()
                } else {
                    1
                };
                let cols = self.cols;
                let rows = self.rows;
                for t in 0..tokens {
                    let xv = &x[t * cols..(t + 1) * cols];
                    let ov = &mut out[t * rows..(t + 1) * rows];
                    if threads <= 1 {
                        for r in 0..rows {
                            let start = r * per_row;
                            ov[r] = quant.dot_row(&bytes[start..start + per_row], xv)?;
                        }
                    } else {
                        let rows_per = (rows + threads - 1) / threads;
                        std::thread::scope(|scope| {
                            for (ci, chunk) in ov.chunks_mut(rows_per).enumerate() {
                                let quant = *quant;
                                let bytes: &Vec<u8> = bytes;
                                scope.spawn(move || {
                                    for (i, o) in chunk.iter_mut().enumerate() {
                                        let r = ci * rows_per + i;
                                        let start = r * per_row;
                                        *o = quant.dot_row(&bytes[start..start + per_row], xv)
                                            .expect("dot_row prevalidated by per_row");
                                    }
                                });
                            }
                        });
                    }
                }
            }
            #[cfg(target_os = "linux")]
            MatrixData::CudaQuant { buffer, quant, scratch } => {
                // Hybrid dense path: per-token-row upload + fused kernel +
                // readback on the default stream. Launch/sync latency bounds
                // this (~15-30us per call); weights never leave the device.
                let started = std::time::Instant::now();
                let err = |e: mmh3_cuda::CudaError| e.to_string();
                let mut guard = scratch.lock().unwrap();
                let x_bytes = self.cols * std::mem::size_of::<f32>();
                let y_bytes = self.rows * std::mem::size_of::<f32>();
                if guard.x.as_ref().map_or(true, |b| b.bytes() != x_bytes) {
                    guard.x = Some(mmh3_cuda::DeviceBuffer::new(x_bytes).map_err(err)?);
                }
                if guard.y.as_ref().map_or(true, |b| b.bytes() != y_bytes) {
                    guard.y = Some(mmh3_cuda::DeviceBuffer::new(y_bytes).map_err(err)?);
                }
                let CudaScratch { x: xbuf, y: ybuf } = &mut *guard;
                let xbuf = xbuf.as_mut().unwrap();
                let ybuf = ybuf.as_mut().unwrap();
                let w_ptr = buffer.pointer().cast::<f32>();
                let x_ptr = xbuf.pointer().cast::<f32>();
                let y_ptr = ybuf.pointer().cast::<f32>();
                for t in 0..tokens {
                    let row = &x[t * self.cols..(t + 1) * self.cols];
                    let row_bytes = unsafe {
                        std::slice::from_raw_parts(row.as_ptr().cast::<u8>(), row.len() * 4)
                    };
                    xbuf.copy_from_host(row_bytes).map_err(err)?;
                    let code = unsafe {
                        match *quant {
                            Quant::Q4K => mmh3_cuda_q4k_matvec(w_ptr.cast(), x_ptr, y_ptr, self.rows as std::ffi::c_int, self.cols as std::ffi::c_int, std::ptr::null_mut()),
                            Quant::Q5K => mmh3_cuda_q5k_matvec(w_ptr.cast(), x_ptr, y_ptr, self.rows as std::ffi::c_int, self.cols as std::ffi::c_int, std::ptr::null_mut()),
                            Quant::Q6K => mmh3_cuda_q6k_matvec(w_ptr.cast(), x_ptr, y_ptr, self.rows as std::ffi::c_int, self.cols as std::ffi::c_int, std::ptr::null_mut()),
                            Quant::Q8_0 => mmh3_cuda_q8_0_matvec(w_ptr.cast(), x_ptr, y_ptr, self.rows as std::ffi::c_int, self.cols as std::ffi::c_int, std::ptr::null_mut()),
                            Quant::F32 => mmh3_cuda_f32_matvec(w_ptr, x_ptr, y_ptr, self.rows as std::ffi::c_int, self.cols as std::ffi::c_int, std::ptr::null_mut()),
                            _ => return Err("CudaQuant holds an unsupported quant".into()),
                        }
                    };
                    mmh3_cuda::check(code).map_err(err)?;
                    let out_row = unsafe {
                        std::slice::from_raw_parts_mut(
                            out[t * self.rows..(t + 1) * self.rows].as_mut_ptr().cast::<u8>(),
                            self.rows * 4,
                        )
                    };
                    ybuf.copy_to_host(out_row).map_err(err)?;
                }
                GPU_MATMUL_NS.fetch_add(started.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                GPU_MATMUL_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            #[cfg(target_os = "macos")]
            MatrixData::Gpu { device, weight } => {
                let started = std::time::Instant::now();
                let xa = mmh3_metal::ops::Array::from_f32(device, tokens, self.cols, x)
                    .map_err(|e| e.to_string())?;
                let y = xa.linear(weight).map_err(|e| e.to_string())?;
                let vals = y.to_f32().map_err(|e| e.to_string())?;
                out.copy_from_slice(&vals);
                GPU_MATMUL_NS.fetch_add(started.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                GPU_MATMUL_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            #[cfg(target_os = "macos")]
            MatrixData::GpuQuant { device, weight, rows: grows, cols: gcols } => {
                // CPU-math callers on a GPU-resident matrix (e.g. a model
                // uploaded with `to_gpu` then run through `forward`): run the
                // fused Q8_0 kernel per token row. The kernel is single-row,
                // so multi-token inputs loop here (each row syncs on
                // readback, like the f32 Gpu arm did).
                let started = std::time::Instant::now();
                for t in 0..tokens {
                    let xa = mmh3_metal::ops::Array::from_f32(
                        device, 1, self.cols, &x[t * self.cols..(t + 1) * self.cols],
                    ).map_err(|e| e.to_string())?;
                    let y = xa.linear_q8_0(weight, *grows, *gcols).map_err(|e| e.to_string())?;
                    let vals = y.to_f32().map_err(|e| e.to_string())?;
                    out[t * self.rows..(t + 1) * self.rows].copy_from_slice(&vals);
                }
                GPU_MATMUL_NS.fetch_add(started.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                GPU_MATMUL_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
        Ok(out)
    }

    /// One output row, dequantized if needed (embedding lookup).
    pub fn row_vec(&self, index: usize) -> Result<Vec<f32>, String> {
        if index >= self.rows {
            return Err(format!("row {index} is outside a {}-row matrix", self.rows));
        }
        match &self.data {
            MatrixData::F32(data) => Ok(data[index * self.cols..(index + 1) * self.cols].to_vec()),
            MatrixData::Quant { quant, bytes } => {
                let per_row = row_bytes(*quant, self.cols).ok_or("the quantized input width is not block-aligned")?;
                let mut row = vec![0.0f32; self.cols];
                quant.dequantize_row(&bytes[index * per_row..(index + 1) * per_row], self.cols, &mut row)?;
                Ok(row)
            }
            #[cfg(target_os = "linux")]
            MatrixData::CudaQuant { buffer, quant, .. } => {
                let per_row = row_bytes(*quant, self.cols).ok_or("the quantized input width is not block-aligned")?;
                let mut bytes = vec![0u8; per_row];
                buffer.copy_range_to_host(index * per_row, &mut bytes).map_err(|e| e.to_string())?;
                let mut row = vec![0.0f32; self.cols];
                quant.dequantize_row(&bytes, self.cols, &mut row)?;
                Ok(row)
            }
            #[cfg(target_os = "macos")]
            MatrixData::Gpu { weight, .. } => {
                let all = weight.to_f32().map_err(|e| e.to_string())?;
                Ok(all[index * self.cols..(index + 1) * self.cols].to_vec())
            }
            #[cfg(target_os = "macos")]
            MatrixData::GpuQuant { weight, cols, .. } => {
                let per_row = row_bytes(Quant::Q8_0, *cols)
                    .ok_or("the quantized input width is not block-aligned")?;
                let bytes = weight.to_bytes().map_err(|e| e.to_string())?;
                let mut row = vec![0.0f32; *cols];
                Quant::Q8_0.dequantize_row(
                    &bytes[index * per_row..(index + 1) * per_row],
                    *cols,
                    &mut row,
                )?;
                Ok(row)
            }
        }
    }

    /// Split into the first `at` output rows and the rest, preserving storage.
    /// New matrix with `rows` of this matrix in the given order (row gather
    /// for the draft-head vocabulary subset; CPU-stored matrices only).
    pub fn gather_rows(&self, rows: &[usize]) -> Result<Matrix, String> {
        for &r in rows {
            if r >= self.rows {
                return Err(format!("gather row {r} is outside a {}-row matrix", self.rows));
            }
        }
        match &self.data {
            MatrixData::F32(data) => {
                let mut out = Vec::with_capacity(rows.len() * self.cols);
                for &r in rows {
                    out.extend_from_slice(&data[r * self.cols..(r + 1) * self.cols]);
                }
                Matrix::new(rows.len(), self.cols, out)
            }
            MatrixData::Quant { quant, bytes } => {
                let per_row = row_bytes(*quant, self.cols)
                    .ok_or("the quantized input width is not block-aligned")?;
                let mut out = Vec::with_capacity(rows.len() * per_row);
                for &r in rows {
                    out.extend_from_slice(&bytes[r * per_row..(r + 1) * per_row]);
                }
                Matrix::from_quant(*quant, out, self.cols, rows.len())
            }
            #[cfg(target_os = "linux")]
            MatrixData::CudaQuant { .. } => {
                let mut out = Vec::with_capacity(rows.len() * self.cols);
                for &r in rows {
                    out.extend_from_slice(&self.row_vec(r)?);
                }
                Matrix::new(rows.len(), self.cols, out)
            }
            #[cfg(target_os = "macos")]
            MatrixData::Gpu { .. } => Err("gather_rows needs a CPU-stored matrix".into()),
            #[cfg(target_os = "macos")]
            MatrixData::GpuQuant { .. } => Err("gather_rows needs a CPU-stored matrix".into()),
        }
    }

    pub fn split_rows(&self, at: usize) -> Result<(Matrix, Matrix), String> {
        if at > self.rows {
            return Err(format!("split at row {at} exceeds {} rows", self.rows));
        }
        match &self.data {
            MatrixData::F32(data) => Ok((
                Matrix::new(at, self.cols, data[..at * self.cols].to_vec())?,
                Matrix::new(self.rows - at, self.cols, data[at * self.cols..].to_vec())?,
            )),
            MatrixData::Quant { quant, bytes } => {
                let per_row = row_bytes(*quant, self.cols).ok_or("the quantized input width is not block-aligned")?;
                let split = at * per_row;
                Ok((
                    Matrix { rows: at, cols: self.cols, data: MatrixData::Quant { quant: *quant, bytes: bytes[..split].to_vec() } },
                    Matrix { rows: self.rows - at, cols: self.cols, data: MatrixData::Quant { quant: *quant, bytes: bytes[split..].to_vec() } },
                ))
            }
            #[cfg(target_os = "linux")]
            MatrixData::CudaQuant { buffer, quant, .. } => {
                let per_row = row_bytes(*quant, self.cols).ok_or("the quantized input width is not block-aligned")?;
                let mut bytes = vec![0u8; buffer.bytes()];
                buffer.copy_to_host(&mut bytes).map_err(|e| e.to_string())?;
                let split = at * per_row;
                Ok((
                    Matrix { rows: at, cols: self.cols, data: MatrixData::Quant { quant: *quant, bytes: bytes[..split].to_vec() } },
                    Matrix { rows: self.rows - at, cols: self.cols, data: MatrixData::Quant { quant: *quant, bytes: bytes[split..].to_vec() } },
                ))
            }
            #[cfg(target_os = "macos")]
            MatrixData::Gpu { device, weight } => {
                let first = weight.slice(0, at, 0, self.cols).map_err(|e| e.to_string())?;
                let rest = weight.slice(at, self.rows - at, 0, self.cols).map_err(|e| e.to_string())?;
                Ok((
                    Matrix { rows: at, cols: self.cols, data: MatrixData::Gpu { device: device.clone(), weight: first } },
                    Matrix { rows: self.rows - at, cols: self.cols, data: MatrixData::Gpu { device: device.clone(), weight: rest } },
                ))
            }
            #[cfg(target_os = "macos")]
            MatrixData::GpuQuant { .. } => Err("split_rows is not supported on a GPU Q8_0 matrix".into()),
        }
    }

    /// Materialize every value as f32. Only for small matrices (splits, tests).
    pub fn to_f32_values(&self) -> Result<Vec<f32>, String> {
        match &self.data {
            MatrixData::F32(data) => Ok(data.clone()),
            MatrixData::Quant { quant, bytes } => {
                let mut values = vec![0.0f32; self.rows * self.cols];
                quant.dequantize_row(bytes, values.len(), &mut values)?;
                Ok(values)
            }
            #[cfg(target_os = "linux")]
            MatrixData::CudaQuant { buffer, quant, .. } => {
                let mut bytes = vec![0u8; buffer.bytes()];
                buffer.copy_to_host(&mut bytes).map_err(|e| e.to_string())?;
                let mut values = vec![0.0f32; self.rows * self.cols];
                quant.dequantize_row(&bytes, values.len(), &mut values)?;
                Ok(values)
            }
            #[cfg(target_os = "macos")]
            MatrixData::Gpu { weight, .. } => weight.to_f32().map_err(|e| e.to_string()),
            #[cfg(target_os = "macos")]
            MatrixData::GpuQuant { weight, .. } => {
                let bytes = weight.to_bytes().map_err(|e| e.to_string())?;
                let mut values = vec![0.0f32; self.rows * self.cols];
                Quant::Q8_0.dequantize_row(&bytes, values.len(), &mut values)?;
                Ok(values)
            }
        }
    }

    /// Upload this matrix to the GPU as an f32 `Array`, replacing its storage.
    /// `matmul` then dispatches to Metal; other operations fall back to
    /// materializing rows on the CPU.
    #[cfg(target_os = "macos")]
    pub fn to_gpu(&self, device: &mmh3_metal::Device) -> Result<Matrix, String> {
        if matches!(self.data, MatrixData::Gpu { .. } | MatrixData::GpuQuant { .. }) {
            return Ok(self.clone());
        }
        // Q8_0 matrices stay quantized on device: the fused `q8_0_matvec`
        // kernel dequantizes per row, saving ~2.5x resident weight traffic
        // and CPU time versus materializing f32 first.
        if matches!(self.data, MatrixData::Quant { quant: Quant::Q8_0, .. }) {
            return self.to_gpu_quant(device);
        }
        let values = self.to_f32_values()?;
        let weight = mmh3_metal::ops::Array::from_f32(device, self.rows, self.cols, &values)
            .map_err(|e| e.to_string())?;
        Ok(Matrix {
            rows: self.rows,
            cols: self.cols,
            data: MatrixData::Gpu { device: device.clone(), weight },
        })
    }

    /// Upload a CPU-stored matrix to the GPU as GGUF Q8_0 bytes. The
    /// `q8_0_matvec` kernel dequantizes per row on device, cutting resident
    /// weight traffic ~2.5x vs `to_gpu` (f32). Only Q8_0 input is supported;
    /// other formats return an error so the caller can keep the CPU path.
    #[cfg(target_os = "macos")]
    pub fn to_gpu_quant(&self, device: &mmh3_metal::Device) -> Result<Matrix, String> {
        if matches!(self.data, MatrixData::GpuQuant { .. }) {
            return Ok(self.clone());
        }
        let bytes = match &self.data {
            MatrixData::Quant { quant: Quant::Q8_0, bytes } => bytes.clone(),
            _ => return Err("to_gpu_quant needs a Q8_0 stored matrix".into()),
        };
        if self.cols % 32 != 0 {
            return Err("to_gpu_quant needs a 32-aligned input width".into());
        }
        let weight = device.buffer_from_bytes(&bytes).map_err(|e| e.to_string())?;
        Ok(Matrix {
            rows: self.rows,
            cols: self.cols,
            data: MatrixData::GpuQuant { device: device.clone(), weight, rows: self.rows, cols: self.cols },
        })
    }

    /// Upload this matrix to CUDA (Linux hybrid dense path), replacing its
    /// storage. Quantized matrices keep their block bytes on device; F16/BF16
    /// materialize to f32 on the host first. `matmul` then dispatches per
    /// token row with upload + kernel + readback.
    #[cfg(target_os = "linux")]
    pub fn to_cuda(&self) -> Result<Matrix, String> {
        fn upload(rows: usize, cols: usize, quant: Quant, bytes: &[u8]) -> Result<Matrix, String> {
            if std::env::var_os("MMH3_DEBUG_CUDA_ALLOC").is_some() {
                let free = mmh3_cuda::free_bytes().map(|b| b / (1 << 20)).unwrap_or(0);
                eprintln!("[cuda-alloc] {quant:?} {rows}x{cols} {} MiB (free {free} MiB)", bytes.len() / (1 << 20));
            }
            let mut buffer = mmh3_cuda::DeviceBuffer::new(bytes.len()).map_err(|e| e.to_string())?;
            buffer.copy_from_host(bytes).map_err(|e| e.to_string())?;
            Ok(Matrix {
                rows,
                cols,
                data: MatrixData::CudaQuant {
                    buffer: std::sync::Arc::new(buffer),
                    quant,
                    scratch: std::sync::Arc::new(std::sync::Mutex::new(CudaScratch { x: None, y: None })),
                },
            })
        }
        match &self.data {
            MatrixData::CudaQuant { .. } => Ok(self.clone()),
            MatrixData::Quant { quant: Quant::F16 | Quant::Bf16, .. } => {
                let values = self.to_f32_values()?;
                let bytes = unsafe {
                    std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), values.len() * 4)
                };
                upload(self.rows, self.cols, Quant::F32, bytes)
            }
            MatrixData::Quant { quant, bytes } => upload(self.rows, self.cols, *quant, bytes),
            MatrixData::F32(data) => {
                let bytes = unsafe {
                    std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), data.len() * 4)
                };
                upload(self.rows, self.cols, Quant::F32, bytes)
            }
        }
    }

    /// (quant, bytes) ready to upload to CUDA for the resident path.
    /// F16/BF16 materialize to f32; CudaQuant downloads its device bytes.
    #[cfg(target_os = "linux")]
    pub fn upload_source(&self) -> Result<(Quant, Vec<u8>), String> {
        match &self.data {
            MatrixData::Quant { quant: q @ (Quant::F16 | Quant::Bf16), .. } => {
                let values = self.to_f32_values()?;
                let bytes = unsafe {
                    std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), values.len() * 4)
                };
                Ok((Quant::F32, bytes.to_vec()))
            }
            MatrixData::Quant { quant, bytes } => Ok((*quant, bytes.clone())),
            MatrixData::F32(data) => {
                let bytes = unsafe {
                    std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), data.len() * 4)
                };
                Ok((Quant::F32, bytes.to_vec()))
            }
            MatrixData::CudaQuant { buffer, quant, .. } => {
                let mut bytes = vec![0u8; buffer.bytes()];
                buffer.copy_to_host(&mut bytes).map_err(|e| e.to_string())?;
                Ok((*quant, bytes))
            }
        }
    }

    /// Resident matmul: `x` (`[tokens, cols]`) times this GPU-stored weight,
    /// result stays on the device (no readback). Errors on CPU storage.
    #[cfg(target_os = "macos")]
    pub fn matmul_array(&self, x: &mmh3_metal::ops::Array) -> Result<mmh3_metal::ops::Array, String> {
        match &self.data {
            MatrixData::Gpu { weight, .. } => x.linear(weight).map_err(|e| e.to_string()),
            MatrixData::GpuQuant { weight, rows, cols, .. } => {
                x.linear_q8_0(weight, *rows, *cols).map_err(|e| e.to_string())
            }
            _ => Err("resident matmul needs GPU-stored matrices (call to_gpu first)".into()),
        }
    }
}

/// RMSNorm with the reference's `(x * rsqrt(mean(x²)+eps)) * (1 + weight)` order.
/// `group_size` splits the last dimension into independent groups (used by HC norms).
pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32, group_size: Option<usize>) -> Vec<f32> {
    let dim = weight.len();
    assert_eq!(x.len() % dim, 0, "RMSNorm input is not a multiple of the weight size");
    let tokens = x.len() / dim;
    let groups = group_size.unwrap_or(dim);
    assert_eq!(dim % groups, 0);
    let mut out = vec![0.0f32; x.len()];
    for t in 0..tokens {
        let input = &x[t * dim..(t + 1) * dim];
        let output = &mut out[t * dim..(t + 1) * dim];
        for g in 0..(dim / groups) {
            let slice = &input[g * groups..(g + 1) * groups];
            let mean = slice.iter().map(|v| v * v).sum::<f32>() / groups as f32;
            let scale = 1.0 / (mean + eps).sqrt();
            for j in 0..groups {
                let at = g * groups + j;
                output[at] = (slice[j] * scale) * (1.0 + weight[at]);
            }
        }
    }
    out
}

/// RMSNormGated: fp32 reduce, cast to input dtype BEFORE multiplying by the (unfolded) weight,
/// then multiply by the gate activation (sigmoid or silu per config).
pub fn rms_norm_gated(x: &[f32], gate: &[f32], weight: &[f32], eps: f32, silu: bool) -> Vec<f32> {
    let dim = weight.len();
    assert_eq!(x.len() % dim, 0);
    assert_eq!(gate.len(), x.len() / dim);
    let tokens = gate.len();
    let mut out = vec![0.0f32; x.len()];
    for t in 0..tokens {
        let input = &x[t * dim..(t + 1) * dim];
        let mean = input.iter().map(|v| v * v).sum::<f32>() / dim as f32;
        let scale = 1.0 / (mean + eps).sqrt();
        let g = if silu {
            gate[t] / (1.0 + (-gate[t]).exp())
        } else {
            1.0 / (1.0 + (-gate[t]).exp())
        };
        for j in 0..dim {
            let normalized = input[j] * scale;
            // HF casts to input dtype (f32 here) before weight multiplication.
            out[t * dim + j] = (normalized * weight[j]) * g;
        }
    }
    out
}

/// Hyper-Connection mixing. `x` is `[hc*hidden, tokens]`; returns `(mixed[hidden,tokens],
/// inject[hc,tokens])`. Weights are the GGUF tensors `hc_*_norm` (already folded +1),
/// `hc_*_down`, `hc_*_up` and either a separate `hc_*_inject` or a merged
/// `hc_*_down_inject` (down rows first, inject rows last).
#[derive(Clone)]
pub struct HcMixer {
    pub norm: Vec<f32>,   // [hc*hidden], already folded (1 + w)
    pub down: Matrix,     // [lr, hc*hidden]
    pub up: Matrix,       // [hc*hidden, lr]
    pub inject: Matrix,   // [hc, hc*hidden]
}

impl HcMixer {
    pub fn mix(&self, x: &[f32], tokens: usize, hidden: usize, hc: usize, eps: f32) -> Result<(Vec<f32>, Vec<f32>), String> {
        let dim = hidden * hc;
        if x.len() != dim * tokens {
            return Err("HC input has the wrong shape".into());
        }
        // GGUF hc norms are stored folded (1 + w); rms_norm_folded multiplies by the stored gamma.
        let normed = rms_norm_folded(x, &self.norm, eps, Some(hidden));
        let low = self.down.matmul(&normed, tokens)?;
        let low: Vec<f32> = low.into_iter().map(|v| silu(v / hc as f32)).collect();
        let gate = self.up.matmul(&low, tokens)?;
        let inject = self.inject.matmul(&normed, tokens)?;
        let inject: Vec<f32> = inject.into_iter().map(|v| 2.0 / (1.0 + (-v / hc as f32).exp())).collect();
        // mixed = mean over streams of (normed * sigmoid(gate)); sum first, divide last
        // (matching HF's `.mean(dim=-2)` accumulation order).
        let mut mixed = vec![0.0f32; hidden * tokens];
        for t in 0..tokens {
            for s in 0..hc {
                let stream = &normed[(t * hc + s) * hidden..(t * hc + s + 1) * hidden];
                let g = &gate[(t * hc + s) * hidden..(t * hc + s + 1) * hidden];
                for j in 0..hidden {
                    mixed[t * hidden + j] += stream[j] / (1.0 + (-g[j]).exp());
                }
            }
            for j in 0..hidden {
                mixed[t * hidden + j] /= hc as f32;
            }
        }
        Ok((mixed, inject))
    }

    /// GPU-resident twin of [`Self::mix`]: same math, activations stay on
    /// the device. `x` is `[tokens, hc * hidden]`; returns
    /// `(mixed [tokens, hidden], inject [tokens, hc])`.
    #[cfg(target_os = "macos")]
    pub fn mix_gpu(
        &self,
        x: &mmh3_metal::ops::Array,
        tokens: usize,
        hidden: usize,
        hc: usize,
        eps: f32,
    ) -> Result<(mmh3_metal::ops::Array, mmh3_metal::ops::Array), String> {
        use mmh3_metal::ops::Array;
        let dim = hidden * hc;
        let [xr, xc] = x.shape();
        if xr != tokens || xc != dim {
            return Err("HC GPU input has the wrong shape".into());
        }
        let err = |e: mmh3_metal::Error| e.to_string();
        let norm_w = Array::from_f32(x.device(), 1, dim, &self.norm).map_err(err)?;
        let normed = x
            .reshape(tokens * hc, hidden)
            .and_then(|v| v.grouped_norm(&norm_w, hc, eps))
            .and_then(|v| v.reshape(tokens, dim))
            .map_err(err)?;
        let low = self
            .down
            .matmul_array(&normed)?
            .unary(0, 1.0 / hc as f32)
            .and_then(|v| v.unary(1, 1.0))
            .map_err(err)?;
        let gate = self.up.matmul_array(&low)?.sigmoid().map_err(err)?;
        let gated = normed.mul(&gate).map_err(err)?;
        let mixed = gated.hc_mean(hc).map_err(err)?;
        let inject = self
            .inject
            .matmul_array(&normed)?
            .unary(0, 1.0 / hc as f32)
            .and_then(|v| v.sigmoid())
            .and_then(|v| v.unary(0, 2.0))
            .map_err(err)?;
        Ok((mixed, inject))
    }

    /// GPU twin of [`Self::combine`]: `residual[t, s, j] += out[t, j] * inject[t, s]`
    /// in place on the device buffer.
    #[cfg(target_os = "macos")]
    pub fn combine_gpu(
        residual: &mmh3_metal::ops::Array,
        out: &mmh3_metal::ops::Array,
        inject: &mmh3_metal::ops::Array,
        hc: usize,
    ) -> Result<(), String> {
        residual
            .hc_combine_into(out, inject, hc)
            .map_err(|e| e.to_string())
    }

    /// Upload the projection matrices to the GPU (norm stays on the CPU).
    #[cfg(target_os = "macos")]
    pub fn to_gpu(&mut self, device: &mmh3_metal::Device) -> Result<(), String> {
        self.down = self.down.to_gpu(device)?;
        self.up = self.up.to_gpu(device)?;
        self.inject = self.inject.to_gpu(device)?;
        Ok(())
    }

    #[cfg(target_os = "linux")]
    pub fn to_cuda(&mut self) -> Result<(), String> {
        self.down = self.down.to_cuda()?;
        self.up = self.up.to_cuda()?;
        self.inject = self.inject.to_cuda()?;
        Ok(())
    }

    /// `residual = residual + einsum(block_out, inject)` with `inject` centred on 1.
    pub fn combine(residual: &mut [f32], block_out: &[f32], inject: &[f32], hidden: usize, hc: usize, tokens: usize) {
        for t in 0..tokens {
            for s in 0..hc {
                let stream = &mut residual[(t * hc + s) * hidden..(t * hc + s + 1) * hidden];
                let w = inject[t * hc + s];
                for j in 0..hidden {
                    stream[j] += block_out[t * hidden + j] * w;
                }
            }
        }
    }
}

pub(crate) fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Load a plain f32 vector from a GGUF tensor.
pub fn load_vector(set: &GgufSet, name: &str) -> Result<Vec<f32>, String> {
    let info = set.tensor(name).ok_or_else(|| format!("missing weight {name}"))?;
    let bytes = set.read_tensor(info).map_err(|e| format!("{name}: {e}"))?;
    let count = info.elements() as usize;
    let mut values = vec![0.0f32; count];
    let quant = info.dtype.quant().ok_or_else(|| format!("{name}: unsupported type"))?;
    quant.dequantize_row(&bytes, count, &mut values).map_err(|e| format!("{name}: {e}"))?;
    Ok(values)
}

// ---------------------------------------------------------------------------
// GatedDeltaNet (SSM layers)
// ---------------------------------------------------------------------------

/// Recurrent state of one SSM layer: `[num_v_heads, key_dim, value_dim]` fp32.
#[derive(Clone, Debug)]
pub struct SsmState {
    pub heads: usize,
    pub key_dim: usize,
    pub value_dim: usize,
    pub data: Vec<f32>,
}

impl SsmState {
    pub fn zero(heads: usize, key_dim: usize, value_dim: usize) -> Self {
        Self { heads, key_dim, value_dim, data: vec![0.0; heads * key_dim * value_dim] }
    }
    fn head(&self, h: usize) -> &[f32] {
        &self.data[h * self.key_dim * self.value_dim..(h + 1) * self.key_dim * self.value_dim]
    }
    fn head_mut(&mut self, h: usize) -> &mut [f32] {
        &mut self.data[h * self.key_dim * self.value_dim..(h + 1) * self.key_dim * self.value_dim]
    }
}

/// Depthwise causal conv with dilation, keeping the last `kernel-1` steps of state.
/// Input `x` is `[channels, tokens]`; output has the same shape.
pub fn causal_conv1d(x: &[f32], weight: &[f32], channels: usize, tokens: usize, kernel: usize, dilation: usize, state: Option<&[f32]>) -> (Vec<f32>, Vec<f32>) {
    // state holds (kernel-1)*dilation previous values per channel, most recent last.
    let state_len = (kernel - 1) * dilation;
    let mut next_state = vec![0.0f32; channels * state_len];
    if let Some(prev) = state {
        // Shift the previous window left by `tokens`, append the new input.
        let keep = state_len.saturating_sub(tokens);
        for c in 0..channels {
            let src = &prev[c * state_len..(c + 1) * state_len];
            let dst = &mut next_state[c * state_len..(c + 1) * state_len];
            if keep > 0 {
                dst[..keep].copy_from_slice(&src[tokens.min(state_len)..]);
            }
        }
    }
    let mut out = vec![0.0f32; channels * tokens];
    for t in 0..tokens {
        for c in 0..channels {
            let mut sum = 0.0f32;
            for k in 0..kernel {
                // delayed tap: position t - (kernel-1-k)*dilation
                let delay = (kernel - 1 - k) * dilation;
                let value = if t >= delay {
                    x[(t - delay) * channels + c]
                } else {
                    let idx = state_len - delay + t;
                    if idx < state_len && state.is_some() {
                        state.unwrap()[c * state_len + idx]
                    } else {
                        0.0
                    }
                };
                sum += value * weight[c * kernel + k];
            }
            // causal_conv1d_fn applies silu to the convolution output.
            out[t * channels + c] = silu(sum);
        }
        for c in 0..channels {
            let age = tokens - 1 - t;
            if age < state_len {
                let slot = state_len - 1 - age;
                next_state[c * state_len + slot] = x[t * channels + c];
            }
        }
    }
    (out, next_state)
}

/// L2 normalise each vector of length `dim` in-place (fp32, eps 1e-6).
fn l2norm_rows(x: &mut [f32], dim: usize) {
    for row in x.chunks_exact_mut(dim) {
        let norm = (row.iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt().recip();
        for v in row {
            *v *= norm;
        }
    }
}

/// The recurrent (token-by-token) delta rule. Returns outputs `[tokens, heads, value_dim]` and
/// the updated state. This is the exact operation order of HF's `torch_recurrent_gated_delta_rule`.
pub fn delta_rule_recurrent(
    q: &[f32], k: &[f32], v: &[f32], g: &[f32], beta: &[f32],
    tokens: usize, heads: usize, key_dim: usize, value_dim: usize,
    state: &SsmState,
) -> (Vec<f32>, SsmState) {
    let mut state = state.clone();
    let out = delta_rule_recurrent_mapped(
        q, k, v, g, beta, tokens, heads, heads, key_dim, value_dim, &mut state,
    );
    (out, state)
}

/// Mapped recurrent delta rule: `q`/`k` carry `key_heads` heads and value
/// head `p` reads source head `p % key_heads` (the GGUF->HF head mapping),
/// so the repeated `q_h`/`k_h` materialization is avoided. Updates `state`
/// in place. Arithmetic mirrors [`delta_rule_recurrent`] term for term
/// (normalization factors multiply in the same order), so results match
/// the repeated-heads version bit for bit.
#[allow(clippy::too_many_arguments)]
pub fn delta_rule_recurrent_mapped(
    q: &[f32], k: &[f32], v: &[f32], g: &[f32], beta: &[f32],
    tokens: usize, value_heads: usize, key_heads: usize,
    key_dim: usize, value_dim: usize,
    state: &mut SsmState,
) -> Vec<f32> {
    let scale = 1.0 / (key_dim as f32).sqrt();
    // Per-(token, source-head) L2 normalization factors, computed with the
    // same sequential sum of squares as `l2norm_rows`.
    let norm_of = |x: &[f32]| -> f32 {
        (x.iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt().recip()
    };
    let mut q_norm = Vec::with_capacity(tokens * key_heads);
    let mut k_norm = Vec::with_capacity(tokens * key_heads);
    for t in 0..tokens {
        for sh in 0..key_heads {
            let row = &q[(t * key_heads + sh) * key_dim..(t * key_heads + sh + 1) * key_dim];
            q_norm.push(norm_of(row));
        }
        for sh in 0..key_heads {
            let row = &k[(t * key_heads + sh) * key_dim..(t * key_heads + sh + 1) * key_dim];
            k_norm.push(norm_of(row));
        }
    }
    let mut out = vec![0.0f32; tokens * value_heads * value_dim];
    let mut kv = vec![0.0f32; value_dim];
    let mut deltas = vec![0.0f32; value_dim];
    for t in 0..tokens {
        for p in 0..value_heads {
            let sh = p % key_heads;
            let qsrc = &q[(t * key_heads + sh) * key_dim..(t * key_heads + sh + 1) * key_dim];
            let ksrc = &k[(t * key_heads + sh) * key_dim..(t * key_heads + sh + 1) * key_dim];
            let qn = q_norm[t * key_heads + sh];
            let kn = k_norm[t * key_heads + sh];
            let vh = &v[(t * value_heads + p) * value_dim..(t * value_heads + p + 1) * value_dim];
            let decay = g[t * value_heads + p].exp();
            let beta_t = beta[t * value_heads + p];
            let s = state.head_mut(p);
            for x in s.iter_mut() {
                *x *= decay;
            }
            // Loop nest is j-outer/i-inner (contiguous state rows) instead
            // of i-outer/j-inner: each output element still accumulates over
            // j in ascending order, so results are bit-identical, but the
            // inner loop streams contiguous memory and vectorizes.
            kv.fill(0.0);
            for j in 0..key_dim {
                let kj = ksrc[j] * kn;
                let srow = &s[j * value_dim..(j + 1) * value_dim];
                for i in 0..value_dim {
                    kv[i] += srow[i] * kj;
                }
            }
            for i in 0..value_dim {
                deltas[i] = (vh[i] - kv[i]) * beta_t;
            }
            for j in 0..key_dim {
                let kj = ksrc[j] * kn;
                let srow = &mut s[j * value_dim..(j + 1) * value_dim];
                for i in 0..value_dim {
                    srow[i] += kj * deltas[i];
                }
            }
            let orow = &mut out[(t * value_heads + p) * value_dim..(t * value_heads + p + 1) * value_dim];
            orow.fill(0.0);
            for j in 0..key_dim {
                let qj = (qsrc[j] * qn) * scale;
                let srow = &s[j * value_dim..(j + 1) * value_dim];
                for i in 0..value_dim {
                    orow[i] += srow[i] * qj;
                }
            }
        }
    }
    out
}

/// Solve `L * X = B` where L is unit-lower-triangular with off-diagonal `l` (forward
/// substitution), matching `torch.linalg.solve_triangular(..., lower, unitriangular)`.
fn solve_unit_lower(l: &[f32], n: usize, rhs: &[f32], cols: usize) -> Vec<f32> {
    let mut x = vec![0.0f32; n * cols];
    for i in 0..n {
        for c in 0..cols {
            let mut sum = rhs[i * cols + c];
            for j in 0..i {
                sum -= l[i * n + j] * x[j * cols + c];
            }
            x[i * cols + c] = sum;
        }
    }
    x
}

/// The chunked gated delta rule (HF fallback / FLA `chunk_gated_delta_rule`, chunk=64).
/// This is used for prompts longer than one token; the decode path uses `delta_rule_recurrent`.
pub fn delta_rule_chunk(
    q: &[f32], k: &[f32], v: &[f32], g: &[f32], beta: &[f32],
    tokens: usize, heads: usize, key_dim: usize, value_dim: usize,
    state: &SsmState, chunk_size: usize,
) -> (Vec<f32>, SsmState) {
    const CHUNK: usize = 64;
    let chunk = if chunk_size == 0 { CHUNK } else { chunk_size };
    let mut q = q.to_vec();
    let mut k = k.to_vec();
    l2norm_rows(&mut q, key_dim);
    l2norm_rows(&mut k, key_dim);
    let scale = 1.0 / (key_dim as f32).sqrt();
    for x in &mut q {
        *x *= scale;
    }
    let padded = (tokens + chunk - 1) / chunk * chunk;
    let mut state = state.clone();
    let mut out = vec![0.0f32; tokens * heads * value_dim];

    for h in 0..heads {
        // Gather one head's padded sequences.
        let mut qh = vec![0.0f32; padded * key_dim];
        let mut kh = vec![0.0f32; padded * key_dim];
        let mut vh = vec![0.0f32; padded * value_dim];
        let mut bh = vec![0.0f32; padded];
        let mut gh = vec![0.0f32; padded];
        for t in 0..tokens {
            qh[t * key_dim..(t + 1) * key_dim].copy_from_slice(&q[(t * heads + h) * key_dim..(t * heads + h + 1) * key_dim]);
            kh[t * key_dim..(t + 1) * key_dim].copy_from_slice(&k[(t * heads + h) * key_dim..(t * heads + h + 1) * key_dim]);
            vh[t * value_dim..(t + 1) * value_dim].copy_from_slice(&v[(t * heads + h) * value_dim..(t * heads + h + 1) * value_dim]);
            bh[t] = beta[t * heads + h];
            gh[t] = g[t * heads + h];
        }
        let mut s = state.head(h).to_vec();

        for c in 0..(padded / chunk) {
            let base = c * chunk;
            // cum_decay within the chunk (log space).
            let mut cum = vec![0.0f32; chunk];
            let mut acc = 0.0f32;
            for i in 0..chunk {
                acc += gh[base + i];
                cum[i] = acc;
            }
            let v_beta: Vec<f32> = (0..chunk).flat_map(|i| {
                let b = bh[base + i];
                vh[(base + i) * value_dim..(base + i + 1) * value_dim].iter().map(move |x| x * b)
            }).collect();
            let k_beta: Vec<f32> = (0..chunk).flat_map(|i| {
                let b = bh[base + i];
                kh[(base + i) * key_dim..(base + i + 1) * key_dim].iter().map(move |x| x * b)
            }).collect();
            // ut_system[i,j] = (k_beta_i . key_j) * exp(cum_i - cum_j) for j <= i (lower triangular).
            let mut ut = vec![0.0f32; chunk * chunk];
            let mut intra = vec![0.0f32; chunk * chunk];
            for i in 0..chunk {
                for j in 0..=i {
                    let decay = (cum[i] - cum[j]).exp();
                    let kd = (0..key_dim).map(|x| k_beta[i * key_dim + x] * kh[(base + j) * key_dim + x]).sum::<f32>();
                    ut[i * chunk + j] = kd * decay;
                    let qd = (0..key_dim).map(|x| qh[(base + i) * key_dim + x] * kh[(base + j) * key_dim + x]).sum::<f32>();
                    intra[i * chunk + j] = qd * decay;
                }
            }
            let decayed_k_beta: Vec<f32> = (0..chunk).flat_map(|i| {
                let d = cum[i].exp();
                k_beta[i * key_dim..(i + 1) * key_dim].iter().map(move |x| x * d)
            }).collect();
            // Solve unit-lower systems: new_values (chunk x value_dim), k_cumdecay (chunk x key_dim).
            let new_values = solve_unit_lower(&ut, chunk, &v_beta, value_dim);
            let k_cumdecay = solve_unit_lower(&ut, chunk, &decayed_k_beta, key_dim);
            // Apply cumulative decay to q, and (last - cum) decay to key.
            let mut q_dec = vec![0.0f32; chunk * key_dim];
            let mut k_dec = vec![0.0f32; chunk * key_dim];
            for i in 0..chunk {
                let qd = cum[i].exp();
                let kd = (cum[chunk - 1] - cum[i]).exp();
                for x in 0..key_dim {
                    q_dec[i * key_dim + x] = qh[(base + i) * key_dim + x] * qd;
                    k_dec[i * key_dim + x] = kh[(base + i) * key_dim + x] * kd;
                }
            }
            let chunk_decay = cum[chunk - 1].exp();
            for i in 0..chunk {
                let t = base + i;
                if t >= tokens {
                    continue;
                }
                let mut v_new = vec![0.0f32; value_dim];
                for x in 0..value_dim {
                    let mut predicted = 0.0f32;
                    for j in 0..key_dim {
                        predicted += k_cumdecay[i * key_dim + j] * s[j * value_dim + x];
                    }
                    v_new[x] = new_values[i * value_dim + x] - predicted;
                }
                let mut o = vec![0.0f32; value_dim];
                for x in 0..value_dim {
                    let mut inter = 0.0f32;
                    for j in 0..key_dim {
                        inter += q_dec[i * key_dim + j] * s[j * value_dim + x];
                    }
                    // `intra_chunk_attn[i] @ v_new`: sum over chunk positions j <= i.
                    let mut intra_correct = 0.0f32;
                    for j in 0..=i {
                        intra_correct += intra[i * chunk + j] * v_new_at(&new_values, &k_cumdecay, &s, j, x, key_dim, value_dim);
                    }
                    o[x] = inter + intra_correct;
                }
                out[(t * heads + h) * value_dim..(t * heads + h + 1) * value_dim].copy_from_slice(&o);
            }
            // Update state: S = S*chunk_decay + key_dec^T @ v_new (all chunk positions).
            let all_v_new: Vec<Vec<f32>> = (0..chunk).map(|i| {
                (0..value_dim).map(|x| {
                    let mut predicted = 0.0f32;
                    for j in 0..key_dim {
                        predicted += k_cumdecay[i * key_dim + j] * s[j * value_dim + x];
                    }
                    new_values[i * value_dim + x] - predicted
                }).collect()
            }).collect();
            let mut next = vec![0.0f32; key_dim * value_dim];
            for j in 0..key_dim {
                for x in 0..value_dim {
                    let mut sum = s[j * value_dim + x] * chunk_decay;
                    for i in 0..chunk {
                        sum += k_dec[i * key_dim + j] * all_v_new[i][x];
                    }
                    next[j * value_dim + x] = sum;
                }
            }
            s = next;
        }
        state.data[h * key_dim * value_dim..(h + 1) * key_dim * value_dim].copy_from_slice(&s);
    }
    (out, state)
}

/// Helper used by the intra-chunk attention product: `v_new[j, x]`.
fn v_new_at(new_values: &[f32], k_cumdecay: &[f32], s: &[f32], j: usize, x: usize, key_dim: usize, value_dim: usize) -> f32 {
    let mut predicted = 0.0f32;
    for k in 0..key_dim {
        predicted += k_cumdecay[j * key_dim + k] * s[k * value_dim + x];
    }
    new_values[j * value_dim + x] - predicted
}

#[cfg(test)]
mod parallel_matmul_tests {
    use super::*;

    // Above PAR_MIN_ELEMS the matmul splits rows across threads; results
    // must be bit-identical to the sequential per-row computation (row
    // accumulation order is unchanged).
    #[test]
    fn parallel_f32_matmul_matches_sequential() {
        let (rows, cols) = (1024usize, 2048usize);
        let data: Vec<f32> = (0..rows * cols).map(|i| ((i * 31 % 101) as f32 - 50.0) * 0.01).collect();
        let m = Matrix { rows, cols, data: MatrixData::F32(data.clone()) };
        let x: Vec<f32> = (0..cols).map(|i| ((i * 17 % 61) as f32 - 30.0) * 0.02).collect();
        let out = m.matmul(&x, 1).unwrap();
        for r in 0..rows {
            let expect: f32 = data[r * cols..(r + 1) * cols].iter().zip(&x).map(|(a, b)| a * b).sum();
            // Sequential reference uses the same chunked helper as the
            // single-thread path.
            let got = dot_f32(&data[r * cols..(r + 1) * cols], &x);
            assert_eq!(out[r], got, "row {r}");
            assert!((out[r] - expect).abs() < 1e-3 * (1.0 + expect.abs()), "row {r} vs naive sum");
        }
    }

    #[test]
    fn parallel_quant_matmul_matches_dot_row() {
        use crate::dequant::{Q8_0_BYTES, Quant};
        let (rows, cols) = (2048usize, 2048usize);
        let per_row = cols / 32 * Q8_0_BYTES;
        let mut bytes = vec![0u8; rows * per_row];
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = ((i * 13) as u8).wrapping_add(7);
        }
        for block in bytes.chunks_exact_mut(Q8_0_BYTES) {
            block[0..2].copy_from_slice(&0x3C00u16.to_le_bytes()); // scale 1.0
        }
        let m = Matrix {
            rows,
            cols,
            data: MatrixData::Quant { quant: Quant::Q8_0, bytes: bytes.clone() },
        };
        let x: Vec<f32> = (0..cols).map(|i| ((i * 19 % 53) as f32 - 26.0) * 0.03).collect();
        let out = m.matmul(&x, 1).unwrap();
        for r in 0..rows {
            let expect = Quant::Q8_0
                .dot_row(&bytes[r * per_row..(r + 1) * per_row], &x)
                .unwrap();
            assert_eq!(out[r], expect, "row {r}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rms_norm_matches_reference_formula() {
        // x = [3, 4], weight = [0, 0] -> folded (1+w)=1, mean=(9+16)/2=12.5, scale=1/sqrt(12.5)
        let x = [3.0, 4.0];
        let w = [0.0, 0.0];
        let y = rms_norm(&x, &w, 0.0, None);
        let scale = 1.0 / 12.5f32.sqrt();
        assert!((y[0] - 3.0 * scale).abs() < 1e-6);
        assert!((y[1] - 4.0 * scale).abs() < 1e-6);
    }

    #[test]
    fn rms_norm_grouped_normalises_each_stream() {
        // Two streams of dim 2, group_size=2: each stream normalised independently.
        let x = [3.0, 4.0, 1.0, 1.0];
        let w = [0.0; 4];
        let y = rms_norm(&x, &w, 0.0, Some(2));
        let s1 = 1.0 / 12.5f32.sqrt();
        assert!((y[0] - 3.0 * s1).abs() < 1e-6);
        assert!((y[2] - 1.0).abs() < 1e-6); // 1/sqrt(1) = 1
    }

    #[test]
    fn delta_rule_one_token_matches_manual_update() {
        // 1 head, key_dim=2, value_dim=1, zero initial state, g=0, beta=1,
        // q=[1,0], k=[0,1], v=[2]. l2norm with eps=1e-6: k≈[0,1], q≈[1,0] (norm≈1).
        // After q scale 1/sqrt(2): state = k⊗(v-0) = [[0],[2]]; out = state^T q = [0].
        let q = [1.0, 0.0];
        let k = [0.0, 1.0];
        let v = [2.0];
        let g = [0.0];
        let beta = [1.0];
        let state = SsmState::zero(1, 2, 1);
        let (out, next) = delta_rule_recurrent(&q, &k, &v, &g, &beta, 1, 1, 2, 1, &state);
        assert!(out[0].abs() < 1e-5, "out = {}", out[0]);
        assert!(next.data[0].abs() < 1e-5);  // state[0,0] = 0
        assert!((next.data[1] - 2.0).abs() < 1e-4); // state[1,0] = 2
    }

    #[test]
    fn causal_conv1d_respects_dilation_and_causality() {
        // channels=1, kernel=2, dilation=2: y[t] = silu(w0*x[t] + w1*x[t-2]).
        let x = [1.0, 2.0, 3.0, 4.0];
        let w = [1.0, 0.5];
        let (y, state) = causal_conv1d(&x, &w, 1, 4, 2, 2, None);
        assert_eq!(state.len(), 2);
        // k=1 has delay 0 (w[1]=0.5), k=0 has delay 2 (w[0]=1.0).
        assert!((y[0] - silu(0.5 * 1.0)).abs() < 1e-6);
        assert!((y[2] - silu(0.5 * 3.0 + 1.0 * 1.0)).abs() < 1e-6);
    }

    #[test]
    fn delta_rule_state_matches_at_situ_shape() {
        // LCG-driven wide-distribution inputs at SsmLayer shapes.
        let mut seed = 0x12345678u32;
        let mut rnd = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
        };
        for tokens in [21usize, 64, 65] {
            let heads = 4;
            let key_dim = 4;
            let value_dim = 4;
            let q: Vec<f32> = (0..tokens * heads * key_dim).map(|_| rnd() * 3.0).collect();
            let k: Vec<f32> = (0..tokens * heads * key_dim).map(|_| rnd() * 3.0).collect();
            let v: Vec<f32> = (0..tokens * heads * value_dim).map(|_| rnd() * 3.0).collect();
            let beta: Vec<f32> = (0..tokens * heads).map(|_| rnd().abs() * 0.8 + 0.1).collect();
            let g: Vec<f32> = (0..tokens * heads).map(|_| -rnd().abs() * 3.0).collect();
            let state = SsmState::zero(heads, key_dim, value_dim);
            let (rec_out, rec_state) = delta_rule_recurrent(&q, &k, &v, &g, &beta, tokens, heads, key_dim, value_dim, &state);
            let (chunk_out, chunk_state) = delta_rule_chunk(&q, &k, &v, &g, &beta, tokens, heads, key_dim, value_dim, &state, 64);
            for (a, b) in rec_out.iter().zip(&chunk_out) {
                assert!((a - b).abs() < 1e-3, "tokens={tokens} output {a} vs {b}");
            }
            let md = rec_state.data.iter().zip(&chunk_state.data).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(md < 1e-3, "tokens={tokens} state maxdiff {md}");
        }
    }

    #[test]
    fn causal_conv1d_state_threads_across_calls() {
        // One call of 6 tokens must equal two calls of 3 with the state threaded through.
        let x: Vec<f32> = (0..6).map(|i| i as f32 * 0.7 - 1.0).collect();
        let w = [0.3f32, -0.2, 0.9, 0.1]; // channels=1, kernel=4, dilation=1
        let (whole, _) = causal_conv1d(&x, &w, 1, 6, 4, 1, None);
        let (first, state) = causal_conv1d(&x[..3], &w, 1, 3, 4, 1, None);
        let (second, _) = causal_conv1d(&x[3..], &w, 1, 3, 4, 1, Some(&state));
        let split: Vec<f32> = first.into_iter().chain(second).collect();
        assert_eq!(split.len(), whole.len());
        for (a, b) in split.iter().zip(&whole) {
            assert!((a - b).abs() < 1e-6, "{a} vs {b}");
        }
    }

    #[test]
    fn delta_rule_mapped_matches_repeated() {
        // The mapped recurrent kernel (key_heads=2, value_heads=4, source
        // head p%2) must reproduce the repeated-heads recurrent kernel
        // bit for bit, including the final state.
        let (tokens, value_heads, key_heads, key_dim, value_dim) = (3usize, 4usize, 2usize, 4usize, 3usize);
        let make = |seed: f32, n: usize| -> Vec<f32> {
            (0..n).map(|i| ((i as f32 * 0.37 + seed).sin()) * 0.8).collect()
        };
        let q = make(0.3, tokens * key_heads * key_dim);
        let k = make(1.9, tokens * key_heads * key_dim);
        let v = make(2.7, tokens * value_heads * value_dim);
        let g = make(4.1, tokens * value_heads).into_iter().map(|x| -x.abs() * 0.3).collect::<Vec<_>>();
        let beta = make(6.3, tokens * value_heads).into_iter().map(|x| 1.0 / (1.0 + (-x).exp())).collect::<Vec<_>>();
        let repeat = |x: &[f32], in_heads: usize, out_heads: usize, dim: usize| -> Vec<f32> {
            let mut y = vec![0.0f32; tokens * out_heads * dim];
            for t in 0..tokens {
                for p in 0..out_heads {
                    let src = (t * in_heads + p % in_heads) * dim;
                    let dst = (t * out_heads + p) * dim;
                    y[dst..dst + dim].copy_from_slice(&x[src..src + dim]);
                }
            }
            y
        };
        let q_rep = repeat(&q, key_heads, value_heads, key_dim);
        let k_rep = repeat(&k, key_heads, value_heads, key_dim);
        let state0 = SsmState::zero(value_heads, key_dim, value_dim);
        let (want_out, want_state) = delta_rule_recurrent(
            &q_rep, &k_rep, &v, &g, &beta, tokens, value_heads, key_dim, value_dim, &state0,
        );
        let mut mapped_state = state0.clone();
        let got_out = delta_rule_recurrent_mapped(
            &q, &k, &v, &g, &beta, tokens, value_heads, key_heads, key_dim, value_dim, &mut mapped_state,
        );
        assert_eq!(got_out, want_out);
        assert_eq!(mapped_state.data, want_state.data);
    }

    #[test]
    fn delta_rule_chunk_matches_recurrent() {
        for tokens in [5usize, 21, 70] {
        // The chunked prefill path and the recurrent decode path implement the same
        // recurrence; with different summation order they must still agree closely.
        let heads = 2;
        let key_dim = 4;
        let value_dim = 3;
        let make = |seed: f32, n: usize| -> Vec<f32> {
            (0..n).map(|i| ((i as f32 * 0.37 + seed).sin()) * 0.8).collect()
        };
        let q = make(0.1, tokens * heads * key_dim);
        let k = make(1.7, tokens * heads * key_dim);
        let v = make(3.3, tokens * heads * value_dim);
        let g = make(5.1, tokens * heads).into_iter().map(|x| -x.abs() * 0.3).collect::<Vec<_>>();
        let beta = make(7.9, tokens * heads).into_iter().map(|x| 1.0 / (1.0 + (-x).exp())).collect::<Vec<_>>();
        let state = SsmState::zero(heads, key_dim, value_dim);
        let (rec_out, rec_state) = delta_rule_recurrent(&q, &k, &v, &g, &beta, tokens, heads, key_dim, value_dim, &state);
        let (chunk_out, chunk_state) = delta_rule_chunk(&q, &k, &v, &g, &beta, tokens, heads, key_dim, value_dim, &state, 64);
        assert_eq!(rec_out.len(), chunk_out.len());
        for (a, b) in rec_out.iter().zip(&chunk_out) {
            assert!((a - b).abs() < 1e-4, "output {a} vs {b}");
        }
        for (a, b) in rec_state.data.iter().zip(&chunk_state.data) {
            assert!((a - b).abs() < 1e-4, "tokens={tokens}: state {a} vs {b}");
        }
        }
    }
}

// ---------------------------------------------------------------------------
// GGUF layout helpers
// ---------------------------------------------------------------------------

/// Load a GGUF `[in, out]` matrix. GGUF writes dimensions in ggml order
/// (reversed vs PyTorch) with data in output-major order, so the buffer is
/// already `[out][in]` row-major and needs no transpose.
///
/// Ported from HuggingFace modeling_qwen4_exp.py (Apache-2.0) and llama.cpp
/// qwen4exp.cpp (MIT).
/// Load a GGUF `[in, out]` matrix. GGUF writes dimensions reversed (ggml order)
/// with the data in output-major order, so the dequantized buffer is already
/// `[out][in]` row-major: no transpose is needed. Block-quantized tensors keep
/// their GGUF bytes and dequantize lazily; F32/F16/BF16 materialize to f32.
pub fn load_matrix_transposed(set: &GgufSet, info: &TensorInfo) -> Result<Matrix, String> {
    let input = info.shape.first().copied().ok_or_else(|| format!("{}: no input dimension", info.name))? as usize;
    let output = info.shape.get(1).copied().ok_or_else(|| format!("{}: no output dimension", info.name))? as usize;
    let quant = info.dtype.quant().ok_or_else(|| format!("{}: unsupported type {:?}", info.name, info.dtype))?;
    let bytes = set.read_tensor(info).map_err(|error| format!("{}: {error}", info.name))?;
    match info.dtype {
        GgmlType::Q4K | GgmlType::Q6K | GgmlType::Q8_0 | GgmlType::IQ4Nl => {
            Matrix::from_quant(quant, bytes, input, output)
        }
        // F16 stays materialized to F32 (scalar conversion loses to
        // vectorized F32 streaming); BF16 goes lazy with the fixed-lane
        // vectorized dot (re-measured after the vectorization fix).
        _ => {
            let mut raw = vec![0.0f32; input * output];
            quant.dequantize_row(&bytes, raw.len(), &mut raw)
                .map_err(|error| format!("{}: {error}", info.name))?;
            Matrix::new(output, input, raw)
        }
    }
}

/// Apply `rms_norm` with a GGUF gamma that is already `1 + w` (the converter
/// folds it). `rms_norm` adds 1 internally, so we undo the fold first.
pub fn rms_norm_folded(x: &[f32], folded_weight: &[f32], eps: f32, group: Option<usize>) -> Vec<f32> {
    let unfolded: Vec<f32> = folded_weight.iter().map(|v| v - 1.0).collect();
    rms_norm(x, &unfolded, eps, group)
}

/// Load a `[kernel, channels]` GGUF depthwise-conv weight. GGUF dims are
/// reversed with data in output-major ([channel][kernel]) order, which is
/// already the layout [`causal_conv1d`] expects.
fn load_conv_weight_kernel_major(set: &GgufSet, name: &str) -> Result<(Vec<f32>, usize, usize), String> {
    let info = set.tensor(name).ok_or_else(|| format!("missing weight {name}"))?;
    let kernel = info.shape.first().copied().ok_or("conv weight has no kernel dimension")? as usize;
    let channels = info.shape.get(1).copied().ok_or("conv weight has no channel dimension")? as usize;
    let quant = info.dtype.quant().ok_or_else(|| format!("{name}: unsupported type {:?}", info.dtype))?;
    let bytes = set.read_tensor(info).map_err(|error| format!("{name}: {error}"))?;
    let mut weight = vec![0.0f32; kernel * channels];
    quant.dequantize_row(&bytes, weight.len(), &mut weight)
        .map_err(|error| format!("{name}: {error}"))?;
    Ok((weight, channels, kernel))
}

/// Load a `[input, columns*pieces]` GGUF matrix and split it into `pieces`
/// row-major `[columns, input]` matrices (used for the fused beta|alpha pair).
fn load_split_columns(
    set: &GgufSet,
    info: &TensorInfo,
    input: usize,
    columns: usize,
    pieces: usize,
) -> Result<Vec<Matrix>, String> {
    let merged = load_matrix_transposed(set, info)?;
    if merged.rows != columns * pieces || merged.cols != input {
        return Err(format!(
            "{}: expected [{input}, {}] got {:?}",
            info.name,
            columns * pieces,
            info.shape
        ));
    }
    // The merged matrix is [columns*pieces, input] row-major; piece p takes
    // output rows [p*columns, (p+1)*columns), a contiguous slice.
    let values = merged.to_f32_values()?;
    let mut out = Vec::with_capacity(pieces);
    for piece in 0..pieces {
        let start = piece * columns * input;
        out.push(Matrix::new(columns, input, values[start..start + columns * input].to_vec())?);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// GatedDeltaNet (SSM) layer
// ---------------------------------------------------------------------------

/// One GatedDeltaNet (linear-attention / SSM) layer for Qwen4-35B-A3B.
///
/// The GGUF checkpoint stores a fused `qkv` + `z` projection, a fused
/// `beta | alpha` projection, a depthwise causal convolution, the per-value-head
/// decay rate `A_log`, its time-step bias, an RMSNormGated weight and a fused
/// output projection. This wrapper reconstructs the HuggingFace module from
/// those tensors and reproduces its math in f32, including the GGUF v-head
/// reordering.
///
/// Ported from HuggingFace modeling_qwen4_exp.py (Apache-2.0) and llama.cpp
/// qwen4exp.cpp (MIT).
#[derive(Clone)]
pub struct SsmLayer {
    /// Fused Q/K/V/Z projection, `[12288, 2048]`; rows 0..8192 are QKV, 8192.. are Z.
    pub(crate) qkv_z: Matrix,
    /// Beta projection `[32, 2048]` (sigmoid-gated delta-rule update).
    pub(crate) beta: Matrix,
    /// Alpha projection `[32, 2048]` (time-step input to the decay).
    pub(crate) alpha: Matrix,
    /// Per-value-head log decay rate `[32]` (GGUF `ssm_a`).
    pub(crate) a_log: Vec<f32>,
    /// Per-value-head time-step bias `[32]` (GGUF `ssm_dt.bias`).
    pub(crate) dt_bias: Vec<f32>,
    /// Depthwise conv weight in `[channels, kernel]` layout.
    pub(crate) conv_weight: Vec<f32>,
    /// Number of input/output channels of the depthwise conv (8192).
    pub(crate) conv_channels: usize,
    /// Convolution kernel width (4).
    pub(crate) conv_kernel: usize,
    /// RMSNormGated weight for the SSM output (128 values, *not* folded +1).
    pub(crate) norm_weight: Vec<f32>,
    /// Output projection `[2048, 4096]`.
    pub(crate) out_proj: Matrix,
    /// Number of value heads (32).
    pub(crate) value_heads: usize,
    /// Number of key heads (16).
    pub(crate) key_heads: usize,
    /// Per-head key dimension (128).
    pub(crate) head_k: usize,
    /// Per-head value dimension (128).
    pub(crate) head_v: usize,
    /// RMSNorm epsilon.
    pub(crate) eps: f32,
}

/// GPU-resident state of one SSM layer: recurrent state, conv state, and
/// the small constant arrays the step needs (conv weight, dt bias,
/// `-exp(a_log)`), all uploaded once at construction.
#[cfg(target_os = "macos")]
pub struct ResidentSsm {
    pub state: mmh3_metal::ops::Array,
    pub conv_state: mmh3_metal::ops::Array,
    conv_weight: mmh3_metal::ops::Array,
    dt_bias: mmh3_metal::ops::Array,
    neg_exp_a: mmh3_metal::ops::Array,
}

#[cfg(target_os = "macos")]
impl ResidentSsm {
    /// Zero state (fresh sequence) for `layer`.
    pub fn new(device: &mmh3_metal::Device, layer: &SsmLayer) -> Result<Self, String> {
        use mmh3_metal::ops::Array;
        let err = |e: mmh3_metal::Error| e.to_string();
        let state_len = layer.value_heads * layer.head_k * layer.head_v;
        Ok(Self {
            state: Array::zeros(device, 1, state_len).map_err(err)?,
            conv_state: Array::zeros(device, layer.conv_channels, layer.conv_kernel - 1).map_err(err)?,
            conv_weight: Array::from_f32(device, layer.conv_channels, layer.conv_kernel, &layer.conv_weight).map_err(err)?,
            dt_bias: Array::from_f32(device, 1, layer.value_heads, &layer.dt_bias).map_err(err)?,
            neg_exp_a: Array::from_f32(
                device,
                1,
                layer.value_heads,
                &layer.a_log.iter().map(|a| -a.exp()).collect::<Vec<_>>(),
            ).map_err(err)?,
        })
    }

    /// Seed from CPU prefill state.
    pub fn from_cpu(
        device: &mmh3_metal::Device,
        layer: &SsmLayer,
        state: &SsmState,
        conv_state: &[f32],
    ) -> Result<Self, String> {
        use mmh3_metal::ops::Array;
        let err = |e: mmh3_metal::Error| e.to_string();
        let mut resident = Self::new(device, layer)?;
        resident.state = Array::from_f32(device, 1, state.data.len(), &state.data).map_err(err)?;
        resident.conv_state = Array::from_f32(
            device,
            layer.conv_channels,
            layer.conv_kernel - 1,
            conv_state,
        ).map_err(err)?;
        Ok(resident)
    }
}

impl SsmLayer {
    /// Load an SSM layer from GGUF. `layer` is the 0-based block index;
    /// `cfg` supplies head counts, convolution width and RMSNorm epsilon.
    ///
    /// Verified tensor names/shapes on the release checkpoint:
    /// `blk.N.attn_qkv_gate.weight` Q8_0 `[2048,12288]`,
    /// `blk.N.ssm_beta_alpha.weight` BF16 `[2048,64]`,
    /// `blk.N.ssm_a` F32 `[32]`, `blk.N.ssm_dt.bias` F32 `[32]`,
    /// `blk.N.ssm_conv1d.weight` F32 `[4,8192]`,
    /// `blk.N.ssm_norm.weight` F32 `[128]`,
    /// `blk.N.ssm_out.weight` Q8_0 `[4096,2048]`.
    pub fn from_gguf(set: &GgufSet, layer: usize, cfg: &Qwen4Config) -> Result<Self, String> {
        let p = |name: &str| format!("blk.{layer}.{name}");
        let qkv_z = load_matrix_transposed(set, set.tensor(&p("attn_qkv_gate.weight"))
            .ok_or_else(|| format!("missing {}", p("attn_qkv_gate.weight")))?)?;
        let parts = load_split_columns(
            set,
            set.tensor(&p("ssm_beta_alpha.weight"))
                .ok_or_else(|| format!("missing {}", p("ssm_beta_alpha.weight")))?,
            cfg.hidden,
            cfg.ssm_time_step_rank,
            2,
        )?;
        let mut parts = parts.into_iter();
        let beta = parts.next().ok_or("missing beta projection")?;
        let alpha = parts.next().ok_or("missing alpha projection")?;
        let a_log = load_vector(set, &p("ssm_a"))?;
        let dt_bias = load_vector(set, &p("ssm_dt.bias"))?;
        let (conv_weight, conv_channels, conv_kernel) =
            load_conv_weight_kernel_major(set, &p("ssm_conv1d.weight"))?;
        let norm_weight = load_vector(set, &p("ssm_norm.weight"))?;
        let out_proj = load_matrix_transposed(set, set.tensor(&p("ssm_out.weight"))
            .ok_or_else(|| format!("missing {}", p("ssm_out.weight")))?)?;

        // Qwen4-35B-A3B shape: 16 key heads, 32 value heads, 128-dim per head.
        // `ssm_inner_size` is the value dimension (4096); key_dim = 2048 is
        // `ssm_state_size * ssm_heads` (128 * 16).
        let key_heads = cfg.ssm_heads;
        let value_heads = key_heads * 2;
        let head_k = cfg.ssm_state_size;                 // 128
        let head_v = cfg.ssm_inner_size / value_heads;   // 4096 / 32 = 128
        if a_log.len() != value_heads || dt_bias.len() != value_heads {
            return Err(format!(
                "blk.{layer}: A_log/dt_bias must have {value_heads} entries, got {}/{}",
                a_log.len(), dt_bias.len()
            ));
        }
        let expected_conv = key_heads * head_k * 2 + value_heads * head_v; // 8192
        if conv_channels != expected_conv {
            return Err(format!(
                "blk.{layer}: conv channels {conv_channels}, expected {expected_conv}"
            ));
        }
        if conv_kernel != cfg.ssm_conv_kernel {
            return Err(format!(
                "blk.{layer}: conv kernel {conv_kernel}, expected {}",
                cfg.ssm_conv_kernel
            ));
        }
        if norm_weight.len() != head_v {
            return Err(format!(
                "blk.{layer}: norm weight {}, expected {head_v}",
                norm_weight.len()
            ));
        }
        Ok(Self {
            qkv_z, beta, alpha, a_log, dt_bias,
            conv_weight, conv_channels, conv_kernel,
            norm_weight, out_proj,
            value_heads, key_heads, head_k, head_v,
            eps: cfg.rms_eps,
        })
    }

    /// Run one SSM layer over a `[tokens, hidden]` block of activations.
    ///
    /// `state` is updated in-place with the final recurrent state; a single
    /// token uses `delta_rule_recurrent` and multiple tokens use the chunked
    /// rule (chunk 64), matching HuggingFace's decode/prefill split.
    /// Allocate a zero recurrent state for this layer's head dimensions.
    /// GPU-resident SSM forward (single token): qkv/beta/alpha projections,
    /// conv step, head expansion, delta step, gated norm and output
    /// projection all on-device; only the mixed input arrives as an Array
    /// and the projected output returns as an Array (no syncs inside).
    #[cfg(target_os = "macos")]
    pub fn forward_gpu(
        &self,
        mixed: &mmh3_metal::ops::Array,
        state: &mut ResidentSsm,
    ) -> Result<mmh3_metal::ops::Array, String> {
        use mmh3_metal::ops::Array;
        let err = |e: mmh3_metal::Error| e.to_string();
        let dev = mixed.device();
        let qkvz = self.qkv_z.matmul_array(mixed)?;
        let qkv = qkvz.slice(0, 1, 0, self.conv_channels).map_err(err)?;
        let z = qkvz
            .slice(0, 1, self.conv_channels, self.value_heads * self.head_v)
            .map_err(err)?;
        let conv_out = qkv.conv1d_step(&state.conv_state, &state.conv_weight).map_err(err)?;
        let (q, k, v) = conv_out
            .expand_qkv(self.key_heads, self.value_heads, self.head_k, self.head_v)
            .map_err(err)?;
        let beta = self.beta.matmul_array(mixed)?.sigmoid().map_err(err)?;
        let alpha = self.alpha.matmul_array(mixed)?.add(&state.dt_bias).map_err(err)?;
        let g = alpha.softplus().map_err(err)?.mul(&state.neg_exp_a).map_err(err)?;
        let out = state
            .state
            .delta_step(&q, &k, &v, &g, &beta, self.value_heads, self.head_k, self.head_v)
            .map_err(err)?;
        let norm_w = Array::from_f32(dev, 1, self.head_v, &self.norm_weight).map_err(err)?;
        let normed = out.grouped_norm(&norm_w, 1, self.eps).map_err(err)?;
        let z_r = z.reshape(self.value_heads, self.head_v).map_err(err)?;
        let gated = normed.mul(&z_r.sigmoid().map_err(err)?).map_err(err)?;
        let gated_row = gated.reshape(1, self.value_heads * self.head_v).map_err(err)?;
        self.out_proj.matmul_array(&gated_row)
    }

    /// Fresh zero recurrent state (CPU reference path).
    pub fn zero_state(&self) -> SsmState {
        SsmState::zero(self.value_heads, self.head_k, self.head_v)
    }

    /// Allocate a zero depthwise-conv state (`channels * (kernel-1)` values).
    pub fn zero_conv_state(&self) -> Vec<f32> {
        vec![0.0f32; self.conv_channels * (self.conv_kernel - 1)]
    }

    /// Upload the projection matrices to the GPU (conv/norm stay on the CPU).
    #[cfg(target_os = "macos")]
    pub fn to_gpu(&mut self, device: &mmh3_metal::Device) -> Result<(), String> {
        self.qkv_z = self.qkv_z.to_gpu(device)?;
        self.beta = self.beta.to_gpu(device)?;
        self.alpha = self.alpha.to_gpu(device)?;
        self.out_proj = self.out_proj.to_gpu(device)?;
        Ok(())
    }

    #[cfg(target_os = "linux")]
    pub fn to_cuda(&mut self) -> Result<(), String> {
        self.qkv_z = self.qkv_z.to_cuda()?;
        self.beta = self.beta.to_cuda()?;
        self.alpha = self.alpha.to_cuda()?;
        self.out_proj = self.out_proj.to_cuda()?;
        Ok(())
    }

    pub fn forward(&self, x: &[f32], tokens: usize, state: &mut SsmState, conv_state: &mut Vec<f32>) -> Result<Vec<f32>, String> {
        let started = std::time::Instant::now();
        let result = self.forward_inner(x, tokens, state, conv_state);
        SSM_NS.fetch_add(started.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        result
    }

    fn forward_inner(&self, x: &[f32], tokens: usize, state: &mut SsmState, conv_state: &mut Vec<f32>) -> Result<Vec<f32>, String> {
        if x.len() != tokens * self.qkv_z.cols {
            return Err(format!(
                "SSM input has {} values, expected {}",
                x.len(),
                tokens * self.qkv_z.cols
            ));
        }
        let qkv_z = self.qkv_z.matmul(x, tokens)?;
        let qkv_dim = self.conv_channels; // 8192 = key_dim*2 + value_dim
        let z_dim = self.value_heads * self.head_v;     // 4096
        let total = qkv_dim + z_dim;
        if qkv_z.len() != tokens * total {
            return Err(format!("SSM projection produced {} values, expected {}", qkv_z.len(), tokens * total));
        }
        let mut qkv = vec![0.0f32; tokens * qkv_dim];
        let mut z = vec![0.0f32; tokens * z_dim];
        for t in 0..tokens {
            qkv[t * qkv_dim..(t + 1) * qkv_dim]
                .copy_from_slice(&qkv_z[t * total..t * total + qkv_dim]);
            z[t * z_dim..(t + 1) * z_dim]
                .copy_from_slice(&qkv_z[t * total + qkv_dim..(t + 1) * total]);
        }

        let expected_state = self.conv_channels * (self.conv_kernel - 1);
        if conv_state.len() != expected_state {
            return Err(format!("SSM conv state has {} values, expected {expected_state}", conv_state.len()));
        }
        let (mixed, next_conv_state) = causal_conv1d(
            &qkv, &self.conv_weight, self.conv_channels, tokens,
            self.conv_kernel, 1, Some(conv_state),
        );
        *conv_state = next_conv_state;
        let k_dim = self.key_heads * self.head_k; // 2048
        let v_dim = self.value_heads * self.head_v; // 4096
        let mut q = vec![0.0f32; tokens * k_dim];
        let mut k = vec![0.0f32; tokens * k_dim];
        let mut v = vec![0.0f32; tokens * v_dim];
        for t in 0..tokens {
            let row = &mixed[t * qkv_dim..(t + 1) * qkv_dim];
            q[t * k_dim..(t + 1) * k_dim].copy_from_slice(&row[..k_dim]);
            k[t * k_dim..(t + 1) * k_dim].copy_from_slice(&row[k_dim..2 * k_dim]);
            v[t * v_dim..(t + 1) * v_dim].copy_from_slice(&row[2 * k_dim..]);
        }

        // GGUF v-head `p` corresponds to HF v-head `(p%16)*2 + (p//16)`;
        // q/k head for GGUF v-head `p` is `p%16`. The recurrent decode path
        // reads source heads directly (`delta_rule_recurrent_mapped`); only
        // the chunked prefill kernel needs q/k repeated to 32 heads, built
        // below in that branch.

        let b = self.beta.matmul(x, tokens)?;
        let a = self.alpha.matmul(x, tokens)?;
        let mut beta = vec![0.0f32; tokens * self.value_heads];
        let mut g = vec![0.0f32; tokens * self.value_heads];
        for t in 0..tokens {
            for h in 0..self.value_heads {
                let b_t = b[t * self.value_heads + h];
                let a_t = a[t * self.value_heads + h] + self.dt_bias[h];
                beta[t * self.value_heads + h] = 1.0 / (1.0 + (-b_t).exp());
                // g = -exp(A_log) * softplus(a + dt_bias), computed in fp32.
                // HF F.softplus(beta=1, threshold=20): x if x > 20 else log(1 + exp(x)).
                let softplus = if a_t > 20.0 { a_t } else { a_t.exp().ln_1p() };
                g[t * self.value_heads + h] = -self.a_log[h].exp() * softplus;
            }
        }

        // Small batches (decode verification, short prompts) take the
        // recurrent path: the chunk kernel's per-head Vec allocations
        // dominate below ~16 tokens (measured multi-token forwards were
        // 3-4x slower than the recurrent loop). Long prefills keep chunk.
        let out = if tokens <= 16 {
            delta_rule_recurrent_mapped(&q, &k, &v, &g, &beta,
                tokens, self.value_heads, self.key_heads, self.head_k, self.head_v, state)
        } else {
            let mut q_h = vec![0.0f32; tokens * self.value_heads * self.head_k];
            let mut k_h = vec![0.0f32; tokens * self.value_heads * self.head_k];
            for t in 0..tokens {
                for p in 0..self.value_heads {
                    let source_k = p % self.key_heads;
                    let dst = (t * self.value_heads + p) * self.head_k;
                    let src = (t * self.key_heads + source_k) * self.head_k;
                    q_h[dst..dst + self.head_k].copy_from_slice(&q[src..src + self.head_k]);
                    k_h[dst..dst + self.head_k].copy_from_slice(&k[src..src + self.head_k]);
                }
            }
            let (chunk_out, next_state) = delta_rule_chunk(&q_h, &k_h, &v, &g, &beta,
                tokens, self.value_heads, self.head_k, self.head_v, state, 64);
            *state = next_state;
            chunk_out
        };

        // RMSNormGated: normalise each 128-wide value head independently with
        // `norm_weight`, then multiply element-wise by sigmoid(z). The GGUF
        // stores the HF gamma directly (not folded), so undo rms_norm's +1.
        let normed = rms_norm_folded(&out, &self.norm_weight, self.eps, None);
        let mut gated = vec![0.0f32; normed.len()];
        for (value, (&z_value, &norm_value)) in gated.iter_mut().zip(z.iter().zip(normed.iter())) {
            *value = norm_value / (1.0 + (-z_value).exp());
        }
        self.out_proj.matmul(&gated, tokens)
    }
}

// ---------------------------------------------------------------------------
// PLE (Per-Layer Embedding) n-gram hashing
// ---------------------------------------------------------------------------

/// Hash a token n-gram into the head index described by `cfg`.
///
/// `history` is the suffix of the full token sequence starting at the current
/// token: `history[j] = shifted[j][current_position]`. Wrapping u64 arithmetic
/// matches PyTorch int64 overflow semantics on this path.
fn ple_ngram_id(
    history: &[u32],
    head: usize,
    ngram: usize,
    multipliers: &[u64],
    offsets: &[u64],
    vocab_sizes: &[u64],
) -> usize {
    let mut mixed = history[0] as u64 * multipliers[0];
    for j in 1..ngram {
        mixed ^= history[j] as u64 * multipliers[j];
    }
    (mixed % vocab_sizes[head] + offsets[head]) as usize
}

/// Apply HF's EOS-aware right shift to a token sequence.
/// `history` is `prev_context[2] ++ input_ids`. For shift `j>0`, a token is
/// replaced with `eos` unless the segment since the last EOS is at least `j`
/// tokens long (see `Qwen4ExpTextNGramEmbedding._shift_right_ignore_eos`).
fn ple_shift_right_ignore_eos(history: &[u32], shift: usize, eos: u32) -> Vec<u32> {
    if shift == 0 {
        return history.to_vec();
    }
    let mut last_eos: isize = -1;
    let mut out = Vec::with_capacity(history.len());
    for (position, &token) in history.iter().enumerate() {
        if token == eos {
            last_eos = position as isize;
        }
        let source = position as isize - shift as isize;
        let segment_start = last_eos + 1;
        // HF: position_in_segment = position - segment_start; valid when >= shift.
        let valid = source >= 0 && position as isize - segment_start >= shift as isize;
        out.push(if valid { history[source as usize] } else { eos });
    }
    out
}

/// On-demand reader for the 11.5 GB IQ4_NL PLE n-gram embedding table.
///
/// Only the 72 raw bytes needed for one 128-dimensional row are read on each
/// lookup; the tensor is never loaded into memory as a whole.
#[derive(Clone)]
pub struct PleEmbedding {
    file: mmh3_core::direct_file::DirectFile,
    data_offset: u64,
    tensor_offset: u64,
    dim: usize,
}

impl PleEmbedding {
    /// Bind to `per_layer_token_embd.weight` in `set`. Resolves which shard
    /// holds the tensor and opens that shard's path with bounded reads.
    pub fn from_gguf(set: &GgufSet) -> Result<Self, String> {
        let info = set.tensor("per_layer_token_embd.weight")
            .ok_or("missing per_layer_token_embd.weight")?;
        let path = set.shard_path(info.shard)
            .ok_or("the PLE embedding shard has no path")?;
        let file = mmh3_core::direct_file::DirectFile::open(path)
            .map_err(|error| format!("opening {}: {error}", path.display()))?;
        let dim = info.shape.first().copied().ok_or("PLE embedding has no dim")? as usize;
        if dim != 128 {
            return Err(format!("PLE embedding dim {dim}, expected 128"));
        }
        Ok(Self {
            file,
            data_offset: set.shard_data_offset(info.shard),
            tensor_offset: info.offset,
            dim,
        })
    }

    /// Read and dequantize one `dim`-wide row. `row` indexes the flattened
    /// embedding table (`[ heads, vocab ]`).
    pub fn row(&self, row: u64) -> Result<Vec<f32>, String> {
        use crate::dequant::{iq4_nl_block, IQ4_NL_BYTES, QK4_NL};
        if self.dim % QK4_NL != 0 {
            return Err(format!("PLE embedding dim {} is not a multiple of {QK4_NL}", self.dim));
        }
        let blocks = self.dim / QK4_NL;
        let mut out = vec![0.0f32; self.dim];
        let mut buffer = [0u8; IQ4_NL_BYTES];
        let base = self.data_offset + self.tensor_offset + row * (blocks as u64 * IQ4_NL_BYTES as u64);
        for block in 0..blocks {
            let at = base + block as u64 * IQ4_NL_BYTES as u64;
            let read = self.file.read_at(at, &mut buffer)
                .map_err(|error| format!("reading PLE embedding row {row}: {error}"))?;
            if read != buffer.len() {
                return Err(format!("PLE embedding row {row} is truncated"));
            }
            iq4_nl_block(&buffer, &mut out[block * QK4_NL..(block + 1) * QK4_NL]);
        }
        Ok(out)
    }
}

/// One PLE injection layer. Computes the concatenated hashed n-gram embedding,
/// projects it to key/value, gates the value with the normalized hidden streams
/// and adds a dilated depthwise convolution over the result.
///
/// Ported from HuggingFace modeling_qwen4_exp.py (Apache-2.0) and llama.cpp
/// qwen4exp.cpp (MIT).
#[derive(Clone)]
pub struct PleLayer {
    embedding: PleEmbedding,
    key_proj: Matrix,
    value_proj: Matrix,
    conv_weight: Vec<f32>,
    conv_channels: usize,
    conv_kernel: usize,
    norm_key: Vec<f32>,
    norm_query: Vec<f32>,
    norm_conv: Vec<f32>,
    eos: u32,
    multipliers: Vec<u64>,
    offsets: Vec<u64>,
    vocab_sizes: Vec<u64>,
    ngram: usize,
    heads_per_ngram: usize,
    ngram_heads: usize,
    hc: usize,
    hidden: usize,
    eps: f32,
}

impl PleLayer {
    /// Load a PLE layer from GGUF. The 0-based `layer` must be one of
    /// `cfg.ple_layers`; `cfg` supplies hash constants and hidden sizes.
    /// The 11.5 GB embedding table is opened for on-demand row reads, not loaded.
    pub fn from_gguf(set: &GgufSet, cfg: &Qwen4Config, layer: usize) -> Result<Self, String> {
        let p = |name: &str| format!("blk.{layer}.{name}");
        let embedding = PleEmbedding::from_gguf(set)?;
        let key_proj = load_matrix_transposed(set, set.tensor(&p("ple_key.weight"))
            .ok_or_else(|| format!("missing {}", p("ple_key.weight")))?)?;
        let value_proj = load_matrix_transposed(set, set.tensor(&p("ple_value.weight"))
            .ok_or_else(|| format!("missing {}", p("ple_value.weight")))?)?;
        let (conv_weight, conv_channels, conv_kernel) =
            load_conv_weight_kernel_major(set, &p("ple_conv1d.weight"))?;
        let norm_key = load_vector(set, &p("ple_norm_key.weight"))?;
        let norm_query = load_vector(set, &p("ple_norm_query.weight"))?;
        let norm_conv = load_vector(set, &p("ple_norm_conv.weight"))?;
        let hc = cfg.hc_streams;
        let hidden = cfg.hidden;
        let expected = hc * hidden;
        if norm_key.len() != expected || norm_query.len() != expected || norm_conv.len() != expected {
            return Err(format!("PLE norm weights must all have {expected} entries"));
        }
        if conv_channels != expected {
            return Err(format!("PLE conv channels {conv_channels}, expected {expected}"));
        }
        if conv_kernel != cfg.ple_conv_kernel {
            return Err(format!("PLE conv kernel {conv_kernel}, expected {}", cfg.ple_conv_kernel));
        }
        let ngram = cfg.ple_ngram_size;
        let heads_per_ngram = cfg.ple_heads_per_ngram;
        let ngram_heads = cfg.ple_heads();
        let head_dim = cfg.ple_per_layer_input / ngram_heads.max(1);
        if head_dim * ngram_heads != cfg.ple_per_layer_input {
            return Err("ple_per_layer_input is not divisible by the number of PLE heads".into());
        }
        if cfg.ple_multipliers.len() < ngram {
            return Err(format!("PLE needs {ngram} hash multipliers, got {}", cfg.ple_multipliers.len()));
        }
        if cfg.ple_head_offsets.len() < ngram_heads || cfg.ple_head_vocab_sizes.len() < ngram_heads {
            return Err("PLE head offset/vocab tables are too short".into());
        }
        Ok(Self {
            embedding, key_proj, value_proj,
            conv_weight, conv_channels, conv_kernel,
            norm_key, norm_query, norm_conv,
            eos: cfg.ple_eos_token as u32,
            multipliers: cfg.ple_multipliers.clone(),
            offsets: cfg.ple_head_offsets.clone(),
            vocab_sizes: cfg.ple_head_vocab_sizes.clone(),
            ngram, heads_per_ngram, ngram_heads,
            hc, hidden,
            eps: cfg.rms_eps,
        })
    }

    /// Run the PLE injection for a chunk of `tokens` input token ids.
    ///
    /// `ngram_state` holds the last two tokens (initialised to EOS by the
    /// caller); it is updated with the current chunk on return. `conv_state`
    /// holds `(kernel-1)*dilation` previous gated values per channel and is
    /// likewise updated in place by `causal_conv1d`.
    ///
    /// Returns an `[hc*hidden, tokens]` block to be added to the residual.
    pub fn forward(
        &self,
        hidden: &[f32],
        tokens: usize,
        input_ids: &[u32],
        conv_state: &mut Vec<f32>,
        ngram_state: &mut Vec<f32>,
    ) -> Result<Vec<f32>, String> {
        let dim = self.hc * self.hidden;
        if hidden.len() != dim * tokens {
            return Err(format!("PLE hidden input has {} values, expected {}", hidden.len(), dim * tokens));
        }
        if input_ids.len() != tokens {
            return Err(format!("PLE got {} input ids for {tokens} tokens", input_ids.len()));
        }
        let context = self.ngram.saturating_sub(1);
        if ngram_state.len() != context {
            return Err(format!("PLE ngram state has {} entries, expected {context}", ngram_state.len()));
        }
        let state_len = (self.conv_kernel - 1) * self.ngram;
        if conv_state.len() != self.conv_channels * state_len {
            return Err(format!(
                "PLE conv state has {} values, expected {}",
                conv_state.len(),
                self.conv_channels * state_len
            ));
        }

        // Build history and the EOS-aware right-shifted token streams.
        let mut history: Vec<u32> = Vec::with_capacity(context + tokens);
        history.extend(ngram_state.iter().map(|v| *v as u32));
        history.extend_from_slice(input_ids);
        let shifted: Vec<Vec<u32>> = (0..self.ngram)
            .map(|j| ple_shift_right_ignore_eos(&history, j, self.eos))
            .collect();

        let head_dim = cfg_head_dim(&self.embedding, self.ngram_heads);
        let mut emb = vec![0.0f32; tokens * self.ngram_heads * head_dim];
        for t in 0..tokens {
            let at = context + t; // position of this token in `history`
            for head in 0..self.ngram_heads {
                let ngram = head / self.heads_per_ngram + 2;
                let mut window = Vec::with_capacity(ngram);
                for j in 0..ngram {
                    window.push(shifted[j][at]);
                }
                let id = ple_ngram_id(&window, head, ngram,
                    &self.multipliers, &self.offsets, &self.vocab_sizes);
                let row = self.embedding.row(id as u64)?;
                if row.len() != head_dim {
                    return Err(format!("PLE embedding row has {} values, expected {head_dim}", row.len()));
                }
                let dst = (t * self.ngram_heads + head) * head_dim;
                emb[dst..dst + head_dim].copy_from_slice(&row);
            }
        }

        let key_raw = self.key_proj.matmul(&emb, tokens)?;
        let value = self.value_proj.matmul(&emb, tokens)?;
        // GGUF PLE norms are folded +1, so undo rms_norm's internal +1.
        let key_normed = rms_norm_folded(&key_raw, &self.norm_key, self.eps, Some(self.hidden));
        let query_normed = rms_norm_folded(hidden, &self.norm_query, self.eps, Some(self.hidden));

        let mut gated = vec![0.0f32; tokens * dim];
        for t in 0..tokens {
            for s in 0..self.hc {
                let base = t * dim + s * self.hidden;
                let mut score = 0.0f32;
                for j in 0..self.hidden {
                    score += key_normed[base + j] * query_normed[base + j];
                }
                score /= (self.hidden as f32).sqrt();
                let gate = score.signum() * score.abs().max(1e-6).sqrt();
                let sigmoid = 1.0 / (1.0 + (-gate).exp());
                for j in 0..self.hidden {
                    gated[base + j] = sigmoid * value[t * self.hidden + j];
                }
            }
        }

        let gated_normed = rms_norm_folded(&gated, &self.norm_conv, self.eps, Some(self.hidden));
        let (conv, next_conv_state) = causal_conv1d(
            &gated_normed, &self.conv_weight, self.conv_channels, tokens,
            self.conv_kernel, self.ngram, Some(conv_state),
        );
        *conv_state = next_conv_state;
        for i in 0..gated.len() {
            gated[i] += conv[i];
        }

        // Advance the n-gram state: last `context` tokens of the new history.
        if context > 0 {
            let keep = context.min(history.len());
            for i in 0..context {
                ngram_state[i] = *history.get(history.len() - keep + i).unwrap_or(&self.eos) as f32;
            }
        }
        Ok(gated)
    }
}

fn cfg_head_dim(embedding: &PleEmbedding, heads: usize) -> usize {
    embedding.dim * heads / heads.max(1)
}

// ---------------------------------------------------------------------------
// Unit tests (synthetic small shapes; no large model loads)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod ssm_ple_tests {
    use super::*;
    use crate::gguf::GgmlType;
    use crate::model::Qwen4Config;
    use std::io::Write;
    use tempfile::NamedTempFile;

    #[test]
    fn gather_rows_matches_dequantized_rows() {
        // F32 storage.
        let data: Vec<f32> = (0..6).map(|i| i as f32).collect();
        let m = Matrix::new(3, 2, data).unwrap();
        let g = m.gather_rows(&[2, 0]).unwrap();
        assert_eq!(g.rows, 2);
        assert_eq!(g.to_f32_values().unwrap(), vec![4.0, 5.0, 0.0, 1.0]);

        // Q8_0 storage: scale 1.0 blocks with patterned payloads.
        let per_row = 32 / 32 * crate::dequant::Q8_0_BYTES;
        let mut bytes = vec![0u8; 3 * per_row];
        for (r, block) in bytes.chunks_exact_mut(crate::dequant::Q8_0_BYTES).enumerate() {
            block[0..2].copy_from_slice(&0x3C00u16.to_le_bytes()); // scale 1.0
            for (i, b) in block[2..].iter_mut().enumerate() {
                *b = (r * 32 + i) as u8;
            }
        }
        let q = Matrix::from_quant(crate::dequant::Quant::Q8_0, bytes.clone(), 32, 3).unwrap();
        let g = q.gather_rows(&[1, 1, 2]).unwrap();
        let want_row = |r: usize| -> Vec<f32> {
            let mut v = vec![0.0f32; 32];
            crate::dequant::Quant::Q8_0
                .dequantize_row(&bytes[r * per_row..(r + 1) * per_row], 32, &mut v)
                .unwrap();
            v
        };
        let got = g.to_f32_values().unwrap();
        assert_eq!(&got[0..32], want_row(1).as_slice());
        assert_eq!(&got[32..64], want_row(1).as_slice());
        assert_eq!(&got[64..96], want_row(2).as_slice());
        assert!(q.gather_rows(&[3]).is_err());
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn hc_mix_gpu_matches_cpu() {
        use mmh3_metal::ops::Array;
        let (hidden, hc, low, tokens) = (8usize, 2usize, 4usize, 2usize);
        let dim = hidden * hc;
        let vals = |n: usize, seed: u32| -> Vec<f32> {
            let mut v = Vec::with_capacity(n);
            let mut st = seed;
            for _ in 0..n {
                st = st.wrapping_mul(1664525).wrapping_add(1013904223);
                v.push(((st >> 8) as f32) / 16_777_216.0 - 0.5);
            }
            v
        };
        let cpu_mixer = HcMixer {
            norm: vals(dim, 1).iter().map(|v| v + 1.0).collect(),
            down: Matrix::new(low, dim, vals(low * dim, 2)).unwrap(),
            up: Matrix::new(dim, low, vals(dim * low, 3)).unwrap(),
            inject: Matrix::new(hc, dim, vals(hc * dim, 4)).unwrap(),
        };
        let x: Vec<f32> = vals(tokens * dim, 5);
        let eps = 1e-6f32;
        let (mixed_cpu, inject_cpu) = cpu_mixer.mix(&x, tokens, hidden, hc, eps).unwrap();

        let device = mmh3_metal::Device::new().unwrap();
        let gpu_mixer = HcMixer {
            norm: cpu_mixer.norm.clone(),
            down: cpu_mixer.down.to_gpu(&device).unwrap(),
            up: cpu_mixer.up.to_gpu(&device).unwrap(),
            inject: cpu_mixer.inject.to_gpu(&device).unwrap(),
        };
        let x_arr = Array::from_f32(&device, tokens, dim, &x).unwrap();
        let (mixed, inject) = gpu_mixer.mix_gpu(&x_arr, tokens, hidden, hc, eps).unwrap();
        let check = |got: Vec<f32>, want: &[f32], what: &str| {
            assert_eq!(got.len(), want.len(), "{what} length");
            for (i, (g, w)) in got.iter().zip(want).enumerate() {
                assert!(
                    (g - w).abs() <= 1e-4 * (1.0 + w.abs()),
                    "{what}[{i}]: got {g}, want {w}"
                );
            }
        };
        check(mixed.to_f32().unwrap(), &mixed_cpu, "mixed");
        check(inject.to_f32().unwrap(), &inject_cpu, "inject");

        // combine: residual += inject (x) block_out, per stream.
        let block_out: Vec<f32> = vals(tokens * hidden, 6);
        let mut res_cpu = x.clone();
        HcMixer::combine(&mut res_cpu, &block_out, &inject_cpu, hidden, hc, tokens);
        let res_arr = Array::from_f32(&device, tokens, dim, &x).unwrap();
        let out_arr = Array::from_f32(&device, tokens, hidden, &block_out).unwrap();
        let inj_arr = Array::from_f32(&device, tokens, hc, &inject_cpu).unwrap();
        HcMixer::combine_gpu(&res_arr, &out_arr, &inj_arr, hc).unwrap();
        check(res_arr.to_f32().unwrap(), &res_cpu, "combined");
    }

    #[test]
    fn load_matrix_gguf_layout() {
        // A synthetic F32 [2,3] GGUF tensor: ne0=2 (input), ne1=3 (output),
        // data in output-major order [0,1, 2,3, 4,5]. The Matrix is [3,2]
        // with rows [0,1], [2,3], [4,5] — GGUF data needs no transpose.
        let mut file = NamedTempFile::new().unwrap();
        let mut header = Vec::new();
        header.extend_from_slice(b"GGUF");
        header.extend_from_slice(&3u32.to_le_bytes()); // version
        header.extend_from_slice(&1u64.to_le_bytes()); // tensor count
        header.extend_from_slice(&0u64.to_le_bytes()); // metadata count
        header.extend_from_slice(&(1u64).to_le_bytes());
        header.extend_from_slice(b"w");
        header.extend_from_slice(&2u32.to_le_bytes()); // dimensions
        header.extend_from_slice(&2u64.to_le_bytes());
        header.extend_from_slice(&3u64.to_le_bytes());
        header.extend_from_slice(&(GgmlType::F32 as u32).to_le_bytes());
        header.extend_from_slice(&0u64.to_le_bytes()); // tensor offset
        while header.len() % 32 != 0 { header.push(0); }
        let data_offset = header.len() as u64;
        file.write_all(&header).unwrap();
        for value in [0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0] {
            file.write_all(&value.to_le_bytes()).unwrap();
        }
        file.flush().unwrap();
        let set = GgufSet::open(file.path()).unwrap();
        let info = set.tensor("w").unwrap();
        assert_eq!(info.shape, vec![2, 3]);
        let matrix = load_matrix_transposed(&set, info).unwrap();
        assert_eq!(matrix.rows, 3);
        assert_eq!(matrix.cols, 2);
        assert_eq!(matrix.row_vec(0).unwrap(), vec![0.0, 1.0]);
        assert_eq!(matrix.row_vec(1).unwrap(), vec![2.0, 3.0]);
        assert_eq!(matrix.row_vec(2).unwrap(), vec![4.0, 5.0]);
        // matmul of [3,2] * [2,1] = [3,1]
        let out = matrix.matmul(&[1.0, 1.0], 1).unwrap();
        assert_eq!(out, vec![1.0, 5.0, 9.0]);
        assert_eq!(set.shard_data_offset(0), data_offset);
        assert_eq!(set.shard_path(0), Some(file.path()));
    }

    #[test]
    fn ngram_hash_matches_wrapping_u64_math() {
        let multipliers = [23703573157769u64, 20109073645365, 8052911324071];
        let history = [11u32, 22, 33];
        let vocab = 10000019u64;
        let offset = 0u64;
        let mut mixed = history[0] as u64 * multipliers[0];
        mixed ^= history[1] as u64 * multipliers[1];
        mixed ^= history[2] as u64 * multipliers[2];
        let expected = (mixed % vocab + offset) as usize;
        let got = ple_ngram_id(&history, 0, 3, &multipliers, &[offset], &[vocab]);
        assert_eq!(got, expected);
    }

    #[test]
    fn ngram_hash_uses_head_specific_vocab_and_offset() {
        let multipliers = [23703573157769u64, 20109073645365, 8052911324071];
        let history = [42u32, 7];
        let vocab = [10000019u64, 10000079];
        let offsets = [0u64, 20000098];
        let id0 = ple_ngram_id(&history, 0, 2, &multipliers, &offsets, &vocab);
        let id1 = ple_ngram_id(&history, 1, 2, &multipliers, &offsets, &vocab);
        assert!(id0 < 10000019);
        assert!(id1 >= 20000098 && id1 < 20000098 + 10000079);
        assert_ne!(id0, id1 - 20000098);
    }

    #[test]
    fn shift_right_ignore_eos_resets_at_eos() {
        let eos = 9u32;
        let history = [eos, 10, 11, 12];
        let shifted2 = ple_shift_right_ignore_eos(&history, 2, eos);
        // position 0,1: not enough history -> eos
        // position 2: source 0 is EOS -> eos
        // position 3: source 1 (10), no EOS since segment start at 1 -> 10
        assert_eq!(shifted2, vec![eos, eos, eos, 10]);
        let shifted1 = ple_shift_right_ignore_eos(&history, 1, eos);
        assert_eq!(shifted1, vec![eos, eos, 10, 11]);
    }

    #[test]
    fn ple_embedding_reads_one_row_on_demand() {
        let mut file = NamedTempFile::new().unwrap();
        let mut header = Vec::new();
        header.extend_from_slice(b"GGUF");
        header.extend_from_slice(&3u32.to_le_bytes());
        header.extend_from_slice(&1u64.to_le_bytes());
        header.extend_from_slice(&0u64.to_le_bytes());
        let name = b"per_layer_token_embd.weight";
        header.extend_from_slice(&(name.len() as u64).to_le_bytes());
        header.extend_from_slice(name);
        header.extend_from_slice(&2u32.to_le_bytes());
        header.extend_from_slice(&128u64.to_le_bytes());
        header.extend_from_slice(&4u64.to_le_bytes()); // only 4 rows for the test
        header.extend_from_slice(&(GgmlType::IQ4Nl as u32).to_le_bytes());
        header.extend_from_slice(&0u64.to_le_bytes());
        while header.len() % 32 != 0 { header.push(0); }
        let data_offset = header.len() as u64;
        file.write_all(&header).unwrap();
        let mut block = vec![0u8; crate::dequant::IQ4_NL_BYTES];
        block[..2].copy_from_slice(&0x3C00u16.to_le_bytes()); // scale 1.0
        block[2] = 0x70; // low nibble 0 -> -127, high nibble 7 -> -10
        for _ in 0..16 {
            // 4 rows x 4 IQ4_NL blocks each = 16 blocks.
            file.write_all(&block).unwrap();
        }
        file.flush().unwrap();
        let set = GgufSet::open(file.path()).unwrap();
        let emb = PleEmbedding::from_gguf(&set).unwrap();
        let row = emb.row(1).unwrap();
        assert_eq!(row.len(), 128);
        assert_eq!(row[0], -127.0);
        assert_eq!(row[16], -10.0);
        // Zero nibbles in the remaining bytes decode to KVALUES_IQ4NL[0] = -127.
        assert_eq!(&row[2..16], &[-127.0; 14]);
        assert_eq!(set.shard_data_offset(0), data_offset);
    }

    #[test]
    fn ssm_layer_rejects_wrong_state_dimensions() {
        let cfg = Qwen4Config {
            layers: 1, hidden: 1, expert_intermediate: 1, shared_intermediate: 1,
            experts: 1, experts_per_token: 1, attention_heads: 1, key_value_heads: 1,
            head_dim: 1, rope_dim: 1, rope_sections: vec![], rope_theta: 1.0, rms_eps: 1e-6,
            context: 8, vocabulary: 1024, recurrent: vec![true], compress_ratios: vec![0],
            full_attention_interval: 1, hc_streams: 1, hc_low_rank: 1,
            indexer_heads: 1, indexer_key_length: 1, indexer_top_k: 1,
            ssm_conv_kernel: 4, ssm_state_size: 2, ssm_heads: 2,
            ssm_time_step_rank: 2, ssm_inner_size: 4,
            ple_layers: vec![0], ple_ngram_size: 3, ple_heads_per_ngram: 1,
            ple_conv_kernel: 4, ple_eos_token: 99, ple_per_layer_input: 4,
            ple_multipliers: vec![3, 5, 7], ple_head_offsets: vec![0, 0],
            ple_head_vocab_sizes: vec![101, 103],
        };
        // Construct a layer with synthetic matrices to exercise forward's guards.
        let layer = SsmLayer {
            qkv_z: Matrix::new(6, 2, vec![0.0; 12]).unwrap(), // qkv=4 z=2
            beta: Matrix::new(1, 2, vec![0.0; 2]).unwrap(),
            alpha: Matrix::new(1, 2, vec![0.0; 2]).unwrap(),
            a_log: vec![0.0], dt_bias: vec![0.0],
            conv_weight: vec![0.0; 2 * 4], conv_channels: 2, conv_kernel: 4,
            norm_weight: vec![0.0; 1],
            out_proj: Matrix::new(2, 2, vec![0.0; 4]).unwrap(),
            value_heads: 1, key_heads: 1, head_k: 4, head_v: 1,
            eps: cfg.rms_eps,
        };
        let mut state = SsmState::zero(1, 4, 2);
        assert!(layer.forward(&[0.0; 2], 1, &mut state, &mut vec![]).is_err());
    }

    #[test]
    fn causal_conv1d_weight_layout_is_channel_major() {
        let channels = 2usize;
        let kernel = 4usize;
        let raw = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]; // [kernel, channels]
        let mut weight = vec![0.0f32; channels * kernel];
        for k in 0..kernel {
            for c in 0..channels {
                weight[c * kernel + k] = raw[k * channels + c];
            }
        }
        assert_eq!(&weight[..4], &[1.0, 3.0, 5.0, 7.0]);
        assert_eq!(&weight[4..], &[2.0, 4.0, 6.0, 8.0]);
        let x = vec![0.0f32; channels];
        let (out, state) = causal_conv1d(&x, &weight, channels, 1, kernel, 1, None);
        assert_eq!(out.len(), channels);
        assert_eq!(state.len(), channels * (kernel - 1));
    }
}
