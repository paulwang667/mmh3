//! CUDA-resident single-token decode (Linux): dense weights and activations
//! stay on the GPU; the routed experts stream through the usual expert
//! device/slots (or stay resident with `--preload-experts`). Host
//! roundtrips per token: router logits per layer (top-k on CPU), the PLE
//! island (layer 1), and the indexer mask for attention layers (small
//! downloads). Prefill runs on the CPU model; decode transfers state once.

use std::ffi::{c_int, c_void};

use mmh3_cuda::{check, DeviceBuffer};

use crate::cache::CachePolicy;
use crate::dequant::{row_bytes, Quant};
use crate::device::Device as _;
use crate::device_factory::ExpertDevice;
use crate::expert::{ExpertId, ExpertWeights};
use crate::generate::GenerateOptions;
use crate::model::Routing;
use crate::qwen4::{load_matrix_transposed, load_vector, HcMixer, Matrix, PleLayer};
use crate::qwen4_attn::{FullAttention, KvState, MoeGate, QsaIndexer};
use crate::qwen4_model::{Qwen4ExpertStream, Qwen4Model};
use crate::stream::ExpertStream;
use mmh3_core::tokenizer::Tokenizer;

unsafe extern "C" {
    fn mmh3_cuda_q4k_matvec(w: *const c_void, x: *const f32, y: *mut f32, rows: c_int, cols: c_int, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_q5k_matvec(w: *const c_void, x: *const f32, y: *mut f32, rows: c_int, cols: c_int, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_q6k_matvec(w: *const c_void, x: *const f32, y: *mut f32, rows: c_int, cols: c_int, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_q8_0_matvec(w: *const c_void, x: *const f32, y: *mut f32, rows: c_int, cols: c_int, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_f32_matvec(w: *const f32, x: *const f32, y: *mut f32, rows: c_int, cols: c_int, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_axpy(acc: *mut f32, y: *const f32, w: f32, n: c_int, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_memset_async(ptr: *mut c_void, value: c_int, bytes: usize, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_copy_device(dst: *mut c_void, src: *const c_void, bytes: usize) -> c_int;
    fn mmh3_cuda_unary(x: *const f32, y: *mut f32, n: c_int, op: c_int, scale: f32, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_silu_mul(a: *const f32, b: *const f32, y: *mut f32, n: c_int, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_hc_combine_norm(wide: *mut f32, out: *const f32, inject: *const f32, gamma: *const f32, normed: *mut f32, hidden: c_int, hc: c_int, eps: f32, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_q8_0_swiglu(gate: *const u8, up: *const u8, x: *const f32, act: *mut f32, rows: c_int, cols: c_int, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_binary(a: *const f32, b: *const f32, y: *mut f32, n: c_int, op: c_int, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_rms_norm(x: *const f32, gamma: *const f32, y: *mut f32, rows: c_int, cols: c_int, hc: c_int, eps: f32, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_rms_gate(x: *const f32, gamma: *const f32, z: *const f32, y: *mut f32, rows: c_int, cols: c_int, eps: f32, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_rope_partial(x: *mut f32, rows: c_int, dim: c_int, rot_dim: c_int, theta: f32, position: c_int, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_conv1d_step(x: *const f32, state: *mut f32, w: *const f32, y: *mut f32, channels: c_int, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_expand_qkv(x: *const f32, q: *mut f32, k: *mut f32, v: *mut f32, key_heads: c_int, value_heads: c_int, head_k: c_int, head_v: c_int, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_delta_step(s: *mut f32, q: *const f32, k: *const f32, v: *const f32, g: *const f32, beta: *const f32, out: *mut f32, heads: c_int, dk: c_int, dv: c_int, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_delta_step_v2(s: *mut f32, q: *const f32, k: *const f32, v: *const f32, g: *const f32, beta: *const f32, out: *mut f32, heads: c_int, dk: c_int, dv: c_int, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_expand_qkv_par(x: *const f32, q: *mut f32, k: *mut f32, v: *mut f32, key_heads: c_int, value_heads: c_int, head_k: c_int, head_v: c_int, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_g_beta(alpha: *const f32, beta_pre: *const f32, dt_bias: *const f32, neg_exp_a: *const f32, g: *mut f32, beta: *mut f32, n: c_int, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_hc_mean(x: *const f32, y: *mut f32, tokens: c_int, hidden: c_int, hc: c_int, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_hc_combine(res: *mut f32, out: *const f32, inject: *const f32, tokens: c_int, hidden: c_int, hc: c_int, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_deinterleave_qg(x: *const f32, q: *mut f32, gate: *mut f32, heads: c_int, dim: c_int, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_embed_broadcast(emb: *const f32, y: *mut f32, hc: c_int, hidden: c_int, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_sigmoid_dot_scale(a: *const f32, w: *const f32, b: *const f32, y: *mut f32, cols: c_int, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_sdpa(q: *const f32, kcache: *const f32, vcache: *const f32, indices: *const u32, probs: *mut f32, out: *mut f32, heads: c_int, kv_heads: c_int, dim: c_int, count_ptr: *const u32, scale: f32, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_rope_partial_ind(x: *mut f32, rows: c_int, dim: c_int, rot_dim: c_int, theta: f32, pos_ptr: *const u32, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_copy_at(src: *const f32, dst: *mut f32, pos_ptr: *const u32, stride: c_int, n: c_int, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_indexer_pool_ind(raw: *const f32, pooled: *mut f32, gamma: *const f32, start_ptr: *const u32, groups_ptr: *const u32, ratio: c_int, dim: c_int, rot_dim: c_int, theta: f32, eps: f32, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_indexer_scores_ind(q: *const f32, pooled: *const f32, scores: *mut f32, groups_ptr: *const u32, heads: c_int, dim: c_int, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_scale_silu(x: *const f32, y: *mut f32, n: c_int, s: f32, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_mul_sigmoid(a: *const f32, b: *const f32, y: *mut f32, n: c_int, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_scale_2sigmoid(x: *const f32, y: *mut f32, n: c_int, s: f32, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_rms_norm_par(x: *const f32, gamma: *const f32, y: *mut f32, rows: c_int, cols: c_int, hc: c_int, eps: f32, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_rms_gate_par(x: *const f32, gamma: *const f32, z: *const f32, y: *mut f32, rows: c_int, cols: c_int, eps: f32, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_indexer_pool(raw: *const f32, pooled: *mut f32, gamma: *const f32, start_group: c_int, groups: c_int, ratio: c_int, dim: c_int, rot_dim: c_int, theta: f32, eps: f32, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_indexer_scores(q: *const f32, pooled: *const f32, scores: *mut f32, groups: c_int, heads: c_int, dim: c_int, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_router_topk(logits: *const f32, out_buf: *mut c_void, experts: c_int, topk: c_int, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_moe_swiglu(arena: *mut c_void, slot_bytes: usize, table: *const c_void, indices: *const c_void, x: *const f32, act: *mut f32, layer: c_int, experts_per_layer: c_int, topk: c_int, hidden: c_int, intermediate: c_int, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_moe_swiglu_cp(arena: *mut c_void, slot_bytes: usize, table: *const c_void, indices: *const c_void, x: *const f32, act: *mut f32, layer: c_int, experts_per_layer: c_int, topk: c_int, hidden: c_int, intermediate: c_int, gate_code: c_int, up_code: c_int, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_q8_0_matmat(w: *const u8, xs: *const f32, ys: *mut f32, rows: c_int, cols: c_int, r: c_int, epilogue: c_int, escale: f32, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_f32_matmat(w: *const f32, xs: *const f32, ys: *mut f32, exp_a: *const f32, dt_bias: *const f32, rows: c_int, cols: c_int, r: c_int, epilogue: c_int, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_q6k_matmat(w: *const u8, xs: *const f32, ys: *mut f32, rows: c_int, cols: c_int, r: c_int, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_rope_partial_seq(x: *mut f32, rows: c_int, heads: c_int, dim: c_int, rot_dim: c_int, theta: f32, base_pos: c_int, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_rope_partial_seq_ind(x: *mut f32, rows: c_int, heads: c_int, dim: c_int, rot_dim: c_int, theta: f32, base_ptr: *const u32, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_copy_at_seq_ind(src: *const f32, src_stride: c_int, dst: *mut f32, dst_stride: c_int, base_ptr: *const u32, n: c_int, r: c_int, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_copy_at_seq(src: *const f32, src_stride: c_int, dst: *mut f32, dst_stride: c_int, base_pos: c_int, n: c_int, r: c_int, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_embed_broadcast_batch(emb: *const f32, wide: *mut f32, streams: c_int, hidden: c_int, r: c_int, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_rms_gate_strided(x: *const f32, gamma: *const f32, z: *const f32, z_stride: c_int, y: *mut f32, rows: c_int, heads: c_int, cols: c_int, eps: f32, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_sdpa_batch(q: *const f32, kcache: *const f32, vcache: *const f32, indices: *const u32, probs: *mut f32, out: *mut f32, counts: *const u32, heads: c_int, kv_heads: c_int, dim: c_int, r: c_int, scale: f32, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_hc_mean_sigmoid_tok(normed: *const f32, gate: *const f32, y: *mut f32, hidden: c_int, hc: c_int, tokens: c_int, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_hc_combine_norm_tok(wide: *mut f32, out: *const f32, inject: *const f32, gamma: *const f32, normed: *mut f32, hidden: c_int, hc: c_int, tokens: c_int, eps: f32, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_q8_0_matvec_epi(w: *const u8, x: *const f32, y: *mut f32, rows: c_int, cols: c_int, epilogue: c_int, escale: f32, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_f32_matvec_sigmoid(w: *const f32, x: *const f32, y: *mut f32, rows: c_int, cols: c_int, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_f32_matvec_gbeta(w: *const f32, x: *const f32, y: *mut f32, exp_a: *const f32, dt_bias: *const f32, rows: c_int, cols: c_int, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_hc_mean_sigmoid(normed: *const f32, gate: *const f32, y: *mut f32, hidden: c_int, hc: c_int, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_moe_down(arena: *mut c_void, slot_bytes: usize, table: *const c_void, indices: *const c_void, weights: *const f32, act: *const f32, acc: *mut f32, layer: c_int, experts_per_layer: c_int, topk: c_int, hidden: c_int, intermediate: c_int, stream: *mut c_void) -> c_int;
}

fn null_stream() -> *mut c_void {
    std::ptr::null_mut()
}

fn upload_f32(values: &[f32]) -> Result<DeviceBuffer, String> {
    let mut buf = DeviceBuffer::new(values.len() * 4).map_err(|e| e.to_string())?;
    let bytes = unsafe {
        std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), values.len() * 4)
    };
    buf.copy_from_host(bytes).map_err(|e| e.to_string())?;
    Ok(buf)
}

fn fptr(buf: &DeviceBuffer) -> *mut f32 {
    buf.pointer().cast::<f32>()
}

fn ptr_at(base: *mut c_void, off_bytes: usize) -> *mut c_void {
    unsafe { (base as *mut u8).add(off_bytes).cast::<c_void>() }
}

fn download_f32(buf: &DeviceBuffer, out: &mut [f32]) -> Result<(), String> {
    let bytes = unsafe {
        std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), out.len() * 4)
    };
    buf.copy_range_to_host(0, bytes).map_err(|e| e.to_string())
}

fn upload_into(buf: &mut DeviceBuffer, values: &[f32]) -> Result<(), String> {
    let bytes = unsafe {
        std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), values.len() * 4)
    };
    buf.copy_from_host_at(0, bytes).map_err(|e| e.to_string())
}

/// A dense matrix resident on the GPU in its stored quant.
struct UpMat {
    buf: DeviceBuffer,
    quant: Quant,
    rows: usize,
    cols: usize,
}

impl UpMat {
    fn upload(m: &Matrix) -> Result<Self, String> {
        let (quant, bytes) = m.upload_source()?;
        let mut buf = DeviceBuffer::new(bytes.len()).map_err(|e| e.to_string())?;
        buf.copy_from_host(&bytes).map_err(|e| e.to_string())?;
        Ok(Self { buf, quant, rows: m.rows, cols: m.cols })
    }

    fn ptr(&self) -> *mut c_void {
        self.buf.pointer()
    }
}

/// One quantized matvec launch (single token row). All launches go to the
/// legacy default stream, so ordering against copies is automatic.
/// matvec with silu(acc * s) epilogue fused (HC down branch).
fn matvec_silu_scale(w: &UpMat, x: *const c_void, y: *mut c_void, s: f32, stream: *mut c_void) -> Result<(), String> {
    if w.quant == crate::dequant::Quant::Q8_0 {
        return launch(unsafe {
            mmh3_cuda_q8_0_matvec_epi(w.ptr().cast::<u8>(), x.cast::<f32>(), y.cast::<f32>(),
                                      w.rows as c_int, w.cols as c_int, 1, s, stream)
        });
    }
    matvec(w, x, y, stream)?;
    launch(unsafe { mmh3_cuda_scale_silu(y.cast::<f32>(), y.cast::<f32>(), w.rows as c_int, s, stream) })
}

/// matvec with 2*sigmoid(acc * s) epilogue fused (HC inject branch).
fn matvec_2sigmoid_scale(w: &UpMat, x: *const c_void, y: *mut c_void, s: f32, stream: *mut c_void) -> Result<(), String> {
    if w.quant == crate::dequant::Quant::Q8_0 {
        return launch(unsafe {
            mmh3_cuda_q8_0_matvec_epi(w.ptr().cast::<u8>(), x.cast::<f32>(), y.cast::<f32>(),
                                      w.rows as c_int, w.cols as c_int, 2, s, stream)
        });
    }
    matvec(w, x, y, stream)?;
    launch(unsafe { mmh3_cuda_scale_2sigmoid(y.cast::<f32>(), y.cast::<f32>(), w.rows as c_int, s, stream) })
}

/// matvec with sigmoid epilogue (SSM beta); F32 fast path.
fn matvec_sigmoid(w: &UpMat, x: *const c_void, y: *mut c_void, stream: *mut c_void) -> Result<(), String> {
    if w.quant == crate::dequant::Quant::F32 {
        return launch(unsafe {
            mmh3_cuda_f32_matvec_sigmoid(w.ptr().cast::<f32>(), x.cast::<f32>(), y.cast::<f32>(),
                                         w.rows as c_int, w.cols as c_int, stream)
        });
    }
    matvec(w, x, y, stream)?;
    launch(unsafe { mmh3_cuda_unary(y.cast::<f32>(), y.cast::<f32>(), w.rows as c_int, 2, 0.0, stream) })
}


/// Batched matvec: ys[t*rows + r] from xs[t*cols + :], weights read once.
/// Dispatches to fused batched kernels by quant; falls back to per-row
/// matvecs for unsupported quants.
fn matmat(w: &UpMat, xs: *const f32, ys: *mut f32, r: usize, stream: *mut c_void) -> Result<(), String> {
    match w.quant {
        crate::dequant::Quant::Q8_0 => launch(unsafe {
            mmh3_cuda_q8_0_matmat(w.ptr().cast::<u8>(), xs, ys, w.rows as c_int, w.cols as c_int, r as c_int, 0, 0.0, stream)
        }),
        crate::dequant::Quant::F32 => launch(unsafe {
            mmh3_cuda_f32_matmat(w.ptr().cast::<f32>(), xs, ys, std::ptr::null(), std::ptr::null(),
                                 w.rows as c_int, w.cols as c_int, r as c_int, 0, stream)
        }),
        crate::dequant::Quant::Q6K => launch(unsafe {
            mmh3_cuda_q6k_matmat(w.ptr().cast::<u8>(), xs, ys, w.rows as c_int, w.cols as c_int, r as c_int, stream)
        }),
        _ => {
            for t in 0..r {
                matvec(w, unsafe { xs.add(t * w.cols) } as *const c_void,
                       unsafe { ys.add(t * w.rows) } as *mut c_void, stream)?;
            }
            Ok(())
        }
    }
}

/// Batched matvec with silu(acc*s) epilogue (HC down branch).
fn matmat_silu_scale(w: &UpMat, xs: *const f32, ys: *mut f32, r: usize, s: f32, stream: *mut c_void) -> Result<(), String> {
    if w.quant == crate::dequant::Quant::Q8_0 {
        return launch(unsafe {
            mmh3_cuda_q8_0_matmat(w.ptr().cast::<u8>(), xs, ys, w.rows as c_int, w.cols as c_int, r as c_int, 1, s, stream)
        });
    }
    for t in 0..r {
        matvec_silu_scale(w, unsafe { xs.add(t * w.cols) } as *const c_void,
                          unsafe { ys.add(t * w.rows) } as *mut c_void, s, stream)?;
    }
    Ok(())
}

/// Batched matvec with 2*sigmoid(acc*s) epilogue (HC inject branch).
fn matmat_2sigmoid_scale(w: &UpMat, xs: *const f32, ys: *mut f32, r: usize, s: f32, stream: *mut c_void) -> Result<(), String> {
    if w.quant == crate::dequant::Quant::Q8_0 {
        return launch(unsafe {
            mmh3_cuda_q8_0_matmat(w.ptr().cast::<u8>(), xs, ys, w.rows as c_int, w.cols as c_int, r as c_int, 2, s, stream)
        });
    }
    for t in 0..r {
        matvec_2sigmoid_scale(w, unsafe { xs.add(t * w.cols) } as *const c_void,
                              unsafe { ys.add(t * w.rows) } as *mut c_void, s, stream)?;
    }
    Ok(())
}

/// Batched matvec with sigmoid epilogue (SSM beta gate).
fn matmat_sigmoid(w: &UpMat, xs: *const f32, ys: *mut f32, r: usize, stream: *mut c_void) -> Result<(), String> {
    if w.quant == crate::dequant::Quant::F32 {
        return launch(unsafe {
            mmh3_cuda_f32_matmat(w.ptr().cast::<f32>(), xs, ys, std::ptr::null(), std::ptr::null(),
                                 w.rows as c_int, w.cols as c_int, r as c_int, 1, stream)
        });
    }
    for t in 0..r {
        matvec_sigmoid(w, unsafe { xs.add(t * w.cols) } as *const c_void,
                       unsafe { ys.add(t * w.rows) } as *mut c_void, stream)?;
    }
    Ok(())
}

/// Batched GatedDeltaNet g: y = neg_exp_a * softplus(alpha@x + dt_bias).
fn matmat_gbeta(w: &UpMat, xs: *const f32, ys: *mut f32, r: usize,
                exp_a: *const f32, dt_bias: *const f32, stream: *mut c_void) -> Result<(), String> {
    if w.quant == crate::dequant::Quant::F32 {
        return launch(unsafe {
            mmh3_cuda_f32_matmat(w.ptr().cast::<f32>(), xs, ys, exp_a, dt_bias,
                                 w.rows as c_int, w.cols as c_int, r as c_int, 2, stream)
        });
    }
    for t in 0..r {
        matvec(w, unsafe { xs.add(t * w.cols) } as *const c_void,
               unsafe { ys.add(t * w.rows) } as *mut c_void, stream)?;
    }
    Ok(())
}

fn matvec(w: &UpMat, x: *const c_void, y: *mut c_void, stream: *mut c_void) -> Result<(), String> {
    let (rows, cols) = (w.rows as c_int, w.cols as c_int);
    let code = unsafe {
        match w.quant {
            Quant::Q4K => mmh3_cuda_q4k_matvec(w.ptr(), x.cast(), y.cast(), rows, cols, stream),
            Quant::Q5K => mmh3_cuda_q5k_matvec(w.ptr(), x.cast(), y.cast(), rows, cols, stream),
            Quant::Q6K => mmh3_cuda_q6k_matvec(w.ptr(), x.cast(), y.cast(), rows, cols, stream),
            Quant::Q8_0 => mmh3_cuda_q8_0_matvec(w.ptr(), x.cast(), y.cast(), rows, cols, stream),
            Quant::F32 => mmh3_cuda_f32_matvec(w.ptr().cast(), x.cast(), y.cast(), rows, cols, stream),
            other => return Err(format!("resident matvec: unsupported quant {other:?}")),
        }
    };
    check(code).map_err(|e| e.to_string())
}

struct ResHc {
    norm: DeviceBuffer,
    down: UpMat,
    up: UpMat,
    inject: UpMat,
}

impl ResHc {
    fn from_cpu(m: &HcMixer) -> Result<Self, String> {
        Ok(Self {
            norm: upload_f32(&m.norm)?,
            down: UpMat::upload(&m.down)?,
            up: UpMat::upload(&m.up)?,
            inject: UpMat::upload(&m.inject)?,
        })
    }
}

struct ResSsm {
    qkv_z: UpMat,
    beta: UpMat,
    alpha: UpMat,
    out_proj: UpMat,
    conv_w: DeviceBuffer,
    dt_bias: DeviceBuffer,
    neg_exp_a: DeviceBuffer,
    norm_gamma: DeviceBuffer,
    value_heads: usize,
    key_heads: usize,
    head_k: usize,
    head_v: usize,
    conv_channels: usize,
}

struct ResAttn {
    q: UpMat,
    k: UpMat,
    v: UpMat,
    out: UpMat,
    q_norm: DeviceBuffer,
    k_norm: DeviceBuffer,
    indexer_q_proj: UpMat,
    indexer_k_proj: UpMat,
    indexer_q_norm: DeviceBuffer,
    indexer_k_norm: DeviceBuffer,
    /// CPU indexer (small BF16 matrices); the mask is computed host-side
    /// from a downloaded mixed row, exactly as in the Metal resident path.
    indexer: QsaIndexer,
}

struct ResMoe {
    router: UpMat,
    gate_shexp: UpMat,
    up_shexp: UpMat,
    down_shexp: UpMat,
    shared_gate: DeviceBuffer,
}

struct ResLayer {
    attn_hc: ResHc,
    ffn_hc: ResHc,
    ssm: Option<ResSsm>,
    attn: Option<ResAttn>,
    moe: ResMoe,
    ple: Option<PleLayer>,
}

/// All dense weights uploaded for resident decode. The embedding table
/// stays on the CPU (one row is uploaded per token).
pub struct CudaResModel {
    hidden: usize,
    hc: usize,
    eps: f32,
    top_k: usize,
    experts: usize,
    expert_intermediate: usize,
    shared_intermediate: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    rope_theta: f32,
    vocabulary: usize,
    embed_cpu: Matrix,
    layers: Vec<ResLayer>,
    /// Per-expert quant codes [layer][expert][gate|up|down] for the batched
    /// MoE kernels; None disables them (per-pick launches instead).
    quant_table: Option<DeviceBuffer>,
    /// Per-layer (gate, up) quant codes on the host (for CP dispatch).
    quant_codes: Option<Vec<[i32; 2]>>,
    head_norm: DeviceBuffer,
    head_down: UpMat,
    head_up: UpMat,
    head: UpMat,
    /// Embedded MTP draft block (blk.{layers} in UD quants), when present.
    draft: Option<Box<ResDraft>>,
}

/// GPU-resident MTP draft block: `eh_proj` input conditioning, one
/// full-attention + MoE layer, and its own HC head mixer (the lm_head
/// itself is the trunk's, shared).
struct ResDraft {
    eh_proj: UpMat,
    /// Optional restricted draft vocabulary head (gathered lm_head rows).
    draft_head: Option<(UpMat, Vec<u32>)>,
    enorm: DeviceBuffer,
    hnorm: DeviceBuffer,
    head_mixer: ResHc,
    layer: ResLayer,
}

/// Replica of qwen4_model::hc_mixer (private there) for the draft block.
fn hc_mixer_cpu(set: &crate::gguf::GgufSet, layer: usize, which: &str, hc_streams: usize) -> Result<HcMixer, String> {
    let p = |n: &str| format!("blk.{layer}.hc_{which}_{n}.weight");
    let norm = load_vector(set, &p("norm"))?;
    let up = load_matrix_transposed(set, set.tensor(&p("up")).ok_or("missing hc up")?)?;
    let down_inject = set.tensor(&p("down_inject"));
    if let Some(info) = down_inject {
        let merged = load_matrix_transposed(set, info)?;
        let down_rows = merged.rows.saturating_sub(hc_streams);
        let (down, inject) = merged.split_rows(down_rows)?;
        Ok(HcMixer { norm, down, up, inject })
    } else {
        let down = load_matrix_transposed(set, set.tensor(&p("down")).ok_or("missing hc down")?)?;
        let inject = load_matrix_transposed(set, set.tensor(&p("inject")).ok_or("missing hc inject")?)?;
        Ok(HcMixer { norm, down, up, inject })
    }
}

impl CudaResModel {
    pub fn from_model(model: &Qwen4Model, set: Option<&crate::gguf::GgufSet>) -> Result<Self, String> {
        let cfg = &model.cfg;
        let mut layers = Vec::with_capacity(model.layers.len());
        for layer in &model.layers {
            let ssm = match &layer.ssm {
                Some(s) => Some(ResSsm {
                    qkv_z: UpMat::upload(&s.qkv_z)?,
                    beta: UpMat::upload(&s.beta)?,
                    alpha: UpMat::upload(&s.alpha)?,
                    out_proj: UpMat::upload(&s.out_proj)?,
                    conv_w: upload_f32(&s.conv_weight)?,
                    dt_bias: upload_f32(&s.dt_bias)?,
                    neg_exp_a: upload_f32(&s.a_log.iter().map(|v| -v.exp()).collect::<Vec<f32>>())?,
                    norm_gamma: upload_f32(&s.norm_weight)?,
                    value_heads: s.value_heads,
                    key_heads: s.key_heads,
                    head_k: s.head_k,
                    head_v: s.head_v,
                    conv_channels: s.conv_channels,
                }),
                None => None,
            };
            let attn = match &layer.attn {
                Some(a) => Some(ResAttn {
                    q: UpMat::upload(&a.q)?,
                    k: UpMat::upload(&a.k)?,
                    v: UpMat::upload(&a.v)?,
                    out: UpMat::upload(&a.out)?,
                    q_norm: upload_f32(&a.q_norm)?,
                    k_norm: upload_f32(&a.k_norm)?,
                    indexer_q_proj: UpMat::upload(&a.indexer.q_proj)?,
                    indexer_k_proj: UpMat::upload(&a.indexer.k_proj)?,
                    indexer_q_norm: upload_f32(&a.indexer.q_norm)?,
                    indexer_k_norm: upload_f32(&a.indexer.k_norm)?,
                    indexer: a.indexer.clone(),
                }),
                None => None,
            };
            layers.push(ResLayer {
                attn_hc: ResHc::from_cpu(&layer.attn_hc)?,
                ffn_hc: ResHc::from_cpu(&layer.ffn_hc)?,
                ssm,
                attn,
                moe: ResMoe {
                    router: UpMat::upload(&layer.moe.router)?,
                    gate_shexp: UpMat::upload(&layer.moe.gate_shexp)?,
                    up_shexp: UpMat::upload(&layer.moe.up_shexp)?,
                    down_shexp: UpMat::upload(&layer.moe.down_shexp)?,
                    shared_gate: upload_f32(&layer.moe.shared_gate)?,
                },
                ple: layer.ple.clone(),
            });
        }
        let quant_table = set.and_then(|set| {
            if std::env::var_os("MMH3_GRAPH_DEBUG").is_some() {
                eprintln!("[graph] building quant table");
            }
            use crate::gguf::GgmlType;
            let blocks_total = if set.tensor(&format!("blk.{}.ffn_gate_exps.weight", cfg.layers)).is_some() {
                cfg.layers + 1
            } else {
                cfg.layers
            };
            let mut codes = vec![0u8; blocks_total * cfg.experts * 3];
            for il in 0..blocks_total {
                for (m, suffix) in ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"].iter().enumerate() {
                    let code = match set.tensor(&format!("blk.{il}.{suffix}.weight")).map(|t| t.dtype) {
                        Some(GgmlType::Q4K) => 0,
                        Some(GgmlType::Q5K) => 1,
                        Some(GgmlType::Q6K) => 2,
                        Some(GgmlType::Q8_0) => 3,
                        _ => return None,
                    };
                    for e in 0..cfg.experts {
                        codes[(il * cfg.experts + e) * 3 + m] = code;
                    }
                }
            }
            let host_codes: Vec<[i32; 2]> = (0..blocks_total)
                .map(|il| [codes[(il * cfg.experts) * 3] as i32, codes[(il * cfg.experts) * 3 + 1] as i32])
                .collect();
            let mut buf = DeviceBuffer::new(codes.len()).ok()?;
            buf.copy_from_host(&codes).ok()?;
            Some((buf, host_codes))
        });
        let (quant_table, quant_codes) = match quant_table {
            Some((buf, codes)) => (Some(buf), Some(codes)),
            None => (None, None),
        };
        if std::env::var_os("MMH3_GRAPH_DEBUG").is_some() {
            eprintln!("[graph] quant_table present: {}", quant_table.is_some());
        }
        // Embedded MTP block (UD quants carry blk.{layers} in the main file).
        let draft = match set {
            Some(set) if set.tensor(&format!("blk.{}.nextn.eh_proj.weight", cfg.layers)).is_some() => {
                Some(Box::new(Self::build_draft(model, set, cfg.layers)?))
            }
            _ => None,
        };
        Ok(Self {
            quant_table,
            quant_codes,
            draft,
            hidden: cfg.hidden,
            hc: cfg.hc_streams,
            eps: cfg.rms_eps,
            top_k: cfg.experts_per_token,
            experts: cfg.experts,
            expert_intermediate: cfg.expert_intermediate,
            shared_intermediate: cfg.shared_intermediate,
            heads: cfg.attention_heads,
            kv_heads: cfg.key_value_heads,
            head_dim: cfg.head_dim,
            rope_dim: cfg.rope_dim,
            rope_theta: cfg.rope_theta,
            vocabulary: cfg.vocabulary,
            embed_cpu: model.embed.clone(),
            layers,
            head_norm: upload_f32(&model.head_norm)?,
            head_down: UpMat::upload(&model.head_down)?,
            head_up: UpMat::upload(&model.head_up)?,
            head: UpMat::upload(&model.head)?,
        })
    }
}

// ---------------------------------------------------------------------------
// Scratch and resident state
// ---------------------------------------------------------------------------

fn zeros_f32(n: usize) -> Result<DeviceBuffer, String> {
    let mut buf = DeviceBuffer::new(n * 4).map_err(|e| e.to_string())?;
    check(unsafe { mmh3_cuda_memset_async(buf.pointer(), 0, n * 4, null_stream()) })
        .map_err(|e| e.to_string())?;
    Ok(buf)
}

fn alloc_f32(n: usize) -> Result<DeviceBuffer, String> {
    DeviceBuffer::new(n * 4).map_err(|e| e.to_string())
}

/// Reused device buffers for one decode step (sized from the model config).
struct Scratch {
    emb: DeviceBuffer,
    wide: DeviceBuffer,
    normed: DeviceBuffer,
    low: DeviceBuffer,
    gate: DeviceBuffer,
    gated: DeviceBuffer,
    mixed: DeviceBuffer,
    inject: DeviceBuffer,
    block_out: DeviceBuffer,
    tmp: DeviceBuffer,
    qkvz: DeviceBuffer,
    conv_out: DeviceBuffer,
    q_h: DeviceBuffer,
    k_h: DeviceBuffer,
    v_h: DeviceBuffer,
    delta_out: DeviceBuffer,
    gated_ssm: DeviceBuffer,
    alpha: DeviceBuffer,
    beta_pre: DeviceBuffer,
    g: DeviceBuffer,
    beta: DeviceBuffer,
    qraw: DeviceBuffer,
    q_buf: DeviceBuffer,
    gate_buf: DeviceBuffer,
    k_buf: DeviceBuffer,
    v_buf: DeviceBuffer,
    attn_concat: DeviceBuffer,
    router_logits: DeviceBuffer,
    exp_tmp: DeviceBuffer,
    exp_acc: DeviceBuffer,
    shared_gate_out: DeviceBuffer,
    shared_up: DeviceBuffer,
    act: DeviceBuffer,
    shared_down: DeviceBuffer,
    logits: DeviceBuffer,
    probs: DeviceBuffer,
    indices: DeviceBuffer,
    iq_buf: DeviceBuffer,
    ik_buf: DeviceBuffer,
    topk_out: DeviceBuffer,
    draft_wide: DeviceBuffer,
    eh_in: DeviceBuffer,
    act_moe: DeviceBuffer,
    params: DeviceBuffer,
    params_host: [u32; 16],
    scores: DeviceBuffer,
    host_scores: Vec<f32>,
    host_mixed: Vec<f32>,
    host_logits: Vec<f32>,
    /// Decode stream: captured kernel launches and graph replays run here.
    /// Null (legacy default stream) when graphs are not in use.
    stream: *mut c_void,
    graphs: Vec<Option<mmh3_cuda::CudaGraph>>,
    graphs_disabled: bool,
    /// Per-row-count captured batched-verify segments (MTP path).
    batch_graphs: Vec<Vec<Option<mmh3_cuda::CudaGraph>>>,
    batch_graphs_disabled: bool,
}

impl Scratch {
    fn sync_stream(&self) -> Result<(), String> {
        mmh3_cuda::stream_synchronize(self.stream).map_err(|e| e.to_string())
    }

    fn new(model: &CudaResModel, use_graphs: bool) -> Result<Self, String> {
        let stream = if use_graphs {
            mmh3_cuda::create_stream().unwrap_or_else(|_| std::ptr::null_mut())
        } else {
            std::ptr::null_mut()
        };
        let (h, hc) = (model.hidden, model.hc);
        let wide_n = h * hc;
        let (mut vh_k, mut channels) = (0usize, 0usize);
        for l in &model.layers {
            if let Some(s) = &l.ssm {
                vh_k = vh_k.max(s.value_heads * s.head_v);
                channels = channels.max(s.conv_channels);
            }
        }
        let qkvz_n = channels + vh_k;
        let probs_n = model.heads * 16384;
        const B: usize = 4; // BATCH_MAX activation rows (MTP verify)
        Ok(Self {
            emb: alloc_f32(h * B)?,
            wide: alloc_f32(wide_n * B)?,
            normed: alloc_f32(wide_n * B)?,
            low: alloc_f32(model.layers[0].attn_hc.down.rows * B)?,
            gate: alloc_f32(wide_n * B)?,
            gated: alloc_f32(wide_n * B)?,
            mixed: alloc_f32(h * B)?,
            inject: alloc_f32(hc * B)?,
            block_out: alloc_f32(h * B)?,
            tmp: alloc_f32(wide_n * B)?,
            qkvz: alloc_f32(qkvz_n * B)?,
            conv_out: alloc_f32(channels * B)?,
            q_h: alloc_f32(vh_k.max(1) * B)?,
            k_h: alloc_f32(vh_k.max(1) * B)?,
            v_h: alloc_f32(vh_k.max(1) * B)?,
            delta_out: alloc_f32(vh_k.max(1) * B)?,
            gated_ssm: alloc_f32(vh_k.max(1) * B)?,
            alpha: alloc_f32(64 * B)?,
            beta_pre: alloc_f32(64 * B)?,
            g: alloc_f32(64 * B)?,
            beta: alloc_f32(64 * B)?,
            qraw: alloc_f32(model.heads * 2 * model.head_dim * B)?,
            q_buf: alloc_f32(model.heads * model.head_dim * B)?,
            gate_buf: alloc_f32(model.heads * model.head_dim * B)?,
            k_buf: alloc_f32(model.kv_heads * model.head_dim * B)?,
            v_buf: alloc_f32(model.kv_heads * model.head_dim * B)?,
            attn_concat: alloc_f32(model.heads * model.head_dim * B)?,
            router_logits: alloc_f32(model.experts * B)?,
            exp_tmp: alloc_f32(h)?,
            exp_acc: alloc_f32(h * B)?,
            shared_gate_out: alloc_f32(model.shared_intermediate)?,
            shared_up: alloc_f32(model.shared_intermediate)?,
            act: alloc_f32(model.shared_intermediate)?,
            shared_down: alloc_f32(h)?,
            logits: alloc_f32(model.vocabulary * B)?,
            probs: alloc_f32(probs_n * B)?,
            indices: alloc_f32(16384 * B)?,
            iq_buf: alloc_f32(512 * B)?,
            ik_buf: alloc_f32(128 * B)?,
            topk_out: alloc_f32(32 * B)?,
            draft_wide: alloc_f32(wide_n)?,
            eh_in: alloc_f32(2 * h)?,
            act_moe: alloc_f32(16 * model.expert_intermediate * B)?,
            params: alloc_f32(16)?,
            params_host: [0u32; 16],
            scores: alloc_f32(1 << 20)?,
            host_scores: vec![0.0f32; 1 << 20],
            host_mixed: vec![0.0f32; h],
            host_logits: vec![0.0f32; model.experts],
            stream,
            graphs: Vec::new(),
            graphs_disabled: stream.is_null(),
            batch_graphs: vec![Vec::new(), Vec::new(), Vec::new(), Vec::new()],
            batch_graphs_disabled: stream.is_null(),
        })
    }
}

struct SsmGpu {
    state: DeviceBuffer,
    conv_state: DeviceBuffer,
}

struct KvGpu {
    k: DeviceBuffer,
    v: DeviceBuffer,
    cap_tokens: usize,
    count: usize,
}

impl KvGpu {
    fn new(cap_tokens: usize, kv_dim: usize) -> Result<Self, String> {
        Ok(Self {
            k: zeros_f32(cap_tokens * kv_dim)?,
            v: zeros_f32(cap_tokens * kv_dim)?,
            cap_tokens,
            count: 0,
        })
    }

    fn ensure(&mut self, tokens: usize, kv_dim: usize) -> Result<bool, String> {
        if tokens <= self.cap_tokens {
            return Ok(false);
        }
        let new_cap = (self.cap_tokens * 2).max(tokens).max(1024);
        let mut k = zeros_f32(new_cap * kv_dim)?;
        let mut v = zeros_f32(new_cap * kv_dim)?;
        let bytes = self.count * kv_dim * 4;
        if bytes > 0 {
            check(unsafe {
                mmh3_cuda_copy_device(k.pointer(), self.k.pointer(), bytes)
            }).map_err(|e| e.to_string())?;
            check(unsafe {
                mmh3_cuda_copy_device(v.pointer(), self.v.pointer(), bytes)
            }).map_err(|e| e.to_string())?;
        }
        self.k = k;
        self.v = v;
        self.cap_tokens = new_cap;
        Ok(true)
    }
}

/// GPU-resident indexer key cache: raw k_proj outputs plus the pooled
/// (normed, roped) group keys computed incrementally on the device.
/// Draft-head decode state: its own KV + indexer caches (unseeded in v1;
/// entries are the draft steps' input tokens, truncated on rejection).
struct DraftState {
    kv: KvGpu,
    indexer: IndexerGpu,
}

impl DraftState {
    fn new(model: &CudaResModel, draft: &ResDraft) -> Result<Self, String> {
        let kv_dim = model.kv_heads * model.head_dim;
        let kv = KvGpu::new(16384, kv_dim)?;
        let idx = &draft.layer.attn.as_ref().expect("draft attn").indexer;
        let cap = 16384usize;
        Ok(Self {
            kv,
            indexer: IndexerGpu {
                raw: zeros_f32(cap * idx.dim)?,
                pooled: zeros_f32((cap / idx.ratio + 1) * idx.dim)?,
                cap_tokens: cap,
                pooled_count: 0,
            },
        })
    }
}

/// Per-row snapshot of SSM recurrent + conv states (one entry per
/// verify row: state after that row's inputs). Restoring row `m`
/// rolls the trunk back to the accepted prefix without replay.
struct SsmSnapshot {
    states: Vec<Option<DeviceBuffer>>,
    convs: Vec<Option<DeviceBuffer>>,
}

impl SsmSnapshot {
    fn alloc(state: &CudaResidentState, layers: usize) -> Result<Self, String> {
        let mut states: Vec<Option<DeviceBuffer>> = (0..layers).map(|_| None).collect();
        let mut convs: Vec<Option<DeviceBuffer>> = (0..layers).map(|_| None).collect();
        for (il, g) in state.ssm.iter().enumerate() {
            if let Some(g) = g {
                states[il] = Some(DeviceBuffer::new(g.state.bytes()).map_err(|e| e.to_string())?);
                convs[il] = Some(DeviceBuffer::new(g.conv_state.bytes()).map_err(|e| e.to_string())?);
            }
        }
        Ok(Self { states, convs })
    }

    fn capture_layer(&self, il: usize, gpu: &SsmGpu, stream: *mut c_void) -> Result<(), String> {
        if let (Some(s), Some(c)) = (&self.states[il], &self.convs[il]) {
            launch(unsafe {
                mmh3_cuda_unary(gpu.state.pointer().cast::<f32>(), s.pointer().cast::<f32>(),
                                (gpu.state.bytes() / 4) as c_int, 0, 1.0, stream)
            })?;
            launch(unsafe {
                mmh3_cuda_unary(gpu.conv_state.pointer().cast::<f32>(), c.pointer().cast::<f32>(),
                                (gpu.conv_state.bytes() / 4) as c_int, 0, 1.0, stream)
            })?;
        }
        Ok(())
    }

    fn restore_layer(&self, il: usize, gpu: &mut SsmGpu, stream: *mut c_void) -> Result<(), String> {
        if let (Some(s), Some(c)) = (&self.states[il], &self.convs[il]) {
            launch(unsafe {
                mmh3_cuda_unary(s.pointer().cast::<f32>(), gpu.state.pointer().cast::<f32>(),
                                (s.bytes() / 4) as c_int, 0, 1.0, stream)
            })?;
            launch(unsafe {
                mmh3_cuda_unary(c.pointer().cast::<f32>(), gpu.conv_state.pointer().cast::<f32>(),
                                (c.bytes() / 4) as c_int, 0, 1.0, stream)
            })?;
        }
        Ok(())
    }
}

struct IndexerGpu {
    raw: DeviceBuffer,
    pooled: DeviceBuffer,
    cap_tokens: usize,
    pooled_count: usize,
}

impl IndexerGpu {
    fn ensure(&mut self, tokens: usize, dim: usize, ratio: usize) -> Result<bool, String> {
        if tokens <= self.cap_tokens {
            return Ok(false);
        }
        let new_cap = (self.cap_tokens * 2).max(tokens).max(1024);
        let mut raw = zeros_f32(new_cap * dim)?;
        let bytes = self.cap_tokens * dim * 4;
        if bytes > 0 {
            check(unsafe { mmh3_cuda_copy_device(raw.pointer(), self.raw.pointer(), bytes) })
                .map_err(|e| e.to_string())?;
        }
        let pooled_groups = new_cap / ratio + 1;
        let mut pooled = zeros_f32(pooled_groups * dim)?;
        let pbytes = self.pooled_count * dim * 4;
        if pbytes > 0 {
            check(unsafe { mmh3_cuda_copy_device(pooled.pointer(), self.pooled.pointer(), pbytes) })
                .map_err(|e| e.to_string())?;
        }
        self.raw = raw;
        self.pooled = pooled;
        self.cap_tokens = new_cap;
        Ok(true)
    }
}

/// Resident decode state transferred from the CPU prefill.
pub struct CudaResidentState {
    ssm: Vec<Option<SsmGpu>>,
    kv: Vec<Option<KvGpu>>,
    indexer: Vec<Option<IndexerGpu>>,
    ple_conv: Vec<f32>,
    ple_ids: Vec<f32>,
}

impl CudaResidentState {
    fn from_cpu(
        model: &CudaResModel,
        ssm_states: &[crate::qwen4::SsmState],
        conv_states: &[Vec<f32>],
        kv: &KvState,
        ple_conv: &[f32],
        ple_ids: &[f32],
    ) -> Result<Self, String> {
        let kv_dim = model.kv_heads * model.head_dim;
        let mut ssm = Vec::with_capacity(model.layers.len());
        let mut kvv = Vec::with_capacity(model.layers.len());
        let mut indexer_gpu = Vec::with_capacity(model.layers.len());
        for (il, layer) in model.layers.iter().enumerate() {
            ssm.push(match &layer.ssm {
                Some(s) => {
                    let raw = &ssm_states[il].data;
                    let need = s.value_heads * s.head_k * s.head_v;
                    let mut padded = vec![0.0f32; need];
                    let n = raw.len().min(need);
                    padded[..n].copy_from_slice(&raw[..n]);
                    let conv = &conv_states[il];
                    let need_c = s.conv_channels * 3;
                    let mut padded_c = vec![0.0f32; need_c];
                    let nc = conv.len().min(need_c);
                    padded_c[..nc].copy_from_slice(&conv[..nc]);
                    Some(SsmGpu {
                        state: upload_f32(&padded)?,
                        conv_state: upload_f32(&padded_c)?,
                    })
                }
                None => None,
            });
            kvv.push(match &layer.attn {
                Some(_) => {
                    let count = kv.len(il);
                    let cap = (count * 2).max(16384);
                    let mut gpu = KvGpu::new(cap, kv_dim)?;
                    let (keys, values) = kv.get(il);
                    if count > 0 {
                        gpu.k.copy_from_host_at(0, unsafe {
                            std::slice::from_raw_parts(keys.as_ptr().cast::<u8>(), keys.len() * 4)
                        }).map_err(|e| e.to_string())?;
                        gpu.v.copy_from_host_at(0, unsafe {
                            std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), values.len() * 4)
                        }).map_err(|e| e.to_string())?;
                    }
                    gpu.count = count;
                    Some(gpu)
                }
                None => None,
            });
            indexer_gpu.push(match &layer.attn {
                Some(attn) => {
                    let idx = &attn.indexer;
                    let count = kv.len(il);
                    let cap = (count * 2).max(16384);
                    let mut raw = zeros_f32(cap * idx.dim)?;
                    if count > 0 {
                        if let Some(keys) = kv.indexer_keys(il) {
                            raw.copy_from_host_at(0, unsafe {
                                std::slice::from_raw_parts(keys.as_ptr().cast::<u8>(), keys.len() * 4)
                            }).map_err(|e| e.to_string())?;
                        }
                    }
                    let pooled_groups = cap / idx.ratio + 1;
                    let mut pooled = zeros_f32(pooled_groups * idx.dim)?;
                    let complete = count / idx.ratio;
                    if complete > 0 {
                        launch(unsafe {
                            mmh3_cuda_indexer_pool(fptr(&raw), fptr(&pooled), fptr(&attn.indexer_k_norm),
                                                   0, complete as c_int, idx.ratio as c_int,
                                                   idx.dim as c_int, idx.rotary_dim as c_int,
                                                   idx.theta, idx.eps, null_stream())
                        })?;
                    }
                    Some(IndexerGpu { raw, pooled, cap_tokens: cap, pooled_count: complete })
                }
                None => None,
            });
        }
        mmh3_cuda::device_synchronize().map_err(|e| e.to_string())?;
        Ok(Self {
            ssm,
            kv: kvv,
            indexer: indexer_gpu,
            ple_conv: ple_conv.to_vec(),
            ple_ids: ple_ids.to_vec(),
        })
    }

    /// Zero-initialized resident state (GPU prefill path).
    fn zero(model: &CudaResModel, ple_conv: &[f32], ple_ids: &[f32]) -> Result<Self, String> {
        let kv_dim = model.kv_heads * model.head_dim;
        let mut ssm = Vec::with_capacity(model.layers.len());
        let mut kvv = Vec::with_capacity(model.layers.len());
        let mut indexer_gpu = Vec::with_capacity(model.layers.len());
        for layer in &model.layers {
            ssm.push(match &layer.ssm {
                Some(s) => Some(SsmGpu {
                    state: zeros_f32(s.value_heads * s.head_k * s.head_v)?,
                    conv_state: zeros_f32(s.conv_channels * 3)?,
                }),
                None => None,
            });
            kvv.push(match &layer.attn {
                Some(_) => Some(KvGpu::new(16384, kv_dim)?),
                None => None,
            });
            indexer_gpu.push(match &layer.attn {
                Some(attn) => {
                    let idx = &attn.indexer;
                    let cap = 16384usize;
                    Some(IndexerGpu {
                        raw: zeros_f32(cap * idx.dim)?,
                        pooled: zeros_f32((cap / idx.ratio + 1) * idx.dim)?,
                        cap_tokens: cap,
                        pooled_count: 0,
                    })
                }
                None => None,
            });
        }
        Ok(Self {
            ssm,
            kv: kvv,
            indexer: indexer_gpu,
            ple_conv: ple_conv.to_vec(),
            ple_ids: ple_ids.to_vec(),
        })
    }
}

// ---------------------------------------------------------------------------
// Block forwards (single token, device-resident)
// ---------------------------------------------------------------------------

/// Device pointer to params_host slot `idx` (u32 params for graph-safe
/// indirect kernel arguments: 0=position, 1=visible_count,
/// 2=complete_groups, 3=pool_start, 4=pool_groups).
fn params_ptr(sc: &Scratch, idx: usize) -> *const u32 {
    unsafe { (sc.params.pointer() as *const u32).add(idx) }
}

fn flush_params(sc: &mut Scratch) -> Result<(), String> {
    let bytes = unsafe {
        std::slice::from_raw_parts(sc.params_host.as_ptr().cast::<u8>(), 64)
    };
    sc.params.copy_from_host_at(0, bytes).map_err(|e| e.to_string())
}

fn launch(code: c_int) -> Result<(), String> {
    check(code).map_err(|e| e.to_string())
}

/// Routing (mirrors MoeGate::route_from_logits).
fn route_from_logits(logits: &[f32], experts: usize, top_k: usize) -> Result<(Vec<usize>, Vec<f32>), String> {
    if top_k > experts {
        return Err(format!("top_k {top_k} exceeds the {experts} router experts"));
    }
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let probs: Vec<f32> = logits.iter().map(|&v| (v - max).exp()).collect();
    let sum: f32 = probs.iter().sum();
    let probs: Vec<f32> = probs.into_iter().map(|v| v / sum).collect();
    let mut order: Vec<usize> = (0..experts).collect();
    order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then(a.cmp(&b)));
    let top = &order[..top_k];
    let top_sum: f32 = top.iter().map(|&i| probs[i]).sum();
    let weights = top.iter().map(|&i| probs[i] / top_sum).collect();
    Ok((top.to_vec(), weights))
}

/// CPU fallback for one expert from its staged mirror (fused dot_row).
fn cpu_expert(w: &ExpertWeights, x: &[f32], hidden: usize, intermediate: usize) -> Result<Vec<f32>, String> {
    let [gate_q, up_q, down_q] = w.quants;
    let gate_per = row_bytes(gate_q, hidden).ok_or("gate row is not block-aligned")?;
    let up_per = row_bytes(up_q, hidden).ok_or("up row is not block-aligned")?;
    let down_per = row_bytes(down_q, intermediate).ok_or("down row is not block-aligned")?;
    let mut act = vec![0.0f32; intermediate];
    for j in 0..intermediate {
        let g = gate_q.dot_row(&w.gate[j * gate_per..(j + 1) * gate_per], x)?;
        let u = up_q.dot_row(&w.up[j * up_per..(j + 1) * up_per], x)?;
        act[j] = (g / (1.0 + (-g).exp())) * u;
    }
    (0..hidden)
        .map(|r| down_q.dot_row(&w.down[r * down_per..(r + 1) * down_per], &act))
        .collect()
}

impl CudaResModel {
    /// HC mix: normed grouped RMSNorm, low-rank silu branch, sigmoid gate
    /// mean, inject. Writes `mixed` [hidden] and `inject` [hc] in scratch.
    fn mix(&self, hc: &ResHc, sc: &mut Scratch) -> Result<(), String> {
        let (hidden, streams, eps) = (self.hidden, self.hc, self.eps);
        launch(unsafe {
            mmh3_cuda_rms_norm_par(fptr(&sc.wide), fptr(&hc.norm), fptr(&sc.normed),
                                   streams as c_int, hidden as c_int, streams as c_int, eps, sc.stream)
        })?;
        self.mix_body(hc, sc)
    }

    /// Fused combine + grouped norm into sc.normed (replaces combine()
    /// followed by the norm inside the next mix()).
    fn combine_norm(&self, hc: &ResHc, sc: &mut Scratch) -> Result<(), String> {
        launch(unsafe {
            mmh3_cuda_hc_combine_norm(fptr(&sc.wide), fptr(&sc.block_out), fptr(&sc.inject),
                                      fptr(&hc.norm), fptr(&sc.normed),
                                      self.hidden as c_int, self.hc as c_int, self.eps, sc.stream)
        })
    }

    /// Mix body assuming sc.normed already holds the grouped-normed input.
    fn mix_body(&self, hc: &ResHc, sc: &mut Scratch) -> Result<(), String> {
        let (hidden, streams) = (self.hidden, self.hc);
        matvec_silu_scale(&hc.down, fptr(&sc.normed) as *mut c_void, fptr(&sc.low) as *mut c_void, 1.0 / streams as f32, sc.stream)?;
        matvec(&hc.up, fptr(&sc.low) as *mut c_void, fptr(&sc.gate) as *mut c_void, sc.stream)?;
        launch(unsafe { mmh3_cuda_hc_mean_sigmoid(fptr(&sc.normed), fptr(&sc.gate), fptr(&sc.mixed), hidden as c_int, streams as c_int, sc.stream) })?;
        matvec_2sigmoid_scale(&hc.inject, fptr(&sc.normed) as *mut c_void, fptr(&sc.inject) as *mut c_void, 1.0 / streams as f32, sc.stream)?;
        Ok(())
    }

    fn combine(&self, sc: &Scratch) -> Result<(), String> {
        launch(unsafe {
            mmh3_cuda_hc_combine(fptr(&sc.wide), fptr(&sc.block_out), fptr(&sc.inject),
                                 1, self.hidden as c_int, self.hc as c_int, sc.stream)
        })
    }

    // ---- Batched (multi-row) pieces for MTP verification -------------------
    // Activation rows are laid out [token][...] in the grown scratch
    // buffers; dense matvecs read weights once for all rows.

    fn mix_batch(&self, hc: &ResHc, sc: &mut Scratch, r: usize) -> Result<(), String> {
        let (hidden, streams, eps) = (self.hidden, self.hc, self.eps);
        launch(unsafe {
            mmh3_cuda_rms_norm_par(fptr(&sc.wide), fptr(&hc.norm), fptr(&sc.normed),
                                   (r * streams) as c_int, hidden as c_int, streams as c_int, eps, sc.stream)
        })?;
        matmat_silu_scale(&hc.down, fptr(&sc.normed), fptr(&sc.low), r, 1.0 / streams as f32, sc.stream)?;
        matmat(&hc.up, fptr(&sc.low), fptr(&sc.gate), r, sc.stream)?;
        launch(unsafe {
            mmh3_cuda_hc_mean_sigmoid_tok(fptr(&sc.normed), fptr(&sc.gate), fptr(&sc.mixed),
                                          hidden as c_int, streams as c_int, r as c_int, sc.stream)
        })?;
        matmat_2sigmoid_scale(&hc.inject, fptr(&sc.normed), fptr(&sc.inject), r, 1.0 / streams as f32, sc.stream)
    }

    fn combine_batch(&self, sc: &mut Scratch, r: usize) -> Result<(), String> {
        launch(unsafe {
            mmh3_cuda_hc_combine(fptr(&sc.wide), fptr(&sc.block_out), fptr(&sc.inject),
                                 r as c_int, self.hidden as c_int, self.hc as c_int, sc.stream)
        })
    }

    fn combine_norm_batch(&self, hc: &ResHc, sc: &mut Scratch, r: usize) -> Result<(), String> {
        launch(unsafe {
            mmh3_cuda_hc_combine_norm_tok(fptr(&sc.wide), fptr(&sc.block_out), fptr(&sc.inject),
                                          fptr(&hc.norm), fptr(&sc.normed),
                                          self.hidden as c_int, self.hc as c_int, r as c_int, self.eps, sc.stream)
        })
    }

    fn ssm_batch(&self, layer: &ResSsm, gpu: &mut SsmGpu, sc: &mut Scratch, r: usize, il: usize, snaps: Option<&[SsmSnapshot]>) -> Result<(), String> {
        let (ch, vh, hk, hv) = (layer.conv_channels, layer.value_heads, layer.head_k, layer.head_v);
        let qkv_rows = layer.qkv_z.rows;
        matmat(&layer.qkv_z, fptr(&sc.mixed), fptr(&sc.qkvz), r, sc.stream)?;
        if layer.alpha.quant == crate::dequant::Quant::F32 {
            matmat_sigmoid(&layer.beta, fptr(&sc.mixed), fptr(&sc.beta), r, sc.stream)?;
            matmat_gbeta(&layer.alpha, fptr(&sc.mixed), fptr(&sc.g), r,
                         fptr(&layer.neg_exp_a), fptr(&layer.dt_bias), sc.stream)?;
        } else {
            matmat(&layer.beta, fptr(&sc.mixed), fptr(&sc.beta_pre), r, sc.stream)?;
            matmat(&layer.alpha, fptr(&sc.mixed), fptr(&sc.alpha), r, sc.stream)?;
            for t in 0..r {
                launch(unsafe {
                    mmh3_cuda_g_beta(ptr_at(sc.alpha.pointer(), t * vh * 4).cast::<f32>(),
                                     ptr_at(sc.beta_pre.pointer(), t * vh * 4).cast::<f32>(),
                                     fptr(&layer.dt_bias), fptr(&layer.neg_exp_a),
                                     ptr_at(sc.g.pointer(), t * vh * 4).cast::<f32>(),
                                     ptr_at(sc.beta.pointer(), t * vh * 4).cast::<f32>(),
                                     vh as c_int, sc.stream)
                })?;
            }
        }
        for t in 0..r {
            // Conv step interleaved per row so the snapshot taken after
            // this row's delta step captures conv state as of this row.
            launch(unsafe {
                mmh3_cuda_conv1d_step(ptr_at(sc.qkvz.pointer(), t * qkv_rows * 4).cast::<f32>(),
                                      fptr(&gpu.conv_state), fptr(&layer.conv_w),
                                      ptr_at(sc.conv_out.pointer(), t * ch * 4).cast::<f32>(),
                                      ch as c_int, sc.stream)
            })?;
            launch(unsafe {
                mmh3_cuda_expand_qkv_par(ptr_at(sc.conv_out.pointer(), t * ch * 4).cast::<f32>(),
                                         ptr_at(sc.q_h.pointer(), t * vh * hk * 4).cast::<f32>(),
                                         ptr_at(sc.k_h.pointer(), t * vh * hk * 4).cast::<f32>(),
                                         ptr_at(sc.v_h.pointer(), t * vh * hv * 4).cast::<f32>(),
                                         layer.key_heads as c_int, vh as c_int,
                                         hk as c_int, hv as c_int, sc.stream)
            })?;
            launch(unsafe {
                mmh3_cuda_delta_step_v2(fptr(&gpu.state),
                                        ptr_at(sc.q_h.pointer(), t * vh * hk * 4).cast::<f32>(),
                                        ptr_at(sc.k_h.pointer(), t * vh * hk * 4).cast::<f32>(),
                                        ptr_at(sc.v_h.pointer(), t * vh * hv * 4).cast::<f32>(),
                                        ptr_at(sc.g.pointer(), t * vh * 4).cast::<f32>(),
                                        ptr_at(sc.beta.pointer(), t * vh * 4).cast::<f32>(),
                                        ptr_at(sc.delta_out.pointer(), t * vh * hv * 4).cast::<f32>(),
                                        vh as c_int, hk as c_int, hv as c_int, sc.stream)
            })?;
            if let Some(snaps) = snaps {
                snaps[t].capture_layer(il, gpu, sc.stream)?;
            }
        }
        launch(unsafe {
            mmh3_cuda_rms_gate_strided(fptr(&sc.delta_out), fptr(&layer.norm_gamma),
                                       ptr_at(sc.qkvz.pointer(), ch * 4).cast::<f32>(), qkv_rows as c_int,
                                       fptr(&sc.gated_ssm), (r * vh) as c_int, vh as c_int,
                                       hv as c_int, self.eps, sc.stream)
        })?;
        matmat(&layer.out_proj, fptr(&sc.gated_ssm), fptr(&sc.block_out), r, sc.stream)
    }

    #[allow(clippy::too_many_arguments)]
    /// Batch attention segment A kernels (projections, KV appends,
    /// indexer pool + scores). Params must be set by the caller:
    /// [0]=base_pos, [3]=pool_start, [4]=pool_groups01, [8+t]=complete_t.
    /// Capacities must already be ensured. Host selection is separate
    /// (attn_batch_select) so segment A can be graph-captured.
    fn attn_batch_part1_core(
        &self,
        layer: &ResAttn,
        kv: &KvGpu,
        indexer: &IndexerGpu,
        sc: &mut Scratch,
        r: usize,
    ) -> Result<(), String> {
        let (heads, kv_heads, dim) = (self.heads as c_int, self.kv_heads as c_int, self.head_dim as c_int);
        let kv_dim = self.kv_heads * self.head_dim;
        let idx = &layer.indexer;
        matmat(&layer.q, fptr(&sc.mixed), fptr(&sc.qraw), r, sc.stream)?;
        for t in 0..r {
            launch(unsafe {
                mmh3_cuda_deinterleave_qg(ptr_at(sc.qraw.pointer(), t * self.heads * 2 * self.head_dim * 4).cast::<f32>(),
                                          ptr_at(sc.q_buf.pointer(), t * self.heads * self.head_dim * 4).cast::<f32>(),
                                          ptr_at(sc.gate_buf.pointer(), t * self.heads * self.head_dim * 4).cast::<f32>(),
                                          heads, dim, sc.stream)
            })?;
        }
        launch(unsafe {
            mmh3_cuda_rms_norm_par(fptr(&sc.q_buf), fptr(&layer.q_norm), fptr(&sc.q_buf),
                                   (r * self.heads) as c_int, dim, 1, self.eps, sc.stream)
        })?;
        launch(unsafe {
            mmh3_cuda_rope_partial_seq_ind(fptr(&sc.q_buf), (r * self.heads) as c_int, heads, dim,
                                       self.rope_dim as c_int, self.rope_theta, params_ptr(sc, 0), sc.stream)
        })?;
        matmat(&layer.k, fptr(&sc.mixed), fptr(&sc.k_buf), r, sc.stream)?;
        launch(unsafe {
            mmh3_cuda_rms_norm_par(fptr(&sc.k_buf), fptr(&layer.k_norm), fptr(&sc.k_buf),
                                   (r * self.kv_heads) as c_int, dim, 1, self.eps, sc.stream)
        })?;
        launch(unsafe {
            mmh3_cuda_rope_partial_seq_ind(fptr(&sc.k_buf), (r * self.kv_heads) as c_int, kv_heads, dim,
                                       self.rope_dim as c_int, self.rope_theta, params_ptr(sc, 0), sc.stream)
        })?;
        matmat(&layer.v, fptr(&sc.mixed), fptr(&sc.v_buf), r, sc.stream)?;
        launch(unsafe {
            mmh3_cuda_copy_at_seq_ind(fptr(&sc.k_buf), kv_dim as c_int, fptr(&kv.k), kv_dim as c_int,
                                  params_ptr(sc, 0), kv_dim as c_int, r as c_int, sc.stream)
        })?;
        launch(unsafe {
            mmh3_cuda_copy_at_seq_ind(fptr(&sc.v_buf), kv_dim as c_int, fptr(&kv.v), kv_dim as c_int,
                                  params_ptr(sc, 0), kv_dim as c_int, r as c_int, sc.stream)
        })?;
        // Indexer: q/k projections, raw appends, pool the (at most one) new
        // group, scores per query row into strided slices.
        matmat(&layer.indexer_q_proj, fptr(&sc.mixed), fptr(&sc.iq_buf), r, sc.stream)?;
        launch(unsafe {
            mmh3_cuda_rms_norm_par(fptr(&sc.iq_buf), fptr(&layer.indexer_q_norm), fptr(&sc.iq_buf),
                                   (r * idx.heads) as c_int, idx.dim as c_int, 1, idx.eps, sc.stream)
        })?;
        launch(unsafe {
            mmh3_cuda_rope_partial_seq_ind(fptr(&sc.iq_buf), (r * idx.heads) as c_int, idx.heads as c_int,
                                       idx.dim as c_int, idx.rotary_dim as c_int, idx.theta,
                                       params_ptr(sc, 0), sc.stream)
        })?;
        matmat(&layer.indexer_k_proj, fptr(&sc.mixed), fptr(&sc.ik_buf), r, sc.stream)?;
        launch(unsafe {
            mmh3_cuda_copy_at_seq_ind(fptr(&sc.ik_buf), idx.dim as c_int, fptr(&indexer.raw), idx.dim as c_int,
                                  params_ptr(sc, 0), idx.dim as c_int, r as c_int, sc.stream)
        })?;
        launch(unsafe {
            mmh3_cuda_indexer_pool_ind(fptr(&indexer.raw), fptr(&indexer.pooled),
                                       fptr(&layer.indexer_k_norm),
                                       params_ptr(sc, 3), params_ptr(sc, 4),
                                       idx.ratio as c_int, idx.dim as c_int,
                                       idx.rotary_dim as c_int, idx.theta, idx.eps, sc.stream)
        })?;
        for t in 0..r {
            if sc.params_host[8 + t] > 0 {
                launch(unsafe {
                    mmh3_cuda_indexer_scores_ind(ptr_at(sc.iq_buf.pointer(), t * idx.heads * idx.dim * 4).cast::<f32>(),
                                                 fptr(&indexer.pooled),
                                                 ptr_at(sc.scores.pointer(), t * 65536 * 4).cast::<f32>(),
                                                 params_ptr(sc, 8 + t),
                                                 idx.heads as c_int, idx.dim as c_int, sc.stream)
                })?;
            }
        }
        Ok(())
    }

    /// Host selection for batched attention (between segment A and B):
    /// sync, download per-row scores, pick visible sets, upload index
    /// segments, publish counts, advance cache counts.
    fn attn_batch_select(
        &self,
        layer: &ResAttn,
        kv: &mut KvGpu,
        indexer: &mut IndexerGpu,
        sc: &mut Scratch,
        base_pos: usize,
        r: usize,
    ) -> Result<(), String> {
        let idx = &layer.indexer;
        // Host selection per row (HF semantics per query), indices uploaded
        // into per-token segments, counts published in params[12+t].
        let budget = (idx.top_k / idx.ratio).max(1);
        for t in 0..r {
            let counts = base_pos + t + 1;
            let complete = counts / idx.ratio;
            if complete > 0 {
                let base = t * 65536;
                let slice = &mut sc.host_scores[base..base + complete];
                let bytes = unsafe {
                    std::slice::from_raw_parts_mut(slice.as_mut_ptr().cast::<u8>(), complete * 4)
                };
                sc.scores.copy_range_to_host(t * 65536 * 4, bytes).map_err(|e| e.to_string())?;
            }
            let mut scored: Vec<(f32, usize)> = (0..complete)
                .map(|g| (sc.host_scores[t * 65536 + g], g)).collect();
            scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            let mut seen = vec![false; counts];
            for &(_score, g) in scored.iter().take(budget) {
                for p in (g * idx.ratio)..((g + 1) * idx.ratio).min(counts) {
                    seen[p] = true;
                }
            }
            for p in (complete * idx.ratio)..counts {
                seen[p] = true;
            }
            let visible: Vec<u32> = seen.iter().enumerate()
                .filter_map(|(p, &m)| m.then_some(p as u32)).collect();
            if visible.len() > 16384 {
                return Err(format!("visible set {} exceeds resident scratch", visible.len()));
            }
            let bytes = unsafe {
                std::slice::from_raw_parts(visible.as_ptr().cast::<u8>(), visible.len() * 4)
            };
            sc.indices.copy_from_host_at(t * 16384 * 4, bytes).map_err(|e| e.to_string())?;
            sc.params_host[12 + t] = visible.len() as u32;
        }
        flush_params(sc)?;
        kv.count = base_pos + r;
        indexer.pooled_count = (base_pos + r) / idx.ratio;
        Ok(())
    }

    fn attn_batch_part2(&self, layer: &ResAttn, kv: &KvGpu, sc: &mut Scratch, r: usize) -> Result<(), String> {
        let (heads, kv_heads, dim) = (self.heads as c_int, self.kv_heads as c_int, self.head_dim as c_int);
        let scale = 1.0 / (self.head_dim as f32).sqrt();
        launch(unsafe {
            mmh3_cuda_sdpa_batch(fptr(&sc.q_buf), fptr(&kv.k), fptr(&kv.v), fptr(&sc.indices).cast::<u32>(),
                                 fptr(&sc.probs), fptr(&sc.attn_concat),
                                 params_ptr(sc, 12), heads, kv_heads, dim, r as c_int, scale, sc.stream)
        })?;
        let n = (r * self.heads * self.head_dim) as c_int;
        launch(unsafe { mmh3_cuda_unary(fptr(&sc.gate_buf), fptr(&sc.gate_buf), n, 2, 0.0, sc.stream) })?;
        launch(unsafe {
            mmh3_cuda_binary(fptr(&sc.attn_concat), fptr(&sc.gate_buf), fptr(&sc.attn_concat), n, 0, sc.stream)
        })?;
        matmat(&layer.out, fptr(&sc.attn_concat), fptr(&sc.block_out), r, sc.stream)
    }

    fn route_batch<C: CachePolicy>(
        &self,
        layer: &ResLayer,
        stream: &mut ExpertStream<C, ExpertDevice>,
        sc: &mut Scratch,
        il: usize,
        r: usize,
    ) -> Result<(), String> {
        let hidden = self.hidden;
        matmat(&layer.moe.router, fptr(&sc.mixed), fptr(&sc.router_logits), r, sc.stream)?;
        for t in 0..r {
            launch(unsafe {
                mmh3_cuda_router_topk(ptr_at(sc.router_logits.pointer(), t * self.experts * 4).cast::<f32>(),
                                      ptr_at(sc.topk_out.pointer(), t * 128),
                                      self.experts as c_int, self.top_k as c_int, sc.stream)
            })?;
        }
        check(unsafe {
            mmh3_cuda_memset_async(fptr(&sc.exp_acc) as *mut c_void, 0, r * hidden * 4, sc.stream)
        }).map_err(|e| e.to_string())?;
        let (arena_ptr, slot_bytes) = match stream.device_mut() {
            ExpertDevice::Cuda(dev) => (dev.arena_ptr(), dev.slot_bytes()),
            _ => return Err("batched verify needs the CUDA expert device".into()),
        };
        let table = self.quant_table.as_ref().ok_or("batched verify needs the quant table")?;
        let [gate_code, up_code] = self.quant_codes.as_ref()
            .and_then(|c| c.get(il).copied()).unwrap_or([0, 0]);
        let use_cp = std::env::var_os("MMH3_NO_MOE_CP").is_none() && hidden % 1024 == 0;
        for t in 0..r {
            let indices_ptr = ptr_at(sc.topk_out.pointer(), t * 128);
            let weights_ptr = ptr_at(sc.topk_out.pointer(), t * 128 + 64).cast::<f32>();
            let x_t = ptr_at(sc.mixed.pointer(), t * hidden * 4).cast::<f32>();
            let act_t = ptr_at(sc.act_moe.pointer(), t * 16 * self.expert_intermediate * 4).cast::<f32>();
            let acc_t = ptr_at(sc.exp_acc.pointer(), t * hidden * 4).cast::<f32>();
            if use_cp {
                let cp = launch(unsafe {
                    mmh3_cuda_moe_swiglu_cp(arena_ptr, slot_bytes, table.pointer(), indices_ptr,
                                            x_t, act_t,
                                            il as c_int, self.experts as c_int, self.top_k as c_int,
                                            hidden as c_int, self.expert_intermediate as c_int,
                                            gate_code, up_code, sc.stream)
                });
                if cp.is_err() {
                    launch(unsafe {
                        mmh3_cuda_moe_swiglu(arena_ptr, slot_bytes, table.pointer(), indices_ptr,
                                             x_t, act_t,
                                             il as c_int, self.experts as c_int, self.top_k as c_int,
                                             hidden as c_int, self.expert_intermediate as c_int, sc.stream)
                    })?;
                }
            } else {
                launch(unsafe {
                    mmh3_cuda_moe_swiglu(arena_ptr, slot_bytes, table.pointer(), indices_ptr,
                                         x_t, act_t,
                                         il as c_int, self.experts as c_int, self.top_k as c_int,
                                         hidden as c_int, self.expert_intermediate as c_int, sc.stream)
                })?;
            }
            launch(unsafe {
                mmh3_cuda_moe_down(arena_ptr, slot_bytes, table.pointer(), indices_ptr,
                                   weights_ptr, act_t, acc_t,
                                   il as c_int, self.experts as c_int, self.top_k as c_int,
                                   hidden as c_int, self.expert_intermediate as c_int, sc.stream)
            })?;
        }
        // Shared expert per row (weights stay L2-hot across rows).
        for t in 0..r {
            let mixed_t = ptr_at(sc.mixed.pointer(), t * hidden * 4).cast::<f32>();
            let block_t = ptr_at(sc.block_out.pointer(), t * hidden * 4).cast::<f32>();
            if layer.moe.gate_shexp.quant == crate::dequant::Quant::Q8_0
                && layer.moe.up_shexp.quant == crate::dequant::Quant::Q8_0
                && std::env::var_os("MMH3_NO_SHEXPFUSE").is_none()
            {
                launch(unsafe {
                    mmh3_cuda_q8_0_swiglu(layer.moe.gate_shexp.ptr().cast::<u8>(),
                                          layer.moe.up_shexp.ptr().cast::<u8>(),
                                          mixed_t, fptr(&sc.act),
                                          self.shared_intermediate as c_int, hidden as c_int, sc.stream)
                })?;
            } else {
                matvec(&layer.moe.gate_shexp, mixed_t as *const c_void, fptr(&sc.shared_gate_out) as *mut c_void, sc.stream)?;
                matvec(&layer.moe.up_shexp, mixed_t as *const c_void, fptr(&sc.shared_up) as *mut c_void, sc.stream)?;
                launch(unsafe {
                    mmh3_cuda_silu_mul(fptr(&sc.shared_gate_out), fptr(&sc.shared_up), fptr(&sc.act),
                                       self.shared_intermediate as c_int, sc.stream)
                })?;
            }
            matvec(&layer.moe.down_shexp, fptr(&sc.act) as *mut c_void, fptr(&sc.shared_down) as *mut c_void, sc.stream)?;
            launch(unsafe {
                mmh3_cuda_sigmoid_dot_scale(mixed_t, fptr(&layer.moe.shared_gate),
                                            fptr(&sc.shared_down), block_t,
                                            hidden as c_int, sc.stream)
            })?;
        }
        launch(unsafe {
            mmh3_cuda_binary(fptr(&sc.exp_acc), fptr(&sc.block_out), fptr(&sc.block_out),
                             (r * hidden) as c_int, 1, sc.stream)
        })
    }

    /// Head mix + lm_head for R rows (logits land in sc.logits).
    fn head_batch(&self, sc: &mut Scratch, r: usize) -> Result<(), String> {
        let (hidden, streams, eps) = (self.hidden, self.hc, self.eps);
        launch(unsafe {
            mmh3_cuda_rms_norm_par(fptr(&sc.wide), fptr(&self.head_norm), fptr(&sc.normed),
                                   (r * streams) as c_int, hidden as c_int, streams as c_int, eps, sc.stream)
        })?;
        matmat_silu_scale(&self.head_down, fptr(&sc.normed), fptr(&sc.low), r, 1.0 / streams as f32, sc.stream)?;
        matmat(&self.head_up, fptr(&sc.low), fptr(&sc.gate), r, sc.stream)?;
        launch(unsafe {
            mmh3_cuda_hc_mean_sigmoid_tok(fptr(&sc.normed), fptr(&sc.gate), fptr(&sc.mixed),
                                          hidden as c_int, streams as c_int, r as c_int, sc.stream)
        })?;
        matmat(&self.head, fptr(&sc.mixed), fptr(&sc.logits), r, sc.stream)
    }

    /// Batched trunk forward over `tokens.len()` consecutive positions
    /// starting at `base_pos` (MTP verification). Returns per-row logits
    /// [rows][vocab]. No CUDA graphs (direct launches); state ends at
    /// base_pos + rows exactly as sequential single-token forwards would
    /// leave it (SSM/conv/PLE evolve row-sequentially, KV/indexer append
    /// in order).
    pub fn forward_batch<C: CachePolicy>(
        &self,
        stream: &mut ExpertStream<C, ExpertDevice>,
        state: &mut CudaResidentState,
        sc: &mut Scratch,
        tokens: &[u32],
        base_pos: usize,
        row_snaps: Option<&mut [SsmSnapshot]>,
        ple_snaps: &mut Vec<(Vec<f32>, Vec<f32>)>,
    ) -> Result<Vec<f32>, String> {
        let r = tokens.len();
        if r == 0 || r > 4 {
            return Err(format!("batched verify rows {r} out of range 1..=4"));
        }
        let (hidden, streams) = (self.hidden, self.hc);
        let wide_n = hidden * streams;
        let use_graphs = !sc.batch_graphs_disabled && !sc.stream.is_null()
            && std::env::var_os("MMH3_NO_BATCH_GRAPHS").is_none();
        for (t, &tok) in tokens.iter().enumerate() {
            let emb = self.embed_cpu.row_vec(tok as usize)?;
            let bytes = unsafe {
                std::slice::from_raw_parts(emb.as_ptr().cast::<u8>(), emb.len() * 4)
            };
            sc.emb.copy_from_host_at(t * hidden * 4, bytes).map_err(|e| e.to_string())?;
        }
        launch(unsafe {
            mmh3_cuda_embed_broadcast_batch(fptr(&sc.emb), fptr(&sc.wide),
                                            streams as c_int, hidden as c_int, r as c_int, sc.stream)
        })?;
        let mut seg = 0usize;
        for (il, layer) in self.layers.iter().enumerate() {
            // PLE island (host) before this layer's segment.
            let mut ple_add = false;
            if let Some(ple) = &layer.ple {
                sc.sync_stream()?;
                let mut wide_cpu = vec![0.0f32; r * wide_n];
                download_f32(&sc.wide, &mut wide_cpu)?;
                ple_snaps.clear();
                for t in 0..r {
                    let row = &wide_cpu[t * wide_n..(t + 1) * wide_n];
                    let injected = ple.forward(row, 1, &[tokens[t]], &mut state.ple_conv, &mut state.ple_ids)?;
                    ple_snaps.push((state.ple_conv.clone(), state.ple_ids.clone()));
                    let bytes = unsafe {
                        std::slice::from_raw_parts(injected.as_ptr().cast::<u8>(), injected.len() * 4)
                    };
                    sc.tmp.copy_from_host_at(t * wide_n * 4, bytes).map_err(|e| e.to_string())?;
                }
                ple_add = true;
            }
            if let Some(ssm) = &layer.ssm {
                let gpu = state.ssm[il].as_mut().ok_or("resident SSM state missing")?;
                self.run_batch_segment(sc, r, seg, use_graphs, |m2, sc| {
                    if ple_add {
                        launch(unsafe {
                            mmh3_cuda_binary(fptr(&sc.wide), fptr(&sc.tmp), fptr(&sc.wide),
                                             (r * wide_n) as c_int, 1, sc.stream)
                        })?;
                    }
                    m2.mix_batch(&layer.attn_hc, sc, r)?;
                    m2.ssm_batch(ssm, gpu, sc, r, il, row_snaps.as_deref())?;
                    m2.combine_batch(sc, r)?;
                    m2.mix_batch(&layer.ffn_hc, sc, r)?;
                    m2.route_batch(layer, stream, sc, il, r)?;
                    m2.combine_batch(sc, r)?;
                    Ok(false)
                })?;
                seg += 1;
            } else if let Some(attn) = &layer.attn {
                let kv = state.kv[il].as_mut().ok_or("resident KV state missing")?;
                let indexer = state.indexer[il].as_mut().ok_or("resident indexer state missing")?;
                let idx = &attn.indexer;
                let kv_dim = self.kv_heads * self.head_dim;
                let grew = kv.ensure(base_pos + r, kv_dim)? | indexer.ensure(base_pos + r, idx.dim, idx.ratio)?;
                if grew && use_graphs {
                    sc.batch_graphs[r - 1].clear();
                }
                let pooled_before = indexer.pooled_count;
                let complete_last = (base_pos + r) / idx.ratio;
                if complete_last > 4096 {
                    return Err("indexer group count exceeds batched score kernel grid".into());
                }
                sc.params_host[0] = base_pos as u32;
                sc.params_host[3] = pooled_before as u32;
                sc.params_host[4] = (complete_last > pooled_before) as u32;
                for t in 0..r {
                    sc.params_host[8 + t] = ((base_pos + t + 1) / idx.ratio) as u32;
                }
                flush_params(sc)?;
                self.run_batch_segment(sc, r, seg, use_graphs, |m2, sc| {
                    if ple_add {
                        launch(unsafe {
                            mmh3_cuda_binary(fptr(&sc.wide), fptr(&sc.tmp), fptr(&sc.wide),
                                             (r * wide_n) as c_int, 1, sc.stream)
                        })?;
                    }
                    m2.mix_batch(&layer.attn_hc, sc, r)?;
                    m2.attn_batch_part1_core(attn, kv, indexer, sc, r).map(|_| false)
                })?;
                seg += 1;
                self.attn_batch_select(attn, kv, indexer, sc, base_pos, r)?;
                self.run_batch_segment(sc, r, seg, use_graphs, |m2, sc| {
                    m2.attn_batch_part2(attn, kv, sc, r)?;
                    m2.combine_batch(sc, r)?;
                    m2.mix_batch(&layer.ffn_hc, sc, r)?;
                    m2.route_batch(layer, stream, sc, il, r)?;
                    m2.combine_batch(sc, r)?;
                    Ok(false)
                })?;
                seg += 1;
            }
        }
        self.run_batch_segment(sc, r, seg, use_graphs, |m2, sc| m2.head_batch(sc, r).map(|_| false))?;
        sc.sync_stream()?;
        let mut logits = vec![0.0f32; r * self.vocabulary];
        download_f32(&sc.logits, &mut logits)?;
        Ok(logits)
    }

    /// Run one batched-verify segment: directly, or via its captured
    /// CUDA graph for this row count (captured on first use).
    fn run_batch_segment<F>(
        &self,
        sc: &mut Scratch,
        r: usize,
        seg: usize,
        use_graphs: bool,
        mut f: F,
    ) -> Result<bool, String>
    where
        F: FnMut(&Self, &mut Scratch) -> Result<bool, String>,
    {
        if !use_graphs || sc.batch_graphs_disabled || sc.stream.is_null() {
            return f(self, sc);
        }
        if sc.batch_graphs[r - 1].len() <= seg {
            sc.batch_graphs[r - 1].resize_with(seg + 1, || None);
        }
        if let Some(g) = sc.batch_graphs[r - 1][seg].as_ref() {
            g.launch(sc.stream).map_err(|e| e.to_string())?;
            return Ok(false);
        }
        if mmh3_cuda::stream_begin_capture(sc.stream).is_err() {
            sc.batch_graphs_disabled = true;
            return f(self, sc);
        }
        let res = f(self, sc);
        let graph = mmh3_cuda::stream_end_capture(sc.stream);
        match (res, graph) {
            (Ok(_), Ok(g)) => {
                sc.batch_graphs[r - 1][seg] = Some(g);
                sc.batch_graphs[r - 1][seg].as_ref().unwrap().launch(sc.stream).map_err(|e| e.to_string())?;
                Ok(false)
            }
            (res, g) => {
                sc.batch_graphs_disabled = true;
                sc.batch_graphs[r - 1].clear();
                drop(g);
                match res {
                    Ok(_) => f(self, sc),
                    Err(e) => Err(e),
                }
            }
        }
    }

    fn ssm_forward(&self, layer: &ResSsm, gpu: &mut SsmGpu, sc: &mut Scratch) -> Result<(), String> {
        matvec(&layer.qkv_z, fptr(&sc.mixed) as *mut c_void, fptr(&sc.qkvz) as *mut c_void, sc.stream)?;
        launch(unsafe {
            mmh3_cuda_conv1d_step(fptr(&sc.qkvz), fptr(&gpu.conv_state), fptr(&layer.conv_w),
                                  fptr(&sc.conv_out), layer.conv_channels as c_int, sc.stream)
        })?;
        let z_ptr = ptr_at(sc.qkvz.pointer(), layer.conv_channels * 4).cast::<f32>();
        if layer.alpha.quant == crate::dequant::Quant::F32 {
            // Fused gates: beta = sigmoid(beta @ x), g = neg_exp_a * softplus(alpha @ x + dt_bias).
            matvec_sigmoid(&layer.beta, fptr(&sc.mixed) as *mut c_void, fptr(&sc.beta) as *mut c_void, sc.stream)?;
            launch(unsafe {
                mmh3_cuda_f32_matvec_gbeta(layer.alpha.ptr().cast::<f32>(), fptr(&sc.mixed),
                                           fptr(&sc.g), fptr(&layer.neg_exp_a), fptr(&layer.dt_bias),
                                           layer.alpha.rows as c_int, layer.alpha.cols as c_int, sc.stream)
            })?;
        } else {
            matvec(&layer.beta, fptr(&sc.mixed) as *mut c_void, fptr(&sc.beta_pre) as *mut c_void, sc.stream)?;
            matvec(&layer.alpha, fptr(&sc.mixed) as *mut c_void, fptr(&sc.alpha) as *mut c_void, sc.stream)?;
            launch(unsafe {
                mmh3_cuda_g_beta(fptr(&sc.alpha), fptr(&sc.beta_pre), fptr(&layer.dt_bias),
                                 fptr(&layer.neg_exp_a), fptr(&sc.g), fptr(&sc.beta),
                                 layer.value_heads as c_int, sc.stream)
            })?;
        }
        launch(unsafe {
            mmh3_cuda_expand_qkv_par(fptr(&sc.conv_out), fptr(&sc.q_h), fptr(&sc.k_h), fptr(&sc.v_h),
                                 layer.key_heads as c_int, layer.value_heads as c_int,
                                 layer.head_k as c_int, layer.head_v as c_int, sc.stream)
        })?;
        launch(unsafe {
            mmh3_cuda_delta_step_v2(fptr(&gpu.state), fptr(&sc.q_h), fptr(&sc.k_h), fptr(&sc.v_h),
                                 fptr(&sc.g), fptr(&sc.beta), fptr(&sc.delta_out),
                                 layer.value_heads as c_int, layer.head_k as c_int,
                                 layer.head_v as c_int, sc.stream)
        })?;
        launch(unsafe {
            mmh3_cuda_rms_gate_par(fptr(&sc.delta_out), fptr(&layer.norm_gamma), z_ptr,
                               fptr(&sc.gated_ssm), layer.value_heads as c_int,
                               layer.head_v as c_int, self.eps, sc.stream)
        })?;
        matvec(&layer.out_proj, fptr(&sc.gated_ssm) as *mut c_void, fptr(&sc.block_out) as *mut c_void, sc.stream)
    }

    /// Attention part 1 (graph segment A): projections, KV append, indexer
    /// q/k + pooling + scores. Returns whether a KV/indexer buffer grew.
    /// Host-side count updates happen in the caller between segments.
    #[allow(clippy::too_many_arguments)]
    fn attn_part1(
        &self,
        layer: &ResAttn,
        kv: &mut KvGpu,
        indexer: &mut IndexerGpu,
        sc: &mut Scratch,
        position: usize,
        with_indexer: bool,
    ) -> Result<bool, String> {
        let (heads, kv_heads, dim) = (self.heads as c_int, self.kv_heads as c_int, self.head_dim as c_int);
        matvec(&layer.q, fptr(&sc.mixed) as *mut c_void, fptr(&sc.qraw) as *mut c_void, sc.stream)?;
        launch(unsafe {
            mmh3_cuda_deinterleave_qg(fptr(&sc.qraw), fptr(&sc.q_buf), fptr(&sc.gate_buf),
                                      heads, dim, sc.stream)
        })?;
        launch(unsafe {
            mmh3_cuda_rms_norm_par(fptr(&sc.q_buf), fptr(&layer.q_norm), fptr(&sc.q_buf),
                                   heads, dim, 1, self.eps, sc.stream)
        })?;
        launch(unsafe {
            mmh3_cuda_rope_partial_ind(fptr(&sc.q_buf), heads, dim, self.rope_dim as c_int,
                                       self.rope_theta, params_ptr(sc, 0), sc.stream)
        })?;
        matvec(&layer.k, fptr(&sc.mixed) as *mut c_void, fptr(&sc.k_buf) as *mut c_void, sc.stream)?;
        launch(unsafe {
            mmh3_cuda_rms_norm_par(fptr(&sc.k_buf), fptr(&layer.k_norm), fptr(&sc.k_buf),
                                   kv_heads, dim, 1, self.eps, sc.stream)
        })?;
        launch(unsafe {
            mmh3_cuda_rope_partial_ind(fptr(&sc.k_buf), kv_heads, dim, self.rope_dim as c_int,
                                       self.rope_theta, params_ptr(sc, 0), sc.stream)
        })?;
        matvec(&layer.v, fptr(&sc.mixed) as *mut c_void, fptr(&sc.v_buf) as *mut c_void, sc.stream)?;
        // Append K/V for this position. Rope uses params[0] (absolute
        // position); cache appends use params[5] (cache index; equal to
        // position on the trunk path, kv.count for the draft head).
        let grew_kv = kv.ensure(kv.count + 1, self.kv_heads * self.head_dim)?;
        let kv_pos = params_ptr(sc, 0);
        let append_pos = params_ptr(sc, 5);
        launch(unsafe {
            mmh3_cuda_copy_at(fptr(&sc.k_buf), fptr(&kv.k), append_pos,
                              (self.kv_heads * self.head_dim) as c_int,
                              (self.kv_heads * self.head_dim) as c_int, sc.stream)
        })?;
        launch(unsafe {
            mmh3_cuda_copy_at(fptr(&sc.v_buf), fptr(&kv.v), append_pos,
                              (self.kv_heads * self.head_dim) as c_int,
                              (self.kv_heads * self.head_dim) as c_int, sc.stream)
        })?;
        if with_indexer {
        // GPU indexer: q/k projections, raw append, pool, scores.
            let idx = &layer.indexer;
            matvec(&layer.indexer_q_proj, fptr(&sc.mixed) as *mut c_void, fptr(&sc.iq_buf) as *mut c_void, sc.stream)?;
            launch(unsafe {
                mmh3_cuda_rms_norm_par(fptr(&sc.iq_buf), fptr(&layer.indexer_q_norm), fptr(&sc.iq_buf),
                                       idx.heads as c_int, idx.dim as c_int, 1, idx.eps, sc.stream)
            })?;
            launch(unsafe {
                mmh3_cuda_rope_partial_ind(fptr(&sc.iq_buf), idx.heads as c_int, idx.dim as c_int,
                                           idx.rotary_dim as c_int, idx.theta, kv_pos, sc.stream)
            })?;
            matvec(&layer.indexer_k_proj, fptr(&sc.mixed) as *mut c_void, fptr(&sc.ik_buf) as *mut c_void, sc.stream)?;
            let grew_idx = indexer.ensure(kv.count + 1, idx.dim, idx.ratio)?;
            launch(unsafe {
                mmh3_cuda_copy_at(fptr(&sc.ik_buf), fptr(&indexer.raw), append_pos,
                                  idx.dim as c_int, idx.dim as c_int, sc.stream)
            })?;
            launch(unsafe {
                mmh3_cuda_indexer_pool_ind(fptr(&indexer.raw), fptr(&indexer.pooled),
                                           fptr(&layer.indexer_k_norm),
                                           params_ptr(sc, 3), params_ptr(sc, 4),
                                           idx.ratio as c_int, idx.dim as c_int,
                                           idx.rotary_dim as c_int, idx.theta, idx.eps, sc.stream)
            })?;
            if sc.params_host[2] > 0 {
                launch(unsafe {
                    mmh3_cuda_indexer_scores_ind(fptr(&sc.iq_buf), fptr(&indexer.pooled), fptr(&sc.scores),
                                                 params_ptr(sc, 2),
                                                 idx.heads as c_int, idx.dim as c_int, sc.stream)
                })?;
            }
            let _ = position;
            return Ok(grew_kv || grew_idx);
        }
        let _ = position;
        Ok(grew_kv)
    }

    /// Host-side indexer selection (shared by the trunk decode path and
    /// the MTP draft step): download group scores (already computed for
    /// `complete` groups), pick the top-budget groups + always-visible
    /// tail, upload the visible index list at offset 0 and publish its
    /// length in params[1]. `total` is the cache entry count.
    fn attn_select(&self, attn: &ResAttn, complete: usize, total: usize, sc: &mut Scratch) -> Result<(), String> {
        let idxr = &attn.indexer;
        sc.sync_stream()?;
        if complete > sc.host_scores.len() {
            return Err("indexer group count exceeds score scratch".into());
        }
        if complete > 0 {
            let score_bytes = unsafe {
                std::slice::from_raw_parts_mut(sc.host_scores.as_mut_ptr().cast::<u8>(), complete * 4)
            };
            sc.scores.copy_range_to_host(0, score_bytes).map_err(|e| e.to_string())?;
        }
        let budget = (idxr.top_k / idxr.ratio).max(1);
        let mut scored: Vec<(f32, usize)> = (0..complete)
            .map(|g| (sc.host_scores[g], g)).collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let mut seen = vec![false; total];
        for &(_score, g) in scored.iter().take(budget) {
            for p in (g * idxr.ratio)..((g + 1) * idxr.ratio).min(total) {
                seen[p] = true;
            }
        }
        for p in (complete * idxr.ratio)..total {
            seen[p] = true;
        }
        let visible: Vec<u32> = seen.iter().enumerate()
            .filter_map(|(p, &m)| m.then_some(p as u32)).collect();
        if visible.len() > 16384 {
            return Err(format!("visible set {} exceeds resident scratch", visible.len()));
        }
        {
            let bytes = unsafe {
                std::slice::from_raw_parts(visible.as_ptr().cast::<u8>(), visible.len() * 4)
            };
            sc.indices.copy_from_host_at(0, bytes).map_err(|e| e.to_string())?;
        }
        sc.params_host[1] = visible.len() as u32;
        flush_params(sc)?;
        Ok(())
    }

    /// Attention part 2 (graph segment B): SDPA over the selected indices
    /// (count in params[1]), sigmoid gate, output projection.
    fn attn_part2(&self, layer: &ResAttn, kv: &KvGpu, sc: &mut Scratch) -> Result<(), String> {
        let (heads, kv_heads, dim) = (self.heads as c_int, self.kv_heads as c_int, self.head_dim as c_int);
        let scale = 1.0 / (self.head_dim as f32).sqrt();
        launch(unsafe {
            mmh3_cuda_sdpa(fptr(&sc.q_buf), fptr(&kv.k), fptr(&kv.v), fptr(&sc.indices).cast::<u32>(),
                           fptr(&sc.probs), fptr(&sc.attn_concat),
                           heads, kv_heads, dim, params_ptr(sc, 1), scale, sc.stream)
        })?;
        launch(unsafe {
            mmh3_cuda_unary(fptr(&sc.gate_buf), fptr(&sc.gate_buf),
                            (self.heads * self.head_dim) as c_int, 2, 0.0, sc.stream)
        })?;
        launch(unsafe {
            mmh3_cuda_binary(fptr(&sc.attn_concat), fptr(&sc.gate_buf), fptr(&sc.attn_concat),
                             (self.heads * self.head_dim) as c_int, 0, sc.stream)
        })?;
        matvec(&layer.out, fptr(&sc.attn_concat) as *mut c_void, fptr(&sc.block_out) as *mut c_void, sc.stream)
    }

    /// Router + routed/shared experts for one layer (graph-safe in the
    /// batched/preloaded mode: no host reads between topk and MoE).
    fn route_and_moe<C: CachePolicy>(
        &self,
        layer: &ResLayer,
        stream: &mut ExpertStream<C, ExpertDevice>,
        sc: &mut Scratch,
        il: usize,
        experts_resident: bool,
        batched: bool,
    ) -> Result<(), String> {
        let hidden = self.hidden;
        matvec(&layer.moe.router, fptr(&sc.mixed) as *mut c_void, fptr(&sc.router_logits) as *mut c_void, sc.stream)?;
        let (chosen, weights) = if batched {
            launch(unsafe {
                mmh3_cuda_router_topk(fptr(&sc.router_logits), sc.topk_out.pointer(),
                                      self.experts as c_int, self.top_k as c_int, sc.stream)
            })?;
            (Vec::new(), Vec::new())
        } else if self.experts <= 256 && self.top_k <= 16 {
            launch(unsafe {
                mmh3_cuda_router_topk(fptr(&sc.router_logits), sc.topk_out.pointer(),
                                      self.experts as c_int, self.top_k as c_int, sc.stream)
            })?;
            sc.sync_stream()?;
            // Layout: indices u32[top_k] at byte 0, weights f32[top_k] at byte 64.
            let mut packed = [0u32; 24];
            let bytes = unsafe {
                std::slice::from_raw_parts_mut(packed.as_mut_ptr().cast::<u8>(), 96)
            };
            sc.topk_out.copy_range_to_host(0, bytes).map_err(|e| e.to_string())?;
            let chosen: Vec<usize> = packed[..self.top_k].iter().map(|&v| v as usize).collect();
            let weights: Vec<f32> = packed[16..16 + self.top_k].iter().map(|&v| f32::from_bits(v)).collect();
            (chosen, weights)
        } else {
            sc.sync_stream()?;
            download_f32(&sc.router_logits, &mut sc.host_logits)?;
            route_from_logits(&sc.host_logits, self.experts, self.top_k)?
        };
        // With every expert preloaded, slots are the linear (layer, expert)
        // index from preload_all: skip the stream enter entirely. The
        // batched kernels read indices/weights from sc.topk_out on-device.
        let mut jobs: Vec<(usize, usize, f32)> = Vec::with_capacity(chosen.len());
        if batched {
            // handled below
        } else if experts_resident {
            for (pick, &expert) in chosen.iter().enumerate() {
                jobs.push((il * self.experts + expert, expert, weights[pick]));
            }
        } else {
            let routing = Routing::new(chosen.clone(), weights.clone())?;
            stream.enter(il, &routing)?;
            for (pick, &expert) in chosen.iter().enumerate() {
                let dev_slot = stream.slot_of(ExpertId::new(il, expert))
                    .ok_or_else(|| format!("expert {expert} has no slot after enter"))?;
                if let Some(staged) = stream.device().weights(dev_slot) {
                    if staged.id != ExpertId::new(il, expert) {
                        return Err(format!(
                            "slot {dev_slot} holds {} but expert {expert} was requested",
                            staged.id
                        ));
                    }
                }
                jobs.push((dev_slot, expert, weights[pick]));
            }
        }
        check(unsafe {
            mmh3_cuda_memset_async(fptr(&sc.exp_acc) as *mut c_void, 0, hidden * 4, sc.stream)
        }).map_err(|e| e.to_string())?;
        let mixed_ptr = fptr(&sc.mixed);
        if batched {
            let (arena_ptr, slot_bytes) = match stream.device_mut() {
                ExpertDevice::Cuda(dev) => (dev.arena_ptr(), dev.slot_bytes()),
                _ => return Err("batched MoE needs the CUDA expert device".into()),
            };
            let table = self.quant_table.as_ref().expect("batched checked by caller");
            let indices_ptr = sc.topk_out.pointer();
            let weights_ptr = ptr_at(sc.topk_out.pointer(), 64).cast::<f32>();
            if std::env::var_os("MMH3_NO_MOE_CP").is_some() || hidden % 1024 != 0 {
                launch(unsafe {
                    mmh3_cuda_moe_swiglu(arena_ptr, slot_bytes, table.pointer(), indices_ptr,
                                         mixed_ptr, fptr(&sc.act_moe),
                                         il as c_int, self.experts as c_int, self.top_k as c_int,
                                         hidden as c_int, self.expert_intermediate as c_int, sc.stream)
                })?;
            } else {
                let [gate_code, up_code] = self.quant_codes.as_ref()
                    .and_then(|c| c.get(il).copied()).unwrap_or([0, 0]);
                let cp = launch(unsafe {
                    mmh3_cuda_moe_swiglu_cp(arena_ptr, slot_bytes, table.pointer(), indices_ptr,
                                            mixed_ptr, fptr(&sc.act_moe),
                                            il as c_int, self.experts as c_int, self.top_k as c_int,
                                            hidden as c_int, self.expert_intermediate as c_int,
                                            gate_code, up_code, sc.stream)
                });
                if let Err(e) = cp {
                    if std::env::var_os("MMH3_GRAPH_DEBUG").is_some() {
                        eprintln!("[cp] layer {il} fell back to warp kernel: {e}");
                    }
                    launch(unsafe {
                        mmh3_cuda_moe_swiglu(arena_ptr, slot_bytes, table.pointer(), indices_ptr,
                                             mixed_ptr, fptr(&sc.act_moe),
                                             il as c_int, self.experts as c_int, self.top_k as c_int,
                                             hidden as c_int, self.expert_intermediate as c_int, sc.stream)
                    })?;
                }
            }
            launch(unsafe {
                mmh3_cuda_moe_down(arena_ptr, slot_bytes, table.pointer(), indices_ptr,
                                   weights_ptr, fptr(&sc.act_moe), fptr(&sc.exp_acc),
                                   il as c_int, self.experts as c_int, self.top_k as c_int,
                                   hidden as c_int, self.expert_intermediate as c_int, sc.stream)
            })?;
        }
        for &(slot, expert, w) in &jobs {
            let computed = match stream.device_mut() {
                ExpertDevice::Cuda(dev) => dev.expert_run_ptrs(
                    slot, hidden, self.expert_intermediate,
                    mixed_ptr, fptr(&sc.exp_tmp),
                ).map_err(|e| e.to_string())?,
                _ => return Err("CUDA resident forward needs the CUDA expert device".into()),
            };
            if !computed {
                sc.sync_stream()?;
                download_f32(&sc.mixed, &mut sc.host_mixed)?;
                let staged = stream.device().weights(slot)
                    .ok_or_else(|| format!("expert {expert} is not staged"))?;
                let out = cpu_expert(staged, &sc.host_mixed, hidden, self.expert_intermediate)?;
                upload_into(&mut sc.exp_tmp, &out)?;
            }
            launch(unsafe {
                mmh3_cuda_axpy(fptr(&sc.exp_acc), fptr(&sc.exp_tmp), w, hidden as c_int, sc.stream)
            })?;
        }
        // Shared expert: down(silu(gate)*up) * sigmoid(shared_gate . x).
        // Fused dual matvec when both projections are Q8_0 (one launch,
        // activation read once, silu in-register); else the 3-kernel chain.
        if layer.moe.gate_shexp.quant == crate::dequant::Quant::Q8_0
            && layer.moe.up_shexp.quant == crate::dequant::Quant::Q8_0
            && std::env::var_os("MMH3_NO_SHEXPFUSE").is_none()
        {
            launch(unsafe {
                mmh3_cuda_q8_0_swiglu(layer.moe.gate_shexp.ptr().cast::<u8>(),
                                      layer.moe.up_shexp.ptr().cast::<u8>(),
                                      mixed_ptr, fptr(&sc.act),
                                      self.shared_intermediate as c_int, hidden as c_int, sc.stream)
            })?;
        } else {
            matvec(&layer.moe.gate_shexp, mixed_ptr as *mut c_void, fptr(&sc.shared_gate_out) as *mut c_void, sc.stream)?;
            matvec(&layer.moe.up_shexp, mixed_ptr as *mut c_void, fptr(&sc.shared_up) as *mut c_void, sc.stream)?;
            launch(unsafe {
                mmh3_cuda_silu_mul(fptr(&sc.shared_gate_out), fptr(&sc.shared_up), fptr(&sc.act),
                                   self.shared_intermediate as c_int, sc.stream)
            })?;
        }
        matvec(&layer.moe.down_shexp, fptr(&sc.act) as *mut c_void, fptr(&sc.shared_down) as *mut c_void, sc.stream)?;
        launch(unsafe {
            mmh3_cuda_sigmoid_dot_scale(mixed_ptr, fptr(&layer.moe.shared_gate),
                                        fptr(&sc.shared_down), fptr(&sc.block_out),
                                        hidden as c_int, sc.stream)
        })?;
        launch(unsafe {
            mmh3_cuda_binary(fptr(&sc.exp_acc), fptr(&sc.block_out), fptr(&sc.block_out),
                             hidden as c_int, 1, sc.stream)
        })?;
        Ok(())
    }

    /// Head mix (same shape as an HC mix, inject unused) + lm_head matvec.
    fn head_logits(&self, sc: &mut Scratch) -> Result<(), String> {
        let (hidden, streams, eps) = (self.hidden, self.hc, self.eps);
        launch(unsafe {
            mmh3_cuda_rms_norm_par(fptr(&sc.wide), fptr(&self.head_norm), fptr(&sc.normed),
                                   streams as c_int, hidden as c_int, streams as c_int, eps, sc.stream)
        })?;
        matvec_silu_scale(&self.head_down, fptr(&sc.normed) as *mut c_void, fptr(&sc.low) as *mut c_void, 1.0 / streams as f32, sc.stream)?;
        matvec(&self.head_up, fptr(&sc.low) as *mut c_void, fptr(&sc.gate) as *mut c_void, sc.stream)?;
        launch(unsafe { mmh3_cuda_hc_mean_sigmoid(fptr(&sc.normed), fptr(&sc.gate), fptr(&sc.mixed), hidden as c_int, streams as c_int, sc.stream) })?;
        matvec(&self.head, fptr(&sc.mixed) as *mut c_void, fptr(&sc.logits) as *mut c_void, sc.stream)
    }

    /// Run one layer segment: directly, or via its captured CUDA graph
    /// (captured on first use in graph mode). Returns the body's buffer
    /// growth flag (always false on replay).
    fn run_segment<F>(
        &self,
        sc: &mut Scratch,
        seg: usize,
        use_graphs: bool,
        mut f: F,
    ) -> Result<bool, String>
    where
        F: FnMut(&Self, &mut Scratch) -> Result<bool, String>,
    {
        if !use_graphs || sc.graphs_disabled || sc.stream.is_null() {
            return f(self, sc);
        }
        if sc.graphs.len() <= seg {
            sc.graphs.resize_with(seg + 1, || None);
        }
        if let Some(g) = sc.graphs[seg].as_ref() {
            g.launch(sc.stream).map_err(|e| e.to_string())?;
            return Ok(false);
        }
        if let Err(e) = mmh3_cuda::stream_begin_capture(sc.stream) {
            if std::env::var_os("MMH3_GRAPH_DEBUG").is_some() {
                eprintln!("[graph] seg {seg} begin_capture failed: {e}");
            }
            sc.graphs_disabled = true;
            return f(self, sc);
        }
        let r = f(self, sc);
        let graph = mmh3_cuda::stream_end_capture(sc.stream);
        if std::env::var_os("MMH3_GRAPH_DEBUG").is_some() {
            eprintln!("[graph] seg {seg} captured: run_ok={} graph={:?}", r.is_ok(), graph.as_ref().map(|_| "ok").unwrap_or("ERR"));
        }
        match (r, graph) {
            (Ok(_), Ok(g)) => {
                sc.graphs[seg] = Some(g);
                sc.graphs[seg].as_ref().unwrap().launch(sc.stream).map_err(|e| e.to_string())?;
                Ok(false)
            }
            (r, g) => {
                sc.graphs_disabled = true;
                sc.graphs.clear();
                drop(g);
                match r {
                    Ok(_) => f(self, sc),
                    Err(e) => Err(e),
                }
            }
        }
    }

    fn build_draft(model: &Qwen4Model, set: &crate::gguf::GgufSet, block: usize) -> Result<ResDraft, String> {
        let cfg = &model.cfg;
        let p = |n: &str| format!("blk.{block}.{n}");
        let get = |name: &str| -> Result<&crate::gguf::TensorInfo, String> {
            set.tensor(name).ok_or_else(|| format!("missing tensor {name}"))
        };
        let eh_proj = UpMat::upload(&load_matrix_transposed(set, get(&p("nextn.eh_proj.weight"))?)?)?;
        let enorm = upload_f32(&load_vector(set, &p("nextn.enorm.weight"))?)?;
        let hnorm = upload_f32(&load_vector(set, &p("nextn.hnorm.weight"))?)?;
        let head_down_m = load_matrix_transposed(set, get(&p("nextn.hc_head_down.weight"))?)?;
        let head_mixer_cpu = HcMixer {
            norm: load_vector(set, &p("nextn.hc_head_norm.weight"))?,
            down: head_down_m.clone(),
            up: load_matrix_transposed(set, get(&p("nextn.hc_head_up.weight"))?)?,
            inject: Matrix::new(
                cfg.hc_streams,
                head_down_m.cols,
                vec![0.0; cfg.hc_streams * head_down_m.cols],
            )?,
        };
        let attn_cpu = FullAttention::from_gguf(set, block, cfg)?;
        let moe_cpu = MoeGate::from_gguf(set, block, cfg)?;
        let attn = ResAttn {
            q: UpMat::upload(&attn_cpu.q)?,
            k: UpMat::upload(&attn_cpu.k)?,
            v: UpMat::upload(&attn_cpu.v)?,
            out: UpMat::upload(&attn_cpu.out)?,
            q_norm: upload_f32(&attn_cpu.q_norm)?,
            k_norm: upload_f32(&attn_cpu.k_norm)?,
            indexer_q_proj: UpMat::upload(&attn_cpu.indexer.q_proj)?,
            indexer_k_proj: UpMat::upload(&attn_cpu.indexer.k_proj)?,
            indexer_q_norm: upload_f32(&attn_cpu.indexer.q_norm)?,
            indexer_k_norm: upload_f32(&attn_cpu.indexer.k_norm)?,
            indexer: attn_cpu.indexer.clone(),
        };
        let moe = ResMoe {
            router: UpMat::upload(&moe_cpu.router)?,
            gate_shexp: UpMat::upload(&moe_cpu.gate_shexp)?,
            up_shexp: UpMat::upload(&moe_cpu.up_shexp)?,
            down_shexp: UpMat::upload(&moe_cpu.down_shexp)?,
            shared_gate: upload_f32(&moe_cpu.shared_gate)?,
        };
        let draft_head = crate::qwen4_generate::draft_vocab_ids(set, 49152).ok().and_then(|ids| {
            let rows: Vec<usize> = ids.iter().map(|&i| i as usize).collect();
            model.head.gather_rows(&rows).ok()
                .and_then(|m| UpMat::upload(&m).ok().map(|u| (u, ids)))
        });
        Ok(ResDraft {
            eh_proj,
            draft_head,
            enorm,
            hnorm,
            head_mixer: ResHc::from_cpu(&head_mixer_cpu)?,
            layer: ResLayer {
                attn_hc: ResHc::from_cpu(&hc_mixer_cpu(set, block, "attn", cfg.hc_streams)?)?,
                ffn_hc: ResHc::from_cpu(&hc_mixer_cpu(set, block, "ffn", cfg.hc_streams)?)?,
                ssm: None,
                attn: Some(attn),
                moe,
                ple: None,
            },
        })
    }

    /// Shared draft prefix: eh_in[^] = [enorm(emb(token)) ; hnorm_s(h)]
    /// with h already in sc.draft_wide; writes per-stream eh_proj outputs
    /// back into sc.draft_wide slices.
    fn eh_prefix(&self, draft: &ResDraft, sc: &mut Scratch, token: u32) -> Result<(), String> {
        let (hidden, streams, eps) = (self.hidden, self.hc, self.eps);
        let emb = self.embed_cpu.row_vec(token as usize)?;
        let emb_bytes = unsafe {
            std::slice::from_raw_parts(emb.as_ptr().cast::<u8>(), emb.len() * 4)
        };
        sc.emb.copy_from_host_at(0, emb_bytes).map_err(|e| e.to_string())?;
        launch(unsafe {
            mmh3_cuda_rms_norm_par(fptr(&sc.emb), fptr(&draft.enorm), fptr(&sc.eh_in),
                                   1, hidden as c_int, 1, eps, sc.stream)
        })?;
        launch(unsafe {
            mmh3_cuda_rms_norm_par(fptr(&sc.draft_wide), fptr(&draft.hnorm), fptr(&sc.normed),
                                   streams as c_int, hidden as c_int, streams as c_int, eps, sc.stream)
        })?;
        for s in 0..streams {
            launch(unsafe {
                mmh3_cuda_unary(ptr_at(sc.normed.pointer(), s * hidden * 4).cast::<f32>(),
                                ptr_at(sc.eh_in.pointer(), hidden * 4).cast::<f32>(),
                                hidden as c_int, 0, 1.0, sc.stream)
            })?;
            matvec(&draft.eh_proj, fptr(&sc.eh_in) as *const c_void,
                   ptr_at(sc.draft_wide.pointer(), s * hidden * 4), sc.stream)?;
        }
        Ok(())
    }

    /// Seed-only draft step: appends this token's draft-attention K/V
    /// (h already uploaded into sc.draft_wide by the caller).
    fn draft_seed_step(
        &self,
        draft: &ResDraft,
        dstate: &mut DraftState,
        sc: &mut Scratch,
        token: u32,
        position: usize,
    ) -> Result<(), String> {
        let attn = draft.layer.attn.as_ref().expect("draft attn present");
        self.eh_prefix(draft, sc, token)?;
        std::mem::swap(&mut sc.wide, &mut sc.draft_wide);
        let result = (|| -> Result<(), String> {
            self.mix(&draft.layer.attn_hc, sc)?;
            let use_indexer = dstate.kv.count + 1 > 2048;
            let complete = (dstate.kv.count + 1) / attn.indexer.ratio;
            sc.params_host[0] = position as u32;
            sc.params_host[5] = dstate.kv.count as u32;
            sc.params_host[2] = complete as u32;
            sc.params_host[3] = dstate.indexer.pooled_count as u32;
            sc.params_host[4] = (complete > dstate.indexer.pooled_count) as u32;
            flush_params(sc)?;
            self.attn_part1(attn, &mut dstate.kv, &mut dstate.indexer, sc, position, use_indexer)?;
            dstate.kv.count += 1;
            dstate.indexer.pooled_count = complete;
            Ok(())
        })();
        std::mem::swap(&mut sc.wide, &mut sc.draft_wide);
        result
    }

    /// One MTP draft step: predicts the token after `token` (at absolute
    /// `position`) from the trunk residual `h`. When `h_trunk_row` is
    /// Some, h is copied from that row of the batched wide buffer;
    /// otherwise h is the previous draft step's output (kept in
    /// sc.draft_wide). Returns the drafted token id.
    #[allow(clippy::too_many_arguments)]
    fn draft_step<C: CachePolicy>(
        &self,
        draft: &ResDraft,
        dstate: &mut DraftState,
        stream: &mut ExpertStream<C, ExpertDevice>,
        sc: &mut Scratch,
        token: u32,
        position: usize,
        h_trunk_row: Option<usize>,
    ) -> Result<u32, String> {
        let (hidden, streams, eps) = (self.hidden, self.hc, self.eps);
        let wide_n = hidden * streams;
        if let Some(row) = h_trunk_row {
            launch(unsafe {
                mmh3_cuda_unary(ptr_at(sc.wide.pointer(), row * wide_n * 4).cast::<f32>(),
                                fptr(&sc.draft_wide), wide_n as c_int, 0, 1.0, sc.stream)
            })?;
        }
        self.eh_prefix(draft, sc, token)?;
        std::mem::swap(&mut sc.wide, &mut sc.draft_wide);
        let result = (|| -> Result<u32, String> {
            let attn = draft.layer.attn.as_ref().expect("draft attn present");
            self.mix(&draft.layer.attn_hc, sc)?;
            // With <=2048 cached entries the QSA budget (512 groups)
            // covers everything: skip indexer scoring/selection.
            let use_indexer = dstate.kv.count + 1 > 2048;
            let complete = (dstate.kv.count + 1) / attn.indexer.ratio;
            sc.params_host[0] = position as u32;
            sc.params_host[5] = dstate.kv.count as u32;
            sc.params_host[2] = complete as u32;
            sc.params_host[3] = dstate.indexer.pooled_count as u32;
            sc.params_host[4] = (complete > dstate.indexer.pooled_count) as u32;
            flush_params(sc)?;
            self.attn_part1(attn, &mut dstate.kv, &mut dstate.indexer, sc, position, use_indexer)?;
            dstate.kv.count += 1;
            dstate.indexer.pooled_count = complete;
            if use_indexer {
                self.attn_select(attn, complete, dstate.kv.count, sc)?;
            } else {
                let visible: Vec<u32> = (0..dstate.kv.count as u32).collect();
                let bytes = unsafe {
                    std::slice::from_raw_parts(visible.as_ptr().cast::<u8>(), visible.len() * 4)
                };
                sc.indices.copy_from_host_at(0, bytes).map_err(|e| e.to_string())?;
                sc.params_host[1] = visible.len() as u32;
                flush_params(sc)?;
            }
            self.attn_part2(attn, &dstate.kv, sc)?;
            self.combine(sc)?;
            self.mix(&draft.layer.ffn_hc, sc)?;
            self.route_and_moe(&draft.layer, stream, sc, self.layers.len(), true, true)?;
            self.combine(sc)?;
            self.mix(&draft.head_mixer, sc)?;
            if let Some((sub, ids)) = &draft.draft_head {
                matvec(sub, fptr(&sc.mixed) as *const c_void, fptr(&sc.logits) as *mut c_void, sc.stream)?;
                sc.sync_stream()?;
                let mut logits = vec![0.0f32; sub.rows];
                download_f32(&sc.logits, &mut logits)?;
                return Ok(ids[crate::qwen4_model::argmax_last(&logits)] as u32);
            }
            matvec(&self.head, fptr(&sc.mixed) as *const c_void, fptr(&sc.logits) as *mut c_void, sc.stream)?;
            sc.sync_stream()?;
            let mut logits = vec![0.0f32; self.vocabulary];
            download_f32(&sc.logits, &mut logits)?;
            Ok(crate::qwen4_model::argmax_last(&logits) as u32)
        })();
        std::mem::swap(&mut sc.wide, &mut sc.draft_wide);
        result
    }

    /// Single-token resident forward; returns the full-vocab logits.
    pub fn forward_token<C: CachePolicy>(
        &self,
        stream: &mut ExpertStream<C, ExpertDevice>,
        experts_resident: bool,
        state: &mut CudaResidentState,
        sc: &mut Scratch,
        token: u32,
        position: usize,
    ) -> Result<Vec<f32>, String> {
        let (hidden, streams) = (self.hidden, self.hc);
        let batched = experts_resident && self.quant_table.is_some()
            && self.experts <= 256 && self.top_k <= 16;
        let use_graphs = batched && !sc.stream.is_null() && !sc.graphs_disabled;
        // Per-token device params (position first; the rest per segment).
        sc.params_host[0] = position as u32;
        sc.params_host[5] = position as u32;
        flush_params(sc)?;
        // Embedding row upload (host copy before any segment launches).
        let emb = self.embed_cpu.row_vec(token as usize)?;
        upload_into(&mut sc.emb, &emb)?;
        let mut seg = 0usize;
        for (il, layer) in self.layers.iter().enumerate() {
            // PLE island (host) between segments: download the wide
            // residual, run the CPU PLE step, upload the injection; the
            // add itself is the first kernel of this layer's segment.
            if let Some(ple) = &layer.ple {
                sc.sync_stream()?;
                let mut res_cpu = vec![0.0f32; hidden * streams];
                download_f32(&sc.wide, &mut res_cpu)?;
                let injected = ple.forward(&res_cpu, 1, &[token], &mut state.ple_conv, &mut state.ple_ids)?;
                upload_into(&mut sc.tmp, &injected)?;
            }
            let ple_add = layer.ple.is_some();
            if let Some(ssm) = &layer.ssm {
                let gpu = state.ssm[il].as_mut().ok_or("resident SSM state missing")?;
                let grew = self.run_segment(sc, seg, use_graphs, |m2, sc| {
                    if il == 0 {
                        launch(unsafe {
                            mmh3_cuda_embed_broadcast(fptr(&sc.emb), fptr(&sc.wide),
                                                      streams as c_int, hidden as c_int, sc.stream)
                        })?;
                    }
                    if ple_add {
                        launch(unsafe {
                            mmh3_cuda_binary(fptr(&sc.wide), fptr(&sc.tmp), fptr(&sc.wide),
                                             (hidden * streams) as c_int, 1, sc.stream)
                        })?;
                    }
                    m2.mix(&layer.attn_hc, sc)?;
                    m2.ssm_forward(ssm, gpu, sc)?;
                    if std::env::var_os("MMH3_NO_COMBINEFUSE").is_none() && hidden % 4 == 0 {
                        m2.combine_norm(&layer.ffn_hc, sc)?;
                        m2.mix_body(&layer.ffn_hc, sc)?;
                    } else {
                        m2.combine(sc)?;
                        m2.mix(&layer.ffn_hc, sc)?;
                    }
                    m2.route_and_moe(layer, stream, sc, il, experts_resident, batched)?;
                    m2.combine(sc)?;
                    Ok(false)
                })?;
                seg += 1;
                if grew {
                    sc.graphs_disabled = true;
                    sc.graphs.clear();
                }
            } else if let Some(attn) = &layer.attn {
                let kv = state.kv[il].as_mut().ok_or("resident KV state missing")?;
                let indexer = state.indexer[il].as_mut().ok_or("resident indexer state missing")?;
                // Buffer growth would invalidate captured graphs: pre-check.
                let idxr = &attn.indexer;
                let old = kv.count;
                let complete = (old + 1) / idxr.ratio;
                if (old + 1 > kv.cap_tokens || old + 1 > indexer.cap_tokens) && use_graphs {
                    sc.graphs_disabled = true;
                    sc.graphs.clear();
                }
                sc.params_host[2] = complete as u32;
                sc.params_host[3] = indexer.pooled_count as u32;
                sc.params_host[4] = (complete > indexer.pooled_count) as u32;
                flush_params(sc)?;
                let grew = self.run_segment(sc, seg, use_graphs, |m2, sc| {
                    if il == 0 {
                        launch(unsafe {
                            mmh3_cuda_embed_broadcast(fptr(&sc.emb), fptr(&sc.wide),
                                                      streams as c_int, hidden as c_int, sc.stream)
                        })?;
                    }
                    if ple_add {
                        launch(unsafe {
                            mmh3_cuda_binary(fptr(&sc.wide), fptr(&sc.tmp), fptr(&sc.wide),
                                             (hidden * streams) as c_int, 1, sc.stream)
                        })?;
                    }
                    m2.mix(&layer.attn_hc, sc)?;
                    m2.attn_part1(attn, kv, indexer, sc, position, true)
                })?;
                seg += 1;
                if grew {
                    sc.graphs_disabled = true;
                    sc.graphs.clear();
                }
                // Host selection between segments.
                kv.count += 1;
                indexer.pooled_count = complete;
                self.attn_select(attn, complete, kv.count, sc)?;
                self.run_segment(sc, seg, use_graphs, |m2, sc| {
                    m2.attn_part2(attn, kv, sc)?;
                    if std::env::var_os("MMH3_NO_COMBINEFUSE").is_none() && hidden % 4 == 0 {
                        m2.combine_norm(&layer.ffn_hc, sc)?;
                        m2.mix_body(&layer.ffn_hc, sc)?;
                    } else {
                        m2.combine(sc)?;
                        m2.mix(&layer.ffn_hc, sc)?;
                    }
                    m2.route_and_moe(layer, stream, sc, il, experts_resident, batched)?;
                    m2.combine(sc)?;
                    Ok(false)
                })?;
                seg += 1;
            }
        }
        self.run_segment(sc, seg, use_graphs, |m2, sc| m2.head_logits(sc).map(|_| false))?;
        sc.sync_stream()?;
        let mut logits = vec![0.0f32; self.vocabulary];
        download_f32(&sc.logits, &mut logits)?;
        Ok(logits)
    }
}

/// Prefill on the CPU model, transfer state, then decode resident.
/// `experts` is the streaming evaluator (with optional preload).
pub fn generate<C: CachePolicy>(
    model: &Qwen4Model,
    res: &CudaResModel,
    mut experts: Qwen4ExpertStream<C, ExpertDevice>,
    tokenizer: &Tokenizer,
    options: &GenerateOptions,
    experts_preloaded: bool,
) -> Result<String, String> {
    let prompt_ids = tokenizer.encode(&options.prompt);
    if prompt_ids.is_empty() {
        return Ok(String::new());
    }
    let ple_channels = model.cfg.hc_streams * model.cfg.hidden;
    let ple_state_len = model.cfg.ple_conv_kernel.saturating_sub(1) * model.cfg.ple_ngram_size;
    let mut ple_conv = vec![0.0f32; ple_channels * ple_state_len];
    let mut ple_ids = vec![
        model.cfg.ple_eos_token as f32;
        model.cfg.ple_ngram_size.saturating_sub(1)
    ];
    let gpu_prefill = experts_preloaded && res.quant_table.is_some()
        && std::env::var_os("MMH3_NO_GPU_PREFILL").is_none();
    let use_graphs = experts_preloaded && res.quant_table.is_some()
        && std::env::var_os("MMH3_NO_GRAPHS").is_none();
    let mut sc = Scratch::new(res, use_graphs || gpu_prefill)?;
    let vocab0 = model.cfg.vocabulary;
    let (mut state, mut logits, mut experts) = if gpu_prefill {
        // GPU prefill: prompt chunks through the batched forward from a
        // zero state (SSM recurrent steps are exact per token).
        let mut state = CudaResidentState::zero(res, &ple_conv, &ple_ids)?;
        let mut ple_snaps: Vec<(Vec<f32>, Vec<f32>)> = Vec::new();
        let mut last_logits = vec![0.0f32; vocab0];
        let mut done = 0usize;
        for chunk in prompt_ids.chunks(4) {
            let out = res.forward_batch(experts.stream_mut(), &mut state, &mut sc, chunk, done, None, &mut ple_snaps)?;
            last_logits.copy_from_slice(&out[(chunk.len() - 1) * vocab0..chunk.len() * vocab0]);
            done += chunk.len();
        }
        (state, last_logits, experts)
    } else {
        let (mut ssm_states, mut ssm_conv_states) = model.new_states();
        let mut kv = KvState::new();
        let top_k = model.cfg.experts_per_token;
        let shared = std::rc::Rc::new(std::cell::RefCell::new(experts));
        let mut callback = {
            let shared = shared.clone();
            move |layer: usize, x: &[f32], tokens: usize, ids: &[usize], weights: &[f32]| {
                shared.borrow_mut().evaluate(layer, x, tokens, ids, weights, top_k)
            }
        };
        let mut predict = |_: usize, _: &[f32], _: usize| {};
        let logits = model.forward_predicted(
            &prompt_ids, 0, &mut callback, &mut ssm_states, &mut ssm_conv_states,
            &mut kv, &mut ple_conv, &mut ple_ids, &mut predict,
        )?;
        drop(callback);
        drop(predict);
        let mut experts = match std::rc::Rc::try_unwrap(shared) {
            Ok(cell) => cell.into_inner(),
            Err(_) => return Err("expert evaluator still shared after prefill".into()),
        };
        let state = CudaResidentState::from_cpu(res, &ssm_states, &ssm_conv_states, &kv, &ple_conv, &ple_ids)?;
        (state, logits, experts)
    };
    let vocab = model.cfg.vocabulary;
    let stop: std::collections::HashSet<usize> =
        std::collections::HashSet::from([tokenizer.token_id("<|im_end|>").unwrap_or(248_046) as usize]);
    let mut rng = options.sampler.seed;
    let mut output_ids: Vec<u32> = Vec::new();
    let timing = std::env::var_os("MMH3_TIMING").is_some();
    let started = std::time::Instant::now();
    for step in 0..options.max_tokens {
        let last = &logits[logits.len() - vocab..];
        let token = options.sampler.sample(last, &mut rng);
        if stop.contains(&token) {
            break;
        }
        output_ids.push(token as u32);
        let position = prompt_ids.len() + step;
        logits = res.forward_token(experts.stream_mut(), experts_preloaded, &mut state, &mut sc, token as u32, position)?;
    }
    if timing {
        eprintln!("[timing] cuda-resident decode: {:.1}ms for {} tokens",
                  started.elapsed().as_secs_f64() * 1e3, output_ids.len());
    }
    Ok(tokenizer.decode(&output_ids))
}

/// Speculative greedy generation on the CUDA-resident path (MTP):
/// draft `depth` tokens with the embedded blk.{layers} head, verify them
/// plus the pending token in one batched trunk forward, commit the
/// accepted prefix + bonus. Output is identical to plain greedy
/// `generate` (the draft only proposes; the trunk always disposes).
/// Requires preloaded experts (batched verify reads the full arena).
pub fn generate_mtp<C: CachePolicy>(
    model: &Qwen4Model,
    res: &CudaResModel,
    experts: Qwen4ExpertStream<C, ExpertDevice>,
    tokenizer: &Tokenizer,
    options: &GenerateOptions,
    experts_preloaded: bool,
    depth: usize,
) -> Result<String, String> {
    if options.sampler.temperature != 0.0 {
        return generate(model, res, experts, tokenizer, options, experts_preloaded);
    }
    let draft = res.draft.as_ref().ok_or("no embedded MTP block in this checkpoint")?;
    if !experts_preloaded {
        return Err("--resident-mtp requires --preload-experts (batched verify reads the full expert arena)".into());
    }
    if res.quant_table.is_none() {
        return Err("--resident-mtp requires the batched-MoE quant table (unsupported expert quant)".into());
    }
    let depth = depth.clamp(1, 3);
    let prompt_ids = tokenizer.encode(&options.prompt);
    if prompt_ids.is_empty() {
        return Ok(String::new());
    }
    let (mut ssm_states, mut ssm_conv_states) = model.new_states();
    let mut kv = KvState::new();
    let ple_channels = model.cfg.hc_streams * model.cfg.hidden;
    let ple_state_len = model.cfg.ple_conv_kernel.saturating_sub(1) * model.cfg.ple_ngram_size;
    let mut ple_conv = vec![0.0f32; ple_channels * ple_state_len];
    let mut ple_ids = vec![
        model.cfg.ple_eos_token as f32;
        model.cfg.ple_ngram_size.saturating_sub(1)
    ];
    let top_k = model.cfg.experts_per_token;
    let shared = std::rc::Rc::new(std::cell::RefCell::new(experts));
    let mut callback = {
        let shared = shared.clone();
        move |layer: usize, x: &[f32], tokens: usize, ids: &[usize], weights: &[f32]| {
            shared.borrow_mut().evaluate(layer, x, tokens, ids, weights, top_k)
        }
    };
    let mut predict = |_: usize, _: &[f32], _: usize| {};
    // Traced prefill captures per-token last-layer residuals for draft
    // KV seeding (prompt tail).
    let mut last_snapshot: Vec<f32> = Vec::new();
    let last_layer = model.cfg.layers - 1;
    let mut hook = |il: usize, r: &[f32]| {
        if il == last_layer {
            last_snapshot = r.to_vec();
        }
    };
    let (mut logits, _resid) = model.forward_full_traced_predicted(
        &prompt_ids, 0, &mut callback, &mut ssm_states, &mut ssm_conv_states,
        &mut kv, &mut ple_conv, &mut ple_ids, &mut hook, &mut predict,
    )?;
    drop(callback);
    drop(predict);
    drop(hook);
    let mut experts = match std::rc::Rc::try_unwrap(shared) {
        Ok(cell) => cell.into_inner(),
        Err(_) => return Err("expert evaluator still shared after prefill".into()),
    };
    let mut state = CudaResidentState::from_cpu(res, &ssm_states, &ssm_conv_states, &kv, &ple_conv, &ple_ids)?;
    let mut sc = Scratch::new(res, true)?;
    let mut dstate = DraftState::new(res, draft)?;
    // Seed the draft KV cache with the prompt tail (attn-only steps).
    {
        let seed_n: usize = std::env::var("MMH3_MTP_SEED").ok().and_then(|v| v.parse().ok()).unwrap_or(32);
        let dim = model.cfg.hc_streams * model.cfg.hidden;
        let seed_start = prompt_ids.len().saturating_sub(seed_n);
        for i in seed_start..prompt_ids.len() {
            let h_row: Vec<f32> = if i == 0 {
                let e0 = res.embed_cpu.row_vec(prompt_ids[0] as usize)?;
                let mut v = Vec::with_capacity(dim);
                for _ in 0..model.cfg.hc_streams {
                    v.extend_from_slice(&e0);
                }
                v
            } else {
                last_snapshot[(i - 1) * dim..i * dim].to_vec()
            };
            let bytes = unsafe {
                std::slice::from_raw_parts(h_row.as_ptr().cast::<u8>(), h_row.len() * 4)
            };
            sc.draft_wide.copy_from_host_at(0, bytes).map_err(|e| e.to_string())?;
            res.draft_seed_step(draft, &mut dstate, &mut sc, prompt_ids[i], i)?;
        }
    }
    let mut row_snaps: Vec<SsmSnapshot> = (0..4)
        .map(|_| SsmSnapshot::alloc(&state, model.cfg.layers))
        .collect::<Result<_, _>>()?;
    let mut ple_snaps: Vec<(Vec<f32>, Vec<f32>)> = Vec::new();
    let vocab = model.cfg.vocabulary;
    let stop: std::collections::HashSet<usize> =
        std::collections::HashSet::from([tokenizer.token_id("<|im_end|>").unwrap_or(248_046) as usize]);
    let timing = std::env::var_os("MMH3_TIMING").is_some();
    let debug = std::env::var_os("MMH3_SPEC_DEBUG").is_some();
    let started = std::time::Instant::now();
    let mut output_ids: Vec<u32> = Vec::new();
    let mut position = prompt_ids.len();
    let mut next_token = crate::qwen4_model::argmax_last(&logits[logits.len() - vocab..]) as u32;
    if stop.contains(&(next_token as usize)) {
        return Ok(String::new());
    }
    // Prime: run the pending token through the trunk once (R=1 batch) so
    // the batched wide buffer carries its residual for drafting.
    output_ids.push(next_token);
    let p_logits = res.forward_batch(experts.stream_mut(), &mut state, &mut sc, &[next_token], position, None, &mut ple_snaps)?;
    let mut wide_base = position;
    position += 1;
    next_token = crate::qwen4_model::argmax_last(&p_logits[..vocab]) as u32;
    let (mut rounds, mut accepted_total, mut drafted_total) = (0u32, 0u32, 0u32);
    let mut accepted_at = vec![0u32; depth];
    'round: while output_ids.len() < options.max_tokens {
        if stop.contains(&(next_token as usize)) {
            break;
        }
        // Draft `depth` tokens (draft KV appends per step; truncated below).
        let kv_before = dstate.kv.count;
        let mut drafts: Vec<u32> = Vec::with_capacity(depth);
        let mut tok = next_token;
        for i in 0..depth {
            let h_row = if i == 0 { Some(position - 1 - wide_base) } else { None };
            let d = res.draft_step(draft, &mut dstate, experts.stream_mut(), &mut sc, tok, position + i, h_row)?;
            drafts.push(d);
            tok = d;
        }
        drafted_total += depth as u32;
        rounds += 1;
        // Verify in one batch (per-row SSM snapshots captured inside).
        let mut verify_input: Vec<u32> = Vec::with_capacity(depth + 1);
        verify_input.push(next_token);
        verify_input.extend_from_slice(&drafts);
        let v_logits = res.forward_batch(experts.stream_mut(), &mut state, &mut sc, &verify_input, position, Some(&mut row_snaps), &mut ple_snaps)?;
        let mut accepted = 0usize;
        while accepted < depth
            && crate::qwen4_model::argmax_last(&v_logits[accepted * vocab..(accepted + 1) * vocab]) == drafts[accepted] as usize
        {
            accepted += 1;
        }
        if debug {
            eprintln!("[spec-round] pos={position} next={next_token} drafts={drafts:?} accepted={accepted}");
        }
        accepted_total += accepted as u32;
        for slot in accepted_at.iter_mut().take(accepted) {
            *slot += 1;
        }
        let bonus = crate::qwen4_model::argmax_last(&v_logits[accepted * vocab..(accepted + 1) * vocab]) as u32;
        let mut committed: Vec<u32> = Vec::with_capacity(accepted + 1);
        committed.push(next_token);
        committed.extend_from_slice(&drafts[..accepted]);
        for t in &committed {
            if output_ids.len() >= options.max_tokens || stop.contains(&(*t as usize)) {
                break 'round;
            }
            output_ids.push(*t);
        }
        // Roll draft KV back to the committed prefix.
        let keep = kv_before + 1 + accepted;
        dstate.kv.count = keep;
        dstate.indexer.pooled_count = keep / draft.layer.attn.as_ref().unwrap().indexer.ratio;
        if accepted == depth {
            wide_base = position;
        } else {
            // Roll trunk state back to the accepted prefix via the
            // per-row snapshot taken during verify (no replay).
            let committed_count = position + 1 + accepted;
            let row_snap = &row_snaps[accepted];
            for (il2, g) in state.ssm.iter_mut().enumerate() {
                if let Some(g) = g {
                    row_snap.restore_layer(il2, g, sc.stream)?;
                }
            }
            for kv_g in state.kv.iter_mut().flatten() {
                kv_g.count = committed_count;
            }
            for (il2, ix) in state.indexer.iter_mut().enumerate() {
                if let Some(g) = ix {
                    g.pooled_count = committed_count / res.layers[il2].attn.as_ref().unwrap().indexer.ratio;
                }
            }
            if let Some((pc, pi)) = ple_snaps.get(accepted) {
                state.ple_conv = pc.clone();
                state.ple_ids = pi.clone();
            }
            wide_base = position;
        }
        position += 1 + accepted;
        next_token = bonus;
    }
    if timing {
        eprintln!(
            "[timing] cuda-resident-mtp decode: {:.1}ms for {} tokens (rounds={rounds}, accepted={accepted_total}/{drafted_total} ({:.1}%), per-position={accepted_at:?})",
            started.elapsed().as_secs_f64() * 1e3,
            output_ids.len(),
            accepted_total as f64 * 100.0 / drafted_total.max(1) as f64,
        );
    }
    Ok(tokenizer.decode(&output_ids))
}
