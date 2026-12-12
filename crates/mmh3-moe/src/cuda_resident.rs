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
use crate::qwen4::{HcMixer, Matrix, PleLayer};
use crate::qwen4_attn::{KvState, QsaIndexer};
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
    buf.copy_to_host(bytes).map_err(|e| e.to_string())
}

fn upload_into(buf: &mut DeviceBuffer, values: &[f32]) -> Result<(), String> {
    let bytes = unsafe {
        std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), values.len() * 4)
    };
    buf.copy_from_host(bytes).map_err(|e| e.to_string())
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
            let mut codes = vec![0u8; cfg.layers * cfg.experts * 3];
            for il in 0..cfg.layers {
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
            let host_codes: Vec<[i32; 2]> = (0..cfg.layers)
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
        Ok(Self {
            quant_table,
            quant_codes,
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
        Ok(Self {
            emb: alloc_f32(h)?,
            wide: alloc_f32(wide_n)?,
            normed: alloc_f32(wide_n)?,
            low: alloc_f32(model.layers[0].attn_hc.down.rows)?,
            gate: alloc_f32(wide_n)?,
            gated: alloc_f32(wide_n)?,
            mixed: alloc_f32(h)?,
            inject: alloc_f32(hc)?,
            block_out: alloc_f32(h)?,
            tmp: alloc_f32(wide_n)?,
            qkvz: alloc_f32(qkvz_n)?,
            conv_out: alloc_f32(channels)?,
            q_h: alloc_f32(vh_k.max(1))?,
            k_h: alloc_f32(vh_k.max(1))?,
            v_h: alloc_f32(vh_k.max(1))?,
            delta_out: alloc_f32(vh_k.max(1))?,
            gated_ssm: alloc_f32(vh_k.max(1))?,
            alpha: alloc_f32(64)?,
            beta_pre: alloc_f32(64)?,
            g: alloc_f32(64)?,
            beta: alloc_f32(64)?,
            qraw: alloc_f32(model.heads * 2 * model.head_dim)?,
            q_buf: alloc_f32(model.heads * model.head_dim)?,
            gate_buf: alloc_f32(model.heads * model.head_dim)?,
            k_buf: alloc_f32(model.kv_heads * model.head_dim)?,
            v_buf: alloc_f32(model.kv_heads * model.head_dim)?,
            attn_concat: alloc_f32(model.heads * model.head_dim)?,
            router_logits: alloc_f32(model.experts)?,
            exp_tmp: alloc_f32(h)?,
            exp_acc: alloc_f32(h)?,
            shared_gate_out: alloc_f32(model.shared_intermediate)?,
            shared_up: alloc_f32(model.shared_intermediate)?,
            act: alloc_f32(model.shared_intermediate)?,
            shared_down: alloc_f32(h)?,
            logits: alloc_f32(model.vocabulary)?,
            probs: alloc_f32(probs_n)?,
            indices: alloc_f32(16384)?,
            iq_buf: alloc_f32(512)?,
            ik_buf: alloc_f32(128)?,
            topk_out: alloc_f32(32)?,
            act_moe: alloc_f32(16 * model.expert_intermediate)?,
            params: alloc_f32(16)?,
            params_host: [0u32; 16],
            scores: alloc_f32(1 << 20)?,
            host_scores: vec![0.0f32; 1 << 20],
            host_mixed: vec![0.0f32; h],
            host_logits: vec![0.0f32; model.experts],
            stream,
            graphs: Vec::new(),
            graphs_disabled: stream.is_null(),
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
        // Append K/V for this position (params[0] == kv.count == position).
        let grew_kv = kv.ensure(kv.count + 1, self.kv_heads * self.head_dim)?;
        let kv_pos = params_ptr(sc, 0);
        launch(unsafe {
            mmh3_cuda_copy_at(fptr(&sc.k_buf), fptr(&kv.k), kv_pos,
                              (self.kv_heads * self.head_dim) as c_int,
                              (self.kv_heads * self.head_dim) as c_int, sc.stream)
        })?;
        launch(unsafe {
            mmh3_cuda_copy_at(fptr(&sc.v_buf), fptr(&kv.v), kv_pos,
                              (self.kv_heads * self.head_dim) as c_int,
                              (self.kv_heads * self.head_dim) as c_int, sc.stream)
        })?;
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
            mmh3_cuda_copy_at(fptr(&sc.ik_buf), fptr(&indexer.raw), kv_pos,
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
        Ok(grew_kv || grew_idx)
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
                    m2.attn_part1(attn, kv, indexer, sc, position)
                })?;
                seg += 1;
                if grew {
                    sc.graphs_disabled = true;
                    sc.graphs.clear();
                }
                // Host selection between segments.
                kv.count += 1;
                indexer.pooled_count = complete;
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
                let total = kv.count;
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
    experts: Qwen4ExpertStream<C, ExpertDevice>,
    tokenizer: &Tokenizer,
    options: &GenerateOptions,
    experts_preloaded: bool,
) -> Result<String, String> {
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
    let mut logits = model.forward_predicted(
        &prompt_ids, 0, &mut callback, &mut ssm_states, &mut ssm_conv_states,
        &mut kv, &mut ple_conv, &mut ple_ids, &mut predict,
    )?;
    drop(callback);
    drop(predict);
    let mut experts = match std::rc::Rc::try_unwrap(shared) {
        Ok(cell) => cell.into_inner(),
        Err(_) => return Err("expert evaluator still shared after prefill".into()),
    };
    let mut state = CudaResidentState::from_cpu(res, &ssm_states, &ssm_conv_states, &kv, &ple_conv, &ple_ids)?;
    let use_graphs = experts_preloaded && res.quant_table.is_some()
        && std::env::var_os("MMH3_NO_GRAPHS").is_none();
    let mut sc = Scratch::new(res, use_graphs)?;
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
