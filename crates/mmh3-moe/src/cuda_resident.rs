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
    fn mmh3_cuda_binary(a: *const f32, b: *const f32, y: *mut f32, n: c_int, op: c_int, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_rms_norm(x: *const f32, gamma: *const f32, y: *mut f32, rows: c_int, cols: c_int, hc: c_int, eps: f32, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_rms_gate(x: *const f32, gamma: *const f32, z: *const f32, y: *mut f32, rows: c_int, cols: c_int, eps: f32, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_rope_partial(x: *mut f32, rows: c_int, dim: c_int, rot_dim: c_int, theta: f32, position: c_int, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_conv1d_step(x: *const f32, state: *mut f32, w: *const f32, y: *mut f32, channels: c_int, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_expand_qkv(x: *const f32, q: *mut f32, k: *mut f32, v: *mut f32, key_heads: c_int, value_heads: c_int, head_k: c_int, head_v: c_int, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_delta_step(s: *mut f32, q: *const f32, k: *const f32, v: *const f32, g: *const f32, beta: *const f32, out: *mut f32, heads: c_int, dk: c_int, dv: c_int, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_g_beta(alpha: *const f32, beta_pre: *const f32, dt_bias: *const f32, neg_exp_a: *const f32, g: *mut f32, beta: *mut f32, n: c_int, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_hc_mean(x: *const f32, y: *mut f32, tokens: c_int, hidden: c_int, hc: c_int, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_hc_combine(res: *mut f32, out: *const f32, inject: *const f32, tokens: c_int, hidden: c_int, hc: c_int, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_deinterleave_qg(x: *const f32, q: *mut f32, gate: *mut f32, heads: c_int, dim: c_int, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_embed_broadcast(emb: *const f32, y: *mut f32, hc: c_int, hidden: c_int, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_sigmoid_dot_scale(a: *const f32, w: *const f32, b: *const f32, y: *mut f32, cols: c_int, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_sdpa(q: *const f32, kcache: *const f32, vcache: *const f32, indices: *const u32, probs: *mut f32, out: *mut f32, heads: c_int, kv_heads: c_int, dim: c_int, count: c_int, scale: f32, stream: *mut c_void) -> c_int;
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
fn matvec(w: &UpMat, x: *const c_void, y: *mut c_void) -> Result<(), String> {
    let (rows, cols) = (w.rows as c_int, w.cols as c_int);
    let code = unsafe {
        match w.quant {
            Quant::Q4K => mmh3_cuda_q4k_matvec(w.ptr(), x.cast(), y.cast(), rows, cols, null_stream()),
            Quant::Q5K => mmh3_cuda_q5k_matvec(w.ptr(), x.cast(), y.cast(), rows, cols, null_stream()),
            Quant::Q6K => mmh3_cuda_q6k_matvec(w.ptr(), x.cast(), y.cast(), rows, cols, null_stream()),
            Quant::Q8_0 => mmh3_cuda_q8_0_matvec(w.ptr(), x.cast(), y.cast(), rows, cols, null_stream()),
            Quant::F32 => mmh3_cuda_f32_matvec(w.ptr().cast(), x.cast(), y.cast(), rows, cols, null_stream()),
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
    head_norm: DeviceBuffer,
    head_down: UpMat,
    head_up: UpMat,
    head: UpMat,
}

impl CudaResModel {
    pub fn from_model(model: &Qwen4Model) -> Result<Self, String> {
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
        Ok(Self {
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
    host_mixed: Vec<f32>,
    host_logits: Vec<f32>,
}

impl Scratch {
    fn new(model: &CudaResModel) -> Result<Self, String> {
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
            host_mixed: vec![0.0f32; h],
            host_logits: vec![0.0f32; model.experts],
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

    fn ensure(&mut self, tokens: usize, kv_dim: usize) -> Result<(), String> {
        if tokens <= self.cap_tokens {
            return Ok(());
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
        Ok(())
    }
}

/// Resident decode state transferred from the CPU prefill.
pub struct CudaResidentState {
    ssm: Vec<Option<SsmGpu>>,
    kv: Vec<Option<KvGpu>>,
    indexer_raw: Vec<Vec<f32>>,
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
        let mut indexer_raw = Vec::with_capacity(model.layers.len());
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
                    let cap = (count * 2).max(1024);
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
            indexer_raw.push(
                kv.indexer_keys(il).map(|k| k.to_vec()).unwrap_or_default(),
            );
        }
        Ok(Self {
            ssm,
            kv: kvv,
            indexer_raw,
            ple_conv: ple_conv.to_vec(),
            ple_ids: ple_ids.to_vec(),
        })
    }
}

// ---------------------------------------------------------------------------
// Block forwards (single token, device-resident)
// ---------------------------------------------------------------------------

fn launch(code: c_int) -> Result<(), String> {
    check(code).map_err(|e| e.to_string())
}

impl CudaResModel {
    /// HC mix: normed grouped RMSNorm, low-rank silu branch, sigmoid gate
    /// mean, inject. Writes `mixed` [hidden] and `inject` [hc] in scratch.
    fn mix(&self, hc: &ResHc, sc: &mut Scratch) -> Result<(), String> {
        let (hidden, streams, eps) = (self.hidden, self.hc, self.eps);
        launch(unsafe {
            mmh3_cuda_rms_norm(fptr(&sc.wide), fptr(&hc.norm), fptr(&sc.normed),
                               streams as c_int, hidden as c_int, streams as c_int, eps, null_stream())
        })?;
        matvec(&hc.down, fptr(&sc.normed) as *mut c_void, fptr(&sc.low) as *mut c_void)?;
        let low_rows = hc.down.rows as c_int;
        launch(unsafe { mmh3_cuda_unary(fptr(&sc.low), fptr(&sc.low), low_rows, 0, 1.0 / streams as f32, null_stream()) })?;
        launch(unsafe { mmh3_cuda_unary(fptr(&sc.low), fptr(&sc.low), low_rows, 1, 0.0, null_stream()) })?;
        matvec(&hc.up, fptr(&sc.low) as *mut c_void, fptr(&sc.gate) as *mut c_void)?;
        launch(unsafe { mmh3_cuda_unary(fptr(&sc.gate), fptr(&sc.gate), (hidden * streams) as c_int, 2, 0.0, null_stream()) })?;
        launch(unsafe { mmh3_cuda_binary(fptr(&sc.normed), fptr(&sc.gate), fptr(&sc.gated), (hidden * streams) as c_int, 0, null_stream()) })?;
        launch(unsafe { mmh3_cuda_hc_mean(fptr(&sc.gated), fptr(&sc.mixed), 1, hidden as c_int, streams as c_int, null_stream()) })?;
        matvec(&hc.inject, fptr(&sc.normed) as *mut c_void, fptr(&sc.inject) as *mut c_void)?;
        launch(unsafe { mmh3_cuda_unary(fptr(&sc.inject), fptr(&sc.inject), streams as c_int, 0, 1.0 / streams as f32, null_stream()) })?;
        launch(unsafe { mmh3_cuda_unary(fptr(&sc.inject), fptr(&sc.inject), streams as c_int, 3, 0.0, null_stream()) })?;
        Ok(())
    }

    fn combine(&self, sc: &Scratch) -> Result<(), String> {
        launch(unsafe {
            mmh3_cuda_hc_combine(fptr(&sc.wide), fptr(&sc.block_out), fptr(&sc.inject),
                                 1, self.hidden as c_int, self.hc as c_int, null_stream())
        })
    }

    fn ssm_forward(&self, layer: &ResSsm, gpu: &mut SsmGpu, sc: &mut Scratch) -> Result<(), String> {
        matvec(&layer.qkv_z, fptr(&sc.mixed) as *mut c_void, fptr(&sc.qkvz) as *mut c_void)?;
        launch(unsafe {
            mmh3_cuda_conv1d_step(fptr(&sc.qkvz), fptr(&gpu.conv_state), fptr(&layer.conv_w),
                                  fptr(&sc.conv_out), layer.conv_channels as c_int, null_stream())
        })?;
        let z_ptr = ptr_at(sc.qkvz.pointer(), layer.conv_channels * 4).cast::<f32>();
        matvec(&layer.beta, fptr(&sc.mixed) as *mut c_void, fptr(&sc.beta_pre) as *mut c_void)?;
        matvec(&layer.alpha, fptr(&sc.mixed) as *mut c_void, fptr(&sc.alpha) as *mut c_void)?;
        launch(unsafe {
            mmh3_cuda_g_beta(fptr(&sc.alpha), fptr(&sc.beta_pre), fptr(&layer.dt_bias),
                             fptr(&layer.neg_exp_a), fptr(&sc.g), fptr(&sc.beta),
                             layer.value_heads as c_int, null_stream())
        })?;
        launch(unsafe {
            mmh3_cuda_expand_qkv(fptr(&sc.conv_out), fptr(&sc.q_h), fptr(&sc.k_h), fptr(&sc.v_h),
                                 layer.key_heads as c_int, layer.value_heads as c_int,
                                 layer.head_k as c_int, layer.head_v as c_int, null_stream())
        })?;
        launch(unsafe {
            mmh3_cuda_delta_step(fptr(&gpu.state), fptr(&sc.q_h), fptr(&sc.k_h), fptr(&sc.v_h),
                                 fptr(&sc.g), fptr(&sc.beta), fptr(&sc.delta_out),
                                 layer.value_heads as c_int, layer.head_k as c_int,
                                 layer.head_v as c_int, null_stream())
        })?;
        launch(unsafe {
            mmh3_cuda_rms_gate(fptr(&sc.delta_out), fptr(&layer.norm_gamma), z_ptr,
                               fptr(&sc.gated_ssm), layer.value_heads as c_int,
                               layer.head_v as c_int, self.eps, null_stream())
        })?;
        matvec(&layer.out_proj, fptr(&sc.gated_ssm) as *mut c_void, fptr(&sc.block_out) as *mut c_void)
    }

    #[allow(clippy::too_many_arguments)]
    fn attn_forward(
        &self,
        layer: &ResAttn,
        kv: &mut KvGpu,
        indexer_raw: &mut Vec<f32>,
        sc: &mut Scratch,
        position: usize,
    ) -> Result<(), String> {
        let (heads, kv_heads, dim) = (self.heads as c_int, self.kv_heads as c_int, self.head_dim as c_int);
        let kv_dim = (self.kv_heads * self.head_dim) as c_int;
        matvec(&layer.q, fptr(&sc.mixed) as *mut c_void, fptr(&sc.qraw) as *mut c_void)?;
        launch(unsafe {
            mmh3_cuda_deinterleave_qg(fptr(&sc.qraw), fptr(&sc.q_buf), fptr(&sc.gate_buf),
                                      heads, dim, null_stream())
        })?;
        launch(unsafe {
            mmh3_cuda_rms_norm(fptr(&sc.q_buf), fptr(&layer.q_norm), fptr(&sc.q_buf),
                               heads, dim, 1, self.eps, null_stream())
        })?;
        launch(unsafe {
            mmh3_cuda_rope_partial(fptr(&sc.q_buf), heads, dim, self.rope_dim as c_int,
                                   self.rope_theta, position as c_int, null_stream())
        })?;
        matvec(&layer.k, fptr(&sc.mixed) as *mut c_void, fptr(&sc.k_buf) as *mut c_void)?;
        launch(unsafe {
            mmh3_cuda_rms_norm(fptr(&sc.k_buf), fptr(&layer.k_norm), fptr(&sc.k_buf),
                               kv_heads, dim, 1, self.eps, null_stream())
        })?;
        launch(unsafe {
            mmh3_cuda_rope_partial(fptr(&sc.k_buf), kv_heads, dim, self.rope_dim as c_int,
                                   self.rope_theta, position as c_int, null_stream())
        })?;
        matvec(&layer.v, fptr(&sc.mixed) as *mut c_void, fptr(&sc.v_buf) as *mut c_void)?;
        // Append K/V for this position.
        kv.ensure(kv.count + 1, self.kv_heads * self.head_dim)?;
        let off = kv.count * self.kv_heads * self.head_dim * 4;
        launch(unsafe {
            mmh3_cuda_copy_device(ptr_at(kv.k.pointer(), off), sc.k_buf.pointer(), (self.kv_heads * self.head_dim * 4) as usize)
        })?;
        launch(unsafe {
            mmh3_cuda_copy_device(ptr_at(kv.v.pointer(), off), sc.v_buf.pointer(), (self.kv_heads * self.head_dim * 4) as usize)
        })?;
        let old = kv.count;
        kv.count += 1;
        let total = kv.count;
        // Indexer mask on the CPU (downloads the mixed row; 10 layers/token).
        download_f32(&sc.mixed, &mut sc.host_mixed)?;
        let ik_raw = layer.indexer.k_proj.matmul(&sc.host_mixed, 1)?;
        indexer_raw.extend_from_slice(&ik_raw);
        let mask = layer.indexer.mask(&sc.host_mixed, 1, total, old, Some(indexer_raw))?;
        let visible: Vec<u32> = mask.iter().enumerate()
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
        let scale = 1.0 / (self.head_dim as f32).sqrt();
        launch(unsafe {
            mmh3_cuda_sdpa(fptr(&sc.q_buf), fptr(&kv.k), fptr(&kv.v), fptr(&sc.indices).cast::<u32>(),
                           fptr(&sc.probs), fptr(&sc.attn_concat),
                           heads, kv_heads, dim, visible.len() as c_int, scale, null_stream())
        })?;
        launch(unsafe {
            mmh3_cuda_unary(fptr(&sc.gate_buf), fptr(&sc.gate_buf),
                            (self.heads * self.head_dim) as c_int, 2, 0.0, null_stream())
        })?;
        launch(unsafe {
            mmh3_cuda_binary(fptr(&sc.attn_concat), fptr(&sc.gate_buf), fptr(&sc.attn_concat),
                             (self.heads * self.head_dim) as c_int, 0, null_stream())
        })?;
        matvec(&layer.out, fptr(&sc.attn_concat) as *mut c_void, fptr(&sc.block_out) as *mut c_void)
    }
}

// ---------------------------------------------------------------------------
// Routing (mirrors MoeGate::route_from_logits) and CPU expert fallback
// ---------------------------------------------------------------------------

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
    /// Head mix (same shape as an HC mix, inject unused) + lm_head matvec.
    fn head_logits(&self, sc: &mut Scratch) -> Result<(), String> {
        let (hidden, streams, eps) = (self.hidden, self.hc, self.eps);
        launch(unsafe {
            mmh3_cuda_rms_norm(fptr(&sc.wide), fptr(&self.head_norm), fptr(&sc.normed),
                               streams as c_int, hidden as c_int, streams as c_int, eps, null_stream())
        })?;
        matvec(&self.head_down, fptr(&sc.normed) as *mut c_void, fptr(&sc.low) as *mut c_void)?;
        let low_rows = self.head_down.rows as c_int;
        launch(unsafe { mmh3_cuda_unary(fptr(&sc.low), fptr(&sc.low), low_rows, 0, 1.0 / streams as f32, null_stream()) })?;
        launch(unsafe { mmh3_cuda_unary(fptr(&sc.low), fptr(&sc.low), low_rows, 1, 0.0, null_stream()) })?;
        matvec(&self.head_up, fptr(&sc.low) as *mut c_void, fptr(&sc.gate) as *mut c_void)?;
        launch(unsafe { mmh3_cuda_unary(fptr(&sc.gate), fptr(&sc.gate), (hidden * streams) as c_int, 2, 0.0, null_stream()) })?;
        launch(unsafe { mmh3_cuda_binary(fptr(&sc.normed), fptr(&sc.gate), fptr(&sc.gated), (hidden * streams) as c_int, 0, null_stream()) })?;
        launch(unsafe { mmh3_cuda_hc_mean(fptr(&sc.gated), fptr(&sc.mixed), 1, hidden as c_int, streams as c_int, null_stream()) })?;
        matvec(&self.head, fptr(&sc.mixed) as *mut c_void, fptr(&sc.logits) as *mut c_void)
    }

    /// Single-token resident forward; returns the full-vocab logits.
    pub fn forward_token<C: CachePolicy>(
        &self,
        stream: &mut ExpertStream<C, ExpertDevice>,
        state: &mut CudaResidentState,
        sc: &mut Scratch,
        token: u32,
        position: usize,
    ) -> Result<Vec<f32>, String> {
        let (hidden, streams) = (self.hidden, self.hc);
        // Embedding broadcast over HC streams.
        let emb = self.embed_cpu.row_vec(token as usize)?;
        upload_into(&mut sc.emb, &emb)?;
        launch(unsafe {
            mmh3_cuda_embed_broadcast(fptr(&sc.emb), fptr(&sc.wide),
                                      streams as c_int, hidden as c_int, null_stream())
        })?;
        for (il, layer) in self.layers.iter().enumerate() {
            if let Some(ple) = &layer.ple {
                let mut res_cpu = vec![0.0f32; hidden * streams];
                download_f32(&sc.wide, &mut res_cpu)?;
                let injected = ple.forward(&res_cpu, 1, &[token], &mut state.ple_conv, &mut state.ple_ids)?;
                upload_into(&mut sc.tmp, &injected)?;
                launch(unsafe {
                    mmh3_cuda_binary(fptr(&sc.wide), fptr(&sc.tmp), fptr(&sc.wide),
                                     (hidden * streams) as c_int, 1, null_stream())
                })?;
            }
            self.mix(&layer.attn_hc, sc)?;
            if let Some(ssm) = &layer.ssm {
                let gpu = state.ssm[il].as_mut().ok_or("resident SSM state missing")?;
                self.ssm_forward(ssm, gpu, sc)?;
            } else if let Some(attn) = &layer.attn {
                let kv = state.kv[il].as_mut().ok_or("resident KV state missing")?;
                let indexer_raw = &mut state.indexer_raw[il];
                self.attn_forward(attn, kv, indexer_raw, sc, position)?;
            }
            self.combine(sc)?;
            self.mix(&layer.ffn_hc, sc)?;
            // Router on the host (top-k selection needs the logits).
            matvec(&layer.moe.router, fptr(&sc.mixed) as *mut c_void, fptr(&sc.router_logits) as *mut c_void)?;
            download_f32(&sc.router_logits, &mut sc.host_logits)?;
            let (chosen, weights) = route_from_logits(&sc.host_logits, self.experts, self.top_k)?;
            let routing = Routing::new(chosen.clone(), weights.clone())?;
            stream.enter(il, &routing)?;
            let mut jobs: Vec<(usize, usize, f32)> = Vec::with_capacity(chosen.len());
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
            // Routed experts on the CUDA device, weighted-sum accumulated.
            check(unsafe {
                mmh3_cuda_memset_async(fptr(&sc.exp_acc) as *mut c_void, 0, hidden * 4, null_stream())
            }).map_err(|e| e.to_string())?;
            let mixed_ptr = fptr(&sc.mixed);
            for &(slot, expert, w) in &jobs {
                let computed = match stream.device_mut() {
                    ExpertDevice::Cuda(dev) => dev.expert_run_ptrs(
                        slot, hidden, self.expert_intermediate,
                        mixed_ptr, fptr(&sc.exp_tmp),
                    ).map_err(|e| e.to_string())?,
                    _ => return Err("CUDA resident forward needs the CUDA expert device".into()),
                };
                if !computed {
                    download_f32(&sc.mixed, &mut sc.host_mixed)?;
                    let staged = stream.device().weights(slot)
                        .ok_or_else(|| format!("expert {expert} is not staged"))?;
                    let out = cpu_expert(staged, &sc.host_mixed, hidden, self.expert_intermediate)?;
                    upload_into(&mut sc.exp_tmp, &out)?;
                }
                launch(unsafe {
                    mmh3_cuda_axpy(fptr(&sc.exp_acc), fptr(&sc.exp_tmp), w, hidden as c_int, null_stream())
                })?;
            }
            // Shared expert: down(silu(gate)*up) * sigmoid(shared_gate . x).
            matvec(&layer.moe.gate_shexp, mixed_ptr as *mut c_void, fptr(&sc.shared_gate_out) as *mut c_void)?;
            matvec(&layer.moe.up_shexp, mixed_ptr as *mut c_void, fptr(&sc.shared_up) as *mut c_void)?;
            launch(unsafe {
                mmh3_cuda_silu_mul(fptr(&sc.shared_gate_out), fptr(&sc.shared_up), fptr(&sc.act),
                                   self.shared_intermediate as c_int, null_stream())
            })?;
            matvec(&layer.moe.down_shexp, fptr(&sc.act) as *mut c_void, fptr(&sc.shared_down) as *mut c_void)?;
            launch(unsafe {
                mmh3_cuda_sigmoid_dot_scale(mixed_ptr, fptr(&layer.moe.shared_gate),
                                            fptr(&sc.shared_down), fptr(&sc.block_out),
                                            hidden as c_int, null_stream())
            })?;
            launch(unsafe {
                mmh3_cuda_binary(fptr(&sc.exp_acc), fptr(&sc.block_out), fptr(&sc.block_out),
                                 hidden as c_int, 1, null_stream())
            })?;
            self.combine(sc)?;
        }
        self.head_logits(sc)?;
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
    let mut sc = Scratch::new(res)?;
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
        logits = res.forward_token(experts.stream_mut(), &mut state, &mut sc, token as u32, position)?;
    }
    if timing {
        eprintln!("[timing] cuda-resident decode: {:.1}ms for {} tokens",
                  started.elapsed().as_secs_f64() * 1e3, output_ids.len());
    }
    Ok(tokenizer.decode(&output_ids))
}
