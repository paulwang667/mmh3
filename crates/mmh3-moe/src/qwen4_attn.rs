//! Qwen4 full-attention (QSA) and MoE gating, reference implementation.
//!
//! Ported from HuggingFace `modeling_qwen4_exp.py` (Apache-2.0), cross-checked with
//! llama.cpp `src/models/qwen4exp.cpp` (MIT). See `qwen4.rs` for shared primitives.

use crate::gguf::{GgufSet, TensorInfo};
use crate::model::Qwen4Config;
use crate::qwen4::{load_vector, rms_norm_folded, Matrix};
use std::collections::HashMap;

/// Load a GGUF `[in, out]` matrix. Delegates to [`crate::qwen4::load_matrix_transposed`]
/// so both modules share one layout convention and storage policy.
pub fn load_transposed(set: &GgufSet, info: &TensorInfo) -> Result<Matrix, String> {
    crate::qwen4::load_matrix_transposed(set, info)
}

/// Partial rotary embedding: rotate the first `rot_dim` dims with interleaved mrope sections.
/// For text-only inference all three sections use the same position.
pub fn rope_partial(x: &mut [f32], dim: usize, rot_dim: usize, theta: f32, position: usize) {
    let half = rot_dim / 2;
    for i in 0..half {
        let freq = 1.0 / theta.powf(2.0 * i as f32 / rot_dim as f32);
        let angle = position as f32 * freq;
        let (cos, sin) = (angle.cos(), angle.sin());
        let a = x[i];
        let b = x[i + half];
        x[i] = a * cos - b * sin;
        x[i + half] = a * sin + b * cos;
    }
    let _ = dim;
}

/// QSA indexer: select `top_k` compressed key groups (4 tokens each) by `ReLU(q·k)/sqrt(dim)`
/// summed over the 4 indexer heads. Returns a token-level attention mask.
#[derive(Clone)]
pub struct QsaIndexer {
    pub q_proj: Matrix,
    pub k_proj: Matrix,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub heads: usize,
    pub dim: usize,
    pub ratio: usize,
    pub top_k: usize,
    pub eps: f32,
    pub theta: f32,
    pub rotary_dim: usize,
}

impl QsaIndexer {
    pub fn from_gguf(set: &GgufSet, layer: usize, cfg: &Qwen4Config) -> Result<Self, String> {
        let p = |n: &str| format!("blk.{layer}.indexer.{n}");
        Ok(Self {
            q_proj: load_transposed(set, set.tensor(&p("q_proj.weight")).ok_or("missing indexer q_proj")?)?,
            k_proj: load_transposed(set, set.tensor(&p("k_proj.weight")).ok_or("missing indexer k_proj")?)?,
            q_norm: load_vector(set, &p("q_norm.weight"))?,
            k_norm: load_vector(set, &p("k_norm.weight"))?,
            heads: cfg.indexer_heads,
            dim: cfg.indexer_key_length,
            ratio: cfg.compress_ratios.get(layer).copied().unwrap_or(4).max(1) as usize,
            top_k: cfg.indexer_top_k,
            eps: cfg.rms_eps,
            theta: cfg.rope_theta,
            rotary_dim: cfg.rope_dim,
        })
    }

    /// Compute per-token masks over `total` cached keys. `old` is the number of cached
    /// tokens before this call and `k_cache` holds the RAW indexer keys (un-normalised
    /// k_proj outputs) for all `total` positions including the new ones.
    ///
    /// HF semantics (`select_compression_indices`): only complete groups compete for
    /// the top-`top_k/ratio` budget; the unfinished tail group is always visible.
    pub fn mask(&self, hidden: &[f32], tokens: usize, total: usize, old: usize, k_cache: Option<&[f32]>) -> Result<Vec<bool>, String> {
        let q_raw = self.q_proj.matmul(hidden, tokens)?;
        let mut q = rms_norm_folded(&q_raw, &self.q_norm, self.eps, None);
        for t in 0..tokens {
            for h in 0..self.heads {
                let slice = &mut q[(t * self.heads + h) * self.dim..(t * self.heads + h + 1) * self.dim];
                rope_partial(slice, self.dim, self.rotary_dim, self.theta, old + t);
            }
        }
        let k_all: &[f32] = k_cache.unwrap_or(&[]);
        let mut mask = vec![false; total * tokens];
        let budget_groups = (self.top_k / self.ratio).max(1);
        let mut pooled_cache: Vec<Option<Vec<f32>>> = vec![None; total.div_ceil(self.ratio)];
        for t in 0..tokens {
            let counts = old + t + 1;
            let complete = counts / self.ratio;
            let mut scores: Vec<(f32, usize)> = Vec::with_capacity(complete);
            for g in 0..complete {
                let pooled = match &mut pooled_cache[g] {
                    Some(v) => v.clone(),
                    None => {
                        let mut mean = vec![0.0f32; self.dim];
                        for p in (g * self.ratio)..((g + 1) * self.ratio) {
                            let start = p * self.dim;
                            if start + self.dim > k_all.len() { continue; }
                            for d in 0..self.dim {
                                mean[d] += k_all[start + d] / self.ratio as f32;
                            }
                        }
                        let mut v = rms_norm_folded(&mean, &self.k_norm, self.eps, None);
                        rope_partial(&mut v, self.dim, self.rotary_dim, self.theta, g * self.ratio);
                        pooled_cache[g] = Some(v.clone());
                        v
                    }
                };
                let mut sum = 0.0f32;
                for h in 0..self.heads {
                    let qoff = (t * self.heads + h) * self.dim;
                    let dot: f32 = q[qoff..qoff + self.dim].iter().zip(&pooled).map(|(a, b)| a * b).sum();
                    sum += dot.max(0.0);
                }
                scores.push((sum / (self.dim as f32).sqrt(), g));
            }
            scores.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            for &(_score, g) in scores.iter().take(budget_groups) {
                for p in (g * self.ratio)..((g + 1) * self.ratio).min(counts) {
                    mask[t * total + p] = true;
                }
            }
            // The unfinished tail group is always visible.
            for p in (complete * self.ratio)..counts.min(total) {
                mask[t * total + p] = true;
            }
        }
        Ok(mask)
    }
}

/// Per-layer KV cache for full-attention layers. Keys/values are flattened
/// `[tokens, kv_heads, head_dim]`; token counts are tracked separately
/// because positions and indexer groups are denominated in tokens.
#[derive(Clone)]
pub struct KvState {
    keys: HashMap<usize, Vec<f32>>,
    values: HashMap<usize, Vec<f32>>,
    indexer_keys: HashMap<usize, Vec<f32>>,
    counts: HashMap<usize, usize>,
}

impl KvState {
    pub fn new() -> Self {
        Self { keys: HashMap::new(), values: HashMap::new(), indexer_keys: HashMap::new(), counts: HashMap::new() }
    }
    /// Drop cached tokens beyond `tokens` for `layer` (speculative rollback).
    pub fn truncate(&mut self, layer: usize, tokens: usize, per_token_kv: usize, per_token_indexer: usize) {
        if let Some(v) = self.keys.get_mut(&layer) {
            v.truncate(tokens * per_token_kv);
        }
        if let Some(v) = self.values.get_mut(&layer) {
            v.truncate(tokens * per_token_kv);
        }
        if let Some(v) = self.indexer_keys.get_mut(&layer) {
            v.truncate(tokens * per_token_indexer);
        }
        self.counts.insert(layer, tokens);
    }

    /// Number of cached tokens for `layer`.
    pub fn len(&self, layer: usize) -> usize {
        self.counts.get(&layer).copied().unwrap_or(0)
    }
    pub fn append(&mut self, layer: usize, k: &[f32], v: &[f32], tokens: usize) {
        self.keys.entry(layer).or_default().extend_from_slice(k);
        self.values.entry(layer).or_default().extend_from_slice(v);
        *self.counts.entry(layer).or_insert(0) += tokens;
    }
    pub fn get(&self, layer: usize) -> (&[f32], &[f32]) {
        (self.keys.get(&layer).map_or(&[][..], |v| v.as_slice()),
         self.values.get(&layer).map_or(&[][..], |v| v.as_slice()))
    }
    pub fn indexer_len(&self, layer: usize) -> usize {
        self.len(layer)
    }
    pub fn append_indexer(&mut self, layer: usize, k: &[f32]) {
        self.indexer_keys.entry(layer).or_default().extend_from_slice(k);
    }
    pub fn indexer_keys(&self, layer: usize) -> Option<&[f32]> {
        self.indexer_keys.get(&layer).map(|v| v.as_slice())
    }
}

/// Full-attention layer: QSA sparse masked SDPA with sigmoid output gate.
/// Cumulative CPU attention forward time (ns), for `MMH3_TIMING` reports.
pub static ATTN_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[derive(Clone)]
pub struct FullAttention {
    pub q: Matrix, pub k: Matrix, pub v: Matrix, pub out: Matrix,
    pub q_norm: Vec<f32>, pub k_norm: Vec<f32>,
    pub indexer: QsaIndexer,
    pub heads: usize, pub kv_heads: usize, pub dim: usize, pub rot_dim: usize,
    pub theta: f32, pub eps: f32,
}

impl FullAttention {
    pub fn from_gguf(set: &GgufSet, layer: usize, cfg: &Qwen4Config) -> Result<Self, String> {
        let p = |n: &str| format!("blk.{layer}.{n}");
        Ok(Self {
            q: load_transposed(set, set.tensor(&p("attn_q.weight")).ok_or("missing attn_q")?)?,
            k: load_transposed(set, set.tensor(&p("attn_k.weight")).ok_or("missing attn_k")?)?,
            v: load_transposed(set, set.tensor(&p("attn_v.weight")).ok_or("missing attn_v")?)?,
            out: load_transposed(set, set.tensor(&p("attn_output.weight")).ok_or("missing attn_output")?)?,
            q_norm: load_vector(set, &p("attn_q_norm.weight"))?,
            k_norm: load_vector(set, &p("attn_k_norm.weight"))?,
            indexer: QsaIndexer::from_gguf(set, layer, cfg)?,
            heads: cfg.attention_heads, kv_heads: cfg.key_value_heads,
            dim: cfg.head_dim, rot_dim: cfg.rope_dim, theta: cfg.rope_theta, eps: cfg.rms_eps,
        })
    }

    /// Upload the projection matrices to the GPU (norms/RoPE/SDPA stay on the CPU).
    #[cfg(target_os = "macos")]
    pub fn to_gpu(&mut self, device: &mmh3_metal::Device) -> Result<(), String> {
        self.q = self.q.to_gpu(device)?;
        self.k = self.k.to_gpu(device)?;
        self.v = self.v.to_gpu(device)?;
        self.out = self.out.to_gpu(device)?;
        self.indexer.q_proj = self.indexer.q_proj.to_gpu(device)?;
        self.indexer.k_proj = self.indexer.k_proj.to_gpu(device)?;
        Ok(())
    }

    #[cfg(target_os = "linux")]
    pub fn to_cuda(&mut self) -> Result<(), String> {
        self.q = self.q.to_cuda()?;
        self.k = self.k.to_cuda()?;
        self.v = self.v.to_cuda()?;
        self.out = self.out.to_cuda()?;
        self.indexer.q_proj = self.indexer.q_proj.to_cuda()?;
        self.indexer.k_proj = self.indexer.k_proj.to_cuda()?;
        Ok(())
    }

    pub fn forward(&self, hidden: &[f32], tokens: usize, position: usize, cache: &mut KvState, layer: usize) -> Result<Vec<f32>, String> {
        let started = std::time::Instant::now();
        let result = self.forward_inner(hidden, tokens, position, cache, layer);
        ATTN_NS.fetch_add(started.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        result
    }

    fn forward_inner(&self, hidden: &[f32], tokens: usize, position: usize, cache: &mut KvState, layer: usize) -> Result<Vec<f32>, String> {
        let q_raw = self.q.matmul(hidden, tokens)?;
        let k_raw = self.k.matmul(hidden, tokens)?;
        let v_raw = self.v.matmul(hidden, tokens)?;
        let heads = self.heads;
        let kv_heads = self.kv_heads;
        let dim = self.dim;
        // q_proj output is per-head interleaved [q(256), gate(256)] (HF: view to
        // [.., heads, 2*head_dim] then chunk), so deinterleave heads first.
        let mut q_part = vec![0.0f32; tokens * heads * dim];
        let mut gate = vec![0.0f32; tokens * heads * dim];
        for t in 0..tokens {
            for h in 0..heads {
                let src = &q_raw[t * heads * 2 * dim + h * 2 * dim..t * heads * 2 * dim + (h + 1) * 2 * dim];
                q_part[(t * heads + h) * dim..(t * heads + h + 1) * dim].copy_from_slice(&src[..dim]);
                gate[(t * heads + h) * dim..(t * heads + h + 1) * dim].copy_from_slice(&src[dim..]);
            }
        }
        let mut q = rms_norm_folded(&q_part, &self.q_norm, self.eps, None);
        let mut k = rms_norm_folded(&k_raw, &self.k_norm, self.eps, None);
        for t in 0..tokens {
            for h in 0..heads {
                let slice = &mut q[(t * heads + h) * dim..(t * heads + h + 1) * dim];
                rope_partial(slice, dim, self.rot_dim, self.theta, position + t);
            }
            for h in 0..kv_heads {
                let slice = &mut k[(t * kv_heads + h) * dim..(t * kv_heads + h + 1) * dim];
                rope_partial(slice, dim, self.rot_dim, self.theta, position + t);
            }
        }
        let old = cache.len(layer);
        cache.append(layer, &k, &v_raw, tokens);
        // Indexer keys: cache the RAW k_proj outputs; pooling, norm and RoPE happen in mask().
        let ik_raw = self.indexer.k_proj.matmul(hidden, tokens)?;
        cache.append_indexer(layer, &ik_raw);
        let (keys, values) = cache.get(layer);
        let total = cache.len(layer);
        let mask = self.indexer.mask(hidden, tokens, total, old, cache.indexer_keys(layer))?;
        let scale = 1.0 / (dim as f32).sqrt();
        let mut attn = vec![0.0f32; tokens * heads * dim];
        // Reusable per-head scratch (avoid per-head allocations), and the
        // softmax probabilities computed once per position (each divides by
        // `sum` exactly once instead of once per output dimension — the
        // same arithmetic per term, bit-identical).
        let mut probs = vec![0.0f32; total];
        let mut logits_buf = vec![f32::NEG_INFINITY; total];
        for t in 0..tokens {
            // Visible positions depend only on the query token, not the head.
            let visible: Vec<usize> = (0..total).filter(|&p| mask[t * total + p]).collect();
            for h in 0..heads {
                let kv = h / (heads / kv_heads);
                let qv = &q[(t * heads + h) * dim..(t * heads + h + 1) * dim];
                for v in logits_buf.iter_mut() { *v = f32::NEG_INFINITY; }
                let mut max = f32::NEG_INFINITY;
                for &p in &visible {
                    let off = (p * kv_heads + kv) * dim;
                    if off + dim > keys.len() { continue; }
                    let dot: f32 = qv.iter().zip(&keys[off..off + dim]).map(|(a, b)| a * b).sum();
                    let logit = dot * scale;
                    logits_buf[p] = logit;
                    if logit > max { max = logit; }
                }
                // Probabilities, each divided by `sum` exactly once (the
                // previous code divided per output dimension). Same terms,
                // same order, bit-identical results.
                let mut sum = 0.0f32;
                for &p in &visible {
                    let l = logits_buf[p];
                    let e = if l == f32::NEG_INFINITY { 0.0 } else { (l - max).exp() };
                    probs[p] = e;
                    sum += e;
                }
                for &p in &visible {
                    probs[p] /= sum;
                }
                let o = &mut attn[(t * heads + h) * dim..(t * heads + h + 1) * dim];
                for d in 0..dim {
                    let mut value = 0.0f32;
                    for &p in &visible {
                        let off = (p * kv_heads + kv) * dim;
                        if off + dim <= values.len() {
                            value += probs[p] * values[off + d];
                        }
                    }
                    o[d] = value;
                }
            }
        }
        // Output gate (sigmoid) applied to the concatenated head outputs, then o_proj.
        let mut gated = vec![0.0f32; tokens * heads * dim];
        for i in 0..gated.len() {
            gated[i] = attn[i] / (1.0 + (-gate[i]).exp());
        }
        self.out.matmul(&gated, tokens)
    }
}

/// GPU-resident KV cache for one attention layer (decode): K/V rows live
/// in growing device arrays (concat-append; O(total) copy per token —
/// fine for short/medium contexts, revisit with preallocated buffers for
/// very long ones). Indexer raw keys stay on the CPU (mask computation).
#[cfg(target_os = "macos")]
pub struct ResidentKv {
    pub k: Option<mmh3_metal::ops::Array>,
    pub v: Option<mmh3_metal::ops::Array>,
    pub indexer_raw: Vec<f32>,
    pub count: usize,
}

#[cfg(target_os = "macos")]
impl ResidentKv {
    pub fn new() -> Self {
        Self { k: None, v: None, indexer_raw: Vec::new(), count: 0 }
    }

    /// Take over a CPU KvState's contents for `layer`.
    pub fn from_cpu(
        device: &mmh3_metal::Device,
        kv_heads: usize,
        dim: usize,
        keys: &[f32],
        values: &[f32],
        indexer_raw: Vec<f32>,
        count: usize,
    ) -> Result<Self, String> {
        let err = |e: mmh3_metal::Error| e.to_string();
        let width = kv_heads * dim;
        let (k, v) = if count > 0 {
            (
                Some(mmh3_metal::ops::Array::from_f32(device, count, width, keys).map_err(err)?),
                Some(mmh3_metal::ops::Array::from_f32(device, count, width, values).map_err(err)?),
            )
        } else {
            (None, None)
        };
        Ok(Self { k, v, indexer_raw, count })
    }

    fn append(&mut self, k_row: mmh3_metal::ops::Array, v_row: mmh3_metal::ops::Array) -> Result<(), String> {
        let err = |e: mmh3_metal::Error| e.to_string();
        self.k = Some(match self.k.take() {
            Some(old) => mmh3_metal::ops::Array::concat(&[old, k_row], false).map_err(err)?,
            None => k_row,
        });
        self.v = Some(match self.v.take() {
            Some(old) => mmh3_metal::ops::Array::concat(&[old, v_row], false).map_err(err)?,
            None => v_row,
        });
        self.count += 1;
        Ok(())
    }
}

#[cfg(target_os = "macos")]
impl FullAttention {
    /// Single-token GPU-resident attention: projections, norms, RoPE,
    /// KV append and SDPA stay on the device; the QSA indexer mask is
    /// computed on the CPU from the downloaded mixed state (one small
    /// download per attention layer), then selected KV rows are gathered
    /// on-device for dense attention.
    pub fn forward_gpu(
        &self,
        mixed: &mmh3_metal::ops::Array,
        position: usize,
        kv: &mut ResidentKv,
    ) -> Result<mmh3_metal::ops::Array, String> {
        use mmh3_metal::ops::Array;
        let err = |e: mmh3_metal::Error| e.to_string();
        let dev = mixed.device();
        let q_raw = self.q.matmul_array(mixed)?;
        let k_raw = self.k.matmul_array(mixed)?;
        let v_raw = self.v.matmul_array(mixed)?;
        let (q_part, gate) = q_raw.deinterleave_qg(self.heads, self.dim).map_err(err)?;
        let angles = |rows: usize| -> Result<Array, String> {
            let half = self.rot_dim / 2;
            let mut a = Vec::with_capacity(rows * half);
            for _ in 0..rows {
                for i in 0..half {
                    let freq = self.theta.powf(-2.0 * i as f32 / self.rot_dim as f32);
                    a.push(position as f32 * freq);
                }
            }
            Array::from_f32(dev, rows, half, &a).map_err(err)
        };
        let q_w = Array::from_f32(dev, 1, self.dim, &self.q_norm).map_err(err)?;
        let q = q_part
            .reshape(self.heads, self.dim)
            .map_err(err)?
            .norm(&q_w, self.eps, false)
            .map_err(err)?
            .reshape(1, self.heads * self.dim)
            .map_err(err)?
            .rope(self.heads, &angles(1)?)
            .map_err(err)?;
        let k_w = Array::from_f32(dev, 1, self.dim, &self.k_norm).map_err(err)?;
        let k = k_raw
            .reshape(self.kv_heads, self.dim)
            .map_err(err)?
            .norm(&k_w, self.eps, false)
            .map_err(err)?
            .reshape(1, self.kv_heads * self.dim)
            .map_err(err)?
            .rope(self.kv_heads, &angles(1)?)
            .map_err(err)?;
        let k_row = k.reshape(1, self.kv_heads * self.dim).map_err(err)?;
        let v_row = v_raw.reshape(1, self.kv_heads * self.dim).map_err(err)?;
        kv.append(k_row, v_row)?;
        // Indexer mask on CPU (downloads the mixed state once).
        let mixed_cpu = mixed.to_f32().map_err(err)?;
        let ik = self.indexer.k_proj.matmul(&mixed_cpu, 1)?;
        kv.indexer_raw.extend_from_slice(&ik);
        let total = kv.count;
        let mask = self.indexer.mask(&mixed_cpu, 1, total, total - 1, Some(&kv.indexer_raw))?;
        let selected: Vec<u32> = mask
            .iter()
            .enumerate()
            .filter(|(_, m)| **m)
            .map(|(i, _)| i as u32)
            .collect();
        let k_g = kv.k.as_ref().expect("kv appended").gather_rows(&selected).map_err(err)?;
        let v_g = kv.v.as_ref().expect("kv appended").gather_rows(&selected).map_err(err)?;
        let attn = q
            .attention(&k_g, &v_g, self.heads, self.kv_heads, false)
            .map_err(err)?;
        let gated = attn.mul(&gate.sigmoid().map_err(err)?).map_err(err)?;
        self.out.matmul_array(&gated)
    }
}

/// MoE layer: router + routed experts (supplied by caller) + sigmoid-gated shared expert.
#[derive(Clone)]
pub struct MoeGate {
    pub router: Matrix,        // [experts, hidden]
    pub shared_gate: Vec<f32>, // [hidden]
    pub gate_shexp: Matrix,    // [intermediate, hidden]
    pub up_shexp: Matrix,
    pub down_shexp: Matrix,    // [hidden, intermediate]
    pub experts: usize,
    pub top_k: usize,
}

impl MoeGate {
    pub fn from_gguf(set: &GgufSet, layer: usize, cfg: &Qwen4Config) -> Result<Self, String> {
        let p = |n: &str| format!("blk.{layer}.{n}");
        Ok(Self {
            router: load_transposed(set, set.tensor(&p("ffn_gate_inp.weight")).ok_or("missing router")?)?,
            shared_gate: load_vector(set, &p("ffn_gate_inp_shexp.weight"))?,
            gate_shexp: load_transposed(set, set.tensor(&p("ffn_gate_shexp.weight")).ok_or("missing shared gate")?)?,
            up_shexp: load_transposed(set, set.tensor(&p("ffn_up_shexp.weight")).ok_or("missing shared up")?)?,
            down_shexp: load_transposed(set, set.tensor(&p("ffn_down_shexp.weight")).ok_or("missing shared down")?)?,
            experts: cfg.experts, top_k: cfg.experts_per_token,
        })
    }

    /// Upload the router/shared projections to the GPU (routing math stays on the CPU).
    #[cfg(target_os = "macos")]
    pub fn to_gpu(&mut self, device: &mmh3_metal::Device) -> Result<(), String> {
        self.router = self.router.to_gpu(device)?;
        self.gate_shexp = self.gate_shexp.to_gpu(device)?;
        self.up_shexp = self.up_shexp.to_gpu(device)?;
        self.down_shexp = self.down_shexp.to_gpu(device)?;
        Ok(())
    }

    #[cfg(target_os = "linux")]
    pub fn to_cuda(&mut self) -> Result<(), String> {
        self.router = self.router.to_cuda()?;
        self.gate_shexp = self.gate_shexp.to_cuda()?;
        self.up_shexp = self.up_shexp.to_cuda()?;
        self.down_shexp = self.down_shexp.to_cuda()?;
        Ok(())
    }

    /// Route tokens to top-k experts (softmax over full logits, then renormalise top-k).
    pub fn route(&self, hidden: &[f32], tokens: usize) -> Result<(Vec<usize>, Vec<f32>), String> {
        let logits = self.router.matmul(hidden, tokens)?;
        self.route_from_logits(&logits, tokens)
    }

    /// Top-k selection from precomputed router logits `[tokens, experts]`.
    pub fn route_from_logits(&self, logits: &[f32], tokens: usize) -> Result<(Vec<usize>, Vec<f32>), String> {
        if self.top_k > self.experts {
            return Err(format!(
                "top_k {} exceeds the {} router experts",
                self.top_k, self.experts
            ));
        }
        let mut chosen = Vec::with_capacity(tokens * self.top_k);
        let mut weights = Vec::with_capacity(tokens * self.top_k);
        for t in 0..tokens {
            let row = &logits[t * self.experts..(t + 1) * self.experts];
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let probs: Vec<f32> = row.iter().map(|&v| (v - max).exp()).collect();
            let sum: f32 = probs.iter().sum();
            let probs: Vec<f32> = probs.into_iter().map(|v| v / sum).collect();
            let mut order: Vec<usize> = (0..self.experts).collect();
            order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then(a.cmp(&b)));
            let top = &order[..self.top_k];
            let top_sum: f32 = top.iter().map(|&i| probs[i]).sum();
            for &i in top {
                chosen.push(i);
                weights.push(probs[i] / top_sum);
            }
        }
        Ok((chosen, weights))
    }

    /// Sigmoid-gated shared expert output (the routed experts are added by the caller).
    pub fn shared(&self, hidden: &[f32], tokens: usize) -> Result<Vec<f32>, String> {
        let g = self.gate_shexp.matmul(hidden, tokens)?;
        let u = self.up_shexp.matmul(hidden, tokens)?;
        let mut act = vec![0.0f32; g.len()];
        for i in 0..g.len() {
            act[i] = (g[i] / (1.0 + (-g[i]).exp())) * u[i];
        }
        let out = self.down_shexp.matmul(&act, tokens)?;
        let mut result = vec![0.0f32; out.len()];
        for t in 0..tokens {
            let row = &hidden[t * self.shared_gate.len()..(t + 1) * self.shared_gate.len()];
            let dot: f32 = row.iter().zip(&self.shared_gate).map(|(a, b)| a * b).sum();
            // Hoist the (loop-invariant) divisor; the division itself stays
            // so each element's rounding is unchanged.
            let divisor = 1.0 + (-dot).exp();
            for j in 0..(out.len() / tokens) {
                result[t * (out.len() / tokens) + j] = out[t * (out.len() / tokens) + j] / divisor;
            }
        }
        Ok(result)
    }
}