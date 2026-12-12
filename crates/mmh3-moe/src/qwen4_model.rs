//! Qwen4-35B-A3B text-only decoder assembly.
//!
//! Ties together Hyper-Connections, GatedDeltaNet / QSA attention, MoE gating
//! (with routed experts supplied by the caller) and PLE n-gram injection.
//! Ported from HuggingFace `modeling_qwen4_exp.py` (Apache-2.0).

use crate::gguf::{GgufSet, TensorInfo};
use crate::model::Qwen4Config;

use crate::qwen4::{load_matrix_transposed, load_vector, HcMixer, PleLayer, SsmState};
use crate::qwen4_attn::{FullAttention, KvState, MoeGate};

/// Number of upcoming layers to prefetch experts for (tunable via CLI).
pub static LOOKAHEAD_DEPTH: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(2);

/// Per-layer weights that are always resident (routed experts are streamed).
#[derive(Clone)]
pub struct Qwen4Layer {
    pub attn_hc: HcMixer,
    pub ffn_hc: HcMixer,
    pub ssm: Option<crate::qwen4::SsmLayer>,
    pub attn: Option<FullAttention>,
    pub moe: MoeGate,
    pub ple: Option<PleLayer>,
    pub recurrent: bool,
}

fn hc_mixer(set: &GgufSet, layer: usize, which: &str, hc_streams: usize) -> Result<HcMixer, String> {
    let p = |n: &str| format!("blk.{layer}.hc_{which}_{n}.weight");
    let norm = load_vector(set, &p("norm"))?;
    let up = load_matrix_transposed(set, set.tensor(&p("up")).ok_or("missing hc up")?)?;
    let down_inject = set.tensor(&p("down_inject"));
    if let Some(info) = down_inject {
        // [in=hc*hidden, out=low_rank+hc]: down rows first, inject rows last.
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

/// Callback that evaluates the routed experts of one layer.
///
/// Arguments: `(layer, mixed_hidden, tokens, chosen, weights)` where `chosen` and
/// `weights` are flat `[tokens * top_k]` slices as produced by [`MoeGate::route`].
/// Returns the summed contribution with shape `[tokens, hidden]`.
pub type ExpertFn<'a> =
    dyn FnMut(usize, &[f32], usize, &[usize], &[f32]) -> Result<Vec<f32>, String> + 'a;

/// The complete Qwen4-35B-A3B text decoder.
pub struct Qwen4Model {
    pub cfg: Qwen4Config,
    pub embed: crate::qwen4::Matrix,
    pub head: crate::qwen4::Matrix,
    pub head_norm: Vec<f32>,
    pub head_down: crate::qwen4::Matrix,
    pub head_up: crate::qwen4::Matrix,
    pub layers: Vec<Qwen4Layer>,
}

impl Qwen4Model {
    pub fn from_gguf(set: &GgufSet) -> Result<Self, String> {
        let cfg = Qwen4Config::from_gguf(set)?;
        let get = |name: &str| -> Result<&TensorInfo, String> {
            set.tensor(name).ok_or_else(|| format!("missing tensor {name}"))
        };
        let embed = load_matrix_transposed(set, get("token_embd.weight")?)?;
        let head = load_matrix_transposed(set, get("output.weight")?)?;
        let head_norm = load_vector(set, "output_hc_norm.weight")?;
        let head_down = load_matrix_transposed(set, get("output_hc_down.weight")?)?;
        let head_up = load_matrix_transposed(set, get("output_hc_up.weight")?)?;
        let mut ple = if cfg.ple_layers.is_empty() { None } else { Some(PleLayer::from_gguf(set, &cfg, cfg.ple_layers[0])?) };

        let mut layers = Vec::with_capacity(cfg.layers);
        for il in 0..cfg.layers {
            let recurrent = cfg.recurrent.get(il).copied().unwrap_or(false);
            let (ssm, attn) = if recurrent {
                (Some(crate::qwen4::SsmLayer::from_gguf(set, il, &cfg)?), None)
            } else {
                (None, Some(FullAttention::from_gguf(set, il, &cfg)?))
            };
            layers.push(Qwen4Layer {
                attn_hc: hc_mixer(set, il, "attn", cfg.hc_streams)?,
                ffn_hc: hc_mixer(set, il, "ffn", cfg.hc_streams)?,
                ssm, attn,
                moe: MoeGate::from_gguf(set, il, &cfg)?,
                ple: if cfg.ple_layers.contains(&il) { ple.take() } else { None },
                recurrent,
            });
        }
        Ok(Self { cfg, embed, head, head_norm, head_down, head_up, layers })
    }

    /// Fresh zero recurrent and convolution states for every layer, ready for
    /// a new generation sequence.
    pub fn new_states(&self) -> (Vec<SsmState>, Vec<Vec<f32>>) {
        let ssm_states = self.layers.iter().map(|layer| {
            layer.ssm.as_ref().map(|s| s.zero_state())
                .unwrap_or_else(|| SsmState::zero(1, 1, 1))
        }).collect();
        let conv_states = self.layers.iter().map(|layer| {
            layer.ssm.as_ref().map(|s| s.zero_conv_state()).unwrap_or_default()
        }).collect();
        (ssm_states, conv_states)
    }

    /// Upload every projection matrix (but not the embedding table, whose rows
    /// are looked up lazily on the CPU) to the GPU. Elementwise/recurrent math
    /// stays on the CPU; `matmul` dispatches per matrix storage.
    #[cfg(target_os = "macos")]
    pub fn to_gpu(&mut self, device: &mmh3_metal::Device) -> Result<(), String> {
        self.head = self.head.to_gpu(device)?;
        self.head_down = self.head_down.to_gpu(device)?;
        self.head_up = self.head_up.to_gpu(device)?;
        for layer in &mut self.layers {
            layer.attn_hc.to_gpu(device)?;
            layer.ffn_hc.to_gpu(device)?;
            if let Some(ssm) = &mut layer.ssm {
                ssm.to_gpu(device)?;
            }
            if let Some(attn) = &mut layer.attn {
                attn.to_gpu(device)?;
            }
            layer.moe.to_gpu(device)?;
        }
        Ok(())
    }

    /// Upload every dense matrix (not the embedding table, which is row-
    /// looked-up on the CPU) to CUDA for the hybrid dense path.
    #[cfg(target_os = "linux")]
    pub fn to_cuda(&mut self) -> Result<(), String> {
        self.head = self.head.to_cuda()?;
        self.head_down = self.head_down.to_cuda()?;
        self.head_up = self.head_up.to_cuda()?;
        for layer in &mut self.layers {
            layer.attn_hc.to_cuda()?;
            layer.ffn_hc.to_cuda()?;
            if let Some(ssm) = &mut layer.ssm {
                ssm.to_cuda()?;
            }
            if let Some(attn) = &mut layer.attn {
                attn.to_cuda()?;
            }
            layer.moe.to_cuda()?;
        }
        Ok(())
    }

    /// Clone this model and upload the clone's projections to the GPU,
    /// leaving `self` as the CPU-stored copy for prefill. Q8_0 matrices are
    /// kept quantized on device (`GpuQuant`), so the extra copy costs much
    /// less than a second f32 materialization.
    #[cfg(target_os = "macos")]
    pub fn to_gpu_clone(&self, device: &mmh3_metal::Device) -> Result<Self, String> {
        let mut gpu = Self {
            cfg: self.cfg.clone(),
            embed: self.embed.clone(),
            head: self.head.clone(),
            head_norm: self.head_norm.clone(),
            head_down: self.head_down.clone(),
            head_up: self.head_up.clone(),
            layers: self.layers.clone(),
        };
        gpu.to_gpu(device)?;
        Ok(gpu)
    }

    /// Run one forward pass over `tokens` token ids. `experts` evaluates routed experts.
    pub fn forward(
        &self, input_ids: &[u32], position: usize, experts: &mut ExpertFn<'_>,
        ssm_states: &mut [SsmState], ssm_conv_states: &mut [Vec<f32>], kv: &mut KvState,
        ple_conv: &mut Vec<f32>, ple_ids: &mut Vec<f32>,
    ) -> Result<Vec<f32>, String> {
        self.forward_impl(input_ids, position, experts, ssm_states, ssm_conv_states, kv, ple_conv, ple_ids, None, None).map(|(logits, _)| logits)
    }

    /// Like [`Self::forward`], calling `hook(layer, residual)` after each layer
    /// with the wide residual snapshot (for fixture cross-checks).
    pub fn forward_traced(
        &self, input_ids: &[u32], position: usize, experts: &mut ExpertFn<'_>,
        ssm_states: &mut [SsmState], ssm_conv_states: &mut [Vec<f32>], kv: &mut KvState,
        ple_conv: &mut Vec<f32>, ple_ids: &mut Vec<f32>,
        hook: &mut dyn FnMut(usize, &[f32]),
    ) -> Result<Vec<f32>, String> {
        self.forward_impl(input_ids, position, experts, ssm_states, ssm_conv_states, kv, ple_conv, ple_ids, Some(hook), None).map(|(logits, _)| logits)
    }

    /// Like [`Self::forward`], calling `predict(layer, residual, tokens)`
    /// after each layer's FFN combine with the updated wide residual, so the
    /// caller can stage the next layer's experts while this layer's compute
    /// would otherwise be the only overlap window.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_predicted(
        &self, input_ids: &[u32], position: usize, experts: &mut ExpertFn<'_>,
        ssm_states: &mut [SsmState], ssm_conv_states: &mut [Vec<f32>], kv: &mut KvState,
        ple_conv: &mut Vec<f32>, ple_ids: &mut Vec<f32>,
        predict: &mut dyn FnMut(usize, &[f32], usize),
    ) -> Result<Vec<f32>, String> {
        self.forward_impl(input_ids, position, experts, ssm_states, ssm_conv_states, kv, ple_conv, ple_ids, None, Some(predict)).map(|(logits, _)| logits)
    }

    /// Like [`Self::forward`], but also returns the wide residual after the
    /// last input token's final combine (`[hc * hidden]`) — the trunk hidden
    /// state consumed by the MTP draft head.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_full(
        &self, input_ids: &[u32], position: usize, experts: &mut ExpertFn<'_>,
        ssm_states: &mut [SsmState], ssm_conv_states: &mut [Vec<f32>], kv: &mut KvState,
        ple_conv: &mut Vec<f32>, ple_ids: &mut Vec<f32>,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        self.forward_impl(input_ids, position, experts, ssm_states, ssm_conv_states, kv, ple_conv, ple_ids, None, None)
    }

    /// [`Self::forward_full`] with the per-layer predict hook (see
    /// [`Self::forward_predicted`]).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_full_predicted(
        &self, input_ids: &[u32], position: usize, experts: &mut ExpertFn<'_>,
        ssm_states: &mut [SsmState], ssm_conv_states: &mut [Vec<f32>], kv: &mut KvState,
        ple_conv: &mut Vec<f32>, ple_ids: &mut Vec<f32>,
        predict: &mut dyn FnMut(usize, &[f32], usize),
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        self.forward_impl(input_ids, position, experts, ssm_states, ssm_conv_states, kv, ple_conv, ple_ids, None, Some(predict))
    }

    /// [`Self::forward_full`] with both the trace hook and predict hook
    /// (used to capture per-token trunk residuals for MTP seeding).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_full_traced_predicted(
        &self, input_ids: &[u32], position: usize, experts: &mut ExpertFn<'_>,
        ssm_states: &mut [SsmState], ssm_conv_states: &mut [Vec<f32>], kv: &mut KvState,
        ple_conv: &mut Vec<f32>, ple_ids: &mut Vec<f32>,
        hook: &mut dyn FnMut(usize, &[f32]),
        predict: &mut dyn FnMut(usize, &[f32], usize),
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        self.forward_impl(input_ids, position, experts, ssm_states, ssm_conv_states, kv, ple_conv, ple_ids, Some(hook), Some(predict))
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_impl(
        &self, input_ids: &[u32], position: usize, experts: &mut ExpertFn<'_>,
        ssm_states: &mut [SsmState], ssm_conv_states: &mut [Vec<f32>], kv: &mut KvState,
        ple_conv: &mut Vec<f32>, ple_ids: &mut Vec<f32>,
        mut hook: Option<&mut dyn FnMut(usize, &[f32])>,
        mut predict: Option<&mut dyn FnMut(usize, &[f32], usize)>,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        if ssm_states.len() != self.layers.len() || ssm_conv_states.len() != self.layers.len() {
            return Err("SSM state slices must have one entry per layer".into());
        }
        let tokens = input_ids.len();
        let hidden = self.cfg.hidden;
        let hc = self.cfg.hc_streams;
        let dim = hidden * hc;
        // Token embedding is a row lookup, not a matrix-vector product. `embed` is [vocab, hidden].
        let mut embedded = vec![0.0f32; tokens * hidden];
        for (t, &id) in input_ids.iter().enumerate() {
            let index = id as usize;
            if index >= self.embed.rows {
                return Err(format!("token id {index} is outside the embedding table"));
            }
            embedded[t * hidden..(t + 1) * hidden].copy_from_slice(&self.embed.row_vec(index)?);
        }
        // Wide residual starts as hc identical copies of the embedding.
        let mut residual = vec![0.0f32; dim * tokens];
        for t in 0..tokens {
            for s in 0..hc {
                residual[t * dim + s * hidden..t * dim + (s + 1) * hidden]
                    .copy_from_slice(&embedded[t * hidden..(t + 1) * hidden]);
            }
        }
        for (il, layer) in self.layers.iter().enumerate() {
            if let Some(ple) = &layer.ple {
                let injected = ple.forward(&residual, tokens, input_ids, ple_conv, ple_ids)?;
                for (a, b) in residual.iter_mut().zip(injected) { *a += b; }
            }
            let (mixed, inject) = layer.attn_hc.mix(&residual, tokens, hidden, hc, self.cfg.rms_eps)?;
            let attn_out = if let Some(ssm) = &layer.ssm {
                ssm.forward(&mixed, tokens, &mut ssm_states[il], &mut ssm_conv_states[il])?
            } else {
                layer.attn.as_ref().unwrap().forward(&mixed, tokens, position, kv, il)?
            };
            HcMixer::combine(&mut residual, &attn_out, &inject, hidden, hc, tokens);

            let (mixed, inject) = layer.ffn_hc.mix(&residual, tokens, hidden, hc, self.cfg.rms_eps)?;
            let (chosen, weights) = layer.moe.route(&mixed, tokens)?;
            let routed = experts(il, &mixed, tokens, &chosen, &weights)?;
            let shared = layer.moe.shared(&mixed, tokens)?;
            if routed.len() != shared.len() {
                return Err(format!(
                    "layer {il}: routed experts returned {} values, shared expert {}",
                    routed.len(), shared.len()
                ));
            }
            let mut ffn_out = routed;
            for (r, s) in ffn_out.iter_mut().zip(shared) { *r += s; }
            HcMixer::combine(&mut residual, &ffn_out, &inject, hidden, hc, tokens);
            if let Some(predict) = predict.as_deref_mut() {
                predict(il, &residual, tokens);
            }
            if let Some(hook) = hook.as_deref_mut() {
                hook(il, &residual);
            }
        }

        // Final mixer carries the output norm; no separate RMSNorm.
        let final_mixer = HcMixer {
            norm: self.head_norm.clone(),
            down: self.head_down.clone(),
            up: self.head_up.clone(),
            inject: crate::qwen4::Matrix::new(hc, self.head_down.cols, vec![0.0; hc * self.head_down.cols])?,
        };
        // The wide residual after the last token's final combine is the
        // trunk hidden state the MTP head reads (`t_h_nextn` in llama.cpp).
        let last_residual = if tokens > 0 {
            residual[(tokens - 1) * dim..tokens * dim].to_vec()
        } else {
            Vec::new()
        };
        let (mixed, _) = final_mixer.mix(&residual, tokens, hidden, hc, self.cfg.rms_eps)?;
        Ok((self.head.matmul(&mixed, tokens)?, last_residual))
    }
}

// ---------------------------------------------------------------------------
// Streamed routed experts (Phase 2 integration)
// ---------------------------------------------------------------------------

/// Evaluator for Qwen4 routed experts whose weights live on disk.
///
/// It stages each selected expert through [`crate::stream::ExpertStream`] (LRU cache,
/// predictor, shard reads) and computes it on the device when the backend supports
/// `expert_ffn`; otherwise it falls back to dequantizing the staged mirror on the CPU.
/// The model forward pass is unchanged either way.
/// Cumulative enter() time (ns) inside expert evaluation, for `MMH3_TIMING`.
pub static ENTER_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Cumulative predict_next time (ns).
pub static PREDICT_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Cumulative expert evaluate time (ns, includes enter + compute).
pub static EVAL_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub struct Qwen4ExpertStream<'a, C: crate::cache::CachePolicy, D: crate::device::Device> {
    stream: crate::stream::ExpertStream<'a, C, D>,
    expert_intermediate: usize,
    hidden: usize,
}

impl<'a, C: crate::cache::CachePolicy, D: crate::device::Device> Qwen4ExpertStream<'a, C, D> {
    pub fn new(stream: crate::stream::ExpertStream<'a, C, D>, cfg: &Qwen4Config) -> Self {
        Self { stream, expert_intermediate: cfg.expert_intermediate, hidden: cfg.hidden }
    }

    pub fn stream_mut(&mut self) -> &mut crate::stream::ExpertStream<'a, C, D> {
        &mut self.stream
    }

    /// Predict the next layers' experts and stage them now.
    ///
    /// Approximates each upcoming layer's MoE input by running its (cheap)
    /// HC mix on the current post-layer residual — skipping attention
    /// blocks — then routes the last token through the stream predictor and
    /// prefetches the winners. Lookahead depth is `LOOKAHEAD_DEPTH`
    /// (default 2, re-measured best after the reader-thread speedup; the
    /// knob accepts `--lookahead-depth`). Measured offline at ~81%
    /// top-k recall for one layer ahead on this architecture (vs ~63% for
    /// routing the current layer's mixed state directly). No-ops when the
    /// stream has no predictor.
    pub fn predict_next(&mut self, model: &Qwen4Model, layer: usize, residual: &[f32], tokens: usize) {
        let started = std::time::Instant::now();
        self.predict_next_inner(model, layer, residual, tokens);
        PREDICT_NS.fetch_add(started.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    }

    fn predict_next_inner(&mut self, model: &Qwen4Model, layer: usize, residual: &[f32], tokens: usize) {
        if tokens == 0 {
            return;
        }
        // HC mix is per-token independent, and only the last token's routing
        // is predicted, so mix just that token's wide residual instead of
        // the whole prompt on long prefills.
        let dim = self.hidden * model.cfg.hc_streams;
        let last = &residual[(tokens - 1) * dim..tokens * dim];
        for ahead in 1..=crate::qwen4_model::LOOKAHEAD_DEPTH.load(std::sync::atomic::Ordering::Relaxed) {
            let Some(next) = model.layers.get(layer + ahead) else { break };
            let Ok((approx, _)) = next.ffn_hc.mix(
                last, 1, self.hidden, model.cfg.hc_streams, model.cfg.rms_eps,
            ) else {
                continue;
            };
            let state = &approx[..self.hidden];
            let wanted = self.stream.predict(layer + ahead, state, model.cfg.experts_per_token);
            if !wanted.is_empty() {
                let _ = self.stream.prefetch(&wanted);
            }
        }
    }

    /// Evaluate routed experts for one layer. `chosen`/`weights` are flat
    /// `[tokens * top_k]` slices from [`MoeGate::route`].
    pub fn evaluate(
        &mut self, layer: usize, hidden: &[f32], tokens: usize,
        chosen: &[usize], weights: &[f32], top_k: usize,
    ) -> Result<Vec<f32>, String> {
        let started = std::time::Instant::now();
        let result = self.evaluate_inner(layer, hidden, tokens, chosen, weights, top_k);
        EVAL_NS.fetch_add(started.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        result
    }

    fn evaluate_inner(
        &mut self, layer: usize, hidden: &[f32], tokens: usize,
        chosen: &[usize], weights: &[f32], top_k: usize,
    ) -> Result<Vec<f32>, String> {
        let mut out = vec![0.0f32; tokens * self.hidden];
        if tokens == 0 {
            return Ok(out);
        }
        if chosen.len() < tokens * top_k || weights.len() < tokens * top_k {
            return Err("routing slices shorter than tokens * top_k".into());
        }
        // One enter per layer visit with the full routing (all tokens) when
        // the distinct-expert count fits comfortably in the arena; the
        // stream then decides, scores predictions and stages slots once
        // instead of per-token churn. With a small arena, a whole prompt's
        // distinct experts can exceed the slot count (all of them are
        // "protected" simultaneously), so fall back to per-token enters.
        let unique_count = {
            let mut seen = std::collections::HashSet::new();
            let mut n = 0;
            for &e in &chosen[..tokens * top_k] {
                if seen.insert(e) {
                    n += 1;
                }
            }
            n
        };
        let batched = unique_count * 2 <= self.stream.device().slots();
        if batched {
            let routing = crate::model::Routing::new(
                chosen[..tokens * top_k].to_vec(),
                weights[..tokens * top_k].to_vec(),
            )?;
            let enter_started = std::time::Instant::now();
            self.stream.enter(layer, &routing)?;
            ENTER_NS.fetch_add(enter_started.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        }
        for t in 0..tokens {
            if !batched {
                let routing = crate::model::Routing::new(
                    chosen[t * top_k..(t + 1) * top_k].to_vec(),
                    weights[t * top_k..(t + 1) * top_k].to_vec(),
                )?;
                let enter_started = std::time::Instant::now();
                self.stream.enter(layer, &routing)?;
                ENTER_NS.fetch_add(enter_started.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            }
            let input = &hidden[t * self.hidden..(t + 1) * self.hidden];
            // Resolve slots and verify staged mirrors before any compute.
            let mut jobs: Vec<(usize, usize, f32)> = Vec::with_capacity(top_k);
            for pick in 0..top_k {
                let at = t * top_k + pick;
                let expert = chosen[at];
                let weight = weights[at];
                let dev_slot = self.stream.slot_of(crate::expert::ExpertId::new(layer, expert))
                    .ok_or_else(|| format!("expert {expert} has no slot after enter"))?;
                if let Some(staged) = self.stream.device().weights(dev_slot) {
                    if staged.id != crate::expert::ExpertId::new(layer, expert) {
                        return Err(format!(
                            "slot {dev_slot} holds {} but expert {expert} was requested",
                            staged.id
                        ));
                    }
                }
                jobs.push((dev_slot, expert, weight));
            }
            // Fast path: device-side weighted sum (one readback for all
            // picks). Falls back to per-pick compute when unsupported.
            let sum_jobs: Vec<(usize, f32)> = jobs.iter().map(|&(s, _, w)| (s, w)).collect();
            let mut summed = vec![0.0f32; self.hidden];
            let computed = self.stream.device_mut().expert_ffn_sum(
                &sum_jobs, input, self.hidden, self.expert_intermediate, &mut summed,
            ).map_err(|e| e.to_string())?;
            if computed.is_some() {
                for r in 0..self.hidden {
                    out[t * self.hidden + r] += summed[r];
                }
                continue;
            }
            for &(dev_slot, expert, weight) in &jobs {
                let mut expert_out = vec![0.0f32; self.hidden];
                let computed = self.stream.device_mut().expert_ffn(
                    dev_slot, input, self.hidden, self.expert_intermediate, &mut expert_out,
                ).map_err(|e| e.to_string())?;
                if computed.is_none() {
                    // CPU fallback from the staged mirror: fused
                    // dequantize+dot per row (no full-matrix f32
                    // materialization). Accumulation order follows
                    // `Quant::dot_row` (factored scales, 4 partials).
                    let ew = self.stream.device().weights(dev_slot)
                        .ok_or_else(|| format!("expert {expert} is not staged"))?;
                    // Per-matrix quants: mixed-quant files differ per matrix.
                    let [gate_q, up_q, down_q] = ew.quants;
                    let gate_per = crate::dequant::row_bytes(gate_q, self.hidden)
                        .ok_or("gate row is not block-aligned")?;
                    let up_per = crate::dequant::row_bytes(up_q, self.hidden)
                        .ok_or("up row is not block-aligned")?;
                    let down_per = crate::dequant::row_bytes(down_q, self.expert_intermediate)
                        .ok_or("down row is not block-aligned")?;
                    let mut act = vec![0.0f32; self.expert_intermediate];
                    for j in 0..self.expert_intermediate {
                        let g = gate_q.dot_row(&ew.gate[j * gate_per..(j + 1) * gate_per], input)?;
                        let u = up_q.dot_row(&ew.up[j * up_per..(j + 1) * up_per], input)?;
                        act[j] = (g / (1.0 + (-g).exp())) * u;
                    }
                    for r in 0..self.hidden {
                        expert_out[r] = down_q.dot_row(&ew.down[r * down_per..(r + 1) * down_per], &act)?;
                    }
                }
                for r in 0..self.hidden {
                    out[t * self.hidden + r] += weight * expert_out[r];
                }
            }
        }
        Ok(out)
    }
}



// ---------------------------------------------------------------------------
// MTP draft head (speculative decoding)
// ---------------------------------------------------------------------------

/// The single-block multi-token-prediction head from Unsloth's standalone
/// `mtp-Qwen4-35B-A3B-*.gguf` files (llama.cpp `graph_mtp` semantics):
/// `eh_proj([enorm(e) ; hnorm(h)_s])` per HC stream recreates the wide
/// residual, one standard full-attention QSA layer + MoE block runs, and
/// the block's own HC head mixer feeds the shared trunk `lm_head`.
/// Draft attention is local to the current speculation round (a fresh
/// KV cache per round); with ≤4 draft tokens the QSA indexer pools are
/// all in the always-visible tail, so this is dense-equivalent.
pub struct MtpDraft<'a, C: crate::cache::CachePolicy, D: crate::device::Device> {
    eh_proj: crate::qwen4::Matrix,
    enorm: Vec<f32>,
    hnorm: Vec<f32>,
    head_mixer: HcMixer,
    attn_hc: HcMixer,
    ffn_hc: HcMixer,
    attn: FullAttention,
    moe: MoeGate,
    experts: Qwen4ExpertStream<'a, C, D>,
    kv: KvState,
    /// Optional restricted draft vocabulary: row-subset of the trunk
    /// lm_head plus the token id of each row (draft steps score only
    /// these rows, cutting the draft lm_head stream ~5x).
    draft_head: Option<(crate::qwen4::Matrix, Vec<u32>)>,
    block: usize,
}

impl<'a, C: crate::cache::CachePolicy, D: crate::device::Device> MtpDraft<'a, C, D> {
    pub fn from_gguf(
        set: &GgufSet,
        cfg: &Qwen4Config,
        block: usize,
        experts: Qwen4ExpertStream<'a, C, D>,
    ) -> Result<Self, String> {
        let p = |n: &str| format!("blk.{block}.{n}");
        let get = |name: &str| -> Result<&TensorInfo, String> {
            set.tensor(name).ok_or_else(|| format!("missing tensor {name}"))
        };
        let head_down = load_matrix_transposed(set, get(&p("nextn.hc_head_down.weight"))?)?;
        let head_mixer = HcMixer {
            norm: load_vector(set, &p("nextn.hc_head_norm.weight"))?,
            down: head_down.clone(),
            up: load_matrix_transposed(set, get(&p("nextn.hc_head_up.weight"))?)?,
            inject: crate::qwen4::Matrix::new(
                cfg.hc_streams,
                head_down.cols,
                vec![0.0; cfg.hc_streams * head_down.cols],
            )?,
        };
        Ok(Self {
            eh_proj: load_matrix_transposed(set, get(&p("nextn.eh_proj.weight"))?)?,
            enorm: load_vector(set, &p("nextn.enorm.weight"))?,
            hnorm: load_vector(set, &p("nextn.hnorm.weight"))?,
            head_mixer,
            attn_hc: hc_mixer(set, block, "attn", cfg.hc_streams)?,
            ffn_hc: hc_mixer(set, block, "ffn", cfg.hc_streams)?,
            attn: FullAttention::from_gguf(set, block, cfg)?,
            moe: MoeGate::from_gguf(set, block, cfg)?,
            experts,
            kv: KvState::new(),
            draft_head: None,
            block,
        })
    }

    /// Restrict draft scoring to `ids` rows of the trunk lm_head
    /// (gathered once here). Draft argmax maps back through `ids`.
    pub fn attach_draft_vocab(&mut self, head: &crate::qwen4::Matrix, ids: &[u32]) -> Result<(), String> {
        let rows: Vec<usize> = ids.iter().map(|&i| i as usize).collect();
        self.draft_head = Some((head.gather_rows(&rows)?, ids.to_vec()));
        Ok(())
    }

    /// Override how many routed experts the draft block activates
    /// (mirrors the trunk `--top-k-experts` knob).
    pub fn set_top_k(&mut self, top_k: usize) {
        self.moe.top_k = top_k;
    }

    /// Start a fresh speculation round (draft attention context resets).
    pub fn reset_kv(&mut self) {
        self.kv = KvState::new();
    }

    /// Truncate the draft KV cache to `tokens` entries (rollback of
    /// rejected draft tokens; committed entries are kept).
    pub fn truncate_kv(&mut self, tokens: usize) {
        let per_token_kv = self.attn.kv_heads * self.attn.dim;
        let per_token_indexer = self.attn.indexer.k_proj.cols;
        self.kv.truncate(self.block, tokens, per_token_kv, per_token_indexer);
    }

    /// Number of tokens currently in the draft KV cache.
    pub fn kv_len(&self) -> usize {
        self.kv.len(self.block)
    }

    /// One draft step: from the embedding of `token_id` (at absolute
    /// `position`) and the trunk wide residual `h_wide` (`[hc * hidden]`
    /// after the previous token), predict the next token and produce the
    /// MTP block's own wide residual for the following draft step.
    pub fn draft_step(
        &mut self,
        model: &Qwen4Model,
        token_id: u32,
        h_wide: &[f32],
        position: usize,
    ) -> Result<(u32, Vec<f32>), String> {
        self.draft_step_inner(model, token_id, h_wide, position, true)
    }

    /// Like `draft_step` but skips the head mixer + lm_head (KV seeding
    /// only needs the attention append).
    pub fn draft_step_seed(
        &mut self,
        model: &Qwen4Model,
        token_id: u32,
        h_wide: &[f32],
        position: usize,
    ) -> Result<(), String> {
        self.draft_step_inner(model, token_id, h_wide, position, false)?;
        Ok(())
    }

    fn draft_step_inner(
        &mut self,
        model: &Qwen4Model,
        token_id: u32,
        h_wide: &[f32],
        position: usize,
        compute_logits: bool,
    ) -> Result<(u32, Vec<f32>), String> {
        let cfg = &model.cfg;
        let (hidden, hc, eps) = (cfg.hidden, cfg.hc_streams, cfg.rms_eps);
        let emb = model.embed.row_vec(token_id as usize)?;
        let e_norm = crate::qwen4::rms_norm_folded(&emb, &self.enorm, eps, None);
        let h_norm = crate::qwen4::rms_norm_folded(h_wide, &self.hnorm, eps, None);
        // eh_proj per HC stream over [enorm(e) ; hnorm(h)_s].
        let mut res = vec![0.0f32; hc * hidden];
        let mut eh_in = vec![0.0f32; 2 * hidden];
        eh_in[..hidden].copy_from_slice(&e_norm);
        for s in 0..hc {
            eh_in[hidden..].copy_from_slice(&h_norm[s * hidden..(s + 1) * hidden]);
            let out_s = self.eh_proj.matmul(&eh_in, 1)?;
            res[s * hidden..(s + 1) * hidden].copy_from_slice(&out_s);
        }
        let (mixed, inject) = self.attn_hc.mix(&res, 1, hidden, hc, eps)?;
        let attn_out = self.attn.forward(&mixed, 1, position, &mut self.kv, self.block)?;
        HcMixer::combine(&mut res, &attn_out, &inject, hidden, hc, 1);

        let (mixed, inject) = self.ffn_hc.mix(&res, 1, hidden, hc, eps)?;
        let (chosen, weights) = self.moe.route(&mixed, 1)?;
        let mut ffn_out = self.experts.evaluate(0, &mixed, 1, &chosen, &weights, cfg.experts_per_token)?;
        let shared = self.moe.shared(&mixed, 1)?;
        for (a, b) in ffn_out.iter_mut().zip(shared) {
            *a += b;
        }
        HcMixer::combine(&mut res, &ffn_out, &inject, hidden, hc, 1);

        let flat = res.clone();
        if !compute_logits {
            return Ok((0, flat));
        }
        let (mixed, _) = self.head_mixer.mix(&res, 1, hidden, hc, eps)?;
        let token = match &self.draft_head {
            Some((sub_head, ids)) => {
                let sub = sub_head.matmul(&mixed, 1)?;
                ids[argmax_last(&sub)]
            }
            None => {
                let logits = model.head.matmul(&mixed, 1)?;
                argmax_last(&logits) as u32
            }
        };
        Ok((token, flat))
    }
}

/// Argmax with the sampler's tie-breaking (last maximum wins), so drafted
/// and verified greedy tokens agree with plain greedy decoding.
pub fn argmax_last(values: &[f32]) -> usize {
    values
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(index, _)| index)
        .unwrap_or(0)
}

// ---------------------------------------------------------------------------
// GPU-resident decode forward (macOS/Metal)
// ---------------------------------------------------------------------------

/// Decode state for [`Qwen4Model::forward_resident`]: SSM/conv/PLE state
/// stays on the CPU (hybrid stage), attention KV lives in device arrays,
/// indexer raw keys stay on the CPU for mask computation.
#[cfg(target_os = "macos")]
pub struct ResidentState {
    pub ssm: Vec<Option<crate::qwen4::ResidentSsm>>,
    pub kv: Vec<crate::qwen4_attn::ResidentKv>,
    pub ple_conv: Vec<f32>,
    pub ple_ids: Vec<f32>,
}

#[cfg(target_os = "macos")]
impl ResidentState {
    pub fn new(model: &Qwen4Model, device: &mmh3_metal::Device) -> Result<Self, String> {
        let ple_channels = model.cfg.hc_streams * model.cfg.hidden;
        let ple_state_len =
            model.cfg.ple_conv_kernel.saturating_sub(1) * model.cfg.ple_ngram_size;
        let mut ssm = Vec::with_capacity(model.cfg.layers);
        for layer in &model.layers {
            ssm.push(match &layer.ssm {
                Some(ssm_layer) => Some(crate::qwen4::ResidentSsm::new(device, ssm_layer)?),
                None => None,
            });
        }
        Ok(Self {
            ssm,
            kv: (0..model.cfg.layers).map(|_| crate::qwen4_attn::ResidentKv::new()).collect(),
            ple_conv: vec![0.0f32; ple_channels * ple_state_len],
            ple_ids: vec![model.cfg.ple_eos_token as f32; model.cfg.ple_ngram_size.saturating_sub(1)],
        })
    }

    /// Transfer state out of a CPU prefill (SSM/conv clones, KV upload,
    /// indexer raw clone, PLE state clone).
    pub fn from_cpu(
        model: &Qwen4Model,
        device: &mmh3_metal::Device,
        ssm_states: &[SsmState],
        ssm_conv_states: &[Vec<f32>],
        kv: &crate::qwen4_attn::KvState,
        ple_conv: &[f32],
        ple_ids: &[f32],
    ) -> Result<Self, String> {
        let mut resident_kv = Vec::with_capacity(model.cfg.layers);
        for il in 0..model.cfg.layers {
            let (keys, values) = kv.get(il);
            resident_kv.push(crate::qwen4_attn::ResidentKv::from_cpu(
                device,
                model.cfg.key_value_heads,
                model.cfg.head_dim,
                keys,
                values,
                kv.indexer_keys(il).unwrap_or(&[]).to_vec(),
                kv.len(il),
            )?);
        }
        let mut ssm = Vec::with_capacity(model.cfg.layers);
        for (il, layer) in model.layers.iter().enumerate() {
            ssm.push(match &layer.ssm {
                Some(ssm_layer) => Some(crate::qwen4::ResidentSsm::from_cpu(
                    device,
                    ssm_layer,
                    &ssm_states[il],
                    &ssm_conv_states[il],
                )?),
                None => None,
            });
        }
        Ok(Self {
            ssm,
            kv: resident_kv,
            ple_conv: ple_conv.to_vec(),
            ple_ids: ple_ids.to_vec(),
        })
    }
}

#[cfg(target_os = "macos")]
impl Qwen4Model {
    /// Single-token GPU-resident forward. Requires GPU-stored matrices
    /// (`to_gpu`) and a Metal expert device. Device-resident: HC mixes,
    /// projections, SSM (conv + delta rule), attention/KV, routed+shared
    /// experts, head. Host roundtrips remain per layer: router logits
    /// (top-k selection on CPU) and PLE (CPU island, only layer 1), plus a
    /// residual download every second layer for lookahead prediction.
    pub fn forward_resident<C: crate::cache::CachePolicy>(
        &self,
        device: &mmh3_metal::Device,
        experts: &mut Qwen4ExpertStream<'_, C, crate::device_factory::ExpertDevice>,
        state: &mut ResidentState,
        token: u32,
        position: usize,
    ) -> Result<Vec<f32>, String> {
        use crate::device::Device as _;
        use crate::device_factory::ExpertDevice;
        use mmh3_metal::ops::Array;
        let err = |e: mmh3_metal::Error| e.to_string();
        let (hidden, hc, eps) = (self.cfg.hidden, self.cfg.hc_streams, self.cfg.rms_eps);
        let dim = hidden * hc;
        let top_k = self.cfg.experts_per_token;

        // Embedding broadcast over HC streams.
        let emb = self.embed.row_vec(token as usize)?;
        let streams: Vec<Array> = (0..hc)
            .map(|_| Array::from_f32(device, 1, hidden, &emb))
            .collect::<Result<_, _>>()
            .map_err(err)?;
        let mut residual = Array::concat(&streams, false)
            .map_err(err)?
            .reshape(1, dim)
            .map_err(err)?;

        for (il, layer) in self.layers.iter().enumerate() {
            if let Some(ple) = &layer.ple {
                let res_cpu = residual.to_f32().map_err(err)?;
                let injected = ple.forward(&res_cpu, 1, &[token], &mut state.ple_conv, &mut state.ple_ids)?;
                let inj_arr = Array::from_f32(device, 1, dim, &injected).map_err(err)?;
                residual = residual.add(&inj_arr).map_err(err)?;
            }
            let (mixed, inject) = layer.attn_hc.mix_gpu(&residual, 1, hidden, hc, eps)?;
            let attn_out = if let Some(ssm) = &layer.ssm {
                let rs = state.ssm[il].as_mut().expect("resident SSM state");
                ssm.forward_gpu(&mixed, rs)?
            } else {
                layer.attn.as_ref().expect("attn layer").forward_gpu(&mixed, position, &mut state.kv[il])?
            };
            HcMixer::combine_gpu(&residual, &attn_out, &inject, hc)?;
            if std::env::var_os("MMH3_RESIDENT_DEBUG").is_some() {
                let r = residual.to_f32().map_err(err)?;
                eprintln!("[resident] L{il} after-attn first4={:?} sum={:.6}", &r[..4.min(r.len())], r.iter().sum::<f32>());
            }

            let (mixed, inject2) = layer.ffn_hc.mix_gpu(&residual, 1, hidden, hc, eps)?;
            let moe = &layer.moe;
            let router_logits = moe.router.matmul_array(&mixed)?.to_f32().map_err(err)?;
            let (chosen, weights) = moe.route_from_logits(&router_logits, 1)?;
            if std::env::var_os("MMH3_RESIDENT_DEBUG").is_some() {
                eprintln!("[resident] layer {il} chosen={chosen:?} weights={weights:?} top_logits={:?}",
                    &router_logits[..router_logits.len().min(8)]);
            }
            let routing = crate::model::Routing::new(chosen.clone(), weights.clone())?;
            experts.stream.enter(il, &routing)?;
            // Resolve slots + mirror verification.
            let mut jobs: Vec<(usize, f32)> = Vec::with_capacity(top_k);
            for (pick, &expert) in chosen.iter().enumerate() {
                let dev_slot = experts.stream.slot_of(crate::expert::ExpertId::new(il, expert))
                    .ok_or_else(|| format!("expert {expert} has no slot after enter"))?;
                if let Some(staged) = experts.stream.device().weights(dev_slot) {
                    if staged.id != crate::expert::ExpertId::new(il, expert) {
                        return Err(format!(
                            "slot {dev_slot} holds {} but expert {expert} was requested",
                            staged.id
                        ));
                    }
                }
                jobs.push((dev_slot, weights[pick]));
            }
            // Routed accumulation on the expert stream's device context.
            // When dense weights and experts share one Metal context (the
            // normal --resident setup), `mixed` is passed straight through
            // with no host roundtrip. A cross-context setup still works by
            // staging the activations through the host.
            let same_context = experts.stream.device().metal_device()
                .is_some_and(|d| d.context_id() == device.context_id());
            // Host copy of `mixed` is only needed for a cross-context expert
            // input or the CPU evaluate fallback; the shared-expert gate dot
            // runs on-device (`sigmoid_dot_scale_apply`), so the common
            // same-context path pays no download here.
            let mut mixed_cpu: Option<Vec<f32>> = None;
            let routed: Array = {
                let mut acc: Option<Array> = None;
                let md = match experts.stream.device_mut() {
                    ExpertDevice::Metal(md) => Some(md),
                    _ => None,
                };
                if let Some(md) = md {
                    let exp_dev = md.device_clone();
                    let xa_exp = if same_context {
                        None
                    } else {
                        let cpu = mixed.to_f32().map_err(err)?;
                        let uploaded = Array::from_f32(&exp_dev, 1, hidden, &cpu).map_err(err)?;
                        mixed_cpu = Some(cpu);
                        Some(uploaded)
                    };
                    let mut a = Array::zeros(&exp_dev, 1, hidden).map_err(err)?;
                    let mut ok = true;
                    for &(slot, w) in &jobs {
                        match md.expert_array(slot, xa_exp.as_ref().unwrap_or(&mixed), hidden, self.cfg.expert_intermediate).map_err(|e| e.to_string())? {
                            Some(y) => {
                                let scale = Array::from_f32(&exp_dev, 1, hidden, &vec![w; hidden]).map_err(err)?;
                                a = a.add_scaled(&y, &scale).map_err(err)?;
                            }
                            None => {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if ok {
                        acc = Some(a);
                    }
                }
                match acc {
                    Some(a) if same_context => a,
                    Some(a) => {
                        let v = a.to_f32().map_err(err)?;
                        Array::from_f32(device, 1, hidden, &v).map_err(err)?
                    }
                    None => {
                        let cpu = match mixed_cpu.take() {
                            Some(cpu) => cpu,
                            None => mixed.to_f32().map_err(err)?,
                        };
                        let v = experts.evaluate(il, &cpu, 1, &chosen, &weights, top_k)?;
                        Array::from_f32(device, 1, hidden, &v).map_err(err)?
                    }
                }
            };
            // Shared expert fully on-device: gate scalar via the fused
            // dot-scale kernel (no host download of `mixed`).
            let g = moe.gate_shexp.matmul_array(&mixed)?;
            let u = moe.up_shexp.matmul_array(&mixed)?;
            let act = Array::concat(&[g, u], true).and_then(|gu| gu.swiglu()).map_err(err)?;
            let shared_down = moe.down_shexp.matmul_array(&act)?;
            let gate_arr = Array::from_f32(device, 1, hidden, &moe.shared_gate).map_err(err)?;
            let shared_out = mixed.sigmoid_dot_scale_apply(&gate_arr, &shared_down).map_err(err)?;
            let ffn_out = routed.add(&shared_out).map_err(err)?;
            HcMixer::combine_gpu(&residual, &ffn_out, &inject2, hc)?;
            // Same lookahead as the CPU path: predict the next layers' routed
            // experts from the post-combine residual so the stream prefetches
            // them while this layer's compute continues. Inlined here (rather
            // than a callback) to avoid borrowing `experts` twice.
            // Lookahead from the post-combine residual (same as the CPU
            // path). Download it every second layer: prediction is a hint,
            // and halving the GPU->host sync keeps the resident path cheap.
            let r = if il % 2 == 0 { Some(residual.to_f32().map_err(err)?) } else { None };
            if let Some(r) = &r {
                for ahead in 1..=crate::qwen4_model::LOOKAHEAD_DEPTH.load(std::sync::atomic::Ordering::Relaxed) {
                    let Some(next) = self.layers.get(il + ahead) else { break };
                    let Ok((approx, _)) = next.ffn_hc.mix(r, 1, hidden, hc, eps) else { continue };
                    let wanted = experts.stream.predict(il + ahead, &approx[..hidden], top_k);
                    if !wanted.is_empty() {
                        let _ = experts.stream.prefetch(&wanted);
                    }
                }
            }
        }

        // Final HC head mix + lm_head; single logits readback.
        let head_mixer = HcMixer {
            norm: self.head_norm.clone(),
            down: self.head_down.clone(),
            up: self.head_up.clone(),
            inject: crate::qwen4::Matrix::new(hc, self.head_down.cols, vec![0.0; hc * self.head_down.cols])?
                .to_gpu(device)?,
        };
        let (mixed, _) = head_mixer.mix_gpu(&residual, 1, hidden, hc, eps)?;
        if std::env::var_os("MMH3_RESIDENT_DEBUG").is_some() {
            let m = mixed.to_f32().map_err(err)?;
            eprintln!("[resident] head-mixed first4={:?} sum={:.6}", &m[..4.min(m.len())], m.iter().sum::<f32>());
        }
        let logits = self.head.matmul_array(&mixed)?;
        logits.to_f32().map_err(err)
    }
}
