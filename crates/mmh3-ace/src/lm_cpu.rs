//! CPU reference forward for the dense Qwen3.5-2B LM with the looped
//! boundary (depth = core visits). Correctness-first scalar code:
//! one token at a time, per-(layer, visit) caches. The math follows
//! HF Qwen3.5 semantics as implemented by mmh3-moe's GatedDeltaNet
//! (see `ace-music/P1_LOOP_SPEC.md`).

use crate::config::{LmTextConfig, LoopConfig};
use crate::cpu_ops::{
    apply_rope_partial, matvec, rms_norm, rms_norm_direct, sigmoid, silu, softmax_in_place,
};
use crate::lm::{
    canonical_first, logical_layout, InjectionWeights, InitialStateTable, LoopBoundary,
};
use crate::lm_weights::LmWeights;
use std::collections::HashMap;
use std::path::Path;

const EPS: f32 = 1e-6;

fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}

#[derive(Clone, Debug)]
pub struct LinearAttnState {
    /// [value_heads][key_dim][value_dim], row-major.
    pub s: Vec<f32>,
    /// Depthwise-conv history (pre-activation), [channels][kernel-1].
    pub conv: Vec<f32>,
    pub value_heads: usize,
    pub key_dim: usize,
    pub value_dim: usize,
    pub channels: usize,
    pub kernel: usize,
}

impl LinearAttnState {
    pub fn zero(value_heads: usize, key_dim: usize, value_dim: usize, channels: usize, kernel: usize) -> Self {
        Self {
            s: vec![0.0; value_heads * key_dim * value_dim],
            conv: vec![0.0; channels * (kernel - 1)],
            value_heads,
            key_dim,
            value_dim,
            channels,
            kernel,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct KvCache {
    /// [tokens][kv_heads][head_dim], post-norm+RoPE keys.
    pub k: Vec<f32>,
    /// [tokens][kv_heads][head_dim], raw values.
    pub v: Vec<f32>,
    pub len: usize,
}

#[derive(Clone, Debug)]
pub enum LayerCache {
    Linear(LinearAttnState),
    Full(KvCache),
}

pub struct LmCpu {
    weights: LmWeights,
    cfg: LmTextConfig,
    layout: Vec<usize>,
    caches: HashMap<usize, LayerCache>,
    tap_layers: Vec<usize>,
    pub last_taps: Vec<Vec<f32>>,
    /// Stream output after every logical layer of the last forward
    /// (golden-comparison diagnostics).
    pub layer_outputs: Vec<Vec<f32>>,
    /// Intermediate stages of the first physical linear layer
    /// ([normed input, mixed, gated, attn_out, mlp_out]) for bisecting
    /// divergences; filled once.
    pub debug_stages: Vec<Vec<f32>>,
    debug_done: bool,
}

impl LmCpu {
    pub fn open(
        lm_weights_path: &Path,
        cfg: LmTextConfig,
        loop_cfg: &LoopConfig,
        depth: usize,
    ) -> Result<Self, String> {
        Self::open_with_prefix(lm_weights_path, cfg, loop_cfg, depth, "")
    }

    /// Like [`LmCpu::open`] but applies a tensor-name prefix, e.g.
    /// `"thinker."` for the EdgeIn-Omni checkpoint.
    pub fn open_with_prefix(
        lm_weights_path: &Path,
        cfg: LmTextConfig,
        loop_cfg: &LoopConfig,
        depth: usize,
        prefix: &str,
    ) -> Result<Self, String> {
        let weights = LmWeights::open_with_prefix(lm_weights_path, prefix)?;
        let layout = logical_layout(loop_cfg, depth);
        Ok(Self {
            weights,
            cfg,
            layout,
            caches: HashMap::new(),
            tap_layers: Vec::new(),
            last_taps: Vec::new(),
            layer_outputs: Vec::new(),
            debug_stages: Vec::new(),
            debug_done: false,
        })
    }

    pub fn set_taps(&mut self, layers: Vec<usize>) {
        self.tap_layers = layers;
    }

    pub fn layout(&self) -> &[usize] {
        &self.layout
    }

    fn w(&self, name: &str) -> Result<Vec<f32>, String> {
        self.weights.f32_tensor(name)
    }

    fn mlp(&self, physical: usize, normed: &[f32]) -> Result<Vec<f32>, String> {
        let p = LmWeights::layer_prefix(physical);
        let gate = matvec(&self.w(&format!("{p}mlp.gate_proj.weight"))?, normed);
        let up = matvec(&self.w(&format!("{p}mlp.up_proj.weight"))?, normed);
        let act: Vec<f32> = gate.iter().zip(&up).map(|(g, u)| silu(*g) * u).collect();
        Ok(matvec(&self.w(&format!("{p}mlp.down_proj.weight"))?, &act))
    }

    fn finish_block(&self, physical: usize, stream: &mut Vec<f32>, attn_out: &[f32]) -> Result<(), String> {
        for (a, b) in stream.iter_mut().zip(attn_out) {
            *a += b;
        }
        let p = LmWeights::layer_prefix(physical);
        let post = self.w(&format!("{p}post_attention_layernorm.weight"))?;
        let normed = rms_norm(stream, &post, EPS);
        let mlp_out = self.mlp(physical, &normed)?;
        for (a, b) in stream.iter_mut().zip(&mlp_out) {
            *a += b;
        }
        Ok(())
    }

    fn linear_layer(
        &mut self,
        physical: usize,
        input: &[f32],
        state: &mut LinearAttnState,
    ) -> Result<Vec<f32>, String> {
        let p = LmWeights::layer_prefix(physical);
        let in_ln = self.w(&format!("{p}input_layernorm.weight"))?;
        let x = rms_norm(input, &in_ln, EPS);
        let hidden = self.cfg.hidden_size;
        let vh = state.value_heads;
        let kd = state.key_dim;
        let vd = state.value_dim;
        let qkv_w = self.w(&format!("{p}linear_attn.in_proj_qkv.weight"))?;
        let qkv = matvec(&qkv_w, &x);
        let z = matvec(&self.w(&format!("{p}linear_attn.in_proj_z.weight"))?, &x);
        let a = matvec(&self.w(&format!("{p}linear_attn.in_proj_a.weight"))?, &x);
        let b = matvec(&self.w(&format!("{p}linear_attn.in_proj_b.weight"))?, &x);
        let conv_w = self.w(&format!("{p}linear_attn.conv1d.weight"))?; // [channels,1,kernel]
        let norm_w = self.w(&format!("{p}linear_attn.norm.weight"))?;
        let a_log = self.w(&format!("{p}linear_attn.A_log"))?;
        let dt_bias = self.w(&format!("{p}linear_attn.dt_bias"))?;
        let kernel = state.kernel;
        let channels = state.channels;
        debug_assert_eq!(qkv.len(), channels);

        // Depthwise causal conv (last `kernel` inputs, most-recent-last), SiLU.
        let mut mixed = vec![0.0f32; channels];
        for c in 0..channels {
            let hist = &state.conv[c * (kernel - 1)..(c + 1) * (kernel - 1)];
            let wrow = &conv_w[c * kernel..(c + 1) * kernel];
            let mut acc = wrow[kernel - 1] * qkv[c];
            for k in 0..kernel - 1 {
                acc += wrow[k] * hist[k];
            }
            mixed[c] = silu(acc);
            // Shift pre-activation history (store qkv[c], not mixed).
            let h = &mut state.conv[c * (kernel - 1)..(c + 1) * (kernel - 1)];
            for k in 0..kernel - 2 {
                h[k] = h[k + 1];
            }
            h[kernel - 2] = qkv[c];
        }

        let scale = 1.0 / (kd as f32).sqrt();
        let mut gated = vec![0.0f32; vh * vd];
        for head in 0..vh {
            let q_raw = &mixed[head * kd..(head + 1) * kd];
            let k_raw = &mixed[vh * kd + head * kd..vh * kd + (head + 1) * kd];
            let v_raw = &mixed[2 * vh * kd + head * vd..2 * vh * kd + (head + 1) * vd];
            let l2 = |v: &[f32]| -> Vec<f32> {
                let inv = 1.0 / (v.iter().map(|x| x * x).sum::<f32>() + EPS).sqrt();
                v.iter().map(|x| x * inv).collect()
            };
            let q_hat = l2(q_raw);
            let k_hat = l2(k_raw);
            let beta = sigmoid(b[head]);
            let g = -a_log[head].exp() * softplus(a[head] + dt_bias[head]);
            let decay = g.exp();
            let s_base = head * kd * vd;
            for j in 0..kd {
                for i in 0..vd {
                    state.s[s_base + j * vd + i] *= decay;
                }
            }
            let mut kv_vec = vec![0.0f32; vd];
            for i in 0..vd {
                let mut acc = 0.0f32;
                for j in 0..kd {
                    acc += state.s[s_base + j * vd + i] * k_hat[j];
                }
                kv_vec[i] = acc;
            }
            let delta: Vec<f32> = v_raw
                .iter()
                .zip(&kv_vec)
                .map(|(v, kv)| (v - kv) * beta)
                .collect();
            for j in 0..kd {
                for i in 0..vd {
                    state.s[s_base + j * vd + i] += k_hat[j] * delta[i];
                }
            }
            let mut o = vec![0.0f32; vd];
            for i in 0..vd {
                let mut acc = 0.0f32;
                for j in 0..kd {
                    acc += state.s[s_base + j * vd + i] * (q_hat[j] * scale);
                }
                o[i] = acc;
            }
            // Qwen3_5RMSNormGated: direct weight (no +1), SiLU gate.
            let normed = rms_norm_direct(&o, &norm_w, EPS);
            for i in 0..vd {
                gated[head * vd + i] = normed[i] * silu(z[head * vd + i]);
            }
        }
        let _ = hidden;
        let out_w = self.w(&format!("{p}linear_attn.out_proj.weight"))?;
        let attn_out = matvec(&out_w, &gated);
        let mut stream = input.to_vec();
        self.finish_block(physical, &mut stream, &attn_out)?;
        if physical == 0 && !self.debug_done {
            let mlp_out: Vec<f32> = stream
                .iter()
                .zip(input)
                .zip(&attn_out)
                .map(|((s, i), a)| s - i - a)
                .collect();
            self.debug_stages = vec![x, mixed, gated, attn_out, mlp_out];
            self.debug_done = true;
        }
        Ok(stream)
    }

    fn full_layer(
        &self,
        physical: usize,
        input: &[f32],
        cache: &mut KvCache,
        position: usize,
    ) -> Result<Vec<f32>, String> {
        let p = LmWeights::layer_prefix(physical);
        let in_ln = self.w(&format!("{p}input_layernorm.weight"))?;
        let x = rms_norm(input, &in_ln, EPS);
        let heads = self.cfg.num_attention_heads;
        let kv_heads = self.cfg.num_key_value_heads;
        let dim = self.cfg.head_dim;
        let rot_dim = dim / 4; // partial_rotary_factor = 0.25
        let theta = 1e7f32;
        let q_raw = matvec(&self.w(&format!("{p}self_attn.q_proj.weight"))?, &x);
        let k_raw = matvec(&self.w(&format!("{p}self_attn.k_proj.weight"))?, &x);
        let v_raw = matvec(&self.w(&format!("{p}self_attn.v_proj.weight"))?, &x);
        let q_norm_w = self.w(&format!("{p}self_attn.q_norm.weight"))?;
        let k_norm_w = self.w(&format!("{p}self_attn.k_norm.weight"))?;

        // Per-head gate split: [heads, 2*dim] -> (q_part, gate).
        let mut q_heads: Vec<Vec<f32>> = Vec::with_capacity(heads);
        let mut gates: Vec<Vec<f32>> = Vec::with_capacity(heads);
        for h in 0..heads {
            let block = &q_raw[h * 2 * dim..(h + 1) * 2 * dim];
            let mut q_part = block[..dim].to_vec();
            gates.push(block[dim..].to_vec());
            q_part = rms_norm(&q_part, &q_norm_w, EPS);
            apply_rope_partial(&mut q_part, position, rot_dim, theta);
            q_heads.push(q_part);
        }
        let mut k_heads: Vec<Vec<f32>> = Vec::with_capacity(kv_heads);
        for h in 0..kv_heads {
            let mut k_part = k_raw[h * dim..(h + 1) * dim].to_vec();
            k_part = rms_norm(&k_part, &k_norm_w, EPS);
            apply_rope_partial(&mut k_part, position, rot_dim, theta);
            k_heads.push(k_part);
        }
        cache.k.extend(k_heads.iter().flatten());
        cache.v.extend_from_slice(&v_raw);
        cache.len += 1;

        let scale = 1.0 / (dim as f32).sqrt();
        let group = heads / kv_heads;
        let mut attn_concat = vec![0.0f32; heads * dim];
        let mut scores = vec![0.0f32; cache.len];
        for h in 0..heads {
            let kv_h = h / group;
            for t in 0..cache.len {
                let k_t = &cache.k[(t * kv_heads + kv_h) * dim..(t * kv_heads + kv_h + 1) * dim];
                scores[t] = q_heads[h].iter().zip(k_t).map(|(a, b)| a * b).sum::<f32>() * scale;
            }
            softmax_in_place(&mut scores);
            for t in 0..cache.len {
                let v_t = &cache.v[(t * kv_heads + kv_h) * dim..(t * kv_heads + kv_h + 1) * dim];
                for i in 0..dim {
                    attn_concat[h * dim + i] += scores[t] * v_t[i];
                }
            }
        }
        for h in 0..heads {
            for i in 0..dim {
                attn_concat[h * dim + i] *= sigmoid(gates[h][i]);
            }
        }
        let attn_out = matvec(&self.w(&format!("{p}self_attn.o_proj.weight"))?, &attn_concat);
        let mut stream = input.to_vec();
        self.finish_block(physical, &mut stream, &attn_out)?;
        Ok(stream)
    }

    /// One logical layer step (public for CPU-reference tests).
    pub fn layer_step(
        &mut self,
        logical_index: usize,
        physical: usize,
        input: &[f32],
        position: usize,
    ) -> Result<Vec<f32>, String> {
        let kind = self.cfg.layer_types[physical].clone();
        let mut entry = self.caches.remove(&logical_index).unwrap_or_else(|| {
            if kind == "linear_attention" {
                LayerCache::Linear(LinearAttnState::zero(
                    self.cfg.linear_num_value_heads,
                    self.cfg.linear_key_head_dim,
                    self.cfg.linear_value_head_dim,
                    self.cfg.linear_num_key_heads * self.cfg.linear_key_head_dim * 3,
                    self.cfg.linear_conv_kernel_dim,
                ))
            } else {
                LayerCache::Full(KvCache::default())
            }
        });
        let result = match (&kind, &mut entry) {
            (k, LayerCache::Linear(state)) if k == "linear_attention" => {
                self.linear_layer(physical, input, state)
            }
            (k, LayerCache::Full(cache)) if k == "full_attention" => {
                self.full_layer(physical, input, cache, position)
            }
            (k, _) => Err(format!("cache kind mismatch for layer type {k}")),
        };
        self.caches.insert(logical_index, entry);
        result
    }

    /// Runs one token through the looped stack; returns the final-normed
    /// hidden state. `boundary` carries the per-token write between
    /// core visits; `table` supplies the first visit's initial state.
    pub fn forward_hidden(
        &mut self,
        position: usize,
        token: u64,
        boundary: &mut LoopBoundary,
        table: &InitialStateTable,
    ) -> Result<Vec<f32>, String> {
        let layout = self.layout.clone();
        let firsts = canonical_first(&layout, self.cfg.num_layers);
        let prelude = 8usize;
        let core = 8usize;
        let mut stream = self.weights.embed_row(token, self.cfg.hidden_size)?;
        self.last_taps.clear();
        self.layer_outputs.clear();
        self.layer_outputs.push(stream.clone());
        for (logical_index, &physical) in layout.iter().enumerate() {
            if physical == prelude && logical_index >= prelude && (logical_index - prelude) % core == 0 {
                let visit = (logical_index - prelude) / core;
                if visit == 0 {
                    let initial = table.row(position);
                    stream = boundary.first_visit(&stream, &initial);
                } else if let Some(input) = boundary.later_visit(&stream) {
                    stream = input;
                } else {
                    return Err("loop boundary: later visit without first visit".into());
                }
            }
            let _ = firsts;
            stream = self.layer_step(logical_index, physical, &stream, position)?;
            self.layer_outputs.push(stream.clone());
            if self.tap_layers.contains(&logical_index) {
                self.last_taps.push(stream.clone());
            }
        }
        boundary.reset_token();
        let norm_w = self.w(LmWeights::FINAL_NORM)?;
        Ok(rms_norm(&stream, &norm_w, EPS))
    }

    /// Logits over the full tied vocabulary for one position.
    pub fn logits_for(&self, hidden: &[f32]) -> Result<Vec<f32>, String> {
        let width = self.cfg.hidden_size;
        let mut logits = Vec::with_capacity(self.cfg.vocab_size);
        for token in 0..self.cfg.vocab_size as u64 {
            let row = self.weights.embed_row(token, width)?;
            logits.push(row.iter().zip(hidden).map(|(a, b)| a * b).sum());
        }
        Ok(logits)
    }
}

pub fn load_injection(path: &Path) -> Result<InjectionWeights, String> {
    InjectionWeights::load(path)
}
