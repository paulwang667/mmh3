//! Metal resident linear-attention layer for the ACE LM (macOS).
//!
//! Composes mmh3-metal's existing ops (`linear`, `conv1d_step`,
//! `expand_qkv`, `delta_step`, `norm`, SiLU unary) — no new kernels.
//! Two weight conventions are kept apart:
//! - input/post RMSNorms: checkpoint stores offset gains, uploaded
//!   pre-folded as `1 + w` (Metal `norm` multiplies the raw weight);
//! - gated output norm (`linear_attn.norm`): direct stored weight.
//! The output gate is SiLU (Qwen3.5), unlike mmh3-moe's sigmoid.

#![cfg(target_os = "macos")]

use crate::config::LmTextConfig;
use crate::lm_weights::LmWeights;
use crate::generate::{pick, Rng, Sampling, STOP_IDS};
use crate::lm::Stage;
use crate::quant::{Q8_0_BLOCK, Q8_0_BYTES, encode_q8_0};
use mmh3_metal::ops::Array;
use mmh3_metal::Buffer;
use mmh3_metal::{Device, Region};
use std::{collections::HashMap, sync::Arc};

type MR<T> = Result<T, String>;

fn err<T>(r: mmh3_metal::Result<T>) -> MR<T> {
    r.map_err(|e| e.to_string())
}

/// A resident linear weight: FP32 Array or Q8_0 quantized bytes.
/// The Q8_0 kernel shares weights across prompt rows.
pub enum LinAlg {
    F32(Array),
    Q8 { buf: Buffer, rows: usize, cols: usize },
}

/// Public linear dispatch for sibling Metal modules (drafter head).
pub fn lin_pub(x: &Array, w: &LinAlg) -> MR<Array> {
    lin(x, w)
}

fn lin(x: &Array, w: &LinAlg) -> MR<Array> {
    match w {
        LinAlg::F32(a) => err(x.linear(a)),
        LinAlg::Q8 { buf, rows, cols } => err(x.linear_q8_0_simd(buf, *rows, *cols)),
    }
}

// Scoped to one checkpoint load. Each queue owns its own Metal buffer
// over the same immutable pages. No state or scratch buffers are shared.
#[derive(Default)]
struct SharedPrefix {
    depth: usize,
    pages: HashMap<String, Arc<Region>>,
}

fn up_quant(
    shared: Option<&mut SharedPrefix>,
    weights: &LmWeights,
    device: &Device,
    name: &str,
    rows: usize,
    cols: usize,
) -> MR<LinAlg> {
    if let Some(region) = shared.as_ref().and_then(|s| s.pages.get(name)) {
        let buf = err(device.wrap(region, 0, rows * (cols / Q8_0_BLOCK) * Q8_0_BYTES))?;
        return Ok(LinAlg::Q8 { buf, rows, cols });
    }
    let data = weights.f32_tensor(name)?;
    if data.len() != rows * cols {
        return Err(format!("{name}: {} elements, expected {rows}x{cols}", data.len()));
    }
    let bytes = encode_q8_0(&data, rows, cols);
    let buf = if let Some(prefix) = shared {
        let mut region = err(Region::new(bytes.len()))?;
        Region::bytes_mut(&mut region).unwrap()[..bytes.len()].copy_from_slice(&bytes);
        let buf = err(device.wrap(&region, 0, bytes.len()))?;
        prefix.pages.insert(name.to_owned(), region);
        buf
    } else {
        err(device.buffer_from_bytes(&bytes))?
    };
    Ok(LinAlg::Q8 { buf, rows, cols })
}

pub struct ResidentLinearState {
    /// [1, value_heads*key_dim*value_dim], ping-pong buffers.
    pub s: Array,
    pub s_alt: Array,
    /// [channels, kernel-1], ping-pong buffers.
    pub conv: Array,
    pub conv_alt: Array,
    pub toggle: bool,
}

impl ResidentLinearState {
    pub fn zero(
        device: &Device,
        value_heads: usize,
        key_dim: usize,
        value_dim: usize,
        channels: usize,
    ) -> MR<Self> {
        Ok(Self {
            s: err(Array::zeros(device, 1, value_heads * key_dim * value_dim))?,
            s_alt: err(Array::zeros(device, 1, value_heads * key_dim * value_dim))?,
            conv: err(Array::zeros(device, channels, 3))?,
            conv_alt: err(Array::zeros(device, channels, 3))?,
            toggle: false,
        })
    }
}

pub struct ResidentLinearLayer {
    w_qkv: LinAlg,
    w_z: LinAlg,
    w_a: Array,
    w_b: Array,
    w_out: LinAlg,
    conv_w: Array,
    dt_bias: Array,
    neg_exp_a: Array,
    norm_w: Array,
    in_ln: Array,
    post_ln: Array,
    w_gate: LinAlg,
    w_up: LinAlg,
    w_down: LinAlg,
    value_heads: usize,
    key_dim: usize,
    value_dim: usize,
}

impl ResidentLinearLayer {
    pub fn from_weights(
        device: &Device,
        weights: &LmWeights,
        cfg: &LmTextConfig,
        physical: usize,
    ) -> MR<Self> {
        Self::load(device, weights, cfg, physical, &mut SharedPrefix::default())
    }

    fn load(
        device: &Device,
        weights: &LmWeights,
        cfg: &LmTextConfig,
        physical: usize,
        shared: &mut SharedPrefix,
    ) -> MR<Self> {
        let mut quant = |name: &str, rows, cols| {
            let pages = (physical < shared.depth).then_some(&mut *shared);
            up_quant(pages, weights, device, name, rows, cols)
        };
        let p = LmWeights::layer_prefix(physical);
        let up = |name: &str, rows: usize, cols: usize| -> MR<Array> {
            let data = weights.f32_tensor(name)?;
            if data.len() != rows * cols {
                return Err(format!("{name}: {} elements, expected {rows}x{cols}", data.len()));
            }
            err(Array::from_f32(device, rows, cols, &data))
        };
        let up_folded = |name: &str, cols: usize| -> MR<Array> {
            let data: Vec<f32> = weights
                .f32_tensor(name)?
                .iter()
                .map(|w| 1.0 + w)
                .collect();
            err(Array::from_f32(device, 1, cols, &data))
        };
        let hidden = cfg.hidden_size;
        let vh = cfg.linear_num_value_heads;
        let kd = cfg.linear_key_head_dim;
        let vd = cfg.linear_value_head_dim;
        let inter = cfg.intermediate_size;
        let a_log = weights.f32_tensor(&format!("{p}linear_attn.A_log"))?;
        let neg_exp_a: Vec<f32> = a_log.iter().map(|a| -a.exp()).collect();
        Ok(Self {
            w_qkv: quant(&format!("{p}linear_attn.in_proj_qkv.weight"), 3 * vh * vd, hidden)?,
            w_z: quant(&format!("{p}linear_attn.in_proj_z.weight"), vh * vd, hidden)?,
            w_a: up(&format!("{p}linear_attn.in_proj_a.weight"), vh, hidden)?,
            w_b: up(&format!("{p}linear_attn.in_proj_b.weight"), vh, hidden)?,
            w_out: quant(&format!("{p}linear_attn.out_proj.weight"), hidden, vh * vd)?,
            conv_w: up(
                &format!("{p}linear_attn.conv1d.weight"),
                3 * vh * vd,
                cfg.linear_conv_kernel_dim,
            )?,
            dt_bias: up(&format!("{p}linear_attn.dt_bias"), 1, vh)?,
            neg_exp_a: err(Array::from_f32(device, 1, vh, &neg_exp_a))?,
            norm_w: up(&format!("{p}linear_attn.norm.weight"), 1, vd)?,
            in_ln: up_folded(&format!("{p}input_layernorm.weight"), hidden)?,
            post_ln: up_folded(&format!("{p}post_attention_layernorm.weight"), hidden)?,
            w_gate: quant(&format!("{p}mlp.gate_proj.weight"), inter, hidden)?,
            w_up: quant(&format!("{p}mlp.up_proj.weight"), inter, hidden)?,
            w_down: quant(&format!("{p}mlp.down_proj.weight"), hidden, inter)?,
            value_heads: vh,
            key_dim: kd,
            value_dim: vd,
        })
    }

    /// Advance the [tokens, hidden] residual stream and recurrent state.
    /// Returns (attn_out, layer_out).
    pub fn forward(&self, x: &Array, st: &mut ResidentLinearState) -> MR<(Array, Array)> {
        self.forward_rows(x, st, x.shape()[0])
    }

    // During prefix preparation the projections use a padded matrix, but
    // the convolution and recurrent state must stop at the last real row.
    fn forward_rows(
        &self,
        x: &Array,
        st: &mut ResidentLinearState,
        active: usize,
    ) -> MR<(Array, Array)> {
        let normed = err(x.norm(&self.in_ln, 1e-6, false))?;
        let qkv = lin(&normed, &self.w_qkv)?;
        let z = lin(&normed, &self.w_z)?;
        let (a, b) = err(normed.gdn_gates(&self.w_a, &self.w_b))?;
        // Fused single dispatch: conv1d+SiLU, q/k L2 norm, delta
        // rule and RMSNorm-gated epilogue. Ping-pong state buffers.
        let (s_in, s_out) = if st.toggle {
            (&st.s_alt, &st.s)
        } else {
            (&st.s, &st.s_alt)
        };
        let (c_in, c_out) = if st.toggle {
            (&st.conv_alt, &st.conv)
        } else {
            (&st.conv, &st.conv_alt)
        };
        let (qkv, a, b, z) = if active == x.shape()[0] {
            (qkv, a, b, z)
        } else {
            let trim = |v: Array| err(v.slice(0, active, 0, v.shape()[1]));
            (trim(qkv)?, trim(a)?, trim(b)?, trim(z)?)
        };
        let gated_flat = err(qkv.gdn_step_fused(
            &a,
            &b,
            &z,
            &self.conv_w,
            &self.dt_bias,
            &self.neg_exp_a,
            &self.norm_w,
            s_in,
            c_in,
            s_out,
            c_out,
            self.value_heads,
            self.key_dim,
            self.value_dim,
            self.value_heads,
            qkv.shape()[1],
        ))?;
        st.toggle = !st.toggle;
        let gated_flat = if active == x.shape()[0] {
            gated_flat
        } else {
            let pad = err(Array::zeros(x.device(), x.shape()[0] - active, gated_flat.shape()[1]))?;
            err(Array::concat(&[gated_flat, pad], false))?
        };
        let attn_out = lin(&gated_flat, &self.w_out)?;
        let stream = err(x.add(&attn_out))?;
        let y = err(stream.norm(&self.post_ln, 1e-6, false))?;
        let gate = lin(&y, &self.w_gate)?;
        let up = lin(&y, &self.w_up)?;
        let act = err(gate.swiglu_with(&up))?;
        let mlp_out = lin(&act, &self.w_down)?;
        let out = err(stream.add(&mlp_out))?;
        Ok((attn_out, out))
    }
}

#[derive(Default)]
pub struct ResidentKv {
    pub k: Option<Array>,
    pub v: Option<Array>,
}

pub struct ResidentFullLayer {
    w_q: LinAlg,
    w_k: LinAlg,
    w_v: LinAlg,
    w_o: LinAlg,
    q_norm: Array,
    k_norm: Array,
    in_ln: Array,
    post_ln: Array,
    w_gate: LinAlg,
    w_up: LinAlg,
    w_down: LinAlg,
    heads: usize,
    kv_heads: usize,
    dim: usize,
}

impl ResidentFullLayer {
    pub fn from_weights(
        device: &Device,
        weights: &LmWeights,
        cfg: &LmTextConfig,
        physical: usize,
    ) -> MR<Self> {
        Self::load(device, weights, cfg, physical, &mut SharedPrefix::default())
    }

    fn load(
        device: &Device,
        weights: &LmWeights,
        cfg: &LmTextConfig,
        physical: usize,
        shared: &mut SharedPrefix,
    ) -> MR<Self> {
        let mut quant = |name: &str, rows, cols| {
            let pages = (physical < shared.depth).then_some(&mut *shared);
            up_quant(pages, weights, device, name, rows, cols)
        };
        let p = LmWeights::layer_prefix(physical);
        let up_folded = |name: &str, cols: usize| -> MR<Array> {
            let data: Vec<f32> = weights
                .f32_tensor(name)?
                .iter()
                .map(|w| 1.0 + w)
                .collect();
            err(Array::from_f32(device, 1, cols, &data))
        };
        let hidden = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        Ok(Self {
            w_q: quant(&format!("{p}self_attn.q_proj.weight"), cfg.num_attention_heads * cfg.head_dim * 2, hidden)?,
            w_k: quant(&format!("{p}self_attn.k_proj.weight"), cfg.num_key_value_heads * cfg.head_dim, hidden)?,
            w_v: quant(&format!("{p}self_attn.v_proj.weight"), cfg.num_key_value_heads * cfg.head_dim, hidden)?,
            w_o: quant(&format!("{p}self_attn.o_proj.weight"), hidden, cfg.num_attention_heads * cfg.head_dim)?,
            q_norm: up_folded(&format!("{p}self_attn.q_norm.weight"), cfg.head_dim)?,
            k_norm: up_folded(&format!("{p}self_attn.k_norm.weight"), cfg.head_dim)?,
            in_ln: up_folded(&format!("{p}input_layernorm.weight"), hidden)?,
            post_ln: up_folded(&format!("{p}post_attention_layernorm.weight"), hidden)?,
            w_gate: quant(&format!("{p}mlp.gate_proj.weight"), inter, hidden)?,
            w_up: quant(&format!("{p}mlp.up_proj.weight"), inter, hidden)?,
            w_down: quant(&format!("{p}mlp.down_proj.weight"), hidden, inter)?,
            heads: cfg.num_attention_heads,
            kv_heads: cfg.num_key_value_heads,
            dim: cfg.head_dim,
        })
    }

    pub fn forward(
        &self,
        device: &Device,
        x: &Array,
        st: &mut ResidentKv,
        position: usize,
    ) -> MR<(Array, Array)> {
        self.forward_at(device, x, st, position, None)
    }

    fn forward_at(
        &self,
        device: &Device,
        x: &Array,
        st: &mut ResidentKv,
        position: usize,
        visual_angles: Option<&Array>,
    ) -> MR<(Array, Array)> {
        let normed = err(x.norm(&self.in_ln, 1e-6, false))?;
        let q_raw = lin(&normed, &self.w_q)?;
        let k_raw = lin(&normed, &self.w_k)?;
        let v_raw = lin(&normed, &self.w_v)?;
        let (q_split, gate) = err(q_raw.deinterleave_qg(self.heads, self.dim))?;
        let rows = x.shape()[0];
        let angles_t = match visual_angles {
            Some(angles) => angles.clone(),
            None => {
                let rot_dim = self.dim / 4;
                let mut angles = Vec::with_capacity(rows * rot_dim / 2);
                for pos in position..position + rows {
                    for i in 0..rot_dim / 2 {
                        let freq = 1e7f32.powf(-2.0 * i as f32 / rot_dim as f32);
                        angles.push(pos as f32 * freq);
                    }
                }
                err(Array::from_f32(device, rows, rot_dim / 2, &angles))?
            }
        };
        let norm_rope = |input: &Array, heads: usize, norm: &Array| {
            let split = err(input.reshape(rows * heads, self.dim))?;
            let normed = err(split.norm(norm, 1e-6, false))?;
            let flat = err(normed.reshape(rows, heads * self.dim))?;
            err(flat.rope(heads, &angles_t))
        };
        let q = norm_rope(&q_split, self.heads, &self.q_norm)?;
        let k_new = norm_rope(&k_raw, self.kv_heads, &self.k_norm)?;
        for (slot, next) in [(&mut st.k, k_new), (&mut st.v, v_raw)] {
            match slot {
                Some(old) if self.dim == 256 && (rows == 1 || visual_angles.is_some()) => err(old.append_rows(&next))?,
                Some(old) => *old = err(Array::concat(&[old.clone(), next], false))?,
                None => *slot = Some(next),
            }
        }
        let k_all = st.k.as_ref().unwrap();
        let v_all = st.v.as_ref().unwrap();
        let attn = err(q.attention(k_all, v_all, self.heads, self.kv_heads, rows > 1))?;
        let gated = err(attn.mul(&err(gate.sigmoid())?))?;
        let attn_out = lin(&gated, &self.w_o)?;
        let stream = err(x.add(&attn_out))?;
        let y = err(stream.norm(&self.post_ln, 1e-6, false))?;
        let gate_mlp = lin(&y, &self.w_gate)?;
        let up = lin(&y, &self.w_up)?;
        let act = err(gate_mlp.swiglu_with(&up))?;
        let mlp_out = lin(&act, &self.w_down)?;
        let out = err(stream.add(&mlp_out))?;
        Ok((attn_out, out))
    }
}

/// Whole looped LM on Metal. Physical layer weights reside on the
/// device once; states are per logical visit. The loop boundary
/// (write/inject) runs on CPU host vectors with a sync per visit —
/// correct but not the final performance shape.
pub struct LmMetal {
    pub device: Device,
    cfg: LmTextConfig,
    layout: Vec<usize>,
    linear_layers: std::collections::HashMap<usize, ResidentLinearLayer>,
    full_layers: std::collections::HashMap<usize, ResidentFullLayer>,
    linear_states: std::collections::HashMap<usize, ResidentLinearState>,
    kv_states: std::collections::HashMap<usize, ResidentKv>,
    weights: LmWeights,
    final_norm: Array,
    inj_proj: Array,
    inj_scale: Array,
    inj_decay: Array,
    inj_eps: f32,
    inj_ortho: bool,
    inj_write: Option<Array>,
    table: crate::lm::InitialStateTable,
    embed_gpu: std::cell::OnceCell<LinAlg>,
    block_cache: std::cell::OnceCell<std::collections::HashMap<usize, FpBlockLayer>>,
    pub capture_layers: bool,
    pub layer_outputs: Vec<Vec<f32>>,
    /// Plain (non-looped) stack: skip the ACE loop-injection boundary.
    plain: bool,
}

/// An independent listening stack with a fixed causal prompt. For each
/// window only the audio changes. The prefix buffers are never overwritten.
pub struct AcousticStack {
    lm: LmMetal,
    position: usize,
}

impl AcousticStack {
    pub fn classify(&mut self, audio: &Array) -> MR<Array> {
        // Submit the encoder tail separately. The default 64-operation
        // batch otherwise spans several bandwidth-heavy Thinker layers.
        err(self.lm.device.submit())?;
        let mut x = audio.clone();
        for &i in &self.lm.layout {
            x = if let Some(layer) = self.lm.linear_layers.get(&i) {
                let state = self.lm.linear_states.get_mut(&i).unwrap();
                // The prompt is in the alternate pair. Always read that
                // pair and discard the previous window's final state.
                state.toggle = true;
                layer.forward(&x, state)?.1
            } else {
                let prefix = &self.lm.kv_states[&i];
                let mut kv = ResidentKv { k: prefix.k.clone(), v: prefix.v.clone() };
                self.lm.full_layers[&i].forward(&self.lm.device, &x, &mut kv, self.position)?.1
            };
            err(self.lm.device.submit())?;
        }
        err(x.norm(&self.lm.final_norm, 1e-6, false))
    }
}

impl LmMetal {
    /// Prepare the listener once. Pad short prompts to the matrix path so
    /// Q8 accumulation matches the combined prompt and audio window.
    pub fn into_acoustic(mut self, prefix: &Array) -> MR<AcousticStack> {
        let [position, width] = prefix.shape();
        if !self.plain || width != self.cfg.hidden_size {
            return Err("invalid acoustic prefix".into());
        }
        self.reset();
        let mut x = if position < 16 {
            let pad = err(Array::zeros(&self.device, 16 - position, width))?;
            err(Array::concat(&[prefix.clone(), pad], false))?
        } else {
            prefix.clone()
        };
        for &i in &self.layout {
            x = if let Some(layer) = self.linear_layers.get(&i) {
                let mut state = ResidentLinearState::zero(
                    &self.device, layer.value_heads, layer.key_dim, layer.value_dim,
                    layer.value_heads * layer.key_dim * 3,
                )?;
                let out = layer.forward_rows(&x, &mut state, position)?.1;
                self.linear_states.insert(i, state);
                out
            } else {
                let mut kv = ResidentKv::default();
                let out = self.full_layers[&i].forward(&self.device, &x, &mut kv, 0)?.1;
                // Causal attention keeps padded rows out of the prefix.
                for slot in [&mut kv.k, &mut kv.v] {
                    let v = slot.as_ref().unwrap();
                    *slot = Some(err(v.slice(0, position, 0, v.shape()[1]))?);
                }
                self.kv_states.insert(i, kv);
                out
            };
        }
        Ok(AcousticStack { lm: self, position })
    }

    /// Open a plain Qwen3.5 stack (no looped visits, no injection), e.g.
    /// the EdgeIn-Omni Thinker. `prefix` is a tensor-name prefix such as
    /// `"thinker."`.
    pub fn open_plain(
        device: Device,
        weights_path: &std::path::Path,
        cfg: LmTextConfig,
        prefix: &str,
    ) -> MR<Self> {
        Self::load_plain(device, weights_path, cfg, prefix, &mut SharedPrefix::default())
    }

    /// Open a conversation and a shorter, independent stack for the
    /// listening queue. Quantize the common prefix once per pair.
    pub fn open_plain_pair(
        device: Device,
        listener: Device,
        weights_path: &std::path::Path,
        cfg: LmTextConfig,
        prefix: &str,
        depth: usize,
    ) -> MR<(Self, Self)> {
        if !(1..=cfg.num_layers).contains(&depth) {
            return Err("invalid shared prefix depth".into());
        }
        let mut shared = SharedPrefix { depth, pages: HashMap::new() };
        let mut short = cfg.clone();
        short.num_layers = depth;
        short.layer_types.truncate(depth);
        let text = Self::load_plain(device, weights_path, cfg, prefix, &mut shared)?;
        let audio = Self::load_plain(listener, weights_path, short, prefix, &mut shared)?;
        Ok((text, audio))
    }

    fn load_plain(
        device: Device,
        weights_path: &std::path::Path,
        cfg: LmTextConfig,
        prefix: &str,
        shared: &mut SharedPrefix,
    ) -> MR<Self> {
        let weights = LmWeights::open_with_prefix(weights_path, prefix)?;
        let lm_cfg_hidden = cfg.hidden_size;
        let lm_cfg_layers = cfg.num_layers;
        let mut linear_layers = std::collections::HashMap::new();
        let mut full_layers = std::collections::HashMap::new();
        for physical in 0..cfg.num_layers {
            if cfg.layer_types[physical] == "linear_attention" {
                linear_layers.insert(
                    physical,
                    ResidentLinearLayer::load(&device, &weights, &cfg, physical, shared)?,
                );
            } else {
                full_layers.insert(
                    physical,
                    ResidentFullLayer::load(&device, &weights, &cfg, physical, shared)?,
                );
            }
        }
        let final_data: Vec<f32> = weights
            .f32_tensor(LmWeights::FINAL_NORM)?
            .iter()
            .map(|w| 1.0 + w)
            .collect();
        let final_norm = err(Array::from_f32(&device, 1, cfg.hidden_size, &final_data))?;
        // Injection weights are unused in plain mode; small zero arrays keep
        // the struct shape simple without loading loop/weights.safetensors.
        let zero_w = err(Array::from_f32(&device, 1, cfg.hidden_size, &vec![0.0; cfg.hidden_size]))?;
        let zero_sq = err(Array::from_f32(&device, cfg.hidden_size, cfg.hidden_size, &vec![0.0; cfg.hidden_size * cfg.hidden_size]))?;
        Ok(Self {
            device,
            cfg,
            layout: (0..lm_cfg_layers).collect(),
            linear_layers,
            full_layers,
            linear_states: std::collections::HashMap::new(),
            kv_states: std::collections::HashMap::new(),
            weights,
            final_norm,
            inj_proj: zero_sq,
            inj_scale: zero_w.clone(),
            inj_decay: zero_w,
            inj_eps: 0.0,
            inj_ortho: false,
            inj_write: None,
            table: crate::lm::InitialStateTable::new(lm_cfg_hidden, 1, 42),
            embed_gpu: std::cell::OnceCell::new(),
            block_cache: std::cell::OnceCell::new(),
            capture_layers: false,
            layer_outputs: Vec::new(),
            plain: true,
        })
    }

    pub fn open(
        device: Device,
        weights_path: &std::path::Path,
        cfg: LmTextConfig,
        loop_cfg: &crate::config::LoopConfig,
        depth: usize,
    ) -> MR<Self> {
        use crate::lm::{canonical_first, logical_layout};
        let weights = LmWeights::open(weights_path)?;
        let layout = logical_layout(loop_cfg, depth);
        let _ = canonical_first(&layout, cfg.num_layers);
        let mut linear_layers = std::collections::HashMap::new();
        let mut full_layers = std::collections::HashMap::new();
        for physical in 0..cfg.num_layers {
            if cfg.layer_types[physical] == "linear_attention" {
                linear_layers.insert(
                    physical,
                    ResidentLinearLayer::from_weights(&device, &weights, &cfg, physical)?,
                );
            } else {
                full_layers.insert(
                    physical,
                    ResidentFullLayer::from_weights(&device, &weights, &cfg, physical)?,
                );
            }
        }
        let final_data: Vec<f32> = weights
            .f32_tensor(LmWeights::FINAL_NORM)?
            .iter()
            .map(|w| 1.0 + w)
            .collect();
        let final_norm = err(Array::from_f32(&device, 1, cfg.hidden_size, &final_data))?;
        // GPU loop boundary: projection/scale/decay resident; the
        // per-token `write` stays on device between core visits.
        let loop_weights_path = weights_path
            .parent()
            .map(|d| d.join("loop/weights.safetensors"))
            .ok_or("lm weights path has no parent")?;
        let inj = crate::lm::InjectionWeights::load(&loop_weights_path)?;
        let inj_proj = err(Array::from_f32(&device, cfg.hidden_size, cfg.hidden_size, &inj.projection))?;
        let inj_scale = err(Array::from_f32(&device, 1, cfg.hidden_size, &inj.scale))?;
        let inj_decay = err(Array::from_f32(&device, 1, cfg.hidden_size, &inj.decay))?;
        let (inj_eps, inj_ortho) = (loop_cfg.ortho_eps as f32, true);
        let table_hidden = cfg.hidden_size;
        Ok(Self {
            device,
            cfg,
            layout,
            linear_layers,
            full_layers,
            linear_states: std::collections::HashMap::new(),
            kv_states: std::collections::HashMap::new(),
            weights,
            final_norm,
            inj_proj,
            inj_scale,
            inj_decay,
            inj_eps,
            inj_ortho,
            inj_write: None,
            table: crate::lm::InitialStateTable::new(table_hidden, 24576, 42),
            embed_gpu: std::cell::OnceCell::new(),
            block_cache: std::cell::OnceCell::new(),
            capture_layers: false,
            layer_outputs: Vec::new(),
            plain: false,
        })
    }

    pub fn reset(&mut self) {
        self.linear_states.clear();
        self.kv_states.clear();
        self.inj_write = None;
        self.layer_outputs.clear();
    }

    pub fn forward_hidden(&mut self, position: usize, token: u64) -> MR<Vec<f32>> {
        let hidden = self.cfg.hidden_size;
        let embed = self
            .weights
            .embed_row(token, hidden)
            .map_err(|e| e.to_string())?;
        let stream = err(Array::from_f32(&self.device, 1, hidden, &embed))?;
        self.layer_outputs.clear();
        if self.capture_layers {
            self.layer_outputs.push(embed);
        }
        self.forward_resident(position, stream, &[], &mut [], None)
    }

    /// Evaluate an independent acoustic window through the first `depth`
    /// layers and the shared final norm. Only the weights are shared with
    /// the text conversation.
    pub fn classify_window(&self, embeddings: &[f32], depth: usize) -> MR<Vec<f32>> {
        let width = self.cfg.hidden_size;
        if embeddings.is_empty() || !embeddings.len().is_multiple_of(width) {
            return Err("invalid acoustic window or depth".into());
        }
        let stream = err(Array::from_f32(&self.device, embeddings.len() / width, width, embeddings))?;
        err(self.classify_window_array(&stream, depth)?.to_f32())
    }

    /// Keep the microphone stream resident until the state head consumes it.
    /// Every layer starts at position zero. The primary recurrent buffers
    /// stay zero and the alternate buffers are disposable output scratch.
    pub fn classify_window_array(&self, embeddings: &Array, depth: usize) -> MR<Array> {
        let d = &self.cfg;
        if !self.plain || !(1..=self.layout.len()).contains(&depth)
            || embeddings.shape()[1] != d.hidden_size
        {
            return Err("invalid acoustic window or depth".into());
        }
        let mut stream = embeddings.clone();
        let mut scratch = None;
        for physical in &self.layout[..depth] {
            stream = if let Some(layer) = self.linear_layers.get(physical) {
                let state = match &mut scratch {
                    Some(state) => state,
                    None => scratch.insert(ResidentLinearState::zero(
                        &self.device, d.linear_num_value_heads, d.linear_key_head_dim,
                        d.linear_value_head_dim, d.linear_num_key_heads * d.linear_key_head_dim * 3,
                    )?),
                };
                state.toggle = false;
                layer.forward(&stream, state)?.1
            } else {
                self.full_layers[physical]
                    .forward(&self.device, &stream, &mut ResidentKv::default(), 0)?.1
            };
        }
        err(stream.norm(&self.final_norm, 1e-6, false))
    }

    /// Read one row from the existing mmap without loading a second model.
    pub fn embedding(&self, token: u64) -> MR<Vec<f32>> {
        self.weights.embed_row(token, self.cfg.hidden_size)
    }

    // Looped ACE uses this path for single-token decode only. Plain stacks
    // can run all prompt rows against the same resident weights and state.
    fn forward_resident(
        &mut self,
        position: usize,
        mut stream: Array,
        tap_logical: &[usize],
        taps: &mut [Vec<Vec<f32>>],
        visual_angles: Option<&Array>,
    ) -> MR<Vec<f32>> {
        let hidden = self.cfg.hidden_size;
        let layout = self.layout.clone();
        // Keep immutable tap outputs resident until the final norm has
        // finished. Reading the Talker tap mid-stack would drain the decode queue.
        let mut pending_taps = Vec::with_capacity(tap_logical.len());
        for (logical_index, &physical) in layout.iter().enumerate() {
            if !self.plain && physical == 8 && logical_index >= 8 && (logical_index - 8) % 8 == 0 {
                let visit = (logical_index - 8) / 8;
                if visit == 0 {
                    let w = err(stream.linear(&self.inj_proj))?;
                    let w = err(w.mul(&self.inj_scale))?;
                    self.inj_write = Some(w);
                    let initial = err(Array::from_f32(&self.device, 1, hidden, &self.table.row(position)))?;
                    let write = self.inj_write.as_ref().unwrap();
                    stream = err(initial.loop_inject(&self.inj_decay, write, self.inj_eps, self.inj_ortho))?;
                } else {
                    let write = self
                        .inj_write
                        .as_ref()
                        .ok_or("loop boundary: later visit without first visit")?;
                    stream = err(stream.loop_inject(&self.inj_decay, write, self.inj_eps, self.inj_ortho))?;
                }
            }
            let out = if self.cfg.layer_types[physical] == "linear_attention" {
                let layer = self.linear_layers.get(&physical).unwrap();
                let d = &self.cfg;
                let st = self.linear_states.entry(logical_index).or_insert_with(|| {
                    ResidentLinearState::zero(
                        &self.device,
                        d.linear_num_value_heads,
                        d.linear_key_head_dim,
                        d.linear_value_head_dim,
                        d.linear_num_key_heads * d.linear_key_head_dim * 3,
                    )
                    .expect("state alloc")
                });
                layer.forward(&stream, st)?.1
            } else {
                let layer = self.full_layers.get(&physical).unwrap();
                let st = self.kv_states.entry(logical_index).or_default();
                layer.forward_at(&self.device, &stream, st, position, visual_angles)?.1
            };
            stream = out;
            if let Some(idx) = tap_logical.iter().position(|&t| t == logical_index) {
                pending_taps.push((idx, stream.clone()));
            }
            if self.capture_layers {
                self.layer_outputs.push(err(stream.to_f32())?);
            }
        }
        if visual_angles.is_some() && pending_taps.is_empty() {
            // Only the recurrent and attention states survive visual prefill.
            // Queue the tail without reading unused normalized rows back.
            err(self.device.submit())?;
            return Ok(Vec::new());
        }
        let normed = err(stream.norm(&self.final_norm, 1e-6, false))?;
        let result = err(normed.to_f32())?;
        for (idx, tensor) in pending_taps {
            let flat = err(tensor.to_f32())?;
            taps[idx].extend(flat.chunks_exact(hidden).map(<[f32]>::to_vec));
        }
        Ok(result)
    }

    /// The shared (lazily uploaded, Q8_0) embedding table as a linear
    /// weight, for the DSpark drafter's LM head (identical table).
    pub fn embed_lin(&self) -> &LinAlg {
        let vocab = self
            .weights
            .shape("model.language_model.embed_tokens.weight")
            .and_then(|s| s.first().copied())
            .unwrap_or(280845);
        self.embed_gpu.get_or_init(|| {
            let bytes = self.embedding_q8_0(vocab);
            let buf = self.device.buffer_from_bytes(&bytes).expect("embed upload");
            LinAlg::Q8 {
                buf,
                rows: vocab,
                cols: self.cfg.hidden_size,
            }
        })
    }

    /// Build (or load from a sidecar cache) the Q8_0 embedding bytes.
    /// Quantizing a 248k x 2048 table takes several seconds on M1; caching
    /// the bytes next to the checkpoint makes warm starts near-instant.
    fn embedding_q8_0(&self, vocab: usize) -> Vec<u8> {
        let hidden = self.cfg.hidden_size;
        let expected_len = vocab * (hidden / 32) * 34;
        let cache = self.weights.path().with_extension("embed-q8_0.bin");
        if let Ok(meta) = std::fs::metadata(&cache) {
            if let Ok(cached) = std::fs::read(&cache) {
                let src_modified = std::fs::metadata(self.weights.path())
                    .ok()
                    .and_then(|m| m.modified().ok())
                    .map(|t| t.duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_secs())
                    .unwrap_or(0);
                let cache_modified = meta
                    .modified()
                    .ok()
                    .map(|t| t.duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_secs())
                    .unwrap_or(0);
                if cached.len() == expected_len && cache_modified >= src_modified {
                    eprintln!("using cached Q8_0 embedding ({})", cache.display());
                    return cached;
                }
            }
        }
        let data = self
            .weights
            .f32_tensor("model.language_model.embed_tokens.weight")
            .expect("embed tensor");
        let bytes = encode_q8_0(&data, vocab, hidden);
        if let Err(e) = std::fs::write(&cache, &bytes) {
            eprintln!("warning: could not cache Q8_0 embedding: {e}");
        }
        bytes
    }

    /// Pre-upload and quantize the tied embedding table. Call once before a
    /// timed benchmark so the one-time cost is not attributed to a token.
    pub fn prime_embed(&self) -> MR<()> {
        let _ = self.embed_lin();
        Ok(())
    }

    /// Full-vocabulary greedy decode, preserving the last-index tie rule.
    pub fn greedy_token(&self, hidden: &[f32]) -> MR<usize> {
        let x = err(Array::from_f32(&self.device, 1, self.cfg.hidden_size, hidden))?;
        err(lin(&x, self.embed_lin())?.argmax_total())
    }

    /// Tied-embedding logits for a final hidden state (embed table
    /// uploaded once, lazily).
    pub fn logits(&self, hidden: &[f32]) -> MR<Vec<f32>> {
        let vocab = self.weights.shape("model.language_model.embed_tokens.weight").and_then(|s| s.first().copied()).unwrap_or(280845);
        let embed = self.embed_gpu.get_or_init(|| {
            let data = self
                .weights
                .f32_tensor("model.language_model.embed_tokens.weight")
                .expect("embed tensor");
            let bytes = encode_q8_0(&data, vocab, self.cfg.hidden_size);
            let buf = self
                .device
                .buffer_from_bytes(&bytes)
                .expect("embed upload");
            LinAlg::Q8 {
                buf,
                rows: vocab,
                cols: self.cfg.hidden_size,
            }
        });
        let x = err(Array::from_f32(&self.device, 1, self.cfg.hidden_size, hidden))?;
        let y = lin(&x, embed)?;
        err(y.to_f32())
    }

    /// One official-style stage: fresh session state, prefill
    /// `prefix_ids`, then sample up to `cap` tokens with the stage
    /// defaults. Stops on EOS/im_end or when the decoded text contains
    /// `marker`. Returns (generated ids including a stop token when
    /// hit, decoded generated text).
    pub fn generate_stage(
        &mut self,
        prefix_ids: &[u64],
        cap: usize,
        stage: Stage,
        seed: u64,
        tok: &mmh3_core::tokenizer::Tokenizer,
        marker: Option<&str>,
        greedy: bool,
        temp_override: Option<f64>,
        top_p_override: Option<f64>,
    ) -> MR<(Vec<u64>, String)> {
        self.reset();
        let bounds = self.cfg.stage_bounds();
        let mut sampling = if greedy { Sampling::greedy() } else { Sampling::defaults(stage) };
        if !greedy {
            if let Some(t) = temp_override {
                sampling.temperature = t.clamp(0.05, 2.0);
            }
            if let Some(p) = top_p_override {
                sampling.top_p = p.clamp(0.0, 1.0);
            }
        }
        let mut rng = Rng::new(seed);
        // Block prefill (FP32 batched path) in 256-token chunks: the
        // sequential Q8_0 path spends most of long-prefix time in
        // per-token dispatch latency. States/hidden carry over
        // exactly; subsequent decode steps use the Q8_0 path.
        let mut position = 0usize;
        let mut hidden = None;
        for chunk in prefix_ids.chunks(256) {
            let (hs, _) = self.forward_block(position, chunk, &[])?;
            hidden = Some(hs.last().expect("chunk hidden").clone());
            position += chunk.len();
        }
        let mut hidden = hidden.ok_or("generate_stage: empty prefix")?;
        let mut ids: Vec<u64> = Vec::new();
        let mut text = String::new();
        while ids.len() < cap {
            let logits = self.logits(&hidden)?;
            let token = pick(&logits, stage, bounds, &STOP_IDS, &ids, &sampling, &mut rng);
            ids.push(token);
            if STOP_IDS.contains(&token) {
                break;
            }
            if let Some(m) = marker {
                text.push_str(&tok.decode(&[token as u32]));
                if text.contains(m) {
                    break;
                }
            }
            if ids.len() >= cap {
                break;
            }
            hidden = self.forward_hidden(position, token)?;
            position += 1;
        }
        if marker.is_some() {
            // text already accumulated token-by-token above.
        } else {
            text = tok.decode(&ids.iter().map(|&i| i as u32).collect::<Vec<u32>>());
        }
        Ok((ids, text))
    }
    fn block_layer(&self, physical: usize) -> MR<FpBlockLayer> {
        let cache = self.block_cache.get_or_init(|| {
            let mut map = std::collections::HashMap::new();
            for p in 0..self.cfg.num_layers {
                if self.cfg.layer_types[p] == "linear_attention" {
                    let r = self.linear_layers.get(&p).expect("linear layer");
                    let upf = |name: &str, rows: usize, cols: usize| -> MR<Array> {
                        let data = self.weights.f32_tensor(name)?;
                        err(Array::from_f32(&self.device, rows, cols, &data))
                    };
                    let lp = LmWeights::layer_prefix(p);
                    let d = &self.cfg;
                    map.insert(
                        p,
                        FpBlockLayer::Lin {
                            w_qkv: upf(&format!("{lp}linear_attn.in_proj_qkv.weight"), 3 * d.linear_num_value_heads * d.linear_value_head_dim, d.hidden_size).expect("fp32 qkv"),
                            w_z: upf(&format!("{lp}linear_attn.in_proj_z.weight"), d.linear_num_value_heads * d.linear_value_head_dim, d.hidden_size).expect("fp32 z"),
                            w_out: upf(&format!("{lp}linear_attn.out_proj.weight"), d.hidden_size, d.linear_num_value_heads * d.linear_value_head_dim).expect("fp32 out"),
                            w_gate: upf(&format!("{lp}mlp.gate_proj.weight"), d.intermediate_size, d.hidden_size).expect("fp32 gate"),
                            w_up: upf(&format!("{lp}mlp.up_proj.weight"), d.intermediate_size, d.hidden_size).expect("fp32 up"),
                            w_down: upf(&format!("{lp}mlp.down_proj.weight"), d.hidden_size, d.intermediate_size).expect("fp32 down"),
                            in_ln: r.in_ln.clone(),
                            post_ln: r.post_ln.clone(),
                            conv_w: r.conv_w.clone(),
                            dt_bias: r.dt_bias.clone(),
                            neg_exp_a: r.neg_exp_a.clone(),
                            norm_w: r.norm_w.clone(),
                            w_a: r.w_a.clone(),
                            w_b: r.w_b.clone(),
                        },
                    );
                } else {
                    let r = self.full_layers.get(&p).expect("full layer");
                    let upf = |name: &str, rows: usize, cols: usize| -> MR<Array> {
                        let data = self.weights.f32_tensor(name)?;
                        err(Array::from_f32(&self.device, rows, cols, &data))
                    };
                    let lp = LmWeights::layer_prefix(p);
                    let d = &self.cfg;
                    map.insert(
                        p,
                        FpBlockLayer::Full {
                            w_q: upf(&format!("{lp}self_attn.q_proj.weight"), d.num_attention_heads * d.head_dim * 2, d.hidden_size).expect("fp32 q"),
                            w_k: upf(&format!("{lp}self_attn.k_proj.weight"), d.num_key_value_heads * d.head_dim, d.hidden_size).expect("fp32 k"),
                            w_v: upf(&format!("{lp}self_attn.v_proj.weight"), d.num_key_value_heads * d.head_dim, d.hidden_size).expect("fp32 v"),
                            w_o: upf(&format!("{lp}self_attn.o_proj.weight"), d.hidden_size, d.num_attention_heads * d.head_dim).expect("fp32 o"),
                            w_gate: upf(&format!("{lp}mlp.gate_proj.weight"), d.intermediate_size, d.hidden_size).expect("fp32 gate"),
                            w_up: upf(&format!("{lp}mlp.up_proj.weight"), d.intermediate_size, d.hidden_size).expect("fp32 up"),
                            w_down: upf(&format!("{lp}mlp.down_proj.weight"), d.hidden_size, d.intermediate_size).expect("fp32 down"),
                            in_ln: r.in_ln.clone(),
                            post_ln: r.post_ln.clone(),
                            q_norm: r.q_norm.clone(),
                            k_norm: r.k_norm.clone(),
                        },
                    );
                }
            }
            map
        });
        cache.get(&physical).cloned().ok_or_else(|| "block layer missing".into())
    }

    /// Deep snapshot of all mutable state (for speculative rollback).
    pub fn snapshot(&self) -> MR<BlockSnapshot> {
        let mut linear = std::collections::HashMap::new();
        for (k, st) in &self.linear_states {
            // Snapshot the current pair. Restore always starts in the primary buffers.
            let (s, conv) = if st.toggle {
                (&st.s_alt, &st.conv_alt)
            } else {
                (&st.s, &st.conv)
            };
            linear.insert(*k, (copy_state(s)?, copy_state(conv)?));
        }
        let mut kv = std::collections::HashMap::new();
        for (k, st) in &self.kv_states {
            kv.insert(*k, (st.k.clone(), st.v.clone()));
        }
        Ok(BlockSnapshot {
            linear,
            kv,
            inj_write: self.inj_write.clone(),
        })
    }

    /// A speculative voice candidate can revisit the same conversation tip
    /// several times. Its mutable GDN buffers must never alias the saved ones.
    pub fn restore_copy(&mut self, snap: &BlockSnapshot) -> MR<()> {
        let mut linear = std::collections::HashMap::new();
        for (&k, (s, conv)) in &snap.linear {
            linear.insert(k, (copy_state(s)?, copy_state(conv)?));
        }
        self.restore(BlockSnapshot {
            linear,
            kv: snap.kv.clone(),
            inj_write: snap.inj_write.clone(),
        });
        Ok(())
    }

    pub fn restore(&mut self, snap: BlockSnapshot) {
        self.linear_states = snap
            .linear
            .into_iter()
            .map(|(k, (s, conv))| {
                let s_alt = Array::zeros(&self.device, s.shape()[0], s.shape()[1]).expect("state alloc");
                let conv_alt = Array::zeros(&self.device, conv.shape()[0], conv.shape()[1]).expect("state alloc");
                (k, ResidentLinearState { s, s_alt, conv, conv_alt, toggle: false })
            })
            .collect();
        self.kv_states = snap
            .kv
            .into_iter()
            .map(|(k, (karr, varr))| (k, ResidentKv { k: karr, v: varr }))
            .collect();
        self.inj_write = snap.inj_write;
    }

    /// Append already embedded text and projected audio rows to a plain
    /// Thinker. Taps are zero-based layer outputs as in `forward_block`.
    pub fn forward_embeddings(
        &mut self,
        start_pos: usize,
        embeddings: &[f32],
        tap_logical: &[usize],
    ) -> MR<(Vec<Vec<f32>>, Vec<Vec<Vec<f32>>>)> {
        let width = self.cfg.hidden_size;
        if !self.plain || embeddings.is_empty() || !embeddings.len().is_multiple_of(width)
            || tap_logical.iter().any(|&layer| layer >= self.layout.len())
        {
            return Err("invalid plain Thinker embeddings or layer taps".into());
        }
        let n = embeddings.len() / width;
        let stream = err(Array::from_f32(&self.device, n, width, embeddings))?;
        let mut taps = vec![Vec::new(); tap_logical.len()];
        self.layer_outputs.clear();
        if self.capture_layers {
            self.layer_outputs.push(embeddings.to_vec());
        }
        let flat = self.forward_resident(start_pos, stream, tap_logical, &mut taps, None)?;
        let rows = flat.chunks_exact(width).map(<[f32]>::to_vec).collect();
        Ok((rows, taps))
    }

    /// Append a block of merged EdgeIn visual embeddings. The 32 rotary
    /// frequencies interleave time, height and width (11, 11, 10).
    /// Cache rows stay consecutive even when their rotary coordinates repeat.
    pub fn append_visual(&mut self, embeddings: &[f32], positions: &[[usize; 3]]) -> MR<()> {
        let rows = positions.len();
        if !self.plain || self.cfg.head_dim != 256 || !(1..=64).contains(&rows)
            || embeddings.len() != rows * self.cfg.hidden_size
        {
            return Err("invalid EdgeIn visual block".into());
        }
        let mut angles = Vec::with_capacity(rows * 32);
        for pos in positions {
            for i in 0..32 {
                angles.push(pos[i % 3] as f32 * 1e7f32.powf(-(i as f32) / 32.));
            }
        }
        let angles = err(Array::from_f32(&self.device, rows, 32, &angles))?;
        let input = err(Array::from_f32(&self.device, rows, self.cfg.hidden_size, embeddings))?;
        self.layer_outputs.clear();
        if self.capture_layers {
            self.layer_outputs.push(embeddings.to_vec());
        }
        self.forward_resident(positions[0][0], input, &[], &mut [], Some(&angles))?;
        Ok(())
    }

    /// Batched forward over `tokens` at consecutive positions
    /// `start_pos..`. Returns (per-position final-normed hidden,
    /// tap outputs per requested logical layer: taps[tap_idx][pos] ->
    /// [hidden]). Leaves state after the last token, exactly as a
    /// sequential loop of forward_hidden would. Plain stacks share Q8_0
    /// projections with decode. Looped ACE uses its FP32 block cache.
    pub fn forward_block(
        &mut self,
        start_pos: usize,
        tokens: &[u64],
        tap_logical: &[usize],
    ) -> MR<(Vec<Vec<f32>>, Vec<Vec<Vec<f32>>>)> {
        let hidden = self.cfg.hidden_size;
        let k = tokens.len();
        let mut host = Vec::with_capacity(k * hidden);
        for &t in tokens {
            host.extend(self.weights.embed_row(t, hidden).map_err(|e| e.to_string())?);
        }
        if self.plain {
            return self.forward_embeddings(start_pos, &host, tap_logical);
        }
        let mut stream = err(Array::from_f32(&self.device, k, hidden, &host))?;
        let mut taps: Vec<Vec<Vec<f32>>> = tap_logical.iter().map(|_| Vec::with_capacity(k)).collect();
        let mut block_write: Option<Array> = None;
        let layout = self.layout.clone();
        let cfg = self.cfg.clone();
        for (logical_index, &physical) in layout.iter().enumerate() {
            if !self.plain && physical == 8 && logical_index >= 8 && (logical_index - 8) % 8 == 0 {
                let visit = (logical_index - 8) / 8;
                if visit == 0 {
                    let w = err(stream.linear(&self.inj_proj))?;
                    let w = err(w.mul(&self.inj_scale))?;
                    block_write = Some(w);
                    let mut init_host = Vec::with_capacity(k * hidden);
                    for i in 0..k {
                        init_host.extend(self.table.row(start_pos + i));
                    }
                    let initial = err(Array::from_f32(&self.device, k, hidden, &init_host))?;
                    stream = self.inject_rows(&initial, block_write.as_ref().unwrap())?;
                } else {
                    let write = block_write.as_ref().expect("block write");
                    stream = self.inject_rows(&stream.clone(), write)?;
                }
            }
            let layer = self.block_layer(physical)?;
            stream = match &layer {
                FpBlockLayer::Lin {
                    w_qkv, w_z, w_out, w_gate, w_up, w_down, in_ln, post_ln,
                    conv_w, dt_bias, neg_exp_a, norm_w, w_a, w_b,
                } => {
                    let normed = err(stream.norm(in_ln, 1e-6, false))?;
                    let qkv_all = err(normed.linear(w_qkv))?;
                    let z_all = err(normed.linear(w_z))?;
                    let a_all = err(normed.linear(w_a))?;
                    let b_all = err(normed.linear(w_b))?;
                    let st = self.linear_states.entry(logical_index).or_insert_with(|| {
                        ResidentLinearState::zero(
                            &self.device,
                            cfg.linear_num_value_heads,
                            cfg.linear_key_head_dim,
                            cfg.linear_value_head_dim,
                            cfg.linear_num_key_heads * cfg.linear_key_head_dim * 3,
                        )
                        .expect("state alloc")
                    });
                    let channels = cfg.linear_num_key_heads * cfg.linear_key_head_dim * 3;
                    let mut gated_rows: Vec<Array> = Vec::with_capacity(k);
                    for i in 0..k {
                        let qkv = err(qkv_all.slice(i, 1, 0, channels))?;
                        let mixed = err(qkv.conv1d_step(&st.conv, conv_w))?;
                        let (q, kk, v) = err(mixed.expand_qkv(
                            cfg.linear_num_key_heads,
                            cfg.linear_num_value_heads,
                            cfg.linear_key_head_dim,
                            cfg.linear_value_head_dim,
                        ))?;
                        let a = err(a_all.slice(i, 1, 0, cfg.linear_num_value_heads))?;
                        let b = err(b_all.slice(i, 1, 0, cfg.linear_num_value_heads))?;
                        let a_dt = err(a.add(dt_bias))?;
                        let sp = err(a_dt.softplus())?;
                        let g = err(sp.mul(neg_exp_a))?;
                        let beta = err(b.sigmoid())?;
                        let o = err(st.s.delta_step(
                            &q, &kk, &v, &g, &beta,
                            cfg.linear_num_value_heads,
                            cfg.linear_key_head_dim,
                            cfg.linear_value_head_dim,
                        ))?;
                        let proj = err(o.norm(norm_w, 1e-6, false))?;
                        let z = err(z_all.slice(i, 1, 0, cfg.linear_num_value_heads * cfg.linear_value_head_dim))?;
                        let zr = err(z.reshape(cfg.linear_num_value_heads, cfg.linear_value_head_dim))?;
                        let silu_z = err(zr.unary(1, 1.0))?;
                        let gated = err(proj.mul(&silu_z))?;
                        gated_rows.push(err(gated.reshape(1, cfg.linear_num_value_heads * cfg.linear_value_head_dim))?);
                    }
                    let gated_all = if k == 1 {
                        gated_rows.into_iter().next().unwrap()
                    } else {
                        err(Array::concat(&gated_rows, false))?
                    };
                    let attn_out = err(gated_all.linear(w_out))?;
                    let stream2 = err(stream.add(&attn_out))?;
                    let y = err(stream2.norm(post_ln, 1e-6, false))?;
                    let gate = err(y.linear(w_gate))?;
                    let up = err(y.linear(w_up))?;
                    let both = err(Array::concat(&[gate, up], true))?;
                    let act = err(both.swiglu())?;
                    let mlp_out = err(act.linear(w_down))?;
                    err(stream2.add(&mlp_out))?
                }
                FpBlockLayer::Full {
                    w_q, w_k, w_v, w_o, w_gate, w_up, w_down, in_ln, post_ln, q_norm, k_norm,
                } => {
                    let heads = cfg.num_attention_heads;
                    let kv_heads = cfg.num_key_value_heads;
                    let dim = cfg.head_dim;
                    let normed = err(stream.norm(in_ln, 1e-6, false))?;
                    let q_raw = err(normed.linear(w_q))?;
                    let k_raw = err(normed.linear(w_k))?;
                    let v_raw = err(normed.linear(w_v))?;
                    let (q_split, gate) = err(q_raw.deinterleave_qg(heads, dim))?;
                    let rot_dim = dim / 4;
                    let mut angles = vec![0.0f32; k * (rot_dim / 2)];
                    for i in 0..k {
                        for j in 0..rot_dim / 2 {
                            let freq = 1e7f32.powf(-2.0 * j as f32 / rot_dim as f32);
                            angles[i * (rot_dim / 2) + j] = (start_pos + i) as f32 * freq;
                        }
                    }
                    let angles_t = err(Array::from_f32(&self.device, k, rot_dim / 2, &angles))?;
                    let q_reshaped = err(q_split.reshape(k * heads, dim))?;
                    let q_normed = err(q_reshaped.norm(q_norm, 1e-6, false))?;
                    let q_flat = err(q_normed.reshape(k, heads * dim))?;
                    let q = err(q_flat.rope(heads, &angles_t))?;
                    let k_reshaped = err(k_raw.reshape(k * kv_heads, dim))?;
                    let k_normed = err(k_reshaped.norm(k_norm, 1e-6, false))?;
                    let k_flat = err(k_normed.reshape(k, kv_heads * dim))?;
                    let k_block = err(k_flat.rope(kv_heads, &angles_t))?;
                    let st = self.kv_states.entry(logical_index).or_default();
                    let base_len = st.k.as_ref().map(|a| a.shape()[0]).unwrap_or(0);
                    st.k = Some(match &st.k {
                        Some(old) => err(Array::concat(&[old.clone(), k_block], false))?,
                        None => k_block,
                    });
                    st.v = Some(match &st.v {
                        Some(old) => err(Array::concat(&[old.clone(), v_raw], false))?,
                        None => v_raw,
                    });
                    let k_all = st.k.as_ref().unwrap().clone();
                    let v_all = st.v.as_ref().unwrap().clone();
                    let mut attn_rows: Vec<Array> = Vec::with_capacity(k);
                    for i in 0..k {
                        let qi = err(q.slice(i, 1, 0, heads * dim))?;
                        let upto = base_len + i + 1;
                        let kk = err(k_all.slice(0, upto, 0, kv_heads * dim))?;
                        let vv = err(v_all.slice(0, upto, 0, kv_heads * dim))?;
                        attn_rows.push(err(qi.attention(&kk, &vv, heads, kv_heads, false))?);
                    }
                    let attn_all = if k == 1 {
                        attn_rows.into_iter().next().unwrap()
                    } else {
                        err(Array::concat(&attn_rows, false))?
                    };
                    let gated = err(attn_all.mul(&err(gate.sigmoid())?))?;
                    let attn_out = err(gated.linear(w_o))?;
                    let stream2 = err(stream.add(&attn_out))?;
                    let y = err(stream2.norm(post_ln, 1e-6, false))?;
                    let gate_mlp = err(y.linear(w_gate))?;
                    let up = err(y.linear(w_up))?;
                    let both = err(Array::concat(&[gate_mlp, up], true))?;
                    let act = err(both.swiglu())?;
                    let mlp_out = err(act.linear(w_down))?;
                    err(stream2.add(&mlp_out))?
                }
            };
            if let Some(tap_pos) = tap_logical.iter().position(|&t| t == logical_index) {
                let rows = err(stream.to_f32())?;
                for row in rows.chunks_exact(hidden) {
                    taps[tap_pos].push(row.to_vec());
                }
            }
        }
        if let Some(w) = &block_write {
            self.inj_write = Some(err(w.slice(k - 1, 1, 0, hidden))?);
        }
        let normed = err(stream.norm(&self.final_norm, 1e-6, false))?;
        let flat = err(normed.to_f32())?;
        let hiddens: Vec<Vec<f32>> = flat.chunks_exact(hidden).map(|r| r.to_vec()).collect();
        Ok((hiddens, taps))
    }

    fn inject_rows(&self, state: &Array, write: &Array) -> MR<Array> {
        let k = state.shape()[0];
        let hidden = self.cfg.hidden_size;
        let mut rows: Vec<Array> = Vec::with_capacity(k);
        for i in 0..k {
            let s = err(state.slice(i, 1, 0, hidden))?;
            let w = err(write.slice(i, 1, 0, hidden))?;
            rows.push(err(s.loop_inject(&self.inj_decay, &w, self.inj_eps, self.inj_ortho))?);
        }
        if k == 1 {
            Ok(rows.into_iter().next().unwrap())
        } else {
            err(Array::concat(&rows, false))
        }
    }
}


#[derive(Clone)]
enum FpBlockLayer {
    Lin {
        w_qkv: Array,
        w_z: Array,
        w_out: Array,
        w_gate: Array,
        w_up: Array,
        w_down: Array,
        in_ln: Array,
        post_ln: Array,
        conv_w: Array,
        dt_bias: Array,
        neg_exp_a: Array,
        norm_w: Array,
        w_a: Array,
        w_b: Array,
    },
    Full {
        w_q: Array,
        w_k: Array,
        w_v: Array,
        w_o: Array,
        w_gate: Array,
        w_up: Array,
        w_down: Array,
        in_ln: Array,
        post_ln: Array,
        q_norm: Array,
        k_norm: Array,
    },
}

fn copy_state(x: &Array) -> MR<Array> {
    let [rows, cols] = x.shape();
    err(x.slice(0, rows, 0, cols))
}

pub struct BlockSnapshot {
    linear: std::collections::HashMap<usize, (Array, Array)>,
    kv: std::collections::HashMap<usize, (Option<Array>, Option<Array>)>,
    inj_write: Option<Array>,
}
