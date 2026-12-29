//! Metal DiT: causal text encoders + bidirectional tower with
//! refiner reads (layers 18..24), assembled from mmh3-metal ops.
//! Window conditioning stays on device across all diffusion steps.

#![cfg(target_os = "macos")]

use crate::config::DitConfig;
use crate::cpu_ops::matvec;
use crate::dit_cpu::{timestep_embedding, TowerDims};
use crate::weights::WeightFile;
use mmh3_metal::ops::{Array, FiniteTrace};
use mmh3_metal::Buffer;
use mmh3_metal::Device;
use mmh3_metal::LinearPrecision;

type MR<T> = Result<T, String>;

fn err<T>(r: mmh3_metal::Result<T>) -> MR<T> {
    r.map_err(|e| e.to_string())
}

struct ResidentLayer {
    linear: bool,
    w_qkv: Option<DitLin>,
    w_z: Option<DitLin>,
    w_a: Option<Array>,
    w_b: Option<Array>,
    w_out: Option<DitLin>,
    conv_w: Option<Array>,
    dt_bias: Option<Array>,
    neg_exp_a: Option<Array>,
    norm_w: Option<Array>,
    w_q: Option<DitLin>,
    w_k: Option<DitLin>,
    w_v: Option<DitLin>,
    w_o: Option<DitLin>,
    q_norm: Option<Array>,
    k_norm: Option<Array>,
    in_ln: Array,
    post_ln: Array,
    mlp: GateUp,
    w_down: DitLin,
    refiner: Option<(Array, Array, Array)>, // keys, values, scale[1,hd]
}

fn up(w: &WeightFile, device: &Device, name: &str, rows: usize, cols: usize) -> MR<Array> {
    let data = w.f32_tensor(name)?;
    if data.len() != rows * cols {
        return Err(format!("{name}: {} elements, expected {rows}x{cols}", data.len()));
    }
    err(Array::from_f32(device, rows, cols, &data))
}

/// A resident DiT linear: FP32 array or ConvRot INT8 bytes + scales.
pub enum DitLin {
    F32(Array),
    ConvRot { buf: Buffer, scales: Array, outputs: usize },
}

fn dit_lin(x: &Array, w: &DitLin, bias: Option<&Array>) -> MR<Array> {
    match w {
        DitLin::F32(a) => {
            let y = err(x.linear(a))?;
            match bias {
                Some(b) => err(y.add(b)),
                None => Ok(y),
            }
        }
        DitLin::ConvRot { buf, scales, outputs } => {
            err(x.linear_convrot(buf, scales, bias, *outputs, LinearPrecision::Int8))
        }
    }
}

impl DitLin {
    fn int8(&self) -> Option<(&Buffer, &Array, usize)> {
        match self {
            Self::ConvRot { buf, scales, outputs } => Some((buf, scales, *outputs)),
            Self::F32(_) => None,
        }
    }
}

fn dit_pair(x: &Array, left: &DitLin, right: &DitLin) -> MR<(Array, Array)> {
    match (left.int8(), right.int8()) {
        (Some(a), Some(b)) => err(x.linear_convrot_pair(a, b)),
        _ => Ok((dit_lin(x, left, None)?, dit_lin(x, right, None)?)),
    }
}

enum GateUp {
    Separate(DitLin, DitLin),
    Interleaved { weights: Buffer, scales: Array },
}

impl GateUp {
    fn load(w: &WeightFile, device: &Device, prefix: &str, rows: usize, cols: usize) -> MR<Self> {
        let gate = format!("{prefix}mlp.gate_proj.weight");
        let up = format!("{prefix}mlp.up_proj.weight");
        if !w.is_i8(&gate)
            || !w.is_i8(&up)
            || !rows.is_multiple_of(16)
            || !device.supports_tensor_ops()
        {
            return Ok(Self::Separate(
                up_lin(w, device, &gate, rows, cols)?,
                up_lin(w, device, &up, rows, cols)?,
            ));
        }
        // Match the two adjacent matrix fragments. Interleave the scales
        // with exactly the same permutation as the checkpoint rows.
        let mut weights = Vec::with_capacity(2 * rows * cols);
        let mut scales = Vec::with_capacity(2 * rows);
        let g = w.i8_slice(&gate)?;
        let u = w.i8_slice(&up)?;
        let gs = w.f32_tensor(&format!("{gate}_scale"))?;
        let us = w.f32_tensor(&format!("{up}_scale"))?;
        if g.len() != rows * cols || u.len() != rows * cols || gs.len() != rows || us.len() != rows
        {
            return Err(format!("{prefix} gate/up dimensions disagree"));
        }
        for start in (0..rows).step_by(16) {
            let end = start + 16;
            weights.extend_from_slice(&g[start * cols..end * cols]);
            weights.extend_from_slice(&u[start * cols..end * cols]);
            scales.extend_from_slice(&gs[start..end]);
            scales.extend_from_slice(&us[start..end]);
        }
        Ok(Self::Interleaved {
            weights: err(device.buffer_from_bytes(&weights))?,
            scales: err(Array::from_f32(device, 1, 2 * rows, &scales))?,
        })
    }

    fn activate(&self, hidden: &Array, mixed: &Array, gain: &Array) -> MR<(Array, Array)> {
        match self {
            Self::Interleaved { weights, scales } => {
                err(hidden.add_rms_convrot_swiglu(mixed, gain, 1e-6, weights, scales))
            }
            Self::Separate(g, u) => {
                let (residual, input) = err(hidden.add_rms(mixed, gain, 1e-6))?;
                let (gate, up) = dit_pair(&input, g, u)?;
                Ok((residual, err(gate.swiglu_with(&up))?))
            }
        }
    }
}

fn up_lin(w: &WeightFile, device: &Device, name: &str, rows: usize, cols: usize) -> MR<DitLin> {
    if w.is_i8(name) {
        let bytes = w.i8_slice(name)?;
        if bytes.len() != rows * cols {
            return Err(format!("{name}: {} int8 bytes, expected {rows}x{cols}", bytes.len()));
        }
        let buf = err(device.buffer_from_bytes(bytes))?;
        let layer = name.strip_suffix(".weight").unwrap_or(name);
        let scale_data = w.f32_tensor(&format!("{layer}.weight_scale"))?;
        if scale_data.len() != rows {
            return Err(format!("{name}: scale count {} != outputs {rows}", scale_data.len()));
        }
        let scales = err(Array::from_f32(device, 1, rows, &scale_data))?;
        Ok(DitLin::ConvRot { buf, scales, outputs: rows })
    } else {
        Ok(DitLin::F32(up(w, device, name, rows, cols)?))
    }
}

fn up_vec(w: &WeightFile, device: &Device, name: &str) -> MR<Array> {
    let data = w.f32_tensor(name)?;
    let n = data.len();
    err(Array::from_f32(device, 1, n, &data))
}

fn up_folded(w: &WeightFile, device: &Device, name: &str, cols: usize) -> MR<Array> {
    let data: Vec<f32> = w.f32_tensor(name)?.iter().map(|v| 1.0 + v).collect();
    err(Array::from_f32(device, 1, cols, &data))
}

fn load_layer(
    w: &WeightFile,
    device: &Device,
    prefix: &str,
    idx: usize,
    dims: &TowerDims,
) -> MR<ResidentLayer> {
    let lp = format!("{prefix}layers.{idx}.");
    let linear = w.has(&format!("{lp}linear_attn.in_proj_qkv.weight"));
    let hidden = dims.hidden;
    let (w_qkv, w_z, w_a, w_b, w_out, conv_w, dt_bias, neg_exp_a, norm_w) = if linear {
        let a_log = w.f32_tensor(&format!("{lp}linear_attn.A_log"))?;
        let neg: Vec<f32> = a_log.iter().map(|a| -a.exp()).collect();
        (
            Some(up_lin(w, device, &format!("{lp}linear_attn.in_proj_qkv.weight"), dims.key_heads * dims.key_dim * 3, hidden)?),
            Some(up_lin(w, device, &format!("{lp}linear_attn.in_proj_z.weight"), dims.value_heads * dims.value_dim, hidden)?),
            Some(up(w, device, &format!("{lp}linear_attn.in_proj_a.weight"), dims.value_heads, hidden)?),
            Some(up(w, device, &format!("{lp}linear_attn.in_proj_b.weight"), dims.value_heads, hidden)?),
            Some(up_lin(w, device, &format!("{lp}linear_attn.out_proj.weight"), hidden, dims.value_heads * dims.value_dim)?),
            Some(up(w, device, &format!("{lp}linear_attn.conv1d.weight"), dims.key_heads * dims.key_dim * 3, dims.conv_kernel)?),
            Some(up(w, device, &format!("{lp}linear_attn.dt_bias"), 1, dims.value_heads)?),
            Some(err(Array::from_f32(device, 1, dims.value_heads, &neg))?),
            Some(up(w, device, &format!("{lp}linear_attn.norm.weight"), 1, dims.value_dim)?),
        )
    } else {
        (None, None, None, None, None, None, None, None, None)
    };
    let (w_q, w_k, w_v, w_o, q_norm, k_norm) = if linear {
        (None, None, None, None, None, None)
    } else {
        (
            Some(up_lin(w, device, &format!("{lp}self_attn.q_proj.weight"), dims.heads * dims.head_dim * 2, hidden)?),
            Some(up_lin(w, device, &format!("{lp}self_attn.k_proj.weight"), dims.kv_heads * dims.head_dim, hidden)?),
            Some(up_lin(w, device, &format!("{lp}self_attn.v_proj.weight"), dims.kv_heads * dims.head_dim, hidden)?),
            Some(up_lin(w, device, &format!("{lp}self_attn.o_proj.weight"), hidden, dims.heads * dims.head_dim)?),
            Some(up_folded(w, device, &format!("{lp}self_attn.q_norm.weight"), dims.head_dim)?),
            Some(up_folded(w, device, &format!("{lp}self_attn.k_norm.weight"), dims.head_dim)?),
        )
    };
    let inter = w.shape(&format!("{lp}mlp.gate_proj.weight")).map(|s| s[0]).unwrap_or(0);
    let refiner = if w.has(&format!("{lp}refiner_key")) {
        let (heads, qdim) = if linear {
            (dims.key_heads, dims.key_dim)
        } else {
            (dims.heads, dims.head_dim)
        };
        let keys = up(w, device, &format!("{lp}refiner_key"), 16, heads * qdim)?;
        let values = up(w, device, &format!("{lp}refiner_value"), 16, heads * qdim)?;
        let scale_val = w.f32_tensor(&format!("{lp}refiner_scale"))?[0];
        let scale = err(Array::from_f32(device, 1, heads * qdim, &vec![scale_val; heads * qdim]))?;
        Some((keys, values, scale))
    } else {
        None
    };
    Ok(ResidentLayer {
        linear,
        w_qkv,
        w_z,
        w_a,
        w_b,
        w_out,
        conv_w,
        dt_bias,
        neg_exp_a,
        norm_w,
        w_q,
        w_k,
        w_v,
        w_o,
        q_norm,
        k_norm,
        in_ln: up_folded(w, device, &format!("{lp}input_layernorm.weight"), hidden)?,
        post_ln: up_folded(
            w,
            device,
            &format!("{lp}post_attention_layernorm.weight"),
            hidden,
        )?,
        mlp: GateUp::load(w, device, &lp, inter, hidden)?,
        w_down: up_lin(
            w,
            device,
            &format!("{lp}mlp.down_proj.weight"),
            hidden,
            inter,
        )?,
        refiner,
    })
}

pub struct ResidentTower {
    layers: Vec<ResidentLayer>,
    final_norm: Array,
    dims: TowerDims,
}

impl ResidentTower {
    pub fn load(
        w: &WeightFile,
        device: &Device,
        prefix: &str,
        layer_types: &[String],
        dims: TowerDims,
        final_norm_name: &str,
    ) -> MR<Self> {
        let mut layers = Vec::with_capacity(layer_types.len());
        for idx in 0..layer_types.len() {
            crate::pipeline::check_cancelled()?;
            layers.push(load_layer(w, device, prefix, idx, &dims)?);
        }
        let final_norm = up_folded(w, device, final_norm_name, dims.hidden)?;
        Ok(Self {
            layers,
            final_norm,
            dims,
        })
    }

    fn gdn_sequence(
        &self,
        layer: &ResidentLayer,
        normed: &Array,
        len: usize,
        reverse: bool,
        query_start: usize,
    ) -> MR<(Array, Option<Array>)> {
        let d = &self.dims;
        let w_qkv = layer.w_qkv.as_ref().unwrap();
        let w_z = layer.w_z.as_ref().unwrap();
        let w_a = layer.w_a.as_ref().unwrap();
        let w_b = layer.w_b.as_ref().unwrap();
        let w_out = layer.w_out.as_ref().unwrap();
        // Share the rotated activation between both projections.
        let (qkv_all, z_all) = dit_pair(normed, w_qkv, w_z)?;
        let a_all = err(normed.linear(w_a))?;
        let b_all = err(normed.linear(w_b))?;
        let prof = std::env::var("ACE_DIT_PROFILE").is_ok();
        let t_scan = std::time::Instant::now();
        let (gated_all, queries) = err(qkv_all.gdn_scan_suffix(
            &a_all,
            &b_all,
            &z_all,
            layer.conv_w.as_ref().unwrap(),
            layer.dt_bias.as_ref().unwrap(),
            layer.neg_exp_a.as_ref().unwrap(),
            layer.norm_w.as_ref().unwrap(),
            d.value_heads,
            d.key_dim,
            d.value_dim,
            d.key_heads,
            len,
            reverse,
            query_start,
        ))?;
        if prof {
            eprintln!("[dit-profile] gdn fused scan ({len} rows): {:.3}s", t_scan.elapsed().as_secs_f32());
        }
        let mixed_all = dit_lin(&gated_all, w_out, None)?;
        Ok((mixed_all, queries))
    }

    // RoPE frequencies and positions are invariant across layers and
    // diffusion steps. Keep one table for the entire window.
    fn angles(&self, device: &Device, len: usize) -> MR<Array> {
        let rot_dim = self.dims.head_dim / 4;
        let half = rot_dim / 2;
        let mut angles = vec![0.0; len * half];
        for i in 0..half {
            let freq = 1e7f32.powf(-2.0 * i as f32 / rot_dim as f32);
            for pos in 0..len {
                angles[pos * half + i] = pos as f32 * freq;
            }
        }
        err(Array::from_f32(device, len, half, &angles))
    }

    fn attn_sequence(
        &self,
        layer: &ResidentLayer,
        normed: &Array,
        len: usize,
        angles: &Array,
        causal: bool,
    ) -> MR<(Array, Array)> {
        let d = &self.dims;
        let q = layer.w_q.as_ref().unwrap();
        let k = layer.w_k.as_ref().unwrap();
        let v = layer.w_v.as_ref().unwrap();
        let [q_raw, k_raw, v_raw] = match (q.int8(), k.int8(), v.int8()) {
            (Some(q), Some(k), Some(v)) => err(normed.linear_convrot_group([q, k, v]))?,
            _ => {
                let (key, value) = dit_pair(normed, k, v)?;
                [dit_lin(normed, q, None)?, key, value]
            }
        };
        let (q, k, gate_sig) = if d.head_dim == 256 {
            err(q_raw.decode_qk_256(
                &k_raw,
                layer.q_norm.as_ref().unwrap(),
                layer.k_norm.as_ref().unwrap(),
                angles,
            ))?
        } else {
            let rotate = |x: &Array, gain: &Array, heads| {
                let rows = err(x.reshape(len * heads, d.head_dim))?;
                let norm = err(rows.norm(gain, 1e-6, false))?;
                err(err(norm.reshape(len, heads * d.head_dim))?.rope(heads, angles))
            };
            let (q_split, gate) = err(q_raw.deinterleave_qg(d.heads, d.head_dim))?;
            (
                rotate(&q_split, layer.q_norm.as_ref().unwrap(), d.heads)?,
                rotate(&k_raw, layer.k_norm.as_ref().unwrap(), d.kv_heads)?,
                err(gate.sigmoid())?,
            )
        };
        let attn = err(q.attention(&k, &v_raw, d.heads, d.kv_heads, causal))?;
        let gated = err(attn.mul(&gate_sig))?;
        let mixed = dit_lin(&gated, layer.w_o.as_ref().unwrap(), None)?;
        Ok((mixed, q))
    }

    pub fn forward(
        &self,
        device: &Device,
        seq: &Array,
        len: usize,
        bidirectional: bool,
        audio_start: Option<usize>,
        angles: &Array,
    ) -> MR<Array> {
        let d = &self.dims;
        if audio_start.is_some_and(|start| start > len) {
            return Err("DiT audio suffix starts past the sequence".into());
        }
        let _encoder = device.reuse_compute_encoder();
        let mut hidden = err(seq.reshape(len, d.hidden))?;
        let mut trace = if std::env::var_os("MMH3_ACE_CHECK_LAYERS").is_some() {
            let mut checks = err(FiniteTrace::new(device, 1 + 2 * self.layers.len()))?;
            err(checks.push(&hidden))?;
            Some(checks)
        } else {
            None
        };
        let first = self.layers.first().map_or(&self.final_norm, |l| &l.in_ln);
        let mut normed = err(hidden.norm(first, 1e-6, false))?;
        for (idx, layer) in self.layers.iter().enumerate() {
            crate::pipeline::check_cancelled()?;
            // Only refiner layers consume a second copy of the query.
            // Keep the full sequence in the recurrence and attention.
            let start = audio_start.filter(|_| layer.refiner.is_some()).unwrap_or(len);
            let (mut mixed, query) = if layer.linear {
                let reverse = bidirectional && idx % 2 == 1;
                self.gdn_sequence(layer, &normed, len, reverse, start)?
            } else {
                let (mixed, q) = self.attn_sequence(layer, &normed, len, angles, !bidirectional)?;
                let audio = (start < len)
                    .then(|| err(q.slice(start, len - start, 0, d.heads * d.head_dim)))
                    .transpose()?;
                (mixed, audio)
            };
            if let (Some(q_audio), Some((keys, values, scale))) = (query, &layer.refiner) {
                let q_heads = if layer.linear { d.key_heads } else { d.heads };
                let update = err(q_audio.attention(keys, values, q_heads, q_heads, false))?;
                mixed = err(mixed.add_scaled_suffix(&update, scale))?;
            }
            if let Some(checks) = &mut trace {
                err(checks.push(&mixed))?;
            }
            let (residual, act) = layer.mlp.activate(&hidden, &mixed, &layer.post_ln)?;
            let mlp_out = dit_lin(&act, &layer.w_down, None)?;
            // Fold the next layer's input RMS into this residual write.
            let gain = self.layers.get(idx + 1).map_or(&self.final_norm, |l| &l.in_ln);
            (hidden, normed) = err(residual.add_rms(&mlp_out, gain, 1e-6))?;
            if let Some(checks) = &mut trace {
                err(checks.push(&normed))?;
            }
        }
        if let Some(checks) = trace
            && let Some((slot, i)) = err(checks.finish())?
        {
            let tower = if bidirectional { "diffusion" } else { "text" };
            let stage = if slot == 0 {
                "input".to_string()
            } else {
                let idx = (slot - 1) / 2;
                let op = if slot % 2 == 0 { "MLP+RMS" }
                    else if self.layers[idx].linear { "GDN" } else { "attention" };
                format!("layer {idx} {op}")
            };
            eprintln!("ACE DiT {tower}: first invalid {stage} row {} channel {}", i / d.hidden, i % d.hidden);
        }
        Ok(normed)
    }
}

/// Conditioning weights uploaded once at open (previously re-decoded
/// from BF16 and re-uploaded on every AB3 forward).
struct CondWeights {
    target_w: Array,
    target_b: Array,
    src_w: Array,
    src_b: Array,
    proj_in_w: DitLin,
    proj_in_b: Array,
    music_embed: Array,
    music_proj_w: Array,
    mask_table: Vec<f32>,
    time_table: Vec<f32>,
    prompt_w: DitLin,
    prompt_b: Array,
    lyric_w: DitLin,
    lyric_b: Array,
    vocal: Array,
    proj_out_t: DitLin,
    proj_out_b: Array,
    flow_w: DitLin,
    flow_b: Array,
    time_in: Vec<f32>,
    time_bias: Vec<f32>,
    time_out: Vec<f32>,
    time_out_bias: Vec<f32>,
}

pub(crate) struct WindowCondition {
    source: Array,
    mask: Array,
    position: Array,
    music: Array,
    prefix: Array,
    angles: Array,
}

pub struct DitMetal {
    device: Device,
    cfg: DitConfig,
    text: Option<(WeightFile, ResidentTower, ResidentTower)>,
    tower: ResidentTower,
    cond: CondWeights,
    timesteps: std::sync::Mutex<std::collections::HashMap<u32, Array>>,
}

impl DitMetal {
    pub(crate) fn supports_tensor_ops(&self) -> bool { self.device.supports_tensor_ops() }

    pub fn open(device: Device, weights_path: &std::path::Path, cfg: DitConfig) -> MR<Self> {
        let w = WeightFile::open(weights_path)?;
        let text_dims = TowerDims::text(&cfg);
        let prompt_tower = ResidentTower::load(
            &w,
            &device,
            "prompt_encoder.transformer.",
            &cfg.text_layer_types,
            text_dims,
            "prompt_encoder.norm.weight",
        )?;
        let lyric_tower = ResidentTower::load(
            &w,
            &device,
            "lyrics_encoder.transformer.",
            &cfg.text_layer_types,
            text_dims,
            "lyrics_encoder.norm.weight",
        )?;
        let tower_types: Vec<String> = (0..cfg.tower_layers)
            .map(|i| {
                if i % 4 == 3 {
                    "full_attention".to_owned()
                } else {
                    "linear_attention".to_owned()
                }
            })
            .collect();
        let tower = ResidentTower::load(
            &w,
            &device,
            "model.transformer.",
            &tower_types,
            TowerDims::tower(&cfg),
            "model.final_norm.weight",
        )?;
        let hidden = cfg.tower_hidden_size;
        let upc = |name: &str, rows: usize, cols: usize| -> MR<Array> {
            up(&w, &device, name, rows, cols)
        };
        // proj_out depatch weight: stored [in][out], upload transposed
        // (FP32 path only; the INT8 converter stores the transpose).
        let pw_t: Vec<f32> = if w.is_i8("model.proj_out.weight") {
            Vec::new()
        } else {
            let pw = w.f32_tensor("model.proj_out.weight")?;
            let mut t = vec![0.0f32; pw.len()];
            for i in 0..hidden {
                for o in 0..hidden {
                    t[o * hidden + i] = pw[i * hidden + o];
                }
            }
            t
        };
        let cond = CondWeights {
            target_w: upc("model.target_proj.weight", hidden, 128)?,
            target_b: up_vec(&w, &device, "model.target_proj.bias")?,
            src_w: upc("model.src_proj.weight", hidden, 128)?,
            src_b: up_vec(&w, &device, "model.src_proj.bias")?,
            proj_in_w: up_lin(&w, &device, "model.proj_in.weight", hidden, 4 * hidden)?,
            proj_in_b: up_vec(&w, &device, "model.proj_in.bias")?,
            music_embed: upc("model.embeddings.ace_music_token_embed.weight", 32768, 512)?,
            music_proj_w: upc("model.embeddings.ace_music_token_proj.weight", hidden, 512)?,
            mask_table: w.f32_tensor("model.embeddings.mask_embed.weight")?,
            time_table: w.f32_tensor("model.embeddings.time_embed.weight")?,
            prompt_w: up_lin(&w, &device, "model.prompt_proj.weight", hidden, cfg.text_hidden_size)?,
            prompt_b: up_vec(&w, &device, "model.prompt_proj.bias")?,
            lyric_w: up_lin(&w, &device, "model.lyric_proj.weight", hidden, cfg.text_hidden_size)?,
            lyric_b: up_vec(&w, &device, "model.lyric_proj.bias")?,
            vocal: {
                let v = w.f32_tensor("model.vocal_ref_encoder.null_token")?;
                err(Array::from_f32(&device, 1, hidden, &v[..hidden]))?
            },
            proj_out_t: if w.is_i8("model.proj_out.weight") {
                // Converter stores the quantized transpose directly.
                up_lin(&w, &device, "model.proj_out.weight", hidden, hidden)?
            } else {
                DitLin::F32(err(Array::from_f32(&device, hidden, hidden, &pw_t))?)
            },
            proj_out_b: up_vec(&w, &device, "model.proj_out.bias")?,
            flow_w: up_lin(&w, &device, "model.flow_head.weight", 128, hidden)?,
            flow_b: up_vec(&w, &device, "model.flow_head.bias")?,
            time_in: w.f32_tensor("model.t_embed.mlp.0.weight")?,
            time_bias: w.f32_tensor("model.t_embed.mlp.0.bias")?,
            time_out: w.f32_tensor("model.t_embed.mlp.2.weight")?,
            time_out_bias: w.f32_tensor("model.t_embed.mlp.2.bias")?,
        };
        Ok(Self {
            device,
            cfg,
            text: Some((w, prompt_tower, lyric_tower)),
            tower,
            cond,
            timesteps: Default::default(),
        })
    }

    pub(crate) fn release_text_towers(&mut self) {
        self.text.take();
    }

    pub fn encode_text(
        &self,
        which: u8, // 0=prompt, 1=lyric
        token_ids: &[u64],
    ) -> MR<Vec<f32>> {
        let (w, prompt_tower, lyric_tower) = self.text.as_ref().ok_or("text towers released")?;
        let dims = TowerDims::text(&self.cfg);
        let prefix = if which == 0 { "prompt_encoder." } else { "lyrics_encoder." };
        let table = format!("{prefix}embed_tokens.weight");
        let mut host = Vec::with_capacity(token_ids.len() * dims.hidden);
        for &id in token_ids {
            host.extend(w.bf16_row(&table, id as usize, dims.hidden)?);
        }
        let tower = if which == 0 {
            prompt_tower
        } else {
            lyric_tower
        };
        let stage = if which == 0 {
            "DiT prompt"
        } else {
            "DiT lyrics"
        };
        crate::pipeline::finite_readback(&self.device, stage, |_| {
            let seq = err(Array::from_f32(
                &self.device,
                token_ids.len(),
                dims.hidden,
                &host,
            ))?;
            let angles = tower.angles(&self.device, token_ids.len())?;
            let out = tower.forward(&self.device, &seq, token_ids.len(), false, None, &angles)?;
            err(out.to_f32())
        })
    }

    fn lin(x: &Array, w: &Array, b: &Array) -> MR<Array> {
        let y = err(x.linear(w))?;
        err(y.add(b))
    }

    pub fn forward(
        &self,
        value: &[f32],
        source: &[f32],
        chunk_mask: &[u64],
        music_codes: &[u64],
        time: f32,
        prompt: &[f32],
        lyric: &[f32],
    ) -> MR<Vec<f32>> {
        let prepare = || self.prepare_window(source, chunk_mask, music_codes, prompt, lyric);
        self.predict(&mut prepare()?, value, time, prepare)
    }

    pub(crate) fn prepare_window(
        &self,
        source: &[f32],
        chunk_mask: &[u64],
        music_codes: &[u64],
        prompt: &[f32],
        lyric: &[f32],
    ) -> MR<WindowCondition> {
        let cond = &self.cond;
        let hidden = self.cfg.tower_hidden_size;
        let frames = music_codes.len();
        let prompt_len = prompt.len() / self.cfg.text_hidden_size;
        let lyric_len = lyric.len() / self.cfg.text_hidden_size;

        let source_t = err(Array::from_f32(&self.device, frames, 128, source))?;
        let src_emb = Self::lin(&source_t, &cond.src_w, &cond.src_b)?;

        let time_rows = cond.time_table.len() / hidden;
        let mut mask_host = vec![0.0f32; frames * hidden];
        let mut time_host = vec![0.0f32; frames * hidden];
        for i in 0..frames {
            let m = chunk_mask[i] as usize;
            mask_host[i * hidden..(i + 1) * hidden]
                .copy_from_slice(&cond.mask_table[m * hidden..(m + 1) * hidden]);
            let tidx = if i % 5 == 0 {
                ((i / 5 + 1).min(time_rows - 1)) * hidden
            } else {
                0
            };
            time_host[i * hidden..(i + 1) * hidden]
                .copy_from_slice(&cond.time_table[tidx..tidx + hidden]);
        }
        let mask_t = err(Array::from_f32(&self.device, frames, hidden, &mask_host))?;
        let time_emb_t = err(Array::from_f32(&self.device, frames, hidden, &time_host))?;
        // Music token embedding (GPU gather) + projection.
        let code_idx: Vec<u32> = music_codes.iter().map(|&c| c as u32).collect();
        let music_t = err(cond.music_embed.gather_rows(&code_idx))?;
        let music_h = err(music_t.linear(&cond.music_proj_w))?;

        let prompt_t = err(Array::from_f32(&self.device, prompt_len, self.cfg.text_hidden_size, prompt))?;
        let prompt_h = dit_lin(&prompt_t, &cond.prompt_w, Some(&cond.prompt_b))?;
        let lyric_t = err(Array::from_f32(&self.device, lyric_len, self.cfg.text_hidden_size, lyric))?;
        let lyric_h = dit_lin(&lyric_t, &cond.lyric_w, Some(&cond.lyric_b))?;
        let total = prompt_len + lyric_len + 2 + frames;
        Ok(WindowCondition {
            angles: self.tower.angles(&self.device, total)?,
            source: src_emb,
            mask: mask_t,
            position: time_emb_t,
            music: music_h,
            prefix: err(Array::concat(&[prompt_h, lyric_h, cond.vocal.clone()], false))?,
        })
    }

    // The schedule repeats across windows. Cache only exact timestep bits
    // for this model, with a fixed bound even for custom schedules.
    fn time_embedding(&self, time: f32) -> MR<Array> {
        let key = time.to_bits();
        let cache = || self.timesteps.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(t) = cache().get(&key) {
            return Ok(t.clone());
        }
        let cond = &self.cond;
        let t_freq = timestep_embedding(time, 256);
        let t0 = matvec(&cond.time_in, &t_freq);
        let t_act: Vec<f32> = t0
            .iter()
            .zip(&cond.time_bias)
            .map(|(v, b)| crate::cpu_ops::silu(v + b))
            .collect();
        let mut t_h = matvec(&cond.time_out, &t_act);
        for (v, b) in t_h.iter_mut().zip(&cond.time_out_bias) {
            *v += b;
        }
        let t = err(Array::from_f32(&self.device, 1, self.cfg.tower_hidden_size, &t_h))?;
        let mut entries = cache();
        if entries.len() < 64 {
            entries.insert(key, t.clone());
        }
        Ok(t)
    }

    pub(crate) fn predict(
        &self,
        window: &mut WindowCondition,
        value: &[f32],
        time: f32,
        prepare: impl Fn() -> MR<WindowCondition>,
    ) -> MR<Vec<f32>> {
        if !time.is_finite() || value.iter().any(|v| !v.is_finite()) {
            return Err("non-finite DiT sampler input".into());
        }
        crate::pipeline::finite_readback(&self.device, "DiT prediction", |retry| {
            // The projected music and prefix are GPU results too. Do not
            // carry a suspect projection into the retry or the next step.
            if retry {
                *window = prepare()?;
            }
            self.predict_once(window, value, time)
        })
    }

    fn predict_once(
        &self,
        window: &WindowCondition,
        value: &[f32],
        time: f32,
    ) -> MR<Vec<f32>> {
        let cond = &self.cond;
        let hidden = self.cfg.tower_hidden_size;
        let frames = window.music.shape()[0];
        let value_t = err(Array::from_f32(&self.device, frames, 128, value))?;
        let target_emb = Self::lin(&value_t, &cond.target_w, &cond.target_b)?;
        let audio4 = err(Array::concat(
            &[
                target_emb,
                window.source.clone(),
                window.mask.clone(),
                window.position.clone(),
            ],
            true,
        ))?;
        let input = dit_lin(&audio4, &cond.proj_in_w, Some(&cond.proj_in_b))?;
        let time_t = self.time_embedding(time)?;
        let audio_start = window.prefix.shape()[0] + 1;
        let packed = err(input.dit_pack(&window.prefix, &time_t, &window.music))?;
        let total = audio_start + frames;
        let out = self.tower.forward(
            &self.device,
            &packed,
            total,
            true,
            Some(audio_start),
            &window.angles,
        )?;
        let audio_rows = err(out.slice(audio_start, frames, 0, hidden))?;
        let depatch = dit_lin(&audio_rows, &cond.proj_out_t, Some(&cond.proj_out_b))?;
        let flow = dit_lin(&depatch, &cond.flow_w, Some(&cond.flow_b))?;
        err(flow.to_f32())
    }
}
