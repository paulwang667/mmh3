//! Metal DiT: causal text encoders + bidirectional tower with
//! refiner reads (layers 18..24), assembled from mmh3-metal ops.
//! GDN sequence scans loop the single-token kernels (`conv1d_step` +
//! `expand_qkv` + `delta_step`) position by position — correct, not
//! yet chunk-optimised.

#![cfg(target_os = "macos")]

use crate::config::DitConfig;
use crate::cpu_ops::matvec;
use crate::dit_cpu::{timestep_embedding, TowerDims};
use crate::weights::WeightFile;
use mmh3_metal::ops::Array;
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
    w_gate: DitLin,
    w_up: DitLin,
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

fn up_lin(w: &WeightFile, device: &Device, name: &str, rows: usize, cols: usize) -> MR<DitLin> {
    if w.is_i8(name) {
        let bytes = w.i8_bytes(name)?;
        if bytes.len() != rows * cols {
            return Err(format!("{name}: {} int8 bytes, expected {rows}x{cols}", bytes.len()));
        }
        let buf = err(device.buffer_from_bytes(&bytes))?;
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
        post_ln: up_folded(w, device, &format!("{lp}post_attention_layernorm.weight"), hidden)?,
        w_gate: up_lin(w, device, &format!("{lp}mlp.gate_proj.weight"), inter, hidden)?,
        w_up: up_lin(w, device, &format!("{lp}mlp.up_proj.weight"), inter, hidden)?,
        w_down: up_lin(w, device, &format!("{lp}mlp.down_proj.weight"), hidden, inter)?,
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
        device: &Device,
    ) -> MR<(Array, Array)> {
        let d = &self.dims;
        let channels = d.key_heads * d.key_dim * 3;
        let state = err(Array::zeros(device, 1, d.value_heads * d.key_dim * d.value_dim))?;
        let conv_state = err(Array::zeros(device, channels, d.conv_kernel - 1))?;
        let mut rows: Vec<Array> = Vec::with_capacity(len);
        let mut q_rows: Vec<Array> = Vec::with_capacity(len);
        let order: Vec<usize> = if reverse {
            (0..len).rev().collect()
        } else {
            (0..len).collect()
        };
        // Outputs indexed by original position.
        let mut out_rows: Vec<Option<Array>> = (0..len).map(|_| None).collect();
        let mut q_out: Vec<Option<Array>> = (0..len).map(|_| None).collect();
        let w_qkv = layer.w_qkv.as_ref().unwrap();
        let w_z = layer.w_z.as_ref().unwrap();
        let w_a = layer.w_a.as_ref().unwrap();
        let w_b = layer.w_b.as_ref().unwrap();
        let w_out = layer.w_out.as_ref().unwrap();
        // Batched projections for the whole sequence; only the
        // recurrent conv/delta steps run per position.
        let qkv_all = dit_lin(normed, w_qkv, None)?;
        let z_all = dit_lin(normed, w_z, None)?;
        let a_all = err(normed.linear(w_a))?;
        let b_all = err(normed.linear(w_b))?;
        for pos in order {
            let qkv = err(qkv_all.slice(pos, 1, 0, channels))?;
            let mixed = err(qkv.conv1d_step(&conv_state, layer.conv_w.as_ref().unwrap()))?;
            q_out[pos] = Some(err(mixed.slice(0, 1, 0, d.key_heads * d.key_dim))?);
            let (q, k, v) = err(mixed.expand_qkv(d.key_heads, d.value_heads, d.key_dim, d.value_dim))?;
            let a = err(a_all.slice(pos, 1, 0, d.value_heads))?;
            let b = err(b_all.slice(pos, 1, 0, d.value_heads))?;
            let a_dt = err(a.add(layer.dt_bias.as_ref().unwrap()))?;
            let sp = err(a_dt.softplus())?;
            let g = err(sp.mul(layer.neg_exp_a.as_ref().unwrap()))?;
            let beta = err(b.sigmoid())?;
            let o = err(state.delta_step(&q, &k, &v, &g, &beta, d.value_heads, d.key_dim, d.value_dim))?;
            let normed_o = err(o.norm(layer.norm_w.as_ref().unwrap(), 1e-6, false))?;
            let z = err(z_all.slice(pos, 1, 0, d.value_heads * d.value_dim))?;
            let z_reshaped = err(z.reshape(d.value_heads, d.value_dim))?;
            let silu_z = err(z_reshaped.unary(1, 1.0))?;
            let gated = err(normed_o.mul(&silu_z))?;
            out_rows[pos] = Some(err(gated.reshape(1, d.value_heads * d.value_dim))?);
        }
        for slot in out_rows {
            rows.push(slot.unwrap());
        }
        for slot in q_out {
            q_rows.push(slot.unwrap());
        }
        let gated_all = if len == 1 {
            rows.into_iter().next().unwrap()
        } else {
            err(Array::concat(&rows, false))?
        };
        let mixed_all = dit_lin(&gated_all, w_out, None)?;
        let q_all = if len == 1 {
            q_rows.into_iter().next().unwrap()
        } else {
            err(Array::concat(&q_rows, false))?
        };
        Ok((mixed_all, q_all))
    }

    fn attn_sequence(
        &self,
        layer: &ResidentLayer,
        normed: &Array,
        len: usize,
        device: &Device,
        causal: bool,
    ) -> MR<(Array, Array)> {
        let d = &self.dims;
        let q_raw = dit_lin(normed, layer.w_q.as_ref().unwrap(), None)?;
        let k_raw = dit_lin(normed, layer.w_k.as_ref().unwrap(), None)?;
        let v_raw = dit_lin(normed, layer.w_v.as_ref().unwrap(), None)?;
        let (q_split, gate) = err(q_raw.deinterleave_qg(d.heads, d.head_dim))?;
        let q_reshaped = err(q_split.reshape(len * d.heads, d.head_dim))?;
        let q_normed = err(q_reshaped.norm(layer.q_norm.as_ref().unwrap(), 1e-6, false))?;
        let q_flat = err(q_normed.reshape(len, d.heads * d.head_dim))?;
        let rot_dim = d.head_dim / 4;
        let mut angles = vec![0.0f32; len * (rot_dim / 2)];
        for pos in 0..len {
            for i in 0..rot_dim / 2 {
                let freq = 1e7f32.powf(-2.0 * i as f32 / rot_dim as f32);
                angles[pos * (rot_dim / 2) + i] = pos as f32 * freq;
            }
        }
        let angles_t = err(Array::from_f32(device, len, rot_dim / 2, &angles))?;
        let q = err(q_flat.rope(d.heads, &angles_t))?;
        let k_reshaped = err(k_raw.reshape(len * d.kv_heads, d.head_dim))?;
        let k_normed = err(k_reshaped.norm(layer.k_norm.as_ref().unwrap(), 1e-6, false))?;
        let k_flat = err(k_normed.reshape(len, d.kv_heads * d.head_dim))?;
        let k = err(k_flat.rope(d.kv_heads, &angles_t))?;
        let attn = err(q.attention(&k, &v_raw, d.heads, d.kv_heads, causal))?;
        let gate_sig = err(gate.sigmoid())?;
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
    ) -> MR<Array> {
        let d = &self.dims;
        let mut hidden = err(seq.reshape(len, d.hidden))?;
        for (idx, layer) in self.layers.iter().enumerate() {
            let normed = err(hidden.norm(&layer.in_ln, 1e-6, false))?;
            let (mut mixed, query) = if layer.linear {
                let reverse = bidirectional && idx % 2 == 1;
                self.gdn_sequence(layer, &normed, len, reverse, device)?
            } else {
                self.attn_sequence(layer, &normed, len, device, !bidirectional)?
            };
            if let (Some(start), Some((keys, values, scale))) = (audio_start, &layer.refiner) {
                let (q_heads, q_dim) = if layer.linear {
                    (d.key_heads, d.key_dim)
                } else {
                    (d.heads, d.head_dim)
                };
                let q_audio = err(query.slice(start, len - start, 0, q_heads * q_dim))?;
                let update = err(q_audio.attention(keys, values, q_heads, q_heads, false))?;
                let update_scaled = err(update.mul(scale))?;
                let zeros = err(Array::zeros(device, start, q_heads * q_dim))?;
                let full = err(Array::concat(&[zeros, update_scaled], false))?;
                // full has heads*q_dim cols; mixed rows are hidden wide
                // (equal for both tower kinds in this checkpoint).
                mixed = err(mixed.add(&full))?;
            }
            hidden = err(hidden.add(&mixed))?;
            let normed2 = err(hidden.norm(&layer.post_ln, 1e-6, false))?;
            let gate = dit_lin(&normed2, &layer.w_gate, None)?;
            let up = dit_lin(&normed2, &layer.w_up, None)?;
            let both = err(Array::concat(&[gate, up], true))?;
            let act = err(both.swiglu())?;
            let mlp_out = dit_lin(&act, &layer.w_down, None)?;
            hidden = err(hidden.add(&mlp_out))?;
        }
        err(hidden.norm(&self.final_norm, 1e-6, false))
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
}

pub struct DitMetal {
    device: Device,
    cfg: DitConfig,
    w: WeightFile,
    prompt_tower: ResidentTower,
    lyric_tower: ResidentTower,
    tower: ResidentTower,
    cond: CondWeights,
}

impl DitMetal {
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
        };
        Ok(Self {
            device,
            cfg,
            w,
            prompt_tower,
            lyric_tower,
            tower,
            cond,
        })
    }

    pub fn encode_text(
        &self,
        which: u8, // 0=prompt, 1=lyric
        token_ids: &[u64],
    ) -> MR<Vec<f32>> {
        let dims = TowerDims::text(&self.cfg);
        let prefix = if which == 0 { "prompt_encoder." } else { "lyrics_encoder." };
        let table = format!("{prefix}embed_tokens.weight");
        let mut host = Vec::with_capacity(token_ids.len() * dims.hidden);
        for &id in token_ids {
            host.extend(self.w.bf16_row(&table, id as usize, dims.hidden)?);
        }
        let seq = err(Array::from_f32(&self.device, token_ids.len(), dims.hidden, &host))?;
        let tower = if which == 0 {
            &self.prompt_tower
        } else {
            &self.lyric_tower
        };
        let out = tower.forward(&self.device, &seq, token_ids.len(), false, None)?;
        err(out.to_f32())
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
        let w = &self.w;
        let cond = &self.cond;
        let hidden = self.cfg.tower_hidden_size;
        let frames = music_codes.len();
        let prompt_len = prompt.len() / self.cfg.text_hidden_size;
        let lyric_len = lyric.len() / self.cfg.text_hidden_size;

        let value_t = err(Array::from_f32(&self.device, frames, 128, value))?;
        let target_emb = Self::lin(&value_t, &cond.target_w, &cond.target_b)?;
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
        let audio4 = err(Array::concat(&[target_emb, src_emb, mask_t, time_emb_t], true))?;
        let mut audio_h = dit_lin(&audio4, &cond.proj_in_w, Some(&cond.proj_in_b))?;

        // Music token embedding (GPU gather) + projection.
        let code_idx: Vec<u32> = music_codes.iter().map(|&c| c as u32).collect();
        let music_t = err(cond.music_embed.gather_rows(&code_idx))?;
        let music_h = err(music_t.linear(&cond.music_proj_w))?;
        audio_h = err(audio_h.add(&music_h))?;

        let prompt_t = err(Array::from_f32(&self.device, prompt_len, self.cfg.text_hidden_size, prompt))?;
        let prompt_h = dit_lin(&prompt_t, &cond.prompt_w, Some(&cond.prompt_b))?;
        let lyric_t = err(Array::from_f32(&self.device, lyric_len, self.cfg.text_hidden_size, lyric))?;
        let lyric_h = dit_lin(&lyric_t, &cond.lyric_w, Some(&cond.lyric_b))?;
        // t_embed on host (tiny).
        let t_freq = timestep_embedding(time, 256);
        let t0 = matvec(&w.f32_tensor("model.t_embed.mlp.0.weight")?, &t_freq);
        let t_b0 = w.f32_tensor("model.t_embed.mlp.0.bias")?;
        let t_act: Vec<f32> = t0
            .iter()
            .zip(&t_b0)
            .map(|(v, b)| crate::cpu_ops::silu(v + b))
            .collect();
        let mut t_h = matvec(&w.f32_tensor("model.t_embed.mlp.2.weight")?, &t_act);
        let t_b2 = w.f32_tensor("model.t_embed.mlp.2.bias")?;
        for (v, b) in t_h.iter_mut().zip(&t_b2) {
            *v += b;
        }
        let time_t = err(Array::from_f32(&self.device, 1, hidden, &t_h))?;

        let audio_start = prompt_len + lyric_len + 2;
        let packed = err(Array::concat(
            &[prompt_h, lyric_h, cond.vocal.clone(), time_t, audio_h],
            false,
        ))?;
        let total = audio_start + frames;
        let out = self
            .tower
            .forward(&self.device, &packed, total, true, Some(audio_start))?;
        let audio_rows = err(out.slice(audio_start, frames, 0, hidden))?;
        let depatch = dit_lin(&audio_rows, &cond.proj_out_t, Some(&cond.proj_out_b))?;
        let flow = dit_lin(&depatch, &cond.flow_w, Some(&cond.flow_b))?;
        err(flow.to_f32())
    }
}
