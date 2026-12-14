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
use mmh3_metal::Device;

type MR<T> = Result<T, String>;

fn err<T>(r: mmh3_metal::Result<T>) -> MR<T> {
    r.map_err(|e| e.to_string())
}

struct ResidentLayer {
    linear: bool,
    w_qkv: Option<Array>,
    w_z: Option<Array>,
    w_a: Option<Array>,
    w_b: Option<Array>,
    w_out: Option<Array>,
    conv_w: Option<Array>,
    dt_bias: Option<Array>,
    neg_exp_a: Option<Array>,
    norm_w: Option<Array>,
    w_q: Option<Array>,
    w_k: Option<Array>,
    w_v: Option<Array>,
    w_o: Option<Array>,
    q_norm: Option<Array>,
    k_norm: Option<Array>,
    in_ln: Array,
    post_ln: Array,
    w_gate: Array,
    w_up: Array,
    w_down: Array,
    refiner: Option<(Array, Array, Array)>, // keys, values, scale[1,hd]
}

fn up(w: &WeightFile, device: &Device, name: &str, rows: usize, cols: usize) -> MR<Array> {
    let data = w.f32_tensor(name)?;
    if data.len() != rows * cols {
        return Err(format!("{name}: {} elements, expected {rows}x{cols}", data.len()));
    }
    err(Array::from_f32(device, rows, cols, &data))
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
            Some(up(w, device, &format!("{lp}linear_attn.in_proj_qkv.weight"), dims.key_heads * dims.key_dim * 3, hidden)?),
            Some(up(w, device, &format!("{lp}linear_attn.in_proj_z.weight"), dims.value_heads * dims.value_dim, hidden)?),
            Some(up(w, device, &format!("{lp}linear_attn.in_proj_a.weight"), dims.value_heads, hidden)?),
            Some(up(w, device, &format!("{lp}linear_attn.in_proj_b.weight"), dims.value_heads, hidden)?),
            Some(up(w, device, &format!("{lp}linear_attn.out_proj.weight"), hidden, dims.value_heads * dims.value_dim)?),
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
            Some(up(w, device, &format!("{lp}self_attn.q_proj.weight"), dims.heads * dims.head_dim * 2, hidden)?),
            Some(up(w, device, &format!("{lp}self_attn.k_proj.weight"), dims.kv_heads * dims.head_dim, hidden)?),
            Some(up(w, device, &format!("{lp}self_attn.v_proj.weight"), dims.kv_heads * dims.head_dim, hidden)?),
            Some(up(w, device, &format!("{lp}self_attn.o_proj.weight"), hidden, dims.heads * dims.head_dim)?),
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
        w_gate: up(w, device, &format!("{lp}mlp.gate_proj.weight"), inter, hidden)?,
        w_up: up(w, device, &format!("{lp}mlp.up_proj.weight"), inter, hidden)?,
        w_down: up(w, device, &format!("{lp}mlp.down_proj.weight"), hidden, inter)?,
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
        for pos in order {
            let x = err(normed.slice(pos, 1, 0, d.hidden))?;
            let qkv = err(x.linear(w_qkv))?;
            let z = err(x.linear(w_z))?;
            let a = err(x.linear(w_a))?;
            let b = err(x.linear(w_b))?;
            let mixed = err(qkv.conv1d_step(&conv_state, layer.conv_w.as_ref().unwrap()))?;
            q_out[pos] = Some(err(mixed.slice(0, 1, 0, d.key_heads * d.key_dim))?);
            let (q, k, v) = err(mixed.expand_qkv(d.key_heads, d.value_heads, d.key_dim, d.value_dim))?;
            let a_dt = err(a.add(layer.dt_bias.as_ref().unwrap()))?;
            let sp = err(a_dt.softplus())?;
            let g = err(sp.mul(layer.neg_exp_a.as_ref().unwrap()))?;
            let beta = err(b.sigmoid())?;
            let o = err(state.delta_step(&q, &k, &v, &g, &beta, d.value_heads, d.key_dim, d.value_dim))?;
            let normed_o = err(o.norm(layer.norm_w.as_ref().unwrap(), 1e-6, false))?;
            let z_reshaped = err(z.reshape(d.value_heads, d.value_dim))?;
            let silu_z = err(z_reshaped.unary(1, 1.0))?;
            let gated = err(normed_o.mul(&silu_z))?;
            let gated_flat = err(gated.reshape(1, d.value_heads * d.value_dim))?;
            let y = err(gated_flat.linear(w_out))?;
            out_rows[pos] = Some(y);
        }
        for slot in out_rows {
            rows.push(slot.unwrap());
        }
        for slot in q_out {
            q_rows.push(slot.unwrap());
        }
        let mixed_all = if len == 1 {
            rows.into_iter().next().unwrap()
        } else {
            err(Array::concat(&rows, false))?
        };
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
        let q_raw = err(normed.linear(layer.w_q.as_ref().unwrap()))?;
        let k_raw = err(normed.linear(layer.w_k.as_ref().unwrap()))?;
        let v_raw = err(normed.linear(layer.w_v.as_ref().unwrap()))?;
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
        let mixed = err(gated.linear(layer.w_o.as_ref().unwrap()))?;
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
            let gate = err(normed2.linear(&layer.w_gate))?;
            let up = err(normed2.linear(&layer.w_up))?;
            let both = err(Array::concat(&[gate, up], true))?;
            let act = err(both.swiglu())?;
            let mlp_out = err(act.linear(&layer.w_down))?;
            hidden = err(hidden.add(&mlp_out))?;
        }
        err(hidden.norm(&self.final_norm, 1e-6, false))
    }
}

pub struct DitMetal {
    device: Device,
    cfg: DitConfig,
    w: WeightFile,
    prompt_tower: ResidentTower,
    lyric_tower: ResidentTower,
    tower: ResidentTower,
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
        Ok(Self {
            device,
            cfg,
            w,
            prompt_tower,
            lyric_tower,
            tower,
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

    fn linear_host(
        &self,
        name_prefix: &str,
        rows: &[f32],
        in_dim: usize,
        out_dim: usize,
    ) -> MR<Array> {
        let weight = self.w.f32_tensor(&format!("{name_prefix}.weight"))?;
        let weight_t = err(Array::from_f32(&self.device, out_dim, in_dim, &weight))?;
        let bias = if self.w.has(&format!("{name_prefix}.bias")) {
            Some(self.w.f32_tensor(&format!("{name_prefix}.bias"))?)
        } else {
            None
        };
        let n = rows.len() / in_dim;
        let x = err(Array::from_f32(&self.device, n, in_dim, rows))?;
        let y = err(x.linear(&weight_t))?;
        match bias {
            Some(b) => {
                let bt = err(Array::from_f32(&self.device, 1, out_dim, &b))?;
                err(y.add(&bt))
            }
            None => Ok(y),
        }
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
        let hidden = self.cfg.tower_hidden_size;
        let frames = music_codes.len();
        let prompt_len = prompt.len() / self.cfg.text_hidden_size;
        let lyric_len = lyric.len() / self.cfg.text_hidden_size;

        let target_emb = self.linear_host("model.target_proj", value, 128, hidden)?;
        let src_emb = self.linear_host("model.src_proj", source, 128, hidden)?;
        let mask_table = w.f32_tensor("model.embeddings.mask_embed.weight")?;
        let time_table = w.f32_tensor("model.embeddings.time_embed.weight")?;
        let time_rows = time_table.len() / hidden;
        let mut audio4_host = vec![0.0f32; frames * 4 * hidden];
        let trows = err(target_emb.to_f32())?;
        let srows = err(src_emb.to_f32())?;
        for i in 0..frames {
            let base = i * 4 * hidden;
            audio4_host[base..base + hidden].copy_from_slice(&trows[i * hidden..(i + 1) * hidden]);
            audio4_host[base + hidden..base + 2 * hidden]
                .copy_from_slice(&srows[i * hidden..(i + 1) * hidden]);
            let m = chunk_mask[i] as usize;
            audio4_host[base + 2 * hidden..base + 3 * hidden]
                .copy_from_slice(&mask_table[m * hidden..(m + 1) * hidden]);
            let tidx = if i % 5 == 0 {
                ((i / 5 + 1).min(time_rows - 1)) * hidden
            } else {
                0
            };
            audio4_host[base + 3 * hidden..base + 4 * hidden]
                .copy_from_slice(&time_table[tidx..tidx + hidden]);
        }
        let audio4 = err(Array::from_f32(&self.device, frames, 4 * hidden, &audio4_host))?;
        let proj_in_w = w.f32_tensor("model.proj_in.weight")?;
        let proj_in_t = err(Array::from_f32(&self.device, hidden, 4 * hidden, &proj_in_w))?;
        let proj_in_b = w.f32_tensor("model.proj_in.bias")?;
        let proj_in_bt = err(Array::from_f32(&self.device, 1, hidden, &proj_in_b))?;
        let mut audio_h = err(audio4.linear(&proj_in_t))?;
        audio_h = err(audio_h.add(&proj_in_bt))?;

        // Music token embedding + projection, added to audio rows.
        let music_embed = w.f32_tensor("model.embeddings.ace_music_token_embed.weight")?;
        let music_width = music_embed.len() / 32768;
        let mut music_host = Vec::with_capacity(frames * music_width);
        for &code in music_codes {
            let c = code as usize;
            music_host.extend_from_slice(&music_embed[c * music_width..(c + 1) * music_width]);
        }
        let music_t = err(Array::from_f32(&self.device, frames, music_width, &music_host))?;
        let music_proj_w = w.f32_tensor("model.embeddings.ace_music_token_proj.weight")?;
        let music_proj_t = err(Array::from_f32(&self.device, hidden, music_width, &music_proj_w))?;
        let music_h = err(music_t.linear(&music_proj_t))?;
        audio_h = err(audio_h.add(&music_h))?;

        let prompt_h = self.linear_host("model.prompt_proj", prompt, self.cfg.text_hidden_size, hidden)?;
        let lyric_h = self.linear_host("model.lyric_proj", lyric, self.cfg.text_hidden_size, hidden)?;
        let vocal = w.f32_tensor("model.vocal_ref_encoder.null_token")?;
        let vocal_t = err(Array::from_f32(&self.device, 1, hidden, &vocal[..hidden]))?;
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
            &[prompt_h, lyric_h, vocal_t, time_t, audio_h],
            false,
        ))?;
        let total = audio_start + frames;
        let out = self
            .tower
            .forward(&self.device, &packed, total, true, Some(audio_start))?;
        let audio_rows = err(out.slice(audio_start, frames, 0, hidden))?;

        // Depatch: F.linear(x, proj_out.weight[:,:,0].T) — upload transposed.
        let pw = w.f32_tensor("model.proj_out.weight")?; // [in][out] flattened
        let mut pw_t = vec![0.0f32; pw.len()];
        for i in 0..hidden {
            for o in 0..hidden {
                pw_t[o * hidden + i] = pw[i * hidden + o];
            }
        }
        let pw_t_arr = err(Array::from_f32(&self.device, hidden, hidden, &pw_t))?;
        let depatch0 = err(audio_rows.linear(&pw_t_arr))?;
        let pb = w.f32_tensor("model.proj_out.bias")?;
        let pb_t = err(Array::from_f32(&self.device, 1, hidden, &pb))?;
        let depatch = err(depatch0.add(&pb_t))?;
        let flow = self.linear_host_on_array("model.flow_head", &depatch, hidden)?;
        err(flow.to_f32())
    }

    fn linear_host_on_array(
        &self,
        name_prefix: &str,
        x: &Array,
        in_dim: usize,
    ) -> MR<Array> {
        let weight = self.w.f32_tensor(&format!("{name_prefix}.weight"))?;
        let out_dim = weight.len() / in_dim;
        let wt = err(Array::from_f32(&self.device, out_dim, in_dim, &weight))?;
        let y = err(x.linear(&wt))?;
        if self.w.has(&format!("{name_prefix}.bias")) {
            let b = self.w.f32_tensor(&format!("{name_prefix}.bias"))?;
            let bt = err(Array::from_f32(&self.device, 1, out_dim, &b))?;
            err(y.add(&bt))
        } else {
            Ok(y)
        }
    }
}
