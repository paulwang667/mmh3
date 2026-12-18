//! CPU reference for the ACE DiT: causal text encoders, the
//! bidirectional tower with refiner reads on layers 18..24, the
//! FlowText2Music step, flow samplers (Euler/AB3), and Threefry
//! seeded noise. Semantics follow `ace-music/P2_DIT_SPEC.md`.

use crate::config::DitConfig;
use crate::cpu_ops::{
    apply_rope_partial, matvec, rms_norm, rms_norm_direct, sigmoid, silu, softmax_in_place,
};
use crate::weights::WeightFile;
use std::path::Path;

const EPS: f32 = 1e-6;

#[derive(Clone, Copy, Debug)]
pub struct TowerDims {
    pub hidden: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub key_heads: usize,
    pub value_heads: usize,
    pub key_dim: usize,
    pub value_dim: usize,
    pub conv_kernel: usize,
}

impl TowerDims {
    pub fn tower(cfg: &DitConfig) -> Self {
        Self {
            hidden: cfg.tower_hidden_size,
            heads: cfg.tower_num_attention_heads,
            kv_heads: cfg.tower_num_key_value_heads,
            head_dim: cfg.tower_head_dim,
            key_heads: cfg.tower_linear_num_key_heads,
            value_heads: cfg.tower_linear_num_value_heads,
            key_dim: cfg.tower_linear_key_head_dim,
            value_dim: cfg.tower_linear_value_head_dim,
            conv_kernel: cfg.tower_linear_conv_kernel_dim,
        }
    }

    pub fn text(cfg: &DitConfig) -> Self {
        Self {
            hidden: cfg.text_hidden_size,
            heads: cfg.text_num_attention_heads,
            kv_heads: cfg.text_num_key_value_heads,
            head_dim: cfg.text_head_dim,
            key_heads: cfg.text_linear_num_key_heads,
            value_heads: cfg.text_linear_num_value_heads,
            key_dim: cfg.text_linear_key_head_dim,
            value_dim: cfg.text_linear_value_head_dim,
            conv_kernel: cfg.text_linear_conv_kernel_dim,
        }
    }
}

fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}

fn norm_rows(seq: &[f32], len: usize, hidden: usize, weight: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; seq.len()];
    for i in 0..len {
        let r = rms_norm(&seq[i * hidden..(i + 1) * hidden], weight, EPS);
        out[i * hidden..(i + 1) * hidden].copy_from_slice(&r);
    }
    out
}

fn linear_rows(w: &WeightFile, weight_name: &str, rows: &[f32], in_dim: usize, bias: Option<&[f32]>) -> Result<Vec<f32>, String> {
    let weight = w.f32_tensor(weight_name)?;
    let mut out = Vec::new();
    for row in rows.chunks_exact(in_dim) {
        let mut y = matvec(&weight, row);
        if let Some(b) = bias {
            for (v, b) in y.iter_mut().zip(b) {
                *v += b;
            }
        }
        out.extend(y);
    }
    Ok(out)
}

fn linear_rows_named(w: &WeightFile, prefix: &str, rows: &[f32], in_dim: usize) -> Result<Vec<f32>, String> {
    let weight_name = format!("{prefix}weight");
    let bias = if w.has(&format!("{prefix}bias")) {
        Some(w.f32_tensor(&format!("{prefix}bias"))?)
    } else {
        None
    };
    linear_rows(w, &weight_name, rows, in_dim, bias.as_deref())
}

/// GatedDeltaNet over a full sequence. `reverse` runs the scan
/// backwards (bidirectional tower, odd layers). Returns
/// (mixed after out_proj, post-conv q per row [len*key_heads*key_dim]).
fn gdn_sequence(
    w: &WeightFile,
    lp: &str,
    normed: &[f32],
    len: usize,
    dims: &TowerDims,
    reverse: bool,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    let d = dims;
    let wh = w.f32_tensor(&format!("{lp}linear_attn.in_proj_qkv.weight"))?;
    let wz = w.f32_tensor(&format!("{lp}linear_attn.in_proj_z.weight"))?;
    let wa = w.f32_tensor(&format!("{lp}linear_attn.in_proj_a.weight"))?;
    let wb = w.f32_tensor(&format!("{lp}linear_attn.in_proj_b.weight"))?;
    let conv_w = w.f32_tensor(&format!("{lp}linear_attn.conv1d.weight"))?;
    let norm_w = w.f32_tensor(&format!("{lp}linear_attn.norm.weight"))?;
    let out_w = w.f32_tensor(&format!("{lp}linear_attn.out_proj.weight"))?;
    let a_log = w.f32_tensor(&format!("{lp}linear_attn.A_log"))?;
    let dt_bias = w.f32_tensor(&format!("{lp}linear_attn.dt_bias"))?;
    let channels = d.key_heads * d.key_dim * 3;
    let kernel = d.conv_kernel;
    let mut state = vec![0.0f32; d.value_heads * d.key_dim * d.value_dim];
    let mut conv_state = vec![0.0f32; channels * (kernel - 1)];
    let mut mixed = vec![0.0f32; len * d.hidden];
    let mut q_post = vec![0.0f32; len * d.key_heads * d.key_dim];
    let order: Vec<usize> = if reverse {
        (0..len).rev().collect()
    } else {
        (0..len).collect()
    };
    let scale = 1.0 / (d.key_dim as f32).sqrt();
    for pos in order {
        let x = &normed[pos * d.hidden..(pos + 1) * d.hidden];
        let qkv = matvec(&wh, x);
        let z = matvec(&wz, x);
        let a = matvec(&wa, x);
        let b = matvec(&wb, x);
        // Depthwise causal conv over qkv (pre-activation history).
        let mut mixed_qkv = vec![0.0f32; channels];
        for c in 0..channels {
            let hist = &conv_state[c * (kernel - 1)..(c + 1) * (kernel - 1)];
            let wrow = &conv_w[c * kernel..(c + 1) * kernel];
            let mut acc = wrow[kernel - 1] * qkv[c];
            for k in 0..kernel - 1 {
                acc += wrow[k] * hist[k];
            }
            mixed_qkv[c] = silu(acc);
            let h = &mut conv_state[c * (kernel - 1)..(c + 1) * (kernel - 1)];
            for k in 0..kernel - 2 {
                h[k] = h[k + 1];
            }
            h[kernel - 2] = qkv[c];
        }
        q_post[pos * d.key_heads * d.key_dim..(pos + 1) * d.key_heads * d.key_dim]
            .copy_from_slice(&mixed_qkv[..d.key_heads * d.key_dim]);
        let vh = d.value_heads;
        let kd = d.key_dim;
        let vd = d.value_dim;
        let mut gated = vec![0.0f32; vh * vd];
        for head in 0..vh {
            let src_head = head % d.key_heads;
            let q_raw = &mixed_qkv[src_head * kd..(src_head + 1) * kd];
            let k_raw = &mixed_qkv[d.key_heads * kd + src_head * kd..d.key_heads * kd + (src_head + 1) * kd];
            let v_raw = &mixed_qkv[2 * d.key_heads * kd + head * vd..2 * d.key_heads * kd + (head + 1) * vd];
            let l2 = |v: &[f32]| -> Vec<f32> {
                let inv = 1.0 / (v.iter().map(|t| t * t).sum::<f32>() + EPS).sqrt();
                v.iter().map(|t| t * inv).collect()
            };
            let q_hat = l2(q_raw);
            let k_hat = l2(k_raw);
            let beta = sigmoid(b[head]);
            let g = -a_log[head].exp() * softplus(a[head] + dt_bias[head]);
            let decay = g.exp();
            let base = head * kd * vd;
            for j in 0..kd {
                for i in 0..vd {
                    state[base + j * vd + i] *= decay;
                }
            }
            let mut kv_vec = vec![0.0f32; vd];
            for i in 0..vd {
                kv_vec[i] = (0..kd).map(|j| state[base + j * vd + i] * k_hat[j]).sum();
            }
            let delta: Vec<f32> = v_raw
                .iter()
                .zip(&kv_vec)
                .map(|(v, kv)| (v - kv) * beta)
                .collect();
            for j in 0..kd {
                for i in 0..vd {
                    state[base + j * vd + i] += k_hat[j] * delta[i];
                }
            }
            let mut o = vec![0.0f32; vd];
            for i in 0..vd {
                o[i] = (0..kd)
                    .map(|j| state[base + j * vd + i] * (q_hat[j] * scale))
                    .sum();
            }
            let normed_o = rms_norm_direct(&o, &norm_w, EPS);
            for i in 0..vd {
                gated[head * vd + i] = normed_o[i] * silu(z[head * vd + i]);
            }
        }
        let y = matvec(&out_w, &gated);
        mixed[pos * d.hidden..(pos + 1) * d.hidden].copy_from_slice(&y);
    }
    Ok((mixed, q_post))
}

/// Full-sequence attention. Returns (mixed after o_proj, q per row
/// [len*heads*head_dim] post-norm+RoPE, the refiner query).
fn attn_sequence(
    w: &WeightFile,
    lp: &str,
    normed: &[f32],
    len: usize,
    dims: &TowerDims,
    causal: bool,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    let d = dims;
    let q_raw_all = linear_rows_named(w, &format!("{lp}self_attn.q_proj."), normed, d.hidden)?;
    let k_raw_all = linear_rows_named(w, &format!("{lp}self_attn.k_proj."), normed, d.hidden)?;
    let v_raw_all = linear_rows_named(w, &format!("{lp}self_attn.v_proj."), normed, d.hidden)?;
    let q_norm_w = w.f32_tensor(&format!("{lp}self_attn.q_norm.weight"))?;
    let k_norm_w = w.f32_tensor(&format!("{lp}self_attn.k_norm.weight"))?;
    let rot_dim = d.head_dim / 4;
    let theta = 1e7f32;
    // Build per-row q (post-norm+rope), gate, k (post), v.
    let mut q_post = vec![0.0f32; len * d.heads * d.head_dim];
    let mut gates = vec![0.0f32; len * d.heads * d.head_dim];
    let mut k_post = vec![0.0f32; len * d.kv_heads * d.head_dim];
    for pos in 0..len {
        for h in 0..d.heads {
            let block = &q_raw_all[pos * d.heads * 2 * d.head_dim + h * 2 * d.head_dim
                ..pos * d.heads * 2 * d.head_dim + (h + 1) * 2 * d.head_dim];
            let mut q_part = rms_norm(&block[..d.head_dim], &q_norm_w, EPS);
            apply_rope_partial(&mut q_part, pos, rot_dim, theta);
            q_post[(pos * d.heads + h) * d.head_dim..(pos * d.heads + h + 1) * d.head_dim]
                .copy_from_slice(&q_part);
            gates[(pos * d.heads + h) * d.head_dim..(pos * d.heads + h + 1) * d.head_dim]
                .copy_from_slice(&block[d.head_dim..]);
        }
        for h in 0..d.kv_heads {
            let k_slice = &k_raw_all[(pos * d.kv_heads + h) * d.head_dim
                ..(pos * d.kv_heads + h + 1) * d.head_dim];
            let mut k_part = rms_norm(k_slice, &k_norm_w, EPS);
            apply_rope_partial(&mut k_part, pos, rot_dim, theta);
            k_post[(pos * d.kv_heads + h) * d.head_dim..(pos * d.kv_heads + h + 1) * d.head_dim]
                .copy_from_slice(&k_part);
        }
    }
    let scale = 1.0 / (d.head_dim as f32).sqrt();
    let group = d.heads / d.kv_heads;
    let mut attn_concat = vec![0.0f32; len * d.heads * d.head_dim];
    let mut scores = vec![0.0f32; len];
    for pos in 0..len {
        for h in 0..d.heads {
            let kv_h = h / group;
            let q = &q_post[(pos * d.heads + h) * d.head_dim..(pos * d.heads + h + 1) * d.head_dim];
            let upto = if causal { pos + 1 } else { len };
            for t in 0..upto {
                let k_t = &k_post[(t * d.kv_heads + kv_h) * d.head_dim
                    ..(t * d.kv_heads + kv_h + 1) * d.head_dim];
                scores[t] = q.iter().zip(k_t).map(|(a, b)| a * b).sum::<f32>() * scale;
            }
            let mut sub = scores[..upto].to_vec();
            softmax_in_place(&mut sub);
            for t in 0..upto {
                let v_t = &v_raw_all[(t * d.kv_heads + kv_h) * d.head_dim
                    ..(t * d.kv_heads + kv_h + 1) * d.head_dim];
                for i in 0..d.head_dim {
                    attn_concat[(pos * d.heads + h) * d.head_dim + i] += sub[t] * v_t[i];
                }
            }
        }
    }
    for i in 0..len * d.heads * d.head_dim {
        attn_concat[i] *= sigmoid(gates[i]);
    }
    let mixed = linear_rows_named(w, &format!("{lp}self_attn.o_proj."), &attn_concat, d.heads * d.head_dim)?;
    Ok((mixed, q_post))
}

fn mlp_rows(w: &WeightFile, lp: &str, normed: &[f32], len: usize, hidden: usize) -> Result<Vec<f32>, String> {
    let gate = linear_rows_named(w, &format!("{lp}mlp.gate_proj."), normed, hidden)?;
    let up = linear_rows_named(w, &format!("{lp}mlp.up_proj."), normed, hidden)?;
    let act: Vec<f32> = gate
        .iter()
        .zip(&up)
        .map(|(g, u)| silu(*g) * u)
        .collect();
    let inter = act.len() / len.max(1);
    linear_rows_named(w, &format!("{lp}mlp.down_proj."), &act, inter)
}

/// One Qwen3.5-style tower over a packed sequence.
/// `audio_start` enables refiner reads (layers with refiner buffers).
pub fn tower_forward(
    w: &WeightFile,
    prefix: &str,
    layer_types: &[String],
    dims: &TowerDims,
    seq: &mut Vec<f32>,
    len: usize,
    bidirectional: bool,
    audio_start: Option<usize>,
    final_norm_name: &str,
) -> Result<(), String> {
    let hidden = dims.hidden;
    for (idx, kind) in layer_types.iter().enumerate() {
        let lp = format!("{prefix}layers.{idx}.");
        let in_ln = w.f32_tensor(&format!("{lp}input_layernorm.weight"))?;
        let normed = norm_rows(seq, len, hidden, &in_ln);
        let is_linear = kind == "linear_attention";
        let (mixed, query, q_heads, q_dim) = if is_linear {
            let reverse = bidirectional && idx % 2 == 1;
            let (mixed, q_post) = gdn_sequence(w, &lp, &normed, len, dims, reverse)?;
            (mixed, q_post, dims.key_heads, dims.key_dim)
        } else {
            let (mixed, q_post) = attn_sequence(w, &lp, &normed, len, dims, !bidirectional)?;
            (mixed, q_post, dims.heads, dims.head_dim)
        };
        let mut mixed = mixed;
        if let Some(start) = audio_start {
            let key_name = format!("{lp}refiner_key");
            if w.has(&key_name) {
                let keys_flat = w.f32_tensor(&key_name)?;
                let values_flat = w.f32_tensor(&format!("{lp}refiner_value"))?;
                let scale_arr = w.f32_tensor(&format!("{lp}refiner_scale"))?;
                let rscale = scale_arr.first().copied().unwrap_or(0.0);
                // keys_flat: [16, heads*q_dim] -> [heads, 16, q_dim] via
                // unflatten(-1,(heads,width)).transpose(0,1).
                let rows = 16usize;
                let scale = 1.0 / (q_dim as f32).sqrt();
                for pos in start..len {
                    for h in 0..q_heads {
                        let q = &query[(pos * q_heads + h) * q_dim..(pos * q_heads + h + 1) * q_dim];
                        let mut attn = vec![0.0f32; rows];
                        for r in 0..rows {
                            let k = &keys_flat[(r * q_heads + h) * q_dim..(r * q_heads + h + 1) * q_dim];
                            attn[r] = q.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() * scale;
                        }
                        softmax_in_place(&mut attn);
                        let mut update = vec![0.0f32; q_dim];
                        for r in 0..rows {
                            let v = &values_flat[(r * q_heads + h) * q_dim..(r * q_heads + h + 1) * q_dim];
                            for i in 0..q_dim {
                                update[i] += attn[r] * v[i];
                            }
                        }
                        // Update flattens to [heads*q_dim] in head-major
                        // order, matching the mixed row width for both
                        // attn (8*256) and GDN (16*128) towers.
                        for i in 0..q_dim {
                            let flat = pos * hidden + h * q_dim + i;
                            if flat < mixed.len() {
                                mixed[flat] += rscale * update[i];
                            }
                        }
                    }
                }
            }
        }
        for (a, b) in seq.iter_mut().zip(&mixed) {
            *a += b;
        }
        let post_ln = w.f32_tensor(&format!("{lp}post_attention_layernorm.weight"))?;
        let normed2 = norm_rows(seq, len, hidden, &post_ln);
        let mlp_out = mlp_rows(w, &lp, &normed2, len, hidden)?;
        for (a, b) in seq.iter_mut().zip(&mlp_out) {
            *a += b;
        }
    }
    let final_w = w.f32_tensor(final_norm_name)?;
    let normed = norm_rows(seq, len, hidden, &final_w);
    *seq = normed;
    Ok(())
}

/// Causal text encoder (prompt or lyric tower).
pub fn encode_text(
    w: &WeightFile,
    encoder_prefix: &str,
    dims: &TowerDims,
    layer_types: &[String],
    token_ids: &[u64],
) -> Result<Vec<f32>, String> {
    let table = format!("{encoder_prefix}embed_tokens.weight");
    let mut seq = Vec::with_capacity(token_ids.len() * dims.hidden);
    for &id in token_ids {
        seq.extend(w.bf16_row(&table, id as usize, dims.hidden)?);
    }
    let len = token_ids.len();
    tower_forward(
        w,
        &format!("{encoder_prefix}transformer."),
        layer_types,
        dims,
        &mut seq,
        len,
        false,
        None,
        &format!("{encoder_prefix}norm.weight"),
    )?;
    Ok(seq)
}

pub(crate) fn timestep_embedding(t: f32, dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let mut out = Vec::with_capacity(dim);
    let freqs: Vec<f32> = (0..half)
        .map(|i| (-(10000f32).ln() * i as f32 / half as f32).exp())
        .collect();
    for f in &freqs {
        out.push((t * f).cos());
    }
    for f in &freqs {
        out.push((t * f).sin());
    }
    if dim % 2 == 1 {
        out.push(0.0);
    }
    out
}

pub struct DitModel {
    w: WeightFile,
    cfg: DitConfig,
}

impl DitModel {
    pub fn open(weights_path: &Path, cfg: DitConfig) -> Result<Self, String> {
        Ok(Self {
            w: WeightFile::open(weights_path)?,
            cfg,
        })
    }

    fn tower_layer_types(&self) -> Vec<String> {
        // Tower spec carries no layer_types: full_attention_interval=4 pattern.
        (0..self.cfg.tower_layers)
            .map(|i| {
                if i % 4 == 3 {
                    "full_attention".to_owned()
                } else {
                    "linear_attention".to_owned()
                }
            })
            .collect()
    }

    /// FlowText2Music forward at one ODE time. `value`/`source` are
    /// [frames,128] flattened; `prompt`/`lyric` are encoded [·,1024].
    pub fn forward(
        &self,
        value: &[f32],
        source: &[f32],
        chunk_mask: &[u64],
        music_codes: &[u64],
        time: f32,
        prompt: &[f32],
        lyric: &[f32],
    ) -> Result<Vec<f32>, String> {
        let w = &self.w;
        let frames = music_codes.len();
        let hidden = self.cfg.tower_hidden_size;
        let prompt_len = prompt.len() / self.cfg.text_hidden_size;
        let lyric_len = lyric.len() / self.cfg.text_hidden_size;
        let target_emb = linear_rows_named(w, "model.target_proj.", value, 128)?;
        let src_emb = linear_rows_named(w, "model.src_proj.", source, 128)?;
        let mask_table = w.f32_tensor("model.embeddings.mask_embed.weight")?;
        let time_table = w.f32_tensor("model.embeddings.time_embed.weight")?;
        let time_rows = time_table.len() / hidden;
        let music_embed = w.f32_tensor("model.embeddings.ace_music_token_embed.weight")?;
        let music_width = music_embed.len() / 32768;
        let music_proj = w.f32_tensor("model.embeddings.ace_music_token_proj.weight")?;
        // Full 4-way concat then proj_in (target, src, mask, time marks).
        let mask_emb_rows: Vec<f32> = chunk_mask
            .iter()
            .flat_map(|&m| mask_table[(m as usize) * hidden..(m as usize + 1) * hidden].to_vec())
            .collect();
        let time_emb_rows: Vec<f32> = (0..frames)
            .flat_map(|pos| {
                let idx = if pos % 5 == 0 {
                    ((pos / 5 + 1).min(time_rows - 1)) * hidden
                } else {
                    0
                };
                time_table[idx..idx + hidden].to_vec()
            })
            .collect();
        let mut audio4 = vec![0.0f32; frames * 4 * hidden];
        for i in 0..frames {
            let base = i * 4 * hidden;
            audio4[base..base + hidden]
                .copy_from_slice(&target_emb[i * hidden..(i + 1) * hidden]);
            audio4[base + hidden..base + 2 * hidden]
                .copy_from_slice(&src_emb[i * hidden..(i + 1) * hidden]);
            audio4[base + 2 * hidden..base + 3 * hidden]
                .copy_from_slice(&mask_emb_rows[i * hidden..(i + 1) * hidden]);
            audio4[base + 3 * hidden..base + 4 * hidden]
                .copy_from_slice(&time_emb_rows[i * hidden..(i + 1) * hidden]);
        }
        let proj_in_w = w.f32_tensor("model.proj_in.weight")?;
        let proj_in_b = w.f32_tensor("model.proj_in.bias")?;
        let mut audio_h = vec![0.0f32; frames * hidden];
        for i in 0..frames {
            let y = matvec(&proj_in_w, &audio4[i * 4 * hidden..(i + 1) * 4 * hidden]);
            for j in 0..hidden {
                audio_h[i * hidden + j] = y[j] + proj_in_b[j];
            }
            let code = music_codes[i] as usize;
            let emb = &music_embed[code * music_width..(code + 1) * music_width];
            let mh = matvec(&music_proj, emb);
            for j in 0..hidden {
                audio_h[i * hidden + j] += mh[j];
            }
        }

        let prompt_h = linear_rows_named(w, "model.prompt_proj.", prompt, self.cfg.text_hidden_size)?;
        let lyric_h = linear_rows_named(w, "model.lyric_proj.", lyric, self.cfg.text_hidden_size)?;
        let vocal = w.f32_tensor("model.vocal_ref_encoder.null_token")?;
        // t_embed: sinusoid(256) -> Linear+SiLU+Linear.
        let t_freq = timestep_embedding(time, 256);
        let t_h0 = matvec(&w.f32_tensor("model.t_embed.mlp.0.weight")?, &t_freq);
        let t_b0 = w.f32_tensor("model.t_embed.mlp.0.bias")?;
        let t_act: Vec<f32> = t_h0
            .iter()
            .zip(&t_b0)
            .map(|(v, b)| silu(v + b))
            .collect();
        let mut t_h = matvec(&w.f32_tensor("model.t_embed.mlp.2.weight")?, &t_act);
        let t_b2 = w.f32_tensor("model.t_embed.mlp.2.bias")?;
        for (v, b) in t_h.iter_mut().zip(&t_b2) {
            *v += b;
        }

        let audio_start = prompt_len + lyric_len + 2;
        let total = audio_start + frames;
        let mut packed = Vec::with_capacity(total * hidden);
        packed.extend_from_slice(&prompt_h);
        packed.extend_from_slice(&lyric_h);
        packed.extend_from_slice(&vocal[..hidden]);
        packed.extend_from_slice(&t_h);
        packed.extend_from_slice(&audio_h);

        let dims = TowerDims::tower(&self.cfg);
        let types = self.tower_layer_types();
        tower_forward(
            w,
            "model.transformer.",
            &types,
            &dims,
            &mut packed,
            total,
            true,
            Some(audio_start),
            "model.final_norm.weight",
        )?;

        // Extract audio rows, depatch (proj_out transposed), flow_head.
        let audio_out = &packed[audio_start * hidden..];
        let proj_out_w = w.f32_tensor("model.proj_out.weight")?; // [in, out, 1] flattened
        let proj_out_b = w.f32_tensor("model.proj_out.bias")?;
        let mut depatch = vec![0.0f32; frames * hidden];
        for i in 0..frames {
            let x = &audio_out[i * hidden..(i + 1) * hidden];
            for o in 0..hidden {
                let mut acc = proj_out_b[o];
                for k in 0..hidden {
                    acc += proj_out_w[k * hidden + o] * x[k];
                }
                depatch[i * hidden + o] = acc;
            }
        }
        linear_rows_named(w, "model.flow_head.", &depatch, hidden)
    }
}

// ---- Flow samplers (port of dit_sampling semantics) ----

pub fn euler_times(steps: usize, shift: f32) -> Vec<f32> {
    (0..=steps)
        .map(|i| {
            let u = 1.0 - i as f32 / steps as f32;
            shift * u / (1.0 + (shift - 1.0) * u)
        })
        .collect()
}

/// Variable-step Adams-Bashforth weights via 2-point Gauss-Legendre
/// quadrature of the Lagrange basis over [end, start] (nodes newest first).
pub fn ab_weights(nodes: &[f64], start: f64, end: f64) -> Vec<f64> {
    let middle = (start + end) / 2.0;
    let half = (start - end) / 2.0;
    let points = [
        middle - half / 3.0f64.sqrt(),
        middle + half / 3.0f64.sqrt(),
    ];
    nodes
        .iter()
        .enumerate()
        .map(|(index, &node)| {
            points
                .iter()
                .map(|&x| {
                    let mut basis = 1.0f64;
                    for (other, &n) in nodes.iter().enumerate() {
                        if other != index {
                            basis *= (x - n) / (node - n);
                        }
                    }
                    basis
                })
                .sum::<f64>()
                / 2.0
        })
        .collect()
}

fn combine(state: &[f32], vel: &[f32], t: f32, x0_coeff: f32, eps_coeff: f32) -> Vec<f32> {
    // Returns state - t*vel (x0 side) or state + (1-t)*vel via coeffs on vel:
    // helper kept explicit at call sites instead.
    let _ = (x0_coeff, eps_coeff);
    state.iter().zip(vel).map(|(s, v)| s - t * v).collect()
}

/// Flow sampling on the (x0, eps) state pair; `predict(x0, eps, t)`.
pub fn flow_sample(
    sampler: &str,
    predict: &mut dyn FnMut(&[f32], &[f32], f32) -> Vec<f32>,
    noise: &[f32],
    steps: usize,
    shift: f32,
) -> Vec<f32> {
    try_flow_sample(
        sampler,
        &mut |a, b, t| Ok(predict(a, b, t)),
        noise,
        steps,
        shift,
    )
    .expect("infallible predictor")
}

pub(crate) fn try_flow_sample(
    sampler: &str,
    predict: &mut dyn FnMut(&[f32], &[f32], f32) -> Result<Vec<f32>, String>,
    noise: &[f32],
    steps: usize,
    shift: f32,
) -> Result<Vec<f32>, String> {
    let n = noise.len();
    let mut x0 = vec![0.0f32; n];
    let mut eps = noise.to_vec();
    match sampler {
        "euler" => {
            let times = euler_times(steps, shift);
            for w in times.windows(2) {
                let t = w[0];
                let velocity = predict(&x0, &eps, t)?;
                let state: Vec<f32> = (0..n).map(|i| (1.0 - t) * x0[i] + t * eps[i]).collect();
                x0 = state.iter().zip(&velocity).map(|(s, v)| s - t * v).collect();
                eps = state
                    .iter()
                    .zip(&velocity)
                    .map(|(s, v)| s + (1.0 - t) * v)
                    .collect();
            }
            Ok(x0)
        }
        "ab3" => {
            let times = euler_times(steps - 1, shift);
            let mut history: Vec<(f32, Vec<f32>)> = Vec::new();
            for (index, pair) in times.windows(2).enumerate() {
                let t = pair[0];
                let step = t - pair[1];
                let state: Vec<f32> =
                    (0..n).map(|i| (1.0 - t) * x0[i] + t * eps[i]).collect();
                let velocity = predict(&x0, &eps, t)?;
                history.insert(0, (t, velocity));
                history.truncate(3);
                let increment: Vec<f32> = if index == 0 {
                    let half_x0 = combine(&state, &history[0].1, t, 0.0, 0.0);
                    let half_eps: Vec<f32> = state
                        .iter()
                        .zip(&history[0].1)
                        .map(|(s, v)| s + (1.0 - t) * v)
                        .collect();
                    predict(&half_x0, &half_eps, t - step / 2.0)?
                } else {
                    let nodes: Vec<f64> = history.iter().map(|(tt, _)| *tt as f64).collect();
                    let weights = ab_weights(&nodes, t as f64, (t - step) as f64);
                    let mut acc = vec![0.0f32; n];
                    for (wgt, (_, vel)) in weights.iter().zip(&history) {
                        for i in 0..n {
                            acc[i] += (*wgt as f32) * vel[i];
                        }
                    }
                    acc
                };
                x0 = state.iter().zip(&increment).map(|(s, v)| s - t * v).collect();
                eps = state
                    .iter()
                    .zip(&increment)
                    .map(|(s, v)| s + (1.0 - t) * v)
                    .collect();
            }
            Ok(x0)
        }
        other => panic!("unknown sampler {other}"),
    }
}



// ---- Seeded noise (Threefry2x32-20 + erfinv, MLX-compatible) ----

fn erf_approx(x: f32) -> f32 {
    // Abramowitz & Stegun 7.1.26 (|error| <= 1.5e-7).
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t
            * (-x * x).exp();
    sign * y
}

fn erfinv(y: f32) -> f32 {
    // Bisection on erf_approx (robust; noise only needs ~1e-6 accuracy).
    let mut lo = -4.0f32;
    let mut hi = 4.0f32;
    for _ in 0..80 {
        let mid = (lo + hi) / 2.0;
        if erf_approx(mid) < y {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (lo + hi) / 2.0
}

/// Threefry2x32 seeded normal noise, matching `dit_noise.seeded_noise`.
pub fn seeded_noise(frames: usize, seed: u64) -> Vec<f32> {
    let half = frames * 128 / 2;
    let key_hi = ((seed >> 32) & 0xFFFF_FFFF) as u32;
    let key_lo = (seed & 0xFFFF_FFFF) as u32;
    let keys = [key_hi, key_lo, key_hi ^ key_lo ^ 0x1BD1_1BDA];
    let mut left: Vec<u32> = (0..half as u32).map(|i| i.wrapping_add(key_hi)).collect();
    let mut right: Vec<u32> = (0..half as u32)
        .map(|i| (half as u32 + i).wrapping_add(key_lo))
        .collect();
    let rotations: [[u32; 4]; 2] = [[13, 15, 26, 6], [17, 29, 16, 24]];
    for block in 0..5u32 {
        for &shift in &rotations[(block % 2) as usize] {
            for i in 0..half {
                left[i] = left[i].wrapping_add(right[i]);
                right[i] = left[i] ^ right[i].rotate_left(shift);
                left[i] = left[i].wrapping_add(keys[((block + 1) % 3) as usize]);
                right[i] = right[i].wrapping_add(
                    keys[((block + 2) % 3) as usize].wrapping_add(block + 1),
                );
            }
        }
    }
    let upper = f32::from_bits(0x3F7F_FFFF); // nextafter(1.0, 0) in f32
    let mut out = Vec::with_capacity(2 * half);
    for v in left.iter().chain(right.iter()) {
        let mut u = (*v as f32) * (1.0 / 4294967296.0f32);
        if u > upper {
            u = upper;
        }
        u = u * 2.0 - upper;
        out.push(erfinv(u) * std::f32::consts::SQRT_2);
    }
    out
}
