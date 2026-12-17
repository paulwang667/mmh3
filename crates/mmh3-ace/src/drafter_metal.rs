//! Metal DSpark drafter (macOS): DFlash-style context-KV backbone
//! (5 standard Qwen3 layers, full-dim NeoX RoPE, direct-gamma norms)
//! + sequential Markov bias head. Semantics from vLLM's
//! qwen3_dspark/qwen3_dflash (see ace-music/DSpark_SPEC.md).

#![cfg(target_os = "macos")]

use crate::lm_metal::{LinAlg, lin_pub, mlp, upload_q8};
use crate::weights::WeightFile;
use mmh3_metal::ops::Array;
use mmh3_metal::Device;

type MR<T> = Result<T, String>;

fn err<T>(r: mmh3_metal::Result<T>) -> MR<T> {
    r.map_err(|e| e.to_string())
}

const HIDDEN: usize = 2048;
const HEADS: usize = 8;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 256;
const LAYERS: usize = 5;
const BLOCK: usize = 8;
const MASK_TOKEN: u64 = 248077;

struct DLayer {
    in_ln: Array,
    post_ln: Array,
    w_q: LinAlg,
    w_k: Array,
    w_v: Array,
    w_o: LinAlg,
    q_norm: Array,
    k_norm: Array,
    w_gate: LinAlg,
    w_up: LinAlg,
    w_down: LinAlg,
}

pub struct DrafterMetal {
    device: Device,
    layers: Vec<DLayer>,
    query_rows: usize,
    fc_w: Array,
    hidden_norm: Array,
    final_norm: Array,
    markov: WeightFile,
    music_w2: Option<(usize, Array)>,
    full_w2: std::cell::OnceCell<Array>,
    embed_host: WeightFile, // target LM weights for embed rows (anchor/mask)
    pub ctx_len: usize,
    ctx_k: Vec<Option<Array>>,
    ctx_v: Vec<Option<Array>>,
}

fn up(w: &WeightFile, device: &Device, name: &str, rows: usize, cols: usize) -> MR<Array> {
    let data = w.f32_tensor(name)?;
    if data.len() != rows * cols {
        return Err(format!("{name}: {} elements, expected {rows}x{cols}", data.len()));
    }
    err(Array::from_f32(device, rows, cols, &data))
}

fn up_vec(w: &WeightFile, device: &Device, name: &str) -> MR<Array> {
    let data = w.f32_tensor(name)?;
    let n = data.len();
    err(Array::from_f32(device, 1, n, &data))
}

fn rope_angles(positions: &[usize]) -> Vec<f32> {
    let half = HEAD_DIM / 2;
    let mut out = Vec::with_capacity(positions.len() * half);
    for &pos in positions {
        for i in 0..half {
            let freq = 1e7f32.powf(-2.0 * i as f32 / HEAD_DIM as f32);
            out.push(pos as f32 * freq);
        }
    }
    out
}

impl DrafterMetal {
    pub fn open(
        device: Device,
        drafter_path: &std::path::Path,
        lm_weights_path: &std::path::Path,
    ) -> MR<Self> {
        Self::load(device, drafter_path, lm_weights_path, false)
    }

    /// A one-proposal drafter. The trained K/V context projections still
    /// handle batched prefix rows. Only the query path uses Q8 matrix-vector
    /// products. The main LM verifies every sample with its original weights.
    pub fn open_light(
        device: Device,
        drafter_path: &std::path::Path,
        lm_weights_path: &std::path::Path,
    ) -> MR<Self> {
        Self::load(device, drafter_path, lm_weights_path, true)
    }

    fn load(
        device: Device,
        drafter_path: &std::path::Path,
        lm_weights_path: &std::path::Path,
        light: bool,
    ) -> MR<Self> {
        let w = WeightFile::open(drafter_path)?;
        let project = |name: &str, rows, cols| {
            if light {
                upload_q8(&device, name, &w.f32_tensor(name)?, rows, cols)
            } else {
                up(&w, &device, name, rows, cols).map(LinAlg::F32)
            }
        };
        let mut layers = Vec::with_capacity(LAYERS);
        for i in 0..LAYERS {
            let p = format!("layers.{i}.");
            layers.push(DLayer {
                in_ln: up_vec(&w, &device, &format!("{p}input_layernorm.weight"))?,
                post_ln: up_vec(&w, &device, &format!("{p}post_attention_layernorm.weight"))?,
                w_q: project(
                    &format!("{p}self_attn.q_proj.weight"),
                    HEADS * HEAD_DIM,
                    HIDDEN,
                )?,
                w_k: up(
                    &w,
                    &device,
                    &format!("{p}self_attn.k_proj.weight"),
                    KV_HEADS * HEAD_DIM,
                    HIDDEN,
                )?,
                w_v: up(
                    &w,
                    &device,
                    &format!("{p}self_attn.v_proj.weight"),
                    KV_HEADS * HEAD_DIM,
                    HIDDEN,
                )?,
                w_o: project(
                    &format!("{p}self_attn.o_proj.weight"),
                    HIDDEN,
                    HEADS * HEAD_DIM,
                )?,
                q_norm: up_vec(&w, &device, &format!("{p}self_attn.q_norm.weight"))?,
                k_norm: up_vec(&w, &device, &format!("{p}self_attn.k_norm.weight"))?,
                w_gate: project(&format!("{p}mlp.gate_proj.weight"), 6144, HIDDEN)?,
                w_up: project(&format!("{p}mlp.up_proj.weight"), 6144, HIDDEN)?,
                w_down: project(&format!("{p}mlp.down_proj.weight"), HIDDEN, 6144)?,
            });
        }
        Ok(Self {
            device: device.clone(),
            layers,
            query_rows: if light { 1 } else { BLOCK },
            fc_w: up(&w, &device, "fc.weight", HIDDEN, 10240)?,
            hidden_norm: up_vec(&w, &device, "hidden_norm.weight")?,
            final_norm: up_vec(&w, &device, "norm.weight")?,
            markov: w,
            music_w2: None,
            full_w2: std::cell::OnceCell::new(),
            embed_host: WeightFile::open(lm_weights_path)?,
            ctx_len: 0,
            ctx_k: (0..LAYERS).map(|_| None).collect(),
            ctx_v: (0..LAYERS).map(|_| None).collect(),
        })
    }

    pub fn reset_context(&mut self) {
        self.ctx_len = 0;
        self.ctx_k = (0..LAYERS).map(|_| None).collect();
        self.ctx_v = (0..LAYERS).map(|_| None).collect();
    }

    /// Append context KV for newly accepted tokens. `taps` is the
    /// concatenated target hidden states [n][10240] (host) for the
    /// tokens at absolute positions `base_pos..base_pos+n`.
    pub fn append_context(&mut self, taps: &[f32], base_pos: usize) -> MR<()> {
        let n = taps.len() / 10240;
        if n == 0 {
            return Ok(());
        }
        let fused_in = err(Array::from_f32(&self.device, n, 10240, taps))?;
        self.append_gpu(&fused_in, base_pos)
    }

    pub(crate) fn append_gpu(&mut self, fused_in: &Array, base_pos: usize) -> MR<()> {
        let n = fused_in.shape()[0];
        let fused = err(fused_in.linear(&self.fc_w))?;
        let normed = err(fused.norm(&self.hidden_norm, 1e-6, false))?;
        let positions: Vec<usize> = (base_pos..base_pos + n).collect();
        let angles = rope_angles(&positions);
        let angles_t = err(Array::from_f32(&self.device, n, HEAD_DIM / 2, &angles))?;
        for (li, layer) in self.layers.iter().enumerate() {
            let k_raw = err(normed.linear(&layer.w_k))?;
            let v_raw = err(normed.linear(&layer.w_v))?;
            let k_reshaped = err(k_raw.reshape(n * KV_HEADS, HEAD_DIM))?;
            let k_normed = err(k_reshaped.norm(&layer.k_norm, 1e-6, false))?;
            let k_flat = err(k_normed.reshape(n, KV_HEADS * HEAD_DIM))?;
            let k = err(k_flat.rope(KV_HEADS, &angles_t))?;
            for (slot, next) in [(&mut self.ctx_k[li], k), (&mut self.ctx_v[li], v_raw)] {
                match slot {
                    Some(old) => err(old.append_rows(&next))?,
                    None => *slot = Some(next),
                }
            }
        }
        self.ctx_len += n;
        Ok(())
    }

    fn embed_row(&self, token: u64) -> MR<Vec<f32>> {
        self.embed_host.bf16_row("model.language_model.embed_tokens.weight", token as usize, HIDDEN)
    }

    /// Returns one hidden row for the light drafter or eight for the full drafter.
    pub fn forward_block(&self, anchor_token: u64, anchor_pos: usize) -> MR<Vec<f32>> {
        err(self.query(anchor_token, anchor_pos)?.to_f32())
    }

    pub(crate) fn query(&self, anchor_token: u64, anchor_pos: usize) -> MR<Array> {
        let n = self.query_rows;
        let mut host = Vec::with_capacity(n * HIDDEN);
        host.extend(self.embed_row(anchor_token)?);
        if n > 1 {
            let mask_row = self.embed_row(MASK_TOKEN)?;
            for _ in 1..n {
                host.extend_from_slice(&mask_row);
            }
        }
        let mut hidden = err(Array::from_f32(&self.device, n, HIDDEN, &host))?;
        // The unfed anchor occupies its own position after the committed context.
        let positions: Vec<usize> = (0..n).map(|i| anchor_pos + i).collect();
        let angles = rope_angles(&positions);
        let angles_t = err(Array::from_f32(&self.device, n, HEAD_DIM / 2, &angles))?;
        for (li, layer) in self.layers.iter().enumerate() {
            let residual = hidden.clone();
            let normed = err(hidden.norm(&layer.in_ln, 1e-6, false))?;
            let q_raw = lin_pub(&normed, &layer.w_q)?;
            let k_block = err(normed.linear(&layer.w_k))?;
            let v_block = err(normed.linear(&layer.w_v))?;
            let q_reshaped = err(q_raw.reshape(n * HEADS, HEAD_DIM))?;
            let q_normed = err(q_reshaped.norm(&layer.q_norm, 1e-6, false))?;
            let q_flat = err(q_normed.reshape(n, HEADS * HEAD_DIM))?;
            let q = err(q_flat.rope(HEADS, &angles_t))?;
            let k_reshaped = err(k_block.reshape(n * KV_HEADS, HEAD_DIM))?;
            let k_normed = err(k_reshaped.norm(&layer.k_norm, 1e-6, false))?;
            let k_flat = err(k_normed.reshape(n, KV_HEADS * HEAD_DIM))?;
            let k_block_r = err(k_flat.rope(KV_HEADS, &angles_t))?;
            let (k_all, v_all) = match (&self.ctx_k[li], &self.ctx_v[li]) {
                (Some(ck), Some(cv)) => (
                    err(Array::concat(&[ck.clone(), k_block_r], false))?,
                    err(Array::concat(&[cv.clone(), v_block], false))?,
                ),
                _ => (k_block_r, v_block),
            };
            let attn = err(q.attention(&k_all, &v_all, HEADS, KV_HEADS, false))?;
            let attn_out = lin_pub(&attn, &layer.w_o)?;
            hidden = mlp(
                &residual,
                &attn_out,
                &layer.post_ln,
                &layer.w_gate,
                &layer.w_up,
                &layer.w_down,
            )?;
        }
        // Final norm with residual: standard Qwen3 pattern adds the
        // last residual stream (here: hidden already includes it).
        err(hidden.norm(&self.final_norm, 1e-6, false))
    }

    /// Base draft logits [query rows][vocab] via the shared target embedding.
    pub fn base_logits(&self, hidden: &[f32], embed: &LinAlg) -> MR<Vec<f32>> {
        let mut out = Vec::with_capacity(self.query_rows * 280845);
        for row in hidden.chunks_exact(HIDDEN) {
            let x = err(Array::from_f32(&self.device, 1, HIDDEN, row))?;
            let y = lin_pub(&x, embed)?;
            out.extend(err(y.to_f32())?);
        }
        Ok(out)
    }

    fn markov_input(&self, token: u64) -> MR<Array> {
        let i = usize::try_from(token).map_err(|e| e.to_string())?;
        let data = self
            .markov
            .f32_rows("markov_head.markov_w1.weight", i..i.saturating_add(1))?;
        err(Array::from_f32(&self.device, 1, 256, &data))
    }

    /// The draft head uses the same score interval as the target. Only one
    /// input embedding and the active suffix of W2 need to be resident.
    pub(crate) fn music_bias(&mut self, token: u64, offset: usize) -> MR<Array> {
        let emb = self.markov_input(token)?;
        if self.music_w2.as_ref().map(|p| p.0) != Some(offset) {
            let data = self
                .markov
                .f32_rows("markov_head.markov_w2.weight", offset..280845)?;
            self.music_w2 = Some((
                offset,
                err(Array::from_f32(&self.device, 280845 - offset, 256, &data))?,
            ));
        }
        err(emb.linear(&self.music_w2.as_ref().unwrap().1))
    }

    /// Full vocabulary diagnostic projection.
    pub fn markov_bias(&self, prev_token: u64) -> MR<Vec<f32>> {
        let emb = self.markov_input(prev_token)?;
        if self.full_w2.get().is_none() {
            let w = up(
                &self.markov,
                &self.device,
                "markov_head.markov_w2.weight",
                280845,
                256,
            )?;
            let _ = self.full_w2.set(w);
        }
        err(err(emb.linear(self.full_w2.get().unwrap()))?.to_f32())
    }
}
