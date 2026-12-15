//! Metal DSpark drafter (macOS): DFlash-style context-KV backbone
//! (5 standard Qwen3 layers, full-dim NeoX RoPE, direct-gamma norms)
//! + sequential Markov bias head. Semantics from vLLM's
//! qwen3_dspark/qwen3_dflash (see ace-music/DSpark_SPEC.md).

#![cfg(target_os = "macos")]

use crate::lm_metal::LinAlg;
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
    w_q: Array,
    w_k: Array,
    w_v: Array,
    w_o: Array,
    q_norm: Array,
    k_norm: Array,
    w_gate: Array,
    w_up: Array,
    w_down: Array,
}

pub struct DrafterMetal {
    device: Device,
    layers: Vec<DLayer>,
    fc_w: Array,
    hidden_norm: Array,
    final_norm: Array,
    markov_w1: Array,
    markov_w2: Array,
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
        let w = WeightFile::open(drafter_path)?;
        let mut layers = Vec::with_capacity(LAYERS);
        for i in 0..LAYERS {
            let p = format!("layers.{i}.");
            layers.push(DLayer {
                in_ln: up_vec(&w, &device, &format!("{p}input_layernorm.weight"))?,
                post_ln: up_vec(&w, &device, &format!("{p}post_attention_layernorm.weight"))?,
                w_q: up(&w, &device, &format!("{p}self_attn.q_proj.weight"), HEADS * HEAD_DIM, HIDDEN)?,
                w_k: up(&w, &device, &format!("{p}self_attn.k_proj.weight"), KV_HEADS * HEAD_DIM, HIDDEN)?,
                w_v: up(&w, &device, &format!("{p}self_attn.v_proj.weight"), KV_HEADS * HEAD_DIM, HIDDEN)?,
                w_o: up(&w, &device, &format!("{p}self_attn.o_proj.weight"), HIDDEN, HEADS * HEAD_DIM)?,
                q_norm: up_vec(&w, &device, &format!("{p}self_attn.q_norm.weight"))?,
                k_norm: up_vec(&w, &device, &format!("{p}self_attn.k_norm.weight"))?,
                w_gate: up(&w, &device, &format!("{p}mlp.gate_proj.weight"), 6144, HIDDEN)?,
                w_up: up(&w, &device, &format!("{p}mlp.up_proj.weight"), 6144, HIDDEN)?,
                w_down: up(&w, &device, &format!("{p}mlp.down_proj.weight"), HIDDEN, 6144)?,
            });
        }
        Ok(Self {
            device: device.clone(),
            layers,
            fc_w: up(&w, &device, "fc.weight", HIDDEN, 10240)?,
            hidden_norm: up_vec(&w, &device, "hidden_norm.weight")?,
            final_norm: up_vec(&w, &device, "norm.weight")?,
            markov_w1: up(&w, &device, "markov_head.markov_w1.weight", 280845, 256)?,
            markov_w2: up(&w, &device, "markov_head.markov_w2.weight", 280845, 256)?,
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
            self.ctx_k[li] = Some(match &self.ctx_k[li] {
                Some(old) => err(Array::concat(&[old.clone(), k], false))?,
                None => k,
            });
            self.ctx_v[li] = Some(match &self.ctx_v[li] {
                Some(old) => err(Array::concat(&[old.clone(), v_raw], false))?,
                None => v_raw,
            });
        }
        self.ctx_len += n;
        Ok(())
    }

    fn embed_row(&self, token: u64) -> MR<Vec<f32>> {
        self.embed_host.bf16_row("model.language_model.embed_tokens.weight", token as usize, HIDDEN)
    }

    /// Query-block forward: 8 rows at positions anchor_pos+1..+8,
    /// inputs [anchor_token, mask×7]. Returns final hidden [8][2048]
    /// (host). Context KV must already contain tokens up to anchor_pos.
    pub fn forward_block(&self, anchor_token: u64, anchor_pos: usize) -> MR<Vec<f32>> {
        let mut host = Vec::with_capacity(BLOCK * HIDDEN);
        host.extend(self.embed_row(anchor_token)?);
        let mask_row = self.embed_row(MASK_TOKEN)?;
        for _ in 1..BLOCK {
            host.extend_from_slice(&mask_row);
        }
        let mut hidden = err(Array::from_f32(&self.device, BLOCK, HIDDEN, &host))?;
        // Query row i embeds the token at anchor_pos+i (row 0: the
        // anchor itself) and predicts the next token — vLLM's prepare
        // kernel places the (unfed) bonus token at query_pos =
        // last_valid+1, i.e. RoPE position == its own position; our
        // anchor is already fed, so rows sit at anchor_pos+i.
        let positions: Vec<usize> = (0..BLOCK).map(|i| anchor_pos + i).collect();
        let angles = rope_angles(&positions);
        let angles_t = err(Array::from_f32(&self.device, BLOCK, HEAD_DIM / 2, &angles))?;
        for (li, layer) in self.layers.iter().enumerate() {
            let residual = hidden.clone();
            let normed = err(hidden.norm(&layer.in_ln, 1e-6, false))?;
            let q_raw = err(normed.linear(&layer.w_q))?;
            let k_block = err(normed.linear(&layer.w_k))?;
            let v_block = err(normed.linear(&layer.w_v))?;
            let q_reshaped = err(q_raw.reshape(BLOCK * HEADS, HEAD_DIM))?;
            let q_normed = err(q_reshaped.norm(&layer.q_norm, 1e-6, false))?;
            let q_flat = err(q_normed.reshape(BLOCK, HEADS * HEAD_DIM))?;
            let q = err(q_flat.rope(HEADS, &angles_t))?;
            let k_reshaped = err(k_block.reshape(BLOCK * KV_HEADS, HEAD_DIM))?;
            let k_normed = err(k_reshaped.norm(&layer.k_norm, 1e-6, false))?;
            let k_flat = err(k_normed.reshape(BLOCK, KV_HEADS * HEAD_DIM))?;
            let k_block_r = err(k_flat.rope(KV_HEADS, &angles_t))?;
            let (k_all, v_all) = match (&self.ctx_k[li], &self.ctx_v[li]) {
                (Some(ck), Some(cv)) => (
                    err(Array::concat(&[ck.clone(), k_block_r], false))?,
                    err(Array::concat(&[cv.clone(), v_block], false))?,
                ),
                _ => (k_block_r, v_block),
            };
            let attn = err(q.attention(&k_all, &v_all, HEADS, KV_HEADS, false))?;
            let attn_out = err(attn.linear(&layer.w_o))?;
            let stream = err(residual.add(&attn_out))?;
            let normed2 = err(stream.norm(&layer.post_ln, 1e-6, false))?;
            let gate = err(normed2.linear(&layer.w_gate))?;
            let up = err(normed2.linear(&layer.w_up))?;
            let both = err(Array::concat(&[gate, up], true))?;
            let act = err(both.swiglu())?;
            let mlp_out = err(act.linear(&layer.w_down))?;
            hidden = err(stream.add(&mlp_out))?;
        }
        // Final norm with residual: standard Qwen3 pattern adds the
        // last residual stream (here: hidden already includes it).
        let out = err(hidden.norm(&self.final_norm, 1e-6, false))?;
        err(out.to_f32())
    }

    /// Base draft logits [8][vocab] host, via the shared target embed.
    pub fn base_logits(&self, hidden: &[f32], embed: &LinAlg) -> MR<Vec<f32>> {
        use crate::lm_metal::lin_pub;
        let mut out = Vec::with_capacity(BLOCK * 280845);
        for row in hidden.chunks_exact(HIDDEN) {
            let x = err(Array::from_f32(&self.device, 1, HIDDEN, row))?;
            let y = lin_pub(&x, embed)?;
            out.extend(err(y.to_f32())?);
        }
        Ok(out)
    }

    /// Markov bias [vocab] host for a previously sampled token.
    pub fn markov_bias(&self, prev_token: u64) -> MR<Vec<f32>> {
        let emb = err(self.markov_w1.gather_rows(&[prev_token as u32]))?;
        let bias = err(emb.linear(&self.markov_w2))?;
        err(bias.to_f32())
    }
}
