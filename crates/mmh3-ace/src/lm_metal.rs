//! Metal resident looped ACE LM (macOS).
//!
//! Block prefill uses FP32 projections and a stateful GDN scan. Single-token
//! decode uses Q8_0 projections and updates the same recurrent and KV state.
//! Input and post-attention RMSNorm gains are stored as offsets and uploaded
//! as `1 + w`. The GDN output norm uses its raw gain and a SiLU gate.

#![cfg(target_os = "macos")]

use crate::config::LmTextConfig;
use crate::lm_weights::LmWeights;
#[cfg(test)]
use crate::generate::pick;
use crate::generate::{pick_projected, Rng, Sampling, STOP_IDS};
use crate::lm::Stage;
use crate::quant::encode_q8_0;
use mmh3_metal::ops::{Array, FiniteTrace};
use mmh3_metal::Buffer;
use mmh3_metal::Device;

type MR<T> = Result<T, String>;

fn err<T>(r: mmh3_metal::Result<T>) -> MR<T> {
    r.map_err(|e| e.to_string())
}

/// A resident linear weight: FP32 Array or Q8_0 quantized bytes.
/// Decode and verification use the same quantized values.
pub enum LinAlg {
    F32(Array),
    TiledQ8 { buf: Buffer, rows: usize, cols: usize },
    Q8 { buf: Buffer, rows: usize, cols: usize },
}

/// Public linear dispatch for sibling Metal modules (drafter head).
pub fn lin_pub(x: &Array, w: &LinAlg) -> MR<Array> {
    lin(x, w)
}

fn lin(x: &Array, w: &LinAlg) -> MR<Array> {
    match w {
        LinAlg::F32(a) => err(x.linear(a)),
        LinAlg::TiledQ8 { buf, rows, cols } => err(x.linear_q8_0_tiled(buf, *rows, *cols)),
        LinAlg::Q8 { buf, rows, cols } => err(x.linear_q8_0_simd(buf, *rows, *cols)),
    }
}

fn row(x: &Array, index: usize) -> MR<Array> {
    err(x.slice(index, 1, 0, x.shape()[1]))
}

fn lin_pair(x: &Array, left: &LinAlg, right: &LinAlg) -> MR<(Array, Array)> {
    if let (
        LinAlg::TiledQ8 {
            buf: a, rows: na, ..
        },
        LinAlg::TiledQ8 {
            buf: b, rows: nb, ..
        },
    ) = (left, right)
    {
        if x.shape()[0] == 1 {
            return err(x.tiled_parallel((a, *na), (b, *nb)));
        }
    }
    Ok((lin(x, left)?, lin(x, right)?))
}

pub(crate) fn mlp(
    x: &Array,
    attn: &Array,
    gain: &Array,
    gate: &LinAlg,
    up: &LinAlg,
    down: &LinAlg,
) -> MR<Array> {
    let (stream, y) = err(x.add_rms(attn, gain, 1e-6))?;
    let act = match (gate, up) {
        (
            LinAlg::TiledQ8 { buf: g, rows, .. },
            LinAlg::TiledQ8 { buf: u, rows: other, .. },
        ) if x.shape()[0] == 1 && rows == other => err(y.tiled_swiglu(g, u, *rows))?,
        _ => {
            let (g, u) = lin_pair(&y, gate, up)?;
            err(g.swiglu_with(&u))?
        }
    };
    if let LinAlg::TiledQ8 { buf, rows, .. } = down {
        if x.shape()[0] == 1 {
            return err(act.tiled_add(buf, *rows, &stream));
        }
    }
    err(stream.add(&lin(&act, down)?))
}

// A SIMD group reads four outputs. Group their scales first so both
// weight planes start on 256-byte boundaries, even for odd tiles.
fn pack_q8_tiles(bytes: &mut [u8], cols: usize) {
    let row_bytes = cols / 32 * 34;
    let mut packed = vec![0u8; 4 * row_bytes];
    for rows in bytes.chunks_exact_mut(4 * row_bytes) {
        for (r, row) in rows.chunks_exact(row_bytes).enumerate() {
            for (tile_index, tile) in row.chunks_exact(32 * 34).enumerate() {
                let base = tile_index * 4 * 32 * 34;
                for (lane, block) in tile.chunks_exact(34).enumerate() {
                    let scale = base + r * 64 + lane * 2;
                    packed[scale..scale + 2].copy_from_slice(&block[..2]);
                    let lo = base + 256 + r * 1024 + lane * 16;
                    packed[lo..lo + 16].copy_from_slice(&block[2..18]);
                    packed[lo + 512..lo + 528].copy_from_slice(&block[18..]);
                }
            }
        }
        rows.copy_from_slice(&packed);
    }
}

// Exact dictionary of half bit patterns. For each lane, four low bytes
// share a uint and the two upper bits per code share a fifth byte.
// Keep the original layout for small tables or overfull dictionaries.
fn compress_scales(tiles: &[u8]) -> Option<Vec<u8>> {
    const TILE: usize = 4352;
    let count = tiles.len() / TILE;
    let values = 2048 + count * 160;
    let size = values + count * 4096;
    if size >= tiles.len() || !tiles.len().is_multiple_of(TILE) {
        return None;
    }
    let mut indices = vec![u16::MAX; 65536];
    let mut next = 0u16;
    let mut packed = vec![0; size];
    for (i, tile) in tiles.chunks_exact(TILE).enumerate() {
        let base = 2048 + 160 * i;
        for (r, scales) in tile[..256].chunks_exact(64).enumerate() {
            for (lane, bytes) in scales.chunks_exact(2).enumerate() {
                let bits = u16::from_le_bytes([bytes[0], bytes[1]]);
                let id = &mut indices[bits as usize];
                if *id == u16::MAX {
                    if next == 1024 {
                        return None;
                    }
                    *id = next;
                    let at = 2 * next as usize;
                    packed[at..at + 2].copy_from_slice(bytes);
                    next += 1;
                }
                packed[base + lane * 4 + r] = *id as u8;
                packed[base + 128 + lane] |= ((*id >> 8) as u8) << (2 * r);
            }
        }
        let at = values + 4096 * i;
        packed[at..at + 4096].copy_from_slice(&tile[256..]);
    }
    Some(packed)
}

fn prepare_tiles(mut bytes: Vec<u8>, cols: usize, raw: bool) -> Vec<u8> {
    pack_q8_tiles(&mut bytes, cols);
    tile_scales(bytes, raw)
}

fn tile_scales(bytes: Vec<u8>, raw: bool) -> Vec<u8> {
    if !raw && let Some(compact) = compress_scales(&bytes) {
        return compact;
    }
    bytes
}

// Prefill reads the BF16 backbone anyway. Caching those projections too
// increases the disk working set and delays the first music token on M5.
fn cached_head(
    weights: &LmWeights,
    device: &Device,
    name: &str,
    rows: usize,
    cols: usize,
    encode: impl FnOnce() -> MR<Vec<u8>>,
) -> MR<LinAlg> {
    let raw = std::env::var_os("MMH3_ACE_RAW_SCALES").is_some();
    let build = || Ok(prepare_tiles(encode()?, cols, raw));
    let upload = |bytes: &[u8]| err(device.buffer_from_bytes(bytes));
    let buf = match &weights.tiles {
        Some(cache) => cache.get(name, rows, cols, raw, build, upload)?,
        None => upload(&build()?)?,
    };
    Ok(LinAlg::TiledQ8 { buf, rows, cols })
}

fn up_quant(
    weights: &LmWeights,
    device: &Device,
    name: &str,
    rows: usize,
    cols: usize,
) -> MR<LinAlg> {
    let (bytes, dtype) = weights.projection(name, rows, cols)?;
    if dtype == mmh3_core::safetensors::DType::BF16 && cols.is_multiple_of(32) {
        if cfg!(target_arch = "aarch64") && rows.is_multiple_of(32) && cols.is_multiple_of(1024) {
            let raw = std::env::var_os("MMH3_ACE_RAW_SCALES").is_some();
            let tiles = tile_scales(crate::quant::encode_bf16_tiles(bytes, cols), raw);
            let buf = err(device.buffer_from_bytes(&tiles))?;
            return Ok(LinAlg::TiledQ8 { buf, rows, cols });
        }
        return upload_encoded(device, crate::quant::encode_bf16_q8(bytes), rows, cols);
    }
    upload_q8(device, name, &weights.f32_tensor(name)?, rows, cols)
}

pub(crate) fn upload_q8(
    device: &Device,
    name: &str,
    data: &[f32],
    rows: usize,
    cols: usize,
) -> MR<LinAlg> {
    if data.len() != rows * cols {
        return Err(format!(
            "{name}: {} elements, expected {rows}x{cols}",
            data.len()
        ));
    }
    upload_encoded(device, encode_q8_0(data, rows, cols), rows, cols)
}

fn upload_encoded(device: &Device, bytes: Vec<u8>, rows: usize, cols: usize) -> MR<LinAlg> {
    if cfg!(target_arch = "aarch64") && rows.is_multiple_of(32) && cols.is_multiple_of(1024) {
        let raw = std::env::var_os("MMH3_ACE_RAW_SCALES").is_some();
        let buf = err(device.buffer_from_bytes(&prepare_tiles(bytes, cols, raw)))?;
        return Ok(LinAlg::TiledQ8 { buf, rows, cols });
    }
    let buf = err(device.buffer_from_bytes(&bytes))?;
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
    fn active(&self) -> (&Array, &Array) {
        if self.toggle {
            (&self.s_alt, &self.conv_alt)
        } else {
            (&self.s, &self.conv)
        }
    }

    fn spare(&self) -> (&Array, &Array) {
        if self.toggle {
            (&self.s, &self.conv)
        } else {
            (&self.s_alt, &self.conv_alt)
        }
    }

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

// Preserve checkpoint BF16 bits, interleaving the two 16-head projections
// in input order so each step of a SIMD group reads one contiguous 256 B.
fn pack_gdn_gates(a: &[u8], b: &[u8]) -> Vec<u8> {
    let mut packed = vec![0; 32 * 2048 * 2];
    for (lane, row) in a.chunks_exact(4096).chain(b.chunks_exact(4096)).enumerate() {
        for (j, group) in row.chunks_exact(8).enumerate() {
            let at = (j * 32 + lane) * 8;
            packed[at..at + 8].copy_from_slice(group);
        }
    }
    packed
}

pub struct ResidentLinearLayer {
    w_qkv: LinAlg,
    w_z: LinAlg,
    w_a: Array,
    w_b: Array,
    decode_gates: Option<Buffer>,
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
        let gate_a = format!("{p}linear_attn.in_proj_a.weight");
        let gate_b = format!("{p}linear_attn.in_proj_b.weight");
        let decode_gates = if cfg!(target_arch = "aarch64") && (vh, hidden) == (16, 2048) {
            use mmh3_core::safetensors::DType::BF16;
            match (weights.projection(&gate_a, vh, hidden)?, weights.projection(&gate_b, vh, hidden)?) {
                ((a, BF16), (b, BF16)) => Some(err(device.buffer_from_bytes(&pack_gdn_gates(a, b)))?),
                _ => None,
            }
        } else {
            None
        };
        let a_log = weights.f32_tensor(&format!("{p}linear_attn.A_log"))?;
        let neg_exp_a: Vec<f32> = a_log.iter().map(|a| -a.exp()).collect();
        Ok(Self {
            w_qkv: up_quant(weights, device, &format!("{p}linear_attn.in_proj_qkv.weight"), 3 * vh * vd, hidden)?,
            w_z: up_quant(weights, device, &format!("{p}linear_attn.in_proj_z.weight"), vh * vd, hidden)?,
            w_a: up(&gate_a, vh, hidden)?,
            w_b: up(&gate_b, vh, hidden)?,
            decode_gates,
            w_out: up_quant(weights, device, &format!("{p}linear_attn.out_proj.weight"), hidden, vh * vd)?,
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
            w_gate: up_quant(weights, device, &format!("{p}mlp.gate_proj.weight"), inter, hidden)?,
            w_up: up_quant(weights, device, &format!("{p}mlp.up_proj.weight"), inter, hidden)?,
            w_down: up_quant(weights, device, &format!("{p}mlp.down_proj.weight"), hidden, inter)?,
            value_heads: vh,
            key_dim: kd,
            value_dim: vd,
        })
    }

    /// Decode one token or verify an anchor and one proposal.
    /// Returns (attn_out, layer_out).
    pub fn forward(&self, x: &Array, st: &mut ResidentLinearState) -> MR<(Array, Array)> {
        let normed = err(x.norm(&self.in_ln, 1e-6, false))?;
        let (qkv, z, a, b) = match (&self.w_qkv, &self.w_z) {
            (
                LinAlg::TiledQ8 { buf: q, rows: nq, .. },
                LinAlg::TiledQ8 { buf: z, rows: nz, .. },
            ) if normed.shape() == [1, 2048]
                && self.w_a.shape() == [16, 2048]
                && self.w_b.shape() == self.w_a.shape() =>
            {
                match &self.decode_gates {
                    Some(gates) => err(normed.tiled_gdn_bf16((q, *nq), (z, *nz), gates))?,
                    None => err(normed.tiled_gdn((q, *nq), (z, *nz), &self.w_a, &self.w_b))?,
                }
            }
            _ => {
                let (qkv, z) = lin_pair(&normed, &self.w_qkv, &self.w_z)?;
                let (a, b) = err(normed.gdn_gates(&self.w_a, &self.w_b))?;
                (qkv, z, a, b)
            }
        };
        let (s_in, c_in) = st.active();
        let (s_out, c_out) = st.spare();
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
        // A pair finishes on the original side. Its spare contains the anchor.
        st.toggle ^= x.shape()[0] == 1;
        let attn_out = lin(&gated_flat, &self.w_out)?;
        let out = mlp(
            x,
            &attn_out,
            &self.post_ln,
            &self.w_gate,
            &self.w_up,
            &self.w_down,
        )?;
        Ok((attn_out, out))
    }
}

#[derive(Default)]
pub struct ResidentKv {
    pub k: Option<Array>,
    pub v: Option<Array>,
}

impl ResidentKv {
    fn append(&mut self, key: Array, value: Array) -> MR<(&Array, &Array)> {
        for (slot, next) in [(&mut self.k, key), (&mut self.v, value)] {
            match slot {
                Some(old) => err(old.append_rows(&next))?,
                None => *slot = Some(next),
            }
        }
        Ok((self.k.as_ref().unwrap(), self.v.as_ref().unwrap()))
    }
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
            w_q: up_quant(weights, device, &format!("{p}self_attn.q_proj.weight"), cfg.num_attention_heads * cfg.head_dim * 2, hidden)?,
            w_k: up_quant(weights, device, &format!("{p}self_attn.k_proj.weight"), cfg.num_key_value_heads * cfg.head_dim, hidden)?,
            w_v: up_quant(weights, device, &format!("{p}self_attn.v_proj.weight"), cfg.num_key_value_heads * cfg.head_dim, hidden)?,
            w_o: up_quant(weights, device, &format!("{p}self_attn.o_proj.weight"), hidden, cfg.num_attention_heads * cfg.head_dim)?,
            q_norm: up_folded(&format!("{p}self_attn.q_norm.weight"), cfg.head_dim)?,
            k_norm: up_folded(&format!("{p}self_attn.k_norm.weight"), cfg.head_dim)?,
            in_ln: up_folded(&format!("{p}input_layernorm.weight"), hidden)?,
            post_ln: up_folded(&format!("{p}post_attention_layernorm.weight"), hidden)?,
            w_gate: up_quant(weights, device, &format!("{p}mlp.gate_proj.weight"), inter, hidden)?,
            w_up: up_quant(weights, device, &format!("{p}mlp.up_proj.weight"), inter, hidden)?,
            w_down: up_quant(weights, device, &format!("{p}mlp.down_proj.weight"), hidden, inter)?,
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
        let angles = Self::angles(device, position, x.shape()[0], self.dim)?;
        self.forward_with_angles(x, st, &angles)
    }

    fn angles(device: &Device, position: usize, n: usize, dim: usize) -> MR<Array> {
        let rot_dim = dim / 4;
        let angles: Vec<f32> = (position..position + n)
            .flat_map(|pos| {
                (0..rot_dim / 2).map(move |i| {
                    let freq = 1e7f32.powf(-2.0 * i as f32 / rot_dim as f32);
                    pos as f32 * freq
                })
            })
            .collect();
        err(Array::from_f32(device, n, rot_dim / 2, &angles))
    }

    fn forward_with_angles(
        &self,
        x: &Array,
        st: &mut ResidentKv,
        angles: &Array,
    ) -> MR<(Array, Array)> {
        let normed = err(x.norm(&self.in_ln, 1e-6, false))?;
        let q_raw = lin(&normed, &self.w_q)?;
        let (k_raw, v_raw) = lin_pair(&normed, &self.w_k, &self.w_v)?;
        let n = x.shape()[0];
        let (q, k_new, gate) = if self.dim == 256 && n <= 2 {
            err(q_raw.decode_qk_256(&k_raw, &self.q_norm, &self.k_norm, angles))?
        } else {
            let (q_split, gate) = err(q_raw.deinterleave_qg(self.heads, self.dim))?;
            let rotate = |x: &Array, gain: &Array, heads| {
                let rows = err(x.reshape(n * heads, self.dim))?;
                let norm = err(rows.norm(gain, 1e-6, false))?;
                err(err(norm.reshape(n, heads * self.dim))?.rope(heads, angles))
            };
            (
                rotate(&q_split, &self.q_norm, self.heads)?,
                rotate(&k_raw, &self.k_norm, self.kv_heads)?,
                err(gate.sigmoid())?,
            )
        };
        let (k_all, v_all) = st.append(k_new, v_raw)?;
        let attn = err(q.attention(k_all, v_all, self.heads, self.kv_heads, n > 1))?;
        let gated = err(attn.mul(&gate))?;
        let attn_out = lin(&gated, &self.w_o)?;
        let out = mlp(
            x,
            &attn_out,
            &self.post_ln,
            &self.w_gate,
            &self.w_up,
            &self.w_down,
        )?;
        Ok((attn_out, out))
    }
}

pub(crate) const INVALID_PREFILL: &str = "non-finite LM activation or logits after synchronized prefill";
const INVALID_LAYER: &str = "non-finite LM prefill activation";
// GDN projections have different row widths, and a recurrent state is
// associated with a chunk boundary, not with an individual text token.
struct LayerTrace {
    gpu: FiniteTrace,
    sites: Vec<(usize, &'static str, Option<usize>)>,
}

impl LayerTrace {
    fn rows(&mut self, layer: usize, op: &'static str, x: &Array) -> MR<()> {
        err(self.gpu.push(x))?;
        self.sites.push((layer, op, Some(x.shape()[1])));
        Ok(())
    }

    fn state(&mut self, layer: usize, op: &'static str, x: &Array) -> MR<()> {
        err(self.gpu.push(x))?;
        self.sites.push((layer, op, None));
        Ok(())
    }
}

/// Recover once from invalid prefill activations or first logits in a reused session.
/// Never mask bad scores, retry later tokens, or swallow a Metal error.
fn checked_prefill<T>(mut run: impl FnMut(bool) -> MR<(T, Vec<f32>)>) -> MR<(T, Vec<f32>)> {
    match run(false) {
        Ok(first) if first.1.iter().all(|v| v.is_finite()) => return Ok(first),
        Ok(_) => eprintln!("ACE LM: non-finite initial logits, retrying prefill on a drained queue"),
        Err(e) if e == INVALID_LAYER => {
            eprintln!("ACE LM: invalid intermediate activation, retrying prefill on a drained queue");
        }
        Err(e) => return Err(e),
    }
    let retry = match run(true) {
        Err(e) if e == INVALID_LAYER => return Err(INVALID_PREFILL.into()),
        result => result?,
    };
    if !retry.1.iter().all(|v| v.is_finite()) {
        return Err(INVALID_PREFILL.into());
    }
    Ok(retry)
}

/// The sampler works in the projected interval. Only the Music stage has
/// a large excluded prefix, and both stop IDs precede its code range.
struct StageWindow {
    offset: u64,
    bounds: (u64, u64, u64, u64),
    stops: [u64; 2],
}

impl StageWindow {
    fn new(stage: Stage, bounds: (u64, u64, u64, u64)) -> Self {
        let offset = if stage == Stage::Music {
            STOP_IDS.into_iter().fold(bounds.0, u64::min)
        } else {
            0
        };
        Self {
            offset,
            bounds: (
                bounds.0 - offset,
                bounds.1 - offset,
                bounds.2.saturating_sub(offset),
                bounds.3.saturating_sub(offset),
            ),
            stops: STOP_IDS.map(|id| id - offset),
        }
    }
}

/// Whole looped LM on Metal. Physical layer weights reside on the
/// device once. Each logical visit has its own recurrent state.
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
    music_gpu: std::cell::OnceCell<LinAlg>,
    text_gpu: std::cell::OnceCell<LinAlg>,
    block_cache: std::cell::OnceCell<std::collections::HashMap<usize, FpBlockLayer>>,
    pub(crate) reuse_music_prefill: bool,
    music_prefill: Option<MusicPrefill>,
    pub capture_layers: bool,
    pub layer_outputs: Vec<Vec<f32>>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Generation {
    Standard,
    Prepare,
    FixedMusic,
}

impl LmMetal {
    pub fn open(
        device: Device,
        weights_path: &std::path::Path,
        cfg: LmTextConfig,
        loop_cfg: &crate::config::LoopConfig,
        depth: usize,
    ) -> MR<Self> {
        Self::open_with_plan(device, weights_path, cfg, loop_cfg, depth, false)
    }

    pub(crate) fn open_with_plan(
        device: Device,
        weights_path: &std::path::Path,
        cfg: LmTextConfig,
        loop_cfg: &crate::config::LoopConfig,
        depth: usize,
        plan: bool,
    ) -> MR<Self> {
        use crate::lm::{canonical_first, logical_layout};
        let weights = LmWeights::open(weights_path)?;
        let layout = logical_layout(loop_cfg, depth);
        let _ = canonical_first(&layout, cfg.num_layers);
        // Independent physical layers have disjoint buffers. Bound this to
        // two ranges since each large projection already has four workers.
        let load_layers = |range: std::ops::Range<usize>| -> MR<_> {
            let mut linear_layers = std::collections::HashMap::new();
            let mut full_layers = std::collections::HashMap::new();
            for physical in range {
                crate::pipeline::check_cancelled()?;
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
            Ok((linear_layers, full_layers))
        };
        let (linear_layers, full_layers, text_gpu) = std::thread::scope(|scope| -> MR<_> {
            // Text head conversion, cache validation and upload can overlap the backbone.
            let text = plan.then(|| scope.spawn(|| {
                Self::build_head(&device, &weights, &cfg, 0..cfg.music_token_range().0 as usize)
            }));
            let split = plan
                && cfg!(target_arch = "aarch64")
                && cfg.num_layers >= 2
                && std::thread::available_parallelism().is_ok_and(|n| n.get() >= 8);
            let mid = if split { cfg.num_layers / 2 } else { cfg.num_layers };
            let back = split.then(|| {
                let cancel = crate::pipeline::Cancellation::current();
                scope.spawn(move || cancel.enter(|| load_layers(mid..cfg.num_layers)))
            });
            let (mut linear_layers, mut full_layers) = load_layers(0..mid)?;
            if let Some(job) = back {
                let (linear, full) = job.join().map_err(|_| "LM layer worker panicked")??;
                linear_layers.extend(linear);
                full_layers.extend(full);
            }
            let text_gpu = match text {
                Some(job) => std::cell::OnceCell::from(
                    job.join().map_err(|_| "LM text head worker panicked")??,
                ),
                None => std::cell::OnceCell::new(),
            };
            Ok((linear_layers, full_layers, text_gpu))
        })?;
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
            music_gpu: std::cell::OnceCell::new(),
            text_gpu,
            block_cache: std::cell::OnceCell::new(),
            reuse_music_prefill: false,
            music_prefill: None,
            capture_layers: false,
            layer_outputs: Vec::new(),
        })
    }

    // Populate the planning projections before accepting a request. No
    // prompt, recurrent state, sampling or music generation is involved.
    pub(crate) fn preload_planning(&self) -> MR<()> {
        self.block_layer(0)?;
        Ok(())
    }

    pub(crate) fn finish_request(&mut self) {
        self.reset();
        self.block_cache.take();
        self.text_gpu.take();
    }

    pub fn reset(&mut self) {
        self.linear_states.clear();
        self.kv_states.clear();
        self.inj_write = None;
        self.layer_outputs.clear();
    }

    pub fn forward_hidden(&mut self, position: usize, token: u64) -> MR<Vec<f32>> {
        err(self.forward_hidden_gpu(position, token)?.to_f32())
    }

    fn forward_hidden_gpu(&mut self, position: usize, token: u64) -> MR<Array> {
        self.decode_rows(position, &[token], &[])
            .map(|(hidden, _)| hidden)
    }

    fn decode_rows(
        &mut self,
        position: usize,
        tokens: &[u64],
        taps: &[usize],
    ) -> MR<(Array, Vec<Array>)> {
        let n = tokens.len();
        if !(1..=2).contains(&n) {
            return Err("decode requires an anchor and at most one draft".into());
        }
        let mut captured = Vec::with_capacity(taps.len());
        let hidden = self.cfg.hidden_size;
        let mut embed = self
            .weights
            .embed_row(tokens[0], hidden)
            .map_err(|e| e.to_string())?;
        if n == 2 {
            embed.extend(
                self.weights
                    .embed_row(tokens[1], hidden)
                    .map_err(|e| e.to_string())?,
            );
        }
        let mut stream = err(Array::from_f32(&self.device, n, hidden, &embed))?;
        self.layer_outputs.clear();
        if self.capture_layers {
            self.layer_outputs.push(embed);
        }
        // All full-attention layers and loop visits use the same positions.
        let angles = ResidentFullLayer::angles(&self.device, position, n, self.cfg.head_dim)?;
        let mut trace = self.layer_trace(false)?;
        for (logical_index, &physical) in self.layout.iter().enumerate() {
            if physical == 8 && logical_index >= 8 && (logical_index - 8) % 8 == 0 {
                let visit = (logical_index - 8) / 8;
                if visit == 0 {
                    // Use the same single-row FP32 reduction even during verification.
                    let w = if n == 1 {
                        err(stream.linear(&self.inj_proj))?
                    } else {
                        let project = |i| err(row(&stream, i)?.linear(&self.inj_proj));
                        err(Array::concat(&[project(0)?, project(1)?], false))?
                    };
                    let w = err(w.mul(&self.inj_scale))?;
                    self.inj_write = Some(w);
                    let mut initial = self.table.row(position);
                    if n == 2 {
                        initial.extend(self.table.row(position + 1));
                    }
                    let initial = err(Array::from_f32(&self.device, n, hidden, &initial))?;
                    let write = self.inj_write.as_ref().unwrap();
                    stream = err(initial.loop_inject(
                        &self.inj_decay,
                        write,
                        self.inj_eps,
                        self.inj_ortho,
                    ))?;
                } else {
                    let write = self
                        .inj_write
                        .as_ref()
                        .ok_or("loop boundary: later visit without first visit")?;
                    stream = err(stream.loop_inject(
                        &self.inj_decay,
                        write,
                        self.inj_eps,
                        self.inj_ortho,
                    ))?;
                }
            }
            if let Some(checks) = &mut trace {
                checks.rows(logical_index, "input", &stream)?;
            }
            let (attention, out) = if self.cfg.layer_types[physical] == "linear_attention" {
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
                layer.forward(&stream, st)?
            } else {
                let layer = self.full_layers.get(&physical).unwrap();
                let st = self.kv_states.entry(logical_index).or_default();
                layer.forward_with_angles(&stream, st, &angles)?
            };
            stream = out;
            if let Some(checks) = &mut trace {
                let op = if self.cfg.layer_types[physical] == "linear_attention" {
                    "GDN projection"
                } else {
                    "attention projection"
                };
                checks.rows(logical_index, op, &attention)?;
                checks.rows(logical_index, "MLP residual", &stream)?;
            }
            if taps.contains(&logical_index) {
                captured.push(stream.clone());
            }
            if self.capture_layers {
                self.layer_outputs.push(err(stream.to_f32())?);
            }
        }
        if self.check_layers(trace, position, "decode")? {
            return Err("non-finite LM decode activation".into());
        }
        Ok((err(stream.norm(&self.final_norm, 1e-6, false))?, captured))
    }

    fn layer_trace(&self, replay: bool) -> MR<Option<LayerTrace>> {
        if replay || std::env::var_os("MMH3_ACE_CHECK_LAYERS").is_some() {
            // Three common sites plus four inputs, two pairs of carried
            // states and the unprojected gated output in a GDN block.
            let slots = self.layout.len() * (3 + 4 + 4 + 1);
            return Ok(Some(LayerTrace {
                gpu: err(FiniteTrace::new(&self.device, slots))?,
                sites: Vec::with_capacity(slots),
            }));
        }
        Ok(None)
    }

    fn check_layers(&self, trace: Option<LayerTrace>, start: usize, stage: &str) -> MR<bool> {
        if let Some(checks) = trace
            && let Some((slot, i)) = err(checks.gpu.finish())?
        {
            let (layer, op, width) = checks.sites[slot];
            let physical = self.layout[layer];
            let location = match width {
                Some(w) => format!("token {} channel {}", start + i / w, i % w),
                None => format!("chunk start {start} state lane {i}"),
            };
            eprintln!(
                "ACE LM {stage}: first invalid layer {layer} (physical {physical}) {op} {location}"
            );
            return Ok(true);
        }
        Ok(false)
    }

    /// Complete tied embedding table for diagnostics that need every logit.
    pub fn embed_lin(&self) -> &LinAlg {
        self.embed_gpu.get_or_init(|| {
            let vocab = self.cfg.vocab_size;
            let bytes = self
                .weights
                .q8_embedding(vocab, self.cfg.hidden_size, 0..vocab)
                .expect("quantize embedding table");
            let buf = self.device.buffer_from_bytes(&bytes).expect("embed upload");
            LinAlg::Q8 {
                buf,
                rows: vocab,
                cols: self.cfg.hidden_size,
            }
        })
    }

    /// Tied-embedding logits for a final hidden state (embed table
    /// uploaded once, lazily).
    pub fn logits(&self, hidden: &[f32]) -> MR<Vec<f32>> {
        let x = err(Array::from_f32(
            &self.device,
            1,
            self.cfg.hidden_size,
            hidden,
        ))?;
        err(lin(&x, self.embed_lin())?.to_f32())
    }

    fn build_head(
        device: &Device,
        weights: &LmWeights,
        cfg: &LmTextConfig,
        range: std::ops::Range<usize>,
    ) -> MR<LinAlg> {
        let vocab = cfg.vocab_size;
        let cols = cfg.hidden_size;
        let rows = range.len();
        let head = if cfg!(target_arch = "aarch64") && cols.is_multiple_of(1024) {
            let padded = rows.next_multiple_of(32);
            let name = format!("head-{}-{}-{vocab}", range.start, range.end);
            cached_head(weights, device, &name, padded, cols, || {
                let mut bytes = weights.q8_embedding(vocab, cols, range)?;
                bytes.resize(padded * (cols / 32) * 34, 0);
                Ok(bytes)
            })?
        } else {
            let bytes = weights.q8_embedding(vocab, cols, range)?;
            LinAlg::Q8 {
                buf: err(device.buffer_from_bytes(&bytes))?,
                rows,
                cols,
            }
        };
        Ok(head)
    }

    /// Text stages mask every music code. Music needs the two earlier stop IDs.
    /// The two lazy projections overlap by only 33 rows, and diagnostic callers
    /// that have already loaded the complete table can reuse it directly.
    fn stage_logits(&self, x: &Array, start: usize) -> MR<Vec<f32>> {
        let vocab = self.cfg.vocab_size;
        let (cache, range) = if start == 0 {
            (&self.text_gpu, 0..self.cfg.music_token_range().0 as usize)
        } else {
            (&self.music_gpu, start..vocab)
        };
        if let Some(LinAlg::Q8 { buf, rows, cols }) = self.embed_gpu.get() {
            return err(err(x.linear_q8_0_range(buf, *rows, *cols, range))?.to_f32());
        }
        let rows = range.len();
        if cache.get().is_none() {
            let head = Self::build_head(&self.device, &self.weights, &self.cfg, range)?;
            let _ = cache.set(head);
        }
        let mut logits = err(lin(x, cache.get().unwrap())?.to_f32())?;
        logits.truncate(rows);
        Ok(logits)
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
        let mut sampling = if greedy {
            Sampling::greedy()
        } else {
            Sampling::defaults(stage)
        };
        if !greedy {
            if let Some(t) = temp_override {
                sampling.temperature = t.clamp(0.05, 2.0);
            }
            if let Some(p) = top_p_override {
                sampling.top_p = p.clamp(0.0, 1.0);
            }
        }
        let (ids, mut text, _) = self.generate_ids(
            prefix_ids,
            cap,
            stage,
            seed,
            &sampling,
            marker.map(|m| (tok, m)),
            None,
            None,
        )?;
        if marker.is_none() {
            text = tok.decode(&ids.iter().map(|&i| i as u32).collect::<Vec<u32>>());
        }
        Ok((ids, text))
    }

    pub(crate) fn music_range(&self) -> (u64, u64) {
        self.cfg.music_token_range()
    }

    pub(crate) fn speculate(
        &mut self,
        prefix: &[u64],
        cap: usize,
        seed: u64,
        sampling: &Sampling,
        bounds: (u64, u64),
        drafter: &mut crate::drafter_metal::DrafterMetal,
    ) -> MR<(Vec<u64>, crate::engine::SpecStats)> {
        if bounds != self.cfg.music_token_range() {
            return Err("drafter and target music ranges differ".into());
        }
        let (ids, _, stats) = self.generate_ids(
            prefix,
            cap,
            Stage::Music,
            seed,
            sampling,
            None,
            Some(drafter),
            None,
        )?;
        Ok((ids, stats))
    }

    // A two-row step writes the anchor to the spare GDN buffer before
    // processing the draft. Drop the second KV row and select the anchor.
    fn reject_last(&mut self, rows: usize) -> MR<()> {
        for st in self.linear_states.values_mut() {
            st.toggle = !st.toggle;
        }
        for kv in self.kv_states.values_mut() {
            for buf in [&mut kv.k, &mut kv.v].into_iter().flatten() {
                err(buf.truncate_rows(rows))?;
            }
        }
        Ok(())
    }

    pub(crate) fn prepare_music_prefix(&mut self, prefix: &[u64]) -> MR<()> {
        self.reuse_music_prefill = true;
        self.generate_inner(prefix, 1, Stage::Music, 0, &Sampling::defaults(Stage::Music),
            None, None, None, Generation::Prepare, &[])?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn generate_ids(
        &mut self,
        prefix_ids: &[u64],
        cap: usize,
        stage: Stage,
        seed: u64,
        sampling: &Sampling,
        marker: Option<(&mmh3_core::tokenizer::Tokenizer, &str)>,
        drafter: Option<&mut crate::drafter_metal::DrafterMetal>,
        on_music: Option<&mut dyn FnMut(u64) -> MR<()>>,
    ) -> MR<(Vec<u64>, String, crate::engine::SpecStats)> {
        self.generate_inner(prefix_ids, cap, stage, seed, sampling, marker, drafter, on_music, Generation::Standard, &[])
    }

    // Replay the prefix with normal EOS handling for free-length generation.
    pub(crate) fn resume_music(
        &mut self, prefix: &[u64], cap: usize, seed: u64, sampling: &Sampling,
        saved: &[u64], emit: Option<&mut dyn FnMut(u64) -> MR<()>>,
    ) -> MR<(Vec<u64>, String, crate::engine::SpecStats)> {
        let (lo, hi) = self.music_range();
        if saved.len() > cap || saved.iter().any(|&c| c > hi - lo) {
            return Err("invalid saved music codes".into());
        }
        self.generate_inner(
            prefix, cap, Stage::Music, seed, sampling, None, None, emit, Generation::Standard, saved,
        )
    }

    // Edits must occupy the entire selection without moving the suffix.
    pub(crate) fn fill_music(
        &mut self, prefix: &[u64], count: usize, seed: u64, sampling: &Sampling,
        saved: &[u64], mut emit: Option<&mut dyn FnMut(u64) -> MR<()>>,
    ) -> MR<Vec<u64>> {
        let (lo, hi) = self.music_range();
        if saved.len() > count || saved.iter().any(|&c| c > hi-lo) {
            return Err("invalid saved music codes".into());
        }
        // A completed section can flow directly into DiT without opening
        // a new recurrent sequence or sampling another candidate.
        if saved.len() == count {
            for &code in saved {
                if let Some(send) = &mut emit { send(lo + code)?; }
            }
            return Ok(saved.to_vec());
        }
        let (ids, _, _) = self.generate_inner(
            prefix, count, Stage::Music, seed, sampling, None, None, emit, Generation::FixedMusic, saved,
        )?;
        if ids.len() != count || ids.iter().any(|id| !(lo..=hi).contains(id)) {
            return Err("incomplete fixed-length music".into());
        }
        Ok(ids.into_iter().map(|id| id - lo).collect())
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_inner(
        &mut self,
        prefix_ids: &[u64],
        cap: usize,
        stage: Stage,
        seed: u64,
        sampling: &Sampling,
        marker: Option<(&mmh3_core::tokenizer::Tokenizer, &str)>,
        mut drafter: Option<&mut crate::drafter_metal::DrafterMetal>,
        mut on_music: Option<&mut dyn FnMut(u64) -> MR<()>>,
        mode: Generation,
        saved: &[u64],
    ) -> MR<(Vec<u64>, String, crate::engine::SpecStats)> {
        const TAPS: &[usize] = &[1, 6, 23, 26, 29];
        let mut stats = crate::engine::SpecStats::default();
        if cap < 3 || !cfg!(target_arch = "aarch64") {
            if let Some(d) = drafter.take() {
                d.reset_context();
            }
        }
        let device = self.device.clone();
        let _encoder = device.reuse_compute_encoder();
        let profile = std::env::var_os("MMH3_ACE_PROFILE").map(|_| std::time::Instant::now());
        let mut decode_start = None;
        let bounds = self.cfg.stage_bounds();
        let mut rng = Rng::new(seed);
        // Block prefill (FP32 batched path) in 256-token chunks: the
        // sequential Q8_0 path spends most of long-prefix time in
        // per-token dispatch latency. States/hidden carry over
        // exactly; subsequent decode steps use the Q8_0 path.
        let offset = StageWindow::new(stage, bounds).offset as usize;
        // Do not sample or advance the seed until prefill has produced finite
        // scores. A retry uses fresh scratch, isolated dispatches and layer probes.
        // A take changes the RNG, never the unsampled prefill. Cache a
        // single exact prefix only. DSpark needs its own taps and context.
        let cacheable = self.reuse_music_prefill && stage == Stage::Music
            && drafter.is_none() && cap > 0 && !self.capture_layers;
        let (mut hidden, mut first_scores) = if cacheable
            && let Some(saved) = &self.music_prefill
            && saved.ids == prefix_ids
        {
            let result = (saved.hidden.clone(), saved.logits.clone());
            let state = saved.fork()?;
            self.reset();
            self.restore(state);
            if profile.is_some() { eprintln!("LM music prefill reused"); }
            result
        } else {
            if cacheable { self.music_prefill = None; }
            let result = checked_prefill(|isolated| {
                self.reset();
                let _replay = if isolated {
                    crate::pipeline::check_cancelled()?;
                    Some(err(device.synchronous_replay())?)
                } else {
                    None
                };
                if let Some(d) = drafter.as_deref_mut() {
                    d.reset_context();
                }
                let mut position = 0usize;
                let mut hidden = None;
                for chunk in prefix_ids.chunks(256) {
                    let layers = if drafter.is_some() { TAPS } else { &[] };
                    let (hs, taps) = self.prefill_gpu(position, chunk, layers, isolated)?;
                    if let Some(d) = drafter.as_deref_mut() {
                        let context = err(Array::concat(&taps, true))?;
                        d.append_gpu(&context, position)?;
                    }
                    hidden = Some(row(&hs, chunk.len() - 1)?);
                    position += chunk.len();
                }
                let hidden = hidden.ok_or("generate_stage: empty prefix")?;
                let scores = if cap > 0 {
                    self.stage_logits(&hidden, offset)?
                } else {
                    Vec::new()
                };
                if let Some(i) = scores.iter().position(|x| !x.is_finite()) {
                    let bad_hidden = err(hidden.first_nonfinite())?;
                    eprintln!(
                        "ACE LM {stage:?} prefix={position} replay={isolated}: invalid score {i}, first invalid hidden index {bad_hidden:?}"
                    );
                }
                Ok((hidden, scores))
            })?;
            if cacheable {
                self.music_prefill = Some(MusicPrefill {
                    ids: prefix_ids.to_vec(),
                    hidden: result.0.clone(),
                    logits: result.1.clone(),
                    state: self.snapshot()?,
                });
            }
            result
        };
        if mode == Generation::Prepare {
            debug_assert!(cacheable);
            return Ok((Vec::new(), String::new(), stats));
        }
        // Streaming music is the last stage of this session. Release the
        // BF16 prefill projections and text head before loading the DiT.
        if on_music.is_some() || mode == Generation::FixedMusic {
            self.block_cache.take();
            self.text_gpu.take();
        }
        let mut position = prefix_ids.len();
        // History stays in local score order. The model and tokenizer see global IDs.
        let window = StageWindow::new(stage, bounds);
        let mut ids: Vec<u64> = Vec::new();
        let mut text = String::new();
        let sample = |scores: &mut [f32], history: &[u64], rng: &mut Rng| -> MR<u64> {
            // Each candidate must be finite. Avoid a short-circuit branch per
            // vocabulary entry so LLVM can vectorize the full check.
            if !scores.iter().fold(true, |ok, v| ok & v.is_finite()) {
                let lane = scores.iter().position(|v| !v.is_finite()).unwrap();
                return Err(format!(
                    "non-finite {stage:?} logits at position {}, output lane {lane}",
                    prefix_ids.len() + history.len(),
                ));
            }
            Ok(pick_projected(
                scores,
                stage,
                window.bounds,
                // A fixed edit masks EOS along with all other non-music IDs.
                if mode == Generation::FixedMusic { &[] } else { &window.stops },
                history,
                sampling,
                rng,
            ))
        };
        let mut pending = if cap > 0 && saved.is_empty() {
            Some(sample(&mut first_scores, &ids, &mut rng)?)
        } else {
            None
        };
        drop(first_scores);
        let mut trial_start = None;
        let mut trial_per_token = std::time::Duration::ZERO;
        let mut serial = Vec::with_capacity(2);
        while ids.len() < cap {
            crate::pipeline::check_cancelled()?;
            // Rebuild partial-section KV/GDN state in the original token
            // order. Each fixed music draw consumes one random number.
            let local = if let Some(&code) = saved.get(ids.len()) {
                rng.next_f64();
                window.bounds.0 + code
            } else {
                match pending.take() {
                    Some(verified) => verified,
                    None => sample(&mut self.stage_logits(&hidden, offset)?, &ids, &mut rng)?,
                }
            };
            ids.push(local);
            let token = local + window.offset;
            if STOP_IDS.contains(&token) {
                break;
            }
            if let Some(emit) = on_music.as_mut() {
                emit(token)?;
            }
            if let Some((tok, m)) = marker {
                text.push_str(&tok.decode(&[token as u32]));
                if text.contains(m) {
                    break;
                }
            }
            if ids.len() >= cap {
                break;
            }
            if ids.len() == 1 {
                decode_start = profile.map(|_| std::time::Instant::now());
            }
            // Never speculate across a stop/cap. Limit wasted work on musical
            // passages where the draft distribution poorly predicts the target.
            if ids.len() + 1 >= cap
                || (stats.proposed >= 3 && stats.accepted_drafts * 2 < stats.proposed)
            {
                drafter = None;
            }
            let Some(d) = drafter.as_deref_mut() else {
                hidden = self.forward_hidden_gpu(position, token)?;
                position += 1;
                continue;
            };
            // A high hit rate alone does not pay for an expensive draft.
            // After a promising three-pair trial, time two useful serial steps.
            // Both measurements end with a synchronized target score read.
            if stats.proposed == 3 && serial.len() < 2 {
                let now = std::time::Instant::now();
                if serial.is_empty() {
                    trial_per_token = now.duration_since(trial_start.unwrap())
                        / (stats.proposed + stats.accepted_drafts) as u32;
                }
                let (one, taps) = self.decode_rows(position, &[token], TAPS)?;
                pending = Some(sample(&mut self.stage_logits(&one, offset)?, &ids, &mut rng)?);
                serial.push(now.elapsed());
                let best = *serial.iter().min().unwrap();
                if serial.len() == 2 && trial_per_token >= best {
                    if profile.is_some() {
                        eprintln!(
                            "Draft trial {trial_per_token:?}/token, serial {best:?}/token, switching to serial"
                        );
                    }
                    drafter = None;
                } else {
                    d.append_gpu(&err(Array::concat(&taps, true))?, position)?;
                }
                position += 1;
                continue;
            }
            trial_start.get_or_insert_with(std::time::Instant::now);
            stats.rounds += 1;
            let query = d.query(token, position)?;
            let bias = d.music_bias(token, offset)?;
            let first = if query.shape()[0] == 1 {
                query
            } else {
                row(&query, 0)?
            };
            let mut scores = self.stage_logits(&first, offset)?;
            for (score, bias) in scores.iter_mut().zip(err(bias.to_f32())?) {
                *score += bias;
            }
            let draft = sample(&mut scores, &ids, &mut rng.clone())?;
            stats.proposed += 1;
            let (pair, taps) = self.decode_rows(position, &[token, draft + window.offset], TAPS)?;
            let actual = sample(&mut self.stage_logits(&row(&pair, 0)?, offset)?, &ids, &mut rng)?;
            let accepted = actual == draft && !window.stops.contains(&draft);
            let committed = if accepted {
                stats.accepted_drafts += 1;
                ids.push(actual);
                if let Some(emit) = on_music.as_mut() {
                    emit(actual + window.offset)?;
                }
                hidden = row(&pair, 1)?;
                2
            } else {
                self.reject_last(position + 1)?;
                // Already sampled with the target RNG. Reuse this draw on the next step.
                pending = Some(actual);
                1
            };
            if let Some(write) = &self.inj_write {
                self.inj_write = Some(row(write, committed - 1)?);
            }
            let mut context = err(Array::concat(&taps, true))?;
            err(context.truncate_rows(committed))?;
            d.append_gpu(&context, position)?;
            position += committed;
        }
        if let (Some(start), Some(decode)) = (profile, decode_start) {
            let elapsed = decode.elapsed().as_secs_f64();
            eprintln!(
                "{stage:?} first={:.4}s decode={} in {elapsed:.4}s ({:.3} tok/s) prefix={}",
                decode.duration_since(start).as_secs_f64(),
                ids.len() - 1,
                (ids.len() - 1) as f64 / elapsed,
                prefix_ids.len(),
            );
        }
        for id in &mut ids {
            *id += window.offset;
        }
        Ok((ids, text, stats))
    }

    fn block_layer(&self, physical: usize) -> MR<FpBlockLayer> {
        if self.block_cache.get().is_none() {
            let upf = |name: &str, rows: usize, cols: usize| -> MR<PrefillWeight> {
                let (bytes, dtype) = self.weights.projection(name, rows, cols)?;
                if cfg!(target_arch = "aarch64") && dtype == mmh3_core::safetensors::DType::BF16
                    && rows.is_multiple_of(64) && cols.is_multiple_of(32)
                {
                    let buffer = err(self.device.buffer_from_bytes(bytes))?;
                    Ok(PrefillWeight::BFloat { buffer, rows })
                } else {
                    let data = self.weights.f32_tensor(name)?;
                    Ok(PrefillWeight::Dense(err(Array::from_f32(&self.device, rows, cols, &data))?))
                }
            };
            let mut map = std::collections::HashMap::new();
            for p in 0..self.cfg.num_layers {
                crate::pipeline::check_cancelled()?;
                if self.cfg.layer_types[p] == "linear_attention" {
                    let r = self.linear_layers.get(&p).expect("linear layer");
                    let lp = LmWeights::layer_prefix(p);
                    let d = &self.cfg;
                    map.insert(
                        p,
                        FpBlockLayer::Lin {
                            w_qkv: upf(&format!("{lp}linear_attn.in_proj_qkv.weight"), 3 * d.linear_num_value_heads * d.linear_value_head_dim, d.hidden_size)?,
                            w_z: upf(&format!("{lp}linear_attn.in_proj_z.weight"), d.linear_num_value_heads * d.linear_value_head_dim, d.hidden_size)?,
                            w_out: upf(&format!("{lp}linear_attn.out_proj.weight"), d.hidden_size, d.linear_num_value_heads * d.linear_value_head_dim)?,
                            w_gate: upf(&format!("{lp}mlp.gate_proj.weight"), d.intermediate_size, d.hidden_size)?,
                            w_up: upf(&format!("{lp}mlp.up_proj.weight"), d.intermediate_size, d.hidden_size)?,
                            w_down: upf(&format!("{lp}mlp.down_proj.weight"), d.hidden_size, d.intermediate_size)?,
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
                    let lp = LmWeights::layer_prefix(p);
                    let d = &self.cfg;
                    map.insert(
                        p,
                        FpBlockLayer::Full {
                            w_q: upf(&format!("{lp}self_attn.q_proj.weight"), d.num_attention_heads * d.head_dim * 2, d.hidden_size)?,
                            w_k: upf(&format!("{lp}self_attn.k_proj.weight"), d.num_key_value_heads * d.head_dim, d.hidden_size)?,
                            w_v: upf(&format!("{lp}self_attn.v_proj.weight"), d.num_key_value_heads * d.head_dim, d.hidden_size)?,
                            w_o: upf(&format!("{lp}self_attn.o_proj.weight"), d.hidden_size, d.num_attention_heads * d.head_dim)?,
                            w_gate: upf(&format!("{lp}mlp.gate_proj.weight"), d.intermediate_size, d.hidden_size)?,
                            w_up: upf(&format!("{lp}mlp.up_proj.weight"), d.intermediate_size, d.hidden_size)?,
                            w_down: upf(&format!("{lp}mlp.down_proj.weight"), d.hidden_size, d.intermediate_size)?,
                            in_ln: r.in_ln.clone(),
                            post_ln: r.post_ln.clone(),
                            q_norm: r.q_norm.clone(),
                            k_norm: r.k_norm.clone(),
                        },
                    );
                }
            }
            self.block_cache.set(map).map_err(|_| "duplicate prefill cache")?;
        }
        self.block_cache.get().and_then(|cache| cache.get(&physical))
            .cloned().ok_or_else(|| "block layer missing".into())
    }

    /// Deep snapshot of all mutable state (for speculative rollback).
    pub fn snapshot(&self) -> MR<BlockSnapshot> {
        let mut linear = std::collections::HashMap::new();
        for (k, st) in &self.linear_states {
            // Snapshot the live pair, independent of the last scan's parity.
            let (s, conv) = st.active();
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

    /// Batched forward over `tokens` at consecutive positions
    /// `start_pos..`. Returns (per-position final-normed hidden,
    /// tap outputs per requested logical layer: taps[tap_idx][pos] ->
    /// [hidden]). Leaves state after the last token, exactly as a
    /// sequential loop of forward_hidden would (modulo FP32 vs Q8_0
    /// projection paths).
    pub fn forward_block(
        &mut self,
        start_pos: usize,
        tokens: &[u64],
        tap_logical: &[usize],
    ) -> MR<(Vec<Vec<f32>>, Vec<Vec<Vec<f32>>>)> {
        let (normed, taps) = self.prefill_gpu(start_pos, tokens, tap_logical, false)?;
        let read_rows = |a: Array| -> MR<Vec<Vec<f32>>> {
            Ok(err(a.to_f32())?
                .chunks_exact(self.cfg.hidden_size)
                .map(<[f32]>::to_vec)
                .collect())
        };
        Ok((
            read_rows(normed)?,
            taps.into_iter().map(read_rows).collect::<MR<_>>()?,
        ))
    }

    /// Keep target taps and the final hidden row resident through the first sample.
    fn prefill_gpu(
        &mut self,
        start_pos: usize,
        tokens: &[u64],
        tap_logical: &[usize],
        isolated: bool,
    ) -> MR<(Array, Vec<Array>)> {
        let hidden = self.cfg.hidden_size;
        let k = tokens.len();
        let mut host = Vec::with_capacity(k * hidden);
        for &t in tokens {
            host.extend(self.weights.embed_row(t, hidden).map_err(|e| e.to_string())?);
        }
        let mut stream = err(Array::from_f32(&self.device, k, hidden, &host))?;
        let mut taps = vec![None; tap_logical.len()];
        let mut block_write: Option<Array> = None;
        let mut trace = self.layer_trace(isolated)?;
        let layout = self.layout.clone();
        let cfg = self.cfg.clone();
        for (logical_index, &physical) in layout.iter().enumerate() {
            if physical == 8 && logical_index >= 8 && (logical_index - 8) % 8 == 0 {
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
                    stream = self.inject_rows(&stream, write)?;
                }
            }
            crate::pipeline::check_cancelled()?;
            let layer = self.block_layer(physical)?;
            stream = match &layer {
                FpBlockLayer::Lin {
                    w_qkv, w_z, w_out, w_gate, w_up, w_down, in_ln, post_ln,
                    conv_w, dt_bias, neg_exp_a, norm_w, w_a, w_b,
                } => {
                    let normed = err(stream.norm(in_ln, 1e-6, false))?;
                    if let Some(checks) = &mut trace {
                        checks.rows(logical_index, "input RMS", &normed)?;
                    }
                    let qkv_all = w_qkv.apply(&normed)?;
                    let z_all = w_z.apply(&normed)?;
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
                    let (s, conv) = st.active();
                    let (s_out, conv_out) = st.spare();
                    if let Some(checks) = &mut trace {
                        checks.rows(logical_index, "QKV", &qkv_all)?;
                        checks.rows(logical_index, "Z", &z_all)?;
                        checks.rows(logical_index, "decay", &a_all)?;
                        checks.rows(logical_index, "beta", &b_all)?;
                        checks.state(logical_index, "GDN input", s)?;
                        checks.state(logical_index, "convolution input", conv)?;
                    }
                    let gated_all = err(qkv_all.gdn_prefill(
                        &a_all, &b_all, &z_all, conv_w, dt_bias, neg_exp_a, norm_w,
                        s, conv, s_out, conv_out,
                        cfg.linear_num_value_heads, cfg.linear_key_head_dim,
                        cfg.linear_value_head_dim, cfg.linear_num_key_heads, qkv_all.shape()[1],
                    ))?;
                    if let Some(checks) = &mut trace {
                        checks.rows(logical_index, "GDN gated", &gated_all)?;
                        checks.state(logical_index, "GDN output", s_out)?;
                        checks.state(logical_index, "convolution output", conv_out)?;
                    }
                    st.toggle = !st.toggle;
                    let attn_out = w_out.apply(&gated_all)?;
                    if let Some(checks) = &mut trace {
                        checks.rows(logical_index, "GDN projection", &attn_out)?;
                    }
                    let stream2 = err(stream.add(&attn_out))?;
                    let y = err(stream2.norm(post_ln, 1e-6, false))?;
                    let gate = w_gate.apply(&y)?;
                    let up = w_up.apply(&y)?;
                    let act = err(gate.swiglu_with(&up))?;
                    let mlp_out = w_down.apply(&act)?;
                    err(stream2.add(&mlp_out))?
                }
                FpBlockLayer::Full {
                    w_q, w_k, w_v, w_o, w_gate, w_up, w_down, in_ln, post_ln, q_norm, k_norm,
                } => {
                    let heads = cfg.num_attention_heads;
                    let kv_heads = cfg.num_key_value_heads;
                    let dim = cfg.head_dim;
                    let normed = err(stream.norm(in_ln, 1e-6, false))?;
                    if let Some(checks) = &mut trace {
                        checks.rows(logical_index, "input RMS", &normed)?;
                    }
                    let q_raw = w_q.apply(&normed)?;
                    let k_raw = w_k.apply(&normed)?;
                    let v_raw = w_v.apply(&normed)?;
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
                    let (k_all, v_all) = st.append(k_block, v_raw)?;
                    let attn_all = err(q.attention(k_all, v_all, heads, kv_heads, true))?;
                    let gated = err(attn_all.mul(&err(gate.sigmoid())?))?;
                    let attn_out = w_o.apply(&gated)?;
                    if let Some(checks) = &mut trace {
                        checks.rows(logical_index, "attention projection", &attn_out)?;
                    }
                    let stream2 = err(stream.add(&attn_out))?;
                    let y = err(stream2.norm(post_ln, 1e-6, false))?;
                    let gate_mlp = w_gate.apply(&y)?;
                    let up = w_up.apply(&y)?;
                    let act = err(gate_mlp.swiglu_with(&up))?;
                    let mlp_out = w_down.apply(&act)?;
                    err(stream2.add(&mlp_out))?
                }
            };
            if let Some(checks) = &mut trace {
                checks.rows(logical_index, "MLP residual", &stream)?;
            }
            for (slot, &index) in taps.iter_mut().zip(tap_logical) {
                if index == logical_index {
                    *slot = Some(stream.clone());
                }
            }
        }
        let stage = if isolated { "prefill replay" } else { "prefill" };
        if self.check_layers(trace, start_pos, stage)? {
            return Err(INVALID_LAYER.into());
        }
        if let Some(w) = &block_write {
            self.inj_write = Some(err(w.slice(k - 1, 1, 0, hidden))?);
        }
        let normed = err(stream.norm(&self.final_norm, 1e-6, false))?;
        let taps = taps.into_iter().collect::<Option<Vec<_>>>().ok_or("unknown logical tap layer")?;
        Ok((normed, taps))
    }

    fn inject_rows(&self, state: &Array, write: &Array) -> MR<Array> {
        err(state.loop_inject(&self.inj_decay, write, self.inj_eps, self.inj_ortho))
    }
}


/// Keep the original BF16 bits resident and expand into threadgroup memory
/// on demand. Projections and recurrent states still use FP32 arithmetic.
#[derive(Clone)]
enum PrefillWeight {
    BFloat { buffer: Buffer, rows: usize },
    Dense(Array),
}

impl PrefillWeight {
    fn apply(&self, x: &Array) -> MR<Array> {
        match self {
            Self::BFloat { buffer, rows } => err(x.linear_bf16_tiles(buffer, *rows)),
            Self::Dense(weight) => err(x.linear(weight)),
        }
    }
}

#[derive(Clone)]
enum FpBlockLayer {
    Lin {
        w_qkv: PrefillWeight,
        w_z: PrefillWeight,
        w_out: PrefillWeight,
        w_gate: PrefillWeight,
        w_up: PrefillWeight,
        w_down: PrefillWeight,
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
        w_q: PrefillWeight,
        w_k: PrefillWeight,
        w_v: PrefillWeight,
        w_o: PrefillWeight,
        w_gate: PrefillWeight,
        w_up: PrefillWeight,
        w_down: PrefillWeight,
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

struct MusicPrefill {
    ids: Vec<u64>,
    hidden: Array,
    logits: Vec<f32>,
    state: BlockSnapshot,
}

impl MusicPrefill {
    fn fork(&self) -> MR<BlockSnapshot> {
        // KV append is copy-on-write. GDN writes into alternating banks,
        // so every take needs independent live recurrent and convolution data.
        let mut linear = std::collections::HashMap::new();
        for (&id, (s, conv)) in &self.state.linear {
            linear.insert(id, (copy_state(s)?, copy_state(conv)?));
        }
        Ok(BlockSnapshot {
            linear,
            kv: self.state.kv.clone(),
            inj_write: self.state.inj_write.clone(),
        })
    }
}

pub struct BlockSnapshot {
    linear: std::collections::HashMap<usize, (Array, Array)>,
    kv: std::collections::HashMap<usize, (Option<Array>, Option<Array>)>,
    inj_write: Option<Array>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gdn_prefill_crosses_token_512_with_the_same_state_as_one_scan() -> MR<()> {
        let device = err(Device::new())?;
        let _scope = device.reuse_compute_encoder();
        let constant = |n, v| err(Array::from_f32(&device, 1, n, &vec![v; n]));
        let input: Vec<_> = (0..513 * 384)
            .map(|i| ((i * 37 % 503) as f32 - 251.0) / 512.0)
            .collect();
        let qkv = err(Array::from_f32(&device, 513, 384, &input))?;
        let gate = constant(513, 0.1)?;
        let z = constant(513 * 128, 0.5)?;
        let weights = constant(384 * 4, 0.25)?;
        let bias = constant(1, 0.125)?;
        let decay = constant(1, -0.2)?;
        let norm = constant(128, 1.0)?;
        let scan = |parts: &[usize]| -> MR<_> {
            let mut st = ResidentLinearState::zero(&device, 1, 128, 128, 384)?;
            // A first partial write to either spare buffer must be detectable.
            st.s_alt = constant(128 * 128, f32::NAN)?;
            st.conv_alt = constant(384 * 3, f32::NAN)?;
            let mut outputs = Vec::new();
            let mut start = 0;
            for &n in parts {
                let x = err(qkv.slice(start, n, 0, 384))?;
                let g = err(gate.slice(0, 1, start, n))?;
                let v = err(z.slice(0, 1, start * 128, n * 128))?;
                let (s, conv) = st.active();
                let (s_out, conv_out) = st.spare();
                outputs.push(err(x.gdn_prefill(
                    &g, &g, &v, &weights, &bias, &decay, &norm,
                    s, conv, s_out, conv_out, 1, 128, 128, 1, 384,
                ))?);
                st.toggle = !st.toggle;
                start += n;
            }
            let (s, conv) = st.active();
            let mut values = Vec::new();
            for array in outputs.iter().chain([s, conv]) {
                values.extend(err(array.to_f32())?);
            }
            assert!(values.iter().all(|v| v.is_finite()));
            assert!(values[512 * 128..513 * 128].iter().any(|&v| v != 0.0));
            Ok(values)
        };
        let reference = scan(&[513])?;
        let split = scan(&[256, 256, 1])?;
        assert_eq!(split.len(), reference.len());
        assert_eq!(split.iter().zip(reference).position(|(a, b)| *a != b), None);
        Ok(())
    }

    #[test]
    fn direct_bf16_tiles_match_staged_encoding() {
        for (rows, cols) in [(32, 1024), (64, 2048), (384, 6144)] {
            let mut bytes: Vec<u8> = (0..rows * cols)
                .flat_map(|i| {
                    let magnitude = 0x3800u16 + ((i * 53) % 2047) as u16;
                    (magnitude | if i % 3 == 0 { 0x8000 } else { 0 }).to_le_bytes()
                })
                .collect();
            bytes[..64].fill(0);
            let mut reference = crate::quant::encode_bf16_q8(&bytes);
            pack_q8_tiles(&mut reference, cols);
            let actual = crate::quant::encode_bf16_tiles(&bytes, cols);
            assert!(actual == reference, "mismatch at {rows} × {cols}");
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn tiled_lm_weights_preserve_q8_scores() {
        let dev = Device::shared().unwrap();
        let _scope = dev.reuse_compute_encoder();
        for cols in [2048, 6144] {
            let rows = 64;
            let data: Vec<_> = (0..rows * cols)
                .map(|i| ((i * 71 % 1019) as f32 - 509.0) / 1000.0)
                .collect();
            let x = Array::from_f32(&dev, 1, cols, &data[4..4 + cols]).unwrap();
            let mut bytes = encode_q8_0(&data, rows, cols);
            // Exercise every 10-bit ID, including nonzero high bits.
            for (index, block) in bytes.chunks_exact_mut(34).enumerate() {
                let scale = 0x1c00u16 + (index % 1024) as u16;
                block[..2].copy_from_slice(&scale.to_le_bytes());
            }
            let reference = dev.buffer_from_bytes(&bytes).unwrap();
            pack_q8_tiles(&mut bytes, cols);
            let tiled = dev.buffer_from_bytes(&bytes).unwrap();
            let packed = dev.buffer_from_bytes(&compress_scales(&bytes).unwrap()).unwrap();
            let expected = x.linear_q8_0_simd(&reference, rows, cols).unwrap();
            let got = x.linear_q8_0_tiled(&tiled, rows, cols).unwrap();
            let first = expected.to_f32().unwrap();
            assert_eq!(got.to_f32().unwrap(), first);
            let second = Array::from_f32(&dev, 1, cols, &data[39..39 + cols]).unwrap();
            let pair = Array::concat(&[x.clone(), second.clone()], false).unwrap();
            let verified = pair.linear_q8_0_tiled(&tiled, rows, cols).unwrap();
            let next = second.linear_q8_0_simd(&reference, rows, cols).unwrap();
            assert_eq!(
                verified.to_f32().unwrap(),
                [first.clone(), next.to_f32().unwrap()].concat()
            );
            let both = pair.linear_q8_0_tiled(&packed, rows, cols).unwrap();
            assert_eq!(both.to_f32().unwrap(), verified.to_f32().unwrap());
            let (left, right) = x.tiled_parallel((&tiled, rows), (&packed, rows)).unwrap();
            assert_eq!(left.to_f32().unwrap(), first);
            assert_eq!(right.to_f32().unwrap(), first);
            let fused = x.tiled_swiglu(&packed, &tiled, rows).unwrap();
            let split = left.swiglu_with(&right).unwrap();
            assert_eq!(fused.to_f32().unwrap(), split.to_f32().unwrap());
            let sum = x.tiled_add(&packed, rows, &next).unwrap();
            assert_eq!(
                sum.to_f32().unwrap(),
                next.add(&expected).unwrap().to_f32().unwrap()
            );
        }
    }

    #[test]
    fn prefill_recovery_rejects_bad_intermediates_before_caching() {
        let mut passes = Vec::new();
        let recovered = checked_prefill(|replay| {
            passes.push(replay);
            if !replay {
                return Err(INVALID_LAYER.into());
            }
            Ok(((), vec![1.0]))
        });
        assert_eq!(recovered.unwrap().1, [1.0]);
        assert_eq!(passes, [false, true]);
        assert_eq!(
            checked_prefill::<()>(|_| Err(INVALID_LAYER.into())).unwrap_err(),
            INVALID_PREFILL
        );
    }

    #[test]
    fn prefill_recovery_is_bounded_and_returns_only_fresh_scores() {
        let mut attempts = Vec::new();
        let recovered = checked_prefill(|isolated| {
            attempts.push(isolated);
            Ok(if isolated {
                (2, vec![1.0])
            } else {
                (1, vec![f32::NAN])
            })
        })
        .unwrap();
        assert_eq!(recovered, (2, vec![1.0]));
        assert_eq!(attempts, [false, true]);
        let mut count = 0;
        assert!(
            checked_prefill(|_| {
                count += 1;
                Ok(((), vec![f32::INFINITY]))
            })
            .is_err()
        );
        assert_eq!(count, 2);
        assert_eq!(
            checked_prefill::<()>(|_| Err("device error".into())).unwrap_err(),
            "device error"
        );
    }

    #[test]
    fn joint_gdn_dispatch_matches_separate_projections() {
        let device = Device::new().unwrap();
        let data: Vec<_> = (0..64 * 2048).map(|i| ((i * 37 % 511) as f32 - 255.0) / 512.0).collect();
        let x = Array::from_f32(&device, 1, 2048, &data[..2048]).unwrap();
        let a = Array::from_f32(&device, 16, 2048, &data[..16 * 2048]).unwrap();
        let b = Array::from_f32(&device, 16, 2048, &data[16 * 2048..32 * 2048]).unwrap();
        let weight = |rows, raw| {
            let bytes = encode_q8_0(&data[..rows * 2048], rows, 2048);
            device.buffer_from_bytes(&prepare_tiles(bytes, 2048, raw)).unwrap()
        };
        let q = weight(64, false);
        let z = weight(32, true);
        let (q0, z0) = x.tiled_parallel((&q, 64), (&z, 32)).unwrap();
        let (a0, b0) = x.gdn_gates(&a, &b).unwrap();
        let (q1, z1, a1, b1) = x.tiled_gdn((&q, 64), (&z, 32), &a, &b).unwrap();
        // All fixture weights are exact multiples of 1/512 in [-0.5, 0.5].
        let bits: Vec<_> = data[..32 * 2048].iter()
            .flat_map(|w| ((w.to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        let (wa, wb) = bits.split_at(16 * 2048 * 2);
        let gates = device.buffer_from_bytes(&pack_gdn_gates(wa, wb)).unwrap();
        let (q2, z2, a2, b2) = x.tiled_gdn_bf16((&q, 64), (&z, 32), &gates).unwrap();
        assert!(x.tiled_gdn_bf16((&q, 64), (&z, 32), &z).is_err());
        for (one, two, three) in [(q0, q1, q2), (z0, z1, z2), (a0, a1, a2), (b0, b1, b2)] {
            assert_eq!(one.to_f32().unwrap(), two.to_f32().unwrap());
            assert_eq!(one.to_f32().unwrap(), three.to_f32().unwrap());
        }
    }

    #[test]
    fn scale_dictionary_is_exact_and_falls_back_on_overflow() {
        let mut tiles = vec![0x96; 32 * 4352];
        for (i, tile) in tiles.chunks_exact_mut(4352).enumerate() {
            for (j, scale) in tile[..256].chunks_exact_mut(2).enumerate() {
                let bits = ((i * 128 + j) % 1024) as u16 * 53;
                scale.copy_from_slice(&bits.to_le_bytes());
            }
        }
        let packed = compress_scales(&tiles).unwrap();
        assert_eq!(packed.len(), 2048 + 32 * 4256);
        for (i, tile) in tiles.chunks_exact(4352).enumerate() {
            let start = 2048 + i * 160;
            for r in 0..4 {
                for lane in 0..32 {
                    let low = packed[start + lane * 4 + r] as usize;
                    let high = packed[start + 128 + lane] as usize >> (r * 2);
                    let code = low | ((high & 3) << 8);
                    let at = (r * 32 + lane) * 2;
                    assert_eq!(packed[code * 2..code * 2 + 2], tile[at..at + 2]);
                }
            }
            let at = 2048 + 32 * 160 + i * 4096;
            assert_eq!(packed[at..at + 4096], tile[256..]);
        }
        tiles[8 * 4352] = 1;
        assert!(compress_scales(&tiles).is_none());
        assert!(compress_scales(&tiles[..4352]).is_none());
    }

    #[test]
    #[ignore = "M1 timing probe, run with --release --ignored --nocapture"]
    fn bench_scale_dictionary() {
        let device = Device::shared().unwrap();
        let _scope = device.reuse_compute_encoder();
        let root =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../ace-music/models/lm");
        let weights = LmWeights::open(&root.join("model.safetensors")).unwrap();
        for (name, rows, cols) in [("gate", 6144, 2048), ("down", 2048, 6144)] {
            let w = weights
                .f32_tensor(&format!(
                    "{}mlp.{name}_proj.weight",
                    LmWeights::layer_prefix(8)
                ))
                .unwrap();
            let mut tiles = encode_q8_0(&w, rows, cols);
            pack_q8_tiles(&mut tiles, cols);
            let compact = compress_scales(&tiles).unwrap();
            let buf = [&tiles, &compact].map(|bytes| device.buffer_from_bytes(bytes).unwrap());
            for n in [1, 2] {
                let x = Array::from_f32(&device, n, cols, &w[..n * cols]).unwrap();
                let mut times = [Vec::new(), Vec::new()];
                let project = |i: usize| x.linear_q8_0_tiled(&buf[i], rows, cols).unwrap();
                assert_eq!(project(0).to_f32().unwrap(), project(1).to_f32().unwrap());
                for trial in 0..15 {
                    for i in [trial % 2, 1 - trial % 2] {
                        let start = std::time::Instant::now();
                        for _ in 0..31 {
                            drop(project(i));
                        }
                        project(i).to_f32().unwrap();
                        times[i].push(start.elapsed().as_secs_f64() * 1e6 / 32.0);
                    }
                }
                let med = times.map(|mut v| {
                    v.sort_by(f64::total_cmp);
                    v[7]
                });
                eprintln!(
                    "{name} n={n} raw={:.1}us dictionary={:.1}us",
                    med[0], med[1]
                );
            }
        }
    }

    #[test]
    fn residual_rms_preserves_both_rows() {
        let dev = Device::shared().unwrap();
        let make = |n, seed| {
            let data: Vec<_> = (0..n * 2048)
                .map(|i| ((i * seed % 107) as f32 - 51.0) / 73.0)
                .collect();
            Array::from_f32(&dev, n, 2048, &data).unwrap()
        };
        let (x, delta, gain) = (make(2, 19), make(2, 73), make(1, 43));
        let (stream, norm) = x.add_rms(&delta, &gain, 1e-6).unwrap();
        let expected = x.add(&delta).unwrap();
        assert_eq!(stream.to_f32().unwrap(), expected.to_f32().unwrap());
        assert_eq!(
            norm.to_f32().unwrap(),
            expected.norm(&gain, 1e-6, false).unwrap().to_f32().unwrap()
        );
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn pair_verification_and_rejection_match_serial_hidden_states() {
        use crate::config::{LoopConfig, read_json};
        let root = std::env::var_os("MMH3_ACE_MODELS")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| {
                std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../ace-music/models")
            })
            .join("lm");
        let path = root.join("model.safetensors");
        if !path.is_file() {
            return;
        }
        let cfg = LmTextConfig::parse(&read_json(&root.join("config.json")).unwrap()).unwrap();
        let loops = LoopConfig::parse(&read_json(&root.join("loop/config.json")).unwrap()).unwrap();
        let dev = Device::shared().unwrap();
        let mut lm = LmMetal::open(dev.clone(), &path, cfg, &loops, loops.depth).unwrap();
        let _scope = dev.reuse_compute_encoder();
        lm.forward_block(0, &[33, 100, 333], &[]).unwrap();
        let before = lm.snapshot().unwrap();
        let anchor = lm.forward_hidden(3, 268198).unwrap();
        let draft = lm.forward_hidden(4, 278294).unwrap();
        let continuation = lm.forward_hidden(5, 253639).unwrap();
        lm.restore(before);
        let before = lm.snapshot().unwrap();
        let (both, _) = lm.decode_rows(3, &[268198, 278294], &[]).unwrap();
        assert_eq!(both.to_f32().unwrap(), [anchor, draft.clone()].concat());
        assert_eq!(continuation, lm.forward_hidden(5, 253639).unwrap());
        lm.restore(before);
        lm.decode_rows(3, &[268198, 250000], &[]).unwrap();
        lm.reject_last(4).unwrap();
        assert_eq!(draft, lm.forward_hidden(4, 278294).unwrap());
        assert_eq!(continuation, lm.forward_hidden(5, 253639).unwrap());
    }

    #[test]
    fn text_stages_ignore_trailing_music_rows() {
        let bounds = (248077, 280844, 248044, 248044);
        let mut logits = vec![-10.0; 280845];
        logits[248077..].fill(100.0);
        for token in [5, 10, 11, 248044, 248046, 248076] {
            logits[token] = 3.0;
        }
        for stage in [Stage::Plan, Stage::Abc] {
            let cfg = Sampling::defaults(stage);
            let mut a = Rng::new(137);
            let mut b = a.clone();
            for _ in 0..8 {
                let full = pick(&logits, stage, bounds, &STOP_IDS, &[5], &cfg, &mut a);
                let text = pick(
                    &logits[..248077],
                    stage,
                    bounds,
                    &STOP_IDS,
                    &[5],
                    &cfg,
                    &mut b,
                );
                assert_eq!(full, text);
            }
        }
    }

    #[test]
    fn fixed_music_masks_stop_ids_even_when_they_dominate() {
        let window = StageWindow::new(Stage::Music, (248077, 280844, 248044, 248044));
        let pick = |stops: &[u64]| {
            let mut scores = vec![0.; window.bounds.1 as usize + 1];
            scores[window.stops[0] as usize] = 100.;
            scores[window.stops[1] as usize] = 90.;
            scores[window.bounds.0 as usize] = 1.;
            pick_projected(&mut scores, Stage::Music, window.bounds, stops, &[],
                &Sampling::greedy(), &mut Rng::new(1))
        };
        assert_eq!(pick(&window.stops), window.stops[0]);
        assert_eq!(pick(&[]), window.bounds.0);
    }

    #[test]
    fn music_window_matches_full_sampling() {
        let bounds = (248077, 280844, 248044, 248044);
        let window = StageWindow::new(Stage::Music, bounds);
        assert_eq!(window.offset, 248044);
        assert_eq!(window.stops, [0, 2]);
        for stage in [Stage::Plan, Stage::Abc] {
            let whole = StageWindow::new(stage, bounds);
            assert_eq!(whole.offset, 0);
            assert_eq!(whole.bounds, bounds);
            assert_eq!(whole.stops, STOP_IDS);
        }
        let mut logits = vec![-30.0; bounds.1 as usize + 1];
        logits[0] = 100.0;
        logits[248045] = 100.0; // inside the interval, outside the allowed set
        let start = window.offset as usize;
        for target in [STOP_IDS[0], STOP_IDS[1], bounds.0, bounds.1] {
            logits[target as usize] = 10.0;
            let local = pick(
                &logits[start..],
                Stage::Music,
                window.bounds,
                &window.stops,
                &[],
                &Sampling::greedy(),
                &mut Rng::new(43),
            );
            assert_eq!(window.offset + local, target);
            logits[target as usize] = -30.0;
        }

        let history = [bounds.0, bounds.1, bounds.0];
        let local_history = history.map(|id| id - window.offset);
        let sampling = Sampling::defaults(Stage::Music);
        logits[bounds.0 as usize] = 2.0;
        logits[bounds.1 as usize] = 1.8;
        logits[248046] = 1.7;
        let mut full_rng = Rng::new(43);
        let mut compact_rng = full_rng.clone();
        for _ in 0..12 {
            let full = pick(
                &logits,
                Stage::Music,
                bounds,
                &STOP_IDS,
                &history,
                &sampling,
                &mut full_rng,
            );
            let local = pick(
                &logits[start..],
                Stage::Music,
                window.bounds,
                &window.stops,
                &local_history,
                &sampling,
                &mut compact_rng,
            );
            assert_eq!(full, local + window.offset);
        }
    }
}
