//! Looped-LM core: logical layout, learned orthogonal injection, the
//! per-position initial-state table, and stage masking.
//!
//! The mathematics here mirrors the released reference semantics
//! (`ace-music/P1_LOOP_SPEC.md`): one `write` per token computed at the
//! first core visit, retained state decayed and orthogonalised against
//! that write at every visit, shared physical weights with per-visit
//! cache slots.

use crate::config::{LmTextConfig, LoopConfig};
use mmh3_core::numeric::bf16_to_f32;
use mmh3_core::safetensors::{DType, SafeTensors};
use std::path::Path;

/// Physical layer index -> logical layout for `depth` core visits:
/// prelude (0..8), core (8..16) repeated `depth` times, coda (16..24).
pub fn logical_layout(layout: &LoopConfig, depth: usize) -> Vec<usize> {
    let [prelude, core, coda] = layout.layout;
    let mut logical = Vec::with_capacity(prelude + core * depth + coda);
    logical.extend(0..prelude);
    for _ in 0..depth {
        logical.extend(prelude..prelude + core);
    }
    logical.extend(prelude + core..prelude + core + coda);
    logical
}

/// First logical index at which each physical layer appears (the visit
/// whose weights are loaded from the checkpoint; later visits alias it).
pub fn canonical_first(logical: &[usize], physical_layers: usize) -> Vec<usize> {
    let mut first = vec![usize::MAX; physical_layers];
    for (logical_index, &physical) in logical.iter().enumerate() {
        if first[physical] == usize::MAX {
            first[physical] = logical_index;
        }
    }
    first
}

/// Learned injection parameters and their derived per-channel terms:
/// `scale = softplus(dt_bias)`, `decay = exp(-softplus(dt_bias) * exp(log_a))`.
#[derive(Clone, Debug)]
pub struct InjectionWeights {
    /// Row-major [width, width] projection.
    pub projection: Vec<f32>,
    pub scale: Vec<f32>,
    pub decay: Vec<f32>,
    pub width: usize,
}

fn softplus(x: f32) -> f32 {
    // ln(1+e^x); linear above the threshold, saturates to 0 below.
    if x > 20.0 {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}

impl InjectionWeights {
    pub fn new(projection: Vec<f32>, dt_bias: &[f32], log_a: &[f32]) -> Result<Self, String> {
        let width = dt_bias.len();
        if log_a.len() != width {
            return Err(format!("injection: dt_bias/log_a length mismatch ({width} vs {})", log_a.len()));
        }
        if projection.len() != width * width {
            return Err(format!(
                "injection: projection has {} elements, expected {}",
                projection.len(),
                width * width
            ));
        }
        let mut scale = Vec::with_capacity(width);
        let mut decay = Vec::with_capacity(width);
        for i in 0..width {
            let step = softplus(dt_bias[i]);
            scale.push(step);
            decay.push((-step * log_a[i].exp()).exp());
        }
        Ok(Self {
            projection,
            scale,
            decay,
            width,
        })
    }

    /// Loads `loop/weights.safetensors` (`projection.weight`, `log_a`,
    /// `dt_bias`, all BF16) through mmh3-core's mmap safetensors reader.
    pub fn load(path: &Path) -> Result<Self, String> {
        let file = SafeTensors::open(path).map_err(|e| format!("{path:?}: {e}"))?;
        let read_bf16 = |name: &str| -> Result<Vec<f32>, String> {
            let tensor = file
                .get(name)
                .ok_or_else(|| format!("{path:?}: missing tensor {name}"))?;
            if tensor.dtype != DType::BF16 {
                return Err(format!("{path:?}: tensor {name} is {}, expected BF16", tensor.dtype));
            }
            Ok(file
                .data(tensor)
                .chunks_exact(2)
                .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect())
        };
        Self::new(
            read_bf16("projection.weight")?,
            &read_bf16("dt_bias")?,
            &read_bf16("log_a")?,
        )
    }

    /// `write = (P · stream) * scale` (elementwise scale last).
    pub fn write(&self, stream: &[f32]) -> Vec<f32> {
        let width = self.width;
        debug_assert_eq!(stream.len(), width);
        (0..width)
            .map(|i| {
                let row = &self.projection[i * width..(i + 1) * width];
                let dot: f32 = row.iter().zip(stream).map(|(p, s)| p * s).sum();
                dot * self.scale[i]
            })
            .collect()
    }
}

/// The loop boundary: decay the retained state, remove its component
/// along `write` (when `eps` is present), then add `write` back.
pub fn inject(state: &[f32], decay: &[f32], write: &[f32], eps: Option<f32>) -> Vec<f32> {
    debug_assert_eq!(state.len(), decay.len());
    debug_assert_eq!(state.len(), write.len());
    let mut retained: Vec<f32> = state.iter().zip(decay).map(|(s, d)| s * d).collect();
    if let Some(eps) = eps {
        let coeff_num: f32 = retained.iter().zip(write).map(|(r, w)| r * w).sum();
        let coeff_den: f32 = write.iter().map(|w| w * w).sum::<f32>() + eps;
        let coeff = coeff_num / coeff_den;
        for (r, w) in retained.iter_mut().zip(write) {
            *r -= coeff * w;
        }
    }
    retained.iter().zip(write).map(|(r, w)| r + w).collect()
}

/// Per-position initial loop state, generated lazily per row.
///
/// The reference builds a (24576, width) table as
/// `randn(seed=42)/sqrt(width)`; rows here are a deterministic function
/// of `(seed, position)` (xorshift64* + Box-Muller), normalised by
/// `1/sqrt(width)` to match the reference scale. Bit-exact agreement
/// with PyTorch's CPU RNG is a known open deviation (see P1_LOOP_SPEC).
#[derive(Clone, Debug)]
pub struct InitialStateTable {
    pub width: usize,
    pub context: usize,
    seed: u64,
}

impl InitialStateTable {
    pub fn new(width: usize, context: usize, seed: u64) -> Self {
        Self {
            width,
            context,
            seed,
        }
    }

    pub fn row(&self, position: usize) -> Vec<f32> {
        let mut state = self
            .seed
            .wrapping_add((position as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
            | 1;
        let mut next_u64 = move || {
            // xorshift64*
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            state.wrapping_mul(0x2545_F491_4F6C_DD1D)
        };
        let mut next_f32 = move || (next_u64() >> 40) as f32 / (1u64 << 24) as f32;
        let scale = 1.0 / (self.width as f32).sqrt();
        let mut row = Vec::with_capacity(self.width);
        while row.len() < self.width {
            // Box-Muller polar pair.
            let u1 = next_f32().max(f32::MIN_POSITIVE);
            let u2 = next_f32();
            let r = (-2.0 * u1.ln()).sqrt();
            let theta = 2.0 * std::f32::consts::PI * u2;
            row.push(r * theta.cos() * scale);
            if row.len() < self.width {
                row.push(r * theta.sin() * scale);
            }
        }
        row
    }
}

/// Stateful loop boundary for one decode stream: holds the current
/// token's `write` between core visits.
#[derive(Clone, Debug)]
pub struct LoopBoundary {
    pub weights: InjectionWeights,
    pub ortho_eps: Option<f64>,
    write: Option<Vec<f32>>,
    /// Diagnostics from the most recent first visit.
    pub last_write: Option<Vec<f32>>,
    pub last_core_input: Option<Vec<f32>>,
}

impl LoopBoundary {
    pub fn new(weights: InjectionWeights, ortho_eps: Option<f64>) -> Self {
        Self {
            weights,
            ortho_eps,
            write: None,
            last_write: None,
            last_core_input: None,
        }
    }

    /// First core visit: compute `write` from the prelude stream, then
    /// inject against the position's initial state.
    pub fn first_visit(
        &mut self,
        prelude_stream: &[f32],
        initial_row: &[f32],
    ) -> Vec<f32> {
        let write = self.weights.write(prelude_stream);
        let input = inject(
            initial_row,
            &self.weights.decay,
            &write,
            self.ortho_eps.map(|e| e as f32),
        );
        self.last_write = Some(write.clone());
        self.last_core_input = Some(input.clone());
        self.write = Some(write);
        input
    }

    /// Later core visits: decay+orthogonalise the previous visit's
    /// output against the same `write`. Returns None if the first visit
    /// has not run for this token.
    pub fn later_visit(&self, previous_output: &[f32]) -> Option<Vec<f32>> {
        let write = self.write.as_ref()?;
        Some(inject(
            previous_output,
            &self.weights.decay,
            write,
            self.ortho_eps.map(|e| e as f32),
        ))
    }

    pub fn reset_token(&mut self) {
        self.write = None;
    }
}

/// Generation stages and their vocabulary masks (see P1_LOOP_SPEC §4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Plan,
    Abc,
    Music,
}

/// Whether `token` may be emitted in `stage`, before stop-token allowance
/// is applied by the caller.
pub fn stage_allows(
    stage: Stage,
    token: u64,
    music_first: u64,
    music_last: u64,
    text_limit: u64,
) -> bool {
    match stage {
        Stage::Plan => !(music_first..=music_last).contains(&token),
        Stage::Abc => token < text_limit,
        Stage::Music => (music_first..=music_last).contains(&token),
    }
}

impl LmTextConfig {
    /// Convenience: (music_first, music_last, text_limit, eos) for masking.
    /// In this checkpoint eos is `<|endoftext|>` (248044), which is also
    /// the reference's ABC-stage text limit.
    pub fn stage_bounds(&self) -> (u64, u64, u64, u64) {
        let (first, last) = self.music_token_range();
        (first, last, self.eos_token_id, self.eos_token_id)
    }
}
