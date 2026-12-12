//! Expert identity and the mutable unit of expert-weight streaming.
//!
//! An [`ExpertId`] names one expert in one layer, globally indexed so that a cache can be shared
//! across layers. An [`ExpertSlot`] is the analogue of `mmh3_core::streaming::Unit`, but unlike a
//! layer unit its content changes: the loader can overwrite a slot with whichever expert the
//! router or its predictor asks for next.

use crate::dequant::Quant;
use std::fmt;
use std::ops::Range;

/// One routed expert in one MoE layer, with a global index for cache keys.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ExpertId {
    pub layer: usize,
    pub expert: usize,
}

impl fmt::Display for ExpertId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "layer {} expert {}", self.layer, self.expert)
    }
}

impl ExpertId {
    pub fn new(layer: usize, expert: usize) -> Self {
        Self { layer, expert }
    }

    /// A globally unique index, used by grouped-GEMM APIs such as llama.cpp's `mul_mat_id`.
    pub fn index(&self, experts_per_layer: usize) -> usize {
        self.layer * experts_per_layer + self.expert
    }

    /// Returns the expert index within the layer (0 to experts_per_layer-1).
    pub fn slot(&self) -> usize {
        self.expert
    }

    /// Returns the layer index.
    pub fn layer(&self) -> usize {
        self.layer
    }
}

/// One expert's weights, staged in host memory ready for a device copy.
///
/// Each of the three matrices stores a row-major `[intermediate, hidden]` gate/up matrix and a
/// `[hidden, intermediate]` down matrix. `bytes` holds the file's quant format; the backend either
/// uploads the bytes directly for a fused quantized GEMM or dequantizes them first.
#[derive(Clone, Debug)]
pub struct ExpertWeights {
    pub id: ExpertId,
    /// Per-matrix quant formats (gate, up, down). Mixed-quant files (e.g.
    /// Unsloth UD) store different formats per matrix, so a single quant
    /// for the whole expert would misinterpret the odd matrix out.
    pub quants: [Quant; 3],
    pub gate: Vec<u8>,
    pub up: Vec<u8>,
    pub down: Vec<u8>,
}

impl ExpertWeights {
    /// Bytes needed to stage one expert.
    pub fn bytes(&self) -> usize {
        self.gate.len() + self.up.len() + self.down.len()
    }

    /// Dequantize one matrix into f32, for the CPU reference decoder.
    pub fn dequantize(&self, matrix: Matrix, rows: usize, columns: usize) -> Result<Vec<f32>, String> {
        let bytes = match matrix {
            Matrix::Gate => &self.gate,
            Matrix::Up => &self.up,
            Matrix::Down => &self.down,
        };
        let mut values = vec![0f32; rows * columns];
        let quant = match matrix {
            Matrix::Gate => self.quants[0],
            Matrix::Up => self.quants[1],
            Matrix::Down => self.quants[2],
        };
        quant.dequantize_row(bytes, rows * columns, &mut values)?;
        Ok(values)
    }
}

/// Which matrix of an expert to read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Matrix {
    Gate,
    Up,
    Down,
}

impl Matrix {
    /// GGUF suffix in llama.cpp's Qwen3-MoE tensor names.
    pub fn gguf_suffix(self) -> &'static str {
        match self {
            Self::Gate => "ffn_gate_exps",
            Self::Up => "ffn_up_exps",
            Self::Down => "ffn_down_exps",
        }
    }
}

/// A device slot whose contents are an expert's weights.
///
/// `generation` is bumped on every overwrite so that an in-flight copy from an older request can
/// be recognized and discarded (the ABA problem in a slot arena).
#[derive(Clone, Debug)]
pub struct ExpertSlot {
    pub index: usize,
    pub resident: Option<ExpertId>,
    pub generation: u64,
    pub bytes: Range<usize>,
    /// Last step at which the resident expert was used, for LRU replacement.
    pub last_used: u64,
}

impl ExpertSlot {
    pub fn new(index: usize, bytes: Range<usize>) -> Self {
        Self {
            index,
            resident: None,
            generation: 0,
            bytes,
            last_used: 0,
        }
    }

    /// Whether the slot holds `id`.
    pub fn holds(&self, id: ExpertId) -> bool {
        self.resident == Some(id)
    }

    /// Mark the slot as holding a new expert.
    pub fn store(&mut self, id: ExpertId, step: u64) {
        self.resident = Some(id);
        self.generation += 1;
        self.last_used = step;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_slot_bumps_its_generation_on_overwrite() {
        let mut slot = ExpertSlot::new(0, 0..100);
        assert!(slot.resident.is_none());
        slot.store(ExpertId::new(0, 3), 1);
        assert!(slot.holds(ExpertId::new(0, 3)));
        assert_eq!(slot.generation, 1);
        slot.store(ExpertId::new(1, 7), 2);
        assert_eq!(slot.generation, 2);
        assert_eq!(slot.last_used, 2);
    }

    #[test]
    fn expert_indices_are_global() {
        assert_eq!(ExpertId::new(2, 5).index(128), 261);
    }
}
