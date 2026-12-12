//! Non-expert weights for a Qwen3-MoE model, dequantized into host memory.
//!
//! Expert matrices stay on disk and are streamed by [`crate::stream::ExpertStream`]; everything
//! else — embeddings, attention, routers, norms — is small enough to keep in RAM. This module maps
//! GGUF tensor names to plain f32 buffers so the reference decoder has no backend dependency.

use crate::gguf::{GgufFile, GgufSet, TensorInfo};
use std::collections::HashMap;

/// Model weights excluding the routed experts.
pub struct Weights {
    tensors: HashMap<String, Vec<f32>>,
}

impl Weights {
    /// Build a weight set from a name-to-values map, for tests and hand-built models.
    pub fn from_tensors(tensors: HashMap<String, Vec<f32>>) -> Self {
        Self { tensors }
    }

    /// Load every non-expert tensor from `file`, dequantized to f32.
    pub fn load(file: &GgufFile) -> Result<Self, String> {
        let mut tensors = HashMap::new();
        for (name, info) in &file.tensors {
            if name.contains("_exps") || name.ends_with(".weights") {
                continue; // experts are streamed separately
            }
            let quant = info.dtype.quant().ok_or_else(|| {
                format!("{name}: {dtype:?} is not a supported non-expert format", dtype = info.dtype)
            })?;
            let bytes = file.read_tensor(info).map_err(|error| format!("{name}: {error}"))?;
            let count = info.elements() as usize;
            let mut values = vec![0f32; count];
            quant
                .dequantize_row(&bytes, count, &mut values)
                .map_err(|error| format!("{name}: {error}"))?;
            tensors.insert(name.clone(), values);
        }
        Ok(Self { tensors })
    }

    /// Load non-expert tensors from a split checkpoint, skipping tensors larger than `max_bytes`
    /// (the PLE n-gram table is ~11.5 GiB and must be streamed by row instead).
    pub fn load_split(set: &GgufSet, max_bytes: usize) -> Result<Self, String> {
        let mut tensors = HashMap::new();
        for (name, info) in &set.tensors {
            if name.contains("_exps") || name.ends_with(".weights") || info.bytes > max_bytes {
                continue;
            }
            let quant = info.dtype.quant().ok_or_else(|| {
                format!("{name}: {:?} is not a supported non-expert format", info.dtype)
            })?;
            let bytes = set.read_tensor(info).map_err(|error| format!("{name}: {error}"))?;
            let count = info.elements() as usize;
            let mut values = vec![0f32; count];
            quant.dequantize_row(&bytes, count, &mut values)
                .map_err(|error| format!("{name}: {error}"))?;
            tensors.insert(name.clone(), values);
        }
        Ok(Self { tensors })
    }

    /// Borrow a tensor by its GGUF name.
    pub fn get(&self, name: &str) -> Result<&[f32], String> {
        self.tensors
            .get(name)
            .map(|values| values.as_slice())
            .ok_or_else(|| format!("missing weight {name}"))
    }

    /// Whether a tensor exists.
    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// Number of loaded tensors, for diagnostics.
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }
}

/// Find a tensor that may be stored under one of several names across quantizers.
pub fn first<'a>(weights: &'a Weights, names: &[&str]) -> Result<&'a [f32], String> {
    for name in names {
        if weights.has(name) {
            return weights.get(name);
        }
    }
    Err(format!("none of {names:?} is present"))
}

/// Dequantize a single row from a GGUF tensor, used by tests and tools.
pub fn dequantized(info: &TensorInfo, bytes: &[u8]) -> Result<Vec<f32>, String> {
    let quant = info.dtype.quant().ok_or("unsupported quantization")?;
    let mut values = vec![0f32; info.elements() as usize];
    quant.dequantize_row(bytes, values.len(), &mut values)?;
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_missing_tensor_is_an_error() {
        let weights = Weights { tensors: HashMap::new() };
        assert!(weights.get("token_embd.weight").is_err());
    }
}
