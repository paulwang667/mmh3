//! Safetensors header probing (mmap; only header pages are faulted in).

use mmh3_core::safetensors::{DType, SafeTensors};
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Clone, Debug)]
pub struct TensorSummary {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
}

impl TensorSummary {
    pub fn element_count(&self) -> usize {
        self.shape.iter().product()
    }
}

/// Opens a safetensors file and lists every tensor (header only).
pub fn probe(path: &Path) -> Result<Vec<TensorSummary>, String> {
    let file = SafeTensors::open(path).map_err(|e| format!("{path:?}: {e}"))?;
    Ok(file
        .tensors()
        .iter()
        .map(|t| TensorSummary {
            name: t.name.clone(),
            dtype: t.dtype,
            shape: t.shape.clone(),
        })
        .collect())
}

/// Parameter counts grouped by the first dotted component of each name,
/// e.g. `layers`, `embed_tokens`, `bottleneck_block`.
pub fn count_by_prefix(tensors: &[TensorSummary]) -> BTreeMap<String, usize> {
    let mut counts = BTreeMap::new();
    for tensor in tensors {
        let prefix = tensor.name.split('.').next().unwrap_or("").to_owned();
        *counts.entry(prefix).or_insert(0) += tensor.element_count();
    }
    counts
}

pub fn total_elements(tensors: &[TensorSummary]) -> usize {
    tensors.iter().map(TensorSummary::element_count).sum()
}
