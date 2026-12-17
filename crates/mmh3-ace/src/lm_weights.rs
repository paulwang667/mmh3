//! ACE LM weight access over mmh3-core's mmap safetensors reader.
//!
//! Tensors stay in the mmap; [`LmWeights::f32_tensor`] decodes BF16 to
//! F32 on demand (CPU reference path). GPU paths will stream from the
//! same mapping later.

use mmh3_core::numeric::bf16_to_f32;
use mmh3_core::safetensors::{DType, SafeTensors};
use std::path::Path;

pub struct LmWeights {
    file: SafeTensors,
    prefix: String,
}

impl LmWeights {
    pub fn open(path: &Path) -> Result<Self, String> {
        let file = SafeTensors::open(path).map_err(|e| format!("{path:?}: {e}"))?;
        Ok(Self { file, prefix: String::new() })
    }

    /// Open a checkpoint whose tensor names carry a common prefix, e.g.
    /// `thinker.model.language_model.` in EdgeIn-Omni-2B. All lookups go
    /// through the prefix so the rest of the LM code sees the canonical
    /// `model.language_model...` names.
    pub fn open_with_prefix(path: &Path, prefix: &str) -> Result<Self, String> {
        let mut weights = Self::open(path)?;
        weights.prefix = prefix.to_owned();
        Ok(weights)
    }

    pub fn tensor_count(&self) -> usize {
        self.file.tensors().len()
    }

    pub fn path(&self) -> &Path {
        self.file.path()
    }

    pub fn has(&self, name: &str) -> bool {
        self.file.get(&self.prefixed(name)).is_some()
    }

    pub fn shape(&self, name: &str) -> Option<Vec<usize>> {
        self.file.get(&self.prefixed(name)).map(|t| t.shape.clone())
    }

    /// Decodes one BF16/F16/F32 tensor to F32 (row-major, as stored).
    pub fn f32_tensor(&self, name: &str) -> Result<Vec<f32>, String> {
        let tensor = self
            .file
            .get(&self.prefixed(name))
            .ok_or_else(|| format!("missing tensor {name}"))?;
        let bytes = self.file.data(tensor);
        match tensor.dtype {
            DType::BF16 => Ok(bytes
                .chunks_exact(2)
                .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect()),
            DType::F16 => Err(format!("tensor {name}: F16 decode not implemented")),
            DType::F32 => Ok(bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()),
            other => Err(format!("tensor {name}: unsupported dtype {other}")),
        }
    }

    /// Physical layer prefix in the checkpoint, e.g.
    /// `model.language_model.layers.3.`.
    pub fn layer_prefix(physical_layer: usize) -> String {
        format!("model.language_model.layers.{physical_layer}.")
    }

    fn prefixed(&self, name: &str) -> String {
        if self.prefix.is_empty() {
            name.to_owned()
        } else {
            format!("{}{}", self.prefix, name)
        }
    }

    /// One embedding row (also the tied output head row), decoded
    /// directly from its mmap slice without materialising the table.
    pub fn embed_row(&self, token: u64, width: usize) -> Result<Vec<f32>, String> {
        let tensor = self
            .file
            .get(&self.prefixed("model.language_model.embed_tokens.weight"))
            .ok_or_else(|| format!("missing tensor {}model.language_model.embed_tokens.weight", self.prefix))?;
        if tensor.dtype != DType::BF16 {
            return Err(format!(
                "embed_tokens: unsupported dtype {}",
                tensor.dtype
            ));
        }
        let bytes = self.file.data(tensor);
        let start = (token as usize)
            .checked_mul(width * 2)
            .ok_or("token id overflow")?;
        let row = bytes
            .get(start..start + width * 2)
            .ok_or_else(|| format!("token {token} out of embedding range"))?;
        Ok(row
            .chunks_exact(2)
            .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect())
    }

    /// Final-norm weight name.
    pub const FINAL_NORM: &'static str = "model.language_model.norm.weight";
}
