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
    #[cfg(target_os = "macos")]
    pub(crate) tiles: Option<crate::tile_cache::TileCache>,
}

impl LmWeights {
    pub fn open(path: &Path) -> Result<Self, String> {
        #[cfg(target_os = "macos")]
        let tiles = crate::tile_cache::TileCache::open(path);
        let file = SafeTensors::open(path).map_err(|e| format!("{path:?}: {e}"))?;
        Ok(Self {
            file,
            #[cfg(target_os = "macos")]
            tiles: tiles.filter(|cache| cache.unchanged(path)),
        })
    }

    pub fn tensor_count(&self) -> usize {
        self.file.tensors().len()
    }

    pub fn has(&self, name: &str) -> bool {
        self.file.get(name).is_some()
    }

    pub fn shape(&self, name: &str) -> Option<Vec<usize>> {
        self.file.get(name).map(|t| t.shape.clone())
    }

    #[cfg(target_os = "macos")]
    pub(crate) fn projection(
        &self,
        name: &str,
        rows: usize,
        cols: usize,
    ) -> Result<(&[u8], DType), String> {
        let tensor = self
            .file
            .get(name)
            .ok_or_else(|| format!("missing tensor {name}"))?;
        if tensor.shape != [rows, cols] || !matches!(tensor.dtype, DType::BF16 | DType::F32) {
            return Err(format!("unexpected prefill projection {name}"));
        }
        Ok((self.file.data(tensor), tensor.dtype))
    }

    /// Decodes one BF16/F16/F32 tensor to F32 (row-major, as stored).
    pub fn f32_tensor(&self, name: &str) -> Result<Vec<f32>, String> {
        let tensor = self
            .file
            .get(name)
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

    /// One embedding row (also the tied output head row), decoded
    /// directly from its mmap slice without materialising the table.
    pub fn embed_row(&self, token: u64, width: usize) -> Result<Vec<f32>, String> {
        let tensor = self
            .file
            .get("model.language_model.embed_tokens.weight")
            .ok_or("missing tensor model.language_model.embed_tokens.weight")?;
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

    /// Quantize the tied head in small chunks. A full FP32 staging copy of
    /// the ACE table would occupy another 2.14 GiB alongside the prefill cache.
    pub(crate) fn q8_embedding(
        &self,
        rows: usize,
        cols: usize,
        range: std::ops::Range<usize>,
    ) -> Result<Vec<u8>, String> {
        use crate::quant::encode_bf16_q8;
        let tensor = self
            .file
            .get("model.language_model.embed_tokens.weight")
            .ok_or("missing embedding table")?;
        if tensor.dtype != DType::BF16
            || tensor.shape != [rows, cols]
            || range.is_empty()
            || range.end > rows
        {
            return Err("expected BF16 embedding table matching LM config".into());
        }
        if !cols.is_multiple_of(32) {
            return Err("Q8 embedding width must be a multiple of 32".into());
        }
        Ok(encode_bf16_q8(
            &self.file.data(tensor)[range.start * cols * 2..range.end * cols * 2],
        ))
    }

    /// Final-norm weight name.
    pub const FINAL_NORM: &'static str = "model.language_model.norm.weight";
}
