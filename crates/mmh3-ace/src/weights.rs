//! Generic safetensors access for ACE weight files (BF16/F32 → F32).

use mmh3_core::numeric::bf16_to_f32;
use mmh3_core::safetensors::{DType, SafeTensors};
use std::path::Path;

pub struct WeightFile {
    file: SafeTensors,
}

impl WeightFile {
    pub fn open(path: &Path) -> Result<Self, String> {
        let file = SafeTensors::open(path).map_err(|e| format!("{path:?}: {e}"))?;
        Ok(Self { file })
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

    pub fn is_i8(&self, name: &str) -> bool {
        self.file
            .get(name)
            .is_some_and(|t| matches!(t.dtype, DType::I8))
    }

    /// Raw bytes of an I8 tensor (row-major).
    pub fn i8_bytes(&self, name: &str) -> Result<Vec<u8>, String> {
        let tensor = self
            .file
            .get(name)
            .ok_or_else(|| format!("missing tensor {name}"))?;
        if tensor.dtype != DType::I8 {
            return Err(format!("tensor {name}: expected I8, got {}", tensor.dtype));
        }
        Ok(self.file.data(tensor).to_vec())
    }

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
            DType::F32 => Ok(bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()),
            other => Err(format!("tensor {name}: unsupported dtype {other}")),
        }
    }

    /// Borrow packed BF16 bytes directly for a resident GPU weight.
    pub fn bf16_bytes(&self, name: &str) -> Result<&[u8], String> {
        let tensor = self.file.get(name).ok_or_else(|| format!("missing tensor {name}"))?;
        if tensor.dtype != DType::BF16 {
            return Err(format!("{name}: expected BF16, got {}", tensor.dtype));
        }
        Ok(self.file.data(tensor))
    }

    /// One row of a 2-D BF16 table without decoding the whole table.
    pub fn bf16_row(&self, name: &str, row: usize, cols: usize) -> Result<Vec<f32>, String> {
        let tensor = self
            .file
            .get(name)
            .ok_or_else(|| format!("missing tensor {name}"))?;
        if tensor.dtype != DType::BF16 {
            return Err(format!("tensor {name}: expected BF16, got {}", tensor.dtype));
        }
        let bytes = self.file.data(tensor);
        let start = row
            .checked_mul(cols * 2)
            .ok_or("row overflow")?;
        let slice = bytes
            .get(start..start + cols * 2)
            .ok_or_else(|| format!("row {row} out of range for {name}"))?;
        Ok(slice
            .chunks_exact(2)
            .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect())
    }
}
