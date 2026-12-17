//! Shape checked access to mmh3's mmap checkpoint reader and resident Metal matrices.
use anyhow::{Error, Result, ensure};
use mmh3_ace::weights::WeightFile;
use mmh3_metal::{Device, ops::Array};
use std::path::Path;

pub struct Weights {
    file: WeightFile,
    device: Device,
}

impl Weights {
    pub fn open(path: &Path, device: &Device) -> Result<Self> {
        Ok(Self {
            file: WeightFile::open(path).map_err(Error::msg)?,
            device: device.clone(),
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub(crate) fn bf16(&self, name: &str, shape: &[usize]) -> Result<&[u8]> {
        ensure!(
            self.file.shape(name).as_deref() == Some(shape),
            "unexpected shape for {name}"
        );
        self.file.bf16_bytes(name).map_err(Error::msg)
    }

    pub fn get(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let actual = self.file.shape(name);
        ensure!(
            actual.as_deref() == Some(shape),
            "{name}: expected {shape:?}, got {actual:?}"
        );
        self.file.f32_tensor(name).map_err(Error::msg)
    }

    pub fn linear(&self, prefix: &str, input: usize, output: usize, bias: bool) -> Result<Linear> {
        let weight = self.get(&format!("{prefix}.weight"), &[output, input])?;
        let bias = bias
            .then(|| self.get(&format!("{prefix}.bias"), &[output]))
            .transpose()?;
        Linear::new(&self.device, input, output, weight, bias)
    }

    /// Stack output channels for projections sharing an input, without
    /// expanding the checkpoint into an intermediate FP32 matrix.
    pub(crate) fn packed(&self, input: usize, parts: &[(&str, usize)]) -> Result<Packed> {
        let output = parts.iter().map(|p| p.1).sum::<usize>();
        let mut bytes = Vec::new();
        for &(name, rows) in parts {
            let name = format!("{name}.weight");
            ensure!(
                self.file.shape(&name).as_deref() == Some(&[rows, input]),
                "unexpected shape for {name}"
            );
            let data = self.file.bf16_bytes(&name).map_err(Error::msg)?;
            if parts.len() == 1 {
                return Ok(Packed(self.device.buffer_from_bytes(data)?, output));
            }
            bytes.extend_from_slice(data);
        }
        Ok(Packed(self.device.buffer_from_bytes(&bytes)?, output))
    }
}

pub(crate) struct Packed(mmh3_metal::Buffer, usize);

impl Packed {
    pub(crate) fn forward_array(&self, x: &Array) -> Result<Array> {
        Ok(x.linear_bf16_rows(&self.0, self.1)?)
    }
}

pub struct Linear {
    weight: Array,
    bias: Option<Array>,
}

impl Linear {
    pub(crate) fn device(&self) -> &Device {
        self.weight.device()
    }
    pub fn new(
        device: &Device,
        input: usize,
        output: usize,
        weight: Vec<f32>,
        bias: Option<Vec<f32>>,
    ) -> Result<Self> {
        ensure!(
            bias.as_ref().is_none_or(|b| b.len() == output),
            "invalid linear bias"
        );
        let bias = bias
            .map(|b| Array::from_f32(device, 1, output, &b))
            .transpose()?;
        Ok(Self {
            weight: Array::from_f32(device, output, input, &weight)?,
            bias,
        })
    }

    pub fn forward(&self, x: &[f32]) -> Result<Vec<f32>> {
        let [_, input] = self.weight.shape();
        ensure!(
            !x.is_empty() && x.len().is_multiple_of(input),
            "invalid input length {} for {input} columns",
            x.len()
        );
        let a = Array::from_f32(self.weight.device(), x.len() / input, input, x)?;
        Ok(self.forward_array(&a)?.to_f32()?)
    }

    pub fn forward_array(&self, x: &Array) -> Result<Array> {
        let y = x.linear_small_batch(&self.weight)?;
        Ok(match &self.bias {
            Some(b) => y.add(b)?,
            None => y,
        })
    }
}
pub(crate) struct Norm {
    weight: Array,
    bias: Array,
}

impl Norm {
    pub(crate) fn load(w: &Weights, prefix: &str, width: usize) -> Result<Self> {
        let get = |name: &str| -> Result<Array> {
            let values = w.get(&format!("{prefix}.{name}"), &[width])?;
            Ok(Array::from_f32(w.device(), 1, width, &values)?)
        };
        Ok(Self {
            weight: get("weight")?,
            bias: get("bias")?,
        })
    }
    pub(crate) fn forward(&self, x: &Array) -> Result<Array> {
        self.forward_eps(x, 1e-5)
    }
    pub(crate) fn forward_eps(&self, x: &Array, eps: f32) -> Result<Array> {
        Ok(x.norm(&self.weight, eps, true)?.add(&self.bias)?)
    }
}
