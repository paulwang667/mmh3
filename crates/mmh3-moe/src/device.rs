//! Backend boundary for expert-weight staging.
//!
//! The streaming pipeline in [`crate::stream`] is device-independent: it reads expert bytes from
//! the checkpoint into host buffers and hands them to a [`Device`]. A device owns the slot arena
//! and knows how a slot's bytes become tensors its kernels can read.
//!
//! The CPU implementation is a correctness reference: a slot is just a byte buffer. Metal and CUDA
//! implementations can map the same buffer into device memory; Metal gets zero-copy through
//! unified memory, CUDA can use the double-buffered regions and events of
//! `mmh3_cuda::streaming` directly.

use crate::expert::{ExpertSlot, ExpertWeights};

/// Errors from a device implementation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DeviceError {
    OutOfMemory,
    Copy(String),
}

impl std::fmt::Display for DeviceError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::OutOfMemory => write!(formatter, "out of device memory"),
            Self::Copy(message) => write!(formatter, "{message}"),
        }
    }
}

/// A device that holds `slots` expert-weight buffers.
pub trait Device {
    /// Number of slots in the arena.
    fn slots(&self) -> usize;

    /// The slot's identity and generation, for copy validation.
    fn slot(&self, index: usize) -> &ExpertSlot;

    /// Copy a staged expert into `slot`, returning the generation of the completed copy.
    fn upload(&mut self, slot: usize, weights: &ExpertWeights) -> Result<u64, DeviceError>;

    /// Ask whether a slot's contents are ready, without blocking.
    fn ready(&self, slot: usize, generation: u64) -> bool;

    /// Block until a copy completes.
    fn synchronize(&self, slot: usize, generation: u64) -> Result<(), DeviceError>;

    /// The structured weights currently staged in `slot`, if it holds one.
    ///
    /// The CPU reference returns its own buffer. GPU devices keep a host-side
    /// mirror of the bytes they staged, so the reference decoder can compute
    /// from them; a GPU kernel path will read the device buffer directly
    /// instead, at which point the mirror only feeds the CPU reference.
    fn weights(&self, slot: usize) -> Option<&ExpertWeights>;
    /// Compute one staged expert's SwiGLU FFN for a single token vector:
    /// `out = down(silu(gate(x)) * up(x))`, with `x` and `out` of length
    /// `hidden` and intermediate width `intermediate`.
    ///
    /// Returns `Ok(Some(()))` when the device computed `out`, and `Ok(None)`
    /// when this backend does not support device compute for the slot — the
    /// caller then falls back to computing from the host mirror ([`Self::weights`]).
    fn expert_ffn(
        &mut self,
        _slot: usize,
        _x: &[f32],
        _hidden: usize,
        _intermediate: usize,
        _out: &mut [f32],
    ) -> Result<Option<()>, DeviceError> {
        Ok(None)
    }

    /// Evaluate several staged experts for the same input `x` and write
    /// `sum_i weight_i * ffn_i(x)` into `out`, keeping intermediates on the
    /// device (one readback for the whole batch). Default `Ok(None)` =
    /// fall back to per-expert `expert_ffn` calls by the caller.
    fn expert_ffn_sum(
        &mut self,
        _jobs: &[(usize, f32)],
        _x: &[f32],
        _hidden: usize,
        _intermediate: usize,
        _out: &mut [f32],
    ) -> Result<Option<()>, DeviceError> {
        Ok(None)
    }
}

/// CPU reference device: slots are byte buffers in ordinary memory.
pub struct CpuDevice {
    slots: Vec<ExpertSlot>,
    buffers: Vec<Option<ExpertWeights>>,
}

impl CpuDevice {
    /// Create `count` empty slots of `bytes` bytes each.
    pub fn new(count: usize, bytes: usize) -> Self {
        let slots = (0..count).map(|index| ExpertSlot::new(index, 0..bytes)).collect();
        Self {
            slots,
            buffers: vec![None; count],
        }
    }
}

impl Device for CpuDevice {
    fn slots(&self) -> usize {
        self.slots.len()
    }

    fn slot(&self, index: usize) -> &ExpertSlot {
        &self.slots[index]
    }

    fn upload(&mut self, slot: usize, weights: &ExpertWeights) -> Result<u64, DeviceError> {
        let buffer = self
            .buffers
            .get_mut(slot)
            .ok_or_else(|| DeviceError::Copy(format!("no slot {slot}")))?;
        if weights.bytes() > self.slots[slot].bytes.end {
            return Err(DeviceError::OutOfMemory);
        }
        *buffer = Some(weights.clone());
        let generation = self.slots[slot].generation + 1;
        self.slots[slot].store(weights.id, 0);
        Ok(generation)
    }

    fn ready(&self, _slot: usize, _generation: u64) -> bool {
        // CPU copies complete synchronously.
        true
    }

    fn synchronize(&self, _slot: usize, _generation: u64) -> Result<(), DeviceError> {
        Ok(())
    }

    fn weights(&self, slot: usize) -> Option<&ExpertWeights> {
        self.buffers[slot].as_ref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dequant::Quant;
    use crate::expert::ExpertId;

    fn weights(id: ExpertId) -> ExpertWeights {
        ExpertWeights {
            id,
            quants: [Quant::Q4K; 3],
            gate: vec![0; 144],
            up: vec![0; 144],
            down: vec![0; 144],
        }
    }

    #[test]
    fn a_cpu_slot_holds_the_last_expert_uploaded() {
        let mut device = CpuDevice::new(2, 1024);
        assert_eq!(device.upload(0, &weights(ExpertId::new(0, 1))), Ok(1));
        assert!(device.slot(0).holds(ExpertId::new(0, 1)));
        assert_eq!(device.upload(0, &weights(ExpertId::new(1, 2))), Ok(2));
        assert_eq!(device.weights(0).unwrap().id, ExpertId::new(1, 2));
        assert_eq!(device.slot(0).generation, 2);
    }

    #[test]
    fn an_oversized_expert_is_rejected() {
        let mut device = CpuDevice::new(1, 100);
        assert_eq!(device.upload(0, &weights(ExpertId::new(0, 1))), Err(DeviceError::OutOfMemory));
    }
}
