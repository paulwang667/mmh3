//! Device factory for creating the appropriate expert streaming device.
//!
//! This module provides a unified interface for creating the appropriate device
//  implementation based on the target platform and user preferences.

use crate::device::{Device, DeviceError};
use crate::device::CpuDevice;

#[cfg(target_os = "macos")]
use crate::metal_device::MetalDevice;

#[cfg(target_os = "linux")]
use crate::cuda_device::CudaDevice;

/// Device backend to use for expert streaming.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceBackend {
    /// CPU reference implementation (always available).
    Cpu,
    /// Metal backend for Apple Silicon (macOS only).
    #[cfg(target_os = "macos")]
    Metal,
    /// CUDA backend for NVIDIA GPUs (Linux only).
    #[cfg(target_os = "linux")]
    Cuda,
}

impl Default for DeviceBackend {
    fn default() -> Self {
        #[cfg(target_os = "macos")]
        return DeviceBackend::Metal;
        #[cfg(target_os = "linux")]
        return DeviceBackend::Cuda;
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        return DeviceBackend::Cpu;
    }
}

/// Configuration for creating a device.
pub struct DeviceConfig {
    /// Which backend to use.
    pub backend: DeviceBackend,
    /// Number of expert slots in the arena.
    pub slots: usize,
    /// Bytes per slot (aligned to 256 bytes).
    pub slot_bytes: usize,
}

impl Default for DeviceConfig {
    fn default() -> Self {
        Self {
            backend: DeviceBackend::default(),
            slots: 16,
            slot_bytes: 3 * 256 * 256, // 3 matrices * 256 * 256 bytes (Q4_K aligned)
        }
    }
}

/// A device that holds expert weights, abstracting over the backend.
pub enum ExpertDevice {
    Cpu(CpuDevice),
    #[cfg(target_os = "macos")]
    Metal(MetalDevice),
    #[cfg(target_os = "linux")]
    Cuda(CudaDevice),
}

impl ExpertDevice {
    /// The underlying Metal device handle, if this is a Metal device.
    /// Used to upload dense weights into the same Metal context as the
    /// expert kernels, avoiding cross-context copies.
    #[cfg(target_os = "macos")]
    pub fn metal_device(&self) -> Option<mmh3_metal::Device> {
        match self {
            Self::Metal(d) => Some(d.device_clone()),
            _ => None,
        }
    }

    /// Create a new expert device from configuration.
    pub fn new(config: DeviceConfig) -> Result<Self, String> {
        match config.backend {
            DeviceBackend::Cpu => {
                let device = CpuDevice::new(config.slots, config.slot_bytes);
                Ok(Self::Cpu(device))
            }
            #[cfg(target_os = "macos")]
            DeviceBackend::Metal => {
                let device = MetalDevice::new(config.slots, config.slot_bytes)?;
                Ok(Self::Metal(device))
            }
            #[cfg(target_os = "linux")]
            DeviceBackend::Cuda => {
                let device = CudaDevice::new(config.slots, config.slot_bytes)?;
                Ok(Self::Cuda(device))
            }
        }
    }
}

impl Device for ExpertDevice {
    fn slots(&self) -> usize {
        match self {
            Self::Cpu(d) => d.slots(),
            #[cfg(target_os = "macos")]
            Self::Metal(d) => d.slots(),
            #[cfg(target_os = "linux")]
            Self::Cuda(d) => d.slots(),
        }
    }

    fn slot(&self, index: usize) -> &crate::expert::ExpertSlot {
        match self {
            Self::Cpu(d) => d.slot(index),
            #[cfg(target_os = "macos")]
            Self::Metal(d) => d.slot(index),
            #[cfg(target_os = "linux")]
            Self::Cuda(d) => d.slot(index),
        }
    }

    fn upload(&mut self, slot: usize, weights: &crate::expert::ExpertWeights) -> Result<u64, crate::device::DeviceError> {
        match self {
            Self::Cpu(d) => d.upload(slot, weights),
            #[cfg(target_os = "macos")]
            Self::Metal(d) => d.upload(slot, weights),
            #[cfg(target_os = "linux")]
            Self::Cuda(d) => d.upload(slot, weights),
        }
    }

    fn ready(&self, slot: usize, generation: u64) -> bool {
        match self {
            Self::Cpu(d) => d.ready(slot, generation),
            #[cfg(target_os = "macos")]
            Self::Metal(d) => d.ready(slot, generation),
            #[cfg(target_os = "linux")]
            Self::Cuda(d) => d.ready(slot, generation),
        }
    }

    fn synchronize(&self, slot: usize, generation: u64) -> Result<(), crate::device::DeviceError> {
        match self {
            Self::Cpu(d) => d.synchronize(slot, generation),
            #[cfg(target_os = "macos")]
            Self::Metal(d) => d.synchronize(slot, generation),
            #[cfg(target_os = "linux")]
            Self::Cuda(d) => d.synchronize(slot, generation),
        }
    }

    fn weights(&self, slot: usize) -> Option<&crate::expert::ExpertWeights> {
        match self {
            Self::Cpu(d) => d.weights(slot),
            #[cfg(target_os = "macos")]
            Self::Metal(d) => d.weights(slot),
            #[cfg(target_os = "linux")]
            Self::Cuda(d) => d.weights(slot),
        }
    }
    fn expert_ffn(
        &mut self,
        slot: usize,
        x: &[f32],
        hidden: usize,
        intermediate: usize,
        out: &mut [f32],
    ) -> Result<Option<()>, DeviceError> {
        match self {
            ExpertDevice::Cpu(device) => device.expert_ffn(slot, x, hidden, intermediate, out),
            #[cfg(target_os = "macos")]
            ExpertDevice::Metal(device) => device.expert_ffn(slot, x, hidden, intermediate, out),
            #[cfg(target_os = "linux")]
            ExpertDevice::Cuda(device) => device.expert_ffn(slot, x, hidden, intermediate, out),
        }
    }

    fn expert_ffn_sum(
        &mut self,
        jobs: &[(usize, f32)],
        x: &[f32],
        hidden: usize,
        intermediate: usize,
        out: &mut [f32],
    ) -> Result<Option<()>, DeviceError> {
        match self {
            ExpertDevice::Cpu(device) => device.expert_ffn_sum(jobs, x, hidden, intermediate, out),
            #[cfg(target_os = "macos")]
            ExpertDevice::Metal(device) => device.expert_ffn_sum(jobs, x, hidden, intermediate, out),
            #[cfg(target_os = "linux")]
            ExpertDevice::Cuda(device) => device.expert_ffn_sum(jobs, x, hidden, intermediate, out),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_device_creation() {
        let config = DeviceConfig {
            backend: DeviceBackend::Cpu,
            slots: 4,
            slot_bytes: 1024,
        };
        let device = ExpertDevice::new(config).unwrap();
        assert_eq!(device.slots(), 4);
    }

    #[test]
    fn default_backend() {
        let config = DeviceConfig::default();
        let device = ExpertDevice::new(config).unwrap();
        #[cfg(target_os = "macos")]
        assert!(matches!(device, ExpertDevice::Metal(_)));
        #[cfg(target_os = "linux")]
        assert!(matches!(device, ExpertDevice::Cuda(_)));
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        assert!(matches!(device, ExpertDevice::Cpu(_)));
    }
}