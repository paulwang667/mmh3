//! Metal zero-copy device implementation for MoE expert-weight streaming.
//!
//! On Apple Silicon, the GPU reads host memory directly through page-aligned regions.
//! An expert's quantized weights are streamed from the GGUF file into a page-aligned
//! `Region`, then wrapped into a Metal `Buffer` with zero copies. The 3-region
//! ping-pong from `mmh3_metal::streaming` is adapted for expert slots:
//!
//! - A few regions stay resident (hot experts, each with its own region).
//! - 3 regions rotate for cold experts: one being read from disk, one ready for
//!   the GPU, one the GPU is currently reading.
//!
//! `mmh3_metal::Region::bytes_mut` provides mutable access to write expert bytes
//! from the GGUF file; `Device::wrap` then creates a Metal buffer over that
//! region with zero copy. When the GPU finishes a command that reads the buffer,
//! Metal calls back to release the region, and `Region::unused` signals it can
//! be reused.

use crate::device::{Device, DeviceError};
use crate::expert::{ExpertSlot, ExpertWeights};
use mmh3_metal::{Device as MetalDeviceBase, Region, PAGE};
use std::collections::HashMap;
use std::sync::Arc;
use std::thread::JoinHandle;

/// Metal backend for the MoE expert stream.
///
/// `slots` is the total number of expert slots (some resident, some rotating).
/// Each slot holds the bytes for one expert's three matrices (gate, up, down).
pub struct MetalDevice {
    metal: MetalDeviceBase,
    slots: Vec<ExpertSlot>,
    /// Regions for the rotating cold-expert pipeline (3 regions for ping-pong).
    rotating_regions: Vec<Arc<Region>>,
    /// Map from slot index to its resident region (for hot experts).
    resident_regions: HashMap<usize, Arc<Region>>,
    /// Background loader thread (placeholder for future async loading).
    loader: Loader,
}

impl MetalDevice {
    /// Create a new Metal device with `slots` expert slots.
    ///
    /// Each slot needs `slot_bytes` bytes (rounded up to `PAGE`).
    pub fn new(slots: usize, slot_bytes: usize) -> Result<Self, String> {
        if slots == 0 {
            return Err("MetalDevice needs at least one slot".into());
        }
        let slot_pages = slot_bytes.div_ceil(PAGE);
        let slot_bytes_aligned = slot_pages * PAGE;

        let metal = MetalDeviceBase::new().map_err(|e| e.to_string())?;
        let mut rotating_regions = Vec::with_capacity(3);
        for _ in 0..3 {
            rotating_regions.push(Region::new(slot_bytes_aligned).map_err(|e| e.to_string())?);
        }

        // All slots initially empty
        let slots_vec = (0..slots)
            .map(|index| ExpertSlot::new(index, 0..slot_bytes_aligned))
            .collect();

        Ok(Self {
            metal,
            slots: slots_vec,
            rotating_regions,
            resident_regions: HashMap::new(),
            loader: Loader::start(),
        })
    }

    /// Get the slot's region (resident or rotating) as an immutable reference.
    fn slot_region(&self, slot: usize) -> Option<&Arc<Region>> {
        if let Some(r) = self.resident_regions.get(&slot) {
            Some(r)
        } else if slot < self.rotating_regions.len() {
            Some(&self.rotating_regions[slot])
        } else {
            None
        }
    }

    /// Get the slot's region as a mutable Arc (for writing).
    fn slot_region_mut(&mut self, slot: usize) -> Option<Arc<Region>> {
        if let Some(r) = self.resident_regions.get(&slot) {
            Some(r.clone())
        } else if slot < self.rotating_regions.len() {
            Some(self.rotating_regions[slot].clone())
        } else {
            None
        }
    }
}

impl Device for MetalDevice {
    fn slots(&self) -> usize {
        self.slots.len()
    }

    fn slot(&self, index: usize) -> &ExpertSlot {
        &self.slots[index]
    }

    fn upload(&mut self, slot: usize, weights: &ExpertWeights) -> Result<u64, DeviceError> {
        let _slot_bytes = self.slots[slot].bytes.end;

        // For slots in rotating_regions, use the region directly from the vector
        // This avoids Arc count issues since we have mutable access to the vector element
        if slot < self.rotating_regions.len() {
            let region = &mut self.rotating_regions[slot];
            let count = Arc::strong_count(region);
            eprintln!("DEBUG: slot {slot} rotating_regions Arc count = {count}");
            if !Region::unused(region) {
                return Err(DeviceError::Copy(format!(
                    "slot {slot} region still in use by GPU"
                )));
            }
            let mut_bytes = Region::bytes_mut(region)
                .ok_or_else(|| DeviceError::Copy("region not exclusively owned".into()))?;

            let mut offset = 0;
            for matrix_bytes in [&weights.gate, &weights.up, &weights.down] {
                let len = matrix_bytes.len();
                if offset + len > mut_bytes.len() {
                    return Err(DeviceError::OutOfMemory);
                }
                mut_bytes[offset..offset + len].copy_from_slice(matrix_bytes);
                offset += len;
            }

            let generation = self.slots[slot].generation + 1;
            self.slots[slot].store(weights.id, generation);

            if !self.resident_regions.contains_key(&slot) {
                self.resident_regions.insert(slot, self.rotating_regions[slot].clone());
            }
            return Ok(generation);
        }

        // For resident slots (slot >= rotating_regions.len()), use slot_region_mut
        // The region is already in resident_regions, so we clone it for mutable access
        let mut region = self
            .slot_region_mut(slot)
            .ok_or_else(|| DeviceError::Copy(format!("no region for slot {slot}")))?;
        let count = Arc::strong_count(&region);
        eprintln!("DEBUG: slot {slot} resident region Arc count = {count}");
        if !Region::unused(&region) {
            return Err(DeviceError::Copy(format!(
                "slot {slot} region still in use by GPU"
            )));
        }

        let mut_bytes = Region::bytes_mut(&mut region)
            .ok_or_else(|| DeviceError::Copy("region not exclusively owned".into()))?;

        let mut offset = 0;
        for matrix_bytes in [&weights.gate, &weights.up, &weights.down] {
            let len = matrix_bytes.len();
            if offset + len > mut_bytes.len() {
                return Err(DeviceError::OutOfMemory);
            }
            mut_bytes[offset..offset + len].copy_from_slice(matrix_bytes);
            offset += len;
        }

        let generation = self.slots[slot].generation + 1;
        self.slots[slot].store(weights.id, generation);
        // Already resident, nothing to do

        Ok(generation)
    }

    fn ready(&self, slot: usize, generation: u64) -> bool {
        // On Metal, upload is synchronous (we write directly to the region).
        // A slot is ready if its generation matches.
        self.slots[slot].generation == generation
    }

    fn synchronize(&self, _slot: usize, _generation: u64) -> Result<(), DeviceError> {
        // Upload is synchronous; nothing to wait for.
        Ok(())
    }
}

/// Background loader that fills expert regions from the GGUF file.
/// Currently unused since upload is synchronous; kept for future async overlap.
struct Loader {
    thread: Option<JoinHandle<()>>,
}

impl Loader {
    fn start() -> Self {
        Self { thread: None }
    }

    fn ensure_started(&mut self) {
        if self.thread.is_some() {
            return;
        }
        // Placeholder for future async loading
        self.thread = None;
    }

    fn shutdown(mut self) {
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dequant::Quant;
    use crate::expert::ExpertId;

    #[test]
    fn metal_device_creates_with_slots() {
        let device = MetalDevice::new(4, 1024).unwrap();
        assert_eq!(device.slots(), 4);
        assert_eq!(device.slot(0).bytes.end, (1024_usize).next_multiple_of(PAGE));
    }

    #[test]
    fn uploads_expert_and_ready() {
        let mut device = MetalDevice::new(2, 4096).unwrap();
        let weights = ExpertWeights {
            id: ExpertId::new(0, 3),
            quant: Quant::Q4K,
            gate: vec![0; 144],
            up: vec![0; 144],
            down: vec![0; 144],
        };
        let r#gen = device.upload(0, &weights).unwrap();
        assert!(device.ready(0, r#gen));
        assert_eq!(device.slot(0).resident, Some(ExpertId::new(0, 3)));
    }
}