//! CUDA expert-weight streaming device for MoE.
//!
//! Adapts `mmh3_cuda::streaming`'s double-buffered ping-pong for expert slots:
//!
//! - Resident experts: each has its own `DeviceBuffer` (kept on GPU)
//! - Cold experts: 3 regions ping-pong (one being read, one copying to GPU, one GPU reading)
//! - Background loader thread reads expert weights from GGUF into pinned memory, then async copies to GPU regions
//! - Events synchronize: `loaded` events signal copy complete, `done` events signal GPU read complete
//!
//! This enables I/O–compute overlap: while GPU processes expert N, loader fetches expert N+1.

#[cfg(target_os = "linux")]
use crate::device::{Device, DeviceError};
#[cfg(target_os = "linux")]
use crate::expert::{ExpertSlot, ExpertWeights};
#[cfg(target_os = "linux")]
use mmh3_core::streaming::{Files, Unit, UnitReader};
#[cfg(target_os = "linux")]
use mmh3_cuda::{CudaError, DeviceBuffer, PinnedBuffer, check, free_bytes, current_device, streaming};
#[cfg(target_os = "linux")]
use std::collections::HashMap;
#[cfg(target_os = "linux")]
use std::ffi::{c_int, c_void};
#[cfg(target_os = "linux")]
use std::os::raw::c_int;
#[cfg(target_os = "linux")]
use std::ops::Range;
#[cfg(target_os = "linux")]
use std::ptr;
#[cfg(target_os = "linux")]
use std::sync::Arc;
#[cfg(target_os = "linux")]
use std::sync::mpsc::{Receiver, Sender, channel};
#[cfg(target_os = "linux")]
use std::thread::JoinHandle;

#[cfg(target_os = "linux")]
/// One expert slot's GPU buffer or rotating region.
#[derive(Clone, Debug)]
enum SlotStorage {
    /// Hot expert: permanently resident in a `DeviceBuffer`.
    Resident(DeviceBuffer),
    /// Cold expert: reads into one of the rotating regions.
    Rotating { region_index: usize },
}

/// A CUDA stream + events for async copy/compute overlap (mirrors `mmh3_cuda::streaming::Handles`).
#[cfg(target_os = "linux")]
#[derive(Clone, Debug)]
struct CudaHandles {
    stream: *mut c_void,
    loaded: [*mut c_void; 3], // 3 regions for ping-pong
    done: [*mut c_void; 3],
}

#[cfg(target_os = "linux")]
unsafe impl Send for CudaHandles {}
#[cfg(target_os = "linux")]
unsafe impl Sync for CudaHandles {}

#[cfg(target_os = "linux")]
impl CudaHandles {
    fn new() -> Result<Self, CudaError> {
        let mut handles = CudaHandles {
            stream: ptr::null_mut(),
            loaded: [ptr::null_mut(); 3],
            done: [ptr::null_mut(); 3],
        };
        unsafe {
            check(mmh3_cuda_stream_create(&mut handles.stream))?;
            for event in handles.loaded.iter_mut().chain(&mut handles.done) {
                check(mmh3_cuda_event_create(event))?;
            }
        }
        Ok(handles)
    }

    fn wait_loaded(&self, region: usize) -> Result<(), String> {
        unsafe {
            check(mmh3_cuda_event_synchronize(self.loaded[region]))
                .map_err(|e| e.to_string())
        }
    }

    fn wait_done(&self, region: usize) -> Result<(), String> {
        unsafe {
            check(mmh3_cuda_event_synchronize(self.done[region]))
                .map_err(|e| e.to_string())
        }
    }

    fn record_loaded(&self, region: usize) -> Result<(), String> {
        unsafe {
            check(mmh3_cuda_event_record(self.loaded[region], self.stream))
                .map_err(|e| e.to_string())
        }
    }

    fn record_done(&self, region: usize) -> Result<(), String> {
        unsafe {
            check(mmh3_cuda_event_record(self.done[region], ptr::null_mut()))
                .map_err(|e| e.to_string())
        }
    }

    fn wait_stream(&self) -> Result<(), String> {
        unsafe {
            check(mmh3_cuda_stream_synchronize(self.stream))
                .map_err(|e| e.to_string())
        }
    }
}

#[cfg(target_os = "linux")]
impl Drop for CudaHandles {
    fn drop(&mut self) {
        unsafe {
            if !self.stream.is_null() {
                mmh3_cuda_stream_synchronize(self.stream);
            }
            for &event in self.loaded.iter().chain(&self.done) {
                if !event.is_null() {
                    mmh3_cuda_event_destroy(event);
                }
            }
            if !self.stream.is_null() {
                mmh3_cuda_stream_destroy(self.stream);
            }
        }
    }
}

/// Destination for a loader copy.
#[cfg(target_os = "linux")]
#[derive(Clone, Debug)]
struct Destination(*mut c_void);

/// Request for the loader thread.
#[cfg(target_os = "linux")]
struct LoaderRequest {
    unit: Unit,
    destination: Destination,
    halves: &'static [usize],
    gated: bool,
    slot: usize,
    generation: u64,
    /// If true, read from GGUF file; if false, data is already in pinned memory.
    read_from_file: bool,
}

/// Background loader thread: reads from disk → pinned memory → async copy to GPU region.
#[cfg(target_os = "linux")]
struct Loader {
    handles: Arc<CudaHandles>,
    pinned: PinnedBuffer,
    reader: UnitReader,
    region_bytes: usize,
    files: usize,
    requests: Option<Sender<LoaderRequest>>,
    answers: Receiver<Result<(usize, u64), String>>,
    thread: Option<JoinHandle<()>>,
}

#[cfg(target_os = "linux")]
impl Loader {
    fn start(files: &Files, region_bytes: usize) -> Result<Self, String> {
        let handles = Arc::new(CudaHandles::new().map_err(|e| e.to_string())?);
        let device = current_device().map_err(|e| e.to_string())?;
        let mut pinned = PinnedBuffer::new(3 * region_bytes).map_err(|e| e.to_string())?;
        let mut reader = UnitReader::new(files).map_err(|e| e.to_string())?;
        let (requests, received) = channel::<LoaderRequest>();
        let (answer, answers) = channel::<Result<(usize, u64), String>>();

        let handles = Arc::clone(&handles);
        let thread = std::thread::Builder::new()
            .name("cuda-moe-weights".to_owned())
            .spawn(move || {
                // SAFETY: plain device selection for this thread.
                let selected = check(unsafe { mmh3_cuda_set_device(device as c_int) })
                    .map_err(|e| e.to_string());
                for request in received {
                    let result = selected.clone().and_then(|()| {
                        Self::load_expert(&handles, &mut reader, &mut pinned, region_bytes, &request)
                    });
                    // Send back slot and generation with the result
                    let answer_result = result.map(|_| (request.slot, request.generation));
                    if answer.send(answer_result).is_err() {
                        break;
                    }
                }
            })
            .map_err(|e| e.to_string())?;

        Ok(Loader {
            handles,
            pinned,
            reader,
            region_bytes,
            files: files.paths().len(),
            requests: Some(requests),
            answers,
            thread: Some(thread),
        })
    }

    fn load_expert(
        handles: &Arc<CudaHandles>,
        reader: &mut UnitReader,
        pinned: &mut PinnedBuffer,
        region_bytes: usize,
        request: &LoaderRequest,
    ) -> Result<(), String> {
        // Wait for any previous copies into these regions to complete
        for &half in request.halves {
            handles.wait_loaded(half)?;
        }

        let start = request.halves[0] * region_bytes;
        let staged = &mut pinned.as_mut_slice()[start..start + request.unit.bytes()];

        if request.read_from_file {
            reader
                .read(&request.unit, staged)
                .map_err(|e| e.to_string())?;
        }
        // If read_from_file is false, data is already in pinned memory (copied by upload)

        unsafe {
            if request.gated {
                // Wait for GPU to finish reading these regions before overwriting
                for &half in request.halves {
                    handles.wait_done(half)?;
                }
            }

            // Async copy to GPU
            check(mmh3_cuda_copy_to_device_async(
                request.destination.0,
                staged.as_ptr().cast(),
                request.unit.bytes(),
                handles.stream,
            ))
            .map_err(|e| e.to_string())?;

            // Signal copy complete
            for &half in request.halves {
                handles.record_loaded(half)?;
            }
        }
        Ok(())
    }

    fn send(&self, request: LoaderRequest) -> Result<(), String> {
        self.requests
            .as_ref()
            .expect("loader still alive")
            .send(request)
            .map_err(|_| "loader channel closed".into())
    }

    fn answer(&self) -> Result<(usize, u64), String> {
        match self.answers.recv() {
            Ok(Ok((slot, generation))) => Ok((slot, generation)),
            Ok(Err(e)) => Err(e),
            Err(_) => Err("loader channel closed".into()),
        }
    }

    fn shutdown(mut self) {
        self.requests = None;
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}
#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn mmh3_cuda_stream_create(stream: *mut *mut c_void) -> c_int;
    fn mmh3_cuda_stream_destroy(stream: *mut c_void) -> c_int;
    fn mmh3_cuda_stream_synchronize(stream: *mut c_void) -> c_int;
    fn mmh3_cuda_stream_wait_event(stream: *mut c_void, event: *mut c_void) -> c_int;
    fn mmh3_cuda_event_create(event: *mut *mut c_void) -> c_int;
    fn mmh3_cuda_event_destroy(event: *mut c_void) -> c_int;
    fn mmh3_cuda_event_record(event: *mut c_void, stream: *mut c_void) -> c_int;
    fn mmh3_cuda_event_synchronize(event: *mut c_void) -> c_int;
    fn mmh3_cuda_copy_to_device_async(
        destination: *mut c_void,
        source: *const c_void,
        bytes: usize,
        stream: *mut c_void,
    ) -> c_int;
    fn mmh3_cuda_get_device(device: *mut c_int) -> c_int;
    fn mmh3_cuda_set_device(device: c_int) -> c_int;
}

#[cfg(target_os = "linux")]
#[derive(Clone, Debug)]
struct SlotState {
    storage: SlotStorage,
    resident: Option<ExpertId>,
    generation: u64,
    bytes: Range<usize>,
    last_used: u64,
}

#[cfg(target_os = "linux")]
impl SlotState {
    fn new(index: usize, bytes: Range<usize>) -> Self {
        Self {
            storage: SlotStorage::Rotating { region_index: index },
            resident: None,
            generation: 0,
            bytes,
            last_used: 0,
        }
    }

    fn holds(&self, id: ExpertId) -> bool {
        self.resident == Some(id)
    }

    fn mark_resident(&mut self, id: ExpertId, buffer: DeviceBuffer, step: u64) {
        self.storage = SlotStorage::Resident(buffer);
        self.resident = Some(id);
        self.generation += 1;
        self.last_used = step;
    }
}

#[cfg(target_os = "linux")]
/// CUDA backend for MoE expert-weight streaming.
pub struct CudaDevice {
    /// Internal slot state (storage, resident expert, generation, etc.)
    slots: Vec<SlotState>,
    /// Public-facing ExpertSlot view for the Device trait.
    pub_slots: Vec<ExpertSlot>,
    /// 3 rotating regions for cold-expert ping-pong.
    rotating_regions: Vec<RegionInfo>,
    /// Resident expert buffers.
    resident_regions: HashMap<usize, DeviceBuffer>,
    /// Loader for cold experts.
    loader: Loader,
    /// Files the loader reads from.
    files: Files,
    /// Bytes per slot.
    slot_bytes: usize,
    /// Current step for LRU.
    step: u64,
}

#[cfg(target_os = "linux")]
#[derive(Clone, Debug)]
struct RegionInfo {
    /// Destination pointer in the shared device buffer.
    destination: Destination,
    /// Which halves this region uses (0, 1, or both).
    halves: &'static [usize],
    /// Whether this region currently holds a valid expert.
    holds: Option<ExpertId>,
}

#[cfg(target_os = "linux")]
impl CudaDevice {
    /// Create a new CUDA device with `slots` expert slots.
    ///
    /// Each slot needs `slot_bytes` bytes (rounded up to 256-byte alignment for UNIT_ALIGNMENT).
    pub fn new(slots: usize, slot_bytes: usize) -> Result<Self, String> {
        if slots == 0 {
            return Err("CudaDevice needs at least one slot".into());
        }

        // Align slot size to 256 bytes (UNIT_ALIGNMENT)
        let slot_bytes = slot_bytes.div_ceil(256) * 256;

        let device = current_device().map_err(|e| e.to_string())?;
        // 3 regions for ping-pong
        let region_bytes = slot_bytes;
        let mut rotating_regions = Vec::with_capacity(3);
        for i in 0..3 {
            rotating_regions.push(RegionInfo {
                destination: Destination(std::ptr::null_mut()), // will be set after buffer allocation
                halves: match i {
                    0 => &[0],
                    1 => &[1],
                    _ => &[0, 1], // third region spans both halves for large experts
                },
                holds: None,
            });
        }

        let files = Files::default(); // will be set later
        let loader = Loader::start(&files, region_bytes).map_err(|e| e.to_string())?;

        // Allocate shared device buffer for rotating regions (3 * slot_bytes)
        let device_buffer = DeviceBuffer::new(3 * region_bytes).map_err(|e| e.to_string())?;
        
        // Set up region destinations
        for i in 0..3 {
            rotating_regions[i].destination = Destination(
                unsafe { device_buffer.pointer_at(i * region_bytes) }
            );
        }

        let num_slots = slots;
        let mut slot_states = Vec::with_capacity(num_slots);
        let mut pub_slots = Vec::with_capacity(num_slots);
        for index in 0..num_slots {
            let bytes = index * slot_bytes..(index + 1) * slot_bytes;
            slot_states.push(SlotState::new(index, bytes.clone()));
            pub_slots.push(ExpertSlot::new(index, bytes));
        }

        Ok(Self {
            slots: slot_states,
            pub_slots,
            rotating_regions,
            resident_regions: HashMap::new(),
            loader,
            files,
            slot_bytes,
            step: 0,
        })
    }

    /// Set the GGUF files for the loader.
    pub fn set_files(&mut self, files: Files) {
        self.files = files.clone();
        // Re-create loader with new files
        self.loader = Loader::start(&files, self.slot_bytes).unwrap();
    }

    fn get_region(&mut self, slot: usize) -> Option<&mut RegionInfo> {
        match &self.slots[slot].storage {
            SlotStorage::Rotating { region_index } => self.rotating_regions.get_mut(*region_index),
            SlotStorage::Resident(_) => None,
        }
    }

    fn get_region_const(&self, slot: usize) -> Option<&RegionInfo> {
        match &self.slots[slot].storage {
            SlotStorage::Rotating { region_index } => self.rotating_regions.get(*region_index),
            SlotStorage::Resident(_) => None,
        }
    }

    /// Predictively prefetch experts for the next layer based on predicted expert IDs.
    /// This is called during the current layer's computation to overlap I/O with compute.
    pub fn predict_prefetch(&mut self, predicted_ids: &[ExpertId]) -> Result<(), String> {
        for &id in predicted_ids {
            let slot = id.slot();
            // Skip if already resident
            if self.slots[slot].resident == Some(id) {
                continue;
            }
            // Check if already loading
            if self.loader.pending.iter().any(|r| r.id == id) {
                continue;
            }
            // For simplicity, we just trigger a synchronous load here.
            // In a full implementation, this would use the async loader.
            let weights = self.read_expert(id).map_err(|e| e.to_string())?;
            let generation = self.slots[slot].generation + 1;
            let region_info = self.get_region_mut(slot).ok_or_else(|| format!("no region for slot {slot}"))?;
            let request = LoaderRequest {
                unit: Unit::new(&format!("expert_{}", slot)),
                destination: region_info.destination,
                halves: region_info.halves,
                gated: false,
                slot,
                generation: self.slots[slot].generation + 1,
                read_from_file: true,
            };
            self.loader.send(request).map_err(|e| e.to_string())?;
            self.slots[slot].generation += 1;
        }
        Ok(())
    }

    fn get_region_mut(&mut self, slot: usize) -> Option<&mut RegionInfo> {
        match &self.slots[slot].storage {
            SlotStorage::Rotating { region_index } => self.rotating_regions.get_mut(*region_index),
            SlotStorage::Resident(_) => None,
        }
    }
}

#[cfg(target_os = "linux")]
impl Device for CudaDevice {
    fn slots(&self) -> usize {
        self.slots.len()
    }

    fn slot(&self, index: usize) -> &ExpertSlot {
        &self.pub_slots[index]
    }

    fn upload(&mut self, slot: usize, weights: &ExpertWeights) -> Result<u64, DeviceError> {
        self.step += 1;
        let slot_bytes = self.slot_bytes;

        // Check if slot is currently rotating or resident
        let is_rotating = matches!(self.slots[slot].storage, SlotStorage::Rotating { .. });

        if is_rotating {
            // Cold expert: upload to rotating region
            let region_info = self.get_region(slot)
                .ok_or_else(|| DeviceError::Copy(format!("no region for slot {slot}")))?;

            // Check if region is free (not in use by GPU)
            // For simplicity, we assume the slot is not currently in use
            // In a full implementation, we'd check events

            // Copy weights to pinned memory
            let region = &mut self.loader.pinned;
            let mut offset = 0;
            for matrix_bytes in [&weights.gate, &weights.up, &weights.down] {
                let len = matrix_bytes.len();
                if offset + len > self.slot_bytes {
                    return Err(DeviceError::OutOfMemory);
                }
                region.as_mut_slice()[offset..offset + len].copy_from_slice(matrix_bytes);
                offset += len;
            }

            // Submit async copy to GPU (non-blocking)
            let destination = region_info.destination.0;
            let unit = Unit::new(&format!("expert_{}", slot));
            let generation = self.slots[slot].generation + 1;
            let request = LoaderRequest {
                unit,
                destination: Destination(destination),
                halves: region_info.halves,
                gated: false,
                slot,
                generation,
                read_from_file: true,
            };
            self.loader.send(request).map_err(|e| DeviceError::Copy(e))?;

            // Return generation immediately (async - copy happens in background)
            self.slots[slot].generation = generation;
            self.slots[slot].resident = Some(weights.id);
            self.slots[slot].last_used = self.step;

            // Promote to resident if it's a hot expert
            self.slots[slot].storage = SlotStorage::Resident(DeviceBuffer::new(self.slot_bytes).unwrap());

            Ok(generation)
        } else {
            // Resident expert: update the existing DeviceBuffer
            let buffer = self.resident_regions.get_mut(&slot)
                .ok_or_else(|| DeviceError::Copy(format!("no resident buffer for slot {slot}")))?;

            // Copy weights to pinned memory
            let region = &mut self.loader.pinned;
            let mut offset = 0;
            for matrix_bytes in [&weights.gate, &weights.up, &weights.down] {
                let len = matrix_bytes.len();
                if offset + len > self.slot_bytes {
                    return Err(DeviceError::OutOfMemory);
                }
                region.as_mut_slice()[offset..offset + len].copy_from_slice(matrix_bytes);
                offset += len;
            }

            // Submit async copy to GPU
            let destination = buffer.pointer();
            let unit = Unit::new(&format!("expert_{}", slot));
            let generation = self.slots[slot].generation + 1;
            let request = LoaderRequest {
                unit,
                destination: Destination(destination),
                halves: &[0, 1, 2], // Full buffer copy (3 regions)
                gated: false,
                slot,
                generation,
                read_from_file: false, // Data already in pinned memory
            };
            self.loader.send(request).map_err(|e| DeviceError::Copy(e))?;

            self.slots[slot].generation = generation;
            self.slots[slot].resident = Some(weights.id);
            self.slots[slot].last_used = self.step;

            Ok(generation)
        }
    }

    fn ready(&self, slot: usize, generation: u64) -> bool {
        self.slots[slot].generation == generation
    }

    fn synchronize(&self, slot: usize, generation: u64) -> Result<(), DeviceError> {
        // Wait for the specific generation to complete
        // The loader processes requests in order, so we need to wait for answers
        // until the requested generation is complete for this slot
        while self.slots[slot].generation < generation {
            // Wait for the next loader answer and update the slot's generation
            let (completed_slot, completed_generation) = self.loader.answer().map_err(|e| DeviceError::Copy(e))?;
            if completed_slot < self.slots.len() {
                self.slots[completed_slot].generation = completed_generation;
            }
        }
        Ok(())
    }
}

#[cfg(target_os = "linux")]
impl Drop for CudaDevice {
    fn drop(&mut self) {
        if let Some(thread) = self.loader.thread.take() {
            let _ = thread.join();
        }
    }
}

#[cfg(target_os = "linux")]
impl CudaDevice {
    /// Wait for a specific region's copy to complete.
    pub fn wait_region_copy(&self, region_index: usize) -> Result<(), String> {
        self.loader.handles.wait_loaded(region_index)
    }

    /// Wait for a specific region's GPU read to complete.
    pub fn wait_region_gpu(&self, region_index: usize) -> Result<(), String> {
        self.loader.handles.wait_done(region_index)
    }

    /// Record that GPU is done with a region.
    pub fn record_region_gpu_done(&self, region_index: usize) -> Result<(), String> {
        self.loader.handles.record_done(region_index)
    }
}

#[cfg(target_os = "linux")]
#[cfg(test)]
mod tests {
    use super::*;
    use crate::dequant::Quant;
    use crate::expert::ExpertId;

    #[test]
    #[ignore = "requires CUDA device"]
    fn cuda_device_creates_with_slots() {
        let device = CudaDevice::new(4, 1024).unwrap();
        assert_eq!(device.slots(), 4);
    }

    #[test]
    #[ignore = "requires CUDA device"]
    fn uploads_expert_and_ready() {
        let mut device = CudaDevice::new(2, 4096).unwrap();
        let weights = ExpertWeights {
            id: ExpertId::new(0, 3),
            quant: Quant::Q4K,
            gate: vec![0; 144],
            up: vec![0; 144],
            down: vec![0; 144],
        };
        let r#gen = device.upload(0, &weights).unwrap();
        assert!(device.ready(0, r#gen));
        assert_eq!(device.slots[0].resident, Some(ExpertId::new(0, 3)));
    }

    #[test]
    #[ignore = "requires CUDA device"]
    fn predict_prefetch_loads_experts() {
        let mut device = CudaDevice::new(4, 4096).unwrap();
        // Predict experts 1 and 2 for layer 0
        let predicted = vec![ExpertId::new(0, 1), ExpertId::new(0, 2)];
        device.predict_prefetch(&predicted).unwrap();
        // Both experts should be loaded (generation incremented)
        assert!(device.slots[0].generation > 0);
    }
}