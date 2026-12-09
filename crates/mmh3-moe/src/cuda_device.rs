//! CUDA expert-weight streaming device for MoE.
//!
//! Mirrors the Metal backend's ownership model, adapted to discrete GPU
//! memory: every slot owns one [`DeviceBuffer`] and one completion event.
//! A background loader thread stages serialized expert bytes through pinned
//! memory and copies them to the slot's buffer on its own stream, so loads
//! overlap with computation on other slots.
//!
//! ## Honesty contract
//!
//! `upload` queues a request and returns immediately; the loader answers
//! only once the bytes are actually on the device (it waits for the event
//! recorded after the copy). `ready` reports true only for generations whose
//! answer has been consumed, so a queued-but-unacknowledged upload reports
//! `false`. `synchronize` is idempotent: answers are consumed in loader
//! order, out-of-order answers are buffered, and repeated calls return the
//! recorded outcome instead of blocking forever.
//!
//! `predict_prefetch` records predictions without touching slot state —
//! uploads carry their own bytes, so there is nothing to prefetch yet, and
//! claiming a generation that was never loaded would make `ready` lie.

use crate::device::{Device, DeviceError};
use crate::expert::{ExpertId, ExpertSlot, ExpertWeights};
use mmh3_cuda::loader::PinnedBuffer;
use mmh3_cuda::{DeviceBuffer, check};
use std::collections::{HashMap, VecDeque};
use std::ffi::{c_int, c_void};
use std::sync::Mutex;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::thread::JoinHandle;

unsafe extern "C" {
    fn mmh3_cuda_stream_create(stream: *mut *mut c_void) -> c_int;
    fn mmh3_cuda_stream_destroy(stream: *mut c_void) -> c_int;
    fn mmh3_cuda_stream_synchronize(stream: *mut c_void) -> c_int;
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

// ---------------------------------------------------------------------------
// Loader protocol
// ---------------------------------------------------------------------------

/// The device side of one slot: where its bytes land and the event that
/// marks them there.
#[derive(Clone, Copy)]
struct SlotHandles {
    destination: *mut c_void,
    loaded: *mut c_void,
}

// SAFETY: device addresses and event handles name context-wide resources,
// not thread-local state; the CUDA runtime accepts calls on them from any
// thread. Only the loader thread touches them, and it is the sole writer of
// the bytes and the sole recorder of the event.
unsafe impl Send for SlotHandles {}
unsafe impl Sync for SlotHandles {}

/// A request to the background loader thread: copy `data` into slot `slot`'s
/// device buffer and answer once the bytes are on the device.
struct LoaderRequest {
    slot: usize,
    generation: u64,
    handles: SlotHandles,
    /// Serialized expert bytes (gate ‖ up ‖ down).
    data: Vec<u8>,
}

/// A response from the background loader thread.
struct LoaderAnswer {
    slot: usize,
    generation: u64,
    error: Option<String>,
}

/// The copy stream every load travels on.
///
/// A CUDA stream belongs to the device context, not to a thread: the runtime
/// accepts calls on it from any thread. This one is created on the main
/// thread and used only by the loader thread, which outlives every request
/// enqueued on it, so moving it into that thread is safe.
struct Stream(*mut c_void);

// SAFETY: see above.
unsafe impl Send for Stream {}

impl Stream {
    fn new() -> Result<Self, String> {
        let mut stream = std::ptr::null_mut();
        // SAFETY: `stream` is a valid out pointer.
        check(unsafe { mmh3_cuda_stream_create(&mut stream) })
            .map_err(|error| error.to_string())?;
        Ok(Stream(stream))
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        // SAFETY: the stream was created here and is destroyed once, after
        // every load has been answered, so no copy is left in flight.
        unsafe {
            mmh3_cuda_stream_synchronize(self.0);
            mmh3_cuda_stream_destroy(self.0);
        }
    }
}

/// Background loader thread for CUDA expert streaming.
///
/// Stages each request through pinned memory and copies it to the device on
/// its own stream, so a load overlaps with computation elsewhere. The stream
/// and pinned buffer live entirely on the loader thread; this handle only
/// owns the channels and the thread.
struct Loader {
    /// `None` after shutdown: the channel's send half is dropped, the loader
    /// thread drains what is queued and exits.
    requests: Option<Sender<LoaderRequest>>,
    answers: Receiver<LoaderAnswer>,
    thread: Option<JoinHandle<()>>,
}

impl Loader {
    fn start(slot_bytes: usize) -> Result<Self, String> {
        let mut device = 0;
        // SAFETY: `device` is a valid out pointer.
        check(unsafe { mmh3_cuda_get_device(&mut device) })
            .map_err(|error| error.to_string())?;
        let stream = Stream::new()?;
        let mut pinned = PinnedBuffer::new(slot_bytes).map_err(|error| error.to_string())?;
        let (requests, received) = channel::<LoaderRequest>();
        let (answer_tx, answer_rx) = channel();
        let thread = std::thread::Builder::new()
            .name("moe-cuda-loader".to_owned())
            .spawn(move || {
                // SAFETY: plain device selection for this thread.
                let selected = check(unsafe { mmh3_cuda_set_device(device) })
                    .map_err(|error| error.to_string());
                for request in received {
                    // A device-selection failure applies to every request;
                    // otherwise load_expert returns the load outcome.
                    let error = match selected.clone() {
                        Ok(()) => load_expert(&stream, &mut pinned, &request),
                        Err(error) => Some(error),
                    };
                    let answer = LoaderAnswer {
                        slot: request.slot,
                        generation: request.generation,
                        error,
                    };
                    if answer_tx.send(answer).is_err() {
                        break;
                    }
                }
                // `stream` and `pinned` drop here, after every queued request
                // has been answered: the stream is synchronized and destroyed.
            })
            .map_err(|error| format!("spawn cuda expert loader thread: {error}"))?;
        Ok(Self {
            requests: Some(requests),
            answers: answer_rx,
            thread: Some(thread),
        })
    }

    /// Queue a request, returning it to the caller if the loader is gone.
    fn send(&self, request: LoaderRequest) -> Result<(), LoaderRequest> {
        match self.requests.as_ref() {
            Some(requests) => requests.send(request).map_err(|err| err.0),
            None => Err(request),
        }
    }

    /// Wait for the next answer. `None` means the loader thread has exited.
    fn answer(&self) -> Option<LoaderAnswer> {
        self.answers.recv().ok()
    }

    /// Drop the send half so the loader drains its queue and exits, then wait
    /// for it. Takes `&mut self` so `Drop` can call it.
    fn shutdown(&mut self) {
        drop(self.requests.take());
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

/// Stages one expert through pinned memory and copies it to the device,
/// waiting until the bytes are there before returning.
///
/// The answer promises completion, so this waits for the event recorded
/// after the copy rather than answering on enqueue. The pinned buffer is
/// idle here: the previous load waited for its own copy the same way.
fn load_expert(
    stream: &Stream,
    pinned: &mut PinnedBuffer,
    request: &LoaderRequest,
) -> Option<String> {
    let bytes = request.data.len();
    let available = pinned.as_mut_slice().len();
    let Some(staged) = pinned.as_mut_slice().get_mut(..bytes) else {
        return Some(format!(
            "expert needs {bytes} bytes, pinned buffer holds {available}"
        ));
    };
    // SAFETY: the staged slice covers the request's bytes; the destination
    // buffer holds `slot_bytes` and upload rejects larger experts; the
    // stream and event belong to handles that outlive this call.
    let result = unsafe {
        staged.copy_from_slice(&request.data);
        check(mmh3_cuda_copy_to_device_async(
            request.handles.destination,
            staged.as_ptr().cast(),
            bytes,
            stream.0,
        ))
        .and_then(|()| check(mmh3_cuda_event_record(request.handles.loaded, stream.0)))
        .and_then(|()| check(mmh3_cuda_event_synchronize(request.handles.loaded)))
    };
    result.err().map(|error| error.to_string())
}

/// Maps a loader result onto a device error.
fn to_device_error(result: &Result<(), String>) -> Result<(), DeviceError> {
    match result {
        Ok(()) => Ok(()),
        Err(message) => Err(DeviceError::Copy(message.clone())),
    }
}

// ---------------------------------------------------------------------------
// CUDA device
// ---------------------------------------------------------------------------

/// One slot's device memory and its completion event.
struct SlotGpu {
    buffer: DeviceBuffer,
    /// Recorded on the copy stream once the buffer holds the loaded expert.
    loaded: *mut c_void,
}

/// CUDA device that streams expert weights into per-slot device buffers.
///
/// Each slot owns one [`DeviceBuffer`] and one event. `upload` serializes
/// the expert and queues a request on the background loader; the loader
/// stages the bytes through pinned memory and copies them to the buffer on
/// its own stream, answering only once the bytes are on the device.
pub struct CudaDevice {
    /// Public per-slot bookkeeping, as in every device.
    slots: Vec<ExpertSlot>,
    /// Per-slot device state, parallel to `slots`.
    gpu: Vec<SlotGpu>,
    loader: Loader,
    /// Out-of-order answers waiting for a matching `synchronize`.
    answer_buffer: Mutex<VecDeque<LoaderAnswer>>,
    /// Recorded loader outcomes, so `synchronize` is idempotent.
    resolved: Mutex<HashMap<(usize, u64), Result<(), String>>>,
    /// Experts predicted as upcoming. Recorded only, like the Metal backend.
    predicted: Vec<ExpertId>,
    /// Host-side mirror of each slot's staged weights. The device buffers hold
    /// the bytes for the GPU kernels; the mirror lets the CPU reference decoder
    /// compute from the same expert without re-reading the checkpoint. Set when
    /// an upload is queued, so it always matches what was asked to be staged.
    mirror: Vec<Option<ExpertWeights>>,
}

impl CudaDevice {
    /// Build a device with `slots` expert slots of `slot_bytes` bytes each.
    pub fn new(slots: usize, slot_bytes: usize) -> Result<Self, String> {
        if slots == 0 {
            return Err("CudaDevice needs at least one slot".into());
        }
        if slot_bytes == 0 {
            return Err("CudaDevice slots need at least one byte".into());
        }
        let mut slot_states = Vec::with_capacity(slots);
        let mut gpu = Vec::with_capacity(slots);
        for index in 0..slots {
            slot_states.push(ExpertSlot::new(index, 0..slot_bytes));
            let mut loaded = std::ptr::null_mut();
            // SAFETY: `loaded` is a valid out pointer; the event is
            // destroyed once in `Drop`, after the loader has exited.
            check(unsafe { mmh3_cuda_event_create(&mut loaded) })
                .map_err(|error| error.to_string())?;
            gpu.push(SlotGpu {
                buffer: DeviceBuffer::new(slot_bytes).map_err(|error| error.to_string())?,
                loaded,
            });
        }
        // Start the loader last: if buffer or event setup fails above, no
        // thread has been spawned yet.
        let loader = Loader::start(slot_bytes)?;
        Ok(Self {
            slots: slot_states,
            gpu,
            loader,
            answer_buffer: Mutex::new(VecDeque::new()),
            resolved: Mutex::new(HashMap::new()),
            predicted: Vec::new(),
            mirror: vec![None; slots],
        })
    }

    /// Whether the load of `(slot, generation)` is still in flight: its
    /// answer has neither been consumed nor buffered yet.
    fn load_pending(&self, slot: usize, generation: u64) -> bool {
        let key = (slot, generation);
        if self.resolved.lock().unwrap().contains_key(&key) {
            return false;
        }
        !self
            .answer_buffer
            .lock()
            .unwrap()
            .iter()
            .any(|answer| answer.slot == slot && answer.generation == generation)
    }

    /// Record a set of experts predicted to be needed soon.
    ///
    /// Like the Metal backend this is a stub for future file-based
    /// prefetching: predictions are recorded only and never touch slot
    /// state, because uploads carry their own bytes and there is nothing to
    /// read ahead of them.
    pub fn predict_prefetch(&mut self, experts: &[ExpertId]) -> Result<(), DeviceError> {
        self.predicted.extend(experts.iter().copied());
        Ok(())
    }

    /// Take a matching answer out of the buffer, if one is there.
    fn drain_matching(&self, slot: usize, generation: u64) -> Option<Result<(), String>> {
        let mut buffer = self.answer_buffer.lock().unwrap();
        if let Some(position) = buffer
            .iter()
            .position(|answer| answer.slot == slot && answer.generation == generation)
        {
            let answer = buffer.remove(position).expect("position found");
            return Some(match answer.error {
                Some(error) => Err(error),
                None => Ok(()),
            });
        }
        None
    }
}

impl Device for CudaDevice {
    fn slots(&self) -> usize {
        self.slots.len()
    }

    fn slot(&self, index: usize) -> &ExpertSlot {
        &self.slots[index]
    }

    fn upload(&mut self, slot: usize, weights: &ExpertWeights) -> Result<u64, DeviceError> {
        let Some(slot_bytes) = self.slots.get(slot).map(|slot| slot.bytes.end) else {
            return Err(DeviceError::Copy(format!("no slot {slot}")));
        };

        // If the slot's previous load is still in flight, wait for it before
        // reusing the slot: the new copy must not race that load, and the
        // device buffer holds the old expert until then.
        let current = self.slots[slot].generation;
        if current > 0 && self.load_pending(slot, current) {
            self.synchronize(slot, current)?;
        }

        let mut data = Vec::with_capacity(weights.bytes());
        data.extend_from_slice(&weights.gate);
        data.extend_from_slice(&weights.up);
        data.extend_from_slice(&weights.down);
        if data.len() > slot_bytes {
            return Err(DeviceError::OutOfMemory);
        }

        // The load will complete under `generation + 1`. The slot's
        // bookkeeping is only updated once the request is queued, so a
        // failed send leaves the slot exactly as it was.
        let generation = self.slots[slot].generation + 1;
        let gpu = &self.gpu[slot];
        if let Err(_request) = self.loader.send(LoaderRequest {
            slot,
            generation,
            handles: SlotHandles {
                destination: gpu.buffer.pointer(),
                loaded: gpu.loaded,
            },
            data,
        }) {
            return Err(DeviceError::Copy(
                "the expert loader is not running".into(),
            ));
        }
        self.slots[slot].store(weights.id, 0);
        // The mirror is set once the request is safely queued, so it never
        // claims an upload that was rejected before queueing.
        self.mirror[slot] = Some(weights.clone());
        debug_assert_eq!(self.slots[slot].generation, generation);
        Ok(generation)
    }

    /// Whether the load of `(slot, generation)` has completed. Honest: a
    /// generation is ready only once its answer has been consumed, so a
    /// queued-but-unacknowledged upload reports `false`.
    fn ready(&self, slot: usize, generation: u64) -> bool {
        self.resolved.lock().unwrap().contains_key(&(slot, generation))
    }

    fn weights(&self, slot: usize) -> Option<&ExpertWeights> {
        self.mirror[slot].as_ref()
    }

    /// Block until the loader has copied `(slot, generation)` to the device.
    ///
    /// Answers come back in loader order. An answer for another slot is
    /// buffered and drained by a later matching `synchronize`; an answer for
    /// an already-resolved generation is never seen again, so repeated calls
    /// return the recorded outcome instead of blocking forever.
    fn synchronize(&self, slot: usize, generation: u64) -> Result<(), DeviceError> {
        let key = (slot, generation);
        if let Some(result) = self.resolved.lock().unwrap().get(&key) {
            return to_device_error(result);
        }
        if let Some(result) = self.drain_matching(slot, generation) {
            self.resolved.lock().unwrap().insert(key, result.clone());
            return to_device_error(&result);
        }
        loop {
            let answer = self.loader.answer().ok_or_else(|| {
                DeviceError::Copy("the expert loader stopped before answering".into())
            })?;
            if answer.slot == slot && answer.generation == generation {
                let result = match answer.error {
                    Some(error) => Err(error),
                    None => Ok(()),
                };
                self.resolved.lock().unwrap().insert(key, result.clone());
                return to_device_error(&result);
            }
            self.answer_buffer.lock().unwrap().push_back(answer);
        }
    }
}

impl Drop for CudaDevice {
    fn drop(&mut self) {
        // Stop the loader first: it may still be copying into the buffers,
        // and the buffers are freed below.
        self.loader.shutdown();
        // Destroy the per-slot events. The copy stream lives inside the
        // loader and is destroyed with it, after this join, so no copy is
        // left in flight on any event.
        for slot in &mut self.gpu {
            if !slot.loaded.is_null() {
                // SAFETY: the event was created here and is destroyed once,
                // after the loader has exited.
                unsafe { mmh3_cuda_event_destroy(slot.loaded) };
                slot.loaded = std::ptr::null_mut();
            }
        }
        // The DeviceBuffers free themselves.
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dequant::Quant;
    use std::time::{Duration, Instant};

    fn weights(id: ExpertId, byte: u8) -> ExpertWeights {
        ExpertWeights {
            id,
            quant: Quant::Q4K,
            gate: vec![byte; 144],
            up: vec![byte; 144],
            down: vec![byte; 144],
        }
    }

    #[test]
    #[ignore = "requires CUDA device"]
    fn cuda_device_creates_with_slots() {
        let device = CudaDevice::new(4, 1024).unwrap();
        assert_eq!(device.slots(), 4);
        for slot in device.slots.iter() {
            assert_eq!(slot.generation, 0);
            assert!(slot.resident.is_none());
        }
    }

    #[test]
    #[ignore = "requires CUDA device"]
    fn uploads_expert_and_ready() {
        let mut device = CudaDevice::new(2, 4096).unwrap();
        let id = ExpertId::new(0, 1);
        let generation = device.upload(0, &weights(id, 7)).unwrap();
        assert_eq!(generation, 1);
        assert!(device.slot(0).holds(id));
        // Queued, but not yet acknowledged: ready stays false until the load
        // completes and synchronize consumes the answer.
        assert!(!device.ready(0, generation));
        device.synchronize(0, generation).unwrap();
        assert!(device.ready(0, generation));
    }

    #[test]
    #[ignore = "requires CUDA device"]
    fn upload_is_non_blocking_for_fresh_slots() {
        let mut device = CudaDevice::new(4, 4096).unwrap();
        let start = Instant::now();
        for slot in 0..4 {
            device
                .upload(slot, &weights(ExpertId::new(0, slot), slot as u8))
                .unwrap();
        }
        // Four uploads to four distinct slots queue without waiting.
        assert!(start.elapsed() < Duration::from_secs(1));
        for slot in 0..4 {
            // Every slot's first upload completes under generation 1: each
            // slot starts at 0 and the upload bumps it once.
            device.synchronize(slot, 1).unwrap();
            assert!(device.ready(slot, 1));
        }
    }

    #[test]
    #[ignore = "requires CUDA device"]
    fn out_of_order_synchronize_buffers_answers() {
        let mut device = CudaDevice::new(2, 4096).unwrap();
        device
            .upload(0, &weights(ExpertId::new(0, 0), 1))
            .unwrap();
        device
            .upload(1, &weights(ExpertId::new(0, 1), 2))
            .unwrap();
        // Synchronize slot 1 first; slot 0's answer arrives out of order and
        // must be buffered, not lost.
        device.synchronize(1, 1).unwrap();
        assert!(device.ready(1, 1));
        device.synchronize(0, 1).unwrap();
        assert!(device.ready(0, 1));
    }

    #[test]
    #[ignore = "requires CUDA device"]
    fn reusing_a_slot_waits_for_its_in_flight_load() {
        let mut device = CudaDevice::new(1, 4096).unwrap();
        let first = ExpertId::new(0, 0);
        let second = ExpertId::new(0, 1);
        device.upload(0, &weights(first, 1)).unwrap();
        // No synchronize in between: the second upload must wait for the
        // first load to be answered, then overwrite the slot.
        let generation = device.upload(0, &weights(second, 2)).unwrap();
        assert_eq!(generation, 2);
        assert!(device.slot(0).holds(second));
        device.synchronize(0, generation).unwrap();
        assert!(device.ready(0, generation));
        // The first request's answer was consumed by the reuse wait; asking
        // for it again returns its recorded outcome instead of blocking.
        device.synchronize(0, 1).unwrap();
        assert!(device.ready(0, 1));
    }

    #[test]
    #[ignore = "requires CUDA device"]
    fn predict_prefetch_records_without_loading() {
        let mut device = CudaDevice::new(2, 4096).unwrap();
        let experts = vec![ExpertId::new(0, 0), ExpertId::new(0, 1)];
        device.predict_prefetch(&experts).unwrap();
        // Predictions never touch slot state: no phantom generations, and
        // no slot has a load in flight.
        assert_eq!(device.predicted.len(), 2);
        assert_eq!(device.slots[0].generation, 0);
        assert_eq!(device.slots[1].generation, 0);
        assert!(!device.load_pending(0, 1));
        assert!(!device.load_pending(1, 1));
    }

    #[test]
    #[ignore = "requires CUDA device"]
    fn oversized_expert_is_rejected() {
        let mut device = CudaDevice::new(1, 16384).unwrap();
        // Weights past the slot's allocation are rejected instead of
        // overflowing the device buffer.
        let weights = ExpertWeights {
            id: ExpertId::new(0, 0),
            quant: Quant::Q4K,
            gate: vec![1; 8192],
            up: vec![2; 8192],
            down: vec![3; 8192],
        };
        let result = device.upload(0, &weights);
        assert_eq!(result, Err(DeviceError::OutOfMemory));
        // The slot is untouched.
        assert_eq!(device.slots[0].generation, 0);
        assert!(device.slots[0].resident.is_none());
    }
}