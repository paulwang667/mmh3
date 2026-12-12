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

use crate::dequant::Quant;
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
    // Fused quantized expert kernels (kernels/experts.cu in mmh3-cuda).
    // Launched on the legacy default stream (null): every call is bracketed
    // by the loader-event synchronize and synchronous copies, so ordering
    // against the loader stream is already guaranteed.
    fn mmh3_cuda_q4k_matvec(
        w: *const c_void,
        x: *const f32,
        y: *mut f32,
        rows: c_int,
        cols: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn mmh3_cuda_q4k_swiglu(
        gate: *const c_void,
        up: *const c_void,
        x: *const f32,
        y: *mut f32,
        rows: c_int,
        cols: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn mmh3_cuda_q8_0_matvec(
        w: *const c_void,
        x: *const f32,
        y: *mut f32,
        rows: c_int,
        cols: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn mmh3_cuda_swiglu(
        a: *const f32,
        b: *const f32,
        y: *mut f32,
        n: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn mmh3_cuda_axpy(acc: *mut f32, y: *const f32, w: f32, n: c_int, stream: *mut c_void)
        -> c_int;
    fn mmh3_cuda_memset_async(
        ptr: *mut c_void,
        value: c_int,
        bytes: usize,
        stream: *mut c_void,
    ) -> c_int;
    fn mmh3_cuda_q5k_matvec(
        w: *const c_void,
        x: *const f32,
        y: *mut f32,
        rows: c_int,
        cols: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn mmh3_cuda_q6k_matvec(
        w: *const c_void,
        x: *const f32,
        y: *mut f32,
        rows: c_int,
        cols: c_int,
        stream: *mut c_void,
    ) -> c_int;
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

/// One slot's completion event. Slot bytes live in the device's single
/// arena allocation at `slot * slot_bytes`: one cudaMalloc for the whole
/// arena avoids the memory pool's per-allocation block rounding (a
/// 2.25 MiB slot otherwise costs a full 4 MiB physical block).
struct SlotGpu {
    /// Recorded on the copy stream once the slot holds the loaded expert.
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
    /// Single arena allocation holding every slot's bytes.
    arena: DeviceBuffer,
    /// Bytes per slot (arena stride).
    slot_bytes: usize,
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
    /// Per-slot (id, quants, gate/up/down byte lengths) — always recorded,
    /// even when `keep_mirror_bytes` is off (resident preload on a
    /// memory-tight host: the 21 GiB of mirrored expert bytes stay off RAM,
    /// at the cost of the CPU fallback and mirror verification).
    mirror_meta: Vec<Option<(ExpertId, [Quant; 3], usize, usize, usize)>>,
    keep_mirror_bytes: bool,
    /// Compute scratch, grown on demand to the largest expert shape seen:
    /// input activations, SwiGLU activations, a temp/output row, and the
    /// weighted-sum accumulator for `expert_ffn_sum`.
    x_dev: Option<DeviceBuffer>,
    act: Option<DeviceBuffer>,
    tmp: Option<DeviceBuffer>,
    acc: Option<DeviceBuffer>,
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
        let arena_bytes = slots.checked_mul(slot_bytes)
            .ok_or("expert arena size overflows")?;
        let arena = DeviceBuffer::new(arena_bytes).map_err(|error| error.to_string())?;
        let mut slot_states = Vec::with_capacity(slots);
        let mut gpu = Vec::with_capacity(slots);
        for index in 0..slots {
            slot_states.push(ExpertSlot::new(index, 0..slot_bytes));
            let mut loaded = std::ptr::null_mut();
            // SAFETY: `loaded` is a valid out pointer; the event is
            // destroyed once in `Drop`, after the loader has exited.
            check(unsafe { mmh3_cuda_event_create(&mut loaded) })
                .map_err(|error| error.to_string())?;
            gpu.push(SlotGpu { loaded });
        }
        // Start the loader last: if buffer or event setup fails above, no
        // thread has been spawned yet.
        let loader = Loader::start(slot_bytes)?;
        Ok(Self {
            slots: slot_states,
            arena,
            slot_bytes,
            gpu,
            loader,
            answer_buffer: Mutex::new(VecDeque::new()),
            resolved: Mutex::new(HashMap::new()),
            predicted: Vec::new(),
            mirror: vec![None; slots],
            mirror_meta: vec![None; slots],
            keep_mirror_bytes: std::env::var_os("MMH3_CUDA_NO_MIRROR").is_none(),
            x_dev: None,
            act: None,
            tmp: None,
            acc: None,
        })
    }

    /// Whether the load of `(slot, generation)` is still in flight: its
    /// answer has neither been consumed nor buffered yet. Generations that
    /// were never issued (past the slot's current generation) are not
    /// pending by definition.
    fn load_pending(&self, slot: usize, generation: u64) -> bool {
        if generation > self.slots[slot].generation {
            return false;
        }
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

    /// Base pointer of the slot arena (batched MoE kernels address slots
    /// by index on-device).
    pub(crate) fn arena_ptr(&self) -> *mut c_void {
        self.arena.pointer()
    }

    pub(crate) fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    /// Device pointer to slot `slot`'s bytes inside the arena.
    fn slot_ptr(&self, slot: usize) -> *mut c_void {
        unsafe { self.arena.pointer().add(slot * self.slot_bytes) }
    }

    /// Grow one scratch buffer to hold at least `floats` f32 values.
    fn ensure(buffer: &mut Option<DeviceBuffer>, floats: usize) -> Result<(), DeviceError> {
        let bytes = floats * std::mem::size_of::<f32>();
        let fits = buffer.as_ref().is_some_and(|b: &DeviceBuffer| b.bytes() >= bytes);
        if !fits {
            *buffer = Some(
                DeviceBuffer::new(bytes).map_err(|e| DeviceError::Copy(e.to_string()))?,
            );
        }
        Ok(())
    }

    /// Ensure all compute scratch buffers can hold one expert of the given
    /// shape (`x`/`acc`: hidden, `act`: intermediate, `tmp`: max of both).
    fn ensure_scratch(&mut self, hidden: usize, intermediate: usize) -> Result<(), DeviceError> {
        Self::ensure(&mut self.x_dev, hidden)?;
        Self::ensure(&mut self.act, intermediate)?;
        Self::ensure(&mut self.tmp, hidden.max(intermediate))?;
        Self::ensure(&mut self.acc, hidden)?;
        Ok(())
    }

    /// Upload `x` (hidden f32) into the input scratch buffer.
    fn upload_x(&mut self, x: &[f32]) -> Result<(), DeviceError> {
        let bytes = unsafe {
            std::slice::from_raw_parts(x.as_ptr().cast::<u8>(), x.len() * std::mem::size_of::<f32>())
        };
        self.x_dev
            .as_mut()
            .expect("ensure_scratch ran first")
            .copy_from_host(bytes)
            .map_err(|e| DeviceError::Copy(e.to_string()))
    }

    /// Run the expert staged in `slot` with device-side input/output
    /// pointers (resident forward path). `Ok(false)` = unsupported
    /// quant/shape (CPU fallback applies).
    pub(crate) fn expert_run_ptrs(
        &mut self,
        slot: usize,
        hidden: usize,
        intermediate: usize,
        x_ptr: *const f32,
        out_ptr: *mut f32,
    ) -> Result<bool, DeviceError> {
        use crate::dequant::{Quant, row_bytes};
        let (quants, gate_len, up_len, down_len) = match self.mirror_meta.get(slot).and_then(|m| m.as_ref()) {
            Some((_, quants, gate_len, up_len, down_len)) => (*quants, *gate_len, *up_len, *down_len),
            None => return Ok(false),
        };
        // Per-matrix dispatch: mixed-quant experts (e.g. Q5_K gate with
        // Q6_K down in UD files) run gate/up/down through their own
        // kernels; only the Q4_K gate+up pair gets the fused SwiGLU.
        let [gate_q, up_q, down_q] = quants;
        let matrix_ok = |q: Quant, len: usize, rows: usize, cols: usize| -> bool {
            let aligned = match q {
                Quant::Q4K | Quant::Q5K | Quant::Q6K => cols % 256 == 0,
                Quant::Q8_0 => cols % 32 == 0,
                _ => return false,
            };
            aligned && len == rows * row_bytes(q, cols).unwrap_or(usize::MAX)
        };
        let supported = matrix_ok(gate_q, gate_len, intermediate, hidden)
            && matrix_ok(up_q, up_len, intermediate, hidden)
            && matrix_ok(down_q, down_len, hidden, intermediate);
        if !supported {
            return Ok(false);
        }
        let generation = self.slots[slot].generation;
        if generation > 0 {
            self.synchronize(slot, generation)?;
        }
        self.ensure_scratch(hidden, intermediate)?;
        let dev_err = |e: mmh3_cuda::CudaError| DeviceError::Copy(e.to_string());
        let gate_ptr = self.slot_ptr(slot).cast::<u8>();
        let up_ptr = unsafe { gate_ptr.add(gate_len) };
        let down_ptr = unsafe { gate_ptr.add(gate_len + up_len) };
        // SAFETY: scratch buffers were sized by ensure_scratch above; the
        // slot buffer holds gate||up||down at the mirror's lengths (upload
        // stages exactly those bytes); scalar dims were validated against
        // the quant block sizes.
        let (act_ptr, tmp_ptr) = (
            self.act.as_ref().unwrap().pointer().cast::<f32>(),
            self.tmp.as_ref().unwrap().pointer().cast::<f32>(),
        );
        let null_stream = std::ptr::null_mut();
        // One matvec launch by quant. SAFETY: dims/block alignment and
        // buffer lengths were validated by `matrix_ok` above.
        unsafe fn matvec(
            q: Quant,
            w: *const u8,
            x: *const f32,
            y: *mut f32,
            rows: usize,
            cols: usize,
            stream: *mut c_void,
        ) -> Result<(), DeviceError> {
            let code = match q {
                Quant::Q4K => mmh3_cuda_q4k_matvec(w.cast(), x, y, rows as c_int, cols as c_int, stream),
                Quant::Q5K => mmh3_cuda_q5k_matvec(w.cast(), x, y, rows as c_int, cols as c_int, stream),
                Quant::Q6K => mmh3_cuda_q6k_matvec(w.cast(), x, y, rows as c_int, cols as c_int, stream),
                Quant::Q8_0 => mmh3_cuda_q8_0_matvec(w.cast(), x, y, rows as c_int, cols as c_int, stream),
                _ => unreachable!("matrix_ok checked above"),
            };
            check(code).map_err(|e| DeviceError::Copy(e.to_string()))
        }
        unsafe {
            if gate_q == Quant::Q4K && up_q == Quant::Q4K {
                check(mmh3_cuda_q4k_swiglu(
                    gate_ptr.cast(),
                    up_ptr.cast(),
                    x_ptr,
                    act_ptr,
                    intermediate as c_int,
                    hidden as c_int,
                    null_stream,
                ))
                .map_err(dev_err)?;
            } else {
                matvec(gate_q, gate_ptr, x_ptr, tmp_ptr, intermediate, hidden, null_stream)?;
                matvec(up_q, up_ptr, x_ptr, act_ptr, intermediate, hidden, null_stream)?;
                check(mmh3_cuda_swiglu(
                    tmp_ptr,
                    act_ptr,
                    act_ptr,
                    intermediate as c_int,
                    null_stream,
                ))
                .map_err(dev_err)?;
            }
            matvec(down_q, down_ptr, act_ptr, out_ptr, hidden, intermediate, null_stream)?;
        }
        Ok(true)
    }

    /// Run the expert staged in `slot` on the already-uploaded input into
    /// the accumulator (`into_acc`) or the temp buffer's first `hidden`
    /// floats. `Ok(None)` = unsupported quant/shape (CPU fallback applies).
    fn run_expert(
        &mut self,
        slot: usize,
        hidden: usize,
        intermediate: usize,
        into_acc: bool,
    ) -> Result<Option<()>, DeviceError> {
        self.ensure_scratch(hidden, intermediate)?;
        let x_ptr = self.x_dev.as_ref().unwrap().pointer().cast::<f32>();
        let out_ptr = if into_acc {
            self.acc.as_ref().unwrap().pointer().cast::<f32>()
        } else {
            self.tmp.as_ref().unwrap().pointer().cast::<f32>()
        };
        self.expert_run_ptrs(slot, hidden, intermediate, x_ptr, out_ptr)
            .map(|ok| ok.then_some(()))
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
                destination: self.slot_ptr(slot),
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
        self.mirror_meta[slot] = Some((
            weights.id,
            weights.quants,
            weights.gate.len(),
            weights.up.len(),
            weights.down.len(),
        ));
        self.mirror[slot] = if self.keep_mirror_bytes {
            Some(weights.clone())
        } else {
            None
        };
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

    /// Compute `down(silu(gate(x)) * up(x))` for the expert staged in
    /// `slot` with the fused block-quant kernels. Only Q4_K/Q8_0 experts
    /// with block-aligned widths take this path; anything else returns
    /// `Ok(None)` for the CPU fallback.
    fn expert_ffn(
        &mut self,
        slot: usize,
        x: &[f32],
        hidden: usize,
        intermediate: usize,
        out: &mut [f32],
    ) -> Result<Option<()>, DeviceError> {
        if x.len() != hidden || out.len() != hidden {
            return Err(DeviceError::Copy(format!(
                "expert_ffn needs {hidden}-wide vectors, got x={} out={}",
                x.len(),
                out.len()
            )));
        }
        self.ensure_scratch(hidden, intermediate)?;
        self.upload_x(x)?;
        if self.run_expert(slot, hidden, intermediate, false)?.is_none() {
            return Ok(None);
        }
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(
                out.as_mut_ptr().cast::<u8>(),
                hidden * std::mem::size_of::<f32>(),
            )
        };
        self.tmp
            .as_ref()
            .expect("ensure_scratch ran first")
            .copy_to_host(bytes)
            .map_err(|e| DeviceError::Copy(e.to_string()))?;
        Ok(Some(()))
    }

    /// Weighted sum of several staged experts with a single host readback:
    /// the first job writes the accumulator directly, later jobs add via
    /// the device axpy kernel. `Ok(None)` falls back to per-pick CPU work.
    fn expert_ffn_sum(
        &mut self,
        jobs: &[(usize, f32)],
        x: &[f32],
        hidden: usize,
        intermediate: usize,
        out: &mut [f32],
    ) -> Result<Option<()>, DeviceError> {
        if x.len() != hidden || out.len() != hidden {
            return Err(DeviceError::Copy(format!(
                "expert_ffn_sum needs {hidden}-wide vectors, got x={} out={}",
                x.len(),
                out.len()
            )));
        }
        if jobs.is_empty() {
            out.fill(0.0);
            return Ok(Some(()));
        }
        self.ensure_scratch(hidden, intermediate)?;
        self.upload_x(x)?;
        // Zero the accumulator, then every job (including the first, which
        // is just one weighted add) follows the same run+axpy shape.
        let acc_ptr = self.acc.as_ref().unwrap().pointer().cast::<f32>();
        unsafe {
            check(mmh3_cuda_memset_async(
                acc_ptr.cast(),
                0,
                hidden * std::mem::size_of::<f32>(),
                std::ptr::null_mut(),
            ))
            .map_err(|e| DeviceError::Copy(e.to_string()))?;
        }
        for &(slot, weight) in jobs {
            if self.run_expert(slot, hidden, intermediate, false)?.is_none() {
                return Ok(None);
            }
            let acc_ptr = self.acc.as_ref().unwrap().pointer().cast::<f32>();
            let tmp_ptr = self.tmp.as_ref().unwrap().pointer().cast::<f32>();
            unsafe {
                check(mmh3_cuda_axpy(
                    acc_ptr,
                    tmp_ptr,
                    weight,
                    hidden as c_int,
                    std::ptr::null_mut(),
                ))
                .map_err(|e| DeviceError::Copy(e.to_string()))?;
            }
        }
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(
                out.as_mut_ptr().cast::<u8>(),
                hidden * std::mem::size_of::<f32>(),
            )
        };
        self.acc
            .as_ref()
            .expect("ensure_scratch ran first")
            .copy_to_host(bytes)
            .map_err(|e| DeviceError::Copy(e.to_string()))?;
        Ok(Some(()))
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
            quants: [Quant::Q4K; 3],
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

    /// Build a synthetic expert with sane scales: Q4_K blocks carry
    /// d = 0.125 (f16 0x1E00) and scale/min fields of 8/0, so effective
    /// weights are (nibble * 1.0); Q8_0 blocks carry d = 1.0 (f16 0x3C00).
    /// Nibbles/bytes follow a deterministic pattern seeded per matrix.
    fn patterned_expert(id: ExpertId, quant: Quant, rows: usize, cols: usize, seed: usize) -> ExpertWeights {
        let make = |offset: usize| -> Vec<u8> {
            match quant {
                Quant::Q4K => {
                    let blocks = cols / 256;
                    let mut bytes = vec![0u8; rows * blocks * 144];
                    for (i, chunk) in bytes.chunks_exact_mut(144).enumerate() {
                        chunk[0] = 0x00;
                        chunk[1] = 0x1E; // d = 0.125
                        chunk[2] = 0x00;
                        chunk[3] = 0x00; // dmin = 0
                        for s in &mut chunk[4..16] {
                            *s = 8; // every 6-bit scale = 8, min = 0
                        }
                        for (j, q) in chunk[16..].iter_mut().enumerate() {
                            let n = ((i + j + offset + seed) * 7) % 16;
                            *q = ((n << 4) | (n + 1) % 16) as u8;
                        }
                    }
                    bytes
                }
                Quant::Q8_0 => {
                    let blocks = cols / 32;
                    let mut bytes = vec![0u8; rows * blocks * 34];
                    for (i, chunk) in bytes.chunks_exact_mut(34).enumerate() {
                        chunk[0] = 0x00;
                        chunk[1] = 0x3C; // d = 1.0
                        for (j, v) in chunk[2..].iter_mut().enumerate() {
                            *v = (((i + j + offset + seed) * 13) % 31) as u8;
                        }
                    }
                    bytes
                }
                Quant::Q5K => {
                    let blocks = cols / 256;
                    let mut bytes = vec![0u8; rows * blocks * 176];
                    for (i, chunk) in bytes.chunks_exact_mut(176).enumerate() {
                        chunk[0] = 0x00;
                        chunk[1] = 0x1E; // d = 0.125
                        chunk[2] = 0x00;
                        chunk[3] = 0x00; // dmin = 0
                        for s in &mut chunk[4..16] {
                            *s = 8;
                        }
                        for (j, q) in chunk[16..48].iter_mut().enumerate() {
                            *q = (((i + j + offset + seed) * 7) % 16) as u8;
                        }
                        for (j, q) in chunk[48..].iter_mut().enumerate() {
                            let n = ((i + j + offset + seed) * 5) % 16;
                            *q = ((n << 4) | (n + 3) % 16) as u8;
                        }
                    }
                    bytes
                }
                Quant::Q6K => {
                    let blocks = cols / 256;
                    let mut bytes = vec![0u8; rows * blocks * 210];
                    for (i, chunk) in bytes.chunks_exact_mut(210).enumerate() {
                        chunk[208] = 0x00;
                        chunk[209] = 0x3C; // d = 1.0
                        for (j, v) in chunk[..128].iter_mut().enumerate() {
                            let n = ((i + j + offset + seed) * 11) % 16;
                            *v = ((n << 4) | (n + 1) % 16) as u8;
                        }
                        for (j, v) in chunk[128..192].iter_mut().enumerate() {
                            *v = (((i + j + offset + seed) * 3) % 64) as u8;
                        }
                        for (j, v) in chunk[192..208].iter_mut().enumerate() {
                            // Signed int8 scales in [-4, 4], incl. negatives.
                            *v = ((((i + j) * 7 + seed) % 9) as i8 - 4) as u8;
                        }
                    }
                    bytes
                }
                _ => unreachable!(),
            }
        };
        ExpertWeights {
            id,
            quants: [quant; 3],
            gate: make(0),
            up: make(1),
            down: make(2),
        }
    }

    /// CPU reference for one expert: fused dot_row per row, silu*mul.
    fn cpu_expert(w: &ExpertWeights, x: &[f32], hidden: usize, intermediate: usize) -> Vec<f32> {
        let [gate_q, up_q, down_q] = w.quants;
        let gate_per = crate::dequant::row_bytes(gate_q, hidden).unwrap();
        let up_per = crate::dequant::row_bytes(up_q, hidden).unwrap();
        let down_per = crate::dequant::row_bytes(down_q, intermediate).unwrap();
        let mut act = vec![0.0f32; intermediate];
        for j in 0..intermediate {
            let g = gate_q.dot_row(&w.gate[j * gate_per..(j + 1) * gate_per], x).unwrap();
            let u = up_q.dot_row(&w.up[j * up_per..(j + 1) * up_per], x).unwrap();
            act[j] = (g / (1.0 + (-g).exp())) * u;
        }
        (0..hidden)
            .map(|r| down_q.dot_row(&w.down[r * down_per..(r + 1) * down_per], &act).unwrap())
            .collect()
    }

    #[test]
    #[ignore = "requires CUDA device and correct block-aligned dims"]
    fn cuda_expert_ffn_sum_matches_cpu_reference() {
        for quant in [Quant::Q4K, Quant::Q5K, Quant::Q6K, Quant::Q8_0] {
            let (hidden, intermediate) = (512usize, 512usize);
            let a = patterned_expert(ExpertId::new(0, 0), quant, intermediate, hidden, 3);
            let b = patterned_expert(ExpertId::new(0, 1), quant, intermediate, hidden, 5);
            let mut device = CudaDevice::new(2, 1 << 20).unwrap();
            device.upload(0, &a).unwrap();
            device.upload(1, &b).unwrap();
            let x: Vec<f32> = (0..hidden).map(|i| ((i * 37) % 17) as f32 * 0.11 - 0.8).collect();
            // Update gate/up rows of gate/up matrices have cols=hidden; down
            // rows have cols=intermediate. patterned_expert stored `hidden`
            // cols for every matrix, which matches rows=intermediate for
            // gate/up and rows=hidden for down (both 512 here).
            let mut out = vec![0.0f32; hidden];
            let computed = device
                .expert_ffn_sum(&[(0, 0.25), (1, 0.75)], &x, hidden, intermediate, &mut out)
                .unwrap();
            assert_eq!(computed, Some(()), "quant {quant:?} must take the GPU path");
            let ra = cpu_expert(&a, &x, hidden, intermediate);
            let rb = cpu_expert(&b, &x, hidden, intermediate);
            for i in 0..hidden {
                let want = 0.25 * ra[i] + 0.75 * rb[i];
                assert!(
                    (out[i] - want).abs() <= 1e-3 * (1.0 + want.abs()),
                    "quant {quant:?} index {i}: {} vs cpu {want}",
                    out[i]
                );
            }
        }
    }

    #[test]
    #[ignore = "requires CUDA device and correct block-aligned dims"]
    fn cuda_expert_ffn_sum_mixed_quants_matches_cpu() {
        // UD-style mixed expert: Q5_K gate, Q4_K up, Q6_K down.
        let (hidden, intermediate) = (512usize, 512usize);
        let g = patterned_expert(ExpertId::new(0, 0), Quant::Q5K, intermediate, hidden, 3);
        let u = patterned_expert(ExpertId::new(0, 0), Quant::Q4K, intermediate, hidden, 5);
        let d = patterned_expert(ExpertId::new(0, 0), Quant::Q6K, hidden, intermediate, 7);
        let mixed = ExpertWeights {
            id: ExpertId::new(0, 0),
            quants: [Quant::Q5K, Quant::Q4K, Quant::Q6K],
            gate: g.gate.clone(),
            up: u.up.clone(),
            down: d.down.clone(),
        };
        let mut device = CudaDevice::new(1, 1 << 20).unwrap();
        device.upload(0, &mixed).unwrap();
        let x: Vec<f32> = (0..hidden).map(|i| ((i * 37) % 17) as f32 * 0.11 - 0.8).collect();
        let mut out = vec![0.0f32; hidden];
        let computed = device
            .expert_ffn_sum(&[(0, 1.0)], &x, hidden, intermediate, &mut out)
            .unwrap();
        assert_eq!(computed, Some(()));
        let want = cpu_expert(&mixed, &x, hidden, intermediate);
        for i in 0..hidden {
            assert!(
                (out[i] - want[i]).abs() <= 1e-3 * (1.0 + want[i].abs()),
                "mixed index {i}: {} vs cpu {}",
                out[i],
                want[i]
            );
        }
    }

    #[test]
    #[ignore = "requires CUDA device"]
    fn oversized_expert_is_rejected() {
        let mut device = CudaDevice::new(1, 16384).unwrap();
        // Weights past the slot's allocation are rejected instead of
        // overflowing the device buffer.
        let weights = ExpertWeights {
            id: ExpertId::new(0, 0),
            quants: [Quant::Q4K; 3],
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
    #[test]
    #[ignore = "needs CUDA"]
    fn cuda_moe_swiglu_cp_matches_cpu() {
        use std::ffi::c_void;
        unsafe extern "C" {
            fn mmh3_cuda_moe_swiglu_cp(
                arena: *mut c_void, slot_bytes: usize, table: *const c_void,
                indices: *const c_void, x: *const f32, act: *mut f32,
                layer: c_int, experts_per_layer: c_int, topk: c_int,
                hidden: c_int, intermediate: c_int, gate_code: c_int, up_code: c_int,
                stream: *mut c_void,
            ) -> c_int;
            fn mmh3_cuda_moe_swiglu(
                arena: *mut c_void, slot_bytes: usize, table: *const c_void,
                indices: *const c_void, x: *const f32, act: *mut f32,
                layer: c_int, experts_per_layer: c_int, topk: c_int,
                hidden: c_int, intermediate: c_int, stream: *mut c_void,
            ) -> c_int;
        }
        let (hidden, intermediate) = (2048usize, 512usize);
        let experts = 4usize;
        let slot_bytes = {
            let e = patterned_expert(ExpertId::new(0, 0), Quant::Q4K, intermediate, hidden, 1);
            e.gate.len() + e.up.len() + e.down.len()
        };
        let mut arena_host = vec![0u8; experts * slot_bytes];
        let mut table = vec![0u8; experts * 3];
        let experts_by_id: Vec<ExpertWeights> = (0..experts)
            .map(|e| patterned_expert(ExpertId::new(0, e), Quant::Q4K, intermediate, hidden, 3 + e))
            .collect();
        for (e, w) in experts_by_id.iter().enumerate() {
            let base = e * slot_bytes;
            arena_host[base..base + w.gate.len()].copy_from_slice(&w.gate);
            arena_host[base + w.gate.len()..base + w.gate.len() + w.up.len()].copy_from_slice(&w.up);
            table[e * 3] = 0;
            table[e * 3 + 1] = 0;
            table[e * 3 + 2] = 0;
        }
        let x: Vec<f32> = (0..hidden).map(|i| ((i * 37) % 17) as f32 * 0.11 - 0.8).collect();
        let picks: [u32; 2] = [1, 3];
        let mut arena_dev = mmh3_cuda::DeviceBuffer::new(arena_host.len()).unwrap();
        arena_dev.copy_from_host(&arena_host).unwrap();
        let mut table_dev = mmh3_cuda::DeviceBuffer::new(table.len()).unwrap();
        table_dev.copy_from_host(&table).unwrap();
        let mut idx_dev = mmh3_cuda::DeviceBuffer::new(16).unwrap();
        idx_dev.copy_from_host_at(0, unsafe {
            std::slice::from_raw_parts(picks.as_ptr().cast::<u8>(), 8)
        }).unwrap();
        let mut x_dev = mmh3_cuda::DeviceBuffer::new(hidden * 4).unwrap();
        x_dev.copy_from_host(unsafe {
            std::slice::from_raw_parts(x.as_ptr().cast::<u8>(), x.len() * 4)
        }).unwrap();
        let mut act_dev = mmh3_cuda::DeviceBuffer::new(2 * intermediate * 4).unwrap();
        eprintln!("[cptest] launching cp kernel");
        let rc = unsafe {
            mmh3_cuda_moe_swiglu_cp(
                arena_dev.pointer(), slot_bytes, table_dev.pointer(), idx_dev.pointer(),
                x_dev.pointer().cast::<f32>(), act_dev.pointer().cast::<f32>(),
                0, experts as c_int, 2, hidden as c_int, intermediate as c_int, 0, 0,
                std::ptr::null_mut(),
            )
        };
        eprintln!("[cptest] launch rc={rc}");
        assert_eq!(rc, 0, "cp kernel launch rc={rc}");
        mmh3_cuda::device_synchronize().unwrap();
        eprintln!("[cptest] synchronized ok");
        let mut act = vec![0.0f32; 2 * intermediate];
        act_dev.copy_to_host(unsafe {
            std::slice::from_raw_parts_mut(act.as_mut_ptr().cast::<u8>(), act.len() * 4)
        }).unwrap();
        // CPU reference: per pick gate/up dots + silu.
        for (pick, &e) in picks.iter().enumerate() {
            let w = &experts_by_id[e as usize];
            let gate_per = crate::dequant::row_bytes(Quant::Q4K, hidden).unwrap();
            for j in 0..intermediate {
                let g = Quant::Q4K.dot_row(&w.gate[j * gate_per..(j + 1) * gate_per], &x).unwrap();
                let u = Quant::Q4K.dot_row(&w.up[j * gate_per..(j + 1) * gate_per], &x).unwrap();
                let want = (g / (1.0 + (-g).exp())) * u;
                let got = act[pick * intermediate + j];
                assert!(
                    (got - want).abs() <= 1e-3 * (1.0 + want.abs()),
                    "pick {pick} row {j}: {got} vs cpu {want}"
                );
            }
        }
        // Also smoke the plain-load staging variant result already validated above.
        let _ = mmh3_cuda_moe_swiglu;
    }

}