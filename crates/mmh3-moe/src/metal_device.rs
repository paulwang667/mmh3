//! Metal zero-copy device implementation for MoE expert-weight streaming.
//!
//! On Apple Silicon the GPU reads host memory directly through page-aligned
//! [`Region`]s, so an expert's quantized weights need no copy to the device:
//! the loader writes them into a region and a Metal buffer is wrapped over
//! that region where they lie.
//!
//! ## Ownership model
//!
//! Every slot owns exactly one region, mirroring [`CpuDevice`]'s per-slot
//! buffers. A region is *moved out* of the slot while the loader writes it,
//! because [`Region::bytes_mut`] only writes when the caller is the region's
//! only holder (`Arc::get_mut`): a clone left behind by the device would make
//! every write fail. The loader's answer carries the region back, and
//! `synchronize` puts it in place for the next load or for a GPU buffer to
//! wrap. Once a buffer is wrapped over a region, Metal holds its own reference
//! and releases it when the last command reading it completes, so a later
//! write that races the GPU fails loudly instead of corrupting data.
//!
//! ## Async I/O–compute overlap
//!
//! `upload` serializes the expert and queues a request on a background loader
//! thread, then returns immediately; `synchronize` blocks until that load
//! finishes. While the GPU reads one layer's experts from their regions, the
//! loader can fill the next layer's. Re-uploading a slot whose region is still
//! in flight waits for the previous load first, so a slot is never overwritten
//! underneath an unfinished request.
//!
//! `ready` is honest: it reports true only for generations whose load has
//! actually completed and been acknowledged. `predict_prefetch` records
//! predictions without touching slot state — without a file reader on the
//! device there is nothing to prefetch yet, and claiming a generation that was
//! never loaded would make `ready` lie.

use crate::dequant::Quant;
use crate::device::{Device, DeviceError};
use crate::expert::{ExpertId, ExpertSlot, ExpertWeights};
use mmh3_metal::Buffer;
use mmh3_metal::ops::Array;
use mmh3_metal::{Device as MetalDeviceBase, Region, PAGE};
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::thread::JoinHandle;

// ---------------------------------------------------------------------------
// Loader protocol
// ---------------------------------------------------------------------------

/// A request to the background loader thread: write `data` into `region`.
///
/// The request owns the region for its whole life in the channel, so the
/// loader is the region's only holder and `Region::bytes_mut` can write it.
/// The answer carries the region back.
struct LoaderRequest {
    slot: usize,
    generation: u64,
    /// The region to write expert bytes into.
    region: Arc<Region>,
    /// Serialized expert bytes (gate ‖ up ‖ down). Page-alignment of each
    /// matrix inside the region comes with the GPU kernel path; staging only
    /// needs the bytes to lie in one contiguous, page-aligned area.
    data: Vec<u8>,
}

/// A response from the background loader thread, carrying the region back.
struct LoaderAnswer {
    slot: usize,
    generation: u64,
    region: Arc<Region>,
    error: Option<String>,
}

/// Background loader thread for Metal expert streaming.
///
/// Writes expert bytes into page-aligned regions. The GPU reads these regions
/// directly through zero-copy buffers (`Device::wrap`).
struct Loader {
    /// `None` after shutdown: the channel's send half is dropped, the loader
    /// thread drains what is queued and exits.
    requests: Option<Sender<LoaderRequest>>,
    answers: Receiver<LoaderAnswer>,
    thread: Option<JoinHandle<()>>,
}

impl Loader {
    fn start() -> Self {
        let (requests, received) = channel::<LoaderRequest>();
        let (answer_tx, answer_rx) = channel();
        let thread = std::thread::Builder::new()
            .name("moe-metal-loader".to_owned())
            .spawn(move || {
                for request in received {
                    let LoaderRequest {
                        slot,
                        generation,
                        region,
                        data,
                    } = request;
                    // The region moves into the write and comes back out of
                    // it; it is never cloned, so `bytes_mut` sees a sole
                    // holder and the write succeeds.
                    let (region, error) = write_to_region(region, &data);
                    let answer = LoaderAnswer {
                        slot,
                        generation,
                        region,
                        error,
                    };
                    if answer_tx.send(answer).is_err() {
                        break;
                    }
                }
            })
            .expect("spawn metal expert loader thread");
        Self {
            requests: Some(requests),
            answers: answer_rx,
            thread: Some(thread),
        }
    }

    /// Queue a request, returning it to the caller if the loader is gone.
    ///
    /// `SendError`'s payload is public, so a failed send hands the whole
    /// request — region included — back for the caller to restore.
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

/// Writes one expert into its region and hands the region back.
///
/// Takes the region by value: the upload moved it out of the slot, so the
/// loader thread holds the only reference and `Region::bytes_mut` (which
/// requires a sole holder) can write it. Cloning the Arc anywhere in this
/// path would make every write fail with `None`.
fn write_to_region(mut region: Arc<Region>, data: &[u8]) -> (Arc<Region>, Option<String>) {
    match Region::bytes_mut(&mut region) {
        Some(bytes) => {
            if data.len() > bytes.len() {
                // Bind the message first: evaluating `bytes.len()` inside the
                // returned tuple would borrow `region` after it was moved.
                let message = format!(
                    "expert needs {} bytes, region holds {}",
                    data.len(),
                    bytes.len()
                );
                (region, Some(message))
            } else {
                bytes[..data.len()].copy_from_slice(data);
                (region, None)
            }
        }
        None => (region, Some("region is still in use by the GPU".to_owned())),
    }
}

/// Maps a loader result onto a device error.
fn to_device_error(result: &Result<(), String>) -> Result<(), DeviceError> {
    match result {
        Ok(()) => Ok(()),
        Err(message) => Err(DeviceError::Copy(message.clone())),
    }
}

// ---------------------------------------------------------------------------
// Metal device
// ---------------------------------------------------------------------------

/// Metal device that stages experts into page-aligned regions the GPU reads
/// zero-copy.
pub struct MetalDevice {
    /// The underlying Metal device, kept for wrapping regions into buffers.
    #[allow(dead_code)]
    metal: MetalDeviceBase,
    slots: Vec<ExpertSlot>,
    /// One region per slot. `None` while the slot's region is owned by the
    /// loader thread, which writes the expert and answers with it.
    regions: Mutex<Vec<Option<Arc<Region>>>>,
    /// Generations whose load has completed, with their outcome. Answers are
    /// consumed in loader order, so a `synchronize` for an earlier slot
    /// buffers later answers; this map also makes a repeated `synchronize`
    /// for the same generation return its recorded outcome instead of waiting
    /// for an answer that has already been consumed.
    resolved: Mutex<HashMap<(usize, u64), Result<(), String>>>,
    /// Background loader thread.
    loader: Loader,
    /// Answers buffered from `synchronize` calls that didn't match the
    /// requested slot/generation. Drained on the next matching synchronize.
    answer_buffer: Mutex<VecDeque<LoaderAnswer>>,
    /// Experts recorded by `predict_prefetch`, for inspection and future use.
    predicted: Vec<ExpertId>,
    /// Host-side mirror of each slot's staged weights. The regions hold the
    /// bytes for the GPU; the mirror lets the CPU reference decoder compute
    /// from the same expert without reading the checkpoint again. Set when an
    /// upload is queued, so it always matches what was asked to be staged.
    mirror: Vec<Option<ExpertWeights>>,
    /// Quantized gate/up/down GPU buffers per slot for `expert_ffn`, keyed by
    /// (expert, slot generation). Invalidated when the slot's contents change. The fused Q4_K kernel dequantizes on the fly, so the
    /// buffers hold the checkpoint bytes as staged.
    ffn_cache: Vec<Option<(ExpertId, u64, Buffer, Buffer, Buffer)>>,
}

impl MetalDevice {
    /// Create a Metal device with `slots` expert slots, each `slot_bytes` in
    /// size (rounded up to a whole number of pages, as regions require).
    pub fn new(slots: usize, slot_bytes: usize) -> Result<Self, String> {
        let metal = MetalDeviceBase::new().map_err(|e| e.to_string())?;
        let slot_bytes_aligned = slot_bytes.div_ceil(PAGE) * PAGE;
        let slots_vec = (0..slots)
            .map(|i| ExpertSlot::new(i, 0..slot_bytes_aligned))
            .collect();
        let mut regions = Vec::with_capacity(slots);
        for _ in 0..slots {
            regions.push(Some(
                Region::new(slot_bytes_aligned).map_err(|e| e.to_string())?,
            ));
        }
        Ok(Self {
            metal,
            slots: slots_vec,
            regions: Mutex::new(regions),
            resolved: Mutex::new(HashMap::new()),
            loader: Loader::start(),
            answer_buffer: Mutex::new(VecDeque::new()),
            predicted: Vec::new(),
            mirror: vec![None; slots],
            ffn_cache: (0..slots).map(|_| None).collect(),
        })
    }

    /// The slot's region, for wrapping into a Metal buffer with
    /// [`MetalDeviceBase::wrap`]. `None` while the loader owns the region or
    /// the slot does not exist. The returned reference keeps the region alive
    /// even if the device moves on, and while a wrapped buffer holds it,
    /// `Region::unused` stays false so the loader cannot write underneath the
    /// GPU.
    pub fn region(&self, slot: usize) -> Option<Arc<Region>> {
        self.regions.lock().unwrap().get(slot).cloned().flatten()
    }

    /// Clone of the underlying Metal device handle (for callers that must
    /// upload activations onto this device's context).
    pub fn device_clone(&self) -> mmh3_metal::Device {
        self.metal.clone()
    }

    /// Fused SwiGLU FFN output for `slot` as a device array (no readback).
    /// `Ok(None)` when the slot holds no staged Q4_K expert.
    pub(crate) fn expert_array(
        &mut self,
        slot: usize,
        xa: &Array,
        hidden: usize,
        intermediate: usize,
    ) -> Result<Option<Array>, DeviceError> {
        let to_dev = |error: mmh3_metal::Error| DeviceError::Copy(error.to_string());
        let Some(id) = self.mirror.get(slot).and_then(|m| m.as_ref()).map(|w| w.id) else {
            return Ok(None);
        };
        if self.mirror[slot].as_ref().is_some_and(|w| w.quants != [Quant::Q4K; 3]) {
            return Ok(None);
        }
        // The mirror is visible as soon as the upload is queued; make sure the
        // region load it mirrors has finished before building GPU buffers.
        let generation = self.slots[slot].generation;
        if generation > 0 {
            self.synchronize(slot, generation)?;
        }
        let cached = matches!(&self.ffn_cache[slot], Some((cid, cgen, ..)) if *cid == id && *cgen == generation);
        if !cached {
            let built = self.build_ffn_buffers(slot, id, generation, &to_dev)?;
            self.ffn_cache[slot] = Some(built);
        }
        let (gate_b, up_b, down_b) = match &self.ffn_cache[slot] {
            Some((_, _, g, u, d)) => (g, u, d),
            None => return Ok(None),
        };
        let act = xa.swiglu_q4k(gate_b, up_b, intermediate, hidden).map_err(to_dev)?;
        let y = act.linear_q4k(down_b, hidden, intermediate).map_err(to_dev)?;
        Ok(Some(y))
    }

    /// Build the gate/up/down GPU buffers for the expert staged in `slot`.
    ///
    /// First choice is a zero-copy wrap of the slot's page-aligned region
    /// (the loader already wrote the checkpoint bytes there): no allocation
    /// and no copy on the cold path. Falls back to copying the mirror bytes
    /// into fresh buffers when the matrices are not page-aligned in the
    /// region (small test fixtures) or wrapping fails.
    fn build_ffn_buffers(
        &self,
        slot: usize,
        id: ExpertId,
        generation: u64,
        to_dev: &dyn Fn(mmh3_metal::Error) -> DeviceError,
    ) -> Result<(ExpertId, u64, Buffer, Buffer, Buffer), DeviceError> {
        let w = self.mirror[slot].as_ref().expect("mirror checked by caller");
        let aligned = w.gate.len() % PAGE == 0 && w.up.len() % PAGE == 0;
        if aligned {
            if let Some(region) = self.region(slot) {
                let gate_b = self.metal.wrap(&region, 0, w.gate.len());
                let up_b = self.metal.wrap(&region, w.gate.len(), w.up.len());
                let down_b = self.metal.wrap(&region, w.gate.len() + w.up.len(), w.down.len());
                if let (Ok(gate_b), Ok(up_b), Ok(down_b)) = (gate_b, up_b, down_b) {
                    return Ok((id, generation, gate_b, up_b, down_b));
                }
            }
        }
        let gate_b = self.metal.buffer_from_bytes(&w.gate).map_err(to_dev)?;
        let up_b = self.metal.buffer_from_bytes(&w.up).map_err(to_dev)?;
        let down_b = self.metal.buffer_from_bytes(&w.down).map_err(to_dev)?;
        Ok((id, generation, gate_b, up_b, down_b))
    }


    /// Record a set of experts predicted to be needed soon.
    ///
    /// This is a stub for future file-based prefetching: until the device
    /// holds a file reader there is nothing to prefetch, so predictions are
    /// recorded only and never touch slot state.
    pub fn predict_prefetch(&mut self, experts: &[ExpertId]) -> Result<(), DeviceError> {
        self.predicted.extend(experts.iter().copied());
        Ok(())
    }
}

impl Device for MetalDevice {
    fn slots(&self) -> usize {
        self.slots.len()
    }

    fn slot(&self, index: usize) -> &ExpertSlot {
        &self.slots[index]
    }

    /// Serialize `weights` and queue them for the loader, returning the
    /// generation the load will complete under. Does not block, except when
    /// the slot's previous load is still in flight: reusing a slot means its
    /// old content is no longer needed, but the write must not race that
    /// load, so the previous generation is synchronized first.
    fn upload(&mut self, slot: usize, weights: &ExpertWeights) -> Result<u64, DeviceError> {
        let Some(slot_bytes) = self.slots.get(slot).map(|slot| slot.bytes.end) else {
            return Err(DeviceError::Copy(format!("no slot {slot}")));
        };

        // If the slot's region is still with the loader, wait for that load
        // to finish and hand the region back before reusing the slot.
        let waiting = {
            let regions = self.regions.lock().unwrap();
            regions.get(slot).is_some_and(|region| region.is_none())
        };
        if waiting {
            let generation = self.slots[slot].generation;
            if generation > 0 {
                self.synchronize(slot, generation)?;
            }
        }

        // Release any wrapped buffers over this slot's region before the
        // loader writes it: the loader needs sole ownership of the region
        // Arc, and the previous expert's kernels have completed
        // (expert_ffn synchronizes on readback), so dropping the cache
        // entries frees the region. Must happen before the request is
        // queued, or the loader races this drop and fails the write.
        self.ffn_cache[slot] = None;
        let region = self
            .regions
            .lock()
            .unwrap()
            .get_mut(slot)
            .and_then(|region| region.take())
            .ok_or_else(|| {
                DeviceError::Copy(format!("slot {slot} has no region free for upload"))
            })?;

        let mut data = Vec::with_capacity(weights.bytes());
        data.extend_from_slice(&weights.gate);
        data.extend_from_slice(&weights.up);
        data.extend_from_slice(&weights.down);
        if data.len() > slot_bytes {
            self.regions.lock().unwrap()[slot] = Some(region);
            return Err(DeviceError::OutOfMemory);
        }

        // The load will complete under `generation + 1`. The slot's
        // bookkeeping is only updated once the request is queued, so a failed
        // send leaves the slot exactly as it was.
        let generation = self.slots[slot].generation + 1;
        if let Err(request) = self.loader.send(LoaderRequest {
            slot,
            generation,
            region,
            data,
        }) {
            self.regions.lock().unwrap()[request.slot] = Some(request.region);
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

    /// Compute `down(silu(gate(x)) * up(x))` for the expert staged in `slot`
    /// with the fused Q4_K kernel: gate/up/down stay quantized on the GPU and
    /// dequantize in-shader. Only Q4_K experts with block-aligned widths take
    /// this path; anything else returns `Ok(None)` for the CPU fallback.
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
        if hidden % 256 != 0 || intermediate % 256 != 0 {
            return Ok(None);
        }
        let to_dev = |error: mmh3_metal::Error| DeviceError::Copy(error.to_string());
        let xa = Array::from_f32(&self.metal, 1, hidden, x).map_err(to_dev)?;
        let Some(y) = self.expert_array(slot, &xa, hidden, intermediate)? else {
            return Ok(None);
        };
        let vals = y.to_f32().map_err(to_dev)?;
        if vals.len() != hidden {
            return Err(DeviceError::Copy(format!(
                "expert_ffn produced {} values, expected {hidden}",
                vals.len()
            )));
        }
        out.copy_from_slice(&vals);
        Ok(Some(()))
    }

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
        if hidden % 256 != 0 || intermediate % 256 != 0 {
            return Ok(None);
        }
        if jobs.is_empty() {
            out.fill(0.0);
            return Ok(Some(()));
        }
        let to_dev = |error: mmh3_metal::Error| DeviceError::Copy(error.to_string());
        let xa = Array::from_f32(&self.metal, 1, hidden, x).map_err(to_dev)?;
        let mut acc = Array::zeros(&self.metal, 1, hidden).map_err(to_dev)?;
        for &(slot, weight) in jobs {
            let Some(y) = self.expert_array(slot, &xa, hidden, intermediate)? else {
                return Ok(None);
            };
            // Scalar multiply on device instead of uploading a constant
            // scale row per job.
            let scaled = y.unary(0, weight).map_err(to_dev)?;
            acc = acc.add(&scaled).map_err(to_dev)?;
        }
        let vals = acc.to_f32().map_err(to_dev)?;
        if vals.len() != hidden {
            return Err(DeviceError::Copy(format!(
                "expert_ffn_sum produced {} values, expected {hidden}",
                vals.len()
            )));
        }
        out.copy_from_slice(&vals);
        Ok(Some(()))
    }

    /// Block until the loader has written `(slot, generation)`, then hand the
    /// region back to the slot.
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
                // The upload that queued this answer moved the region out of
                // the slot; put it back for the next load or a GPU buffer.
                self.regions.lock().unwrap()[slot] = Some(answer.region);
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

impl MetalDevice {
    /// Take a matching answer out of the buffer, if one is there, handing its
    /// region back to the slot (as the blocking path in `synchronize` does).
    /// Dropping it here would strand the slot without a region forever.
    fn drain_matching(&self, slot: usize, generation: u64) -> Option<Result<(), String>> {
        let mut buffer = self.answer_buffer.lock().unwrap();
        if let Some(position) = buffer
            .iter()
            .position(|answer| answer.slot == slot && answer.generation == generation)
        {
            let answer = buffer.remove(position).expect("position found");
            let result = match answer.error {
                Some(error) => Err(error),
                None => Ok(()),
            };
            let mut regions = self.regions.lock().unwrap();
            if regions.get(slot).is_some_and(|region| region.is_none()) {
                regions[slot] = Some(answer.region);
            }
            return Some(result);
        }
        None
    }
}

impl Drop for MetalDevice {
    fn drop(&mut self) {
        self.loader.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dequant::Quant;
    use crate::expert::Matrix as ExpertMatrix;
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
    fn metal_device_creates_with_slots() {
        let device = MetalDevice::new(4, 1024).unwrap();
        assert_eq!(device.slots(), 4);
        // Every slot starts with its own region, held only by the device.
        let regions = device.regions.lock().unwrap();
        for region in regions.iter() {
            let region = region.as_ref().expect("every slot starts with a region");
            assert!(Region::unused(region));
        }
    }

    #[test]
    fn uploads_expert_and_ready() {
        let mut device = MetalDevice::new(2, 4096).unwrap();
        let id = ExpertId::new(0, 1);
        let generation = device.upload(0, &weights(id, 7)).unwrap();
        assert_eq!(generation, 1);
        assert!(device.slot(0).holds(id));
        // Queued, but not yet acknowledged: ready stays false until the load
        // completes and synchronize consumes the answer.
        assert!(!device.ready(0, generation));
        device.synchronize(0, generation).unwrap();
        assert!(device.ready(0, generation));

        // The region now holds gate ‖ up ‖ down, page-aligned and padded.
        let mut region = device.regions.lock().unwrap()[0].take().unwrap();
        let bytes = Region::bytes_mut(&mut region).unwrap();
        assert_eq!(bytes.len(), 4096usize.div_ceil(PAGE) * PAGE);
        assert!(bytes[..432].iter().all(|&byte| byte == 7));
        device.regions.lock().unwrap()[0] = Some(region);
    }

    #[test]
    fn metal_expert_ffn_matches_cpu_reference() {
        // 512x512 expert: two Q4_K blocks per row; each matrix is a whole
        // number of pages (9), so the zero-copy region wrap path is taken.
        // Distinct fill bytes per matrix so a gate/up/down mix-up cannot
        // pass unnoticed.
        const H: usize = 512;
        const BLOCKS: usize = H / 256 * 144 * H; // rows * blocks-per-row * 144 bytes
        let w = ExpertWeights {
            id: ExpertId::new(0, 1),
            quants: [Quant::Q4K; 3],
            gate: vec![0x21; BLOCKS],
            up: vec![0x72; BLOCKS],
            down: vec![0x13; BLOCKS],
        };
        let mut device = MetalDevice::new(2, 1 << 20).unwrap();
        device.upload(0, &w).unwrap();
        let generation = device.slot(0).generation;
        device.synchronize(0, generation).unwrap();

        let x: Vec<f32> = (0..H).map(|i| (i as f32 * 0.013).sin()).collect();
        let mut out = vec![0.0f32; H];
        assert_eq!(device.expert_ffn(0, &x, H, H, &mut out).unwrap(), Some(()));

        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(p, q)| p * q).sum::<f32>();
        let gate = w.dequantize(ExpertMatrix::Gate, H, H).unwrap();
        let up = w.dequantize(ExpertMatrix::Up, H, H).unwrap();
        let down = w.dequantize(ExpertMatrix::Down, H, H).unwrap();
        let mut act = vec![0.0f32; H];
        for j in 0..H {
            let g = dot(&gate[j * H..(j + 1) * H], &x);
            let u = dot(&up[j * H..(j + 1) * H], &x);
            act[j] = g / (1.0 + (-g).exp()) * u;
        }
        for r in 0..H {
            let want = dot(&down[r * H..(r + 1) * H], &act);
            assert!(
                (out[r] - want).abs() <= 1e-3 * (1.0 + want.abs()),
                "row {r}: got {}, want {want}", out[r]
            );
        }

        // A second call hits the per-slot cache and must agree exactly.
        let mut out2 = vec![0.0f32; H];
        assert_eq!(device.expert_ffn(0, &x, H, H, &mut out2).unwrap(), Some(()));
        assert_eq!(out, out2);

        // expert_ffn_sum: weighted sum over two slots in one readback must
        // match the per-expert results combined on the host.
        let w2 = ExpertWeights {
            id: ExpertId::new(0, 2),
            quants: [Quant::Q4K; 3],
            gate: vec![0x33; BLOCKS],
            up: vec![0x55; BLOCKS],
            down: vec![0x77; BLOCKS],
        };
        device.upload(1, &w2).unwrap();
        let generation1 = device.slot(1).generation;
        device.synchronize(1, generation1).unwrap();
        let mut out_b = vec![0.0f32; H];
        assert_eq!(device.expert_ffn(1, &x, H, H, &mut out_b).unwrap(), Some(()));
        let mut summed = vec![0.0f32; H];
        assert_eq!(
            device.expert_ffn_sum(&[(0, 0.3), (1, 0.7)], &x, H, H, &mut summed).unwrap(),
            Some(())
        );
        for r in 0..H {
            let want = 0.3 * out[r] + 0.7 * out_b[r];
            assert!(
                (summed[r] - want).abs() <= 1e-4 * (1.0 + want.abs()),
                "sum row {r}: got {}, want {want}", summed[r]
            );
        }
        // Empty job list is a defined no-op sum of zero.
        let mut empty_out = vec![1.0f32; H];
        assert_eq!(device.expert_ffn_sum(&[], &x, H, H, &mut empty_out).unwrap(), Some(()));
        assert!(empty_out.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn upload_is_non_blocking_for_fresh_slots() {
        let mut device = MetalDevice::new(4, 4096).unwrap();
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
    fn out_of_order_synchronize_buffers_answers() {
        let mut device = MetalDevice::new(2, 4096).unwrap();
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
    fn reusing_a_slot_waits_for_its_in_flight_load() {
        let mut device = MetalDevice::new(1, 4096).unwrap();
        let first = ExpertId::new(0, 0);
        let second = ExpertId::new(0, 1);
        device.upload(0, &weights(first, 1)).unwrap();
        // No synchronize in between: the second upload must wait for the
        // first load to hand the region back, then overwrite the slot.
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
    fn predict_prefetch_records_without_loading() {
        let mut device = MetalDevice::new(2, 4096).unwrap();
        let experts = vec![ExpertId::new(0, 0), ExpertId::new(0, 1)];
        device.predict_prefetch(&experts).unwrap();
        // Predictions never touch slot state: no phantom generations, and
        // every region is still free for a real upload.
        assert_eq!(device.predicted.len(), 2);
        assert_eq!(device.slots[0].generation, 0);
        assert_eq!(device.slots[1].generation, 0);
        assert!(device.regions.lock().unwrap()[0].is_some());
        assert!(device.regions.lock().unwrap()[1].is_some());
    }

    #[test]
    fn oversized_expert_is_rejected() {
        let mut device = MetalDevice::new(1, 16384).unwrap();
        // Regions are whole pages, so the slot holds 16384 bytes; weights
        // past that are rejected instead of overflowing the allocation.
        let weights = ExpertWeights {
            id: ExpertId::new(0, 0),
            quants: [Quant::Q4K; 3],
            gate: vec![1; 8192],
            up: vec![2; 8192],
            down: vec![3; 8192],
        };
        let result = device.upload(0, &weights);
        assert_eq!(result, Err(DeviceError::OutOfMemory));
        // The slot is untouched and its region is back for the next attempt.
        assert_eq!(device.slots[0].generation, 0);
        assert!(device.slots[0].resident.is_none());
        assert!(device.regions.lock().unwrap()[0].is_some());
    }
}