//! Expert-weight streaming: read the experts a layer needs while the preceding layer computes.
//!
//! The pipeline is deliberately close to `mmh3_cuda::streaming::Pass`:
//!
//! 1. [`ExpertStream::predict`] asks the predictor for the next layer's likely experts. This is the
//!    analogue of `Pass::request()`, except the content is predicted rather than known.
//! 2. [`ExpertStream::prepare`] asks the cache which experts are resident and which must be read,
//!    chooses slots for the misses, reads their bytes with `mmh3_core::streaming::UnitReader`-style
//!    direct reads, and uploads them to the device.
//! 3. [`ExpertStream::enter`] waits for pending copies before the layer's kernels run and returns
//!    the slots holding the layer's experts.
//!
//! A miss is still correct: the real router decides at `enter` time. If it picks an expert that was
//! not predicted, `resolve` reads it synchronously. Prediction only hides latency; it never
//! changes the model's output.

use crate::cache::{CachePolicy, Decision};
use crate::device::Device;
use crate::expert::{ExpertId, ExpertWeights, Matrix};
use crate::gguf::{GgufFile, GgufSet, TensorInfo};
use crate::model::Routing;
use crate::predict::RouterPredictor;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Arc, Mutex, mpsc::{Receiver, Sender, channel}};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// One pending expert copy. With the async reader enabled, `generation` is
/// 0 and `weights` is `None` until the read lands; the upload then happens
/// when the copy is drained. Synchronous prefetches upload immediately and
/// leave `weights` as `None` with a real generation.
#[derive(Clone, Debug)]
pub struct PrefetchRequest {
    pub id: ExpertId,
    pub slot: usize,
    pub generation: u64,
    pub started: Instant,
    pub weights: Option<Result<ExpertWeights, String>>,
}

/// One finished async expert read, delivered from a reader thread.
struct ReadOutcome {
    id: ExpertId,
    weights: Result<ExpertWeights, String>,
    elapsed: Duration,
}

/// Background reader threads that perform the disk reads for `prefetch`
/// while the calling thread computes. The slow part of staging an expert
/// is the read; uploads (memcpy / device queue) stay on the caller thread.
struct ReaderPool {
    jobs: Option<Sender<ExpertId>>,
    results: Receiver<ReadOutcome>,
    handles: Vec<JoinHandle<()>>,
}

impl Drop for ReaderPool {
    fn drop(&mut self) {
        drop(self.jobs.take());
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

/// Read one expert's three matrices from a split checkpoint (reader-thread side).
fn read_expert_from(
    set: &GgufSet,
    tensors: &[[TensorInfo; 3]],
    id: ExpertId,
) -> Result<ExpertWeights, String> {
    let tensors = tensors
        .get(id.layer)
        .ok_or_else(|| format!("no tensors for layer {}", id.layer))?;
    let mut matrices = Vec::with_capacity(3);
    for info in tensors {
        matrices.push(set.read_expert(info, id.expert).map_err(|e| format!("{id:?}: {e}"))?);
    }
    let mut quants = [crate::dequant::Quant::Q4K; 3];
    for (i, info) in tensors.iter().enumerate() {
        quants[i] = info.dtype.quant()
            .ok_or("an expert tensor is not a supported quant (Q4_K/Q5_K/Q6_K/Q8_0/F16/F32)")?;
    }
    Ok(ExpertWeights {
        id,
        quants,
        gate: matrices.remove(0),
        up: matrices.remove(0),
        down: matrices.remove(0),
    })
}

/// Counters for tuning the arena and predictor on a target machine.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StreamStats {
    pub predicted: usize,
    pub prediction_hits: usize,
    pub cache_hits: usize,
    pub cache_misses: usize,
    pub evictions: usize,
    pub bytes_read: usize,
    pub synchronous_reads: usize,
    pub read_time: Duration,
}

impl StreamStats {
    /// Fraction of predicted experts actually used by the router.
    pub fn prediction_accuracy(&self) -> f64 {
        if self.predicted == 0 {
            0.0
        } else {
            self.prediction_hits as f64 / self.predicted as f64
        }
    }

    /// Fraction of needed experts found in the cache.
    pub fn hit_rate(&self) -> f64 {
        let total = self.cache_hits + self.cache_misses;
        if total == 0 {
            0.0
        } else {
            self.cache_hits as f64 / total as f64
        }
    }
}

/// The streaming engine.
/// Source of expert tensors: a single GGUF file or a split checkpoint.
pub enum ExpertSource<'a> {
    Single(&'a GgufFile),
    Split(&'a GgufSet),
}

impl<'a> ExpertSource<'a> {
    fn number(&self, key: &str) -> Option<u32> {
        match self {
            Self::Single(f) => f.number(key),
            Self::Split(s) => s.number(key),
        }
    }
    fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        match self {
            Self::Single(f) => f.tensor(name),
            Self::Split(s) => s.tensor(name),
        }
    }
    fn read_expert(&self, info: &TensorInfo, expert: usize) -> Result<Vec<u8>, String> {
        match self {
            Self::Single(f) => f.read_expert(info, expert).map_err(|e| e.to_string()),
            Self::Split(s) => s.read_expert(info, expert),
        }
    }
}

pub struct ExpertStream<'a, C: CachePolicy, D: Device> {
    source: ExpertSource<'a>,
    /// Tensor descriptors for gate, up and down matrices, keyed by layer.
    tensors: Vec<[TensorInfo; 3]>,
    device: D,
    cache: C,
    predictor: Option<RouterPredictor>,
    /// Experts asked for by the predictor, keyed by layer.
    predicted: HashMap<usize, Vec<ExpertId>>,
    pending: VecDeque<PrefetchRequest>,
    /// Async reader pool, when enabled via `enable_async_reader`.
    reader: Option<ReaderPool>,
    /// Authoritative slot map (the single source of truth for slot
    /// ownership): expert -> slot for every expert staged in a slot or
    /// reserved by a pending async read, claimed at allocation time. The
    /// cache policy's resident set is only a suggestion; `enter`
    /// reconciles against this map.
    slot_of: HashMap<ExpertId, usize>,
    /// Slot -> occupying expert (inverse of `slot_of`).
    occupant: Vec<Option<ExpertId>>,
    step: u64,
    pub stats: StreamStats,
    /// Whether to use predictor for prefetching.
    pub use_predictor: bool,
}

impl<'a, C: CachePolicy, D: Device> ExpertStream<'a, C, D> {
    /// Build a stream from a single-file GGUF checkpoint and a device arena.
    pub fn new(file: &'a GgufFile, device: D, cache: C, predictor: Option<RouterPredictor>) -> Result<Self, String> {
        Self::with_source(ExpertSource::Single(file), device, cache, predictor)
    }

    /// Build a stream from a split (multi-shard) GGUF checkpoint.
    pub fn from_split(set: &'a GgufSet, device: D, cache: C, predictor: Option<RouterPredictor>) -> Result<Self, String> {
        Self::with_source(ExpertSource::Split(set), device, cache, predictor)
    }

    fn with_source(source: ExpertSource<'a>, device: D, cache: C, predictor: Option<RouterPredictor>) -> Result<Self, String> {
        let layers = ["qwen4exp.block_count", "qwen3.block_count", "qwen3moe.block_count", "qwen35moe.block_count"]
            .iter().find_map(|key| source.number(key)).unwrap_or(48) as usize;
        Self::with_blocks(source, (0..layers).collect(), device, cache, predictor)
    }

    /// Build a stream over a single named block (the MTP layer in a
    /// standalone draft file, whose tensors are named `blk.{block}.*`).
    /// Expert ids use layer index 0 (the position in the tensor table).
    pub fn from_block(file: &'a GgufFile, block: usize, device: D, cache: C) -> Result<Self, String> {
        Self::with_blocks(ExpertSource::Single(file), vec![block], device, cache, None)
    }

    fn with_blocks(source: ExpertSource<'a>, blocks: Vec<usize>, device: D, cache: C, predictor: Option<RouterPredictor>) -> Result<Self, String> {
        let mut tensors = Vec::with_capacity(blocks.len());
        for layer in blocks {
            let names: Vec<String> = [Matrix::Gate, Matrix::Up, Matrix::Down]
                .iter()
                .map(|matrix| format!("blk.{layer}.{}.weight", matrix.gguf_suffix()))
                .collect();
            let mut found = Vec::new();
            for name in names {
                let tensor = source
                    .tensor(&name)
                    .ok_or_else(|| format!("{name}: missing expert tensor"))?;
                if tensor.experts() < 2 {
                    return Err(format!("{name}: not a packed expert tensor"));
                }
                found.push(tensor.clone());
            }
            tensors.push([found.remove(0), found.remove(0), found.remove(0)]);
        }
        let n_slots = device.slots();
        Ok(Self {
            source,
            tensors,
            device,
            cache,
            predictor,
            predicted: HashMap::new(),
            pending: VecDeque::new(),
            reader: None,
            slot_of: HashMap::new(),
            occupant: vec![None; n_slots],
            step: 0,
            stats: StreamStats::default(),
            use_predictor: true,
        })
    }

    pub fn device(&self) -> &D {
        &self.device
    }

    pub fn device_mut(&mut self) -> &mut D {
        &mut self.device
    }

    pub fn cache(&self) -> &C {
        &self.cache
    }

    /// The slot currently holding (or reserving) `id`, per the authoritative
    /// slot map. `None` if the expert was never staged through this stream.
    pub fn slot_of(&self, id: ExpertId) -> Option<usize> {
        self.slot_of.get(&id).copied()
    }

    /// Enable background reader threads for `prefetch`: expert disk reads
    /// run on worker threads while the caller computes, and their results
    /// are uploaded when `enter` drains the pending copies. Requires a
    /// split-checkpoint source; `set` must be the same checkpoint this
    /// stream was built from. Returns false (no-op) for single-file
    /// sources or `threads == 0`.
    pub fn enable_async_reader(&mut self, set: Arc<GgufSet>, threads: usize) -> bool {
        if !matches!(self.source, ExpertSource::Split(_)) || threads == 0 {
            return false;
        }
        if self.reader.is_some() {
            return true;
        }
        let (job_tx, job_rx) = channel::<ExpertId>();
        let (res_tx, res_rx) = channel::<ReadOutcome>();
        let job_rx = Arc::new(Mutex::new(job_rx));
        let tensors = self.tensors.clone();
        let mut handles = Vec::new();
        for _ in 0..threads {
            let job_rx = job_rx.clone();
            let set = set.clone();
            let tensors = tensors.clone();
            let res_tx = res_tx.clone();
            let handle = std::thread::Builder::new()
                .name("moe-expert-reader".to_owned())
                .spawn(move || loop {
                    let id = {
                        let lock = match job_rx.lock() {
                            Ok(lock) => lock,
                            Err(_) => return,
                        };
                        match lock.recv() {
                            Ok(id) => id,
                            Err(_) => return,
                        }
                    };
                    let started = Instant::now();
                    let weights = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        read_expert_from(&set, &tensors, id)
                    })) {
                        Ok(result) => result,
                        Err(_) => Err(format!("{id:?}: expert reader thread panicked")),
                    };
                    if res_tx.send(ReadOutcome { id, weights, elapsed: started.elapsed() }).is_err() {
                        return;
                    }
                });
            match handle {
                Ok(handle) => handles.push(handle),
                Err(error) => {
                    eprintln!("failed to spawn expert reader thread: {error}");
                }
            }
        }
        if handles.is_empty() {
            return false;
        }
        self.reader = Some(ReaderPool { jobs: Some(job_tx), results: res_rx, handles });
        true
    }

    /// Attach one finished async read to its pending request, accounting stats.
    fn attach_outcome(&mut self, outcome: ReadOutcome) {
        // Only count reads that land in a live pending request; outcomes for
        // pruned stale predictions were still read from disk, but counting
        // them would inflate the effective-read statistics this measures.
        let matched = self.pending.iter()
            .any(|r| r.id == outcome.id && r.generation == 0 && r.weights.is_none());
        if matched {
            if let Ok(weights) = &outcome.weights {
                self.stats.bytes_read += weights.bytes();
                self.stats.read_time += outcome.elapsed;
            }
        }
        if let Some(request) = self.pending.iter_mut()
            .find(|r| r.id == outcome.id && r.generation == 0 && r.weights.is_none())
        {
            request.weights = Some(outcome.weights);
        }
    }

    /// Collect every async read that has already landed (non-blocking).
    fn collect_reads(&mut self) {
        let mut landed = Vec::new();
        if let Some(pool) = &self.reader {
            while let Ok(outcome) = pool.results.try_recv() {
                landed.push(outcome);
            }
        }
        for outcome in landed {
            self.attach_outcome(outcome);
        }
    }

    /// Block until every needed expert's async read has landed. Only ids
    /// with an in-flight async request (`generation == 0`, no weights yet)
    /// are awaited: cache hits already in slots and synchronously uploaded
    /// misses (`generation > 0`) need no waiting, and experts resolved by
    /// earlier `enter` calls have no pending request at all.
    fn await_reads(&mut self, needed: &HashSet<ExpertId>) -> Result<(), String> {
        loop {
            let missing = needed.iter().any(|id| {
                self.pending.iter().any(|r| r.id == *id && r.generation == 0 && r.weights.is_none())
            });
            if !missing {
                return Ok(());
            }
            let outcome = {
                let Some(pool) = &self.reader else { return Ok(()) };
                pool.results.recv()
            };
            match outcome {
                Ok(outcome) => self.attach_outcome(outcome),
                Err(_) => return Err("expert reader thread stopped".into()),
            }
        }
    }

    /// Ask the predictor for layer `layer`'s experts, given the hidden state that precedes it.
    pub fn predict(&mut self, layer: usize, state: &[f32], k: usize) -> Vec<ExpertId> {
        if !self.use_predictor {
            return Vec::new();
        }
        let Some(predictor) = &self.predictor else {
            return Vec::new();
        };
        if !predictor.has(layer) {
            return Vec::new();
        }
        let ids = predictor
            .predict_ids(layer, state, k)
            .unwrap_or_default();
        // Depth lookahead predicts the same layer twice per token (ahead=1
        // and ahead=2 from the previous layer); only the final prediction
        // is scored at `enter`, so count replacements by their delta.
        let previous = self.predicted.insert(layer, ids.clone()).map_or(0, |v| v.len());
        self.stats.predicted = self.stats.predicted.saturating_add(ids.len()).saturating_sub(previous);
        ids
    }

    /// Stage the experts for layer `layer` ahead of time.
    ///
    /// `wanted` is the predicted list. A later call to [`Self::enter`] with the real routing
    /// reads any missing experts synchronously; correctness never depends on the guess.
    pub fn prefetch(&mut self, wanted: &[ExpertId]) -> Result<Decision, String> {
        // Admission bookkeeping mirrors `decide`, but predicted uses earn no
        // recency/frequency credit; real uses are recorded by the `decide`
        // in `enter` (see `CachePolicy::decide_prefetch`).
        let decision = self.cache.decide_prefetch(wanted, self.step);
        let slot_for: HashMap<ExpertId, usize> = self.assign_slots(&decision);
        for &id in &decision.misses {
            // Partial assignment: when the arena is full, stage what fits
            // and skip the rest (enter sync-reads them) instead of dropping
            // the whole batch.
            let Some(&slot) = slot_for.get(&id) else { continue };
            let already_reading = self.pending.iter()
                .any(|r| r.id == id && r.generation == 0);
            if already_reading {
                // The earlier submission will land in its own pending
                // request; submitting again would strand a duplicate
                // request that no result ever fills.
                continue;
            }
            let submitted = self.reader.as_ref()
                .and_then(|pool| pool.jobs.as_ref().map(|tx| tx.send(id).is_ok()))
                .unwrap_or(false);
            if submitted {
                // Read in flight on a reader thread; upload happens at drain.
                self.pending.push_back(PrefetchRequest {
                    id,
                    slot,
                    generation: 0,
                    started: Instant::now(),
                    weights: None,
                });
                continue;
            }
            let weights = self.read_expert(id)?;
            let generation = self
                .device
                .upload(slot, &weights)
                .map_err(|error| format!("uploading {id:?}: {error}"))?;
            self.pending.push_back(PrefetchRequest {
                id,
                slot,
                generation,
                started: Instant::now(),
                weights: None,
            });
        }
        Ok(decision)
    }

    /// Choose a slot for each incoming expert and claim them in the slot
    /// map. A resident expert the cache just evicted hands its slot to the
    /// paired incoming expert; otherwise free slots are used. An incoming
    /// expert that already has a slot (staged or reserved by an earlier
    /// prefetch) keeps it — claiming a second slot would strand the first
    /// reservation. Partial: when the arena is exhausted, returns the
    /// assignments made so far; the caller stages those and skips the rest
    /// (enter sync-reads them) rather than dropping the whole batch.
    fn assign_slots(&mut self, decision: &Decision) -> HashMap<ExpertId, usize> {
        let mut assignment = HashMap::with_capacity(decision.misses.len());
        let mut available: VecDeque<usize> = VecDeque::new();
        // Slots held by in-flight async reads are reservations, not free
        // real estate: handing one to another expert would let two pending
        // requests share a slot, and the later upload would silently
        // substitute its weights for the earlier expert at compute time.
        let reserved_slots: HashSet<usize> = self.pending.iter()
            .filter(|r| r.generation == 0)
            .map(|r| r.slot)
            .collect();
        for &(victim, incoming) in &decision.evictions {
            if let Some(&existing) = self.slot_of.get(&incoming) {
                assignment.insert(incoming, existing);
                continue;
            }
            if let Some(slot) = self.slot_of.get(&victim).copied() {
                if reserved_slots.contains(&slot) {
                    continue;
                }
                self.claim_slot(slot, incoming);
                assignment.insert(incoming, slot);
            }
        }
        for slot in 0..self.occupant.len() {
            if assignment.values().any(|&used| used == slot) {
                continue;
            }
            if self.occupant[slot].is_none() {
                available.push_back(slot);
            }
        }
        for &id in &decision.misses {
            if assignment.contains_key(&id) {
                continue;
            }
            if let Some(&existing) = self.slot_of.get(&id) {
                assignment.insert(id, existing);
                continue;
            }
            let Some(slot) = available.pop_front() else { break };
            self.claim_slot(slot, id);
            assignment.insert(id, slot);
        }
        assignment
    }

    /// Read one expert's three matrices from the checkpoint.
    pub fn read_expert(&mut self, id: ExpertId) -> Result<ExpertWeights, String> {
        let tensors = self
            .tensors
            .get(id.layer)
            .ok_or_else(|| format!("no tensors for layer {}", id.layer))?;
        let mut matrices = Vec::with_capacity(3);
        let mut bytes = 0;
        let started = Instant::now();
        for info in tensors {
            let payload = self
                .source
                .read_expert(info, id.expert)
                .map_err(|error| format!("{id:?}: {error}"))?;
            bytes += payload.len();
            matrices.push(payload);
        }
        self.stats.bytes_read += bytes;
        self.stats.read_time += started.elapsed();
        let mut quants = [crate::dequant::Quant::Q4K; 3];
        for (i, info) in tensors.iter().enumerate() {
            quants[i] = info.dtype.quant()
                .ok_or("an expert tensor is not a supported quant (Q4_K/Q5_K/Q6_K/Q8_0/F16/F32)")?;
        }
        Ok(ExpertWeights {
            id,
            quants,
            gate: matrices.remove(0),
            up: matrices.remove(0),
            down: matrices.remove(0),
        })
    }

    /// Resident mode: read and upload every expert in the checkpoint up
    /// front (one slot per expert, in layer/expert order) and admit them
    /// all to the cache. Requires `device.slots() >= layers * experts`.
    /// Afterwards `enter` never reads from disk; the cost moves to a
    /// startup preload that overlaps reads with device copies.
    pub fn preload_all(&mut self) -> Result<usize, String> {
        self.preload_all_threads(8)
    }

    /// `preload_all` with `threads` parallel readers. Reads (the slow part
    /// on a cold page cache) fan out across threads; uploads stay on the
    /// calling thread in slot order. Slots are preassigned by linear
    /// (layer, expert) index, so completion order does not matter.
    pub fn preload_all_threads(&mut self, threads: usize) -> Result<usize, String> {
        let plan: Vec<usize> = self.tensors.iter().map(|t| t[0].experts() as usize).collect();
        let total_experts: usize = plan.iter().sum();
        if total_experts > self.device.slots() {
            return Err(format!(
                "preload needs {total_experts} slots but the arena has {}",
                self.device.slots()
            ));
        }
        // Materialize the (layer, expert, slot) work list up front.
        let mut work: Vec<(usize, ExpertId)> = Vec::with_capacity(total_experts);
        let mut slot = 0usize;
        for (layer, &experts) in plan.iter().enumerate() {
            for expert in 0..experts {
                work.push((slot, ExpertId::new(layer, expert)));
                slot += 1;
            }
        }
        // Copy the (Copy) source references and clone the tensor table so
        // reader threads hold no borrow on `self` while uploads mutate it.
        let tensors_owned = self.tensors.clone();
        let (single_file, split_set) = match &self.source {
            ExpertSource::Single(file) => (Some(*file), None),
            ExpertSource::Split(set) => (None, Some(*set)),
        };
        let tensors = &tensors_owned;
        let (tx, rx) = channel::<(usize, ExpertId, Result<ExpertWeights, String>)>();
        let threads = threads.max(1).min(total_experts.max(1));
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            let chunk = work.len().div_ceil(threads);
            for part in work.chunks(chunk) {
                let tx = tx.clone();
                let part = part.to_vec();
                handles.push(scope.spawn(move || {
                    for &(slot, id) in &part {
                        let read = (|| -> Result<ExpertWeights, String> {
                            let layer_tensors = tensors.get(id.layer)
                                .ok_or_else(|| format!("no tensors for layer {}", id.layer))?;
                            let mut matrices = Vec::with_capacity(3);
                            let mut quants = [crate::dequant::Quant::Q4K; 3];
                            for (i, info) in layer_tensors.iter().enumerate() {
                                matrices.push(match (single_file, split_set) {
                                    (Some(file), _) => file.read_expert(info, id.expert)
                                        .map_err(|e| format!("{id:?}: {e}"))?,
                                    (_, Some(set)) => set.read_expert(info, id.expert)
                                        .map_err(|e| format!("{id:?}: {e}"))?,
                                    (None, None) => unreachable!("source copied above"),
                                });
                                quants[i] = info.dtype.quant()
                                    .ok_or("an expert tensor is not a supported quant")?;
                            }
                            Ok(ExpertWeights {
                                id,
                                quants,
                                gate: matrices.remove(0),
                                up: matrices.remove(0),
                                down: matrices.remove(0),
                            })
                        })();
                        let _ = tx.send((slot, id, read));
                    }
                }));
            }
            drop(tx);
            let mut done = 0usize;
            let mut first_error: Option<String> = None;
            while let Ok((slot, id, read)) = rx.recv() {
                match read {
                    Ok(weights) => {
                        self.claim_slot(slot, id);
                        if let Err(error) = self.device.upload(slot, &weights) {
                            if first_error.is_none() {
                                first_error = Some(format!("uploading {id:?}: {error}"));
                            }
                        } else {
                            self.cache.observe(id, self.step);
                        }
                    }
                    Err(error) => {
                        if first_error.is_none() {
                            first_error = Some(error);
                        }
                    }
                }
                done += 1;
                if done % 2048 == 0 {
                    eprintln!("preload: {done}/{total_experts} experts resident");
                }
            }
            for handle in handles {
                let _ = handle.join();
            }
            match first_error {
                Some(error) => Err(error),
                None => Ok(done),
            }
        })
    }

    /// Wait for all prefetched copies that are needed by `routing` and return their slots.
    ///
    /// This is where prediction meets reality: an expert that was not prefetched is read now, and
    /// an expert that was prefetched but not used still occupies its slot (it may be used by a
    /// neighboring token, so evicting it immediately would be premature).
    pub fn enter(&mut self, layer: usize, routing: &Routing) -> Result<Vec<usize>, String> {
        self.step += 1;
        // Score the prediction against the real routing.
        if let Some(predicted) = self.predicted.remove(&layer) {
            let selected: HashSet<usize> = routing.experts.iter().copied().collect();
            self.stats.prediction_hits += predicted
                .iter()
                .filter(|id| selected.contains(&id.expert))
                .count();
        }
        let wanted: Vec<ExpertId> = routing
            .experts
            .iter()
            .map(|&expert| ExpertId::new(layer, expert))
            .collect();
        // Fold duplicates in the routing (Qwen3's top-k is unique, but a caller may not be).
        let mut unique = Vec::with_capacity(wanted.len());
        for id in wanted {
            if !unique.contains(&id) {
                unique.push(id);
            }
        }
        // Drop in-flight async reads for this layer (or earlier) that this
        // routing does not need: a wrong prediction would otherwise hold
        // its slot reservation forever (nothing ever drains it), slowly
        // exhausting the arena. The expert can still be sync-read later
        // through the miss/heal paths if a future token routes to it.
        {
            let needed_now: HashSet<ExpertId> = unique.iter().copied().collect();
            let mut kept = VecDeque::with_capacity(self.pending.len());
            for request in self.pending.drain(..) {
                let stale = request.generation == 0
                    && request.id.layer <= layer
                    && !needed_now.contains(&request.id);
                if stale {
                    if self.slot_of.get(&request.id) == Some(&request.slot) {
                        self.slot_of.remove(&request.id);
                        if self.occupant.get(request.slot) == Some(&Some(request.id)) {
                            self.occupant[request.slot] = None;
                        }
                    }
                } else {
                    kept.push_back(request);
                }
            }
            self.pending = kept;
        }
        let decision = self.cache.decide(&unique, self.step);
        // A miss with a staged/in-flight prefetch is a prefetch hit for
        // reporting (the cache only learns of it now, at real use): keep the
        // historical hits/misses accounting comparable across the
        // non-mutating-prefetch change.
        let staged_misses = decision.misses.iter()
            .filter(|id| self.pending.iter().any(|r| r.id == **id))
            .count();
        self.stats.cache_hits += decision.hits.len() + staged_misses;
        self.stats.cache_misses += decision.misses.len() - staged_misses;
        self.stats.evictions += decision.evictions.len();
        // Experts that must keep their slots: everything wanted now, plus hits
        // the cache still believes resident (they will be looked up by slot).
        let protected: HashSet<ExpertId> = decision
            .hits
            .iter()
            .copied()
            .chain(unique.iter().copied())
            .collect();
        let evicted: Vec<ExpertId> = decision.evictions.iter().map(|(victim, _)| *victim).collect();
        // Any miss that was not already prefetched must be read synchronously.
        for &id in &decision.misses {
            let already_pending = self.pending.iter().any(|request| request.id == id);
            if !already_pending {
                let slot = self.available_slot(&evicted, &protected)?;
                self.claim_slot(slot, id);
                let weights = self.read_expert(id)?;
                let generation = self
                    .device
                    .upload(slot, &weights)
                    .map_err(|error| format!("uploading {id:?}: {error}"))?;
                self.pending.push_back(PrefetchRequest {
                    id,
                    slot,
                    generation,
                    started: Instant::now(),
                    weights: None,
                });
                self.stats.synchronous_reads += 1;
            }
        }
        // Wait for the copies the layer needs, oldest first. Unneeded copies are left alone until
        // their slot is reused, which lets the next token benefit from a lucky prediction.
        let needed: HashSet<ExpertId> = unique.iter().copied().collect();
        self.collect_reads();
        self.await_reads(&needed)?;
        // Slot 0 is a valid slot, so `None` marks "not resolved yet".
        let mut ready: Vec<Option<usize>> = vec![None; unique.len()];
        let mut deferred = VecDeque::new();
        while let Some(mut request) = self.pending.pop_front() {
            if needed.contains(&request.id) {
                if request.generation == 0 {
                    // Async read landed but was not uploaded yet.
                    let weights = request.weights.take()
                        .ok_or_else(|| format!("{}: expert read never arrived", request.id))??;
                    request.generation = self.device.upload(request.slot, &weights)
                        .map_err(|error| format!("uploading {}: {error}", request.id))?;
                }
                self.device
                    .synchronize(request.slot, request.generation)
                    .map_err(|error| format!("waiting for {}: {error}", request.id))?;
                let index = unique
                    .iter()
                    .position(|&id| id == request.id)
                    .expect("the request is needed");
                ready[index] = Some(request.slot);
                // No cache.observe here: `decide` above already recorded
                // this real use (touch/frequency); observing again would
                // double-count CRF frequency.
            } else {
                deferred.push_back(request);
            }
        }
        self.pending = deferred;
        // Cached experts without a pending copy resolve through the slot
        // map. If the map has no slot (or the device slot disagrees), stage
        // synchronously now: correctness must not depend on the guess.
        for (index, &id) in unique.iter().enumerate() {
            if ready[index].is_none() {
                let mapped = self.slot_of.get(&id).copied();
                let slot = match mapped {
                    Some(s) if self.device.slot(s).holds(id) => s,
                    other => {
                        // Reuse the mapped slot only when no in-flight async
                        // read for another expert reserves it; otherwise take
                        // a fresh slot through the authoritative allocator.
                        // Claims always go through `claim_slot`.
                        let reserved_elsewhere = other.is_some_and(|s| {
                            self.pending.iter().any(|r| r.generation == 0 && r.slot == s && r.id != id)
                        });
                        let slot = if reserved_elsewhere {
                            let s = self.available_slot(&evicted, &protected)?;
                            self.claim_slot(s, id);
                            s
                        } else if let Some(s) = other {
                            self.claim_slot(s, id);
                            s
                        } else {
                            let s = self.available_slot(&evicted, &protected)?;
                            self.claim_slot(s, id);
                            s
                        };
                        let weights = self.read_expert(id)?;
                        let generation = self.device.upload(slot, &weights)
                            .map_err(|error| format!("uploading {id:?}: {error}"))?;
                        self.device.synchronize(slot, generation)
                            .map_err(|error| format!("waiting for {id:?}: {error}"))?;
                        self.stats.synchronous_reads += 1;
                        slot
                    }
                };
                ready[index] = Some(slot);
            }
        }
        Ok(ready.into_iter().map(|slot| slot.expect("resolved above")).collect())
    }

    /// Record `slot` as belonging to `id`, dropping any previous owner's
    /// claim (and `id`'s previous slot, if it had one). Every allocation
    /// path goes through here so `slot_of`/`occupant` stay authoritative.
    fn claim_slot(&mut self, slot: usize, id: ExpertId) {
        debug_assert!(
            !self.pending.iter().any(|r| r.generation == 0 && r.slot == slot && r.id != id),
            "claiming slot {slot} reserved by an in-flight read for another expert"
        );
        if let Some(prev) = self.slot_of.get(&id).copied() {
            if prev != slot && self.occupant.get(prev) == Some(&Some(id)) {
                self.occupant[prev] = None;
            }
        }
        if let Some(old) = self.occupant[slot].take() {
            if self.slot_of.get(&old) == Some(&slot) {
                self.slot_of.remove(&old);
            }
            // The displaced expert's pending bookkeeping is obsolete: drop
            // it so `pending` stays bounded by slots in flight instead of
            // growing with every wrong synchronous prefetch.
            self.pending.retain(|r| !(r.slot == slot && r.id == old));
        }
        self.occupant[slot] = Some(id);
        self.slot_of.insert(id, slot);
    }

    /// Pick a slot for a new upload, consulting only the authoritative
    /// map: a free (unclaimed) slot first, then the slot of a cache-evicted
    /// expert, then any slot whose occupant is unprotected and has no
    /// async read in flight. Callers claim the result via `claim_slot`
    /// before uploading.
    fn available_slot(
        &self,
        evicted: &[ExpertId],
        protected: &HashSet<ExpertId>,
    ) -> Result<usize, String> {
        if let Some(slot) = self.occupant.iter().position(|o| o.is_none()) {
            return Ok(slot);
        }
        let pending_ids: HashSet<ExpertId> = self.pending.iter()
            .filter(|r| r.generation == 0)
            .map(|r| r.id)
            .collect();
        for victim in evicted {
            if let Some(&slot) = self.slot_of.get(victim) {
                if !protected.contains(victim) && !pending_ids.contains(victim) {
                    return Ok(slot);
                }
            }
        }
        let reserved_slots: HashSet<usize> = self.pending.iter()
            .filter(|r| r.generation == 0)
            .map(|r| r.slot)
            .collect();
        if let Some(slot) = self.occupant.iter().enumerate().find_map(|(i, o)| {
            o.is_some_and(|id| !protected.contains(&id) && !pending_ids.contains(&id))
                .then_some(i)
                .filter(|i| !reserved_slots.contains(i))
        }) {
            return Ok(slot);
        }
        if std::env::var_os("MMH3_STREAM_DEBUG").is_some() {
            eprintln!(
                "[slots] exhausted: claimed={} protected={} pending_gen0={} evicted={} occupants={:?}",
                self.occupant.iter().filter(|o| o.is_some()).count(),
                protected.len(),
                pending_ids.len(),
                evicted.len(),
                self.occupant.iter().filter_map(|o| *o).collect::<Vec<_>>(),
            );
        }
        Err("no slot available without evicting a needed expert".into())
    }
}

/// Convenience alias for the counters callers usually want to print.
pub type Stats = StreamStats;

/// Re-exported error type for device failures, so callers need not import `device`.
pub use crate::device::DeviceError as StreamError;
