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
use crate::gguf::{GgufFile, TensorInfo};
use crate::model::Routing;
use crate::predict::RouterPredictor;
use std::collections::{HashMap, HashSet, VecDeque};
use std::time::{Duration, Instant};

/// One pending expert copy.
#[derive(Clone, Debug)]
pub struct PrefetchRequest {
    pub id: ExpertId,
    pub slot: usize,
    pub generation: u64,
    pub started: Instant,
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
pub struct ExpertStream<'a, C: CachePolicy, D: Device> {
    file: &'a GgufFile,
    /// Tensor descriptors for gate, up and down matrices, keyed by layer.
    tensors: Vec<[TensorInfo; 3]>,
    device: D,
    cache: C,
    predictor: Option<RouterPredictor>,
    /// Experts asked for by the predictor, keyed by layer.
    predicted: HashMap<usize, Vec<ExpertId>>,
    pending: VecDeque<PrefetchRequest>,
    step: u64,
    pub stats: StreamStats,
    /// Whether to use predictor for prefetching.
    pub use_predictor: bool,
}

impl<'a, C: CachePolicy, D: Device> ExpertStream<'a, C, D> {
    /// Build a stream from a GGUF checkpoint and a device arena.
    pub fn new(file: &'a GgufFile, device: D, cache: C, predictor: Option<RouterPredictor>) -> Result<Self, String> {
        let layers = file.number("qwen3.block_count").unwrap_or(48) as usize;
        let mut tensors = Vec::with_capacity(layers);
        for layer in 0..layers {
            let names: Vec<String> = [
                Matrix::Gate,
                Matrix::Up,
                Matrix::Down,
            ]
            .iter()
            .map(|matrix| format!("blk.{layer}.{}.weight", matrix.gguf_suffix()))
            .collect();
            let mut found = Vec::new();
            for name in names {
                let tensor = file
                    .tensor(&name)
                    .ok_or_else(|| format!("{name}: missing expert tensor"))?;
                if tensor.experts() < 2 {
                    return Err(format!("{name}: not a packed expert tensor"));
                }
                found.push(tensor.clone());
            }
            tensors.push([
                found.remove(0),
                found.remove(0),
                found.remove(0),
            ]);
        }
        Ok(Self {
            file,
            tensors,
            device,
            cache,
            predictor,
            predicted: HashMap::new(),
            pending: VecDeque::new(),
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
        self.predicted.insert(layer, ids.clone());
        self.stats.predicted += ids.len();
        ids
    }

    /// Stage the experts for layer `layer` ahead of time.
    ///
    /// `wanted` is the predicted list. A later call to [`Self::enter`] with the real routing
    /// reads any missing experts synchronously; correctness never depends on the guess.
    pub fn prefetch(&mut self, wanted: &[ExpertId]) -> Result<Decision, String> {
        let decision = self.cache.decide(wanted, self.step);
        let slot_for: HashMap<ExpertId, usize> = self.assign_slots(&decision)?;
        for &id in &decision.misses {
            let &slot = slot_for.get(&id).ok_or("a miss was not assigned a slot")?;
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
            });
        }
        Ok(decision)
    }

    /// Choose a slot for each incoming expert. A resident expert the cache just evicted is reused
    /// first; otherwise take the least-recently-used empty or evicted slot.
    fn assign_slots(&mut self, decision: &Decision) -> Result<HashMap<ExpertId, usize>, String> {
        let mut assignment = HashMap::with_capacity(decision.misses.len());
        let mut available: VecDeque<usize> = VecDeque::new();
        // Reuse the slots of evicted experts.
        for &(victim, incoming) in &decision.evictions {
            let slot = (0..self.device.slots())
                .find(|&slot| self.device.slot(slot).holds(victim))
                .ok_or_else(|| format!("evicted {victim:?} has no slot"))?;
            assignment.insert(incoming, slot);
        }
        for slot in 0..self.device.slots() {
            if assignment.values().any(|&used| used == slot) {
                continue;
            }
            if self.device.slot(slot).resident.is_none() {
                available.push_back(slot);
            }
        }
        for &id in &decision.misses {
            if assignment.contains_key(&id) {
                continue;
            }
            let slot = available.pop_front().ok_or_else(|| {
                format!(
                    "the arena has {} slots but {} experts were requested",
                    self.device.slots(),
                    decision.misses.len()
                )
            })?;
            assignment.insert(id, slot);
        }
        Ok(assignment)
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
                .file
                .read_expert(info, id.expert)
                .map_err(|error| format!("{id:?}: {error}"))?;
            bytes += payload.len();
            matrices.push(payload);
        }
        self.stats.bytes_read += bytes;
        self.stats.read_time += started.elapsed();
        let quant = tensors[0].dtype.quant().ok_or("the expert tensor is not Q4_K/Q6_K/F16/F32")?;
        Ok(ExpertWeights {
            id,
            quant,
            gate: matrices.remove(0),
            up: matrices.remove(0),
            down: matrices.remove(0),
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
            self.stats.prediction_hits = predicted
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
        let decision = self.cache.decide(&unique, self.step);
        self.stats.cache_hits += decision.hits.len();
        self.stats.cache_misses += decision.misses.len();
        self.stats.evictions += decision.evictions.len();
        // Any miss that was not already prefetched must be read synchronously.
        for &id in &decision.misses {
            let already_pending = self.pending.iter().any(|request| request.id == id);
            if !already_pending {
                let slot = self.available_slot()?;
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
                });
                self.stats.synchronous_reads += 1;
            }
        }
        // Wait for the copies the layer needs, oldest first. Unneeded copies are left alone until
        // their slot is reused, which lets the next token benefit from a lucky prediction.
        let needed: HashSet<ExpertId> = unique.iter().copied().collect();
        // Slot 0 is a valid slot, so `None` marks "not resolved yet".
        let mut ready: Vec<Option<usize>> = vec![None; unique.len()];
        let mut deferred = VecDeque::new();
        while let Some(request) = self.pending.pop_front() {
            if needed.contains(&request.id) {
                self.device
                    .synchronize(request.slot, request.generation)
                    .map_err(|error| format!("waiting for {}: {error}", request.id))?;
                let index = unique
                    .iter()
                    .position(|&id| id == request.id)
                    .expect("the request is needed");
                ready[index] = Some(request.slot);
                self.cache.observe(request.id, self.step);
            } else {
                deferred.push_back(request);
            }
        }
        self.pending = deferred;
        // Cached experts without a pending copy have a slot already.
        for (index, &id) in unique.iter().enumerate() {
            if ready[index].is_none() {
                let slot = (0..self.device.slots())
                    .find(|&slot| self.device.slot(slot).holds(id))
                    .ok_or_else(|| format!("{id:?}: no slot holds this expert"))?;
                ready[index] = Some(slot);
                self.cache.observe(id, self.step);
            }
        }
        Ok(ready.into_iter().map(|slot| slot.expect("resolved above")).collect())
    }

    /// Pick any slot not holding a needed expert, preferably empty.
    fn available_slot(&self) -> Result<usize, String> {
        (0..self.device.slots())
            .find(|&slot| self.device.slot(slot).resident.is_none())
            .or_else(|| (0..self.device.slots()).next())
            .ok_or_else(|| "the device has no expert slots".into())
    }
}

/// Convenience alias for the counters callers usually want to print.
pub type Stats = StreamStats;

/// Re-exported error type for device failures, so callers need not import `device`.
pub use crate::device::DeviceError as StreamError;
