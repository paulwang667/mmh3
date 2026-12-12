//! Resident-expert policies.
//!
//! `mmh3`'s `give_up_order` spreads layer units out so that reads overlap with compute, but an
//! expert cache must instead decide *which* experts are worth keeping. An MoE layer activates only
//! `top-k` of `E` experts; with 128 experts and top-8, a cache holding 16 slots covers a large
//! fraction of a conversation's activations because routing is skewed within a request (the
//! MoE-Infinity and DeimosStream results quoted in the project brief).

use crate::expert::ExpertId;
use std::collections::{HashMap, HashSet, VecDeque};

/// What a cache decides for one layer's requested experts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Decision {
    /// Experts already resident or being staged into a slot.
    pub hits: Vec<ExpertId>,
    /// Experts that must be read from disk.
    pub misses: Vec<ExpertId>,
    /// Resident experts to evict to make room, paired with the incoming expert that takes the slot.
    pub evictions: Vec<(ExpertId, ExpertId)>,
}

/// A policy over a bounded number of resident experts.
pub trait CachePolicy {
    /// The number of experts this policy keeps.
    fn capacity(&self) -> usize;

    /// Decide hits, misses and evictions for `wanted` at generation `step`.
    fn decide(&mut self, wanted: &[ExpertId], step: u64) -> Decision;

    /// Prediction for `wanted`: same admission/eviction bookkeeping as
    /// [`Self::decide`] (slot claims are paired against these evictions, so
    /// residency must stay consistent), but without recording *use*:
    /// predicted hits are not touched, and admitted misses earn no
    /// frequency/recency credit. Prefetching must not pollute the real-use
    /// signals — a wrong prediction would otherwise inflate an unused
    /// expert's frequency (CRF) or pin it in the MRU window (LRU). Real
    /// uses are recorded by `decide` at `enter` time only (exactly once).
    fn decide_prefetch(&mut self, wanted: &[ExpertId], step: u64) -> Decision {
        self.decide(wanted, step)
    }

    /// Mark an expert as used, so recency-based policies can update their state.
    fn observe(&mut self, id: ExpertId, step: u64);

    /// Number of experts currently resident.
    fn len(&self) -> usize;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Least-recently-used expert cache, with a small MRU protection window.
///
/// Without the window, a stream of top-8 routing sets can evict an expert that is used again on
/// the very next token. The first `protected` entries of the recency list are never evicted.
pub struct LruCache {
    capacity: usize,
    protected: usize,
    recency: VecDeque<ExpertId>,
    resident: HashSet<ExpertId>,
}

impl LruCache {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            protected: capacity / 4,
            recency: VecDeque::with_capacity(capacity),
            resident: HashSet::with_capacity(capacity),
        }
    }

    pub fn with_protection(capacity: usize, protected: usize) -> Self {
        Self {
            capacity,
            protected: protected.min(capacity),
            recency: VecDeque::with_capacity(capacity),
            resident: HashSet::with_capacity(capacity),
        }
    }

    fn touch(&mut self, id: ExpertId) {
        if !self.resident.insert(id) {
            self.recency.retain(|&other| other != id);
        }
        self.recency.push_back(id);
    }
}

impl CachePolicy for LruCache {
    fn capacity(&self) -> usize {
        self.capacity
    }

    fn decide(&mut self, wanted: &[ExpertId], step: u64) -> Decision {
        let mut hits = Vec::new();
        let mut misses = Vec::new();
        let mut seen = HashSet::with_capacity(wanted.len());
        for &id in wanted {
            if !seen.insert(id) {
                continue; // duplicates fold into the first occurrence
            }
            if self.resident.contains(&id) {
                hits.push(id);
                self.touch(id);
            } else {
                misses.push(id);
            }
        }
        let free = self.capacity.saturating_sub(self.resident.len());
        let incoming = misses.len().saturating_sub(free);
        let mut evictions = Vec::with_capacity(incoming);
        for &id in &misses[misses.len().saturating_sub(incoming)..] {
            if let Some(victim) = self.evict() {
                evictions.push((victim, id));
            }
        }
        for &id in &misses {
            self.touch(id);
        }
        let _ = step; // LRU does not use the absolute step, only the ordering.
        Decision {
            hits,
            misses,
            evictions,
        }
    }

    fn decide_prefetch(&mut self, wanted: &[ExpertId], _step: u64) -> Decision {
        // Admission/eviction bookkeeping mirrors `decide` (slots are claimed
        // against these pairs, so the cache must not keep resurrecting the
        // same victims), but hits are NOT touched: a predicted hit must not
        // refresh recency. Real uses are recorded by `decide` at `enter`.
        let mut hits = Vec::new();
        let mut misses = Vec::new();
        let mut seen = HashSet::with_capacity(wanted.len());
        for &id in wanted {
            if !seen.insert(id) {
                continue;
            }
            if self.resident.contains(&id) {
                hits.push(id);
            } else {
                misses.push(id);
            }
        }
        let free = self.capacity.saturating_sub(self.resident.len());
        let incoming = misses.len().saturating_sub(free);
        let mut evictions = Vec::new();
        for victim in 0..incoming {
            let Some(evicted) = self.evict() else { break };
            evictions.push((evicted, misses[misses.len() - incoming + victim]));
        }
        for &id in &misses {
            self.resident.insert(id);
            self.recency.push_back(id);
        }
        Decision { hits, misses, evictions }
    }

    fn observe(&mut self, id: ExpertId, _step: u64) {
        self.touch(id);
    }

    fn len(&self) -> usize {
        self.resident.len()
    }
}

impl LruCache {
    /// Choose a victim outside the protected suffix: the least recently
    /// touched expert (front of the recency queue not covered by the
    /// most-recent protection window at the back).
    fn evict(&mut self) -> Option<ExpertId> {
        let protected = self.protected;
        if self.recency.len() <= protected {
            return None;
        }
        let id = self.recency.pop_front()?;
        self.resident.remove(&id);
        Some(id)
    }
}

/// Combined Recency + Frequency cache (the CRF policy from llama.cpp's
/// `llama-moe-cache`, simplified): every expert carries a use count that
/// decays with a half-life in steps, and eviction picks the lowest decayed
/// frequency outside the MRU protection window. Pure LRU keeps only what
/// was touched recently; CRF additionally keeps experts that are used
/// *repeatedly* over a conversation even if their last use was a while
/// ago — routing in MoE models is heavily skewed, so the frequent set is
/// small and stable.
pub struct CrfCache {
    capacity: usize,
    protected: usize,
    half_life_steps: f64,
    recency: VecDeque<ExpertId>,
    resident: HashSet<ExpertId>,
    /// Decayed use count at last touch, per resident expert.
    freq: HashMap<ExpertId, (f64, u64)>,
}

impl CrfCache {
    pub fn new(capacity: usize) -> Self {
        Self::with_params(capacity, capacity / 4, 512.0)
    }

    pub fn with_params(capacity: usize, protected: usize, half_life_steps: f64) -> Self {
        Self {
            capacity,
            protected: protected.min(capacity),
            half_life_steps: half_life_steps.max(1.0),
            recency: VecDeque::with_capacity(capacity),
            resident: HashSet::with_capacity(capacity),
            freq: HashMap::new(),
        }
    }

    fn decayed(&self, id: ExpertId, step: u64) -> f64 {
        match self.freq.get(&id) {
            Some(&(count, last)) => {
                count * 0.5f64.powf(step.saturating_sub(last) as f64 / self.half_life_steps)
            }
            None => 0.0,
        }
    }

    fn touch(&mut self, id: ExpertId, step: u64) {
        let entry = self.freq.entry(id).or_insert((0.0, step));
        let decayed = entry.0
            * 0.5f64.powf(step.saturating_sub(entry.1) as f64 / self.half_life_steps);
        *entry = (decayed + 1.0, step);
        if !self.resident.insert(id) {
            self.recency.retain(|&other| other != id);
        }
        self.recency.push_back(id);
    }

    /// Evict the lowest decayed-frequency expert outside the protected
    /// prefix (ties broken by recency, oldest first).
    fn evict(&mut self, step: u64) -> Option<ExpertId> {
        let protected = self.protected;
        if self.recency.len() <= protected {
            return None;
        }
        let limit = self.recency.len() - protected;
        let mut best: Option<(usize, f64)> = None;
        for index in 0..limit {
            let score = self.decayed(self.recency[index], step);
            if best.is_none_or(|(_, best_score)| score < best_score) {
                best = Some((index, score));
            }
        }
        let (index, _) = best?;
        let id = self.recency.remove(index)?;
        self.resident.remove(&id);
        // Keep the decayed frequency across evictions: MoE routing has long
        // recurrence (an expert reused after 64 steps is still ~4x as likely
        // as chance — arXiv:2612.13265), so a globally hot expert that is
        // temporarily absent should regain its slot quickly instead of
        // re-accumulating frequency from zero.
        Some(id)
    }
}

impl CachePolicy for CrfCache {
    fn capacity(&self) -> usize {
        self.capacity
    }

    fn decide(&mut self, wanted: &[ExpertId], step: u64) -> Decision {
        let mut hits = Vec::new();
        let mut misses = Vec::new();
        let mut seen = HashSet::with_capacity(wanted.len());
        for &id in wanted {
            if !seen.insert(id) {
                continue;
            }
            if self.resident.contains(&id) {
                hits.push(id);
                self.touch(id, step);
            } else {
                misses.push(id);
            }
        }
        let free = self.capacity.saturating_sub(self.resident.len());
        let incoming = misses.len().saturating_sub(free);
        let mut evictions = Vec::with_capacity(incoming);
        for &id in &misses[misses.len().saturating_sub(incoming)..] {
            if let Some(victim) = self.evict(step) {
                evictions.push((victim, id));
            }
        }
        for &id in &misses {
            self.touch(id, step);
        }
        Decision {
            hits,
            misses,
            evictions,
        }
    }

    fn decide_prefetch(&mut self, wanted: &[ExpertId], step: u64) -> Decision {
        // Admission/eviction bookkeeping mirrors `decide` (see the LRU
        // twin), but predicted hits are not touched (no frequency bump, no
        // recency move) and admitted misses enter with frequency 0 (any
        // decayed history preserved, refreshed to `step` without the +1):
        // frequency is earned by real routing at `enter`, not by prediction.
        let mut hits = Vec::new();
        let mut misses = Vec::new();
        let mut seen = HashSet::with_capacity(wanted.len());
        for &id in wanted {
            if !seen.insert(id) {
                continue;
            }
            if self.resident.contains(&id) {
                hits.push(id);
            } else {
                misses.push(id);
            }
        }
        let free = self.capacity.saturating_sub(self.resident.len());
        let incoming = misses.len().saturating_sub(free);
        let mut evictions = Vec::new();
        for victim in 0..incoming {
            let Some(evicted) = self.evict(step) else { break };
            evictions.push((evicted, misses[misses.len() - incoming + victim]));
        }
        for &id in &misses {
            let decayed = self.decayed(id, step);
            self.freq.insert(id, (decayed, step));
            self.resident.insert(id);
            self.recency.push_back(id);
        }
        Decision { hits, misses, evictions }
    }

    fn observe(&mut self, id: ExpertId, step: u64) {
        self.touch(id, step);
    }

    fn len(&self) -> usize {
        self.resident.len()
    }
}

/// A cache that keeps experts the predictor says will be used soon.
///
/// `PredictiveCache` wraps an LRU but reserves part of its capacity for the predicted next-layer
/// experts. This mirrors the "hiding window" idea in PROBE and the request-level working sets in
/// MoE-Infinity: keep the likely next experts, evict by recency only among the rest.
pub struct PredictiveCache {
    lru: LruCache,
}

impl PredictiveCache {
    pub fn new(capacity: usize, reserved: usize) -> Self {
        Self {
            lru: LruCache::with_protection(capacity, reserved.min(capacity / 2)),
        }
    }

    /// Protect `predicted` before making a decision.
    pub fn protect(&mut self, predicted: &[ExpertId]) {
        for &id in predicted {
            self.lru.observe(id, 0);
        }
    }

    pub fn inner(&self) -> &LruCache {
        &self.lru
    }
}

impl CachePolicy for PredictiveCache {
    fn capacity(&self) -> usize {
        self.lru.capacity()
    }

    fn decide(&mut self, wanted: &[ExpertId], step: u64) -> Decision {
        self.lru.decide(wanted, step)
    }

    fn decide_prefetch(&mut self, wanted: &[ExpertId], step: u64) -> Decision {
        self.lru.decide_prefetch(wanted, step)
    }

    fn observe(&mut self, id: ExpertId, step: u64) {
        self.lru.observe(id, step);
    }

    fn len(&self) -> usize {
        self.lru.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn id(expert: usize) -> ExpertId {
        ExpertId::new(0, expert)
    }

    #[test]
    fn a_full_cache_evicts_one_expert_per_new_arrival() {
        let mut cache = LruCache::with_protection(2, 0);
        let first = cache.decide(&[id(0), id(1)], 0);
        assert!(first.misses.contains(&id(0)));
        assert!(first.misses.contains(&id(1)));
        assert!(first.evictions.is_empty());
        let second = cache.decide(&[id(2)], 1);
        assert_eq!(second.misses, vec![id(2)]);
        assert_eq!(second.evictions.len(), 1);
        assert_eq!(second.evictions[0].1, id(2));
        assert_eq!(cache.len(), 2);
    }

    #[test]
    fn protected_experts_survive_a_burst() {
        let mut cache = LruCache::with_protection(3, 2);
        cache.decide(&[id(0), id(1)], 0);
        let decision = cache.decide(&[id(2), id(3), id(4)], 1);
        // At most one of the two protected experts may be evicted.
        assert!(decision.evictions.iter().filter(|(victim, _)| *victim == id(0) || *victim == id(1)).count() <= 1);
    }

    #[test]
    fn crf_keeps_frequent_expert_over_recent_one() {
        // Expert 0 is used on steps 0..5; expert 1 only once at step 0 but
        // touched most recently. Pure LRU would evict 0 (least recent among
        // the tail is not 1... recency order: [0 touched last, 1 older] --
        // construct instead: touch 1 last so LRU keeps 1, CRF keeps 0).
        let mut cache = CrfCache::with_params(2, 0, 512.0);
        cache.decide(&[id(0), id(1)], 0);
        for step in 1..4 {
            cache.observe(id(0), step);
        }
        cache.observe(id(1), 4);
        let decision = cache.decide(&[id(2)], 5);
        assert_eq!(decision.evictions.len(), 1);
        assert_eq!(decision.evictions[0].0, id(1), "frequent expert 0 must survive");
        assert_eq!(decision.evictions[0].1, id(2));
    }

    #[test]
    fn crf_decayed_frequency_loses_to_fresh_use() {
        // Expert 0 was used 8 times long ago (4000 steps = ~8 half-lives
        // before now, decayed to ~0.03); expert 1 used once recently wins.
        let mut cache = CrfCache::with_params(2, 0, 512.0);
        cache.decide(&[id(0), id(1)], 0);
        for step in 1..9 {
            cache.observe(id(0), step);
        }
        cache.observe(id(1), 4000);
        let decision = cache.decide(&[id(2)], 4001);
        assert_eq!(decision.evictions[0].0, id(0), "decayed expert 0 must be evicted");
    }

    #[test]
    fn crf_decide_folds_duplicates_and_pairs_evictions() {
        let mut cache = CrfCache::with_params(2, 0, 512.0);
        let first = cache.decide(&[id(0), id(0), id(1)], 0);
        assert_eq!(first.misses.len(), 2);
        assert!(first.evictions.is_empty());
        let second = cache.decide(&[id(2)], 1);
        assert_eq!(second.evictions.len(), 1);
        assert_eq!(second.evictions[0].1, id(2));
        assert_eq!(cache.len(), 2);
        // The evicted expert is a miss again next time.
        let third = cache.decide(&[second.evictions[0].0], 2);
        assert!(third.misses.contains(&second.evictions[0].0));
        assert!(third.hits.is_empty());
    }

    #[test]
    fn repeated_experts_in_one_routing_are_folded() {
        let mut cache = LruCache::new(4);
        let decision = cache.decide(&[id(5), id(5), id(6)], 0);
        assert_eq!(decision.misses, vec![id(5), id(6)]);
    }

    #[test]
    fn lru_evicts_oldest_eligible_not_smallest_expert_id() {
        // Touch order is reverse expert order; the oldest eligible expert
        // is 3, while a min-expert-id rule would wrongly pick 1.
        let mut cache = LruCache::with_protection(4, 1);
        cache.decide(&[id(3), id(2), id(1), id(0)], 0);
        let decision = cache.decide(&[id(4)], 1);
        assert_eq!(decision.evictions, vec![(id(3), id(4))]);
    }

    #[test]
    fn lru_duplicate_hit_is_not_a_miss() {
        let mut cache = LruCache::new(4);
        cache.decide(&[id(5)], 0);
        let decision = cache.decide(&[id(5), id(5)], 1);
        assert_eq!(decision.hits, vec![id(5)]);
        assert!(decision.misses.is_empty());
    }

    #[test]
    fn prefetch_decision_does_not_touch_lru_recency() {
        let mut cache = LruCache::with_protection(2, 0);
        cache.decide(&[id(0), id(1)], 0);
        // A predicted hit on 0 must not move it to the MRU end.
        let peek = cache.decide_prefetch(&[id(0)], 1);
        assert_eq!(peek.hits, vec![id(0)]);
        assert!(peek.misses.is_empty() && peek.evictions.is_empty());
        // Admission still bookskeeps: prefetching 2 evicts the oldest (0,
        // proving the hit above did not refresh it).
        let peek = cache.decide_prefetch(&[id(2)], 2);
        assert_eq!(peek.evictions, vec![(id(0), id(2))]);
        assert_eq!(cache.len(), 2);
        let real = cache.decide(&[id(1)], 3);
        assert_eq!(real.hits, vec![id(1)]);
    }

    #[test]
    fn prefetch_decision_does_not_earn_crf_frequency() {
        let mut cache = CrfCache::with_params(2, 0, 512.0);
        cache.decide(&[id(0), id(1)], 0);
        for step in 1..6 {
            cache.observe(id(0), step);
        }
        // Predicted admission of 2 evicts the coldest (1) but earns 2 no
        // frequency: it, not the genuinely hot 0, is the next victim.
        let peek = cache.decide_prefetch(&[id(2)], 6);
        assert_eq!(peek.misses, vec![id(2)]);
        assert_eq!(peek.evictions, vec![(id(1), id(2))]);
        assert_eq!(cache.len(), 2);
        let real = cache.decide(&[id(3)], 7);
        assert_eq!(real.evictions, vec![(id(2), id(3))]);
    }
}
