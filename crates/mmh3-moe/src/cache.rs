//! Resident-expert policies.
//!
//! `mmh3`'s `give_up_order` spreads layer units out so that reads overlap with compute, but an
//! expert cache must instead decide *which* experts are worth keeping. An MoE layer activates only
//! `top-k` of `E` experts; with 128 experts and top-8, a cache holding 16 slots covers a large
//! fraction of a conversation's activations because routing is skewed within a request (the
//! MoE-Infinity and DeimosStream results quoted in the project brief).

use crate::expert::ExpertId;
use std::collections::{HashSet, VecDeque};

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
            if seen.insert(id) && self.resident.contains(&id) {
                hits.push(id);
                self.touch(id);
            } else if seen.contains(&id) {
                // A repeated expert in one routing set is still a hit if already resident;
                // otherwise the duplicate request is folded into the first miss.
                if !misses.contains(&id) {
                    misses.push(id);
                }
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

    fn observe(&mut self, id: ExpertId, _step: u64) {
        self.touch(id);
    }

    fn len(&self) -> usize {
        self.resident.len()
    }
}

impl LruCache {
    /// Choose a victim outside the protected prefix.
    fn evict(&mut self) -> Option<ExpertId> {
        let protected = self.protected;
        if self.recency.len() <= protected {
            return None;
        }
        let index = self
            .recency
            .iter()
            .take(self.recency.len() - protected)
            .enumerate()
            .min_by_key(|&(index, id)| (id.expert, index))
            .map(|(index, _)| index)?;
        let id = self.recency.remove(index)?;
        self.resident.remove(&id);
        Some(id)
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
    fn repeated_experts_in_one_routing_are_folded() {
        let mut cache = LruCache::new(4);
        let decision = cache.decide(&[id(5), id(5), id(6)], 0);
        assert_eq!(decision.misses, vec![id(5), id(6)]);
    }
}
