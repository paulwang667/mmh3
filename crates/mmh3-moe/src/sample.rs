//! Sampling from logits, with temperature, top-k and top-p (nucleus) filtering.

use std::collections::HashSet;

/// Sampling settings. Defaults follow Qwen3's chat recommendation: temperature 1.0, top-k 20,
/// top-p 0.95.
#[derive(Clone, Debug, PartialEq)]
pub struct Sampler {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub seed: u64,
}

impl Default for Sampler {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_k: 20,
            top_p: 0.95,
            seed: 0,
        }
    }
}

impl Sampler {
    /// Greedy sampling: always pick the highest logit.
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_k: 1,
            top_p: 1.0,
            seed: 0,
        }
    }

    /// Sample one token. `state` is mutated so a caller can keep drawing from the same stream.
    pub fn sample(&self, logits: &[f32], state: &mut u64) -> usize {
        if self.temperature <= 0.0 || self.top_k == 1 {
            return argmax(logits);
        }
        let mut candidates: Vec<(usize, f32)> = logits
            .iter()
            .enumerate()
            .map(|(index, &logit)| (index, logit / self.temperature))
            .collect();
        candidates.sort_by(|a, b| b.1.total_cmp(&a.1));
        if self.top_k > 0 && self.top_k < candidates.len() {
            candidates.truncate(self.top_k);
        }
        if self.top_p < 1.0 {
            let max = candidates[0].1;
            let probabilities: Vec<f32> = candidates
                .iter()
                .map(|(_, value)| (*value - max).exp())
                .collect();
            let total: f32 = probabilities.iter().sum();
            let mut cumulative = 0.0;
            let mut keep = candidates.len();
            for (index, &probability) in probabilities.iter().enumerate() {
                cumulative += probability / total;
                if cumulative >= self.top_p {
                    keep = index + 1;
                    break;
                }
            }
            candidates.truncate(keep);
        }
        let max = candidates[0].1;
        let weights: Vec<f32> = candidates
            .iter()
            .map(|(_, value)| (*value - max).exp())
            .collect();
        let total: f32 = weights.iter().sum();
        let threshold = random_f32(state) * total;
        let mut cumulative = 0.0;
        for (index, &weight) in weights.iter().enumerate() {
            cumulative += weight;
            if cumulative >= threshold {
                return candidates[index].0;
            }
        }
        candidates.last().map(|(index, _)| *index).unwrap_or_else(|| argmax(logits))
    }
}

/// xorshift64* PRNG, so sampling is reproducible without a dependency.
fn random_f32(state: &mut u64) -> f32 {
    let mut value = *state;
    value ^= value >> 12;
    value ^= value << 25;
    value ^= value >> 27;
    *state = value;
    let bits = value.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40;
    bits as f32 / (1u64 << 24) as f32
}

fn argmax(values: &[f32]) -> usize {
    values
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(index, _)| index)
        .unwrap_or(0)
}

/// Decode a token id, applying a simple stop-token set.
pub fn stopped(token: usize, stop: &HashSet<usize>) -> bool {
    stop.contains(&token)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_picks_the_largest_logit() {
        assert_eq!(Sampler::greedy().sample(&[0.1, 2.0, -1.0], &mut 0), 1);
    }

    #[test]
    fn top_k_restricts_the_candidates() {
        let sampler = Sampler {
            temperature: 1.0,
            top_k: 1,
            top_p: 1.0,
            seed: 0,
        };
        let mut state = 0;
        for _ in 0..10 {
            assert_eq!(sampler.sample(&[1.0, 5.0, 2.0], &mut state), 1);
        }
    }

    #[test]
    fn sampling_is_reproducible() {
        let sampler = Sampler::default();
        let mut a = 42;
        let mut b = 42;
        let logits: Vec<f32> = (0..100).map(|index| index as f32 * 0.01).collect();
        for _ in 0..20 {
            assert_eq!(sampler.sample(&logits, &mut a), sampler.sample(&logits, &mut b));
        }
    }
}
