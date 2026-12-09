//! Model configuration and routing for Qwen3-MoE checkpoints.
//!
//! The numbers here come from `Qwen/Qwen3-30B-A3B`'s `config.json`: 48 layers, hidden size 2048,
//! 128 routed experts, top-8, expert intermediate size 768, 32 query heads, 4 key/value heads and
//! a head dimension of 128. MoE replaces the MLP in every layer. Qwen3-MoE has no shared expert.

use std::collections::HashMap;

/// Qwen3-30B-A3B configuration, read from GGUF metadata with these defaults.
#[derive(Clone, Debug)]
pub struct ModelConfig {
    pub layers: usize,
    pub hidden: usize,
    /// Dense MLP width, unused by Qwen3-30B-A3B (all layers are MoE).
    pub intermediate: usize,
    /// Per-expert FFN width (`moe_intermediate_size`), 768 for Qwen3-30B-A3B.
    pub expert_intermediate: usize,
    pub experts: usize,
    pub experts_per_token: usize,
    pub attention_heads: usize,
    pub key_value_heads: usize,
    pub head_dim: usize,
    pub vocabulary: usize,
    pub context: usize,
}

impl ModelConfig {
    /// `Qwen/Qwen3-30B-A3B` defaults.
    pub fn qwen3_30b_a3b() -> Self {
        Self {
            layers: 48,
            hidden: 2048,
            intermediate: 6144,
            expert_intermediate: 768,
            experts: 128,
            experts_per_token: 8,
            attention_heads: 32,
            key_value_heads: 4,
            head_dim: 128,
            vocabulary: 151936,
            context: 32768,
        }
    }

    /// Override fields from GGUF metadata keys, when present.
    pub fn from_metadata(mut self, metadata: &HashMap<String, u32>) -> Self {
        for (key, target) in [
            ("qwen3.block_count", &mut self.layers),
            ("qwen3.embedding_length", &mut self.hidden),
            ("qwen3.feed_forward_length", &mut self.intermediate),
            ("qwen3.expert_feed_forward_length", &mut self.expert_intermediate),
            ("qwen3.expert_count", &mut self.experts),
            ("qwen3.expert_used_count", &mut self.experts_per_token),
            ("qwen3.attention.head_count", &mut self.attention_heads),
            ("qwen3.attention.head_count_kv", &mut self.key_value_heads),
            ("qwen3.attention.key_length", &mut self.head_dim),
            ("qwen3.vocab_size", &mut self.vocabulary),
        ] {
            if let Some(&value) = metadata.get(key) {
                if value > 0 {
                    *target = value as usize;
                }
            }
        }
        self
    }

    /// Bytes of one expert's three matrices in each quant format, without scales.
    pub fn expert_values(&self) -> usize {
        3 * self.hidden * self.expert_intermediate
    }
}

/// Routing decision for one MoE layer: the chosen experts and their normalized weights.
#[derive(Clone, Debug, PartialEq)]
pub struct Routing {
    pub experts: Vec<usize>,
    pub weights: Vec<f32>,
}

impl Routing {
    pub fn new(experts: Vec<usize>, weights: Vec<f32>) -> Result<Self, String> {
        if experts.len() != weights.len() || experts.is_empty() {
            return Err("routing needs equally many experts and weights".into());
        }
        Ok(Self { experts, weights })
    }

    /// Select the top `k` scores and normalize their weights with a softmax.
    pub fn top_k(scores: &[f32], k: usize) -> Result<Self, String> {
        if k == 0 || k > scores.len() {
            return Err(format!("top-{k} is invalid for {} experts", scores.len()));
        }
        let mut order: Vec<usize> = (0..scores.len()).collect();
        order.sort_by(|&left, &right| {
            scores[right]
                .total_cmp(&scores[left])
                .then_with(|| left.cmp(&right))
        });
        order.truncate(k);
        let max = scores[order[0]];
        let exps: Vec<f32> = order.iter().map(|&index| (scores[index] - max).exp()).collect();
        let total: f32 = exps.iter().sum();
        let weights = exps.into_iter().map(|value| value / total).collect();
        Ok(Self::new(order, weights)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn top_k_selects_the_largest_scores_in_order() {
        let routing = Routing::top_k(&[0.1, 0.9, -0.2, 0.5], 2).unwrap();
        assert_eq!(routing.experts, vec![1, 3]);
        assert!(routing.weights[0] > routing.weights[1]);
        assert!((routing.weights.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn metadata_overrides_defaults() {
        let mut values = HashMap::new();
        values.insert("qwen3.block_count".to_owned(), 12);
        values.insert("qwen3.expert_used_count".to_owned(), 4);
        let config = ModelConfig::qwen3_30b_a3b().from_metadata(&values);
        assert_eq!(config.layers, 12);
        assert_eq!(config.experts_per_token, 4);
        assert_eq!(config.hidden, 2048);
    }
}
