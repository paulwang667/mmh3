//! Model configuration and routing for Qwen3/Qwen4 MoE checkpoints.
//!
//! Qwen3-MoE numbers come from `Qwen/Qwen3-30B-A3B`'s `config.json`: 48 layers, hidden size 2048,
//! 128 routed experts, top-8, expert intermediate size 768, 32 query heads, 4 key/value heads and
//! a head dimension of 128. Qwen3-MoE has no shared expert.
//!
//! Qwen4-35B-A3B (`qwen4exp` in llama.cpp) is a hybrid model: 40 layers, hidden 2048, 16 query
//! heads with 2 KV heads (head dim 256), 256 routed experts, top-8, 10 full-attention layers and
//! 30 GatedDeltaNet SSM layers, Hyper-Connections residual streams, a QSA indexer, PLE n-gram
//! embeddings and a sigmoid-gated shared expert. The keys mirror the GGUF metadata written by
//! llama.cpp's converter (MIT), ported with attribution.

use crate::gguf::{GgufSet, Value};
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

/// Qwen4-35B-A3B (`qwen4exp`) configuration, read from GGUF metadata.
///
/// The model is hybrid: a layer is either full attention (every `full_attention_interval` layers)
/// or a GatedDeltaNet SSM layer. Both are wrapped in Hyper-Connections with four residual streams.
#[derive(Clone, Debug)]
pub struct Qwen4Config {
    pub layers: usize,
    pub hidden: usize,
    pub expert_intermediate: usize,
    pub shared_intermediate: usize,
    pub experts: usize,
    pub experts_per_token: usize,
    pub attention_heads: usize,
    pub key_value_heads: usize,
    /// Full attention value/key head dimension (256).
    pub head_dim: usize,
    /// Number of rotary dimensions per head (64, i.e. `partial_rotary_factor=0.25`).
    pub rope_dim: usize,
    pub rope_sections: Vec<usize>,
    pub rope_theta: f32,
    pub rms_eps: f32,
    pub context: usize,
    pub vocabulary: usize,
    /// True for a GatedDeltaNet SSM layer, false for full attention (one entry per layer).
    pub recurrent: Vec<bool>,
    /// Compression ratio per layer: 4 on full-attention (QSA) layers, 0 otherwise.
    pub compress_ratios: Vec<i32>,
    pub full_attention_interval: usize,
    /// Hyper-Connections: number of residual streams (4) and low-rank width (256).
    pub hc_streams: usize,
    pub hc_low_rank: usize,
    /// QSA indexer: heads, key length and number of selected KV positions.
    pub indexer_heads: usize,
    pub indexer_key_length: usize,
    pub indexer_top_k: usize,
    /// GatedDeltaNet SSM shape.
    pub ssm_conv_kernel: usize,
    pub ssm_state_size: usize,
    pub ssm_heads: usize,
    pub ssm_time_step_rank: usize,
    pub ssm_inner_size: usize,
    /// PLE (n-gram embedding) injection layers (0-based), n-gram constants, and hash tables.
    pub ple_layers: Vec<usize>,
    pub ple_ngram_size: usize,
    pub ple_heads_per_ngram: usize,
    pub ple_conv_kernel: usize,
    pub ple_eos_token: usize,
    pub ple_per_layer_input: usize,
    pub ple_multipliers: Vec<u64>,
    pub ple_head_offsets: Vec<u64>,
    pub ple_head_vocab_sizes: Vec<u64>,
}

impl Qwen4Config {
    /// Read every `qwen4exp.*` key from the first shard's metadata.
    pub fn from_gguf(set: &GgufSet) -> Result<Self, String> {
        let number = |key: &str| -> Result<usize, String> {
            set.number(key).map(|v| v as usize).ok_or_else(|| format!("missing GGUF key {key}"))
        };
        let array_u64 = |key: &str| -> Result<Vec<u64>, String> {
            set.array(key).and_then(Value::as_u64_array)
                .ok_or_else(|| format!("missing or invalid GGUF array {key}"))
        };
        let float = |key: &str, default: f32| -> f32 {
            match set.array(key) {
                Some(Value::F32(v)) => *v,
                Some(Value::F64(v)) if *v != 0.0 => *v as f32,
                Some(Value::U32(v)) => f32::from_bits(*v),
                _ => default,
            }
        };
        let block_count = number("qwen4exp.block_count")?;
        // UD quants embed the MTP (nextn) block in the main file:
        // block_count includes it (41 = 40 trunk + 1 MTP), and the
        // recurrent/compress arrays carry entries for every block. The
        // trunk is the first `layers` blocks; the trailing nextn blocks
        // are not trunk layers.
        let nextn_layers = number("qwen4exp.nextn_predict_layers").unwrap_or(0);
        let layers = block_count.saturating_sub(nextn_layers).max(1);
        let recurrent_bools: Vec<bool> = set.array("qwen4exp.attention.recurrent_layers")
            .and_then(Value::as_bool_array)
            .ok_or("missing qwen4exp.attention.recurrent_layers")?
            .into_iter().take(layers).collect();
        let compress: Vec<i32> = match set.array("qwen4exp.attention.compress_ratios") {
            Some(Value::ArrayI32(v)) => v.iter().copied().take(layers).collect(),
            Some(v) => v.as_u64_array().unwrap_or_default().into_iter().map(|x| x as i32).take(layers).collect(),
            None => return Err("missing qwen4exp.attention.compress_ratios".into()),
        };
        let rope_sections = array_u64("qwen4exp.rope.dimension_sections")?
            .into_iter().map(|v| v as usize).collect();
        let ple_layers = array_u64("qwen4exp.ple.layers")?
            .into_iter().map(|v| v as usize).collect();
        let config = Self {
            layers,
            hidden: number("qwen4exp.embedding_length")?,
            expert_intermediate: number("qwen4exp.expert_feed_forward_length")?,
            shared_intermediate: number("qwen4exp.expert_shared_feed_forward_length")?,
            experts: number("qwen4exp.expert_count")?,
            experts_per_token: number("qwen4exp.expert_used_count")?,
            attention_heads: number("qwen4exp.attention.head_count")?,
            key_value_heads: number("qwen4exp.attention.head_count_kv")?,
            head_dim: number("qwen4exp.attention.key_length")?,
            rope_dim: number("qwen4exp.rope.dimension_count")?,
            rope_sections,
            rope_theta: float("qwen4exp.rope.freq_base", 1e7),
            rms_eps: float("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6),
            context: number("qwen4exp.context_length")?,
            vocabulary: number("qwen4exp.vocab_size").unwrap_or(248_320),
            recurrent: recurrent_bools,
            compress_ratios: compress,
            full_attention_interval: number("qwen4exp.full_attention_interval")?,
            hc_streams: number("qwen4exp.hyper_connection.count")?,
            hc_low_rank: number("qwen4exp.hyper_connection.low_rank")?,
            indexer_heads: number("qwen4exp.attention.indexer.head_count")?,
            indexer_key_length: number("qwen4exp.attention.indexer.key_length")?,
            indexer_top_k: number("qwen4exp.attention.indexer.top_k")?,
            ssm_conv_kernel: number("qwen4exp.ssm.conv_kernel")?,
            ssm_state_size: number("qwen4exp.ssm.state_size")?,
            ssm_heads: number("qwen4exp.ssm.group_count")?,
            ssm_time_step_rank: number("qwen4exp.ssm.time_step_rank")?,
            ssm_inner_size: number("qwen4exp.ssm.inner_size")?,
            ple_layers,
            ple_ngram_size: number("qwen4exp.ple.ngram_size")?,
            ple_heads_per_ngram: number("qwen4exp.ple.heads_per_ngram")?,
            ple_conv_kernel: number("qwen4exp.ple.conv_kernel")?,
            ple_eos_token: number("qwen4exp.ple.eos_token_id")?,
            ple_per_layer_input: number("qwen4exp.embedding_length_per_layer_input")?,
            ple_multipliers: array_u64("qwen4exp.ple.layer_multipliers")?,
            ple_head_offsets: array_u64("qwen4exp.ple.head_offsets")?,
            ple_head_vocab_sizes: array_u64("qwen4exp.ple.head_vocab_sizes")?,
        };
        if config.recurrent.len() != layers || config.compress_ratios.len() != layers {
            return Err("attention layer arrays do not match block_count".into());
        }
        Ok(config)
    }

    /// Number of PLE hash heads: `(ngram_size - 1) * heads_per_ngram` (16 for this model).
    pub fn ple_heads(&self) -> usize {
        self.ple_ngram_size.saturating_sub(1) * self.ple_heads_per_ngram
    }

    /// Total PLE embedding-table rows (sum of the per-head prime vocab sizes).
    pub fn ple_vocab_rows(&self) -> u64 {
        self.ple_head_vocab_sizes.iter().sum()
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
