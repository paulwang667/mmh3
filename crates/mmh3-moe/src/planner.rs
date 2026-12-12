//! Memory budgeting for a target device.
//!
//! The question this answers is concrete: for a Qwen3-30B-A3B GGUF and a device with `budget`
//! bytes of fast memory, how many expert slots fit, and will the streaming engine keep up?
//!
//! The non-expert weights (embeddings, attention, router, norms) and the KV cache must stay
//! resident; the remaining memory is the expert arena. Each slot holds one expert's gate, up and
//! down matrices. This mirrors llama.cpp's `--moe-cache-mib` sizing, where a slot is
//! `nb[2]` bytes per expert tensor.

use crate::dequant::Quant;
use crate::model::ModelConfig;

/// Byte counts for one component of the resident working set.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Footprint {
    pub embeddings: usize,
    pub attention: usize,
    pub routers: usize,
    pub norms: usize,
    pub kv_cache: usize,
    pub expert_slot: usize,
}

impl Footprint {
    /// Estimate a model's footprint from its config and quant.
    ///
    /// Router matrices stay F32 (llama.cpp excludes `ffn_gate_inp.weight` from quantization).
    /// Attention is quantized; KV cache is F16 unless the caller overrides `kv_bytes_per_token`.
    pub fn estimate(config: &ModelConfig, quant: Quant) -> Self {
        let bytes_per_value = match quant {
            Quant::F32 => 4,
            Quant::F16 | Quant::Bf16 => 2,
            Quant::Q4K | Quant::IQ4Nl => 9,   // 4.5 bpw (IQ4_NL: 18 bytes / 32 values)
            Quant::Q5K => 6,                 // 5.5 bpw -> ~6 bits per value
            Quant::Q6K => 7,                 // 6.5625 bpw -> ~7 bits per value
            Quant::Q8_0 => 9,                // 8 bpw + f16 scale per 32 values
        };
        // Use exact block math for quantized matrices.
        let qsize = |values: usize| -> usize {
            match quant {
                Quant::Q4K => values.div_ceil(256) * 144,
                Quant::Q5K => values.div_ceil(256) * 176,
                Quant::Q6K => values.div_ceil(256) * 210,
                Quant::Q8_0 => values.div_ceil(32) * 34,
                Quant::IQ4Nl => values.div_ceil(32) * 18,
                Quant::F16 | Quant::Bf16 => values * 2,
                Quant::F32 => values * 4,
            }
        };
        let _ = bytes_per_value;
        let head_width = config.key_value_heads * config.head_dim;
        let query_width = config.attention_heads * config.head_dim;
        let attention_per_layer = qsize(query_width * config.hidden)   // q
            + qsize(head_width * config.hidden) * 2                    // k, v
            + qsize(config.hidden * query_width)                       // o
            + qsize(config.hidden) * 2;                                // q/k norm
        let embeddings = qsize(config.vocabulary * config.hidden) * 2; // embed + lm head
        let routers = config.layers * config.experts * config.hidden * 4; // F32
        let norms = config.layers * config.hidden * 4;
        // KV: layers * 2 (K,V) * kv_heads * head_dim * bytes
        let kv_per_token = config.layers * 2 * head_width * 2;
        let expert_slot = 3 * qsize(config.hidden * config.expert_intermediate);
        Self {
            embeddings,
            attention: attention_per_layer * config.layers,
            routers,
            norms,
            kv_cache: kv_per_token,
            expert_slot,
        }
    }

    /// Resident bytes excluding the expert arena.
    pub fn resident(&self, tokens: usize) -> usize {
        self.embeddings + self.attention + self.routers + self.norms + self.kv_cache * tokens
    }

    /// Human-readable MiB of one expert slot.
    pub fn slot_mib(&self) -> f64 {
        self.expert_slot as f64 / (1 << 20) as f64
    }
}

/// The result of budgeting a device.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    /// Bytes available for the expert arena after resident weights and KV.
    pub arena_bytes: usize,
    /// Number of expert slots that fit in the arena.
    pub slots: usize,
    /// Total fast memory used.
    pub used: usize,
    /// Budget given to the planner.
    pub budget: usize,
}

impl Plan {
    /// Fraction of fast memory used.
    pub fn utilization(&self) -> f64 {
        self.used as f64 / self.budget as f64
    }

    /// Whether the plan is viable: at least one slot per MoE layer.
    pub fn viable(&self, layers: usize) -> bool {
        self.slots >= layers
    }
}

/// Plan the expert arena for a device budget.
pub fn plan(
    config: &ModelConfig,
    quant: Quant,
    budget: usize,
    context_tokens: usize,
    headroom: usize,
) -> Plan {
    let footprint = Footprint::estimate(config, quant);
    let resident = footprint.resident(context_tokens) + headroom;
    let arena = budget.saturating_sub(resident);
    let slots = arena / footprint.expert_slot.max(1);
    Plan {
        arena_bytes: arena,
        slots,
        used: resident + slots * footprint.expert_slot,
        budget,
    }
}

/// Describe a plan in one line, for the CLI and logs.
pub fn describe(config: &ModelConfig, quant: Quant, plan: &Plan, context_tokens: usize) -> String {
    let footprint = Footprint::estimate(config, quant);
    format!(
        "{quant:?}: resident {:.2} GiB (incl. {context_tokens} tokens of KV), slot {:.2} MiB, \
         arena {:.2} GiB -> {} slots ({:.1} per layer), {}",
        footprint.resident(context_tokens) as f64 / (1 << 30) as f64,
        footprint.slot_mib(),
        plan.arena_bytes as f64 / (1 << 30) as f64,
        plan.slots,
        plan.slots as f64 / config.layers as f64,
        if plan.viable(config.layers) { "viable" } else { "too few slots" },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: usize = 1 << 30;

    #[test]
    fn a_q4_k_expert_slot_is_about_2_5_mib() {
        let config = ModelConfig::qwen3_30b_a3b();
        let footprint = Footprint::estimate(&config, Quant::Q4K);
        // 3 * 2048 * 768 / 256 * 144 = 2,654,208 bytes = 2.53 MiB.
        assert_eq!(footprint.expert_slot, 3 * (2048 * 768 / 256) * 144);
        assert_eq!(config.expert_intermediate, 768);
        assert!((footprint.slot_mib() - 2.53).abs() < 0.01);
    }

    #[test]
    fn q6_k_slots_are_larger_than_q4_k() {
        let config = ModelConfig::qwen3_30b_a3b();
        let q4 = Footprint::estimate(&config, Quant::Q4K).expert_slot;
        let q6 = Footprint::estimate(&config, Quant::Q6K).expert_slot;
        assert!(q6 > q4);
    }

    #[test]
    fn an_8_gib_budget_has_room_for_experts_at_short_context() {
        let config = ModelConfig::qwen3_30b_a3b();
        let plan = plan(&config, Quant::Q4K, 8 * GIB, 2048, 512 << 20);
        assert!(plan.used <= plan.budget);
        assert!(plan.slots > config.layers, "at least one slot per layer");
    }

    #[test]
    fn a_long_context_shrinks_the_arena() {
        let config = ModelConfig::qwen3_30b_a3b();
        let short = plan(&config, Quant::Q4K, 8 * GIB, 2048, 512 << 20);
        let long = plan(&config, Quant::Q4K, 8 * GIB, 32768, 512 << 20);
        assert!(long.slots < short.slots);
    }

    #[test]
    fn a_tiny_budget_has_no_slots() {
        let config = ModelConfig::qwen3_30b_a3b();
        let plan = plan(&config, Quant::Q4K, 256 << 20, 2048, 0);
        assert_eq!(plan.slots, 0);
        assert!(!plan.viable(config.layers));
    }
}
