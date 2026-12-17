//! Minimal EdgeIn-Omni-2B Thinker text path on the mmh3 base.
//!
//! EdgeIn's Thinker is a plain 24-layer Qwen3.5 hybrid (linear-attention +
//! full-attention), i.e. the same per-layer math already implemented in
//! `lm_metal`. Unlike the ACE Music LM it has *no* looped visits and no
//! learned loop-injection boundary. This module wires the plain stack and a
//! small greedy text generator so the checkpoint can be smoke-tested on an
//! Apple Silicon Mac before the multimodal/full-duplex paths are ported.

use crate::config::{LmTextConfig, read_json};
use crate::cpu_ops::softmax_in_place;
use crate::lm_metal::LmMetal;
use crate::lm_weights::LmWeights;
use mmh3_core::json::Value;
use mmh3_metal::Device;
use std::path::Path;

const PREFILL_BLOCK: usize = 64;
/// Tensor-name prefix used by the released EdgeIn checkpoint.
pub const WEIGHT_PREFIX: &str = "thinker.";

/// Load the `text_config` out of an EdgeIn `config.json`.
pub fn load_text_config(path: &Path) -> Result<LmTextConfig, String> {
    let root = read_json(path)?;
    let thinker = root
        .get("thinker_config")
        .ok_or("config.json: no thinker_config")?;
    LmTextConfig::parse(thinker)
}

fn field_u64(v: &Value, key: &str) -> Option<u64> {
    v.get(key).and_then(Value::as_u64)
}

/// Stop token ids from EdgeIn's generation_config/config.
pub fn stop_ids(config_path: &Path, generation_path: &Path) -> Vec<u64> {
    let mut ids = Vec::new();
    for path in [generation_path, config_path] {
        if let Ok(root) = read_json(path) {
            if let Some(value) = root.get("eos_token_id") {
                match value {
                    Value::Number(_) => {
                        if let Some(id) = field_u64(&root, "eos_token_id") {
                            ids.push(id);
                        }
                    }
                    Value::Array(values) => {
                        for value in values {
                            if let Some(id) = value.as_u64() {
                                ids.push(id);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    ids.dedup();
    ids
}

/// Render a minimal ChatML prompt matching the released chat template
/// (default, thinking disabled: `<think>\n\n</think>\n\n`).
pub fn chat_prompt(user: &str, system: Option<&str>) -> String {
    let mut s = String::new();
    if let Some(system) = system {
        s.push_str("<|im_start|>system\n");
        s.push_str(system.trim());
        s.push_str("<|im_end|>\n");
    }
    s.push_str("<|im_start|>user\n");
    s.push_str(user.trim());
    s.push_str("<|im_end|>\n");
    s.push_str("<|im_start|>assistant\n<think>\n\n</think>\n\n");
    s
}

/// A plain, single-stream decoder over the EdgeIn Thinker checkpoint,
/// using the Metal Q8_0 path (one command buffer per token).
pub struct EdgeInThinker {
    lm: LmMetal,
    block_prefill: bool,
    position: usize,
}

impl EdgeInThinker {
    pub fn open(weights_path: &Path, cfg: LmTextConfig) -> Result<Self, String> {
        let validate = LmWeights::open_with_prefix(weights_path, WEIGHT_PREFIX)?;
        if !validate.has("model.language_model.embed_tokens.weight") {
            return Err(format!(
                "missing {WEIGHT_PREFIX}model.language_model.embed_tokens.weight"
            ));
        }
        let device = Device::new().map_err(|e| e.to_string())?;
        let lm = LmMetal::open_plain(device, weights_path, cfg, WEIGHT_PREFIX)
            .map_err(|e| e.to_string())?;
        Ok(Self {
            lm,
            block_prefill: true,
            position: 0,
        })
    }

    /// Disable batched prefill to compare against single-token decode.
    pub fn set_block_prefill(&mut self, enabled: bool) {
        self.block_prefill = enabled;
    }

    pub fn reset(&mut self) {
        self.lm.reset();
        self.position = 0;
    }

    /// Pre-upload the Q8_0 embedding table so the first generated token is
    /// not charged for the one-time ~540 MB quantization/upload.
    pub fn prime(&mut self) -> Result<(), String> {
        self.lm.prime_embed()
    }

    /// Run one token through 24 layers and return final-normed hidden state.
    pub fn forward(&mut self, token: u64) -> Result<Vec<f32>, String> {
        let hidden = self.lm.forward_hidden(self.position, token)?;
        self.position += 1;
        Ok(hidden)
    }

    /// Logits over the tied vocabulary for a final hidden state.
    pub fn logits(&self, hidden: &[f32]) -> Result<Vec<f32>, String> {
        self.lm.logits(hidden)
    }

    fn prefill(&mut self, ids: &[u64]) -> Result<Vec<f32>, String> {
        let mut hidden = None;
        let size = if self.block_prefill { PREFILL_BLOCK } else { 1 };
        for chunk in ids.chunks(size) {
            if let [token] = chunk {
                hidden = Some(self.forward(*token)?);
            } else {
                let (mut rows, _) = self.lm.forward_block(self.position, chunk, &[])?;
                self.position += chunk.len();
                hidden = rows.pop();
            }
        }
        hidden.ok_or_else(|| "empty prompt".into())
    }

    /// Greedy generation. Prefills `prompt_ids`, then generates up to
    /// `max_new` tokens, stopping on any id in `stops`. The last sampled
    /// token is returned without running an unused forward pass.
    pub fn generate_greedy(
        &mut self,
        prompt_ids: &[u64],
        max_new: usize,
        stops: &[u64],
    ) -> Result<Vec<u64>, String> {
        self.reset();
        let start = std::time::Instant::now();
        let mut hidden = self.prefill(prompt_ids)?;
        let mode = if self.block_prefill && prompt_ids.len() > 1 {
            "block"
        } else {
            "sequential"
        };
        eprintln!(
            "prefill ({mode}): {} tokens in {:.3}s",
            prompt_ids.len(),
            start.elapsed().as_secs_f64()
        );
        let mut out = Vec::new();
        let mut forward_ns = 0u128;
        let mut logits_ns = 0u128;
        let mut argmax_ns = 0u128;
        for step in 0..max_new {
            let t = std::time::Instant::now();
            let logits = self.logits(&hidden)?;
            let lt = t.elapsed().as_nanos();
            let t = std::time::Instant::now();
            let token = argmax(&logits);
            let argmax_time = t.elapsed().as_nanos();
            if step == 0 {
                eprintln!(
                    "first logits: {:.3}s, first token in {:.3}s",
                    lt as f64 / 1e9,
                    start.elapsed().as_secs_f64()
                );
            } else {
                logits_ns += lt;
                argmax_ns += argmax_time;
            }
            out.push(token);
            if stops.contains(&token) || out.len() == max_new {
                break;
            }
            let t = std::time::Instant::now();
            hidden = self.forward(token)?;
            forward_ns += t.elapsed().as_nanos();
        }
        let steady = out.len().saturating_sub(1);
        if steady == 0 {
            return Ok(out);
        }
        eprintln!(
            "timing (steady {} steps): logits {:.3}s ({:.0}ms/t), forward {:.3}s ({:.0}ms/t), argmax {:.3}s ({:.1}ms/t)",
            steady,
            logits_ns as f64 / 1e9,
            logits_ns as f64 / 1e9 / steady as f64 * 1e3,
            forward_ns as f64 / 1e9,
            forward_ns as f64 / 1e9 / steady as f64 * 1e3,
            argmax_ns as f64 / 1e9,
            argmax_ns as f64 / 1e9 / steady as f64 * 1e3,
        );
        Ok(out)
    }
}

fn argmax(values: &[f32]) -> u64 {
    let mut best = 0usize;
    let mut best_value = f32::NEG_INFINITY;
    for (i, &v) in values.iter().enumerate() {
        if v > best_value {
            best_value = v;
            best = i;
        }
    }
    best as u64
}

/// Top-k token ids and probabilities from a logits vector; useful for
/// smoke tests that compare against the official runtime.
pub fn top_k(logits: &[f32], k: usize) -> Vec<(usize, f32)> {
    let mut probs = logits.to_vec();
    softmax_in_place(&mut probs);
    let mut indexed: Vec<(usize, f32)> = probs.into_iter().enumerate().collect();
    indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    indexed.truncate(k);
    indexed
}
