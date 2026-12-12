//! CPU reference decoder for Qwen3-MoE.
//!
//! Simple and correct rather than fast. It implements one forward pass over a sequence of tokens,
//! with the routed experts supplied by an [`crate::stream::ExpertStream`]. The decoder owns the
//! attention KV cache and the non-expert weights; experts are read per layer and per token as the
//! router selects them.
//!
//! The layer follows `transformers.models.qwen3_moe`:
//!
//! ```text
//! h = x + attn(rmsnorm(x, input_layernorm))
//! h = h + moe(rmsnorm(h, post_attention_layernorm))
//! ```
//!
//! with GQA, QK-Norm, RoPE and top-8 softmax routing over 128 experts.

use crate::device::{CpuDevice, Device};
use crate::expert::{ExpertId, Matrix};
use crate::model::{ModelConfig, Routing};
use crate::stream::ExpertStream;
use crate::weights::Weights;

/// Errors from the decoder.
#[derive(Clone, Debug, PartialEq)]
pub enum DecodeError {
    Missing(String),
    Shape(String),
    Stream(String),
}

impl From<String> for DecodeError {
    fn from(message: String) -> Self {
        Self::Missing(message)
    }
}

impl std::fmt::Display for DecodeError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Missing(message) => write!(formatter, "missing weight: {message}"),
            Self::Shape(message) => write!(formatter, "shape error: {message}"),
            Self::Stream(message) => write!(formatter, "expert stream: {message}"),
        }
    }
}

/// Per-layer KV cache. Each entry holds `[head, dim]` for one token.
#[derive(Clone, Debug, Default)]
struct LayerCache {
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
}

/// A decoder over a Qwen3-MoE checkpoint, generic over the expert device.
///
/// The decoder itself runs on the CPU: it owns the attention KV cache, the
/// non-expert weights, and the expert math. The [`Device`] only supplies the
/// routed experts, so the same decoder drives the CPU reference, the Metal
/// unified-memory device, or the CUDA device unchanged.
pub struct Decoder<'a, D: Device = CpuDevice> {
    config: ModelConfig,
    weights: Weights,
    stream: ExpertStream<'a, crate::cache::LruCache, D>,
    cache: Vec<LayerCache>,
    rope_sin: Vec<f32>,
    rope_cos: Vec<f32>,
}

/// The stream type the reference decoder uses.
pub type RefStream<'a> = ExpertStream<'a, crate::cache::LruCache, CpuDevice>;

/// The reference decoder over the CPU device.
pub type RefDecoder<'a> = Decoder<'a, CpuDevice>;

impl<'a, D: Device> Decoder<'a, D> {
    /// Build a decoder from loaded weights and an expert stream.
    pub fn new(config: ModelConfig, weights: Weights, stream: ExpertStream<'a, crate::cache::LruCache, D>) -> Self {
        let layers = config.layers;
        let (sin, cos) = Self::rope_tables(config.head_dim, config.context);
        Self {
            config,
            weights,
            stream,
            cache: vec![LayerCache::default(); layers],
            rope_sin: sin,
            rope_cos: cos,
        }
    }

    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    pub fn stream(&self) -> &ExpertStream<'a, crate::cache::LruCache, D> {
        &self.stream
    }

    pub fn stream_mut(&mut self) -> &mut ExpertStream<'a, crate::cache::LruCache, D> {
        &mut self.stream
    }

    /// RoPE tables for positions up to `context`, using θ = 1e6 as in Qwen3.
    fn rope_tables(head_dim: usize, context: usize) -> (Vec<f32>, Vec<f32>) {
        let half = head_dim / 2;
        let mut sin = vec![0f32; context * half];
        let mut cos = vec![0f32; context * half];
        for position in 0..context {
            for pair in 0..half {
                let exponent = (2 * pair) as f32 / head_dim as f32;
                let angle = position as f32 / 1e6f32.powf(exponent);
                sin[position * half + pair] = angle.sin();
                cos[position * half + pair] = angle.cos();
            }
        }
        (sin, cos)
    }

    /// Decode one token at `position`, returning logits of shape `[vocabulary]`.
    pub fn forward(&mut self, token: usize, position: usize) -> Result<Vec<f32>, DecodeError> {
        let (context_size, width, vocabulary, layers) = (
            self.config.context,
            self.config.hidden,
            self.config.vocabulary,
            self.config.layers,
        );
        if position >= context_size {
            return Err(DecodeError::Shape(format!(
                "position {position} exceeds the context {context_size}"
            )));
        }
        let embedding = self.weights.get("token_embd.weight")?;
        if embedding.len() % width != 0 {
            return Err(DecodeError::Shape("the embedding is not [vocabulary, hidden]".into()));
        }
        if token * width + width > embedding.len() {
            return Err(DecodeError::Shape(format!("token {token} is out of range")));
        }
        let mut hidden = embedding[token * width..(token + 1) * width].to_vec();

        for layer in 0..layers {
            let attended = self.attention(layer, &hidden, position)?;
            // Residual lookahead: predict the next layer's experts from this
            // post-attention state and prefetch them while this layer's MoE
            // computes. A wrong guess degrades to the synchronous read inside
            // `moe`; the output never depends on the prediction.
            if layer + 1 < layers {
                self.lookahead(layer + 1, &attended)?;
            }
            hidden = self.moe(layer, &attended)?;
        }

        let final_norm = self.weights.get("output_norm.weight")?;
        rms_norm(&mut hidden, final_norm, 1e-5);
        let head = self.weights.get("output.weight")?;
        matvec(head, &hidden, vocabulary, width)
    }

    /// Predict layer `layer`'s experts from the hidden state that precedes it and
    /// prefetch them into the arena.
    ///
    /// A no-op when the stream has no predictor, prediction is disabled, or the
    /// checkpoint lacks the layer's router weights. Prediction only hides latency:
    /// the real router still decides at [`ExpertStream::enter`] time.
    fn lookahead(&mut self, layer: usize, state: &[f32]) -> Result<(), DecodeError> {
        let ids = self.stream.predict(layer, state, self.config.experts_per_token);
        if ids.is_empty() {
            return Ok(());
        }
        self.stream.prefetch(&ids).map_err(DecodeError::from)?;
        Ok(())
    }

    /// Reset the KV cache, for a new generation.
    pub fn reset(&mut self) {
        for layer in &mut self.cache {
            layer.keys.clear();
            layer.values.clear();
        }
    }

    /// One Qwen3 attention layer with GQA and QK-Norm.
    fn attention(&mut self, layer: usize, input: &[f32], position: usize) -> Result<Vec<f32>, DecodeError> {
        let config = &self.config;
        let prefix = format!("blk.{layer}");
        let norm = self.weights.first(&[
            &format!("{prefix}.attn_norm.weight"),
            &format!("{prefix}.attn_norm"),
        ])?;
        let mut x = input.to_vec();
        rms_norm(&mut x, norm, 1e-5);

        let query_width = config.attention_heads * config.head_dim;
        let key_width = config.key_value_heads * config.head_dim;
        let q = self.linear(&format!("{prefix}.attn_q.weight"), &x, query_width)?;
        let k = self.linear(&format!("{prefix}.attn_k.weight"), &x, key_width)?;
        let v = self.linear(&format!("{prefix}.attn_v.weight"), &x, key_width)?;

        let q_norm = self.weights.get(&format!("{prefix}.attn_q_norm.weight"))?;
        let k_norm = self.weights.get(&format!("{prefix}.attn_k_norm.weight"))?;
        let mut q = apply_qk_norm(&q, config.attention_heads, config.head_dim, q_norm);
        let mut k = apply_qk_norm(&k, config.key_value_heads, config.head_dim, k_norm);
        rotate(&mut q, config.attention_heads, config.head_dim, position, &self.rope_sin, &self.rope_cos);
        rotate(&mut k, config.key_value_heads, config.head_dim, position, &self.rope_sin, &self.rope_cos);

        let cache = &mut self.cache[layer];
        cache.keys.push(k);
        cache.values.push(v);
        let tokens = cache.keys.len();

        let mut context = vec![0f32; query_width];
        let group = config.attention_heads / config.key_value_heads;
        for head in 0..config.attention_heads {
            let kv_head = head / group;
            let mut scores = vec![0f32; tokens];
            for (index, key) in cache.keys.iter().enumerate() {
                let q_head = &q[head * config.head_dim..(head + 1) * config.head_dim];
                let k_head = &key[kv_head * config.head_dim..(kv_head + 1) * config.head_dim];
                let dot: f32 = q_head.iter().zip(k_head).map(|(a, b)| a * b).sum();
                scores[index] = dot / (config.head_dim as f32).sqrt();
            }
            softmax(&mut scores);
            let target = &mut context[head * config.head_dim..(head + 1) * config.head_dim];
            for (index, value) in cache.values.iter().enumerate() {
                let v_head = &value[kv_head * config.head_dim..(kv_head + 1) * config.head_dim];
                let weight = scores[index];
                for (offset, &v) in v_head.iter().enumerate() {
                    target[offset] += weight * v;
                }
            }
        }
        let delta = self.linear(&format!("{prefix}.attn_output.weight"), &context, config.hidden)?;
        let mut result = input.to_vec();
        for (value, addition) in result.iter_mut().zip(delta) {
            *value += addition;
        }
        Ok(result)
    }

    /// One Qwen3 MoE layer: router selects top-k experts, their outputs are weighted and summed.
    fn moe(&mut self, layer: usize, input: &[f32]) -> Result<Vec<f32>, DecodeError> {
        let config = &self.config;
        let prefix = format!("blk.{layer}");
        let norm = self.weights.first(&[
            &format!("{prefix}.ffn_norm.weight"),
            &format!("{prefix}.ffn_norm"),
        ])?;
        let mut x = input.to_vec();
        rms_norm(&mut x, norm, 1e-5);

        let router = self.weights.get(&format!("{prefix}.ffn_gate_inp.weight"))?;
        let scores = matvec(router, &x, config.experts, config.hidden)?;
        let routing = Routing::top_k(&scores, config.experts_per_token)
            .map_err(DecodeError::Stream)?;

        let mut result = vec![0f32; config.hidden];
        let intermediate = config.expert_intermediate;
        for (position, &expert) in routing.experts.iter().enumerate() {
            let weight = routing.weights[position];
            let id = ExpertId::new(layer, expert);
            // `enter` takes one routing at a time; the expert stream keeps the arena and cache.
            let single = Routing::new(vec![expert], vec![weight]).map_err(DecodeError::Stream)?;
            let slots = self.stream.enter(layer, &single).map_err(DecodeError::Stream)?;
            let slot = slots[0];
            let expert_weights = self
                .stream
                .device()
                .weights(slot)
                .ok_or_else(|| DecodeError::Stream(format!("expert {id} is not staged")))?;
            let gate = expert_weights
                .dequantize(Matrix::Gate, intermediate, config.hidden)
                .map_err(DecodeError::Stream)?;
            let up = expert_weights
                .dequantize(Matrix::Up, intermediate, config.hidden)
                .map_err(DecodeError::Stream)?;
            let down = expert_weights
                .dequantize(Matrix::Down, config.hidden, intermediate)
                .map_err(DecodeError::Stream)?;
            let gate_out = matvec(&gate, &x, intermediate, config.hidden)?;
            let up_out = matvec(&up, &x, intermediate, config.hidden)?;
            let mut activated = vec![0f32; intermediate];
            for (index, (g, u)) in gate_out.iter().zip(up_out).enumerate() {
                activated[index] = g / (1.0 + (-g).exp()) * u;
            }
            let expert_out = matvec(&down, &activated, config.hidden, intermediate)?;
            for (value, contribution) in result.iter_mut().zip(expert_out) {
                *value += weight * contribution;
            }
        }
        let mut output = input.to_vec();
        for (value, addition) in output.iter_mut().zip(result) {
            *value += addition;
        }
        Ok(output)
    }

    /// A linear projection from a named weight matrix.
    fn linear(&self, name: &str, input: &[f32], output_size: usize) -> Result<Vec<f32>, DecodeError> {
        let weight = self.weights.get(name)?;
        let input_size = input.len();
        if weight.len() % input_size != 0 {
            return Err(DecodeError::Shape(format!("{name} is not divisible by {input_size}")));
        }
        matvec(weight, input, output_size, input_size)
    }
}

/// Use `Weights::first` via a small extension trait implemented here for clarity.
trait FirstWeight {
    fn first(&self, names: &[&str]) -> Result<&[f32], DecodeError>;
}

impl FirstWeight for Weights {
    fn first(&self, names: &[&str]) -> Result<&[f32], DecodeError> {
        crate::weights::first(self, names).map_err(DecodeError::Missing)
    }
}

/// RMSNorm: `x / sqrt(mean(x²) + eps) * weight`.
fn rms_norm(values: &mut [f32], weight: &[f32], epsilon: f32) {
    if values.len() != weight.len() {
        return;
    }
    let sum: f32 = values.iter().map(|value| value * value).sum();
    let scale = 1.0 / (sum / values.len() as f32 + epsilon).sqrt();
    for (value, &w) in values.iter_mut().zip(weight) {
        *value *= scale * w;
    }
}

/// `y[o] = sum_i weight[o * width + i] * x[i]`.
fn matvec(weight: &[f32], x: &[f32], rows: usize, width: usize) -> Result<Vec<f32>, DecodeError> {
    if x.len() != width {
        return Err(DecodeError::Shape(format!("expected {width} inputs, got {}", x.len())));
    }
    if weight.len() < rows * width {
        return Err(DecodeError::Shape(format!(
            "a [{rows}, {width}] matrix needs {} values, got {}",
            rows * width,
            weight.len()
        )));
    }
    let mut result = vec![0f32; rows];
    for (row, target) in result.iter_mut().enumerate() {
        let slice = &weight[row * width..(row + 1) * width];
        *target = slice.iter().zip(x).map(|(a, b)| a * b).sum();
    }
    Ok(result)
}

/// Apply per-head RMSNorm to queries and keys.
fn apply_qk_norm(values: &[f32], heads: usize, head_dim: usize, weight: &[f32]) -> Vec<f32> {
    let mut result = values.to_vec();
    if weight.len() != head_dim {
        return result;
    }
    for head in 0..heads {
        let slice = &mut result[head * head_dim..(head + 1) * head_dim];
        let sum: f32 = slice.iter().map(|value| value * value).sum();
        let scale = 1.0 / (sum / head_dim as f32 + 1e-5).sqrt();
        for (value, &w) in slice.iter_mut().zip(weight) {
            *value *= scale * w;
        }
    }
    result
}

/// Rotate pairs of a head's dimensions with precomputed RoPE tables.
fn rotate(values: &mut [f32], heads: usize, head_dim: usize, position: usize, sin: &[f32], cos: &[f32]) {
    let half = head_dim / 2;
    for head in 0..heads {
        for pair in 0..half {
            let left = head * head_dim + pair;
            let right = left + half;
            let (s, c) = (sin[position * half + pair], cos[position * half + pair]);
            let (a, b) = (values[left], values[right]);
            values[left] = a * c - b * s;
            values[right] = a * s + b * c;
        }
    }
}

fn softmax(values: &mut [f32]) {
    if values.is_empty() {
        return;
    }
    let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    for value in values.iter_mut() {
        *value = (*value - max).exp();
    }
    let total: f32 = values.iter().sum();
    for value in values.iter_mut() {
        *value /= total;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rms_norm_scales_to_unit_rms() {
        let mut values = vec![3.0, 4.0];
        rms_norm(&mut values, &[1.0, 1.0], 1e-5);
        assert!((values.iter().map(|value| value * value).sum::<f32>() - 2.0).abs() < 1e-3);
    }

    #[test]
    fn rotates_a_single_head() {
        let mut values = vec![1.0, 0.0, 0.0, 0.0];
        let sin = vec![1.0, 0.0];
        let cos = vec![0.0, 1.0];
        rotate(&mut values, 1, 4, 0, &sin, &cos);
        // Pairs are (0,2) and (1,3): the first pair rotates by 90 degrees.
        assert_eq!(values, vec![0.0, 0.0, 1.0, 0.0]);
    }

    #[test]
    fn matvec_computes_one_row() {
        let weight = vec![1.0, 2.0, 3.0, 4.0];
        assert_eq!(matvec(&weight, &[1.0, 1.0], 2, 2).unwrap(), vec![3.0, 7.0]);
    }

    #[test]
    fn softmax_sums_to_one() {
        let mut values = vec![1.0, 2.0, 3.0];
        softmax(&mut values);
        assert!((values.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    }
}
