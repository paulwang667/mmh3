//! Next-layer expert prediction.
//!
//! An MoE layer cannot know which experts the next layer needs until it has produced its hidden
//! state. Prefetching therefore needs either a model change (pre-gating) or a predictor. The
//! cheapest predictor reuses the *next layer's router* on the *current layer's* hidden state:
//!
//! ```text
//! predicted(L+1) = top_k(router[L+1] · rmsnorm(h_post_attn[L]))
//! ```
//!
//! This is the "residual lookahead" used by DeimosStream (83.9% top-8 recall) and the speculative
//! expert loading of Mixtral-offloading. A miss costs a synchronous read; a hit hides the cold
//! expert behind the current layer's compute.

use crate::expert::ExpertId;
use crate::model::{ModelConfig, Routing};
use crate::weights::Weights;

/// Predict expert routing for the next layer from the current layer's hidden state.
#[derive(Clone, Debug, Default)]
pub struct RouterPredictor {
    /// One router matrix per layer: `[experts, hidden]` in row-major order.
    routers: Vec<Vec<f32>>,
    experts: usize,
    hidden: usize,
    /// RMSNorm weight of the following layer, applied before the router (per layer).
    norms: Vec<Vec<f32>>,
    epsilon: f32,
}

impl RouterPredictor {
    /// Build a predictor from router matrices and RMSNorm weights.
    /// Each router is `[experts * hidden]`; norms are `[hidden]`.
    pub fn new(routers: Vec<Vec<f32>>, norms: Vec<Vec<f32>>, experts: usize, hidden: usize) -> Self {
        Self {
            routers,
            norms,
            experts,
            hidden,
            epsilon: 1e-5,
        }
    }

    pub fn with_epsilon(mut self, epsilon: f32) -> Self {
        self.epsilon = epsilon;
        self
    }

    /// Build a predictor from a loaded checkpoint. Layer `L`'s router is
    /// `blk.L.ffn_gate_inp.weight` (`[experts, hidden]` row-major) and
    /// `blk.L.ffn_norm.weight` normalizes the state before it reaches the router.
    ///
    /// Layers whose router weights are missing keep an empty row, so [`Self::has`]
    /// reports false for them and prediction degrades to a no-op for that layer
    /// instead of failing the whole stream.
    pub fn from_weights(weights: &Weights, config: &ModelConfig) -> Self {
        let mut routers = Vec::with_capacity(config.layers);
        let mut norms = Vec::with_capacity(config.layers);
        for layer in 0..config.layers {
            routers.push(
                weights
                    .get(&format!("blk.{layer}.ffn_gate_inp.weight"))
                    .map(<[f32]>::to_vec)
                    .unwrap_or_default(),
            );
            norms.push(
                weights
                    .get(&format!("blk.{layer}.ffn_norm.weight"))
                    .map(<[f32]>::to_vec)
                    .unwrap_or_default(),
            );
        }
        Self::new(routers, norms, config.experts, config.hidden)
    }

    /// Whether a predictor exists for layer `layer`.
    pub fn has(&self, layer: usize) -> bool {
        self.routers.get(layer).is_some_and(|router| router.len() == self.experts * self.hidden)
    }

    /// Predict the experts for layer `layer` given the hidden state produced just before it.
    ///
    /// `hidden` must have `self.hidden` values. The returned routing's weights are only used for
    /// ordering the prefetch queue: the real router recomputes them when the layer runs.
    pub fn predict(&self, layer: usize, state: &[f32], k: usize) -> Result<Routing, String> {
        let router = self
            .routers
            .get(layer)
            .ok_or_else(|| format!("no router for layer {layer}"))?;
        if state.len() != self.hidden || router.len() != self.experts * self.hidden {
            return Err(format!(
                "router for layer {layer} is {}x{} but the state has {} values",
                self.experts, self.hidden, state.len()
            ));
        }
        let norm = self
            .norms
            .get(layer)
            .map(|norm| norm.as_slice())
            .unwrap_or(&[]);
        let mut normalized = vec![0f32; self.hidden];
        let sum: f32 = state.iter().map(|value| value * value).sum();
        let scale = 1.0 / (sum / self.hidden as f32 + self.epsilon).sqrt();
        for (index, value) in state.iter().enumerate() {
            normalized[index] = value * scale * norm.get(index).copied().unwrap_or(1.0);
        }
        let mut scores = vec![0f32; self.experts];
        for (expert, score) in scores.iter_mut().enumerate() {
            let row = &router[expert * self.hidden..(expert + 1) * self.hidden];
            // 4-partial dot (vectorizable) instead of a sequential sum:
            // predictions only steer staging, so the rounding shift is free.
            *score = crate::qwen4::dot_f32(row, &normalized);
        }
        Routing::top_k(&scores, k)
    }

    /// Predicted expert ids for layer `layer`, as cache keys.
    pub fn predict_ids(&self, layer: usize, state: &[f32], k: usize) -> Result<Vec<ExpertId>, String> {
        let routing = self.predict(layer, state, k)?;
        Ok(routing
            .experts
            .into_iter()
            .map(|expert| ExpertId::new(layer, expert))
            .collect())
    }
}

/// A trivial predictor that assumes the same experts as the last observed layer.
///
/// Useful as a baseline and when no router weights are available: adjacent tokens often select
/// the same experts in a layer, so carrying the previous routing one token forward gives a cheap
/// approximation (the locality result measured by MoE-Infinity and others).
#[derive(Clone, Debug, Default)]
pub struct PrevLayerPredictor {
    last: Vec<ExpertId>,
}

impl PrevLayerPredictor {
    pub fn observe(&mut self, ids: &[ExpertId]) {
        self.last = ids.to_vec();
    }

    pub fn predict(&self, layer: usize) -> Vec<ExpertId> {
        self.last
            .iter()
            .map(|id| ExpertId::new(layer, id.expert))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn predicts_the_highest_router_row() {
        // Two experts: expert 1 only responds to the second hidden dimension.
        let router = vec![1.0, 0.0, 0.0, 10.0];
        let predictor = RouterPredictor::new(
            vec![router],
            vec![vec![1.0, 1.0]],
            2,
            2,
        );
        let ids = predictor.predict_ids(0, &[0.0, 1.0], 1).unwrap();
        assert_eq!(ids, vec![ExpertId::new(0, 1)]);
    }

    #[test]
    fn a_missing_router_is_an_error() {
        let predictor = RouterPredictor::new(vec![], vec![], 2, 2);
        assert!(predictor.predict_ids(0, &[0.0, 1.0], 1).is_err());
    }

    #[test]
    fn previous_layer_predictor_carries_expert_ids() {
        let mut predictor = PrevLayerPredictor::default();
        predictor.observe(&[ExpertId::new(0, 3), ExpertId::new(0, 7)]);
        assert_eq!(
            predictor.predict(1),
            vec![ExpertId::new(1, 3), ExpertId::new(1, 7)]
        );
    }
}
