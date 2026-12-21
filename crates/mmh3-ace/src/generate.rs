//! Stage-aware generation loop over the CPU reference LM.
//!
//! Sampling order matches the released reference: stage mask →
//! window repetition penalty → temperature → softmax → top-k/top-p
//! truncation (stable, ties by lowest id) → seeded sampling.
//! `pick_greedy` is the deterministic argmax path used for golden
//! parity checks against the official runtime (top_k=1 equivalent).

use crate::config::LmTextConfig;
use crate::cpu_ops::softmax_in_place;
use crate::lm::{stage_allows, InitialStateTable, LoopBoundary, Stage};
use crate::lm_cpu::LmCpu;
use std::collections::HashMap;

/// `<|endoftext|>` / `<|im_end|>` (stop_token_ids) and `</think>`.
pub const STOP_IDS: [u64; 2] = [248044, 248046];
pub const THINK_START_ID: u64 = 248068;
pub const THINK_END_ID: u64 = 248069;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampling {
    pub temperature: f64,
    pub top_k: usize,
    pub top_p: f64,
    pub penalty: f64,
    pub window: usize,
}

impl Sampling {
    /// Released per-stage defaults (`options.SAMPLING_DEFAULTS`).
    pub fn defaults(stage: Stage) -> Self {
        match stage {
            Stage::Plan => Self {
                temperature: 1.0,
                top_k: 30,
                top_p: 0.9,
                penalty: 1.0,
                window: 0,
            },
            Stage::Abc => Self {
                temperature: 0.7,
                top_k: 30,
                top_p: 0.9,
                penalty: 1.005,
                window: 100,
            },
            Stage::Music => Self {
                temperature: 1.0,
                top_k: 100,
                top_p: 0.95,
                penalty: 1.2,
                window: 50,
            },
        }
    }

    pub fn greedy() -> Self {
        Self {
            temperature: 1.0,
            top_k: 1,
            top_p: 1.0,
            penalty: 1.0,
            window: 0,
        }
    }
}

/// xorshift64* PRNG (seeded multinomial draws; distinct stream from
/// PyTorch's generator — greedy parity does not depend on it).
#[derive(Clone, Debug)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed | 1)
    }

    pub fn next_f64(&mut self) -> f64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        let v = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
        (v >> 11) as f64 / (1u64 << 53) as f64
    }
}

pub(crate) fn apply_mask(logits: &mut [f32], stage: Stage, bounds: (u64, u64, u64, u64), stops: &[u64]) {
    let (first, last, text_limit, _) = bounds;
    for (id, logit) in logits.iter_mut().enumerate() {
        let allowed = stage_allows(stage, id as u64, first, last, text_limit)
            || stops.contains(&(id as u64));
        if !allowed {
            *logit = f32::NEG_INFINITY;
        }
    }
}

/// Window repetition penalty on the stage's own generated history.
pub fn apply_window_penalty(logits: &mut [f32], history: &[u64], penalty: f64, window: usize) {
    if window == 0 || penalty == 1.0 || history.is_empty() {
        return;
    }
    let mut counts: HashMap<u64, usize> = HashMap::new();
    for token in &history[history.len().saturating_sub(window)..] {
        *counts.entry(*token).or_insert(0) += 1;
    }
    for (token, count) in counts {
        let factor = (penalty.powi(count as i32)) as f32;
        let logit = &mut logits[token as usize];
        if *logit < 0.0 {
            *logit *= factor;
        } else {
            *logit /= factor;
        }
    }
}

/// Top-k (ties: lowest id wins) then top-p (the crossing token is kept),
/// renormalised — the released `truncate` rule.
pub fn truncate_probs(probs: &mut [f32], top_k: usize, top_p: f64) {
    let size = probs.len();
    let limit = top_k.min(size);
    if limit == size && top_p >= 1.0 {
        return;
    }
    let mut order: Vec<usize> = (0..size).collect();
    let compare = |&a: &usize, &b: &usize| {
        probs[b]
            .partial_cmp(&probs[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    };
    // Only top-k entries can survive. The ID tiebreak makes the partition
    // deterministic. Retain the original vocabulary order for both sums.
    if limit < size {
        order.select_nth_unstable_by(limit, compare);
        order.truncate(limit);
    }
    order.sort_unstable_by(compare);
    let total: f32 = probs.iter().sum();
    let mut cumulative = 0.0f32;
    let mut keep = vec![false; size];
    for (rank, &id) in order.iter().enumerate() {
        let before = cumulative;
        cumulative += probs[id];
        let in_top_p = top_p >= 1.0 || before < (top_p as f32) * total || rank == 0;
        keep[id] = in_top_p;
    }
    let kept_sum: f32 = probs
        .iter()
        .zip(&keep)
        .map(|(p, k)| if *k { *p } else { 0.0 })
        .sum();
    for (p, k) in probs.iter_mut().zip(&keep) {
        *p = if *k && kept_sum > 0.0 { *p / kept_sum } else { 0.0 };
    }
}

/// Deterministic argmax after mask + penalty (ties: lowest id).
pub fn pick_greedy(
    logits: &[f32],
    stage: Stage,
    bounds: (u64, u64, u64, u64),
    stops: &[u64],
    history: &[u64],
    penalty: f64,
    window: usize,
) -> u64 {
    let mut masked = logits.to_vec();
    apply_mask(&mut masked, stage, bounds, stops);
    apply_window_penalty(&mut masked, history, penalty, window);
    let mut best = 0usize;
    for (i, v) in masked.iter().enumerate() {
        if *v > masked[best] {
            best = i;
        }
    }
    best as u64
}

// Candidate lists are tiny (30 in Plan, 100 in Music). Walk the
// vocabulary once, retaining earlier IDs on ties. The two vocabulary-
// order sums and every probability division must match truncate_probs.
fn sample_top(probs: &[f32], k: usize, p: f64, draw: f32) -> u64 {
    let mut top: Vec<usize> = Vec::with_capacity(k);
    let mut total = 0.0f32;
    let mut cutoff = f32::NEG_INFINITY;
    for (i, &v) in probs.iter().enumerate() {
        total += v;
        if v <= cutoff {
            continue;
        }
        let at = top.partition_point(|&id| probs[id] >= v);
        if top.len() == k {
            top.pop();
        }
        top.insert(at, i);
        if top.len() == k {
            cutoff = probs[top[k - 1]];
        }
    }
    if p < 1.0 {
        let mut sum = 0.0f32;
        top.retain(|&id| {
            let keep = sum < p as f32 * total || sum == 0.0;
            sum += probs[id];
            keep
        });
    }
    top.sort_unstable();
    let kept: f32 = top.iter().map(|&id| probs[id]).sum();
    let mut acc = 0.0f32;
    let mut last = 0;
    for id in top {
        if probs[id] > 0.0 {
            last = id;
            acc += probs[id] / kept;
            if draw < acc {
                break;
            }
        }
    }
    last as u64
}

/// Full reference sampling draw.
pub fn pick(
    logits: &[f32],
    stage: Stage,
    bounds: (u64, u64, u64, u64),
    stops: &[u64],
    history: &[u64],
    cfg: &Sampling,
    rng: &mut Rng,
) -> u64 {
    let mut masked = logits.to_vec();
    apply_mask(&mut masked, stage, bounds, stops);
    draw_masked(&mut masked, history, cfg, rng)
}

/// Metal already projected just this stage's vocabulary. Reuse the CPU
/// readback for probabilities and mask only the reserved ID ranges.
#[cfg(any(target_os = "macos", test))]
pub(crate) fn pick_projected(
    scores: &mut [f32],
    stage: Stage,
    bounds: (u64, u64, u64, u64),
    stops: &[u64],
    history: &[u64],
    cfg: &Sampling,
    rng: &mut Rng,
) -> u64 {
    let len = scores.len();
    let clamp = |id: u64| id.min(len as u64) as usize;
    let first = clamp(bounds.0);
    let end = clamp(bounds.1.saturating_add(1));
    let mut hide = |range: std::ops::Range<usize>| {
        for i in range {
            if !stops.contains(&(i as u64)) {
                scores[i] = f32::NEG_INFINITY;
            }
        }
    };
    match stage {
        Stage::Plan => hide(first..end),
        Stage::Abc => hide(clamp(bounds.2)..len),
        Stage::Music => {
            hide(0..first);
            hide(end..len);
        }
    }
    draw_masked(scores, history, cfg, rng)
}

// The text head has about 250k entries. Only the elementwise exponentials
// are independent. Keep both the normalization sum and the later sampling
// sum in vocabulary order, including the FP32 divisions between them.
fn text_softmax(scores: &mut [f32]) {
    const LANES: usize = 8;
    let mut maxima = [f32::NEG_INFINITY; LANES];
    let mut chunks = scores.chunks_exact(LANES);
    for chunk in &mut chunks {
        for i in 0..LANES {
            maxima[i] = maxima[i].max(chunk[i]);
        }
    }
    let max = maxima
        .into_iter()
        .chain(chunks.remainder().iter().copied())
        .fold(f32::NEG_INFINITY, f32::max);
    let exp = |slice: &mut [f32]| {
        for x in slice {
            *x = (*x - max).exp();
        }
    };
    let size = scores.len().div_ceil(4).max(1);
    std::thread::scope(|scope| {
        let (first, rest) = scores.split_at_mut(size);
        for chunk in rest.chunks_mut(size) {
            scope.spawn(move || exp(chunk));
        }
        exp(first);
    });
    let sum: f32 = scores.iter().copied().sum();
    if sum > 0.0 {
        for x in scores {
            *x /= sum;
        }
    }
}

fn draw_masked(masked: &mut [f32], history: &[u64], cfg: &Sampling, rng: &mut Rng) -> u64 {
    apply_window_penalty(masked, history, cfg.penalty, cfg.window);
    let temp = cfg.temperature.max(1e-5) as f32;
    if temp != 1.0 {
        for v in masked.iter_mut() {
            *v /= temp;
        }
    }
    if masked.len() >= 131_072 && cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        text_softmax(masked);
    } else {
        softmax_in_place(masked);
    }
    if (1..=128).contains(&cfg.top_k) && cfg.top_k < masked.len() && cfg.top_p.is_finite() {
        return sample_top(masked, cfg.top_k, cfg.top_p, rng.next_f64() as f32);
    }
    truncate_probs(masked, cfg.top_k, cfg.top_p);
    let draw = rng.next_f64() as f32;
    let mut acc = 0.0f32;
    for (id, p) in masked.iter().enumerate() {
        acc += p;
        if draw < acc {
            return id as u64;
        }
    }
    // Numerical tail: fall back to the last nonzero-probability token.
    masked
        .iter()
        .rposition(|p| *p > 0.0)
        .map(|i| i as u64)
        .unwrap_or(0)
}

pub struct Generator {
    pub model: LmCpu,
    pub boundary: LoopBoundary,
    pub table: InitialStateTable,
    bounds: (u64, u64, u64, u64),
    /// Next sequence position to forward (session-persistent across
    /// stages: prefill of stage N+1 continues where stage N stopped).
    pub position: usize,
}

impl Generator {
    pub fn new(
        model: LmCpu,
        boundary: LoopBoundary,
        table: InitialStateTable,
        cfg: &LmTextConfig,
    ) -> Self {
        Self {
            model,
            boundary,
            table,
            bounds: cfg.stage_bounds(),
            position: 0,
        }
    }

    /// Prefills `prompt` (continuation tokens at the session's
    /// current position), then generates up to `max_new` tokens in
    /// `stage`. `history` seeds the penalty window (stage tokens
    /// generated in an earlier session segment); returns the new
    /// tokens (stop token included when hit).
    pub fn generate(
        &mut self,
        prompt: &[u64],
        history: &[u64],
        max_new: usize,
        stage: Stage,
        sampling: &Sampling,
        stops: &[u64],
        greedy: bool,
        seed: u64,
    ) -> Result<Vec<u64>, String> {
        let mut rng = Rng::new(seed);
        let mut position = self.position;
        let mut hidden = None;
        for &token in prompt {
            hidden = Some(self.model.forward_hidden(position, token, &mut self.boundary, &self.table)?);
            position += 1;
        }
        let mut hidden = hidden.ok_or("empty prompt at fresh session")?;
        self.position = position;
        let mut generated: Vec<u64> = Vec::new();
        let mut penalty_history: Vec<u64> = history.to_vec();
        for _ in 0..max_new {
            let logits = self.model.logits_for(&hidden)?;
            let token = if greedy {
                pick_greedy(&logits, stage, self.bounds, stops, &penalty_history, sampling.penalty, sampling.window)
            } else {
                pick(&logits, stage, self.bounds, stops, &penalty_history, sampling, &mut rng)
            };
            generated.push(token);
            penalty_history.push(token);
            if stops.contains(&token) {
                break;
            }
            hidden = self.model.forward_hidden(position, token, &mut self.boundary, &self.table)?;
            position += 1;
            self.position = position;
        }
        Ok(generated)
    }
}

/// Public mask helper for bins/tests (stops always allowed).
pub fn apply_mask_pub(logits: &mut [f32], stage: crate::lm::Stage, bounds: (u64, u64, u64, u64)) {
    apply_mask(logits, stage, bounds, &STOP_IDS)
}

#[cfg(test)]
mod sampling_tests {
    use super::*;

    #[test]
    fn text_softmax_matches_scalar_probabilities() {
        for n in [131072, 248077, 248080] {
            let mut logits: Vec<_> = (0..n)
                .map(|i| match i % 103 {
                    0 => f32::NEG_INFINITY,
                    1 => -200.0,
                    _ => ((i * 23) % 997) as f32 / 37.0 - 11.0,
                })
                .collect();
            logits[n - 1] = 17.0;
            let mut reference = logits.clone();
            softmax_in_place(&mut reference);
            text_softmax(&mut logits);
            assert!(logits.iter().zip(reference).all(|(a, b)| a.to_bits() == b.to_bits()));
        }
    }

    #[test]
    fn projected_draw_preserves_mask_stops_penalty_and_rng() {
        for stage in [Stage::Plan, Stage::Abc, Stage::Music] {
            for len in [33, 120, 181] {
                let bounds = (33, 160, 27, 25);
                let stops = [25, 29];
                let mut a = Rng::new(43);
                let mut b = a.clone();
                let mut history = Vec::new();
                for step in 0..96 {
                    let scores: Vec<_> = (0..len)
                        .map(|i| ((i * 17 + step) % 37) as f32 * 0.25 - 4.0)
                        .collect();
                    let mut cfg = Sampling::defaults(stage);
                    if step % 3 == 0 { cfg.temperature = 0.87; }
                    let expected = pick(&scores, stage, bounds, &stops, &history, &cfg, &mut a);
                    let got = pick_projected(&mut scores.clone(), stage, bounds, &stops, &history, &cfg, &mut b);
                    assert_eq!(expected, got);
                    history.push(got);
                }
                assert_eq!(a.next_f64(), b.next_f64());
            }
        }
    }

    #[test]
    fn sparse_draw_keeps_reference_order_ties_and_tail() {
        let mut probs: Vec<_> = (0..4096).map(|i| (i % 53) as f32 * 0.03125).collect();
        softmax_in_place(&mut probs);
        for k in [1, 30, 100] {
            for top_p in [0.0, 0.005, 0.9, 1.0] {
                let mut expected = probs.clone();
                truncate_probs(&mut expected, k, top_p);
                for draw in [0.0, 0.125, 0.5, 0.737, 0.99999994, 1.0] {
                    let mut sum = 0.0;
                    let i = expected
                        .iter()
                        .position(|&p| {
                            sum += p;
                            draw < sum
                        })
                        .or_else(|| expected.iter().rposition(|&p| p > 0.0))
                        .unwrap();
                    assert_eq!(sample_top(&probs, k, top_p, draw), i as u64);
                }
            }
        }
    }
}
