# DSpark speculative decoding — implementation notes (P5.3b)

Status: **implemented behind `--dspark` flag (default off); parked** —
on this stack the block-forward + snapshot overhead exceeds the gain
at the measured acceptance rates. Code: `drafter_metal.rs`,
`LmMetal::forward_block` + snapshot/restore, engine speculative loop.

## Semantics (from vLLM qwen3_dspark/qwen3_dflash + prepare kernel)

- Target taps: logical layers by depth — depth 2: [1, 6, 23, 26, 29]
  (post-layer stream outputs), concatenated [10240] → `fc` [2048,10240].
- Draft context KV (per drafter layer): `hidden_norm(fc(taps))` →
  k/v projections (rows of the separate q/k/v weights) → per-head
  RMSNorm (direct gamma) on K → NeoX RoPE (theta 1e7, full head_dim
  256) at absolute positions → appended to draft KV cache.
- Query block: 8 rows; row 0 embeds the anchor (last sampled) token,
  rows 1..7 embed mask token 248077; RoPE positions = the embedded
  tokens' own positions. Layers are non-causal in ACE config
  (all `full_attention`): queries attend context + whole block.
  vLLM's prepare kernel writes query_pos = last_valid+1+off because
  its bonus token is sampled-but-unfed at position last_valid+1;
  our anchor is already fed, hence rows at anchor_pos+i (an initial
  +1 error here cost ~half the acceptance: 11/40 → 17/40 pos0).
- Base logits via shared lm_head (= target embedding; ACE checkpoint
  equality verified by the official reducer).
- Sequential Markov sampling: logits_i += markov_w2 · markov_w1[prev]
  (prev starts at anchor), temperature-only softmax over the stage
  mask. Confidence head exists in weights but is not wired by the
  official vLLM config path (no adaptive verification), so fixed
  7-token blocks + bonus are used.
- Verification: target forward over draft block; probabilistic
  acceptance min(1, p(x)/q(x)) with p = masked+penalised+temp+
  topk/p target probs; rejection resamples from norm(max(0, p−q));
  full acceptance draws a bonus token. Rollback via deep snapshot
  of linear-attention states + KV handle restore.

## Measured (M1, this stack)

- Greedy pos0 draft/target agreement: 17/40 (42.5%) on a piano
  prompt rollout (FP32 block path).
- Greedy end-to-end (duration 2s): first 16 codes identical to plain
  greedy (logic correct), acceptance 25/182 = 13.7%, LM 195s vs
  104s plain — slower. Block forwards (FP32 weights), per-round
  snapshot copies and per-row Q8 logits dominate.
- To revisit: batched FP32-embedding GEMM for block logits, INT8
  drafter, and probabilistic-mode acceptance measurement (temp 1.0
  may accept substantially more than greedy argmax agreement).
