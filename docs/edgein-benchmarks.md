# EdgeIn-Omni-2B Thinker on Apple Silicon — benchmark log

This tracks the **Thinker text path only** on mmh3's Metal runtime. It is a
smoke-test/baseline, not yet a full-duplex voice engine: audio, vision,
Talker/TTS and the duplex decoder are not ported. See the commit
`feat(edgein): M1 smoke test for EdgeIn-Omni-2B Thinker text path`.

## How to reproduce

1. Download the Thinker shard and tokenizer:

   ```sh
   mkdir -p models/edgein && cd models/edgein
   BASE=https://huggingface.co/EdgeInstant/EdgeIn-Omni-2B/resolve/main
   for f in config.json generation_config.json model.safetensors.index.json \
            tokenizer.json tokenizer_config.json chat_template.jinja; do
     curl -sL -o "$f" "$BASE/$f"
   done
   curl -sL -o model-lm-0.safetensors "$BASE/model-lm-0.safetensors"
   # md5 should be a9693afe167a20804f58afcf7f327c04
   ```

2. Build and run the benchmark:

   ```sh
   cargo build --release -p mmh3-ace --bin edgein-thinker
   ./scripts/bench-edgein-thinker.sh
   ```

The benchmark runs three fixed prompts, 40 greedy tokens each, with stop
tokens disabled so every measurement has the same length. `logits` includes
the one-time ~540 MB embedding-table upload; `forward` is the 24-layer stack.

## Results

Warm-cache, primed steady-state (`--prime`, 40 tokens):

| Machine | Prompt | Prefill | logits (39) | forward (39) | Total (40) | Throughput |
|---|---|---:|---:|---:|---:|---:|
| M1 16 GB | capital of France | 19 tok | 0.60 s (15 ms/t) | 3.33 s (85 ms/t) | 5.9 s | **6.82 tok/s** |
| M1 16 GB | 中文全双工问题 | 22 tok | 0.62 s (16 ms/t) | 3.41 s (87 ms/t) | 6.0 s | **6.64 tok/s** |
| M1 16 GB | sunset poem | 23 tok | 0.57 s (15 ms/t) | 3.20 s (82 ms/t) | 5.9 s | **6.82 tok/s** |

Earlier cold-cache runs paid a one-time ~5–6 s BF16→Q8_0 embedding
quantization (~3.9–4.5 tok/s end-to-end). `--prime` plus the on-disk cache
removes that.

## Steady-state profile (M1, primed, 40 tokens)

Per-token cost with the embedding cache warm:

| Stage | ms/token | Share |
|---|---:|---:|
| host argmax over 248k logits | 0.6 | ~1% |
| logits GEMV (Q8_0, 248k×2048) | 14 | ~15% |
| **24-layer forward** | **82** | **~83%** |

Conclusion: the decoder forward pass, not sampling or the LM head, is the
bottleneck. Do **not** optimize argmax first. The forward path already runs
fully on GPU (fused GDN step, no per-layer host sync), so further gains
require fewer dispatches per layer, lower-precision weights, or a faster
Apple GPU (M5/M6). Primed steady-state ≈ 6.6 tok/s (40 tokens in 6.0 s).

## Q8_0 embedding cache

The first run quantizes the 248320×2048 embedding table and writes
`model-lm-0.embed-q8_0.bin` (~515 MB) beside the checkpoint. Later runs load
it directly: cold start 5.6 s → warm start 0.2 s. The cache is invalidated
when the source safetensors file is newer than the cache.

Correctness spot-check: greedy output for "What is the capital of France?" is
`The capital of France is **Paris**.<|im_end|>` on both CPU and Metal paths,
and unchanged after the Q8_0 cache was introduced.

## M5 / M6 results (to be filled)

Copy the output of `./scripts/bench-edgein-thinker.sh` here.

| Machine | macOS | Prompt | Prefill | logits (40) | forward (40) | Total | Throughput |
|---|---|---|---:|---:|---:|---:|---:|
| M5 | | | | | | | |
| M6 | | | | | | | |

## Known limitations / next steps

- **Bottleneck is forward (83%), not argmax (1%)** — a GPU argmax kernel was
  evaluated and would save <1 ms/token; not worth doing.
- The 24-layer forward is ~82 ms/token on M1. Candidate improvements:
  one-command-buffer-per-token (already partly present), fusing the remaining
  per-layer small ops, and lower precision (INT4) — see
  `RESEARCH-metal-opportunities.md`.
- The LM head re-quantization at startup (~5–6 s) is now avoided by the
  on-disk Q8_0 embedding cache (warm start 0.2 s).
- No block-prefill in the EdgeIn path yet: prefill runs one token at a time
  (~82 ms/token, so a 20-token prompt costs ~1.6 s).
- Full-duplex latency depends on ASR encoder + Talker + TTS decoder, which
  are not implemented here; M1 is unlikely to meet the 0.5–1.4 s target.
