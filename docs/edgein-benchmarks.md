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

| Machine | macOS | Prompt | Prefill | logits (40) | forward (40) | Total | Throughput |
|---|---|---|---:|---:|---:|---:|---:|
| M1, 16 GB | 27.2.1 | capital of France | 19 tok | 5.4 s | 3.3 s | 10.4 s | 3.86 tok/s |
| M1, 16 GB | 27.2.1 | 中文全双工问题 | 22 tok | 4.5 s | 3.4 s | 9.8 s | 4.09 tok/s |
| M1, 16 GB | 27.2.1 | sunset poem | 23 tok | 3.7 s | 3.4 s | 8.9 s | 4.47 tok/s |

Steady-state (after the one-time upload): ~0.09 s logits + ~0.085 s forward
per token → **~5.5–6 tok/s** on M1. The first-run upload adds ~3–5 s.

Correctness spot-check: greedy output for "What is the capital of France?" is
`The capital of France is **Paris**.<|im_end|>` on both CPU and Metal paths.

## M5 / M6 results (to be filled)

Copy the output of `./scripts/bench-edgein-thinker.sh` here.

| Machine | macOS | Prompt | Prefill | logits (40) | forward (40) | Total | Throughput |
|---|---|---|---:|---:|---:|---:|---:|
| M5 | | | | | | | |
| M6 | | | | | | | |

## Known limitations / next steps

- The full 248320-vocab logits GEMV returns all logits to the host; a GPU
  argmax/top-k kernel (FlashSampling-style fused sampling) would remove the
  1 MB/token readback and should improve throughput.
- The LM head upload re-quantizes the tied BF16 embedding once at startup
  (~4–5 s). Pre-quantized Q8_0 weights would remove this.
- No block-prefill in the EdgeIn path yet: prefill runs one token at a time.
- Full-duplex latency depends on ASR encoder + Talker + TTS decoder, which
  are not implemented here; M1 is unlikely to meet the 0.5–1.4 s target.
