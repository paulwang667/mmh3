# EdgeIn-Omni-2B Thinker on Apple Silicon — benchmark log

This tracks the **Thinker text path only** on mmh3's Metal runtime. See
[EdgeIn multimodal conversation](edgein-voice.md) for image and video input, audio replay, streaming,
interruption tests and end-to-end timings with the native mmh3 Metal runtime.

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
   cd ../..
   ```

2. Build and run the benchmark:

   ```sh
   cargo build --release -p mmh3-ace --bin edgein-thinker
   ./scripts/bench-edgein-thinker.sh
   ```

The script generates 40 greedy tokens per prompt with stop tokens disabled.
It primes the tied embedding table before timing. Generation time includes
prefill, the first logits and sampling, and 39 further decode steps.
`first token` measures time from the start of generation to the first greedy
selection. `incl. load` starts just before loading the model weights.

## Apple Silicon projection dispatch

On arm64, Q8_0 projections with at least 16 input rows and a multiple of
64 output channels use threadgroup tiles. Batches of 48–64 rows use one
64-row tile per 64 output channels, so the acoustic classifier can decode
each weight block once for the window. Other eligible batches use 32-row
tiles. Both accumulate FP32 SIMD matrix products. Complete groups of
eight output rows write directly to the result. Only a final partial group
needs temporary storage. Smaller batches, unaligned outputs and single-token
decode continue to use the earlier SIMD reductions.
See [voice measurements](edgein-voice.md#m1-replay-measurement)
for its effect on acoustic classification.

One M1 release run of `compare_prefill_modes` with the original 32-row kernel measured
the following prefill times, excluding logits and generation. Each pair used
one primed model and returned identical four-token greedy continuations.
The 73-token prompt uses a 64-token tile batch followed by a 9-token tail.

| Input tokens | Sequential | Block |
|---:|---:|---:|
| 19 | 1.254 s | 0.140 s |
| 22 | 1.534 s | 0.135 s |
| 23 | 2.150 s | 0.146 s |
| 73 | 5.209 s | 0.598 s |

## M1 results at `9447bc3`, 2026-12-17

Apple M1, 16 GB, macOS 27.2.1, release build, warm embedding cache.
Each row is a single run. The baseline is a same-machine rerun of
`a9e13e7` with the same prompts, `--prime --no-stop --max-new 40`.
The three decoded outputs matched the baseline byte for byte.

| Prompt | Input tokens | Prefill | First token | Generation | New tok/s | Baseline tok/s |
|---|---:|---:|---:|---:|---:|---:|
| Capital of France | 19 | 0.597 s | 0.628 s | 3.3 s | 12.04 | 7.56 |
| 中文全双工问题 | 22 | 0.696 s | 0.724 s | 3.4 s | 11.62 | 7.09 |
| Sunset poem | 23 | 0.699 s | 0.725 s | 3.5 s | 11.38 | 7.01 |

Several changes contribute to the overall gain. Each of the eight SIMD
groups in a threadgroup now computes an independent output tile, and the
kernel writes directly to the final layout. Decode uses one weight row per
SIMD group. Prefill shares two weight rows across four tokens per group.
The decoder also skips the unused forward pass after reaching the token cap.
In this run, the 24-layer forward cost 58–60 ms per decode step, the tied
logits projection 10–11 ms and host argmax 0.7–0.8 ms. Model loading still
took 4.6–5.2 s before priming.

## Isolating prefill

Plain Thinker stacks prefill up to 64 tokens at a time with the resident
Q8_0 projections. Each linear-attention layer scans the block and carries
both convolution and recurrent state into the next block. Full attention
masks future rows while retaining all cached keys. A one-token tail uses
the decode path. Looped ACE keeps its existing FP32 prefill.

For a sequential control, pass `--sequential-prefill` to the CLI, or run

```sh
./scripts/bench-edgein-thinker.sh models/edgein target/release/edgein-thinker --sequential-prefill
```

Machine load affects timings. In each of two separate runs, one primed
model alternated which mode ran first. Every pair produced the same four
greedy token IDs. The last prompt spans two blocks (64 + 9).

| Input tokens | Sequential 1 | Block 1 | Sequential 2 | Block 2 | Paired speedup |
|---:|---:|---:|---:|---:|---:|
| 19 | 1.515 s | 0.798 s | 1.134 s | 0.611 s | 1.86–1.90× |
| 22 | 1.696 s | 0.801 s | 1.290 s | 0.660 s | 1.95–2.12× |
| 23 | 1.635 s | 0.845 s | 1.344 s | 0.695 s | 1.93–1.94× |
| 73 | 5.253 s | 2.667 s | 4.399 s | 2.168 s | 1.97–2.03× |

Run the numerical, rollback and stop-token checks, then the paired comparison,
with the checkpoint installed at `models/edgein` on a Metal-capable Mac.

```sh
cargo test --release -p mmh3-ace --test edgein_block_golden -- --test-threads=1 --nocapture
cargo test --release -p mmh3-ace --test edgein_block_golden compare_prefill_modes -- --ignored --nocapture
```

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

| Machine | macOS | Prompt | Prefill | logits (39) | forward (39) | Total | Throughput |
|---|---|---|---:|---:|---:|---:|---:|
| M5 | | | | | | | |
| M6 | | | | | | | |

## Known limitations / next steps

- The 24-layer decoder forward still accounts for most of each steady
  decode step. Further work could reduce weight traffic or fuse additional
  layer operations. See `RESEARCH-metal-opportunities.md`.
- Only the embedding table has a disk cache. The other projections are
  quantized during model loading.
- Voice latency also includes acoustic detection, audio encoding, turn
  decisions, Talker and codec decoding. Measure these with the voice runner.
