# MoE weight streaming (`mmh3-moe`)

A weight-streaming engine for sparse Mixture-of-Experts language models, built on the same ideas as
mmh3's layer streaming but adapted to data-dependent routing. The first target is
**Qwen3-30B-A3B** in GGUF Q4_K_M / Q6_K on a **16 GB Apple Silicon Mac** or an **8 GB CUDA card**.

## What is implemented

| Module | Purpose |
| --- | --- |
| `gguf` | Read GGUF headers, metadata and tensor descriptors; read one expert's bytes directly from the file with `F_NOCACHE`-backed reads. |
| `dequant` | Reference dequantization for Q4_K (144 B / 256 values) and Q6_K (210 B / 256) blocks, translated from llama.cpp's `ggml-quants.c`. |
| `expert` | `ExpertId` (layer, expert) and `ExpertSlot`, a mutable arena slot with generation counters to avoid ABA races. |
| `cache` | LRU and predictive caches that decide which experts stay resident. |
| `predict` | Router lookahead: apply the next layer's router to the current hidden state; a previous-layer baseline is included. |
| `stream` | The pipeline: predict → prefetch → resolve. A wrong prediction costs a synchronous read but never changes the output. |
| `device` | Backend boundary; a CPU reference device is provided. Metal can use zero-copy unified memory; CUDA can reuse `mmh3_cuda::streaming`'s events. |
| `planner` | Size the expert arena for a device budget and context length. |

## How it differs from layer streaming

`mmh3_core::streaming` assumes a unit's content is fixed: a layer's weights are read once and reused
every step. An MoE layer activates only 8 of 128 experts, chosen by the router after it sees the
token. The engine therefore streams *expert slots*, not layers:

1. `predict()` asks the router of layer L+1 for its likely experts, using the hidden state from
   layer L. This has a one-layer lead time, so reads overlap with layer L's compute.
2. `prefetch()` asks the cache which experts are already resident, chooses slots for the misses,
   reads their bytes with direct I/O and uploads them to the device.
3. `enter(layer, routing)` waits only for the experts the real router picked. If a predicted expert
   was wrong, the needed expert is read synchronously — correctness does not depend on the guess.

## Memory planning

```sh
cargo run -p mmh3-moe --bin mmh3-moe-plan -- --budget-gib 16 --context 4096 --quant q4k
cargo run -p mmh3-moe --bin mmh3-moe-plan -- --budget-gib 8 --context 2048 --quant q4k
```

For Qwen3-30B-A3B (48 layers, 128 experts, top-8, expert intermediate 768):

- Non-expert resident weights in Q4_K: embeddings + head ~0.33 GiB, attention ~0.47 GiB,
  F32 routers ~0.05 GiB, KV ~96 KiB/token (F16).
- One expert slot: **2.53 MiB Q4_K**, **3.69 MiB Q6_K**.
- A 16 GB Mac with 4K context has ~14 GiB for the arena (~120 slots per layer); an 8 GB CUDA
  card with 2K context has ~6.5 GiB (~54 slots per layer). In practice you should reserve more
  headroom for activations, page-cache and the OS, and cap the arena well below these maxima.

The checkpoint itself stays on disk: `mmh3_core::direct_file::DirectFile` uses `F_NOCACHE` on macOS
and `O_DIRECT` / `posix_fadvise(DONTNEED)` on Linux, so streaming does not double the model in RAM.

## Status and limitations

This is the **engine core**, not yet a complete text-generation binary:

- A full Qwen3 decoder (RMSNorm, GQA with RoPE, SwiGLU, sampling, tokenizer) is not included;
  `mmh3-core` only has the Qwen2/Qwen3 tokenizer used by the text encoder.
- The Metal and CUDA devices are not yet implemented; `CpuDevice` is a correctness reference.
- Q4_K and Q6_K are supported; other K-quants and I-quants are recognized but not streamed.
- Reads are synchronous within `prefetch()`; the background loader thread and CUDA event overlap
  from `mmh3_cuda::streaming` will be wired in next.

## Tests

```sh
cargo test -p mmh3-moe
```

The suite covers dequantization against known blocks, GGUF parsing, LRU/eviction, routing
prediction, memory planning and an end-to-end stream over a synthetic 2-layer/4-expert GGUF.
