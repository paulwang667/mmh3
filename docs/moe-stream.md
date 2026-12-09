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
| `decoder` | CPU reference Qwen3-MoE decoder: GQA, QK-Norm, RoPE, top-k routing, SwiGLU, KV cache. |
| `sample` | Temperature, top-k and top-p sampling with a reproducible PRNG. |
| `generate` | Chat template, prefill, generation loop and tokenizer integration. |

## Running text generation

```sh
cargo run -p mmh3-moe --release --bin mmh3-moe-generate -- \
  --model models/moe/Qwen3-30B-A3B-Q4_K_M.gguf \
  --prompt "What is a mixture of experts?" --max-tokens 32
```

Other tools: `mmh3-moe-info FILE.gguf` prints a checkpoint's metadata and tensor shapes;
`mmh3-moe-plan --budget-gib 16 --context 4096` sizes the arena.

The GGUF reader has been validated against a real 1.2 GB `Qwen3.5-2B-MoE-A1.3B-Q4_K_M.gguf`
from Hugging Face: it parses 440 tensors and 72 packed expert tensors. That model's hybrid
SSM/attention layers are not supported by the plain Qwen3 decoder; use a `qwen3moe` checkpoint.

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

- Metal zero-copy device implemented: `mmh3_metal::Region` / `Device::wrap` exposed; `MetalDevice`
  in `mmh3-moe` uses page-aligned regions with 3-region ping-pong for cold experts and resident
  regions for hot experts. `Device::wrap` creates zero-copy Metal buffers over host pages; writes
  use `Region::bytes_mut` for mutable access.
- CUDA device implemented with async copy/compute overlap, hot-expert updates, and **predictive prefetching**: `CudaDevice`
  in `mmh3-moe` uses 3 rotating regions with a background loader thread, pinned memory, and
  CUDA events for async copy/compute overlap. The loader thread reads expert weights from GGUF
  into pinned memory, then uses `mmh3_cuda_copy_to_device_async` on a dedicated copy stream.
  `loaded`/`done` events synchronize the copy stream with the default compute stream, enabling
  I/O–compute overlap. `upload` is non-blocking (queues the copy and returns immediately);
  `synchronize` waits for the specific generation to complete. 3-region ping-pong for cold
  experts; resident `DeviceBuffer` per slot for hot experts. **Hot-expert buffer updates**
  are now supported: resident experts can be updated in-place via async copy to their existing
  `DeviceBuffer`. **Predictive prefetching** is now supported: `predict_prefetch()` loads
  experts predicted by the router lookahead during the current layer's computation, enabling
  true I/O–compute overlap.
- **Device factory** (`device_factory.rs`): unified `ExpertDevice` enum with `DeviceBackend`
  enum (Cpu/Metal/Cuda) and `DeviceConfig` for easy device creation. Default backend is
  platform-appropriate (Metal on macOS, CUDA on Linux).
- The decoder targets plain `qwen3moe` checkpoints. Hybrid models (`qwen35moe`) with SSM layers,
  fused QKV, shared experts or Q8_0 expert matrices need additional layers.
- Expert matrices in Q4_K and Q6_K stream; other K-quants and I-quants are recognized in headers
  but not dequantized. Q8_0 reads are available for header parsing only.
- Reads within `prefetch()` are synchronous; the background loader thread and CUDA event overlap
  from `mmh3_cuda::streaming` will be wired in next.
- The CPU decoder is a correctness reference: it dequantizes experts into f32 and uses scalar
  matvec, so it is far too slow for interactive 30B generation. It exists to verify routing and
  numerics before a GPU backend is attached.

## Tests

```sh
cargo test -p mmh3-moe
```

The suite covers dequantization against known blocks, GGUF parsing, LRU/eviction, routing
prediction, memory planning and an end-to-end stream over a synthetic 2-layer/4-expert GGUF.
