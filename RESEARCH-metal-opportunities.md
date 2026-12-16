# Rust/Metal 推理算子级加速机会调研（Apple M1 / 16GB）

调研范围：LLM 解码、DiT、音频/视频解码器的热点；仅研究分析，无代码改动。
本地证据：`crates/mmh3-metal/src/ops.rs`、`native/runtime.swift`、`kernels/ops.metal`、`crates/mmh3-ace/src/{lm_metal,dit_metal,decoder_metal}.rs`。

---

## 总览（按可操作性/收益排序）

| # | 机会 | 可操作性 | 预估收益 | 适用阶段 |
|---|------|---------|---------|---------|
| 1 | LM 单 token GDN 融合成 1 个 kernel（复用 DiT 已验证的 `spec_gdn_scan_fused`） | 高 | 每层 dispatch 数 ~14→1，GDN 部分 5–10x | LM decode |
| 2 | Q8_0 GEMV 改成「一个 SIMD group 负责一行」并行归约（MLX `qmv_fast_impl` 思路） | 高 | LM head 2–5x | LM decode |
| 3 | 全模型一 token 一 command buffer（消除每 op 等待/CPU 往返） | 高 | 端到端 2–5x（取决于当前 dispatch 占比） | LM decode |
| 4 | 去掉 decoder 的 per-slice `synchronize`：双缓冲 + fence，或改用 `conv2d_tiled` | 中-高 | decoder 阶段 1.3–3x | decoder |
| 5 | 大词表：Gumbel-Max fused epilogue（FlashSampling）/ 词表分块 top-k 归约 | 中 | logits 阶段 1.5–3x；端到端 5–10% | LM decode |
| 6 | fused epilogue（RMSNorm+SiLU+残差进 GEMM） | 中 | 每层省 2–5 dispatch，1.2–1.5x | LM/DiT |
| 7 | chunkwise WY/UT GDN（训练/prefill 算法）用于单 token | 低 | 单 token 无收益；仅 speculative verify 时有 | 仅 batched/spec |
| 8 | Q8_0→INT4/MXFP4 | 中-低 | 存储/带宽 2–4x 但 M1 无 FP4 算力，需实测 | 全阶段 |

---

## 1. Gated DeltaNet / linear attention 的 chunkwise 并行算法

### 发现

**算法本身：**
- DeltaNet 的 chunkwise 并行来自 Yang et al., *Parallelizing Linear Transformers with the Delta Rule over Sequence Length*（NeurIPS 24，[blog Part II](https://sustcsonglin.github.io/blog/2024/deltanet-2/)）与 [FLA delta_rule README](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/delta_rule/README.md)。核心是用 WY 表示把 chunk 内的 Householder 累积乘写成矩阵式，得到 `T = (I + tril(diag(β)KKᵀ, −1))⁻¹ diag(β)`、`W = TK`、`U = TV`，再用 GEMM 完成 `S = S⁰ + Kᵀ(U − W S⁰)`、`O = Q S⁰ + (QKᵀ⊙M)(U − W S⁰)`。
- Gated DeltaNet（[arXiv:2412.06464](https://arxiv.org/abs/2412.06464)，ICLR 2025）把 gating 与 delta rule 结合，论文明确给出「parallel training algorithm optimized for modern hardware」，同样以 chunkwise/矩阵乘形式为主。
- 关键判断：**这些 chunkwise 算法并行的是「序列长度维度」**，目标是训练/长 prefill。单 token decode 时 chunk 长度 C=1，`T`/`W`/`U` 退化为标量/向量，WY 的 C×C 求逆毫无收益，反而增加开销。

**对我们热点更对路的方案（已被自己代码验证）：**
- 本地 DiT 已经用 `spec_gdn_scan_fused`（[ops.metal:2504–2624](/Volumes/ext-data/projects/mmh3/crates/mmh3-metal/kernels/ops.metal#L2504-L2624)）把「conv1d(SiLU) → q/k L2norm → delta 递推 → gated RMSNorm epilogue」整段放进一个 threadgroup 内顺序扫描，注释写明替代「~14 dispatches per position」，一次 dispatch/layer。这本质上就是「单 token 版融合 scan」的现成模板：把外层 `for step in 0..len` 去掉，state 从 device buffer 载入/写回即可。
- LM 当前路径（[lm_metal.rs:162–204](/Volumes/ext-data/projects/mmh3/crates/mmh3-ace/src/lm_metal.rs#L162-L204)）确实是逐 op dispatch：`norm → qkv GEMV → z GEMV → a/b GEMV → conv1d_step → expand_qkv → softplus → multiply → sigmoid → delta_step → norm → silu → mul → out GEMV → add → post-norm → gate/up → concat → swiglu → down → add`，约 20+ dispatch/layer。其中 GDN 段（conv+expand+delta+softplus+sigmoid+gated norm）约 8–12 个。
- 旁证：TESSL 的 decode fusion（[github.com/bharathvbcr/tessl](https://github.com/bharathvbcr/tessl)）把 add+RMSNorm、gate/up GEMV+SiLU 融合，Qwen3.5-2B 每 token dispatch 从 273→225（24 层，每层省 2–4 个）。说明「小 op 融合」在 Apple GPU 上确实能省可观时间。
- 若引入 speculative decoding / 多 token verify，chunk C=4–8 时 chunkwise GEMM 形式才有意义；MLX 的 qmv_mma 正是为 6–16 行设计（见第 3 节）。

**M1 可行性：**
- 融合单 token scan：**高**。DiT 路径已在 M1 上跑通，同样的 threadgroup 拆分（256 线程、state 分布、threadgroup 归约）可直接复用。M1 是 Apple GPU Family 7，32 线程/SIMD group（[Apple G13 架构参考](https://dougallj.github.io/applegpu/docs.html)）。
- chunkwise WY/UT GEMM：**中-低**。M1 峰值 2.6 TFLOPS FP32、无专用 tensor core（[Notebookcheck M1 GPU specs](https://www.notebookcheck.net/Apple-M1-GPU-Benchmarks-and-Specs.503610.0.html)）；C×C 求逆 + 多次 GEMM 在 C 小时不划算，且 macOS <26 无 MPP。

### 可操作性评估 / 预估收益
- 融合单 token GDN：**高 / GDN 段 5–10x，整层 1.3–1.8x**。优先做。
- chunkwise WY/UT 用于 decode：**低 / <1.2x**（仅 speculative verify 场景中等收益）。

---

## 2. 大词表 GEMV（280845 × 2048 Q8_0）

### 发现

**规模与理论：** embedding 表 Q8_0 字节数 ≈ 280845×2048×34/32 ≈ **611 MB**（[ops.metal:1851–1890](/Volumes/ext-data/projects/mmh3/crates/mmh3-metal/kernels/ops.metal#L1851-L1890) 的 `q8_0_matvec`，一行一个线程，块内 32 字节权重 + 2 字节 f16 scale）。按 M1 带宽 68.3 GB/s，读一遍的理论下限 **~9 ms**；FLOPs 仅 1.2 GFLOP，FP32 峰值 0.44 ms，**算术强度 1.88 FLOP/byte，纯带宽瓶颈**。这是全 LM 单 token 里最大的单点（2GB 总权重中的 611MB，占 30%）。

**「只算 top-k 候选」的成熟度：**
- **FlashSampling**（[arXiv:2603.15854](https://arxiv.org/html/2603.15854)，2026，代码 [FlashSampling/FlashSampling](https://github.com/FlashSampling/FlashSampling)）给出最成熟的方案：把采样融合进 LM-head GEMM 的 epilogue，**逐词表 tile 在片上算 logits，加 Gumbel 噪声，每 tile 只保留 1 个候选，最后一次小归约**。不物化 [B,V] logits，不需要 softmax/prefix-sum，数学上精确（argmax 可对分区分解）。端到端 vLLM 上 TPOT 降低最高 10%，单 GPU 采样占 kernel 时间从 6–13% 降到 2–6%。这比「只算候选再二次算 logits」更彻底。
- 相关：**SonicSampler**（[arXiv:2607.20475](https://arxiv.org/html/2607.20475)）统一 tile-aware 采样/speculative verify kernel；**Qrita**（arXiv:2602.01518）用 pivot 截断加速 top-k/top-p；**近似 top-k for parallelism**（Key et al., arXiv:2412.04358）用近似换并行度；**sampled softmax**（Rawat et al., 2019）用随机子集换训练/解码速度——但这些要么近似，要么仍需先物化 logits。
- **动态词表 / q-sample**：没有找到成熟、可直接落地的「只算少量候选词」的工业方案用于解码；采样 softmax 类方法主要用于训练 loss。原因是 greedy/top-p 的候选位置无法预知，任何「先筛后算」都需要一次全量扫描，等于把 GEMV 读权重做两遍。FlashSampling 的「边算边筛」是唯一同时满足精确与省带宽的形态。

**为什么 vLLM 用 split vocab：**
- vLLM 的 `get_top_k_tokens(lm_head, hidden_states, k)`（[logits_processor API](https://docs.vllm.ai/en/latest/api/vllm/model_executor/layers/logits_processor/)）明确写着"vocab-parallel top-k without all-gathering full logits"，通信量从 O(batch·V·tp) 降到 O(batch·2k·tp)。
- [PR #50465 batch-sharded sample](https://github.com/vllm-project/vllm/pull/50465)：TP 下每个 rank 只算 `V/P` 的 logits，然后沿 batch 维 all-to-all，得到 `[batch/P, V]`，避免全量 logits 的 O(batch·V) 物化与 all-gather；峰值 logits 内存降 1/P，并可并行执行 top-k/top-p/spec 验证。
- 本质原因：**LM head 的 GEMM 输出按词表维天然可拆，且采样规约（max/top-k）满足分区分解**。在 TP 机器上这是零成本并行；在单机 M1 上没有多 rank，但「按词表 tile 分块 + 每 tile 局部 argmax + 小归约」仍然有价值——它让 611MB 权重流式读取时不落 1.1MB FP32 logits，并省掉第二次扫描。
- 注意：vLLM 的动机还包括 speculative decoding 的 draft logits 内存（`O(max_reqs·num_spec_tokens·V)`），batched 场景收益远大于单序列。

### 可操作性评估 / 预估收益
- fused Gumbel-Max / tile top-k 进 GEMM epilogue：**中**。需要重写 `q8_0_matvec` 为按 tile 归约 + 两阶段 kernel；收益主要来自省 1 次 logits 写+读和采样 kernel（~2–4 ms/token + 采样开销），**1.5–3x（logits 阶段），端到端 5–10%**。
- 仅做词表分片但单机：**低**。单机无 TP，分片只改善 cache 局部性，<1.2x。

---

## 3. Q8_0 vs INT4/INT2 vs MXFP4、MLX GEMV kernel、Metal Matrix Multiplier 边界

### 发现

**格式权衡：**
- Q8_0 = 每 32 权重 34 字节（1 byte/weight + f16 scale），**[1.0625 B/param]**。
- INT4 = 0.5 B/param；INT2 = 0.25 B/param。MXFP4 = 4-bit E2M1 + 每 32 个一组 1 字节 power-of-two scale ≈ 0.5625 B/param；NVFP4 用 16-element block + 实值 scale，元数据更多（[Black Sheep AI 指南](https://baa.ai/guides/nvfp4-mxfp4-mlx-apple-silicon.html)）。
- **M1 没有 FP4 tensor unit**。Apple Silicon 上 MXFP4/NVFP4 主要是存储/带宽收益，重计算通常先反量化到更宽类型再算；「低于 4 bit 是悬崖式的精度损失」（同上来源）。MLX 内建量化是 affine int group quant（2/3/4/6/8 bit，带 scale+bias），与 microscaling FP4 不同。
- Apple Silicon 推理 profiling 论文（[arXiv:2508.08531](https://arxiv.org/html/2508.08531v1)）指出 dequantization overhead、compute throughput、memory bandwidth 是三大瓶颈；decode 阶段权重流式读取是带宽受限，因此降 bit 的直接收益是线性于 bit 数的带宽下降。
- 对本场景：LM head 611MB(Q8_0) → INT4 **288MB（~4.2 ms 带宽下限）** → INT2 **144MB（~2.1 ms）**。但 M1 上 INT2/INT4 的反量化 ALU 成本与精度损失需实测；Q8_0 保留精确反量化值，是当前稳妥基线。**建议优先把 lm_head 单独降到 INT4，而不是全模型**。

**MLX 的 GEMV kernel 思路：**
- MLX 量化 kernel 在 [quantized.h](https://github.com/ml-explore/mlx/blob/main/mlx/backend/metal/kernels/quantized.h) 提供 `qmv_fast_impl<T,group_size,bits,partial_rows>`、`qmv_loop`：一个 SIMD group 协作处理一行，每线程 `packs_per_thread` 个打包权重，块内先整数/定点累加再乘 scale，最后 simd 归约。关键点是 **32 个 lane 分摊 K 维归约**，而我们当前的 `q8_0_matvec` 是**一个线程串行扫完整行 2048 维**（ops.metal:1860），只有 280845 个线程、每线程 64 个 block，并行度虽够但单线程延迟高、访存合并差。
- MLX 另有 [PR #4712](https://github.com/ml-explore/mlx/pull/4712)（已合并，2026-10）：为 6–16 行增加 `qmv_mma`（M1–M4，用 8×8 simdgroup matrix）与 `qmv_nax`，每块权重只读一次、在 matrix unit 上乘多行。M1/M2 上 batch 6–16 提速 ~3x，新架构 ~2x；**batch 1 无变化**。结论：单 token 场景不适用，但 speculative verify（一次验证 4–8 个 token）直接受益。

**Metal Matrix Multiplier vs 自定义 simdgroup kernel 的边界：**
- MPS `MPSMatrixMultiplication`（本地 [runtime.swift:653–706](/Volumes/ext-data/projects/mmh3/crates/mmh3-metal/native/runtime.swift#L653-L706) 按 `m/n/k/halfInputs` 缓存）适合 M≥16 的常规矩阵乘；单 token 时输出只有 1 行，32×32 tile 中 97% 是 padding（[inferno.rs IV.4](https://inference.yashkothari.dev/post/act-iv-04-one-command-buffer/) 原话），必须用专用 GEMV/simdgroup kernel。
- Apple 的 MPP `mpp::tensor_ops`（[matmul.metal](https://github.com/ml-explore/mlx/blob/main/mlx/backend/metal/kernels/quantized.h) 同类思路）要求 macOS 26 + apple7 家族，本地 runtime 已做 `supportsFamily(.apple7)` 与 `#available(macOS 26)` 检查。M1 属于 apple7，但需系统版本到位；MPP 适合 batch≥8 的量化乘，单 token 仍走 custom GEMV。
- 结论边界：**M=1 → custom SIMD-group GEMV；M=6–16 → qmv_mma/simdgroup 8×8；M≥32 → MPS/MPP**。

### 可操作性评估 / 预估收益
- GEMV 改 SIMD-group 并行归约：**高 / 2–5x（LM head）**。
- lm_head 单独 INT4：**中 / 带宽 2x，端到端收益取决于反量化实现，估计 1.2–1.8x**。
- 上 MPP/matrix multiplier 做单 token：**低 / <1x**（tile 浪费）。

---

## 4. Metal fused epilogue、kernel 融合、command buffer 批处理

### 发现

- **一 token 一 command buffer** 是 Apple GPU 解码的公认做法。llama.cpp Metal 后端「walk the compute graph，把所有 op 编码进一个 command buffer，提交一次，等一次」；[inferno.rs IV.4](https://inference.yashkothari.dev/post/act-iv-04-one-command-buffer/) 实测：每次 dispatch+wait 的开销是 fraction of a ms，一次 decode 197 个 matvec 就会变成 200 次往返；改成 hand-encode 507 个 dispatch 进一个 buffer 后只等一次。
- 本地 runtime 已经做了**自动批处理**：`Context::pending` 积累 op，`encoded()` 每 64 op `flush(leaving: 2)`，`inFlightLimit=2`（[runtime.swift:17–22, 119–178](/Volumes/ext-data/projects/mmh3/crates/mmh3-metal/native/runtime.swift#L17-L22)）。这比 inferno.rs 的朴素实现好。但**任何 `to_f32()`/`synchronize()` 都会打断批处理**（`Buffer::to_f32` 内部先 `synchronize`）。LM decode 的 `logits()` 返回 `Vec<f32>` 到 host 做 `pick`（[lm_metal.rs:505–526, 574–575](/Volumes/ext-data/projects/mmh3/crates/mmh3-ace/src/lm_metal.rs#L505-L526)），必然每 token 一次全 drain——这是必要的读回，但可以把 softmax/采样也放 GPU（见第 2 节），只回读 4 字节 token id。
- fused epilogue 实例：DiT 的 `spec_gdn_scan_fused` 已把 RMSNorm+SiLU+残差式 gate 融进扫描尾部；`add_norm_pack`（ops.metal:892）已把「x + delta·gate → RMSNorm → modulation」融合；TESSL 也有 add+RMSNorm、gate/up+SiLU 融合（273→225 dispatch）。MLX/FlashSampling 展示 GEMM epilogue 融合采样。
- Metal 实现要点：同一 command buffer 内连续 compute encoder 对 tracked resource 自动插入 hazard barrier（[WWDC22 Go bindless with Metal 3](https://developer.apple.com/videos/play/wwdc2022/10101/)），所以把小 op 拆成多个 encoder 但不 commit 是安全的；只有 heap/untracked resource 才需要显式 Fence/Event/MemoryBarrier。

### 可操作性评估 / 预估收益
- 把 `logits()` 采样移到 GPU、避免 1.1MB logits 回读：**中 / 端到端 1.1–1.3x**。
- 更多 fused epilogue（norm+silu+residual 进 GEMV）：**中 / 每层省 2–5 dispatch，1.2–1.5x**。
- command buffer 批处理：**已基本具备**，剩余收益来自减少 host 读回次数，**中 / 1.2–2x**。

---

## 5. 理论上限分析（roofline）

参数：M1 带宽 **68.3 GB/s**，峰值 **2.6 TFLOPS FP32**（[Notebookcheck](https://www.notebookcheck.net/Apple-M1-GPU-Benchmarks-and-Specs.503610.0.html)）；架构 128-bit LPDDR4X-4266、Apple GPU Family 7。

| 阶段 | 权重体积（给定） | 带宽下限（读一遍） | 实测（已知） | 距离上限 |
|------|----------------|------------------|-------------|---------|
| LM decode（Q8_0） | ~2.0 GB | **29.4 ms/token**（理论 34 tok/s） | **140 ms/token**（0.14s） | **~4.8x** |
| └ 其中 lm_head | 611 MB | **9.0 ms** | 未知（需 profile） | ≥1.5–3x（见第2节） |
| DiT 去噪一步（INT8） | ~3.5 GB | **51.5 ms/step** | 未给 | 待实测；GDN 已融合，主要看 attention/linear |
| decoder（FP32） | ~0.3 GB | **4.4 ms/次** | 未给；per-slice sync 额外开销 | 待实测；去掉同步预计 1.3–3x |

补充：
- LM 全层 FLOPs 若按 2×2GB/1.06B ≈ 3.8 GFLOP（近似），FP32 峰值 1.5 ms ≪ 29.4 ms，**全阶段带宽受限**；优化方向应全部指向「少读字节、少 dispatch、少回读」，而不是算力。
- DiT INT8 3.5GB / 68.3GB/s = 51.5ms，说明一次去噪的绝对下限就在 ~50ms；若实测远超 100ms，主要看 attention 与 GEMM 的 batching。
- decoder 0.3GB 只有 4.4ms 下限，若当前几百 ms，几乎全部是 dispatch/同步/im2col 开销，优化空间最大。

**结论**：LM 离理论上限 ~5x，decoder 可能离上限一个数量级。最值得先做的是「减少 dispatch + 消除 host 同步」，其次才是降精度。

---

## 6. conv2d_im2col 每片 synchronize 的根因分析与替代设计

### 现场证据（本地源码）
- [ops.rs:940–1018](/Volumes/ext-data/projects/mmh3/crates/mmh3-metal/src/ops.rs#L940-L1018)：每 64MiB 切片执行 `spec_columns2d`（写 cols）→ `cols.linear(weight)`（MPS GEMM）→ `add(bias)`，然后**每片 `device.synchronize()`**。注释：「without it, large in-network im2col chains corrupt outputs (cos vs CPU reference drops to ~0.97 at 128-frame chunks; any per-slice drain point fixes it, stride>=4 does not)」「isolated im2col calls are correct even unsynced」「Root cause unidentified despite testing recycle-path variants ... and hold-cols buffering」。
- runtime 关键机制（[runtime.swift](/Volumes/ext-data/projects/mmh3/crates/mmh3-metal/native/runtime.swift)）：
  - 单 command buffer 批处理，`inFlightLimit = 2`（最多 2 个已提交 batch 可并发执行）。
  - `allocatedSinceSync + bytes > 256MB` 时 `flush(leaving: 1)`（第 465–467 行）——64MiB 的 cols + 输出，约 4 片触发一次。
  - `recycle()`（第 180–203 行）：被释放的 buffer 若 `pending == nil && inFlight.isEmpty` 直接进 `reusable`，否则进 `retired`；`flush` 把 `retired` 绑到**当前正在提交的 batch**，该 batch 完成后才回到 `reusable`。
  - `MPSMatrixMultiplication` 对象按 shape 缓存在 `ctx.products`（第 682–693 行），可能同时被多个 in-flight command buffer 编码。
  - 所有 buffer 用 `makeBuffer(options: .storageModeShared)` 创建，**默认是 tracked resource**。

### 最可能的根因（按概率排序）

**H1（最可能）：跨 command buffer 的 scratch 生命周期竞态，由 2-deep in-flight 流水 + 256MB flush 阈值触发。**
- 「任何 drain 点都修好」= 只要把并发 batch 数降到 1 就正确；「stride>=4 不修」= 不是索引/越界问题而是时序问题；「isolated 调用正确」= 单个 batch 内没有 hazard。三条证据同时指向 batch 间重叠。
- 具体可疑点：`retired` 在 `flush` 时被绑到「当前提交」的 batch，但其中的 buffer 可能最后一次被**更早的 batch** 读取；若更早 batch 已完成而当前 batch 仍在跑，释放时机偏保守（不会 race）。反过来，若某 buffer 在 `pending == nil && inFlight.isEmpty` 的短暂窗口被放入 `reusable`，而实际上还有 GPU 工作（例如上一个 `complete()` 刚返回但 GPU 写还未全局可见），就会 race。`storageModeShared` 在 CPU/GPU 之间需要显式可见性语义，Metal 只保证 command buffer 完成时的内存序。
- 该假说可用 GPU capture 直接验证。

**H2：缓存的 MPSMatrixMultiplication 对象在多个并发 command buffer 间复用。**
- MPS kernel 内部可能使用 untracked scratch/状态；同一 kernel 对象被编码进两个并发执行的 command buffer（inFlightLimit=2）可能导致内部临时缓冲覆盖。drain 消除并发后正确，与此一致。

**H3：MPS GEMM 与后续 compute encoder 之间缺少显式 barrier。**
- 理论上 tracked resource 由 Metal 自动插入 barrier（[WWDC22](https://developer.apple.com/videos/play/wwdc2022/10101/)），但 MPS 内部可使用 untracked 资源；在特定 macOS 版本上，MPS 写 → compute 读的跨 encoder 顺序可能不可靠。

**H4（较低）：`spec_columns2d` 自身越界/重叠写**——已被「stride>=4 不修、isolated 正确」基本排除。

### 如何诊断（最小改动）
1. 打开 **Metal API Validation** 与 **Shader Validation Layer**（设置 `MTL_SHADER_VALIDATION=1`，或用 Xcode/GPU Capture 的 validation options），看是否有 hazard/use-after-free 报告。
2. 用 `MTLCaptureManager` 抓一次 128-frame chunk 的 GPU frame，检查：
   - 是否真的有 2 个 command buffer 重叠执行、共享同一 `cols`/`y` 地址；
   -  corruption 第一次出现在哪个 encoder（columns2d / MPS / add / 下一个 columns2d）。
3. 临时把 `inFlightLimit` 改成 1（只影响本路径），看是否等价于 per-slice sync 且仍保留 encoder 级流水——这能区分 H1/H2 与 H3。
4. 给 `cols`、`y` 打 `MTLFence` 做 reader/writer 隔离，观察是否修复（区分 H3）。

### 正确的 double-buffer / fence 替代方案（推荐顺序）

**方案 A（最省事、收益已足够）：用 `conv2d_tiled` 替代 im2col。**
- 本地已实现（[ops.rs:1020–1058](/Volumes/ext-data/projects/mmh3/crates/mmh3-metal/src/ops.rs#L1020-L1058)，kernel 在 [ops.metal:2433](/Volumes/ext-data/projects/mmh3/crates/mmh3-metal/kernels/ops.metal#L2433)）：16×16 输出 tile × 8 输出通道/threadgroup，输入 tile 走 threadgroup memory，**不物化 im2col、不 per-slice 同步**。注释明确写 "no per-slice host synchronization"。直接从根上消灭这条链。代价是需要验证 1×1 / 3×3 / transpose 各几何的性能是否优于 im2col+GEMM。

**方案 B（保留 im2col）：双缓冲 + 显式 fence。**
- 为 `cols` 和 `y` 各准备 2 套 buffer（A/B），切片 i 用 `i % 2`，下一片用另一套；由于同一 command buffer 内后续 encoder 自动等待前序写，只要保证**片 i+2 不会在片 i 的读完成前复用同一 buffer**即可。
- 更稳妥：在 runtime 暴露 `MTLFence` 桥：
  - writer 末（`spec_columns2d`、`add` 之后）：`encoder.updateFence(fence)`；
  - reader 前（下一个 `spec_columns2d` 读上一片 `y`、`linear` 读 `cols`）：`encoder.waitForFence(fence)`；
  - 双缓冲时两套 fence（fence[0]/fence[1]）交替。
  - 若 buffer 来自 heap 或标记 untracked，则 **fence 是必需的**（[WWDC22](https://developer.apple.com/videos/play/wwdc2022/10101/) 明确指出 untracked 资源必须显式表达依赖）。
- 同时把 `flush` 的 retired 归属改为「绑定到 buffer 最后一次被读的那个 batch」，并在 `reusable` 取出前加 generation 校验（类似 mmh3-cuda 的 `drain_matching(slot, generation)` 模式，[metal_device.rs:561](/Volumes/ext-data/projects/mmh3/crates/mmh3-moe/src/metal_device.rs#L561)）。

**方案 C（保守但无 host 往返）：每 N 片做一次 `flush(leaving: 0)` 而非 `device.synchronize()`。**
- 注意 `flush(leaving:0)` 内部仍是 `waitUntilCompleted`，等价 host 等待，只是不额外做别的；收益有限。真正消除等待需要 A 或 B。

### 可操作性评估 / 预估收益
- 方案 A（切 `conv2d_tiled`）：**中-高 / 1.3–3x（decoder）**，且代码已存在，风险最低。
- 方案 B（双缓冲 + fence）：**中 / 1.3–2x**，需改 runtime.swift 增加 fence API，工作量中等。
- 诊断先行（GPU capture + validation）：**高 / 0x（但决定后续方向）**。

---

## 附：核心来源清单
1. Gated DeltaNet 论文 — https://arxiv.org/abs/2412.06464
2. DeltaNet chunkwise 推导（FLA） — https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/delta_rule/README.md
3. DeltaNet Explained Part II — https://sustcsonglin.github.io/blog/2024/deltanet-2/
4. FlashSampling（fused exact sampling） — https://arxiv.org/html/2603.15854
5. vLLM vocab-parallel top-k — https://docs.vllm.ai/en/latest/api/vllm/model_executor/layers/logits_processor/
6. vLLM batch-sharded sample PR — https://github.com/vllm-project/vllm/pull/50465
7. MLX quantized kernels — https://github.com/ml-explore/mlx/blob/main/mlx/backend/metal/kernels/quantized.h
8. MLX qmv_mma/nax PR — https://github.com/ml-explore/mlx/pull/4712
9. NVFP4/MXFP4 on Apple Silicon — https://baa.ai/guides/nvfp4-mxfp4-mlx-apple-silicon.html
10. Apple Silicon inference profiling — https://arxiv.org/html/2508.08531v1
11. M1 GPU 规格 — https://www.notebookcheck.net/Apple-M1-GPU-Benchmarks-and-Specs.503610.0.html
12. Apple G13 架构 — https://dougallj.github.io/applegpu/docs.html
13. Metal resource synchronization / WWDC22 bindless（fence 语义） — https://developer.apple.com/videos/play/wwdc2022/10101/
14. One command buffer per token（llama.cpp 做法） — https://inference.yashkothari.dev/post/act-iv-04-one-command-buffer/
15. TESSL decode fusion — https://github.com/bharathvbcr/tessl
