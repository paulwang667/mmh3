# 阶段 A 实现计划：低成本提速（block-0 预取 + prompt embedding 自动缓存）

状态：v1.0（2026-12-08）——**阶段 A 收尾（用户选择 C）**
依据：PROPOSAL-metal-int4.md §8.2 决策（先做阶段 A，1-2 周）
目标：不改权重格式、不碰量化内核、不动生成质量，减少 16 GB Mac 上的固定开销。

### 最终进度

- ✅ **A2.1 自动 context 缓存**：`src/context_cache.rs` + `generation.rs` 接入；
  `--no-context-cache` 开关；`tests/context_cache.rs` 三项测试通过。
  16 GB M1 实测：同 prompt 第二次运行日志出现 `took the prompt states from the cache`，
  TE 编码 18.1 s 消失；`--no-context-cache` 恢复编码 19.1 s。
- ❌ **A1 block-0 预取：取消**（深入调研后否决，收益 < 0.1%）：
  1. macOS 上 `DirectFile` 用 `F_NOCACHE` 刻意绕过页缓存
     （`crates/mmh3-core/src/direct_file.rs`），预热页缓存无效；
  2. `Stream::settle(w, work_bytes)` 需要 TE 编码后才已知的序列长度，且 settle 会
     重建 loader 与 region，TE 阶段提前读的 region 会被丢弃；
  3. 真正跨阶段预取需给 Stream 加"预热-移交"API 并改 settle 重置逻辑，属动流式
     核心的中等风险改动；收益上限仅首步 ~0.2 s（block ~0.4 GB @ 2 GB/s），
     相对单步 40–250 s 可忽略。最初"省 1–5 s"的估算未读透上述两点，作废。
- ✅ **A3 文档**：`docs/usage.md` 加 `--no-context-cache`；`docs/metal.md` 新增
  "On a 16 GB Mac" 章节（四组实测表 + 推荐设置 + 注意事项）。
- ⏳ **M5 复测**：当前机器是 M1 Mac mini 16 GB，无法代执行；需用户在 M5 MacBook 上
  跑 `make generate` 与 6 图 ref2va，把墙钟/驻留块/swap 补入 docs/metal.md。不阻塞任何代码。

## 0. 现状与机会（代码事实）

### 0.1 阶段串行是结构性的

`src/generation.rs:828-831`：

```rust
// The prompt is encoded before the DiT is read, so the text encoder is gone by the time the
// DiT arrives and the device holds one checkpoint at a time.
```

即：TE 全量流式编码（14–69 s）→ 参考图编码（4–8 s）→ DiT 加载（0.1–11 s）→
采样。**TE 阶段磁盘读线程、GPU 都不忙（TE 是逐层串行读+算），DiT 的 weights
读盘完全空闲。** 这就是 block-0 预取的窗口。

### 0.2 流式内核已有预取原语

`crates/mmh3-metal/src/streaming.rs` 的 `Stream` 已实现三区域轮转读盘：
- `insert()` 把 unit 登记进 Files/Units；
- `enter(index)` 在需要某 unit 时触发 `request()`（后台 `weights` 线程读取）；
- `settle()` / `leave()` 管理区域生命周期。

`MetalDiT::load_fitting()`（`dit.rs:137-180`）构造 `Stream::new("DiT blocks", ...)`。
所需改动只是**把构造时机提前 + 暴露一个预热入口**，不需要新读盘线程。

### 0.3 embedding 复用已有完整闭环，只差自动化

- `--save-context path`：把编码后的 `context` F32 tensor 写成 safetensors，
  并附带 `prompt` 元数据（`src/image.rs:453-463`，video 侧同构）；
- `--context path`：加载该文件，直接跳过 TE（generation.rs:803-817）。
- 实测 TE 编码 14–69 s；对同一 prompt 重复生成（抽卡/调参）这是纯浪费。

**缺口**：需要用户手工指定文件路径；文件名不含 prompt hash，容易错配；
server 模式没有按 prompt 自动缓存。阶段 A 把它变成"自动、按内容寻址、有失效检查"。

## 1. 任务 A1：DiT block-0 跨阶段预取

### 设计

在 TE 编码开始前，把 DiT 的**文件头 + 第 0 块的权重读取**提前启动：

1. `src/generation.rs` 当前顺序（约 700–850 行）：`prepare_workers` →
   `encode_context` 闭包 → `dit_shape` → DiT 加载 → 采样。
2. 新增函数 `start_dit_prefetch(options, dit_file)`：
   - 用 `dit_shape()` 已有的 SafeTensors 映射（只读文件头，零成本）拿到 `config`；
   - 提前调用 `MetalDiT::load_fitting()` 的**流式构造部分**（`dit.rs:144-179`）：
     构造 `Files`/`units`/`Stream`，但**不构造完整 DiT 对象**（time_table 等 host 数据
     可以稍后读）；
   - 对 unit 0（token_refiner.blocks.0 或 blocks.0，取决于 refiner_layers）
     调用 `Stream::enter(0)` 触发读盘，把 region 留在轮换槽中；
   - 返回这个"预热中的 Stream"给后续 DiT 加载使用。
3. 把预取结果传给 `MetalDiT::load_fitting`：新增
   `load_fitting_with_stream(file, prefix, warm_stream)` 变体，或让
   `load_fitting` 接受一个可选的 `Arc<Mutex<Stream>>`（API 细节 P1 定）。
4. **时序保证**：预取读的是第 0 块，TE 阶段结束前必然读完（一块 ~0.4 GB，
   @2 GB/s ≈ 0.2 s；TE 编码 ≥14 s）。`enter(0)` 已经会等待 region 就绪，
   所以后续第一步不会读到半页。
5. CUDA 后端：`#[cfg(feature = "metal")]` 门控，CUDA 不变（它的权重常驻）。

### 风险与护栏

- **显存**：预热 region 占 ~0.4 GB，TE 阶段 GPU 上还有 vision tower（参考图时）。
  用 `fits(0.4 GB)` 检查；不满足则静默跳过预取（退化为现状）。
- **ref2va 参考图编码**：参考图走 VAE encoder（4–8 s），也是空窗，
  预取可以跨越两个编码阶段，收益更大。
- **失败降级**：预取读盘出错只打印 warning，DiT 正常路径重新读该块。
- **确定性**：只是提前读同样的字节，不改任何计算顺序；`--consistent` 不受影响。

### 验收

- 日志新增一行：`prefetched DiT block 0 in X.X s during prompt encoding`；
- 16 GB M1 上 fl2va（2 步）总时长对比基线 16m24s，预期省 1–3 s（I/O 与 TE 重叠），
  ref2va 8 步因每步都流式读块，收益主要在首步，预期省 1–5 s；
- `--consistent` 两次输出逐位一致；golden 不变；
- 24 GB Mac（DiT 全驻留）行为不变（无 Stream，跳过预取）。

### 工作量

1–2 天。

## 2. 任务 A2：prompt embedding 自动缓存

### 设计

复用现有 `--context`/`--save-context` 的 tensor 格式，新增一个**按内容寻址的自动缓存层**：

1. **缓存键**：`sha256(prompt + 参考图列表的文件内容 hash + 模型 digest + tokenizer 版本)`。
   - 纯文本 prompt：键 = hash(prompt)；命中直接跳过 TE。
   - 带 `--reference*` 的 prompt：vision embedding 与图片内容绑定，
     键必须包含所有图片的字节 hash —— 首次实现**先只缓存纯文本**
     （`prompt_references.is_empty()` 分支，即 generation.rs:745-755 的路径），
     参考图场景留到 A2.2。
   - 模型 digest：用 `crate::worker::digest(&file)` 或文件名+mtime，避免换权重后命中旧缓存。
2. **缓存位置**：`~/.cache/mmh3/contexts/<hash>.safetensors`（沿用
   `src/models.rs:137` 的 `cache_file()` / XDG 约定）。
3. **命中流程**（generation.rs 的 `encode()` 闭包）：
   ```
   (Some(prompt), None) 分支开头：
     if let Some(path) = context_cache_path(prompt, ...) {
         if path.exists() { 按 (None, Some(path)) 分支加载; println("context cache hit"); return }
     }
     ... 正常编码 ...
     编码后 write_f32 到缓存路径（原子写：先写 .tmp 再 rename）
   ```
4. **失效/清理**：
   - 缓存文件带元数据 `prompt` / `model_digest` / `created`，读取时校验；
   - `--no-context-cache` 显式关闭；`server` 模式默认开启（同 prompt 重复请求最受益）；
   - 不做 LRU（文件小，单条 ~0.5–2 MB；留给用户 `rm -rf ~/.cache/mmh3/contexts`）。
5. **CLI/文档**：`docs/usage.md` 增加 `--context-cache` / `--no-context-cache` 选项说明；
   `mmh3 generate --help` 同步。

### 风险与护栏

- **context 与 modalities**：带参考图的 prompt 有 `context_modalities`，
  纯文本分支 modalities 为空，缓存只覆盖后者，安全。
- **TE 精度设置变化**：`--linear-precision` / `--attention-precision` 改变会改变 context 数值；
  键里加入这两个选项的字符串值。
- **并发写**：两个进程同时写同一 hash 路径 → 用 `.tmp` + `rename`（POSIX 原子）。
- **缓存污染**：metadata 校验失败 → 删文件并重算。

### 验收

- 同一 prompt 连跑两次：第二次日志出现 `context cache hit`，TE 编码 14–69 s 消失，
  总时长显著下降；
- 改 prompt 一字 → miss；换 TE 权重名 → miss；
- `--consistent` 逐位一致（缓存的 context 必须是同一份 F32）；
- 带参考图的 prompt 不命中（A2.1 范围外），行为不变；
- 24 GB Mac 同样受益（TE 3.4 s，影响小但无副作用）。

### 工作量

A2.1（纯文本）1–2 天；A2.2（参考图，含图片 hash）另 1–2 天，建议首期只做 A2.1。

## 3. 任务 A3：M5 复测 + 文档

1. 在 M5 16 GB 上跑一次 `make generate`（FastH3 4 步）与一次 6 图 ref2va，
   记录墙钟/驻留块/swap，填入 PROPOSAL §1.1 与 `docs/metal.md` 的实测表。
2. `docs/metal.md` 新增"16 GB Mac"小节：实测四/五组数据、推荐配置
   （小画布 + Sol-Attn + int8-fp16 + `--video-vae none`），明确"能跑但慢"。
3. 更新 `docs/usage.md` 的 `--context-cache` 说明。

工作量：1 天（不含 M5 机器调度时间）。

## 4. 总工作量与排序

| 任务 | 工作量 | 依赖 | 风险 |
| --- | --- | --- | --- |
| A1 block-0 预取 | 1–2 天 | 无 | 低（可降级） |
| A2.1 纯文本 context 缓存 | 1–2 天 | 无 | 低（纯缓存） |
| A3 M5 复测 + 文档 | 1 天 | A1/A2 完成 | 无 |
| A2.2 参考图 context 缓存（可选） | 1–2 天 | A2.1 | 中（图片 hash 成本） |

合计 **3–5 天**（不含 A2.2），远低于 INT4 的 9–11 周。
建议顺序：A2.1 → A1 → A3 →（视需求）A2.2。

## 5. 不做的事（明确边界）

- 不改 safetensors 格式、不动 `check_int8_convrot`、不新增量化档位；
- 不引入新的 GEMM/反量化内核；
- 不改采样器、调度器、注意力算法；
- 不碰 CUDA 后端（除参数解析的 cfg 门控外）；
- 不做步间缓存（TeaCache）——那是 PROPOSAL §7 的独立议题，本阶段不引入。
