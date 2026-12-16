# ACE Music OpenAI 兼容服务：流式音频产品化调研报告

> 调研时间：2026-12-16；调研范围：OpenAI 音频 API 标准、流式生成架构、session/续写/编辑、资源调度、可观测性与评测。仅研究，未写代码。
> 本地依据：`crates/mmh3-ace/src/bin/serve.rs`、`crates/mmh3-ace/src/engine.rs`、`ace-music/ref-official/`（官方源码与 skills 文档）、`ACE-Music-V1-Flash-硬件评估.md`。网络来源以链接形式inline给出。

---

## 0. 结论先行（按可操作性排序的总表）

| 优先级 | 事项 | 预估工作量 | 收益 | 风险/前置条件 |
|---|---|---|---|---|
| P0 | 补齐 OpenAI 音频 API 兼容细节（audio 入参、delta.audio 语义、finish 序列、usage、obfuscation 容忍） | 1–2 人日 | 高：真正可被 OpenAI 客户端识别，不再只是"长得像" | 协议层，无算法风险 |
| P0 | 将"伪流式"改为窗口化真流式（LM delta → 768 帧 DiT 窗口 → decoder chunk → 稳定 PCM 立即发出） | 3–5 人日 | 最高：首包从"整曲生成时间"降到"一个窗口时间"，是产品化核心差异 | 需搬移官方 timeline.py / decoder `iter_pcm` 逻辑；M1 上窗口耗时可能大于播放时长（见 §4） |
| P0 | 引入 session 抽象（checkpoint / retake / fork / score 输入） | 3–5 人日（先做 checkpoint+retake(seconds)） | 高：续写、重录、A/B 试听、cover 等产品能力的前提 | 需要持久化 token 游标与 latent/PCM 状态 |
| P1 | 请求队列 + 优先级 + 单模型池化（替代裸全局锁） | 2–3 人日 | 中高：多请求公平性、取消、背压、可观测 | 需决定 staged vs streamed 配置 |
| P1 | 观测事件流（first_pcm / stage tok/s / RTF / 内存峰值 / 队列等待） | 1–2 人日 | 中：能定位瓶颈、为评测打基线 | 依赖 P0 流式改动 |
| P2 | 质量评测体系（FAD/CLAP 小样本 + MUSHRA 协议） | 3–5 人日 + 众包成本 | 中：量化回归、对比 INT8/FP32 的听感影响 | FAD 小样本偏差需按论文方法外推 |
| P2 | 模型驻留/精度热切换（参考官方 `/api/model/initialize`） | 3–5 人日 | 视场景：多用户高吞吐时有用 | 16GB 内存下收益有限，见 §4 |

---

## 1. OpenAI 音频 API 最新标准与我们差距

### 1.1 权威规范（来自 OpenAI 官方 API Reference / Guide）

- **请求侧**（[Create chat completion](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create.md)）：
  - `modalities`: `["text","audio"]`，音频模型如 `gpt-4o-audio-preview`、`gpt-audio-1.5`。
  - `audio` 对象：`format` ∈ `wav|aac|mp3|flac|opus|pcm16`；`voice` 为内置音色或 `{id}` 自定义音色。
  - 音频输入：`messages[].content[]` 中 `{"type":"input_audio","input_audio":{"data":base64,"format":"wav"|"mp3"}}`。
  - assistant 历史消息可用 `{"role":"assistant","audio":{"id":"<此前 audio id>"},"content":...}` 引用多轮音频。
- **非流式响应**：`choices[0].message.audio = {id, data(base64), expires_at(unix秒), transcript}`（[同上](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create.md)）。
- **流式响应**（[Chat Completions streaming events](https://developers.openai.com/api/reference/resources/chat/subresources/completions/streaming-events.md)）：
  - `delta.audio` 可分别携带 `id`、`data`（按请求指定格式的 base64 字节）、`transcript`、`expires_at`；**最后一个 audio chunk 只有 `expires_at`，且没有 `finish_reason`**。
  - 真实 token 序列（[openai-node issue #1206](https://github.com/openai/openai-node/issues/1206)，含逐字节样本）：先 `{"audio":{"transcript":"!"}}` → `{"audio":{"id":"audio_…","data":"CAAI…"}}` → 多个 `{"audio":{"data":"…"}}` → `{"audio":{"expires_at":…}}`（无 finish_reason）。
  - SDK 曾因此报错，官方 PR [#1991](https://github.com/openai/openai-node/pull/1991) 修复：必须**累积** audio 字段而非替换，并把仅含 `expires_at` 的尾 chunk 视为终止。
  - chunk 顶层还有 `system_fingerprint`、`obfuscation`（默认存在，可用 `stream_options.include_obfuscation=false` 关闭）、`usage`（需 `stream_options.include_usage=true`，最后一 chunk 给 token 统计，含 `completion_tokens_details.audio_tokens`）。
  - 音频指导文档：[Audio in Chat Completions](https://developers.openai.com/api/docs/guides/audio-chat-completions.md)。

### 1.2 我们 `serve.rs` 的差距清单（依据本地源码逐行核对）

| # | 标准 | 我们现状（serve.rs） | 补齐动作 | 估计 |
|---|---|---|---|---|
| 1 | 请求需识别 `modalities:["text","audio"]` 与 `audio:{voice,format}` | 完全忽略，只读 `caption/lyrics/duration/seed/abc/greedy/temp/top_p`（L263–341） | 解析并校验；把 `plan` 文本映射为 `transcript`；`format` 至少支持 `wav/pcm16`，其他格式拒绝或转码 | 0.5d |
| 2 | 流式 `delta.audio` 多字段语义 | 只用 `{"audio":{"data":…}}`（L434），没有 `id`、`transcript`、`expires_at` 尾包 | 首包携带 `audio.id`；文本 plan 走 `delta.audio.transcript`；末尾发仅含 `expires_at` 的 chunk，**不要**塞 `finish_reason:"stop"`（否则严格客户端会错误） | 0.5d |
| 3 | 非流式 `audio` 对象字段齐全 | 有 `id/data/expires_at/format/transcript`（L496–503），但 `format` 是**非标准位置**（标准在请求里指定，响应里 audio 对象只有 4 字段，某些 SDK 会忽略多余字段但严格 schema 会报错） | 仅输出标准 4 字段；把 lyrics/plan 放 `transcript` | 0.25d |
| 4 | `usage`: prompt_tokens/completion_tokens + `audio_tokens` 细分 | completion_tokens 用 codes 数量（L504–507），prompt 恒 0 | 填入 tokenizer 计数；可加 `completion_tokens_details.audio_tokens` | 0.25d |
| 5 | `stream_options.include_usage` | 未处理 | 流式最后一 chunk 返回 usage | 0.25d |
| 6 | `obfuscation` / `system_fingerprint` | 未输出 | 不是硬性必填（字段 optional），但建议加 `system_fingerprint`；obfuscation 是安全缓解，本地服务可不加 | 0.1d |
| 7 | `input_audio` 输入、assistant 音频多轮引用 | 无 | 若要做"以歌续歌/编辑"必须支持（可与 §3 session 合并） | 1d |
| 8 | chunk 的 `content` 与 `audio.transcript` 重复 | 我们把 plan 同时作为 `content` 发出（L429）。标准允许两者并存，但多数客户端只显示其一；音乐场景建议 plan 走 transcript、content 留空 | 0.1d |
| 9 | HTTP 头 | `Connection: close`、无 `system_fingerprint`、keepalive 用 `: keepalive`（合法 SSE 注释） | 基本可用；建议支持 HTTP/1.1 持久连接降低 TTFA | 0.5d |

> 结论：协议层差距都是**小工程量**，但第 2 项（audio delta 尾包语义）是"真兼容"的分水岭：官方 SDK 对仅含 `expires_at` 的尾 chunk 有特殊处理，我们的实现目前会让严格客户端误判流结束。

---

## 2. 真流式架构：延迟/音质权衡、crossfade、首包目标

### 2.1 行业做法与关键数字

- **ElevenLabs**（[Understanding audio streaming](https://elevenlabs.io/docs/eleven-api/concepts/audio-streaming)）：流式字节是"合成过程的实时输出"，不是先生成文件再切；HTTP SSE 每次几 KB；WebSocket 允许输入未结束时就开始生成，但需在"过早→韵律不自然"与"过晚→延迟大"间权衡（`auto_mode` 自动决策）。TTFA ≈ 合成首个 chunk 的时间；网络 RTT 增加 50–200ms，播放器缓冲再增加（[同文档](https://elevenlabs.io/docs/zh/eleven-api/concepts/audio-streaming)）。generation latency 与 time-to-first-audio 必须分开度量。
- **OpenAI Realtime / Live**：24kHz PCM16 base64 块，WebRTC 端到端 ~100ms、WebSocket ~200ms（[Azure 文档实测对照](https://learn.microsoft.com/zh-tw/azure/foundry/openai/how-to/realtime-audio)；[Realtime 指南](https://developers.openai.com/zh-Hans/api/docs/guides/realtime-conversations)）。这是"对话式语音"的延迟目标，音乐生成不必对齐，但说明 chunk 粒度可以做到 100ms 级。
- **MusicGen streaming**（[HuggingFace 示例](https://huggingface.co/spaces/sanchit-gandhi/musicgen-streaming/blame/445beee863ffb635e895c736cca59baa7ebb12c9/app.py)：EnCodec 50Hz → 每帧 0.02s；不等 1000 步生成完 20s，而是边生成边解码已就绪的 code 帧）；[AIMC 2026 论文](https://zenodo.org/records/22122545) 把策略分为零配置（loop/overlap，延迟高且不稳）与预计算（Trajectory/Crossfade/Parameter Space/Granular，中位延迟 0.03–0.85s，需 11–52s 准备）；MusicGen 生成速度模型 `T_total = T_startup + n_tokens × T_per_token`，小 buffer 下固定启动成本主导。
- **通用 TTS 经验值**（[moonshine chunk-policy.h](https://github.com/moonshine-ai/moonshine/blob/main/core/moonshine-tts/src/chunk-policy.h)：首 chunk 0.6s；边界容差 0.2s；equal-power crossfade 25ms；[PrimeTTS 设计文档](https://huggingface.co/Luigi/PrimeTTS/commit/cb850507014db1481ced65920374c5f43dd4216b)：20–40ms crossfade + 1词 lookahead；[qwen3-tts 真流式提交](https://github.com/CrispStrobe/CrispASR/commit/8c1f853fe5d49727df01fe2f6acac4485d9a65c1)：按 chunk_frames 解码窗口、丢弃 overlap pre-roll、首音频从 ~7s 降到 ~1.1s）。
- **结论性权衡**：chunk 越大 → 上下文越足、音质/韵律越稳、首包越慢；chunk 越小 → 越快但边界伪影越多。20–40ms 均衡/线性 crossfade 是语音界共识；音乐因节拍/和声敏感，官方采用"latent 层锁定前缀 + PCM 层重叠淡入"更稳。

### 2.2 官方 ACE Music 的 timeline.py 做法（我们应直接移植的设计）

本地文件 [`acemusic/timeline.py`](ace-music/ref-official/acemusic/timeline.py) 与 [`pipeline.py`](ace-music/ref-official/acemusic/pipeline.py)、[`audio_decoder.py`](ace-music/ref-official/acemusic/backend/pytorch/audio_decoder.py) 给出了完整的真流式方案：

关键常量（timeline.py L7–13）：`FRAME_RATE=25`、`SAMPLE_RATE=48000`、`SAMPLES_PER_FRAME=1920`、`CODEC_TAIL=480`、`CONTEXT=256`、`HOP=512`、`WINDOW_FRAMES=768`（=CONTEXT+HOP）。

机制：
1. **窗口调度**：`next_window(available, closed)`（L50–64）：当 LM 已产出足够 token（≥256 帧起步，之后每次 +512 帧）才渲染一个 768 帧窗口；重叠 256 帧，其中 `redo=12/16/32` 帧可重写、`locked=overlap-redo` 帧强制锁定为上一窗口结果 → 避免边界抖动。
2. **稳定前缀发布**：`accept()`（L70–107）计算 `stable_pcm_end = end-CONTEXT`（非 final 窗口），只把"不会再被后续窗口改写"的 PCM 提交给客户端（`committed`），其余留在 `pending` 作为可编辑尾部；用 `np.linspace(0,1,fade)` 线性淡入新窗口与 pending 的重叠部分。
3. **首包优化**：`first_packet_latent`（L44–45）允许在完整窗口被 accept 前发布第一个可播放包（pipeline.py L241–261：首个 decoder 调用带 `first_piece=True`，`prefix[:stable_pcm_end]` 立即 append 并保存对应 latent 用于续写）。
4. **decoder 分块所有权**：`iter_pcm()`（audio_decoder.py L116–137）以 `chunk_frames=128`、`chunk_overlap=32` 递归解码，`stable_end = end - overlap//2`；已发布的样本保留原始 chunk 所有权，避免重复/缝隙。
5. **低显存协作**：`pause_lm`（pipeline.py L185–197）：小 GPU 上渲染窗口时暂停 LM（vLLM 保留 KV cache），渲染完再恢复——避免 LM 与 DiT/decoder 抢内存、并保证窗口能在播放完前渲染出来。

我们的 `engine.rs::render_windows`（L475–547）**已实现第 1 点的离线版**：相同 768 窗口、CONTEXT/HOP/REDO、locked 前缀与线性 fade，但一次性算完整首歌，不发布任何中间结果。**我们缺的是 timeline 状态机、first-packet 提前发布、decoder 的 stable chunk 边界、LM 增量驱动。**

### 2.3 首包延迟目标（现实检查）

- 官方实测（[硬件评估.md](ACE-Music-V1-Flash-硬件评估.md)）：M5 Max 48GB MLX 4bit 首音频 10.7s、整曲 55s；RTX 4090 5.9s；8GB 笔记本 12–31.5s。窗口大小 768 帧=30.72s 音频，即"首包"实际是 30s 量级的音乐内容（不是语音的 0.6s）。
- 官方服务文档明确：M2 芯片上 768 帧窗口 DiT 需 41–68s、decoder 18–33s，**窗口渲染慢于 20.48s 播放时长**，因此 Apple 非 Max 芯片官方推荐 staged（整曲一次性）。我们的 M1 16GB 属于这一类（见 §4）。
- **合理目标**：M1 16GB 上"真流式"首包目标应定为**首个 768 帧窗口 DiT+decode 完成的时间**（预估数十秒，需实测），而非秒级；若实测窗口耗时 > 30.72s，真流式只会引入卡顿，此时产品化策略应是"plan 文本即时返回 + 音频整曲返回"或 staged。

---

## 3. Session / 续写 / 编辑：官方能力与我们可移植项

官方 HTTP API（[http-api.md](ace-music/ref-official/skills/acemusic/references/http-api.md)）与源码（`session.py`、`timeline.py`、`options.py`）：

| 能力 | 官方实现 | 我们现状 | 值得移植？ | 工作量 |
|---|---|---|---|---|
| **checkpoint（恢复）**：`Session.save()/restore()`（session.py L63–127）持久化 `state.npz`：token 游标、latent、pending、committed、events；running→paused | 服务重启/暂停后续写 | 无 | ✅ 高优先级：断点续写、故障恢复、异步任务 | 1.5d |
| **retake(seconds, seed)**：`fork(frame=偶数帧)`（session.py L142–181、timeline.py L116–130）：保留前 S 秒 PCM/latent，截断 token 游标，用新 seed 重生成；`pending` 保留完整 acoustic overlap 用于 blend | 音频重录某一段 | 无 | ✅ 高：A/B 试听、"改副歌" | 2d（依赖 checkpoint） |
| **retake(abc_prefix, seed)**：`fork_score`（session.py L183–206）：复用模型自己写的 ABC 乐谱前缀（必须小节边界：`|`、`]`、`:` 或 K: 头），从 abc 阶段重跑 | 乐谱级编辑 | 无 | ✅ 中高：结构化编辑（但我们 abc 生成能力需先打开） | 2d（依赖 abc 支持） |
| **fork / branch**：新版本 id、事件日志 `fork`、保留不变前缀 | 多版本管理 | 无 | ✅ 中：与 retake 共用 | 1d |
| **score 输入（cover）**：`options.score`（options.py L128–149）+ `completed_abc_prefix`；SheetSage2 提取他人歌曲乐谱（cover/library.py, sheetsage2_runner.py） | 输入 ABC 乐谱作为约束，模型写 plan 后按此谱生成 | 无 | ⚠️ 中：需 ABC tokenizer 与 plan 条件注入；我们的 SongOptions 无 score 字段 | 2–3d |
| **abc_prefix 事件**：LM 每生成一小节就 emit（stages.py L350、pipeline.py L472–473） | 流式显示乐谱 | 无 | ✅ 低：只需在 LM delta 中识别 abc 阶段并转发 | 0.5d |
| **pause/stop/resume/cancel**：`request_cancel()` + `events.jsonl` + 状态机 | 可控任务 | 仅线程内无取消 | ✅ 中：队列化后必须有 | 1d |

**移植顺序建议**：checkpoint → retake(seconds) → abc_prefix 事件 → fork_score → score/cover → pause/resume。前两项是产品差异化的核心（用户能"续写/重录"而不是一次性抽卡）。

---

## 4. 并发/资源调度：替代全局串行锁

### 4.1 官方做法（可直接借鉴）

- **常驻 worker 进程**：LM、DiT、decoder 分离为独立 worker（service.md L1–3、AGENTS.md）；Rust 服务负责 HTTP/队列/状态/进程监管，Python 只做模型执行。我们目前每请求重新 `LmMetal::open` / `DitMetal::open` / `SpecDecoderMetal::open`（serve.rs L183–253），权重加载开销大。
- **LM 分组批处理**：`run_group()`（pipeline.py L333–349）把多首歌的 LM 阶段合并为一个 `group` 请求，LM 一次解码多首歌的 plan/abc/music token；音频窗口各自线程渲染。官方 `concurrency`=1–4（http-api.md L64）。
- **staged vs streamed**（service.md L90–112）：按 GPU/芯片自动选择。**Apple 非 Max 芯片（含 M1）官方选 staged**：LM 先写完所有 token 并卸载，再加载 DiT/decoder；streamed 需要窗口在播放前渲染完，M2 上 768 帧 DiT 41–68s + decoder 18–33s > 20.48s，不满足。
- **低显存协作**：`--staged`、低精度 LM、vocab split、decoder half（NVIDIA 侧）；`pause_lm` 在渲染窗口时暂停 LM 保 KV cache（pipeline.py L185–197）；官方还有 `/api/model/initialize {weight_bits}` 热切换 LM 精度（http-api.md L27）。
- **量化矩阵**（[硬件评估.md](ACE-Music-V1-Flash-硬件评估.md) §五）：MLX 4bit LM 1.1GB、drafter 3.1GB；DiT+解码器约 5.2–17GB（含缓冲）。M1 16GB 下 4bit LM + drafter + DiT + decoder 全部常驻有压力。

### 4.2 针对我们 M1 16GB 的建议（按收益/成本排序）

1. **P1｜用队列对象替换裸 Mutex**（2–3d）：`VecDeque<Job>` + `tokio::sync::Notify` 或线程+Condvar；支持 `queued/running/done`、`POST /cancel`、`GET /status`、优先级（交互请求 > 批量）、超时与背压。立刻获得公平性、取消、可观测。当前 `gen_lock` 的 FIFO 依赖 OS 调度，无排队概念（serve.rs L152–162、L394–409）。
2. **P1｜选择 staged 作为 M1 默认，streamed 作为可选**（1d 配置 + 2d 验证）：与官方一致；若坚持 streamed，必须实测 M1 单窗口 DiT+decoder 耗时 < 30.72s，否则真流式会卡顿。
3. **P1｜常驻模型池**（2–3d）：至少让 DiT/decoder 常驻（避免每请求重新 mmap/加载），LM 按 staged 策略加载卸载；用引用计数管理 `Device::shared()`。
4. **P2｜LM 分组批处理**（3–5d）：借鉴 `run_group`，多请求合并 LM 解码；M1 上受内存限制，收益有限，建议仅在大内存机型启用。
5. **P2｜精度/量化切换**（参考 `/api/model/initialize`，3–5d）：4bit LM 已是官方 Apple 默认；我们 DiT 已有 int8 路径（serve.rs L232–234）；可暴露运行时切换开关并做 A/B 听感测试（与 §5 评测联动）。
6. **P2｜priority / deadline 调度**（1–2d）：用于交互式 vs 批量请求；与队列一起做最省事。

> 关键认知：在 16GB 统一内存上，"更好的调度"主要是**降低同时驻留的模型数与显存峰值**，而不是提高并发数。官方自己都在 M1 类芯片选 staged——这是经过实测的决策，我们不宜强行 streamed+4 并发。

---

## 5. 可观测性与质量评测

### 5.1 目标与方法（来源）

- **客观指标**（[NeurIPS 2025 Music Arena talk](https://neurips.cc/media/neurips-2025/Slides/131738.pdf)、[ISMIR 2024 论文汇编](https://zenodo.org/records/14876841/files/2024_Proceedings_ISMIR.pdf)、[综述 AI review](https://hal.science/hal-05452282)）：
  - **FAD**（Fréchet Audio Distance）：集合级真实度/分布相似度，低分好；对样本量与参考集敏感。
  - **IS**（Inception Score）：无需参考，兼顾质量与多样性。
  - **KLD**：音频分类器分布的 KL，实例级内容一致性（配对比较）。
  - **CLAP score**：文本-音频嵌入余弦相似度，衡量 prompt 遵循度。
  - 这些指标**没有单一充分指标**，需组合使用（[综述](https://hal.science/hal-05452282) §7）。
- **FAD 的陷阱**（[Adapting FAD for Generative Music Evaluation, IEEE 2024](https://arxiv.org/html/2311.01616)）：小样本偏差、embedding 选择、参考集偏置；论文提出外推到无限样本量，并发现逐曲 FAD 可用于识别 outlier / 预测感知质量。我们必须用 ≥50 首样本 + 外推或至少固定样本数比较。
- **主观 MUSHRA**（[ITU-R BS.1534-3](https://www.itu.int/dms_pubrec/itu-r/rec/bs/R-REC-BS.1534-3-201510-I!!PDF-C.pdf)）：隐藏参考+锚点，示例 ≤10–12s 片段，≥20 位听者（严格控制下），中位数+置信区间；≤15 个信号/试次。
- **ISMIR 现状批评**（[Epistemic Inadequacies in Neural Audio Synthesis Evaluation](https://www.zenodo.org/records/22255971/files/Epistemic%20Inadequacies%20in%20Neural%20Audio%20Synthesis%20Evaluation.pdf?download=1)，68 篇 ISMIR 2024/2025 论文）：还原论假设、样本量小、复现性差，"质量/音乐性"定义模糊；不能只看单一 FAD。
- **工程事件观测**：官方 `/api/info`（readiness/busy/current/running/queued）、`/api/startup`（加载/预热耗时）、events：`first_pcm`、`lm_progress`（stage/tokens/seconds）、`dit`/`decoder`（窗口耗时）、`stage_end`、`audio`（sample 范围）（[http-api.md](ace-music/ref-official/skills/acemusic/references/http-api.md) §Service / Following a song）。

### 5.2 我们已有 vs 缺失

**已有**：CPU 对拍（golden 数值一致性）、INT8-vs-FP32 SNR 对比（`decoder_golden.rs`/`dit_golden.rs` 等）、硬件评估文档中的实测 token/s 与 RTF。

**缺失（按优先级）**：
1. **运行时事件流**（1d）：按官方 event 模型记录 `queued→running`、`first_pcm.elapsed`、每阶段 tok/s、窗口 DiT/decoder 秒数、峰值内存、错误类型。没有这些就无法定位"首包慢在哪"。
2. **端到端基准集**（1–2d）：固定 20–50 个 prompt（中英文、有/无歌词、有/无 ABC），每次发布跑 same-seed 回归，记录 TTFA、整曲 RTF、峰值内存、失败率。
3. **FAD + CLAP 小 harness**（2–3d）：用公开参考集（MusicCaps 等）算 FAD（注意样本量外推），CLAP score 测 prompt 遵循；作为量化回归的"快照"，不作为唯一质量判据。
4. **MUSHRA/成对听测协议**（0.5d 设计 + 执行成本）：断点续写/retake/INT8 对比等场景，用 10–12s 片段、隐藏参考+锚点、≥20 人（内部可用 8–10 人做形成性测试，结论性需 20）。
5. **流媒体质量专项**（1d）：测量 crossfade 边界的 click/相位抵消（时域能量、频谱不连续），验证真流式相对整曲的客观退化量；这是"流式 vs 质量"权衡的直接证据。

---

## 6. 关键来源索引

1. OpenAI API Reference — Create chat completion：<https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create.md>
2. OpenAI API Reference — Chat Completions streaming events：<https://developers.openai.com/api/reference/resources/chat/subresources/completions/streaming-events.md>
3. OpenAI Guide — Audio in Chat Completions：<https://developers.openai.com/api/docs/guides/audio-chat-completions.md>
4. openai-node issue #1206（真实 audio chunk 序列）与 PR #1991：<https://github.com/openai/openai-node/issues/1206>
5. ElevenLabs — Understanding audio streaming：<https://elevenlabs.io/docs/eleven-api/concepts/audio-streaming>
6. OpenAI — Realtime conversations / WebSockets：<https://developers.openai.com/zh-Hans/api/docs/guides/realtime-conversations>、<https://developers.openai.com/zh-Hans/api/docs/guides/voice-websockets>
7. McCallum & Wszeborowska, AIMC 2026 — Scaffolding Off-the-Shelf Text-to-Audio Models for Real-Time Generation：<https://zenodo.org/records/22122545>
8. MusicGen streaming 示例：<https://huggingface.co/spaces/sanchit-gandhi/musicgen-streaming>
9. moonshine chunk-policy / PrimeTTS / qwen3-tts 流式实现：见 §2.1 链接
10. ITU-R BS.1534-3 MUSHRA：<https://www.itu.int/dms_pubrec/itu-r/rec/bs/R-REC-BS.1534-3-201510-I!!PDF-C.pdf>
11. Adapting FAD for Generative Music Evaluation：<https://arxiv.org/html/2311.01616>
12. Epistemic Inadequacies in Neural Audio Synthesis Evaluation：<https://www.zenodo.org/records/22255971>
13. Music Arena (NeurIPS 2025)：<https://arxiv.org/html/2507.20900v2>
14. 本地：[serve.rs](crates/mmh3-ace/src/bin/serve.rs)、[engine.rs](crates/mmh3-ace/src/engine.rs)、[timeline.py](ace-music/ref-official/acemusic/timeline.py)、[session.py](ace-music/ref-official/acemusic/session.py)、[pipeline.py](ace-music/ref-official/acemusic/pipeline.py)、[http-api.md](ace-music/ref-official/skills/acemusic/references/http-api.md)、[service.md](ace-music/ref-official/skills/acemusic/references/service.md)、[硬件评估.md](ACE-Music-V1-Flash-硬件评估.md)
