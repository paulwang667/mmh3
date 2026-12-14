# 基于 mmh3 基座实现 ACE Music v1 Flash 推理引擎 — 实现蓝图

> 决策（2026-12-14）：**走 mmh3 自研 Metal 路径，不使用官方 MLX / acemusic Python 栈。**
> 目标机：本机 Apple M1 / 16GB 统一内存 / macOS 27.2.1；权重与输出放外置盘 `/Volumes/ext-data/projects/mmh3/ace-music/`。
> _license 提示：mmh3 与 ACE 代码为 MIT / Apache-2.0；ACE 权重为社区许可证，自用/研究无碍，音乐生成 SaaS 或年营收 >50 万美元需另行授权（见调研报告第六节）。_

## 1. 路线判断

mmh3 本身就是 Rust 推理引擎，已有成熟 **Metal 后端**（`crates/mmh3-metal/`：MPP matmul、INT8 kernels、Swift 桥接），且在 16GB M1 上实测流式出片。因此 ACE 引擎不需要 MLX——把 ACE 模型族移植进 mmh3 的后端/加载/调度体系即可。这是"新模型族移植到现有引擎底座"，不是"换个后端开关"。

## 2. 组件映射：复用 vs 新写

### 可直接复用（mmh3 已有）

| 能力 | 出处 | ACE 用途 |
| :--- | :--- | :--- |
| Metal matmul（MPP）+ INT8 GEMM | `mmh3-metal/kernels/{matmul,ops}.metal` | LM/DiT 线性层 |
| 权重流式加载（三区域轮转、8 线程读盘、零拷贝） | `mmh3-core/src/streaming.rs`、`mmh3-metal/src/streaming.rs` | 16GB staged 加载（等价官方 staged） |
| INT8 ConvRot 量化 | `ops.rs:446-474` + `dequantize_rows`；校验在 `safetensors.rs:107-118`（现仅 group256） | **初期路线**：离线把 ACE BF16 权重转 INT8 ConvRot，复用现成内核 |
| Flow matching 采样（Euler/Renoise、双 sigma Schedule） | `mmh3-core/src/dit/sampler.rs` | DiT 16 步/窗口去噪骨架 |
| adaLN + in-context 条件打包、侧条件 token 机制 | `dit/{layout,timestep,inputs}.rs` | DiT 条件注入改造基础 |
| Qwen2/3 字节级 BPE tokenizer + `add_token` | `mmh3-core/src/tokenizer/mod.rs` | 文本/ABC token；音乐 token 作 added token |
| 自回归解码框架：prefill/decode、KV cache、temperature/top-k/top-p 采样（xorshift 可复现） | `mmh3-moe/{generate,qwen4_generate,sample,decoder}.rs`、`qwen4_attn.rs` | LM 生成循环 |
| GatedDeltaNet（delta rule recurrent/chunk、SSM 层） | `mmh3-moe/qwen4.rs:800-1000,1453-1489`、`mmh3-metal/src/ops.rs:901` | LM 线性注意力层（需核对 ACE 变体一致性） |
| 投机解码精确验证框架（起草→单遍 argmax 验证→bonus→KV 回滚） | `generate_qwen4_speculative` + `MtpDraft` | DSpark 对接的验证主体 |
| safetensors mmap 解析 | `mmh3-core/src/{mapped_file,tensor}.rs` | ACE 权重加载基础 |
| CPU FP32 参考实现文化（golden 对拍） | `crates/mmh3-cpu/` | P0 数值验证 |

### 必须新写/改造（ACE 特有）

1. **循环 Transformer 控制器**：prelude 8 + recurrent block 8（共享权重跑 N=1/2/3 遍、每遍独立 KV/SSM 状态、回注混合）+ coda 8。mmh3 现有 `recurrent` 仅指 SSM 状态递推，无权重共享循环控制流。
2. **稠密 Qwen3.5-2B 加载与前向**：mmh3-moe 绑 Qwen3/4 MoE + GGUF；ACE 是稠密 2B safetensors（`lm/` BF16、`lm-int4/` 等 group32）。需张量名映射 + 稠密 decoder 路径。
3. **音乐 token 前端**：词表 32768、25 token/s；计划→ABC 乐谱→音乐 token 分阶段约束解码（码掩码切换）与流速控制。现有生成器只有单一 stop 集合。
4. **ACE DiT 前向**：2B、128ch/25fps latent、flow matching；含 **gated delta rule 层**（官方 DiT 依赖 flash-linear-attention），主 DiT 无此层，需在 Metal 新增 chunk/recurrent delta kernel，并与全注意力 3:1 交替。H3 DiT（5376 hidden/50 层、32ch 音频）仅作骨架参考，config/loader/前向新写。
5. **卷积解码器 + ISTFT**：48kHz 立体声。mmh3 是 32kHz BigVGAN 时域解码，全仓无 STFT/ISTFT。先 CPU FFT 验证，后 Metal kernel。
6. **时间滑窗调度**：768 帧首窗触发、回看 256、新增 512。mmh3 streaming 是权重读盘，非时间续写；需上层窗口调度 + latent 缓存拼接。P3 先做 staged（整首 token 写完再逐窗渲染），流式在 P4。
7. **DSpark 草稿头适配**：5 层草稿读 LM 隐状态。复用投机验证框架，替换 draft 实现与权重读取（非 GGUF `nextn.*`）。
8. **INT4（后期可选）**：Apple Silicon 无 INT4 矩阵单元，计算仍 FP16，收益在带宽；现校验拒绝 int4。P4 再评估 group32 dequantize→FP16 内核，不阻塞 MVP。

## 3. 分阶段计划与验收

| 阶段 | 内容 | 验收标准 | 粗估 |
| :--- | :--- | :--- | :--- |
| **P0 探查** | 下载 `lm/dit/decoder/drafter` 权重到外置盘；解析 safetensors 张量名/形状/dtype；建立 ACE→mmh3 映射表；CPU tiny forward 对拍官方输出（logits/中间激活） | 映射表完整；至少一层数值对齐 | 1–2 周 |
| **P1 循环 LM** | looped 控制器 + 稠密 2B 前向（Metal）+ tokenizer 扩展 + 分阶段约束解码 + 采样 | 给定 prompt 能生成 plan/ABC/music token 序列，与官方同种子分布一致 | 2–3 周 |
| **P2 DiT+解码器** | ACE DiT Metal 前向（BF16 起步）+ gated delta kernel + conv decoder + ISTFT | 给定官方 token 序列可出 48kHz wav，频谱与官方对齐 | 2–3 周 |
| **P3 集成** | staged 全流程：LM 全写→卸载→DiT 逐窗渲染→拼接输出；CLI；16GB 内存护栏 | M1 16GB 端到端出整首歌，零 OOM（慢可接受） | 1–2 周 |
| **P4 优化** | INT8 ConvRot 离线转换全量权重；DSpark 投机验证；768/256/512 流式滑窗；Metal ISTFT | 速度对比官方 staged 不劣化 >30%；流式首音频显著提前 | 3–6 周 |

MVP（P0–P3）：约 **6–10 周**（有经验的工程师）。生产级（P4）：累计 **3–6 个月**。

## 4. 关键风险与对策

1. **ACE 无正式技术论文**（仅 docs/权重）：looped 注入细节、DiT gated-delta 变体靠"权重结构 + 官方输出对拍"逆向确认 → P0 必须先做探查再写内核。
2. **线性注意力变体不一致**：mmh3 是 GatedDeltaNet（delta rule）；若 ACE LM 是 GLA/RetNet 式，只需换递推核，框架不变。
3. **量化数值语义**：官方 INT4 group32 / MLX 4bit 与 mmh3 INT8 ConvRot 不同 → 初期走 BF16→INT8 ConvRot 自转换，质量用 PSNR/听感门槛把关，可回退。
4. **16GB 内存**：DiT+解码器约 17GB 峰值（官方数据含缓存）略超物理内存 → 靠 mmh3 流式（驻留块子集 + 读盘重叠）与 staged 卸载，不强求同时驻留。
5. **磁盘**：内置盘仅剩 14GB → 一切落外置盘（`ace-music/models|songs`），程序本体留内置盘。

## 5. 目录约定（外置盘）

```
/Volumes/ext-data/projects/mmh3/ace-music/
├── IMPLEMENTATION_PLAN.md      # 本文件
├── models/                     # ACE 权重（lm/ dit/ decoder/ drafter/）
└── songs/                      # 生成输出
```
