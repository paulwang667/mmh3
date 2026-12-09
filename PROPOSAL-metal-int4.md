# 提案：Metal 后端 INT4 ConvRot 量化 —— "16 GB Mac 计划"

状态：v1.0（2026-12-07）——**可行性已验证，本提案从"可行性方案"降级为"性能加速方案"**
范围：mmh3 Metal 后端（macOS / Apple Silicon），CUDA 端不在本期范围。

> **v1.0 修订（P0 实测结论）**：三次端到端实测已推翻"16 GB 不可行"的前提。
> INT8 现状直接出片、零 OOM，流式机制对 fl2va 和 ref2va 均有效。INT4 的动机从
> "能不能跑"变成"能不能跑快"——动机仍在，但紧迫性下调、目标重定义（见 §2）。
>
> **v0.2 修订（用户决策）**：优先级改为"能跑起来、正常出片"优先，质量后置。
> 1. P0 从"量化误差标定"改为"16 GB 实机跑通 INT8 现状"——已完成，见 §1.1。
> 2. 质量门槛（G3、PSNR ≥ 38 dB）推迟到"出片成功"之后，不阻塞主线。
> 3. 试验台：**M1 Mac mini 16 GB**（macOS 27.2.1 / Xcode 26.4）作为代理机
>    完成全部三次实测；目标 M5 16 GB 仍需复测确认（预期更快）。

## 1. 问题

原判断：在 16 GB Apple Silicon Mac 上，H3 视频生成不可行，原因是两个模型的权重体积：

| 组件 | INT8 ConvRot 体积 | 16 GB 机器上的行为 |
| --- | --- | --- |
| DiT（fl2va pruned） | ~21 GB（权重+激活） | 驻留 ~25/52 块，每步流式读 ~11 GB（≈2.2 s @ 5 GB/s） |
| 文本编码器（Qwen3-VL 32B） | ~27 GB | **一层不留**（docs/metal.md），每 run 全量读盘 27 GB，且位于关键路径（DiT 之前） |
| DWD / VAE / 激活 / 系统 | 剩余 ~4-6 GB | 与权重驻留互相挤压，依赖 macOS 分页兜底 |

现有流式机制（52 块单元、三区域轮转、8 线程读盘、零拷贝）已经把 DiT 的 I/O
与计算重叠到"接近平衡"，但**读速 ≈ 算速意味着流水线只能藏住 I/O、不能消除它**；
文本编码器每层只读一次、毫无摊销，是全量 I/O 的最坏情况。

原结论：**继续加深流水线没有收益，减少要读的字节才是杠杆。**（对"跑快"仍成立，
对"跑通"已被实测推翻——见下。）

### 1.1 P0 实测结果（16 GB M1 Mac mini，2026-12-04 / 12-07）

四次端到端生成（三次视频 + 一次图像），全部 exit 0、零 OOM：

| 测试 | 参考图 | prompt token | 画布 | 步数 | TE 编码 | DiT 驻留 | 采样/步 | 总时长 |
| --- | ---: | ---: | --- | ---: | ---: | --- | ---: | ---: |
| fl2va · pi-H3 DWD | 0 | 36 | 672×384 | 2 | 21.7 s | 11/52 | 397–501 s | **16m24s** |
| Ref2VA · 简笔图 | 2 | 513 | 448×256 | 8 | 43.2 s | 10/52 | 163–194 s | **25m45s** |
| Ref2VA · 用户素材 | 6 | 1280 | 448×256 | 8 | 69.0 s | 8/52 | 234–255 s | **35m11s** |
| H3 Image · 文生图 | 0 | 85 | 1024×1024 | 6 | 14.2 s | 17/52 | 42–44 s | **4m39s** |

配套数据：DiT/TE 均走 INT8 ConvRot；文本编码器四次全部 "keeping 0 of 50 layers"
（全量流式）；swap 峰值约 6 GB，未导致失败；Ref2VA 两次经视频 VAE 编码参考图
（4.1 s / 7.9 s）并加载 208 个 Turbo LoRA adapter；448×256 下解码视频 78–82 s；
H3 Image 的图像 VAE 在 6 步采样期间后台读入（0.7 s），最后仅 5.0 s 解码
（跨阶段预取机制生效）。

**四个关键发现**：

1. **"能跑通"已证实**：16 GB 上 INT8 现状即可完整出片，无需任何量化改造。
   `docs/metal.md` 的"24 GB Mac 18 GB 内跑完"是速度描述而非硬门槛。
2. **真瓶颈是参考 token，不是权重字节**：从 0→2→6 张参考图，token 36→513→1280，
   每步 450→180→240 s（画布变化抵消了一部分），DiT 驻留 11→10→8 块。
   参考 token 是**激活/序列长度**，INT4 压缩权重对此无能为力。
3. **INT4 的定位因此改变**：它加速的是"每步固定读盘 + 权重乘加"部分，
   对 24 GB 机器的收益（~38 s → 更快）大于对 16 GB 机器（25–35 min 中权重 I/O
   占比并不Dominant）。**优先级下调，不再是 16 GB 出片的前提。**
4. **H3 Image 表现远好于视频**（4m39s，比视频快 5–8 倍）：Image DiT 无音频层、
   激活更小（驻留 17/52 块 vs 视频 8–11），且图像 VAE 与采样重叠解码。
   说明引擎的流式/预取机制在非视频任务上更高效；也再次印证瓶颈是序列长度
   与激活，而非纯权重体积——INT4 对 Image 的收益更有限。

## 2. 目标与非目标（v1.0 重定义）

### 目标（v1.0 重定义）

- ~~G1：16 GB 上完整跑通~~ → **已由 P0 实测达成（INT8 现状即可）**，从量化目标中移除。
- G1'（新）：16 GB M1/M5 上 `make generate` 等价负载总时长下降 ≥ 30%
  （基线：fl2va 16m24s / ref2va 6 图 35m11s）——衡量 INT4 的真实加速收益。
- G2：文本编码器关键路径时间下降 ≥ 50%（INT4 后全量读 27→~13.5 GB；
  或 Q2 档 ~7.5 GB 近乎全驻留）。TE 编码 21.7–69.0 s，是固定开销的主要来源。
- G3：质量可度量、可回退：对 INT8 参考输出的 PSNR 达到标定门槛（P1 定），
  用户可选 int4 / int8 两档。
- G4：保持引擎的确定性文化：同一量化权重下逐位可复现；`--consistent` 语义不变。
- G5（新）：明确 INT4 不解决参考 token 开销；将该限制写入文档，避免用户误解。

### 非目标

- 不做 GGUF 加载器（GGUF 是 ComfyUI 生态格式，量化方案 k-quant 与 ConvRot 不兼容，
  且社区 GGUF 无 ConvRot 旋转——质量下限低于自研格式）。
- 不做跨机流水线并行（独立议题，见 distributed.md 的后续讨论）。
- 不做步间缓存 TeaCache（另一条轴，本提案的量化落地后可叠加，见 §7）。
- 本期不动 CUDA 后端（NVFP4/INT8 已有；Metal 的 FP16 matmul 路径不变）。

## 3. 备选方案对比

| 方案 | 收益 | 否决/采纳理由 |
| --- | --- | --- |
| A. 加载社区 GGUF（Q2_K/Q4_K_M） | 权重直接变小 | 否决：格式不兼容、无 ConvRot、脱离本仓库质量与确定性体系 |
| B. NVFP4/MXFP4 on Metal | 4-bit 浮点 | 否决（本期）：NVIDIA 专用格式生态，Metal 端无现成支持；INT4 与现有 INT8 ConvRot 机制同构，改造面最小 |
| C. INT4 ConvRot（本提案） | DiT ~10 GB、TE ~13.5 GB（或 Q2 档 ~7.5 GB） | **采纳**：复用 dequantize→FP16 内核路径、ConvRot 旋转抑制离群值、分组 scale 先例（groupsize 256 已存在） |
| D. 只做步缓存 | 减少计算不减少字节 | 不解决 16 GB 驻留问题；作为后续叠加项 |
| E. 等官方 4-bit | 零工作量 | 不可控；且官方发布大概率面向 CUDA |

## 4. 设计

### 4.1 权重格式：INT4 ConvRot safetensors

沿用 ComfyUI ConvRot 元数据约定（`check_int8_convrot` 的超集）：

```
quant:            "int4"            # 新增；现有文件为 "int8"
convrot:          true
convrot_groupsize: 128              # 候选 64/128/256，Phase 0 标定
scale_dtype:      "F16"             # 每组一个 scale，FP16 存储
```

- 存储：2 个 INT4 打包进 1 字节（U8 dtype + 量化元数据，避免扩展 safetensors
  核心 DType 枚举的破坏面；实现细节 Phase 1 定，候选：新增 `I4` DType 或 U8+metadata）。
- 对称量化为主；若 Phase 0 标定显示非对称收益明显，再加 zero-point（每组 +8 bit，
  体积 +6%，可接受）。
- 旋转（ConvRot）：复用现有旋转机制。INT4 下离群值影响放大，旋转从"优化"变为
  "必需"；与 INT8 相同的 Hadamard 类变换在量化前应用。

### 4.2 计算路径：Metal 内核

Apple Silicon 无 INT4 矩阵单元，**计算仍是 FP16 matmul**，收益全部来自体积与带宽：

- `LinearPrecision` 新增 `Int4` 变体（ops.rs，现有 `Int8 | Fp16 | Fp32`）。
- 复用 `dequantize_rows` 路径：INT4 解包 → FP16 staging → 现有 `linear_fp16`。
  由于 M5 是带宽受限设备，寄存器内解包的开销可忽略；Phase 2 用 bench.rs 实测。
- `pack(Packing::Rotate, Int4)`：现有 Rotate 打包扩展到 4-bit。
- DWD 解码器（`MetalDwdDecoder` 的 INT8 FFN pack）同步支持 INT4。
- 整数溢出护栏仿照现有 `cols > i32::MAX / (127 * 128)` 检查。
- 确定性：解包顺序固定（与打包同序），逐位可复现；golden 测试新增
  int4-vs-int8 参考对照（仿照 `matches_reference_pixels` 的 PSNR 模式）。

### 4.3 精度策略

- **DiT：Q4 档**（group 128 或 256 + ConvRot）。社区 Q4_K_M 是质量档、
  Q2_K 是可用户档——mmh3 的质量文化取 Q4 为首发，Q2 作为实验档（Phase 5 可选）。
- **文本编码器：Q4 档起步，Q2 档作为 16 GB 推荐档**。TE 每层只读一次，
  Q4（~13.5 GB）在 16 GB 上仍剩 ~3 GB 流式；Q2（~7.5 GB，社区已验证可用）
  近乎全驻留。两档都提供，`--text-encoder-quant int4|int2` 选择。
- **敏感层保留**：首/末 block、norm、embed_tokens（本来就在磁盘按行读）
  不量化或保持 INT8；Phase 0 用逐层量化误差扫描定保留清单。
- **校准**：复用 video_vae_int8.py 的校准 prompt 模式（tools/models/ 已有
  calibration_prompts.txt 先例），逐组 absmax scale；若 Q4 质量不达标，
  升级 AWQ 类激活感知缩放（Phase 3 备选）。

### 4.4 16 GB 内存预算（目标态，P0 实测已确认基础可行性）

前提：pi-H3 DWD（`--video-vae none` 文本生视频）、2 步、672×384×73、
macOS GPU 上限经 `iogpu.wired_limit_mb` 调至 ~12 GB（文档化为用户步骤）。

| 阶段 | 驻留 | 流式/步 | 备注 |
| --- | --- | --- | --- |
| 文本编码器（Q2 ~7.5 GB） | ~90% 层 | <1 GB | 关键路径，近全驻留 |
| DiT（Q4 ~10 GB） | ~35-40/52 块 | ~2-3 GB（≈0.5 s） | I/O 完全被计算掩盖 |
| DWD + 激活 + 系统 | — | — | HEADROOM 1 GB 护栏保留 |

诚实声明：**INT4 不等于全驻留**。它把"流式读盘"从瓶颈降级为噪声，
并把文本编码器从"全量读 27 GB"救回来。全驻留需要 Q2 DiT（~6.3 GB）+ Q2 TE，
作为实验档评估质量后决定是否提供。

### 4.5 顺手收益（并入 Phase 4）

- **DiT block-0 跨阶段预取**：文本编码器计算期间，读盘线程预取 `blocks.0`
  （DiT 第一步立即需要），把两个模型的 I/O 重叠。
- **Prompt embedding 缓存**：worker 模式下相同 prompt 的 hidden states 缓存复用，
  重复生成（抽卡/调参）跳过整个文本编码器。

## 5. 实施计划

| 阶段 | 内容 | 产出 | 验收标准 | 工作量 |
| --- | --- | --- | --- | --- |
| ~~P0 基线与内存取证~~ | **已完成**（§1.1 三次实测）：fl2va/Ref2VA 均出片，驻留块数、TE 墙钟、swap 峰值入库；结论"可行性已验证、瓶颈是参考 token" | 实测表；G1' 加速基线 | ✅ 达成，无需再做 | 0（已完成） |
| P1 格式与 core | INT4 ConvRot 元数据校验（`check_quant_convrot`）；打包/解包；scale 应用；safetensors 读写 | mmh3-core 扩展 + 单测 | 随机张量 round-trip；量化误差 PSNR 报告 | 2 周 |
| P2 Metal 内核 | `LinearPrecision::Int4`；dequantize→FP16 路径；Rotate 打包；DWD INT4 | mmh3-metal 扩展 | bench：INT4 matmul 不慢于 INT8 5%；golden int4-vs-int8 达 P0 门槛 | 2-3 周 |
| P3 转换工具链 | `tools/models/dit_int4.py`、`text_encoder_int4.py`（从 Comfy-Org 原始 BF16 权重转换，避免 INT8→INT4 二次误差）；校准脚本 | 转换脚本 + 校准 prompt | 转换后文件通过 P1 校验；体积符合 §4.4 预算 | 1-2 周 |
| P4 集成与 CLI | `--dit-quant`/`--text-encoder-quant`；模型查找按 ComfyUI 文件名约定；worker role/probe 上报量化档位；block-0 预取；embedding 缓存 | CLI + docs/models.md、docs/metal.md 更新 | 16 GB 机器端到端跑通 G1 | 1 周 |
| P5 验证与发布 | 标准 prompt 集（make generate + docs/usage.md 示例）PSNR/SSIM 对照 INT8；24 GB Mac 回归；16 GB 实测表；文档"16 GB Mac"章节；可选 Q2 实验档 | 发布 | G1-G4 全部达成或明确回退决策 | 2 周 |

总计 ~9-11 周单人；P1/P2/P3 可三人并行压缩到 ~5-6 周。

## 6. 风险与缓解

| 风险 | 概率 | 缓解 |
| --- | --- | --- |
| Q4 质量在视频 DiT 上可见退化 | 中 | P0 先标定再投入；敏感层保留清单；AWQ 升级路径；社区 Q2 可用证明质量下限；用户可选 int8 回退 |
| ~~激活峰值仍超 16 GB~~ | ~~中~~ **已证伪（P0）** | 三次实测均零 OOM；ref2va 6 图时 DiT 驻留自动降到 8/52 块，引擎自适应有效；无需专门处理 |
| dequantize 开销在 M5 上不可忽略 | 低 | 带宽受限设备上 FP16 matmul 主导；bench.rs 实测；备选：staging 区域复用 |
| macOS 分页/swap 抖动吃掉收益 | 中 | P0 实测 swap 峰值 ~6 GB 但未抖动；仍需 iogpu.wired_limit_mb 文档化；P5 以"无失败"为验收（swap≈0 已证实非必需） |
| safetensors DType 扩展的破坏面 | 低 | 候选 U8+metadata 方案避开核心枚举 |
| 确定性回归 | 低 | 固定解包顺序；`--consistent` 与 golden 测试全量回归 |

## 7. 后续叠加项（不在本提案内）

- 步间缓存（TeaCache 系）：量化落地后 DiT 计算占比进一步上升，步缓存收益放大；
  Euler/Renoise 少步采样器的步间残差规律适合缓存判据。
- 跨机流水线并行：分布式路线，独立设计。
- FP4 格式（NVFP4 风格）实验：若 INT4 质量触顶再评估。

## 8. 开放问题：分析与建议（2026-12-08）

### 8.0 决定性的新事实：官方已有 4-bit 级权重

查 Hugging Face API 发现 Comfy-Org 仓库已发布多种量化格式
（截至 2026-12-08，文件与体积经 API 核实）：

| 官方权重 | 体积 | 对比 INT8（21 / 27 GB） | Metal 可用？ |
| --- | ---: | --- | --- |
| `minimax_h3_fl2va_pruned_w6a8.safetensors` | 16 GB | −24% | ❌ 代码不支持（见下） |
| `minimax_h3_ref2va_pruned_w6a8.safetensors` | 16 GB | −24% | ❌ |
| `minimax_h3_image_pruned_w4a8.safetensors` | 12.5 GB | −40% | ❌ |
| `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | 15.7 GB | −42% | ❌（FP4 需 Blackwell） |
| `qwen3.5_9b_w4a8_gptq.safetensors`（Image TE） | 7.3 GB | −73% | ❌ |

而 mmh3 的加载校验目前只接受 INT8 ConvRot 一种格式
（`safetensors.rs:107-115`：`format=int8_tensorwise` + `convrot=true` +
`convrot_groupsize=256`，否则报 `unsupported quantization`）。
NVFP4-AWQ 虽然在 worker role 里登记（`src/worker.rs:85`），但
`docs/nvfp4.md` 说明 NVFP4 是**运行时从 INT8 重量化**、依赖 Blackwell 的
FP4 tensor core——Mac 上无法使用。

**含义**：本提案 P1/P3 要做的"设计新格式 + 转换工具链"，官方已经替我们做了
格式设计和权重生产。真正缺的只是**加载路径**（core 的 dtype/scale 解析 +
Metal 的解包/反量化内核）。工作量因此从 9-11 周显著缩水。

### 8.1 逐题分析

**Q1（M5 实机）**：~~待决策~~ **已解决**。P0 在 16 GB M1 上完成，四次生成全部成功。
M5 复测只影响绝对速度数字，不影响任何设计决策。建议顺手做（跑一次
`make generate` 记录墙钟），但不设它为任何阶段的阻塞条件。

**Q2（质量门槛）**：Q4/W4A8 的质量门槛应**低于**原拟的 PSNR ≥ 38 dB。理由：
- 24 GB Mac 的 INT8 参考是 ~38 s 的快跑，而 16 GB 基线本身是 16-35 分钟的
  慢跑；用户接受的质量下限由"看起来对不对"决定，不是逐位接近 INT8；
- 社区 Q2_K TE 已被验证"仍可用"，Q4 通常肉眼难辨；
- 建议改为**主观门槛**：标准 prompt 集上，盲测对照 INT8，
  "看不出明显差异" ≥ 80% 即通过；客观 PSNR ≥ 34 dB 作为兜底。
- 但注意：若走 §8.0 的官方 W4A8/W6A8 路径，**官方权重的质量已被社区验证**，
  我们只需做"加载后数值正确"的对拍（golden），不必重新标定质量门槛。

**Q3（文本编码器 Q2 首发还是 Q4）**：**都不必自研**。官方已有 NVFP4-AWQ
TE（15.7 GB）和 Image 的 W4A8 GPTQ TE（7.3 GB）；前者 Mac 不可用（FP4），
后者 GPTQ 需要新的解析路径。真正务实的路线是：
- 短期：**不动 TE**（实测 TE 编码 14-69 s，占总时长 <5%，优化收益有限）；
- 中期：若加载路径做成通用框架，顺带支持官方 W4A8 TE，作为可选项；
- 自研 Q2_K TE（~7.5 GB）投入产出比低——除非目标是"TE 全驻留"，
  而 §1.1 证明 TE 全量流式并未阻塞出片。
**结论：Q4/Q2 都不首发，TE 量化优先级低于 DiT。**

**Q4（转换源 BF16 还是 INT8）**：**已解决，且答案变了**。官方 Comfy-Org
仓库同时提供 BF16 原始权重（`minimax_h3_fl2va_pruned_bf16.safetensors` 等）
和现成的 W6A8/W4A8 量化权重。因此：
- 若走自研 INT4：从 BF16 转（无二次误差），官方 BF16 可下载 ✅；
- 若走官方 W4A8/W6A8：**无需转换**，直接下载即用（前提是加载路径支持）。
后者省掉 P3 整阶段（1-2 周）。

**Q5（是否维持 9-11 周 INT4 计划）**：**建议不维持原计划，改为两段式**：

- **阶段 A（低成本，1-2 周，高确定性）**：§4.5 的两个"顺手收益"——
  DiT block-0 跨阶段预取（TE 计算期间预读 DiT 第一块）+ prompt embedding 缓存
  （同 prompt 重复生成跳过 TE）。两者不改权重格式、不碰内核、不动质量，
  风险极低；预期收益：单 run 省几秒到几十秒，重复 prompt 场景省 14-69 s。
  另加 M5 复测与文档更新（16 GB 实测表写进 docs/metal.md）。
- **阶段 B（中成本，3-5 周，视需求启动）**：**不自制 INT4，改做官方
  W4A8/W6A8 的加载支持**。工作量 = core 的 scale/zero-point 解析 + Metal
  解包内核 + N~4-bit 反量化到 FP16 的 GEMM 路径 + golden 对拍；省掉格式设计
  （P1 一半）和转换工具链（P3 全部）。收益：DiT 21→12.5-16 GB，
  Image DiT 驻留块可能从 17 提到 25+，采样每步进一步缩短。
  触发条件：用户在 M5 上跑大 ref2va（6+ 图）仍嫌慢，或需要 4096² 大图生成。
- **不建议做**：自研 Q2_K 双开全驻留（质量风险高、收益被激活瓶颈吃掉）。

**一句话结论**：从"要不要做 INT4"变成"**要不要支持官方现成的 4-bit 权重**"；
后者的性价比明显更高，且 P0 实测已证明不做的后果只是"慢"，不是"跑不了"。

### 8.2 建议的决策顺序

1. 先做阶段 A（1-2 周，无论后续如何都不亏）；
2. 在 M5 上实测一次 6 图 ref2va，若总时长 > 20 分钟且用户认为不可接受，
   启动阶段 B；否则保持现状；
3. Q2/质量门槛等问题暂缓，等阶段 B 真正启动再定。