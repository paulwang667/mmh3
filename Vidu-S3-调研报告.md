# Vidu S3 深度调研报告

> 调研对象：[GensPI/Vidu-S3](https://huggingface.co/GensPI/Vidu-S3)（Hugging Face 模型库）
> 调研时间：2026-12-14
> 数据来源：Hugging Face 模型卡、arXiv 技术报告、GitHub 仓库、官方博客、第三方分析与媒体报道

---

## 一、执行摘要

Vidu S3 是**生数科技（Shengshu Technology / 清华大学朱军团队）**于 **2026 年 12 月 7 日**开源的**实时流式视频生成模型家族**，定位并非传统"文生视频/图生视频"的离线一次性生成工具，而是"**可交互、可编辑、可游戏化的实时视觉底座**"。其核心特点：

1. **三大能力方向**：Avatar（语音/文本/参考图驱动的实时交互数字人）、Editing（实时视频编辑）、Game（代码驱动的可玩世界生成，仅论文中展示，未开源权重）。
2. **超大规模 MoE**：Pro 版本采用混合专家架构，Avatar Pro 总参数 1328 亿、激活 236 亿；Editing Pro 总参数 1250 亿、激活 158 亿。
3. **消费级多卡实时 1080p**：通过层间混合稀疏注意力、W4A8 量化、算子融合、全网 CUDA Graph、多卡并行等系统优化，在消费级 GPU 上实现 1080p 实时流式输出。
4. **性能领先（厂商自评）**：在自建 S3-Bench 和 StreamEval 等基准上，Avatar 七项任务全部第一，Editing 多项公开基准第一；音画同步得分 87.93，源内容保留 96.32。
5. **许可证有"地域陷阱"**：名为"社区模型许可证"，但默认**排除欧盟、英国、美国、韩国**四大市场，且含年收入超 100 万美元需另行授权的条款，并非标准 Apache/MIT 开源。
6. **生态适配迅速**：发布不到 15 小时即被 vLLM-Omni 社区集成；vLLM-Omni 进一步给出了单张 H200 或 RTX 5090 运行 Mini 版本的路径。

**一句话判断**：Vidu S3 是实时交互视频领域目前最完整、最具工程深度的开放权重方案，但"开源"的自由度受许可证和硬件门槛双重限制，且性能数据主要来自厂商自评，尚缺独立第三方验证。

---

## 二、发布主体与背景

### 2.1 公司：生数科技（Shengshu Technology）

- 成立于 **2023 年 3 月**，由**清华大学计算机系教授朱军**（IEEE Fellow、清华人工智能研究院副院长）创立，核心团队源自朱军的概率生成模型课题组（技术积累可追溯至 2013 年）。联合创始人兼 CTO 鲍凡为朱军弟子。
- 孵化方包括瑞莱智慧（RealAI）、蚂蚁集团、BV 百度风投；投资方还包括智谱、华为哈勃、阿里云、启明创投等。
- 融资密集：2026 年 2 月完成超 6 亿元 A+ 轮，2026 年 4 月完成近 20 亿元 B 轮（阿里云领投，估值超 20 亿美元），据彭博社报道正考虑赴港 IPO，拟募资超 5 亿美元。
- 核心产品：视频大模型 **Vidu**（2024 年 7 月全球上线）、世界模型 Motus/Motubrain 系列；Vidu 上线 8 个月 ARR 突破 2000 万美元。
- 组织品牌：Hugging Face 上的发布组织为 **GensPI**（"Generative PI"），GitHub 组织为 **shengshu-ai**。

### 2.2 技术演进脉络（S1 → S2 → S3）

| 版本 | 发布时间 | 分辨率 | 核心能力 |
| :--- | :--- | :--- | :--- |
| Vidu S1 | 2026 年 7 月 | 540p | 语音控制的实时交互数字人 |
| Vidu S2 | 2026 年 9 月 | 720p | 增加实时视频编辑、参考图更新、空间视频（VR） |
| **Vidu S3** | **2026 年 12 月** | **1080p** | **新增代码驱动游戏、复杂长程动作规划、多步指令、精细局部编辑** |

技术报告（arXiv:2612.05429）于 12 月 3 日发布，权重与代码于 12 月 7 日发布——论文早于权重，属较少见的顺序。

---

## 三、模型家族与架构

### 3.1 三个任务方向

#### （1）Vidu S3-Avatar（实时交互数字人）
- **输入**：初始人像（首帧）、驱动音频、文本指令/提示时间线、可选参考图像（可在会话中动态加入）。
- **输出**：带唇形同步、身体动作、镜头变化的连续角色视频，并同步播放驱动音频。
- **交互逻辑**：用户可以通过语音"边聊边指挥"，例如让角色拿起扇子、换装、走入新背景、按顺序完成多步动作。上下文由一套智能体系统维护。
- **智能体系统**（论文 §2.4）：
  - **VLM Agent**：意图识别（区分"角色走向镜头"与"镜头推向角色"）、状态与场景感知（如一手拿花时自动用另一只手挥手）、长程任务规划（如"放下书→拿起扇子→跳舞"拆解为有序步骤并补上"从沙发站起"的过渡）。
  - **Omni 对话模型**：生成角色的口语回复，与 VLM 规划并行运行；按时间区间取语音驱动对应视频块的唇形。
  - **状态机**：跨片段跟踪姿态、手持道具、场景物体位置，协调动作/姿态/参考图更新的时序，保证跨段连续性；参考图更新需等待生成器确认才提交。

#### （2）Vidu S3-Editing（实时视频编辑）
- **输入**：实时摄像头画面或录像、文本指令、1–2 张参考图（会话中可替换）。
- **输出**：保持源视频运动/时序/音频的编辑后视频。
- **能力范围**：换装、换背景、换主体、风格迁移、局部编辑（配饰/手持物/发型）、视觉特效（线框、金属、冰霜、柔光等），支持多任务叠加。
- **关键技术**：**帧对齐注意力（frame-aligned attention）**——每个目标帧只关注源视频同一时刻的 token，参考图提供全局引导，从而在改变外观时锁住源运动时序；采用 in-context 参考注入与 M-RoPE 区分多路视觉信号。

#### （3）Vidu S3-Game（代码驱动游戏，**未开源**）
- 自然语言描述 → 编码智能体生成可玩 3D 世界与规则 → 游戏引擎渲染低保真 RGB 画面（布局、运动、角色服装颜色）→ 流式神经渲染器按风格参考图生成高保真画面。
- 多智能体系统在游玩中持续编写剧情、扮演 NPC、增量修补游戏代码，维护持久世界状态；支持 VR 头显左右眼同步渲染。
- **注意**：论文中有该能力，但 GitHub 仓库与 Hugging Face 权重中**均无 S3-Game**，属于研究演示，未随本次开源交付。

### 3.2 模型规格与权重

| 模型 | 架构 | 参数量 | 量化导出 | 目录 |
| :--- | :--- | :--- | :--- | :--- |
| Avatar Pro | MoE | 1328 亿总 / 236 亿激活 | 校准 W4A8 | `avatar-pro/backbone/quantized/` |
| Avatar Mini | Dense | 192 亿 | INT8 | `avatar-mini/backbone/quantized/` |
| Editing Pro | MoE | 1250 亿总 / 158 亿激活 | 校准 W4A8 | `editing-pro/backbone/quantized/` |
| Editing Mini | Dense | 128 亿 | INT8 | `editing-mini/backbone/quantized/` |

- **共享 Refiner**：Avatar Pro/Mini 共用 129 亿 INT8 refiner；Editing Pro/Mini 共用 65 亿 INT8 refiner。
- **两段式架构**：Backbone（MoE/DiT 主干）先以约 0.5 秒为单位生成低分辨率潜变量块，再由任务专属 Refiner 经 **FastVS²R 单步流式超分**一步拉升至 1080p（API 最高支持 2K）。
- **依赖组件**：
  - LightVAE 解码器（随仓库提供）
  - T5Gemma 文本编码器（**需单独接受 Google Gemma 条款**）
  - Wan2.2-TI2V-5B 的视频编码器
  - Avatar 额外需要 Audio VAE 与 Meta wav2vec2-base-960h 语音编码器
- **权重访问**：需在 Hugging Face 登录有权限的账号，并接受 T5Gemma 条款；提供 `hf download ... --include` 命令按任务下载。

### 3.3 训练方法（论文要点）

- **双向预训练**：先在完整视频上以双向注意力训练速度场预测（Avatar 用分层时序字幕，Editing 用单向+双向字幕）。
- **因果流式训练**：从双向模型初始化，改用块因果时序注意力逐个生成视频块。
- **Self-Replay Forcing（自回放强制）**：先无梯度地自回归生成历史，再对自身生成的历史重新加噪并单步可微回放，用 DMD（分布匹配蒸馏）+ LPIPS + DINOv2 感知损失监督——从根源抑制长时直播的误差累积。
- **数据构造**：Avatar 侧包含前景语音分离、物体交互合成、换装/换背景合成；Editing 侧用 SAM 3、SCAIL-2、Bernini、NormalCrafter 等专家模型构造时间对齐的源/编辑视频对，防止身份/布局泄漏。

### 3.4 推理系统工程（"工程狠活"）

论文称采用 TurboDiffusion / TurboServe 的部分技术，四大优化：

1. **高效注意力**：按层敏感度混合使用 SageAttention、SpargeAttention、Sparse-Linear Attention，在不明显损失质量的层用更激进的稀疏/量化。
2. **线性层量化**：MoE 专家权重采用 W4A8（4 位权重、8 位激活），结合 SmoothQuant 与渐进分组量化；分组 GEMM 核一次启动处理不同专家的矩阵乘。
3. **算子融合与启动优化**：将短算子融合为 Triton/CUDA 核，对稳定子网络用 CUDA Graph 捕获，整块重放；Editing 进一步用全网 CUDA Graph 消除调度开销。
4. **多卡并行**：张量并行 + token 分片，Q/K/V 按注意力头切分，每个 GPU 持有每个专家的一部分；跨 GPU 通信与专家计算融合、异步重叠；传输张量化。项目负责人张金涛是 SageAttention / SpargeAttention / TurboDiffusion 的核心作者。

---

## 四、性能评测（注意：主要为厂商自评）

### 4.1 评测体系

- **S3-Bench**（自建，500 例）：Avatar 147 例（7 类任务 × 21）、Editing 229 例、Game 124 例（89 渲染 + 35 世界模型）。
- **公开基准**：MoChaBench、THEval、HOIVG、GroundedInter、RefVIE-Bench、TryAny-Bench、Sparkle；以及第三方榜单 StreamEval。

### 4.2 关键结果

**Avatar：**
- S3-Bench-Avatar 七项任务综合分全部第一；语音驱动生成 4.601/5，时间稳定性 1.000，指令遵循 0.773。
- GroundedInter 全任务成功率 **56.93%**，约为 LongCat-Video-Avatar 1.6（22.06%）的 2.5 倍。
- 相比 S2：瞬时换背景 +36.4%、瞬时换装 +25.8%、走入新背景 +23.6%、中途换物体 +10.3%、镜头运动 +9.6%。
- 人工盲测：瞬时换装/换景 100% 偏好率，运镜 76.2%。
- StreamEval 榜单（2026-12-07）：数字人对话综合分 95.05 第一（音画同步 87.93，S2 为 84.87），包揽对话/表演/指令编辑/参考编辑四项第一。

**Editing：**
- S3-Bench-Editing 总分 3.53，领先 XMAX X2.1（3.13）；短视频子集 3.50 领先 Decart Lucy 2.6（3.07）。
- 人工盲测胜率：对 Decart Lucy 2.6 为 73.3%，对 XMAX X2.1 为 95.2%。
- RefVIE-Bench、TryAny-Bench、Sparkle 三项公开基准均排第一；源内容保留得分 96.32。

**局限性（第三指出）**：这些是**厂商自行开展的对比**，非独立排名；Artificial Analysis 等中立榜单尚无 Vidu S3；论文未与 Veo/Kling 等离线片段生成器直接可比；且**未公布 FPS、毫秒级端到端延迟、具体 GPU 型号与数量**，"1080p 实时"属厂商自报，多卡条件才成立。

---

## 五、部署与使用

### 5.1 硬件与软件要求（官方）

| 场景 | GPU | 显存 | 磁盘 | 其他 |
| :--- | :--- | :--- | :--- | :--- |
| S3-Studio（实时网页） | 8 张 NVIDIA GPU | 每卡 ≥32GB 推荐 | 每个模型首次 70–150GB | DashScope API Key、支持 WebCodecs H.264 的浏览器 |
| 离线 CLI | 4 张 NVIDIA GPU | — | 同上 | — |

- 环境：Python 3.14、PyTorch 2.11.0+cu130、CUDA 13.0、SageAttention 2.2.0、FlashAttention 2.8.3.post2（较新，现有推理镜像多半不含）。
- 组件：S3-Director（实时指令与媒体中继）、S3-Engine（推理与 H.264 推流）、S3-Studio（浏览器客户端）。

### 5.2 社区/框架支持

- **vLLM-Omni**：发布当天即合并 PR #11808，支持 `Omni(model="GensPI/Vidu-S3")` 跑 Avatar/Editing 的 Mini 和 Pro；但对实时流式端点 `/v1/realtime/video` 的支持（PR #11813）当时仍在审查，开放权重路径仍是批处理/分块而非完整实时。
  - 社区配方验证：`avatar-mini`/`editing-mini` 可在**单张 NVIDIA H200** 上以 24 fps 运行（INT8 权重、BF16 激活）；Pro 用 TP4 在 4 张 L20X 上验证；Mini 也支持 2 张 L20X（ulysses_degree=2）及 RTX 5090 单卡方案。
  - 注意：这些并非生数官方支持配置，属于社区集成。
- **DiffSynth-Studio**：提供 Repackage 版本，把 Pro 的 TP4 分片重打包为单卡原生 bf16/W4A8，支持单卡 offload 推理。
- 暂无原生 ComfyUI 节点/工作流（截至 2026-12-08）。
- Hugging Face 上有 3 个 Spaces（如 `hugging-apps/vidu-s3-avatar`、`townbox/vidu-s3-mini`）可体验。

---

## 六、许可证与合规风险（重点）

Vidu S3 采用 **Vidu S3 Community Model License Agreement**（许可日期 2026-12-06），**不是标准开源许可证**，关键条款：

| 条款 | 内容 |
| :--- | :--- |
| **排除地域** | 欧盟、英国、美国、韩国（"Excluded Territories"）默认无权使用；需生数书面授权 |
| **授权范围** | 适用地域内可商用/非商用使用、复制、修改、微调、再分发、作为托管服务运行 |
| **收入门槛** | 被许可方及关联方从 Vidu S3 相关产品获得的年总收入 > **100 万美元**时，须主动通知生数并取得单独书面授权（费用另议） |
| **署名要求** | 商业产品须在 UI 上显著展示"Vidu S3"；再分发须附协议、标明修改、保留声明"This product is based on Vidu S3." |
| **输出限制** | 输出不得用于训练/微调/蒸馏/改进除 Vidu S3 及其衍生模型之外的任何 AI 模型 |
| **安全限制** | 不得移除护栏/水印；禁止军事、高风险自动化决策、违法内容等；附 AUP |
| **上游条款** | T5Gemma 组件另受 Gemma 条款约束，需单独接受 |
| **法律与争议** | 适用中国法律，北京国际仲裁院仲裁 |

**影响**：对美国/欧盟/英国/韩国的团队，不联系生数就无法合法使用；其他地区可用但有署名、收入申报、输出用途限制。把"开源"理解为 Apache 2.0 式自由是不准确的。

---

## 七、竞争格局与定位

- **直接竞品**（实时流式）：Vivix（估值超 13 亿美元）、HeyGen、Tavus、Decart Lucy 2.6、XMAX X2.1、SANA-Streaming、EdenLive、TaoMate-R1、LongCat-Video-Avatar、AptAvatar、MuseTalk 等；多锁在闭源 API 后按秒收费，且大多只做对话数字人或实时编辑单边能力。
- **离线视频生成模型**（不同赛道）：Sora、Veo、Kling、Wan、Seedance、PixVerse 等——Vidu S3 不与之直接可比，其论文用"αN vs βN/m"论证实时交互视频的算力需求可达离线视频的百倍以上（当 m>100）。
- **差异化**：Vidu S3 是少数同时开放**交互 + 编辑 + 智能体编排**完整底座、且权重与代码齐备的方案；但 lacking 独立评分、无公开价格、无 ComfyUI 生态、硬件门槛高。

---

## 八、结论与建议

1. **适合谁**：新加坡、中国、日本、巴西、加拿大等"适用地域"内，具备多张 32GB+ GPU、需要自建实时数字人/直播编辑底座的团队；或想用单卡 H200/5090 通过 vLLM-Omni 做 Mini 级评估的研究者。
2. **不适合谁**：美国/欧盟/英国/韩国未获授权团队；期待 Apache 式无约束开源、或只有单张消费卡想跑 Pro 的开发者；需要成熟 ComfyUI 工作流的人。
3. **待验证事项**：等待独立 Elo/榜单评分、官方 API 定价、实时流式 PR 合并与第三方实测延迟；关注 S3-Game 是否后续开源。
4. **总体评价**：这是实时交互视频领域一次里程碑式的开放权重发布——技术报告扎实、系统优化深入、生态适配快；但许可证的地域排除和自评基准的局限要求采用方保持审慎。

---

## 参考来源

1. [GensPI/Vidu-S3 — Hugging Face 模型卡](https://huggingface.co/GensPI/Vidu-S3)
2. [Vidu S3 技术报告 arXiv:2612.05429](https://arxiv.org/abs/2612.05429) · [HTML 全文](https://arxiv.org/html/2612.05429v2)
3. [shengshu-ai/Vidu-S3 — GitHub 仓库](https://github.com/shengshu-ai/Vidu-S3)
4. [Vidu S3 Community Model License Agreement（LICENSE 原文）](https://raw.githubusercontent.com/shengshu-ai/Vidu-S3/HEAD/LICENSE)
5. [新智元：最强国产实时视频模型开源（智源社区转载）](https://hub.baai.ac.cn/view/60502)
6. [OrcaRouter：Vidu S3 开放权重，但排除四个市场](https://www.orcarouter.ai/zh-CN/blog/vidu-s3-open-weights-vllm-omni)
7. [vLLM-Omni 配方：Vidu S3 在 NVIDIA H200 上的实时视频](https://github.com/vllm-project/vllm-omni/blob/b0c01d024175ffd7eb738816e13f48cee8f6f79a/recipes/GensPI/Vidu-S3-H200.md)
8. [网易/IT之家：生数科技开源 Vidu S3 实时视频模型](https://www.163.com/dy/article/LDMTGA700511B8LM.html)
9. [搜狐/彭博社：生数科技考虑赴港 IPO](https://m.sohu.com/a/1064925719_122014422)
10. [36氪：生数科技冲刺上市，首部 AI 院线电影却帮了倒忙](https://36kr.com/p/4062358515307657)
11. [DiffSynth-Studio 文档：Vidu-S3](https://diffsynth-studio-doc.readthedocs.io/en/latest/Model_Details/Vidu-S3.html)
12. [TMCnet/PRNewswire：GensPI Release Vidu S3](https://www.tmcnet.com/usubmit/2026/12/10/10494458.htm)
13. [blockchain.news：Vidu S3 — Real-Time AI Models](https://blockchain.news/news/vidu-s3-real-time-ai-models)
