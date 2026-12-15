# ACE Music v1 Flash 深度调研报告

> 调研对象：[ACE-Music/ACE-Music-V1-Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash)（Hugging Face 模型库）
> 调研时间：2026-12-14
> 数据来源：Hugging Face 模型卡与 LICENSE、GitHub 仓库及 docs、公司融资报道、循环 Transformer 论文、媒体实测

---

## 一、执行摘要

**ACE Music v1 Flash**（口号"Loop Is All You Need for SOTA Music Generation"）是中国 AI 音乐公司 **ACE（时域科技 / TimeDomain, Inc.）** 于 **2026 年 12 月 11 日**开源的**本地优先（local-first）全曲音乐生成模型**。它是闭源旗舰 ACE Music v1 的"本地推理版"——后者于 2026 年 11 月 20 日以 Elo 1160 登顶 Artificial Analysis 人声榜，首次超越 Suno v6（1144）。

核心特点：

1. **质量/速度双优**：在 WildSongBench 上，开放权重模型中 SongBench 平均分最高（6.582 vs YuE2 6.494），提示词遵循 Q3O 最高（4.791）；总体指数 83.28，仅次于闭源 Mureka 9（83.94），但首音频仅 6.06 秒（Mureka 9 为 16 秒）。
2. **真正跑得动的"全曲流式生成"**：RTX 5090 上 4.4 秒出首音频、3分40秒歌曲 55 秒完成；最低 **8GB 显存**笔记本 GPU 可跑，支持 Apple Silicon / NVIDIA / AMD / Vulkan / CPU。
3. **技术创新——循环 Transformer**：把 Qwen3.5-2B 的 24 层物理权重当作 32 层逻辑深度使用（中间 8 层重复两次），"用小模型的权重换大模型的深度"；配合 DSpark 草稿模型投机解码、2B DiT + 卷积解码器，30.72 秒窗口流式出音频。
4. **可编辑的乐谱控制**：先用 ABC 记谱法写出旋律/和弦，用户可改谱后重新生成，也支持翻唱用户提供的歌曲；支持 30 种语言演唱、最长 10 分钟 48kHz 立体声。
5. **产品化完整**：`acemusic` 一套程序覆盖桌面 App、Web 页、CLI、HTTP 后台服务、Agent skill；一行命令安装，自带 200 个示例。
6. **许可证比 Vidu S3 友好但仍有门槛**：代码 Apache 2.0；权重为社区许可证——无地域排除，商用允许，但有"年营收 50 万美元申报线"和"专门做音乐生成 SaaS 需单独授权"两条关键限制。

**一句话判断**：这是目前**最适合本地部署的开放权重全曲音乐生成模型**——在质量、速度、硬件门槛、工程完整度上取得罕见的平衡，且证据链相对透明（提供完整复现脚本与逐配置数据）；采用者需重点关注营收门槛与"音乐生成服务需单独授权"的合规边界。

---

## 二、发布主体与背景

### 2.1 公司：ACE / 时域科技（TimeDomain, Inc.）

- 中国 AI 音乐公司，2025 年 Q1 开始自研音乐生成基础模型，核心产品面向专业音乐人的 AI Native 创作平台 **ACE Studio**。
- 商业化：ACE Studio 月收入达数百万美元，约 **90% 来自海外**，毛利率约 90%；据晚点报道年收入约 2000 万美元。
- 融资：2026 年 9 月完成近 **4000 万美元**新一轮融资（CCV、顺为资本、Alphaist 等），是 AI 音乐赛道融资额最高的华人创业团队之一。
- 团队近 40 人，横跨音乐生成、音乐理解、AI 工程、音乐制作与产品。创始人郭靖。
- 曾开源 **ACE-Step** 系列音乐生成模型（GitHub 2025 年 4 月创建）；ACE Music v1 Flash 建立在 ACE-Step 1.5、YuE2、εar-VAE2、SheetSage2 等前人工作之上。
- 注意：权重许可证的授权方写的是美国实体 **TimeDomain, Inc.**，适用美国加州法律——这是为海外市场合规做的法律架构安排。

### 2.2 关键技术谱系

| 组件/思想 | 来源 |
| :--- | :--- |
| 基础语言模型 | Qwen3.5-2B-Base（Apache 2.0） |
| 循环 Transformer 拓扑 | 《Towards Looped Models Done Right, Part I》（arXiv:2610.23036，CMU/MBZUAI 等，Huginn 架构） |
| 提示词/乐谱规划 | Symbolic CoT（ACE Music v1 引入） |
| 音频生成 | YuE2、εar-VAE2、ACE-Step 1.5、DSpark 投机解码 |

---

## 三、模型架构与工作流

### 3.1 三段式流水线（边写边播）

```
描述 + 歌词
   ↓
① 循环语言模型（2B，Qwen3.5 改造）：
   计划（速度/调性/拍号/长度）→ 可选乐谱（ABC 记谱法）→ 音乐 token（每秒 25 个，词表 32768）
   ↓
② 2B DiT（flow matching 训练）：音乐 token + 描述/歌词 → 128 通道、25fps 音频 latent；每窗口 16 次前向
   ↓
③ 卷积解码器 + 逆 STFT → 48kHz 立体声音频
```

- **流式机制**：DiT 不等整首写完——凑够 768 帧 token（30.72 秒）就渲染第一个窗口并播放；之后每个窗口回看 256 帧以衔接已播放音频，再新增 512 帧。因此"听到第一声"远早于"整首写完"。
- **约束解码**：语言模型分阶段只能产出对应类型的 token（文本→乐谱→音乐），不会串台。

### 3.2 循环 Transformer（核心创新）

- Qwen3.5-2B 的 24 层物理权重按 **8 层前奏（prelude）+ 8 层共享循环块（recurrent block）+ 8 层尾声（coda）** 组织；循环块每 token 默认跑 2 遍（即 24→32 层逻辑计算），同一套权重支持 1/2/3 遍（24/32/40 层）。
- 每次循环保留各自的注意力与循环状态；第一遍的结果回注到输入并与前奏输出混合，第二遍用相同权重精修。
- **4 层中 3 层用门控线性注意力（gated linear attention）**——每层维持固定大小状态而非回看全部历史 token，每 4 层用 1 次全注意力，使数千 token 的长曲续写保持廉价。
- 模型在 1/2/3 遍三种深度下都训练过：WildSongBench（带乐谱）SongBench 平均分别为 6.463 / 6.484 / 6.509，深度越深质量越高。
- 依据论文，这类 prelude–recurrent–coda 三明治结构在匹配参数规模下优于同类循环架构；循环模型可用远少于前馈模型的常驻参数达到同等逻辑深度。

### 3.3 DSpark 草稿模型与投机解码

- 5 层草稿模型读取语言模型内部状态，一次提议多个 token；语言模型单遍校验并保留自己会采样的那些——分布与逐 token 生成一致，无损加速。
- 在 M5 Max + C++ 后端上把音乐 token 生成从 81 提升到 166 tokens/s。

### 3.4 软件栈与产品形态

- Rust 服务负责 HTTP/队列/曲库/状态；Python executor 负责推理阶段编排；常驻两个 worker（语言模型、DiT+解码器）。
- 三种后端按硬件自动选择：Apple Silicon→MLX；NVIDIA/AMD→vLLM/PyTorch；其他→llama.cpp/ggml。
- 一套程序多种入口：桌面 App（macOS .dmg / Windows .exe/.msi / Linux .deb/.rpm/.AppImage）、Web 页（localhost:23765，边播边显示乐谱、保留所有版本）、CLI（`acemusic run`）、HTTP 服务、Agent skill（含 `.claude-plugin`）。
- 上行采样：一行 curl/irm 安装脚本；约 13GB 磁盘；200 个内置示例。

---

## 四、模型文件与量化矩阵

| 文件夹 | 内容 | 适用 | 大小 |
| :--- | :--- | :--- | :--- |
| `lm/` | 语言模型 BF16 + tokenizer + loop 权重 | AMD/NVIDIA ≥24GB、Apple 16bit | 3.9 GB |
| `lm-int8/` | INT8（group 32） | vLLM，10–20GB GPU | 2.6 GB |
| `lm-int4/` | INT4（group 32） | vLLM，≤8GB GPU | 1.9 GB |
| `lm-fp8/` | FP8 | 8GB RTX 40 系 | 2.6 GB |
| `lm-mxfp8/` | MXFP8 | 8GB RTX 50 系 | 2.6 GB |
| `lm-mlx-4bit/` | MLX 4bit（group 64） | Apple Silicon 4bit | 1.1 GB |
| `lm-mlx-8bit/` | MLX 8bit | Apple Silicon 8bit | 2.1 GB |
| `drafter/` | 5 层 DSpark 草稿模型 | Apple 必用，NVIDIA 可选 | 3.1 GB |
| `dit/` | 2B DiT + 文本 tokenizer | 所有配置 | 5.9 GB |
| `decoder/` | 音频解码器 | 所有配置 | 0.8 GB |

只需一个 LM 文件夹；DiT 与解码器全精度共享。`acemusic` 自动按 GPU 选精度并在缺失时回退。发布一个月下载量 3,428；GitHub 2.1k stars / 169 forks；Hugging Face 上有 12 个 Spaces、8 个 finetune、11 个量化衍生模型。

---

## 五、性能评测

### 5.1 质量（WildSongBench，192 prompts：94 中文 + 98 英文）

指标口径沿用 YuE2 论文（每 prompt 生成 2 首，取 PER 较低者评分）：

| 模型 | SongBench mus. | SongBench mean | SongEval mean | PQ | MuLan | AllMusicCaps | Q3O | PER↓ |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Flash** | **5.743** | **6.582** | **4.291** | 8.205 | 0.449 | **0.433** | **4.791** | 0.0949 |
| Flash, with score | 5.659 | 6.517 | 4.273 | 8.218 | 0.452 | 0.431 | 4.729 | **0.0812** |
| YuE2, with score | 5.652 | 6.494 | 4.235 | **8.285** | **0.496** | 0.419 | 4.682 | 0.0830 |

- Flash 逐 prompt 比 YuE2 的 SongBench 均值高 0.083（95% 区间 0.043–0.122）。
- Q3O（Qwen3-Omni 评分的提示词契合度）4.791——论文表中所有系统（含托管）无人更高。
- "best of 8" 规则下（YuE2 论文附录 A.3）Flash 的 SongEval 均值 4.353、Q3O 4.778 仍为最高。
- 自建 ASB（200 prompts，160 人声 30 语言 + 40 器乐）：Flash SongBench 6.782 第一，领先 YuE2（6.632）与 ACE-Step 1.5 XL（5.899）。

### 5.2 综合指数与速度（11 系统对比）

| 系统 | Quality | Alignment | Overall | 首音频(s) |
| :--- | :--- | :--- | :--- | :--- |
| **ACE Music v1 Flash** | 80.26 | **86.30** | **83.28** | **6.06**（H100 实测） |
| Mureka 9 | 90.00 | 77.88 | 83.94 | 16 |
| Suno v6 | 80.00 | 85.07 | 82.54 | 7.7 |
| YuE2 | 77.28 | 85.10 | 81.19 | 54.7 |
| ACE-Step 1.5 | 59.71 | 74.07 | 66.89 | 7.1 |

速度实测（典型）：RTX 5090 INT4 首音频 4.4s、整曲 24.1s/188s 歌曲（实时因子 0.127）；M5 Max 4bit 10.7s / 55.4s 完成 220s 歌曲；8GB RTX 5060 Laptop 低内存模式也能在 103s 内完成约 182s 歌曲（因子 0.564）；AMD RX 9070 XT、摩尔线程 S5000、国产平台均有实测。**所有 tested 机器均快于实时播放**。

### 5.3 证据质量说明

- 团队公开了 **RESULTS.md 全部表格 + REPRODUCE.md（prompts/seeds/scorers）+ 逐设备/精度数据 + bootstrap 区间**，复现透明度高于一般厂商自评。
- 但需注意：Flash 的对比行由 ACE 自己测量；YuE2 论文原表行由 YuE2 作者测量（ACE 未重跑）；且 YuE2 的 legacy 解码器在 SongBench 上高约 0.2（6.732），若用 legacy 口径则 Flash 6.582 略低——报告明确披露了这一"两种公平读法"，态度诚实。
- 第三方榜单：托管的 ACE Music v1（非 Flash）在 Artificial Analysis 人声榜以 Elo 1158 排第一（2026-12-03 截图），Flash 本身未在该榜独立列出。

---

## 六、许可证与合规（与 Vidu S3 对比）

**权重：ACE Music v1 Flash Community License Agreement**（授权方 TimeDomain, Inc.，加州法律）；**代码：Apache 2.0**。关键条款：

| 条款 | 内容 |
| :--- | :--- |
| 授权范围 | 全球、非独占、不可转让、不可再许可、免版税：使用/复制/修改/衍生/分发/公开演出/展示 |
| **营收门槛** | 你及关联方**年总营收**（所有来源）首次超过 **50 万美元**时，30 天内书面通知 ACE；已运行用途可续 90 天，之后需单独书面许可（ACE 自行定条件/费用） |
| **音乐生成服务例外** | 专门以"根据用户提示/歌词/音频生成音乐"为主营的 API/SDK/网站/App 需**单独书面许可，无论营收**；但游戏中嵌音乐、视频编辑器/助手的子功能、只交付成品的代工、免费非商业化研究演示不需要 |
| 署名 | 任何向他人提供的产品/服务（含 CLI/API）必须在界面/帮助/文档中显示"ACE Music"链接到 acemusic.ai；衍生模型卡须声明基于 ACE Music v1 Flash |
| 分发 | 附协议、标注修改、附 NOTICE 文本；不得施加与协议冲突的条款 |
| **输出限制** | 不得用输出训练/蒸馏/改进其他 AI 模型（允许训练检测 AI 音频/水印的模型）；ACE 不主张输出版权 |
| AUP | 禁止侵犯 IP、未经同意模仿真人歌手声音/形象、CSAM、暴力极端、选举/公共卫生欺骗、军事用途等 |
| 上游 | 语言模型源自 Qwen3.5-2B-Base（Apache 2.0），Apache 条款独立适用 |

**对比 Vidu S3**：ACE 无地域排除（更宽松）；但两者都有"营收超阈值需另行授权"和"输出不得.train 其他模型"条款。ACE 的"音乐生成即服务需单独授权"是 Vidu 没有的额外限制——**想做 Suno 式 API 产品必须谈授权**；而把音乐作为游戏/视频工具的子功能则自由。

---

## 七、竞争格局与定位

- **闭源托管竞品**：Suno v6、Mureka 9、Udio、Google Lyria 等。Flash 综合指数 83.28 逼近 Mureka 9（83.94）、略高于 Suno v6（82.54），且首音频更快；ACE Music v1（闭源）在 AA 人声榜第一。
- **开放权重竞品**：YuE2、ACE-Step 1.5 XL、HeartMuLa、LeVo 2、DiffRhythm 2、Muse、MM Music 3 等——Flash 在 SongBench 均值、Q3O、速度上整体领先。
- **差异化**：
  - 唯一把"循环 Transformer"用于大规模音乐生成并验证有效的方案，2B 参数达到接近 3B 深度的效果；
  - 硬件门槛最低（8GB），且跨 Apple/NVIDIA/AMD/国产卡/CPU；
  - 乐谱级可控（ABC notation + 改谱重生成 + 翻唱）， Symbolic CoT 路线；
  - 工程产品化最完整（一行安装、桌面 App、Web、CLI、API、Agent skill）。
- **局限**：10 分钟长曲的连贯性未充分验证（基准多为 ~3 分钟）；音乐服务的商用授权边界较严；模型无正式技术论文（仅 GitHub 技术说明 + 引用的循环模型论文）。

---

## 八、结论与建议

1. **适合**：个人创作者、研究者、需要在本地/私有环境生成带人声歌曲的团队；希望获得乐谱级可控性的音乐科技产品（作为子功能）；8GB–24GB 消费级 GPU 或 Mac 用户。
2. **不适合**：想直接搭"AI 音乐生成 API/网站"且年营收可能超 50 万美元的团队（需先谈授权）；需要正式同行评审论文支撑的场景。
3. **亮点值得关注**：循环 Transformer 在生成模型上的工程验证、DSpark 无损投机解码、流式窗口重叠机制、跨硬件后端抽象——这些对本地大模型推理有普适参考价值。
4. **总体评价**：ACE Music v1 Flash 是当前"本地优先、开放权重、带人声全曲生成"赛道的事实标杆——质量/速度/门槛平衡出色，证据链透明，产品体验完整；其社区许可证在开放性与商业边界之间取得了比 Vidu S3 更友好的折中，但"音乐生成服务单独授权"条款需要采用者提前评估。

---

## 参考来源

1. [ACE-Music/ACE-Music-V1-Flash — Hugging Face 模型卡](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash)
2. [ACE Music v1 Flash Community License Agreement — LICENSE](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE)
3. [ACE-Music/ACE-Music-V1-Flash — GitHub 仓库](https://github.com/ACE-Music/ACE-Music-V1-Flash)
4. [RESULTS.md — 完整评测表与速度数据](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/main/docs/RESULTS.md)
5. [HOW_IT_WORKS.md — 架构与流水线说明](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/main/docs/HOW_IT_WORKS.md)
6. [Towards Looped Models Done Right, Part I — arXiv:2610.23036](https://arxiv.org/abs/2610.23036)
7. [新浪财经：ACE（时域科技）完成近 4000 万美元融资](https://finance.sina.com.cn/roll/2026-09-07/doc-iniqyvrw6395780.shtml)
8. [IT之家/网易：音乐生成模型 ACE Music v1 Flash 开源，8GB 显存可跑](https://www.163.com/dy/article/LDVDIAVL0511B8LM.html)
9. [PC Watch（日）：8GB VRAM 生成 10 分钟带人声歌曲](https://pc.watch.impress.co.jp/docs/news/2164501.html)
10. [Gigazine（日）：实测 ACE Music V1 Flash](https://gigazine.net/news/20261214-ace-music-v1-flash/)
11. [Artificial Analysis 人声音乐榜](https://artificialanalysis.ai/music/leaderboard/vocals)
12. [WildSongBench 数据集](https://huggingface.co/datasets/m-a-p/WildSongBench)
13. [YuE2 论文 — arXiv:2609.33757](https://arxiv.org/abs/2609.33757)
14. [acemusic.ai 项目主页](https://acemusic.ai/acemusic-v1-flash/)
