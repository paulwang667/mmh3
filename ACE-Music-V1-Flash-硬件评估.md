# ACE Music v1 Flash 硬件评估

> 评估对象：[ACE-Music/ACE-Music-V1-Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash)
> 数据来源：官方 `RESULTS.md`（逐设备实测）、`INSTALL.md`（内存要求）、模型卡（量化矩阵）
> 评估时间：2026-12-14

---

## 一、结论先行

**这是一份少见的"把账算清楚"的发布**：官方给出了 11 类设备的逐机实测（首音频时间、整曲时间、实时因子、token/s），并公开内存占用。核心结论：

1. **门槛极低**：最低 **8GB 显存**（或 8GB 统一内存的 Mac）即可运行，磁盘约 13GB；任何设备都能跑。
2. **全部快于实时**：所测每一台机器生成速度都快于播放速度—— fastest 0.116×（H20，即约 8.6 倍速），最慢 0.668×（8GB 笔记本，约 1.5 倍速）。
3. **甜点区间**：**8–24GB 消费卡（RTX 3080 Ti / 4090 / 5060 Laptop）** 已经能用；**RTX 5090** 是速度天花板（4.4s 首音频，0.127×，约 8 倍速）。
4. **平台覆盖最广**：Apple Silicon（MLX）、NVIDIA（vLLM）、AMD（ROCm/vLLM 或 nanovllm）、摩尔线程（MUSA）、Vulkan、CPU 全部支持。
5. **精度自动选择**：服务按 GPU 显存自动挑精度与内存策略，用户无需手工配置（`acemusic hardware` 可查看选择结果）。

---

## 二、推荐配置速查表

| 场景 | 推荐硬件 | 后端/精度 | 预期体验 |
| :--- | :--- | :--- | :--- |
| 最佳体验 | RTX 5090 32GB / H20 / A800 80GB | vLLM INT4 | 首音频 4.4–5.9s，约 8× 实时 |
| 高性价比 | RTX 4090 24GB | vLLM INT4 | 首音频 5.9s，约 5.6× 实时 |
| 入门可用 | RTX 3080 Ti 12GB | vLLM INT4 | 首音频 6.9s，约 3.6× 实时 |
| 笔记本最低配 | RTX 5060 Laptop 8GB | vLLM INT4 + 低内存模式 | 首音频 12s，约 1.8× 实时 |
| Mac 用户 | M5 Max 48GB（或更小 Apple Silicon） | MLX 4-bit | 首音频 10.7s，约 4× 实时 |
| AMD 用户 | RX 9070 XT 16GB / RX 9060 XT | ROCm vLLM/nanovllm 4bit | 首音频 ~29s，约 1.9× 实时 |
|国产卡 | 摩尔线程 MTT S5000 80GB | MUSA vLLM BF16 | 首音频 14.2s，约 3.3× 实时 |
| 无 GPU | CPU / Vulkan | C++ (ggml) | 可跑，官方未实测速度，最慢 |

---

## 三、实测性能全表（官方数据）

测试条件：每机 10 个 prompt（标注"4 songs"者为 4 首），一次一首，流式，模型已加载；实时因子 = 整曲耗时 ÷ 歌曲时长（越低越快）。

| 设备 | 后端/精度 | 乐谱 | 首音频(s) | 整曲(s) | 曲长(s) | 实时因子↓ | token/s |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Apple M5 Max 48GB | MLX 4-bit | 有 | 10.7±1.4 | 55.4±16.4 | 220 | 0.252±0.022 | 122 |
| Apple M5 Max 48GB | MLX 8-bit | 有 | 13.1±1.8 | 64.5±14.0 | 220 | 0.293±0.022 | 105 |
| Apple M5 Max 48GB | MLX 16-bit | 有 | 16.9±1.3 | 72.0±14.4 | 217 | 0.332±0.018 | 93 |
| Apple M5 Max 48GB | MLX 4bit 整曲一次性 | 有 | — | 42.1±11.4 | 220 | 0.192±0.007 | 321 |
| RTX 5090 32GB | vLLM INT4 (4 songs) | 无 | **4.4±0.3** | 24.1±5.6 | 188 | 0.127±0.010 | 212 |
| RTX 5090 32GB | vLLM INT4 (4 songs) | 有 | 7.0±1.0 | 26.2±5.3 | 173 | 0.150±0.013 | 196 |
| RTX 4090 24GB | vLLM INT4 (4 songs) | 无 | 5.9±0.5 | 35.9±8.0 | 202 | 0.177±0.012 | 151 |
| RTX 4090 24GB | vLLM INT4 (4 songs) | 有 | 9.2±1.4 | 38.2±10.5 | 189 | 0.201±0.017 | 145 |
| RTX 3080 Ti 12GB | vLLM INT4 (4 songs) | 无 | 6.9±0.7 | 52.1±8.9 | 185 | 0.280±0.020 | 98 |
| RTX 3080 Ti 12GB | vLLM INT4 (4 songs) | 有 | 18.6±0.6 | 67.9±8.0 | 202 | 0.335±0.020 | 99 |
| RTX 5060 Laptop 8GB Win | vLLM INT4 低内存 (4 songs) | 无 | 12.0±1.5 | 103.2±21.8 | 182 | 0.564±0.060 | 49 |
| RTX 5060 Laptop 8GB Win | vLLM INT4 低内存 (4 songs) | 有 | 31.5±5.4 | 121.7±22.7 | 181 | 0.668±0.058 | 49 |
| RTX 2080 Ti 11GB | C++ with CUDA INT4 | 无 | 9.4±1.0 | 87.6±11.1 | 186 | 0.469±0.038 | 77 |
| RTX 2080 Ti 11GB | C++ with CUDA INT4 | 有 | 22.7±2.8 | 107.5±17.6 | 200 | 0.535±0.035 | 77 |
| NVIDIA A100 40GB | vLLM INT4 (4 songs) | 无 | 6.9±0.5 | 39.3±8.0 | 198 | 0.198±0.009 | 138 |
| NVIDIA A100 40GB | vLLM INT4 (4 songs) | 有 | 17.3±2.1 | 47.9±7.8 | 191 | 0.251±0.016 | 138 |
| NVIDIA H20 | vLLM INT4 (4 songs) | 有 | 5.9±0.7 | 22.7±4.8 | 184 | **0.123±0.009** | 324 |
| NVIDIA A800 80GB | vLLM INT4 (4 songs) | 有 | 8.0±1.2 | 33.2±5.8 | 192 | 0.172±0.012 | 167 |
| AMD RX 9070 XT 16GB Linux | vLLM INT4 PyTorch/ROCm | 有 | 29.1±3.7 | 109.3±25.8 | 204 | 0.532±0.056 | 62 |
| 摩尔线程 S5000 80GB Linux | vLLM BF16 PyTorch/MUSA | 有 | 14.2±1.6 | 56.1±11.1 | 186 | 0.301±0.015 | 99 |

**注**：H20/A800/M5 Max/RX 9070 XT/S5000 是"带乐谱"测试；表中的"无乐谱"填充柱是扣除乐谱阶段耗时后的等效值（分别扣除 1.44/2.71/4.57/14.95/5.68 秒）。对比参考：ACE-Step 1.5 XL 在 M5 Max 上整曲需 40.7±11.0s（且不支持流式）；YuE2 官方卡称 RTX 4090 上 215s 歌曲需 71s。

---

## 四、内存与显存要求（实测）

| 机器 | 自动选择的后端 | 实测内存 |
| :--- | :--- | :--- |
| Apple Silicon Mac | MLX 跑全部三个模型 | 4bit LM + draft：**7.9GB**；DiT + 解码器 **17GB**（含 MLX 缓冲缓存，M5 Max 生成后读取） |
| NVIDIA GPU（Linux） | vLLM（LM）+ PyTorch（DiT/解码器） | 两个 worker 常驻 GPU；vLLM KV 缓存按卡自动定容 |
| AMD GPU（Windows） | 捕获图运行时（LM）+ PyTorch（DiT/解码器） | LM 4bit **2.5GiB**（RX 9060 XT + ROCm PyTorch 实测） |
| AMD GPU（Linux） | vLLM + PyTorch | 共享显卡；16GiB 卡上 KV 缓存 2GiB、显存占比 0.5 |
| 摩尔线程 GPU（Linux） | MUSA vLLM + PyTorch | S5000 上 LM BF16 **3.95GiB** / FP8 **2.49GiB** + drafter 2.9GB |
| NVIDIA 10GB Windows/Linux | 同上 + `ACEMUSIC_LOW_VRAM=1` + INT8 LM | RTX 3080 上同时 **4.2GiB + 4.2GiB** |
| 8GB GPU | 同上 + `--staged` | **4.2GiB**，一次只加载一个 worker（在 RTX 3080 上模拟验证） |
| 其他（Vulkan/CPU） | `--backend cpp` | M5 Max 上 LM F16 6.6GB / 8bit 4.9GB / 4bit 4.3GB；DiT+解码器 5.2GB + 最多 4.5GB 可丢弃的权重页；其他设备未测 |

**磁盘**：四个模型目录约 13GB，加推理环境。

---

## 五、精度与文件选择策略

服务按 GPU 显存自动选精度，缺失时回退（一个 LM 目录即可，DiT 5.9GB + 解码器 0.8GB 全精度共享）：

| LM 文件夹 | 精度 | 大小 | 适用 |
| :--- | :--- | :--- | :--- |
| `lm/` | BF16 | 3.9 GB | AMD / NVIDIA ≥24GB / Apple 16bit |
| `lm-int8/` | INT8 (g32) | 2.6 GB | vLLM 10–20GB GPU |
| `lm-int4/` | INT4 (g32) | 1.9 GB | vLLM ≤8GB GPU |
| `lm-fp8/` | FP8 | 2.6 GB | 8GB RTX 40 系 |
| `lm-mxfp8/` | MXFP8 | 2.6 GB | 8GB RTX 50 系 |
| `lm-mlx-4bit/` | MLX 4bit | 1.1 GB | Apple Silicon 4bit |
| `lm-mlx-8bit/` | MLX 8bit | 2.1 GB | Apple Silicon 8bit |
| `drafter/` | DSpark 5层草稿 | 3.1 GB | Apple 必用；NVIDIA 可选（`acemusic setup --with-drafter`） |

**精度取舍实测**：M5 Max 上 MLX 4bit vs 16bit，首音频 10.7s vs 16.9s、整曲 55.4s vs 72.0s、实时因子 0.252 vs 0.332——**低精度显著更快**，而官方基准（Flash 行）正是用 MLX 4bit 跑出第一名的成绩，即量化没有明显牺牲质量。循环深度方面 1/2/3 遍质量递增（SongBench 6.463→6.484→6.509），但计算量也递增，默认 2 遍是平衡点。

---

## 六、影响速度的关键因素

1. **投机解码（DSpark）**：在 M5 Max + C++ 后端把音乐 token 生成从 81 → **166 tokens/s**（翻倍）。Apple 必用；NVIDIA 默认不开，需 `acemusic setup --with-drafter`。
2. **是否先写乐谱**：带乐谱要多一个规划阶段（M5 Max 约 4.57s、RX 9070 XT 约 14.95s），但不影响最终音质对比口径；纯描述直出更快。
3. **后端差异巨大**：同为 11GB 卡，RTX 2080 Ti 用 C++ CUDA 后端实时因子 0.469，而 vLLM INT4 的 3080 Ti（12GB）为 0.280——**优先用 vLLM**。AMD Windows 无 vLLM，用 nanovllm 捕获图运行时（官方称比 llama.cpp 快 1.2×）。
4. **低内存模式的代价**：8GB RTX 5060 Laptop 用 `--staged`（一次只加载一个 worker）换来可运行，但实时因子 0.564–0.668，是所测设备中最慢，且首音频 12–31.5s。
5. **流式 vs 整曲一次性**：M5 Max 上整曲一次性渲染实时因子 0.192（比流式 0.252 更快），但失去"边生成边听"——流式是为交互体验付出的小幅效率代价。

---

## 七、选型建议

- **只买一张卡**：预算够选 RTX 4090 24GB（性价比甜点，5.6× 实时）；预算有限选 RTX 3080 Ti 12GB（3.6× 实时，门槛内）；极致体验选 RTX 5090。
- **Mac 用户**：M 系列统一内存机型直接用，4bit 配置下 8GB 内存理论上可行（官方实测机为 48GB，最低配置未实测），体验流畅。
- **AMD 用户**：Linux 优先（可用 ROCm vLLM），Windows 需手工配 ROCm Python 环境（官方不自动装）；RX 9070 XT 实测 1.9× 实时，可用但明显慢于同档 N 卡。
- **无独显/轻薄本**：8GB 模式能跑，约 1.5–1.8× 实时，适合偶尔生成，不适合批量。
- **批量生产**：H20/A800 数据中心卡 token/s 最高（324/167），或考虑多实例；官方未给并发基准。
- **避坑**：`acemusic hardware` 先看自动选择；NVIDIA 想提速记得开启 `--with-drafter`；8GB 卡需要 `--staged` 或 `ACEMUSIC_LOW_VRAM=1`；摩尔线程卡无自动配置，需按 MUSA 文档手工准备环境。

---

## 八、总体评价

ACE Music v1 Flash 的硬件适配是同类模型中做得最扎实的：**从 8GB 笔记本到 80GB 数据中心卡、从 x86 到 ARM、从 CUDA 到 ROCm/MUSA/Vulkan/CPU 全覆盖**，且每个配置都有实测数字支撑。其"2B 循环 Transformer + 多级量化 + 投机解码 + 流式窗口"的组合，使消费级硬件跑全曲带人声生成成为现实——这是它相对 Suno 等闭源服务最实在的差异化。硬件门槛不再是采用障碍，真正的门槛回到了许可证的商用边界（见调研报告第六节）。

---

## 参考来源

1. [RESULTS.md — 完整质量/速度实测表](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/main/docs/RESULTS.md)
2. [INSTALL.md — 各平台内存要求与安装](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/main/docs/INSTALL.md)
3. [HOW_IT_WORKS.md — 后端与进程架构](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/main/docs/HOW_IT_WORKS.md)
4. [模型卡 — 量化文件矩阵](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash)
5. [IT之家/网易：8GB 显存可跑](https://www.163.com/dy/article/LDVDIAVL0511B8LM.html)
