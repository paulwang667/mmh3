# Ref2VA 少步 LoRA 调研与实测（2026-12-08）

范围：mmh3 可加载的社区 Ref2VA Turbo LoRA。目标：把 8 步 Ref2VA（16 GB M1 上 25m45s）
压到更少步数。环境：M1 Mac mini 16 GB，448×256，73 帧，2 张参考图（513 token），
Sol-Attn + int8-fp16。

## 1. 社区生态全景（Hugging Face API + 官方文档核实，2026-12-08）

### lightx2v/Minimax-h3-Turbo（189 万下载，官方仓库）

| 文件 | 训练分辨率 | 训练 shift (V/A) | 步数 |
| --- | --- | --- | --- |
| `ref2v_turbo_4step_v0.1_...comfyui_bf16` | 544p | 12 / 3 | 4 |
| `ref2v_turbo_4step_v1.0_768p_...comfyui_bf16` | 768p | 12 / 3 | 4 |
| `ref2v_turbo_8step_v1.0/v1.1_...comfyui_bf16` | 768p | 6 / 3 | 8 |

Comfy-Org/MiniMax-H3 只镜像了 4step v0.1 和 8step v1.0；
**4step v1.0 需从 lightx2v 官方仓库单独下载**。

### lightx2v/Minimax-h3-Turbo-Fusion（2026-11-24 发布，8.9 万下载）

配方：lightx2v 最新 Ref2VA 蒸馏 ×1.0 + Pika Ref2VA Flex ×0.4 + Larry Turbo v4 EMA ×0.4，
合成单个 LoRA。4-step / 8-step，Full（3.78 GB）与 Lite r32（665 MB，保留 98.4%/97.8%
谱能量——权重统计，非画质指标）。README 推荐 Euler + shift 12/3。

**结论：mmh3 无法加载 Fusion LoRA**——它含每块的 `adaln_proj.linear` LoRA
（777 张量 vs mmh3 期望的 624），加载报错 `LoRA does not fit blocks.0.adaln_proj.linear`。
需要代码支持新增模块的 adapter 才能用。

### 其他（未实测）

- Pika-Labs/Pika-H3-Flex-Turbo-LoRA（21 万下载）：4step ref2va lite r32 310 MB，
  2step 版是 draft 用途，不能单独当完整 2 步生成；
- Larry Turbo v4 EMA（17 万下载）：Fusion 的组成部分；
- PulpCut/MiniMax-H3-Ref2VA-Turbo-INT8-ConvRot（1922 下载）：量化版，未验证兼容性。

**没有发现可用的单阶段 2-step Ref2VA LoRA**。

## 2. mmh3 实测结果

| LoRA | 步数 | shift (V/A) | sigma 序列 | TE 编码 | 采样 | 总时长 | 产物 |
| --- | ---: | --- | --- | ---: | ---: | ---: | --- |
| 8step v1.0（基线） | 8 | 6 / 3 | 1→0.46 | 43.2 s | 163–194 s/步 | 25m45s | out-ref2va.mp4 |
| **4step v0.1** | 4 | 6 / 3 | 1, 0.947, 0.857, 0.667 | 41.8 s | ~180 s/步 | **14m26s** | out-ref2va-4step.mp4 |
| 4step v1.0 | 4 | 12 / 3 | 1, 0.973, 0.923, 0.800 | 38.6 s | 223–245 s/步 | 17m56s | out-ref2va-4step-v10.mp4 |
| Fusion 4step Lite | 4 | 12 / 3 | — | 40.1 s | — | **加载失败** | 格式不兼容 |

要点：
- v0.1 用 shift 6/3（沿用了 8-step 的值）**能出片**，但 sigma 序列与官方 12/3 训练值
  不符——质量未经官方背书，需目视确认；
- v1.0 的 sigma 与官方 README 完全吻合（`[1, 0.9730, 0.9231, 0.8000]`），
  是"正确"的 4-step 配置，但 sigma 更高导致每步更慢；
- 提速真实有效：**14m26s / 17m56s vs 25m45s，省 30–44%**；
- 社区反馈（note.com 评测，外部来源）称 Fusion 4step 与 Ref2VA 4step 速度几乎相同
  （~4分16-17秒），差异在画质——mmh3 上 Fusion 用不了，不计入。

## 3. 结论：位置语言可修正 4 步偏左；4 步做草稿，8 步做生产（用户目视判定，2026-12-08）

对三个产物目视对比后的决定：

- **4 步（v0.1 / v1.0）主角有偏左的老问题**——但**不是不可修正**：
  在 prompt 里明确写位置语言（"right third of the frame"）后，
  用户目视确认**主角确实落在右三分之一**（见 §3.1 实验）。
  即：4 步的默认构图有偏左倾向，但**服从显式的构图指令**。
- **8 步 v1.0 仍是生产成片配置**——无需额外构图指令即稳定；最终交付只用 8 步结果。

### 3.1 位置语言实验（2026-12-08）

对照实验：唯一变量是 prompt 里的位置描述，其余条件完全一致
（2 图、seed 1、4step v1.0、shift 12/3、448×256）。

- prompt：`prompt-rightthird.txt`，在 summary 与 detailed_description 中四处强化
  "right third" / "left two thirds empty" / "never moves to center or left" / "camera stays still"；
- prompt token 513 → 601，耗时 14m05s；
- 产物：`out-ref2va-rightthird.mp4`（307 KB，明显小于无位置描述的 545 KB，
  符合"大片空街道 + 小主体"的预期）；
- **用户目视确认：主角确实在右三分之一位置** ✅。

**实践含义**：4 步草稿阶段的"偏左"不再是无解缺陷——把构图意图写进 prompt 即可。
推荐在六段式 prompt 的 `detailed_description` 里加入明确的主体位置描述
（如 "positioned in the right third of the frame"），并在 summary / retention_analysis
里重复一次以强化。不要只说 "centered"——用户反馈居中描述效果不佳，
具体方位（右三分之一）比笼统居中更可靠。

4 步省 30–44% 时间，配合位置语言后草稿可用性提升。推荐工作流：

```
4 步 + 显式位置语言做草稿（14-18 分钟）→ 目视确认构图/参考 → 8 步正式出片（25-35 分钟）
```

注：这与 H3 Image 的 `--draft-steps` 是同一思路（先低分辨率/少步草稿，再全量生成），
只不过视频侧目前要靠人工切换 LoRA 与步数，尚无 `--draft-steps` 机制。

## 4. 配置建议

1. **生产配置（8 步）**：沿用 docs/ref2va.md 的命令，8step v1.0 + shift 6/3；
2. **草稿配置（4 步）**：4step v1.0 + 官方 shift 12/3，命令：
   ```sh
   ./target/release/mmh3 generate --models models --out out.mp4 \
     --prompt-file prompt.txt --width 448 --height 256 --frames 73 \
     --reference a.png --reference b.png \
     --steps 4 --shift-video 12 --shift-audio 3 --attention sol --sparse-start 0 \
     --attention-precision int8-fp16 \
     --lora minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors
   ```
   需要 `tools/download-models.sh` 之外单独下载该文件（从 lightx2v 官方仓库）。
    草稿 prompt 建议在 `detailed_description` 里写明主体方位（参见 `prompt-rightthird.txt`），
    以抵消 4-step 默认的偏左倾向。
3. v0.1 更快但偏离官方 shift，且同样有主角偏左问题，仅作草稿备选；
4. 若要用 Fusion 的高质量，需要先给 mmh3 的 LoRA 加载器加 `adaln_proj` 模块支持——
   这属于代码改动，不在"下载即用"范围；且其"主角偏左"是否改善未验证。

## 5. 后续

- 若要把 v1.0 纳入 `download-models.sh`，加一个 `--ref2va-4step` 选项
  （从 lightx2v 仓库下载），并在 `docs/ref2va.md` 加推荐配置；
- 16 GB 上 6 图场景预计 4-step 约 20-22 分钟（vs 8-step 35m11s），值得复测。
