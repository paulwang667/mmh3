# ACE Music v1 Flash 张量映射（P0 探查结果）

> 探查时间：2026-12-14（随权重下载分批完成，后续补 LM/DiT 主权重两节）
> 方法：mmh3-core `SafeTensors`（mmap）读头 + config JSON；已实现于 `crates/mmh3-ace/{config,probe}.rs`，测试在 `tests/probe.rs`（文件缺失时跳过，存在时精确断言张量数）。

## 1. 语言模型 `lm/`（BF16，源 Qwen3.5-2B-Base）

- 架构 `Qwen3_5ForConditionalGeneration`，text 部分：hidden 2048、24 层、vocab **280845**、tie_word_embeddings=true、intermediate 6144。
- 层类型周期：3×`linear_attention` + 1×`full_attention`（full_attention_interval=4），共 18 线性 + 6 全注意力。
- 线性层：linear_conv_kernel_dim=4，num_key/value_heads=16，key/value head_dim=128，mamba_ssm_dtype=float32（门控线性注意力状态为 FP32）。
- 全注意力：8 heads / 2 KV heads，head_dim=256，partial_rotary_factor=0.25，rope_theta=1e7，attn_output_gate=true。
- **音乐 token**：BPE 词表 248044（max id 248043）；added tokens 共 32801 个，id 248044..280844；其中 `<|0|>`..`<|32767|>` 占 **248077..280844**（32768 个），与 drafter 的 mask_token_id=248077 一致。
- `model.safetensors`：**320 张量、BF16、约 1.948B 参数**，全部以 `model.language_model.` 为前缀；**无 vision tower 权重**（config 含 vision_config 但权重已裁剪，纯文本路径确认）。`embed_tokens` [280845,2048]（tie）。
- 线性层键（每层 14 张量）：`input_layernorm`、`post_attention_layernorm`、mlp×3（gate/up [6144,2048]、down [2048,6144]）、`linear_attn.{A_log[16], dt_bias[16], in_proj_a[16,2048], in_proj_b[16,2048], in_proj_qkv[6144,2048], in_proj_z[2048,2048], conv1d[6144,1,4], norm[128], out_proj[2048,2048]}` ——即标准 GatedDeltaNet 分解（16 heads × head_dim 128，qkv 合并投影，z 为门控值投影，depthwise conv k=4）。与 mmh3-moe 的 GatedDeltaNet 实现同族，P1 可直接适配。
- 全注意力层（每层 11 张量）：`self_attn.{q_proj[4096,2048], k_proj[512,2048], v_proj[512,2048], o_proj[2048,2048], q_norm[256], k_norm[256]}` + mlp×3 + 双 norm。注 q_proj 输出 4096=2×(8 heads×256)：含 attn_output_gate 的门分支，与官方 Qwen3.5 gated attention 一致，拆分约定需在 P1 核对。

### Loop 权重 `lm/loop/`

- `config.json`：layout=[8,8,8]（prelude/recurrent/coda 各 8 物理层），默认 depth=2，injection=`orthoinj`，ortho_eps=1e-6。
- `weights.safetensors`（BF16，3 张量）：`projection.weight` [2048,2048]、`dt_bias` [2048]、`log_a` [2048]。
- 待确认：orthoinj 的精确数学（正交注入形式）——P1 需对照官方实现/looped 论文逐式复刻，并以同种子 logits 对拍。

## 2. DiT `dit/` ✅ 已探查

- `weights.safetensors`：**1003 张量、BF16、约 2.937B 参数**。config 同前：patch_size=1；sampler num_steps=**50**、cfg_scale=1.0、guidance=`apg`（momentum -0.75、eta 0、norm_threshold 2.5）、shift=1.0。
- 组成（张量数为前缀计数）：
  - `model.transformer` 336：主 tower，24 层 hidden 2048 hybrid（linear/full 键名与 LM 同构：`linear_attn.*` / `self_attn.*`，含 q_proj [4096,2048] 门控双倍）。
  - `prompt_encoder.transformer` 318 + `lyrics_encoder.transformer` 318：两个独立文本塔，各 24 层 hidden 1024、intermediate 3584（18×14 线性层 + 6×11 全注意力层 = 318 ✓ 与 LM 同构）；各自 `embed_tokens` [248320,1024] + `norm`。
  - `model.embeddings` 4：`mask_embed` [2,2048]、`ace_music_token_proj` **[2048,512]**（512 维音乐 token 嵌入→tower hidden）、`time_embed` [4096,2048]（时间步嵌入表）。
  - 投影头各 2（weight+bias）：`proj_in`、`proj_out`、`prompt_proj`、`lyric_proj`、`src_proj`、`target_proj`；`flow_head` 2；`final_norm`；`model.t_embed` 4。
  - CFG 相关：`prompt_null_emb`、`lyrics_null_emb` 各 1（空提示嵌入）；`silence_latents` 1；`vocal_ref_encoder` 1（翻唱参考声线通道，P3 后评估）。
- 接口要点（P2）：文本走双编码器（prompt/lyrics 分离），音乐 token 经 512→2048 投影注入，timestep 经 time_embed + t_embed MLP；src/target 双投影为 flow matching 条件结构。

## 3. 音频解码器 `decoder/` ✅ 已探查

- `config.json`：width=128、latent_channels=128、fft_size=4096、hop_size=480、samples_per_latent=1920（48kHz/25fps ✓）、chunk_frames=128、chunk_overlap=32。
- `weights.safetensors`：**76 张量，全部 F32**。含 Snake 激活参数（alpha/inverse_beta，通道维随层宽变化，如 128/8192/8），结构为 bottleneck_block（conv1 [8192,128]、conv2 [8192,8192]、shortcut）+ decoder_stream 多级卷积流。
- 实现要点：纯卷积+Snake+ISTFT，无 FFT 现成实现可借（mmh3 仓无 STFT），P2 先 CPU 后 Metal。

## 4. 草稿模型 `drafter/` ✅ 已探查（DSpark）

- `config.json`：`Qwen3DSparkModel`，5 层**全注意力**（hidden 2048、8 heads/2 KV、head_dim 256、intermediate 6144）、tie=false、vocab 280845、block_size=8、confidence head + Markov head（rank 256）。
- **隐状态 taps**（logical 层号）：depth1=[1,6,15,18,21]，depth2=[1,6,23,26,29]，depth3=[1,6,31,34,37]。
- `model.safetensors`：**64 张量，BF16**。关键项：`embed_tokens` [280845,2048]、`fc` [2048,10240]（5 taps×2048 融合 ✓）、`lm_head` [280845,2048]（未 tie）、`markov_head.markov_w1/w2` [280845,256]、`confidence_head.proj` [1,2304]（2048+256）、`hidden_norm` [2048]、每层标准 Qwen3 dense 结构（q/k/v/o + q_norm/k_norm + gate/up/down）。
- 与 mmh3-moe 的 MTP 草稿差异：DSpark 读**多层隐状态**且带置信度/Markov 头；验证框架（精确接受+回滚）可复用，draft 前向需新建。

## 5. 加载兼容性结论

- mmh3-core `SafeTensors::open` 以 mmap 读取，BF16/F32 均支持，探头测试已对真实文件通过（loop/decoder/drafter）。
- ACE 采用 HF safetensors 标准格式，无专有容器；后续只需新增按名映射与（P4）INT8 ConvRot 离线转换，不需要格式改造。
