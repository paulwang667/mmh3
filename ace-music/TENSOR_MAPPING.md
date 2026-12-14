# ACE Music v1 Flash 张量映射（P0 探查结果）

> 探查时间：2026-12-14（随权重下载分批完成，后续补 LM/DiT 主权重两节）
> 方法：mmh3-core `SafeTensors`（mmap）读头 + config JSON；已实现于 `crates/mmh3-ace/{config,probe}.rs`，测试在 `tests/probe.rs`（文件缺失时跳过，存在时精确断言张量数）。

## 1. 语言模型 `lm/`（BF16，源 Qwen3.5-2B-Base）

- 架构 `Qwen3_5ForConditionalGeneration`，text 部分：hidden 2048、24 层、vocab **280845**、tie_word_embeddings=true、intermediate 6144。
- 层类型周期：3×`linear_attention` + 1×`full_attention`（full_attention_interval=4），共 18 线性 + 6 全注意力。
- 线性层：linear_conv_kernel_dim=4，num_key/value_heads=16，key/value head_dim=128，mamba_ssm_dtype=float32（门控线性注意力状态为 FP32）。
- 全注意力：8 heads / 2 KV heads，head_dim=256，partial_rotary_factor=0.25，rope_theta=1e7，attn_output_gate=true。
- **音乐 token**：BPE 词表 248044（max id 248043）；added tokens 共 32801 个，id 248044..280844；其中 `<|0|>`..`<|32767|>` 占 **248077..280844**（32768 个），与 drafter 的 mask_token_id=248077 一致。
- `model.safetensors` ⏳ 下载中（xet 签名过期后改经典 HTTP 续传）；到齐后补：语言层键名（linear/full 两类参数）、embedding 行数核对是否为 280845、是否含 vision tower 权重（config 有 vision_config，音乐用途预计未用）。

### Loop 权重 `lm/loop/`

- `config.json`：layout=[8,8,8]（prelude/recurrent/coda 各 8 物理层），默认 depth=2，injection=`orthoinj`，ortho_eps=1e-6。
- `weights.safetensors`（BF16，3 张量）：`projection.weight` [2048,2048]、`dt_bias` [2048]、`log_a` [2048]。
- 待确认：orthoinj 的精确数学（正交注入形式）——P1 需对照官方实现/looped 论文逐式复刻，并以同种子 logits 对拍。

## 2. DiT `dit/` ⏳ 权重下载中

- `config.json`：patch_size=1；tower hidden 2048、24 层、intermediate 6144、8 heads/2 KV、head_dim 256、线性注意力同 LM 参数（16×128、conv 4）——即与 LM 同构的 hybrid tower。
- text_tower：独立 Qwen3.5 文本塔，hidden 1024、vocab 248320、24 层 hybrid（自带 layer_types）。
- sampler：num_steps=**50**、cfg_scale=1.0、guidance_mode=`apg`（momentum -0.75、eta 0、norm_threshold 2.5）、shift=1.0、cfg_interval 全程。
- 待权重头确认：tower 是否内嵌 text_tower 权重、条件注入接口（时间步/文本 token 如何进入 tower）、gated delta 层键名。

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
