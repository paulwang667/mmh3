# P2 规格：ACE DiT 数学（双编码器 + 双向 tower + refiner + AB3）

> 依据官方参考实现逐式核对（2026-12-14）：`backend/pytorch/dit_tower.py`、`dit_model.py`、`dit.py`、`dit_sampling.py`、`dit_noise.py`、`lm/conditions.py`、`options.py`。权重探查见 TENSOR_MAPPING.md §2。

## 1. 文本编码器（×2，因果）

- prompt / lyric 各一座 **因果** Qwen3.5 tower（hidden 1024、24 层、vocab 248320、intermediate 3584），embedding 表 [248320,1024] 常驻 host。
- 输入文本（`format_condition`）：prompt = `# Instruction Generate audio semantic tokens based on the given conditions: # Caption {caption} # Metas {bpm/timesignature/keyscale/duration}`（CAPTION_PROMPT，末尾 `<|endoftext|>`）；lyric = `# Languages {lang} # Lyric {lyrics}<|endoftext|>`。token 截断上限 prompt 512 / lyric 2048。
- 编码 = embed → 因果 tower（linear 层 GDN 递推、全注意力因果掩码，RMSNorm γ 约定同 LM）→ 末层 norm。

## 2. FlowText2Music.forward（单步条件前向）

输入：`value`（当前状态 latent [L,128]）、`source`（silence latent [L,128]）、`chunk_mask` [L]（1=真实帧）、`music_tokens`（raw code 0..32767）、`time` 标量 t、`prompt`/`lyric` 编码输出 [·,1024]。

```
target_emb = target_proj(value)                       # [L,2048]
src_emb    = src_proj(source)
mask_emb   = mask_embed[chunk_mask]                   # 表 [2,2048]
time_marks = pos%5==0 ? time_embed[min(pos/5+1, rows-1)] : time_embed[0]
audio4     = concat([target, src, mask, time_marks], -1)   # [L,8192]
audio_h    = proj_in(audio4) + ace_music_token_proj(ace_music_token_embed[codes])  # 表 [32768,512]
prompt_h = prompt_proj(prompt); lyric_h = lyric_proj(lyric)
vocal    = vocal_ref_encoder.null_token               # [1,1,2048] 学习型空参考
time_h   = t_embed(t): sinusoid(freq_dim=256, max_period=10000) -> Linear+SiLU+Linear -> [1,1,2048]
packed   = [prompt_h, lyric_h, vocal, time_h, audio_h]        # audio_start = Lp+Ll+2
hidden   = tower(packed, positions=arange(len), bidirectional=True, reverse=flip(pos_ids))
audio    = extract(packed)[audio_start:]
return flow_head(proj_out_transposed(audio))          # [L,128] velocity
```

- 位置：单样本 rel_pos 即全局 arange（rope 用同一序列位置）。
- `reverse`（双向 GDN 反转置换）= 位置翻转置换本身（单样本时 packed 位置即 arange）。

## 3. Tower（双向）与 Refiner（layers 18–23）

- full-attention 层：`is_causal=False`（全可见，SDPA）；linear(GDN) 层：**奇数索引层在反转序列上扫描**（逆置换包裹整层，residual/norm/MLP 逐位置等价）。偶数层正向扫描。
- Refiner 层（18..23，额外缓冲 `refiner_key/value` [16,2048]、`refiner_scale` 标量；权重头计数 336=318+18 ✓）：
  ```
  normalized = input_layernorm(hidden)
  mixed, query = mixer(normalized)   # query = 后处理查询:
      attn 层: q_part 经 q_norm+RoPE 后的 q
      GDN 层: conv 后（SiLU 前？实现取 conv 输出经 silu 的 q 通道段）q_pre["post-convolution query"]
  keys/values = refiner_key/value.view[E](heads,16,head_dim)  # 每头 16 行学习型键值
  update = SDPA(query[audio_start:], keys, values)             # scale=1/sqrt(head_dim)
  mixed[audio_start:] += refiner_scale * update
  return (hidden + mixed) + mlp(post_ln(hidden + mixed))
  ```
  注：`_gdn_with_query` 中 q 通道取 `in_proj_qkv.weight[:width]` 的投影经 conv（含 SiLU 激活分支）——未归一化、未 RoPE。attn 层 q 取 q_norm+RoPE 后。两种 query 语义不同，逐分支复刻。
- 末尾统一 final norm（Tower.norm）。

## 4. 采样（dit_sampling，状态对 (x0, eps)）

- 模型输入 `state = (1-t)·x0 + t·eps`，`predict` 返回 velocity；`x0 = state − t·vel`、`eps = state + (1−t)·vel`。
- `euler_times(steps, shift)`：`u=linspace(1,0,steps+1)`，`t = shift·u/(1+(shift−1)·u)`；checkpoint shift=1.0 ⇒ t 即线性网格。
- AB3（默认）：grid=`euler_times(steps−1, shift)`（steps=16 次前向 = 15 区间 + 1 中点启动）；变步长 AB 权重由 2 点 Gauss-Legendre 对 Lagrange 基积分给出（等距时 1；3/2,−1/2；23/12,−16/12,5/12）。
- Euler 可选（euler16/euler50 以 steps 次前向直跑）。

## 5. Worker（generate）要点

- **guidance scale 固定 1.0**：`prompt_null_emb/lyrics_null_emb` 被 pop 后丢弃，不做 CFG（APG 配置项在 scale=1 时不生效）。
- `source` = `silence_latents` 平铺截断到 padded 长度；odd 长度全曲模式重复最后一帧 music code/ssource 补齐。
- 续写锁定：locked 前缀行在每步被重置为 `(1−t)·reference + t·noise`（状态混合），尾部 padding 行 value=source；redo=0 时结果 locked 行 = reference 本身。
- 噪声：`seeded_noise` = Threefry2x32-20（MLX split-counter 布局）→ uniform∈(−1,1) → `erfinv(u)·√2`，与 MLX 后端逐值一致（跨后端可复现）。

## 6. 与 LM 侧的差异清单（实现时注意）

- tower 为**全序列**前向（非逐 token 解码）：GDN 用递推逐位置扫描等价 chunk 版即可；full-attention 双向全掩码一次算完。
- RMSNormGated 的门控在 DiT tower 的 GDN 层同样为 SiLU（同一 HF 类）；q/k norm 为 (1+γ) 约定（同 LM 已验证）。
- 编码器 attention 因果、tower attention 双向——同一代码、掩码参数不同。
