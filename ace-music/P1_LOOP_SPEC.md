# P1 规格：循环 LM 的注入公式、状态语义与采样顺序

> 依据官方 Apache-2.0 参考实现逐式核对（2026-12-14）：`acemusic/backend/pytorch/lm_loop.py`、`lm_loop_native.py`、`loop_boundary.py`、`lm_transformers.py`。以下公式即复刻目标；我们的实现为自有 Rust 代码，仅数学语义对齐。

## 1. 逻辑布局（looped 控制器）

- 物理层 24：prelude 0..8、core 8..16、coda 16..24。
- 逻辑序列（depth=passes）：`[0..8] ++ [8..16]×depth ++ [16..24]`，depth∈{1,2,3}（默认 2；训练覆盖三档）。
- core 权重在各 visit 间**共享同一物理权重**；每个 visit 有**独立的缓存槽**（linear-attention 状态与 full-attention KV 各自一份，按 visit 隔离）。

## 2. 注入边界（仅在每个 core visit 的第一层入口执行）

记号：`s` = 进入 core 第一层时的残差流向量（hidden，width=2048）；`P` = `projection.weight` [2048,2048]；`scale = softplus(dt_bias)`（逐通道）；`decay = exp(-softplus(dt_bias) · exp(log_a))`（逐通道，∈(0,1)）；`eps = ortho_eps`（权重包 = 1e-6；无注入权重时为 None→纯加法）。

```
write = (P · s_prelude) * scale            # 只在 visit1 计算，之后每 token 复用
visit1:  core_in = inject(initial_state[pos], decay, write, eps)
visitk:  core_in = inject(prev_visit_out,   decay, write, eps)   # prev = 上一 visit 最后一层输出流
```

- `s_prelude`：prelude 最后一层（物理层 7）输出流。
- core 入口残差被重置：core 首层直接以 `core_in` 为流输入（不再与 prelude 流相加）。
- `inject(state, decay, write, eps)`：
  ```
  retained = state * decay                                   # 逐通道
  if eps is not None:
      coeff = (retained · write) / (write · write + eps)     # 标量，每 token 一个
      retained = retained - coeff * write                    # 去掉沿 write 的分量（正交化）
  return retained + write
  ```

## 3. 初始状态表

- `initial_state[pos]`：上下文 24576 × 2048 表，参考实现为 CPU `torch.Generator(seed=42).randn(context,width)/sqrt(width)`（vLLM 路径用设备生成器、transformers 路径强制 CPU 生成器以对齐二者）。
- 我们的实现：`InitialStateTable` 按位置惰性生成（行由 (seed,pos) 决定）。⚠️ 与 PyTorch CPU randn 的逐位一致性未保证（MT19937+Box-Muller 细节）——P1.3 对拍时若 logits 漂移，先隔离此变量（可改为导出官方表或复刻 PyTorch RNG），不要误判为控制器 bug。

## 4. 阶段与采样（生成循环语义）

三阶段 `plan → abc → music`，词表掩码（`first..=last` = 音乐 token 248077..280844，在所有阶段先按掩码禁/许，再统一允许 stops）：

| 阶段 | 允许集合 |
| :--- | :--- |
| plan | 全部非音乐 token（以 `` 标记结束） |
| abc | 仅 BPE 文本 id < text_limit（248044，`<\|endoftext\|>`） |
| music | 仅音乐 token + stops |

采样顺序（与参考一致）：`掩码(-inf) → 窗口重复惩罚（history 末 window 个 token 计数 c：logit<0 时 ×penalty^c，否则 ÷penalty^c）→ /temperature → softmax → top-k（稳定降序、并列取 id 小者）→ top-p（跨阈值者保留）→ multinomial(seed)`。

## 5. 与 mmh3-moe 的适配点（P1.2）

- GatedDeltaNet 层（`delta_rule_recurrent`）与 ACE `linear_attn.*` 参数同构（qkv/z/a/b 投影 + depthwise conv + RMSNormGated），直接适配形状。
- KV cache 需由"每层一份"扩展为"每 (物理层, visit) 一份"：full-attention 层在 core 内（物理层 11、15 在 core 区间 8..16 内）有两份 cache。
- 投机验证框架可复用，但 DSpark 草稿读多层隐状态（taps），接口在 P4 再对接。
