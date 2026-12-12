#!/usr/bin/env python3
"""Tiny Qwen4-35B-A3B fixture: synthetic GGUF + independent numpy reference logits.

Dims are deliberately small (hidden=32, 2 layers: SSM + full attention, 4 experts)
so every code path of the Rust reference decoder is exercised end to end.
The numpy forward below follows HuggingFace modeling_qwen4_exp.py formulas with
the GGUF tensor contract (dims reversed, data output-major) as written by
llama.cpp's converter. Run: PYTHONPATH=/tmp/pylibs python3 gen_tiny_qwen4.py
Outputs into models/moe/: tiny-qwen4.gguf, tiny-qwen4-logits.bin (f32),
tiny-qwen4-layers.bin (f32 per-layer residual snapshots), tiny-qwen4-meta.txt.
"""
import struct
import numpy as np
from pathlib import Path

rng = np.random.default_rng(1234)

# ---- tiny config -------------------------------------------------------------
VOCAB, HIDDEN, LAYERS = 261, 32, 2
HC, LR = 2, 8
HEADS, KV_HEADS, HEAD_DIM, ROPE_DIM = 4, 2, 16, 4
THETA, EPS = 10000.0, 1e-6
SSM_K_HEADS, SSM_HEAD_K, SSM_HEAD_V = 2, 4, 4
SSM_V_HEADS = SSM_K_HEADS * 2
SSM_RANK, SSM_KERNEL = 4, 4
KEY_DIM = SSM_K_HEADS * SSM_HEAD_K          # 8
VALUE_DIM = SSM_V_HEADS * SSM_HEAD_V        # 16
CONV_CH = 2 * KEY_DIM + VALUE_DIM           # 32
EXPERTS, TOPK, EINTER, SINTER = 4, 2, 16, 16
IDX_HEADS, IDX_DIM, IDX_TOPK, RATIO = 2, 8, 4, 4
TOKENS = [3, 17, 0, 42, 9, 25]

def _byte_chars():
    chars = []
    nxt = 256
    for b in range(256):
        if (33 <= b <= 126) or (161 <= b <= 172) or (174 <= b <= 255):
            chars.append(chr(b))
        else:
            chars.append(chr(nxt))
            nxt += 1
    return chars

TOKENS_LIST = _byte_chars() + ['<|im_start|>', '<|im_end|>', '<|endoftext|>', 'ab', 'abc']
assert len(TOKENS_LIST) == VOCAB

def w(*shape, scale=0.12):
    return (rng.standard_normal(shape) * scale).astype(np.float32)

def gamma(n):
    return (1.0 + rng.standard_normal(n) * 0.1).astype(np.float32)

# ---- weights (HF shapes; written with reversed GGUF dims) --------------------
W = {}
W['token_embd'] = w(VOCAB, HIDDEN)
W['output'] = w(VOCAB, HIDDEN)
W['output_hc_norm'] = gamma(HC * HIDDEN)
W['output_hc_down'] = w(LR, HC * HIDDEN)
W['output_hc_up'] = w(HC * HIDDEN, LR)

for il in range(LAYERS):
    p = f'blk.{il}'
    for kind in ('attn', 'ffn'):
        W[f'{p}.hc_{kind}_norm'] = gamma(HC * HIDDEN)
        W[f'{p}.hc_{kind}_up'] = w(HC * HIDDEN, LR)
        W[f'{p}.hc_{kind}_down_inject'] = w(LR + HC, HC * HIDDEN)
    W[f'{p}.ffn_gate_inp'] = w(EXPERTS, HIDDEN, scale=0.08)
    W[f'{p}.ffn_gate_inp_shexp'] = (rng.standard_normal(HIDDEN) * 0.1).astype(np.float32)
    W[f'{p}.ffn_gate_shexp'] = w(SINTER, HIDDEN)
    W[f'{p}.ffn_up_shexp'] = w(SINTER, HIDDEN)
    W[f'{p}.ffn_down_shexp'] = w(HIDDEN, SINTER)
    W[f'{p}.ffn_gate_exps'] = w(EXPERTS, EINTER, HIDDEN)
    W[f'{p}.ffn_up_exps'] = w(EXPERTS, EINTER, HIDDEN)
    W[f'{p}.ffn_down_exps'] = w(EXPERTS, HIDDEN, EINTER)
    if il == 0:  # SSM
        W[f'{p}.attn_qkv_gate'] = w(CONV_CH + VALUE_DIM, HIDDEN)
        W[f'{p}.ssm_beta_alpha'] = w(2 * SSM_RANK, HIDDEN)
        W[f'{p}.ssm_a'] = np.log(rng.uniform(0.5, 2.0, SSM_V_HEADS)).astype(np.float32)
        W[f'{p}.ssm_dt.bias'] = (rng.uniform(-0.5, 0.5, SSM_V_HEADS)).astype(np.float32)
        W[f'{p}.ssm_conv1d'] = w(CONV_CH, SSM_KERNEL)
        W[f'{p}.ssm_norm'] = (1.0 + rng.standard_normal(SSM_HEAD_V) * 0.1).astype(np.float32)
        W[f'{p}.ssm_out'] = w(HIDDEN, VALUE_DIM)
    else:  # full attention + QSA indexer
        W[f'{p}.attn_q'] = w(HEADS * 2 * HEAD_DIM, HIDDEN)
        W[f'{p}.attn_k'] = w(KV_HEADS * HEAD_DIM, HIDDEN)
        W[f'{p}.attn_v'] = w(KV_HEADS * HEAD_DIM, HIDDEN)
        W[f'{p}.attn_output'] = w(HIDDEN, HEADS * HEAD_DIM)
        W[f'{p}.attn_q_norm'] = gamma(HEAD_DIM)
        W[f'{p}.attn_k_norm'] = gamma(HEAD_DIM)
        W[f'{p}.indexer.q_proj'] = w(IDX_HEADS * IDX_DIM, HIDDEN)
        W[f'{p}.indexer.k_proj'] = w(IDX_DIM, HIDDEN)
        W[f'{p}.indexer.q_norm'] = gamma(IDX_DIM)
        W[f'{p}.indexer.k_norm'] = gamma(IDX_DIM)

# ---- GGUF writer --------------------------------------------------------------
def pack_str(s):
    b = s.encode()
    return struct.pack('<Q', len(b)) + b

class Out:
    def __init__(self):
        self.tensors = []  # (name, gguf_dims, data_bytes_hf_corder)

    def add(self, name, hf_array):
        arr = np.ascontiguousarray(hf_array, dtype=np.float32)
        self.tensors.append((name, list(reversed(arr.shape)), arr.tobytes()))

    def add_vec(self, name, hf_array):  # 1D: dims as-is
        arr = np.ascontiguousarray(hf_array, dtype=np.float32)
        self.tensors.append((name, list(arr.shape), arr.tobytes()))

def kv_u32(k, v): return pack_str(k) + struct.pack('<II', 4, v)
def kv_i32(k, v): return pack_str(k) + struct.pack('<Ii', 5, v)
def kv_f32(k, v): return pack_str(k) + struct.pack('<If', 6, v)
def kv_str(k, v): return pack_str(k) + struct.pack('<I', 8) + pack_str(v)
def kv_bool_arr(k, vals):
    return pack_str(k) + struct.pack('<IIQ', 9, 7, len(vals)) + bytes(1 if v else 0 for v in vals)
def kv_i32_arr(k, vals):
    return pack_str(k) + struct.pack('<IIQ', 9, 5, len(vals)) + b''.join(struct.pack('<i', v) for v in vals)
def kv_u32_arr(k, vals):
    return pack_str(k) + struct.pack('<IIQ', 9, 4, len(vals)) + b''.join(struct.pack('<I', v) for v in vals)
def kv_str_arr(k, vals):
    out = pack_str(k) + struct.pack('<IIQ', 9, 8, len(vals))
    for v in vals:
        out += pack_str(v)
    return out

def kv_u64_arr(k, vals):
    return pack_str(k) + struct.pack('<IIQ', 9, 10, len(vals)) + b''.join(struct.pack('<Q', v) for v in vals)

out = Out()
out.add('token_embd.weight', W['token_embd'])
out.add('output.weight', W['output'])
out.add_vec('output_hc_norm.weight', W['output_hc_norm'])
out.add('output_hc_down.weight', W['output_hc_down'])
out.add('output_hc_up.weight', W['output_hc_up'])
for il in range(LAYERS):
    p = f'blk.{il}'
    for kind in ('attn', 'ffn'):
        out.add_vec(f'{p}.hc_{kind}_norm.weight', W[f'{p}.hc_{kind}_norm'])
        out.add(f'{p}.hc_{kind}_up.weight', W[f'{p}.hc_{kind}_up'])
        out.add(f'{p}.hc_{kind}_down_inject.weight', W[f'{p}.hc_{kind}_down_inject'])
    out.add(f'{p}.ffn_gate_inp.weight', W[f'{p}.ffn_gate_inp'])
    out.add_vec(f'{p}.ffn_gate_inp_shexp.weight', W[f'{p}.ffn_gate_inp_shexp'])
    out.add(f'{p}.ffn_gate_shexp.weight', W[f'{p}.ffn_gate_shexp'])
    out.add(f'{p}.ffn_up_shexp.weight', W[f'{p}.ffn_up_shexp'])
    out.add(f'{p}.ffn_down_shexp.weight', W[f'{p}.ffn_down_shexp'])
    out.add(f'{p}.ffn_gate_exps.weight', W[f'{p}.ffn_gate_exps'])
    out.add(f'{p}.ffn_up_exps.weight', W[f'{p}.ffn_up_exps'])
    out.add(f'{p}.ffn_down_exps.weight', W[f'{p}.ffn_down_exps'])
    if il == 0:
        out.add(f'{p}.attn_qkv_gate.weight', W[f'{p}.attn_qkv_gate'])
        out.add(f'{p}.ssm_beta_alpha.weight', W[f'{p}.ssm_beta_alpha'])
        out.add_vec(f'{p}.ssm_a', W[f'{p}.ssm_a'])
        out.add_vec(f'{p}.ssm_dt.bias', W[f'{p}.ssm_dt.bias'])
        out.add(f'{p}.ssm_conv1d.weight', W[f'{p}.ssm_conv1d'])
        out.add_vec(f'{p}.ssm_norm.weight', W[f'{p}.ssm_norm'])
        out.add(f'{p}.ssm_out.weight', W[f'{p}.ssm_out'])
    else:
        out.add(f'{p}.attn_q.weight', W[f'{p}.attn_q'])
        out.add(f'{p}.attn_k.weight', W[f'{p}.attn_k'])
        out.add(f'{p}.attn_v.weight', W[f'{p}.attn_v'])
        out.add(f'{p}.attn_output.weight', W[f'{p}.attn_output'])
        out.add_vec(f'{p}.attn_q_norm.weight', W[f'{p}.attn_q_norm'])
        out.add_vec(f'{p}.attn_k_norm.weight', W[f'{p}.attn_k_norm'])
        out.add(f'{p}.indexer.q_proj.weight', W[f'{p}.indexer.q_proj'])
        out.add(f'{p}.indexer.k_proj.weight', W[f'{p}.indexer.k_proj'])
        out.add_vec(f'{p}.indexer.q_norm.weight', W[f'{p}.indexer.q_norm'])
        out.add_vec(f'{p}.indexer.k_norm.weight', W[f'{p}.indexer.k_norm'])

kvs = [
    kv_str('general.architecture', 'qwen4exp'),
    kv_u32('qwen4exp.block_count', LAYERS),
    kv_u32('qwen4exp.context_length', 1024),
    kv_u32('qwen4exp.embedding_length', HIDDEN),
    kv_u32('qwen4exp.vocab_size', VOCAB),
    kv_u32('qwen4exp.attention.head_count', HEADS),
    kv_u32('qwen4exp.attention.head_count_kv', KV_HEADS),
    kv_u32('qwen4exp.attention.key_length', HEAD_DIM),
    kv_u32('qwen4exp.attention.value_length', HEAD_DIM),
    kv_u32('qwen4exp.rope.dimension_count', ROPE_DIM),
    kv_f32('qwen4exp.rope.freq_base', THETA),
    kv_f32('qwen4exp.attention.layer_norm_rms_epsilon', EPS),
    kv_u32_arr('qwen4exp.rope.dimension_sections', [1, 1, 0, 0]),
    kv_u32('qwen4exp.expert_count', EXPERTS),
    kv_u32('qwen4exp.expert_used_count', TOPK),
    kv_u32('qwen4exp.expert_feed_forward_length', EINTER),
    kv_u32('qwen4exp.expert_shared_feed_forward_length', SINTER),
    kv_bool_arr('qwen4exp.attention.recurrent_layers', [True, False]),
    kv_i32_arr('qwen4exp.attention.compress_ratios', [0, RATIO]),
    kv_u32('qwen4exp.full_attention_interval', 2),
    kv_u32('qwen4exp.hyper_connection.count', HC),
    kv_u32('qwen4exp.hyper_connection.low_rank', LR),
    kv_u32('qwen4exp.attention.indexer.head_count', IDX_HEADS),
    kv_u32('qwen4exp.attention.indexer.key_length', IDX_DIM),
    kv_u32('qwen4exp.attention.indexer.top_k', IDX_TOPK),
    kv_u32('qwen4exp.ssm.conv_kernel', SSM_KERNEL),
    kv_u32('qwen4exp.ssm.state_size', SSM_HEAD_K),
    kv_u32('qwen4exp.ssm.group_count', SSM_K_HEADS),
    kv_u32('qwen4exp.ssm.time_step_rank', SSM_RANK),
    kv_u32('qwen4exp.ssm.inner_size', VALUE_DIM),
    kv_u32_arr('qwen4exp.ple.layers', []),
    kv_u32('qwen4exp.ple.ngram_size', 3),
    kv_u32('qwen4exp.ple.heads_per_ngram', 8),
    kv_u32('qwen4exp.ple.conv_kernel', 4),
    kv_u32('qwen4exp.ple.eos_token_id', 49),
    kv_u32('qwen4exp.embedding_length_per_layer_input', 128),
    kv_u64_arr('qwen4exp.ple.layer_multipliers', [1, 3, 5]),
    kv_u64_arr('qwen4exp.ple.head_offsets', [100 * i for i in range(16)]),
    kv_u64_arr('qwen4exp.ple.head_vocab_sizes', [100] * 16),
    kv_str_arr('tokenizer.ggml.tokens', TOKENS_LIST),
    kv_str_arr('tokenizer.ggml.merges', ['a b', 'ab c']),
]
kv = b''.join(kvs)

header = b'GGUF' + struct.pack('<IQQ', 3, len(out.tensors), len(kvs))
header += kv
offset = 0
for name, dims, data in out.tensors:
    header += pack_str(name)
    header += struct.pack('<I', len(dims))
    for d in dims:
        header += struct.pack('<Q', d)
    header += struct.pack('<IQ', 0, offset)  # F32, offset
    offset += len(data)
while len(header) % 32:
    header += b'\x00'

dest = Path(__file__).resolve().parents[4] / 'models' / 'moe'
dest.mkdir(parents=True, exist_ok=True)
with open(dest / 'tiny-qwen4.gguf', 'wb') as f:
    f.write(header)
    for _name, _dims, data in out.tensors:
        f.write(data)

# ---- numpy reference forward (float64) ---------------------------------------
def rms(x, gamma, group=None):
    x = np.asarray(x, dtype=np.float64)
    if group is not None:
        xs = x.reshape(*x.shape[:-1], -1, group)
        n = xs * np.power(np.mean(xs * xs, axis=-1, keepdims=True) + EPS, -0.5)
        return n.reshape(x.shape) * gamma
    return x * np.power(np.mean(x * x, axis=-1, keepdims=True) + EPS, -0.5) * gamma

def silu(x): return x / (1.0 + np.exp(-x))
def sigmoid(x): return 1.0 / (1.0 + np.exp(-x))

def rope(x, pos):
    # x [..., dim]; rotate first ROPE_DIM dims, rotate_half pairing.
    y = x.copy()
    half = ROPE_DIM // 2
    for t in range(x.shape[0]):
        for i in range(half):
            ang = pos[t] * THETA ** (-2.0 * i / ROPE_DIM)
            c, s = np.cos(ang), np.sin(ang)
            a = y[t, ..., i].copy(); b = y[t, ..., i + half].copy()
            y[t, ..., i] = a * c - b * s
            y[t, ..., i + half] = a * s + b * c
    return y

def hc_mix(x, il, kind, with_inject=True):
    normed = rms(x, W[f'blk.{il}.hc_{kind}_norm'], group=HIDDEN)
    low = silu((normed @ W[f'blk.{il}.hc_{kind}_down_inject'][:LR].T) / HC)
    gate = sigmoid(low @ W[f'blk.{il}.hc_{kind}_up'].T)
    Tn = x.shape[0]
    mixed = (gate.reshape(Tn, HC, HIDDEN) * normed.reshape(Tn, HC, HIDDEN)).mean(axis=1)
    inj = None
    if with_inject:
        inj = 2.0 * sigmoid((normed @ W[f'blk.{il}.hc_{kind}_down_inject'][LR:].T) / HC)
    return mixed, inj

def hc_combine(res, out, inj):
    Tn = res.shape[0]
    return res.reshape(Tn, HC, HIDDEN) + out[:, None, :] * inj[:, :, None]

def ssm_forward(x, il):
    p = f'blk.{il}'
    qkvz = x @ W[f'{p}.attn_qkv_gate'].T
    qkv, z = qkvz[:, :CONV_CH], qkvz[:, CONV_CH:]
    Tn = x.shape[0]
    conv = np.zeros_like(qkv)
    cw = W[f'{p}.ssm_conv1d']  # [channels, kernel]
    for t in range(Tn):
        acc = np.zeros(CONV_CH)
        for k in range(SSM_KERNEL):
            src = t - (SSM_KERNEL - 1 - k)
            if src >= 0:
                acc += cw[:, k] * qkv[src]
        conv[t] = silu(acc)
    q = conv[:, :KEY_DIM].reshape(Tn, SSM_K_HEADS, SSM_HEAD_K)
    k = conv[:, KEY_DIM:2 * KEY_DIM].reshape(Tn, SSM_K_HEADS, SSM_HEAD_K)
    v = conv[:, 2 * KEY_DIM:].reshape(Tn, SSM_V_HEADS, SSM_HEAD_V)
    beta = sigmoid(x @ W[f'{p}.ssm_beta_alpha'][:SSM_RANK].T)
    a = x @ W[f'{p}.ssm_beta_alpha'][SSM_RANK:].T
    sp = np.where(a + W[f'{p}.ssm_dt.bias'] > 20, a + W[f'{p}.ssm_dt.bias'],
                  np.log1p(np.exp(a + W[f'{p}.ssm_dt.bias'])))
    g = -np.exp(W[f'{p}.ssm_a']) * sp
    state = np.zeros((SSM_V_HEADS, SSM_HEAD_K, SSM_HEAD_V))
    out = np.zeros((Tn, SSM_V_HEADS, SSM_HEAD_V))
    for t in range(Tn):
        for ph in range(SSM_V_HEADS):
            kh = ph % SSM_K_HEADS
            qh = q[t, kh]; kk = k[t, kh]
            qh = qh / np.sqrt(np.sum(qh * qh) + 1e-6) / np.sqrt(SSM_HEAD_K)
            kk = kk / np.sqrt(np.sum(kk * kk) + 1e-6)
            state[ph] *= np.exp(g[t, ph])
            delta = (v[t, ph] - kk @ state[ph]) * beta[t, ph]
            state[ph] += np.outer(kk, delta)
            out[t, ph] = qh @ state[ph]
    normed = out * np.power(np.mean(out * out, axis=-1, keepdims=True) + EPS, -0.5) * W[f'{p}.ssm_norm']
    gated = normed * sigmoid(z.reshape(Tn, SSM_V_HEADS, SSM_HEAD_V))
    return gated.reshape(Tn, VALUE_DIM) @ W[f'{p}.ssm_out'].T

def attn_forward(x, il):
    p = f'blk.{il}'
    Tn = x.shape[0]
    y = (x @ W[f'{p}.attn_q'].T).reshape(Tn, HEADS, 2 * HEAD_DIM)
    q, gate = y[..., :HEAD_DIM], y[..., HEAD_DIM:]
    q = rms(q.reshape(Tn * HEADS, HEAD_DIM), W[f'{p}.attn_q_norm']).reshape(Tn, HEADS, HEAD_DIM)
    k = rms((x @ W[f'{p}.attn_k'].T).reshape(Tn, KV_HEADS, HEAD_DIM).reshape(Tn * KV_HEADS, HEAD_DIM),
            W[f'{p}.attn_k_norm']).reshape(Tn, KV_HEADS, HEAD_DIM)
    v = (x @ W[f'{p}.attn_v'].T).reshape(Tn, KV_HEADS, HEAD_DIM)
    pos = np.arange(Tn)
    q = rope(q.reshape(Tn * HEADS, HEAD_DIM), np.repeat(pos, HEADS)).reshape(Tn, HEADS, HEAD_DIM)
    k = rope(k.reshape(Tn * KV_HEADS, HEAD_DIM), np.repeat(pos, KV_HEADS)).reshape(Tn, KV_HEADS, HEAD_DIM)
    # QSA indexer
    qi = rms((x @ W[f'{p}.indexer.q_proj'].T).reshape(Tn * IDX_HEADS, IDX_DIM),
             W[f'{p}.indexer.q_norm']).reshape(Tn, IDX_HEADS, IDX_DIM)
    # rope indexer q first ROPE_DIM dims with rotate_half pairing
    qi_r = qi.copy()
    for t in range(Tn):
        for i in range(ROPE_DIM // 2):
            ang = t * THETA ** (-2.0 * i / ROPE_DIM)
            c, s = np.cos(ang), np.sin(ang)
            a = qi_r[t, :, i].copy(); b = qi_r[t, :, i + ROPE_DIM // 2].copy()
            qi_r[t, :, i] = a * c - b * s
            qi_r[t, :, i + ROPE_DIM // 2] = a * s + b * c
    ki_raw = x @ W[f'{p}.indexer.k_proj'].T  # [T, IDX_DIM]
    budget_groups = IDX_TOPK // RATIO
    mask = np.zeros((Tn, Tn), dtype=bool)
    for t in range(Tn):
        counts = t + 1
        complete = counts // RATIO
        scores = []
        for gi in range(complete):
            pooled = rms(ki_raw[gi * RATIO:(gi + 1) * RATIO].mean(axis=0, keepdims=True),
                         W[f'{p}.indexer.k_norm'])[0]
            pr = pooled.copy()
            gpos = gi * RATIO
            for i in range(ROPE_DIM // 2):
                ang = gpos * THETA ** (-2.0 * i / ROPE_DIM)
                c, s = np.cos(ang), np.sin(ang)
                a, b = pr[i], pr[i + ROPE_DIM // 2]
                pr[i] = a * c - b * s
                pr[i + ROPE_DIM // 2] = a * s + b * c
            sc = sum(max(float(qi_r[t, h] @ pr), 0.0) for h in range(IDX_HEADS)) / np.sqrt(IDX_DIM)
            scores.append((sc, gi))
        scores.sort(key=lambda z: (-z[0], z[1]))
        for _sc, gi in scores[:budget_groups]:
            mask[t, gi * RATIO:(gi + 1) * RATIO] = True
        mask[t, complete * RATIO:counts] = True
    out = np.zeros((Tn, HEADS, HEAD_DIM))
    scale = HEAD_DIM ** -0.5
    for t in range(Tn):
        for h in range(HEADS):
            kvh = h // (HEADS // KV_HEADS)
            logits = np.array([q[t, h] @ k[p, kvh] * scale if mask[t, p] else -np.inf for p in range(Tn)])
            m = logits.max()
            ex = np.exp(logits - m); ex[~mask[t]] = 0.0
            wts = ex / ex.sum()
            out[t, h] = sum(wts[p] * v[p, kvh] for p in range(Tn))
    gated = out * sigmoid(gate)
    return gated.reshape(Tn, HEADS * HEAD_DIM) @ W[f'{p}.attn_output'].T

def moe_forward(x, il):
    p = f'blk.{il}'
    logits = x @ W[f'{p}.ffn_gate_inp'].T
    probs = np.exp(logits - logits.max(axis=-1, keepdims=True))
    probs /= probs.sum(axis=-1, keepdims=True)
    Tn = x.shape[0]
    routed = np.zeros_like(x)
    for t in range(Tn):
        order = np.argsort(-probs[t])[:TOPK]
        wts = probs[t][order] / probs[t][order].sum()
        for e, wt in zip(order, wts):
            g = silu(W[f'{p}.ffn_gate_exps'][e] @ x[t])
            act = g * (W[f'{p}.ffn_up_exps'][e] @ x[t])
            routed[t] += wt * (W[f'{p}.ffn_down_exps'][e] @ act)
    shared = (W[f'{p}.ffn_down_shexp'] @ (silu(W[f'{p}.ffn_gate_shexp'] @ x.T).T * (W[f'{p}.ffn_up_shexp'] @ x.T).T).T).T
    shared = shared * sigmoid((x @ W[f'{p}.ffn_gate_inp_shexp'])[:, None])
    return routed + shared

STAGES = []
def forward(ids):
    Tn = len(ids)
    res = np.repeat(W['token_embd'][ids][:, None, :].astype(np.float64), HC, axis=1).reshape(Tn, HC * HIDDEN)
    snaps = []
    for il in range(LAYERS):
        mixed, inj = hc_mix(res, il, 'attn')
        if il == 0:
            STAGES.append(('embed', res.copy()))
            STAGES.append(('mixed_attn', mixed.copy()))
        blk = ssm_forward(mixed, il) if il == 0 else attn_forward(mixed, il)
        if il == 0:
            STAGES.append(('attn_out', blk.copy()))
        res = hc_combine(res, blk, inj).reshape(Tn, HC * HIDDEN)
        if il == 0:
            STAGES.append(('res_attn', res.copy()))
        mixed, inj = hc_mix(res, il, 'ffn')
        if il == 0:
            STAGES.append(('mixed_ffn', mixed.copy()))
        mo = moe_forward(mixed, il)
        if il == 0:
            STAGES.append(('moe_out', mo.copy()))
        res = hc_combine(res, mo, inj).reshape(Tn, HC * HIDDEN)
        snaps.append(res.copy())
    normed = rms(res, W['output_hc_norm'], group=HIDDEN)
    low = silu((normed @ W['output_hc_down'].T) / HC)
    gate = sigmoid(low @ W['output_hc_up'].T)
    mixed = (gate.reshape(Tn, HC, HIDDEN) * normed.reshape(Tn, HC, HIDDEN)).mean(axis=1)
    return (mixed @ W['output'].T).astype(np.float32), [s.astype(np.float32) for s in snaps]

logits, snaps = forward(TOKENS)
logits.astype('<f4').tofile(dest / 'tiny-qwen4-logits.bin')
np.concatenate([s.ravel() for s in snaps]).astype('<f4').tofile(dest / 'tiny-qwen4-layers.bin')
with open(dest / 'tiny-qwen4-meta.txt', 'w') as f:
    f.write(f'tokens={Tn if False else len(TOKENS)} vocab={VOCAB} layers={LAYERS} hidden={HIDDEN} hc={HC}\n')
    f.write('ids=' + ','.join(str(i) for i in TOKENS) + '\n')
stage_meta = []
for name, arr in STAGES:
    stage_meta.append(f'stage:{name}:{arr.shape[0]}x{arr.shape[1]}')
    stage_meta.append(arr.astype('<f4').tobytes())
with open(dest / 'tiny-qwen4-stages.bin', 'wb') as f:
    for name, arr in STAGES:
        f.write(arr.astype('<f4').tobytes())
with open(dest / 'tiny-qwen4-meta.txt', 'a') as f:
    for line in stage_meta[::2]:
        f.write(line + '\n')
print('stages:', [n for n, _ in STAGES])
print('wrote fixture:', dest / 'tiny-qwen4.gguf', 'logits', logits.shape, 'finite', bool(np.isfinite(logits).all()))
