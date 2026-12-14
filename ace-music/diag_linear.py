"""Replicate HF GatedDeltaNet layer-0 step in numpy from official x,
compare intermediates with Rust debug stages and official attn_out."""
import struct

import numpy as np
import torch
from safetensors import safe_open


def load(p):
    b = open(p, "rb").read()
    off = 0
    (n,) = struct.unpack_from("<I", b, off)
    off += 4
    out = []
    for _ in range(n):
        (m,) = struct.unpack_from("<I", b, off)
        off += 4
        out.append(np.frombuffer(b, dtype="<f4", count=m, offset=off).copy())
        off += 4 * m
    return out


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


rust = load("ace-music/diag_rust.bin")
off = load("ace-music/diag_official.bin")
x = off[0].astype(np.float64)
P = "model.language_model.layers.0.linear_attn."
with safe_open("ace-music/models/lm/model.safetensors", framework="pt") as f:
    W = {k: f.get_tensor(P + k).float().double().numpy() for k in
         ["in_proj_qkv.weight", "in_proj_z.weight", "in_proj_a.weight", "in_proj_b.weight",
          "conv1d.weight", "norm.weight", "out_proj.weight", "A_log", "dt_bias"]}

qkv = W["in_proj_qkv.weight"] @ x
z = W["in_proj_z.weight"] @ x
b_vec = W["in_proj_b.weight"] @ x
a_vec = W["in_proj_a.weight"] @ x
conv_w = W["conv1d.weight"][:, 0, :]  # [6144,4]
mixed = 1.0 / (1.0 + np.exp(-(conv_w[:, 3] * qkv))) * (conv_w[:, 3] * qkv)  # silu(w3*qkv), zero history
print("mixed(py vs rust) cos:", round(cos(mixed, rust[1].astype(np.float64)), 6),
      "norms:", round(float(np.linalg.norm(mixed)), 3), round(float(np.linalg.norm(rust[1])), 3))

H, KD, VD = 16, 128, 128
q = mixed[:2048].reshape(H, KD)
k = mixed[2048:4096].reshape(H, KD)
v = mixed[4096:].reshape(H, VD)
def l2(m):
    return m / np.sqrt(np.sum(m * m, axis=-1, keepdims=True) + 1e-6)
qh, kh = l2(q), l2(k)
beta = 1.0 / (1.0 + np.exp(-b_vec))
softplus = lambda t: np.where(t > 20, t, np.log1p(np.exp(np.clip(t, -20, 20))))
g = -np.exp(W["A_log"]) * softplus(a_vec + W["dt_bias"])
scale = 1.0 / np.sqrt(KD)
gated = np.zeros((H, VD))
for h in range(H):
    S = np.outer(kh[h] * 0, v[h])  # zero state
    S = S * np.exp(g[h])
    kv = S.T @ kh[h]
    delta = (v[h] - kv) * beta[h]
    S = S + np.outer(kh[h], delta)
    o = S.T @ (qh[h] * scale)
    o_norm = o / np.sqrt(np.mean(o * o) + 1e-6) * (1.0 + W["norm.weight"])
    gated[h] = o_norm * (1.0 / (1.0 + np.exp(-z[h * VD:(h + 1) * VD])))
gated_flat = gated.reshape(-1)
print("gated(py vs rust) cos:", round(cos(gated_flat, rust[2].astype(np.float64)), 6))
outs = W["out_proj.weight"] @ gated_flat
print("attn_out(py vs rust) cos:", round(cos(outs, rust[3].astype(np.float64)), 6))
print("attn_out(py vs official) cos:", round(cos(outs, off[1].astype(np.float64)), 6),
      "norms py/off/rust:", [round(float(np.linalg.norm(t)), 3) for t in [outs, off[1], rust[3]]])
