"""Isolate the loop-boundary divergence at the first core layer.

Recomputes write/decay/inject in numpy from the official prelude
output (stage 8, exact same stream on both sides), injecting once
with the official torch-CPU initial row and once with our Rust
xorshift row. Also tests whether numpy's MT19937 raw stream can
reproduce torch's CPU randn(seed=42) (polar Box-Muller variants).
"""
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


off = load("ace-music/golden_official.layers.bin")
prelude_out = off[8].astype(np.float64)  # after physical layer 7
with safe_open("ace-music/models/lm/loop/weights.safetensors", framework="pt") as f:
    proj = f.get_tensor("projection.weight").float().double().numpy()
    log_a = f.get_tensor("log_a").float().double().numpy()
    dt_bias = f.get_tensor("dt_bias").float().double().numpy()
softplus = lambda t: np.where(t > 20, t, np.log1p(np.exp(np.clip(t, -20, 20))))
scale = softplus(dt_bias)
decay = np.exp(-scale * np.exp(log_a))
write = (proj @ prelude_out) * scale
print(f"write norm={np.linalg.norm(write):.4f} decay[min/med/max]=[{decay.min():.4f}/{np.median(decay):.4f}/{decay.max():.4f}]")

# Official initial row: torch CPU generator seed 42, randn(24576,2048) row 0.
g = torch.Generator(device="cpu").manual_seed(42)
row_off = (torch.randn(2048, generator=g) / np.sqrt(2048)).double().numpy()

# Our Rust row (xorshift64* + Box-Muller, seed ^ pos*const, cos then sin).
def rust_row(width=2048, seed=42, pos=0):
    MASK = (1 << 64) - 1
    state = ((seed + pos * 0x9E3779B97F4A7C15) & MASK) | 1
    def nxt():
        nonlocal state
        state ^= state >> 12
        state = (state ^ (state << 25)) & MASK
        state ^= state >> 27
        return (state * 0x2545F4914F6CDD1D) & MASK
    def nf():
        return (nxt() >> 40) / float(1 << 24)
    out = []
    sc = 1.0 / np.sqrt(width)
    while len(out) < width:
        u1 = max(nf(), 2.2e-308 * 1e300 if False else 1e-45)
        u2 = nf()
        r = np.sqrt(-2.0 * np.log(u1))
        th = 2 * np.pi * u2
        out.append(r * np.cos(th) * sc)
        if len(out) < width:
            out.append(r * np.sin(th) * sc)
    return np.array(out)

row_rust = rust_row()
print(f"row norms: off={np.linalg.norm(row_off):.4f} rust={np.linalg.norm(row_rust):.4f} cos(rows)={cos(row_off,row_rust):.4f}")

def inject(state, decay, write, eps=1e-6):
    retained = state * decay
    coeff = float(retained @ write) / (float(write @ write) + eps)
    return retained - coeff * write + write

ci_off = inject(row_off, decay, write)
ci_rust = inject(row_rust, decay, write)
_blob = [struct.pack("<I", 2)]
for _v in [write, ci_off]:
    _blob.append(struct.pack("<I", len(_v)))
    _blob.append(struct.pack(f"<{len(_v)}f", *(_v.astype(np.float32))))
open("ace-music/boundary_official.bin", "wb").write(b"".join(_blob))
print(f"core_in norms: off={np.linalg.norm(ci_off):.4f} rust={np.linalg.norm(ci_rust):.4f}")
print(f"cos(core_in_off, core_in_rust) = {cos(ci_off, ci_rust):.6f}")

# Attempt: reproduce torch CPU randn(8, seed42) from raw MT19937.
raw = np.random.RandomState(42).randint(0, 2**32, size=64, dtype=np.uint64).astype(np.uint64)
torch_vals = torch.randn(8, generator=torch.Generator().manual_seed(42)).double().numpy()
print("torch randn(8,seed42):", np.round(torch_vals, 6))
def polar(uniforms):
    out = []
    i = 0
    while len(out) < 8:
        u1 = 2 * uniforms[i] - 1; u2 = 2 * uniforms[i + 1] - 1; i += 2
        r2 = u1 * u1 + u2 * u2
        if r2 >= 1.0 or r2 == 0.0:
            continue
        f = np.sqrt(-2 * np.log(r2) / r2)
        out += [u1 * f, u2 * f]
    return np.array(out[:8])
for name, uniforms in [
    ("raw>>8 /2^24", ((raw >> 8).astype(np.float64) / 2**24)),
    ("raw /2^32", raw.astype(np.float64) / 2**32),
]:
    cand = polar(uniforms)
    print(f"{name}: cos={cos(cand, torch_vals):.6f} first3={np.round(cand[:3],6)}")
