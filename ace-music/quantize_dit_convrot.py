"""RTN ConvRot INT8 converter for the ACE DiT weights.

Quantizes the large linear projections of `models/dit/weights.safetensors`
(BF16) into rotated INT8 + per-output scales + comfy_quant metadata,
writing `models/dit/weights_int8.safetensors`. All other tensors are
copied unchanged. Rotation: orthonormal radix-4 regular Hadamard over
256-column groups (same matrix as tools/models/checkpoint.py hadamard()
and mmh3-metal's runtime rotate kernel).
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "models" / "dit" / "weights.safetensors"
DST = ROOT / "models" / "dit" / "weights_int8.safetensors"

META = json.dumps(
    {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}
).encode()


def hadamard256() -> torch.Tensor:
    kernel = torch.tensor(
        [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=torch.float64
    )
    m = kernel / 2
    for _ in range(3):
        m = torch.kron(m, kernel / 2)
    return m.float()


H = hadamard256()


def quantize(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """[out, in] FP32 -> (int8 rotated [out, in], scale [out])."""
    if weight.ndim > 2:  # e.g. proj_in stored [out, in, 1]
        weight = weight.reshape(weight.shape[0], -1)
    out, inn = weight.shape
    assert inn % 256 == 0, weight.shape
    w = weight.float().reshape(out, inn // 256, 256)
    rot = torch.matmul(w, H.t())
    scale = rot.abs().amax(dim=(1, 2)) / 127.0
    scale = scale.clamp(min=1e-30)
    q = torch.clamp(torch.round(rot / scale.view(-1, 1, 1)), -127, 127)
    return q.reshape(out, inn).to(torch.int8), scale.float()


PATTERNS = (
    ".linear_attn.in_proj_qkv.weight",
    ".linear_attn.in_proj_z.weight",
    ".linear_attn.out_proj.weight",
    ".self_attn.q_proj.weight",
    ".self_attn.k_proj.weight",
    ".self_attn.v_proj.weight",
    ".self_attn.o_proj.weight",
    ".mlp.gate_proj.weight",
    ".mlp.up_proj.weight",
    ".mlp.down_proj.weight",
)
EXACT = {
    # target/src projections have in=128, which ConvRot (%256) rejects;
    # they stay FP32 (1 MB each).
    "model.proj_in.weight",
    "model.prompt_proj.weight",
    "model.lyric_proj.weight",
    "model.flow_head.weight",
}


def main():
    state = load_file(str(SRC))
    out_state = {}
    quantized = 0
    params = 0
    for name, tensor in state.items():
        # proj_out is stored [in][out] in the bundle; the runtime uses
        # its transpose as the linear weight, so quantize the transpose.
        if name == "model.proj_out.weight":
            eff = tensor.float().reshape(tensor.shape[0], -1).t().contiguous()
            q, scale = quantize(eff)
            layer = name[: -len(".weight")]
            out_state[name] = q
            out_state[f"{layer}.weight_scale"] = scale
            out_state[f"{layer}.comfy_quant"] = torch.frombuffer(
                bytearray(META), dtype=torch.uint8
            ).clone()
            quantized += 1
            params += eff.numel()
            continue
        if name in EXACT or name.endswith(PATTERNS):
            q, scale = quantize(tensor.float())
            layer = name[: -len(".weight")]
            out_state[name] = q
            out_state[f"{layer}.weight_scale"] = scale
            out_state[f"{layer}.comfy_quant"] = torch.frombuffer(
                bytearray(META), dtype=torch.uint8
            ).clone()
            quantized += 1
            params += tensor.numel()
        else:
            out_state[name] = tensor
    save_file(out_state, str(DST), metadata={"format": "pt"})
    src_mb = SRC.stat().st_size / 1e6
    dst_mb = DST.stat().st_size / 1e6
    print(f"quantized {quantized} tensors ({params/1e9:.2f}B params): "
          f"{src_mb:.0f}MB -> {dst_mb:.0f}MB  ({DST})")


if __name__ == "__main__":
    main()
