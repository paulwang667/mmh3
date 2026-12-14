"""Bisect layer-0 divergence: capture official sub-module outputs for
physical layer 0 (input_layernorm, linear_attn, mlp) and dump norms +
vectors for comparison with the Rust debug stages."""
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "ref-official"))

import torch  # noqa: E402
from acemusic.backend.pytorch.lm_transformers import load_looped_model  # noqa: E402


def main():
    token = 248044
    model, _ = load_looped_model(ROOT / "models" / "lm", device="cpu", dtype=torch.float32)
    model.eval()
    layer0 = model.model.layers[0]
    captured = {}

    def grab(name):
        def hook(_m, _args, output):
            hidden = output[0] if isinstance(output, tuple) else output
            captured[name] = hidden[0, -1].float().tolist()
        return hook

    handles = []
    for name, module in [
        ("norm_in", layer0.input_layernorm),
        ("linear_attn", layer0.linear_attn),
        ("mlp", layer0.mlp),
    ]:
        handles.append(module.register_forward_hook(grab(name)))
    with torch.inference_mode():
        model(input_ids=torch.tensor([[token]]), use_cache=False)
    for h in handles:
        h.remove()
    for name, vec in captured.items():
        norm = sum(v * v for v in vec) ** 0.5
        print(f"{name}: len={len(vec)} norm={norm:.4f} first3={[round(v,4) for v in vec[:3]]}")
    # Rust debug order: [x_normed, mixed, gated, attn_out, mlp_out]; official has x/attn/mlp.
    stages = [captured["norm_in"], captured["linear_attn"], captured["mlp"]]
    blob = [struct.pack("<I", len(stages))]
    for vec in stages:
        blob.append(struct.pack("<I", len(vec)))
        blob.append(struct.pack(f"<{len(vec)}f", *vec))
    (ROOT / "diag_official.bin").write_bytes(b"".join(blob))
    print("wrote diag_official.bin")


if __name__ == "__main__":
    main()
