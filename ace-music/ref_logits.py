"""Reference logits from the official Transformers path (CPU, F32).

Loads the checkpoint through the released `load_looped_model`, runs a
single token at position 0, and dumps top-20 + probe logits as JSON
for comparison with the mmh3 Rust CPU reference (`lm_golden`).
"""
import json
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "ref-official"))

import torch  # noqa: E402
from acemusic.backend.pytorch.lm_transformers import load_looped_model  # noqa: E402


def main():
    checkpoint = ROOT / "models" / "lm"
    out_path = ROOT / "golden_official.json"
    token = 248044
    model, _cfg = load_looped_model(checkpoint, device="cpu", dtype=torch.float32)
    model.eval()
    captured = []

    def grab(_module, _args, output):
        hidden = output[0] if isinstance(output, tuple) else output
        captured.append(hidden[0, -1].float().tolist())

    hooks = [layer.register_forward_hook(grab) for layer in model.model.layers]
    with torch.inference_mode():
        logits = model(input_ids=torch.tensor([[token]]), use_cache=False).logits[0, -1].float()
    for hook in hooks:
        hook.remove()
    # Binary dump matching lm_golden --layers-out: embed row + per-layer outputs.
    embed = model.model.embed_tokens.weight.detach().float()[token].tolist()
    stages = [embed] + captured
    blob = [struct.pack("<I", len(stages))]
    for vec in stages:
        blob.append(struct.pack("<I", len(vec)))
        blob.append(struct.pack(f"<{len(vec)}f", *vec))
    (ROOT / "golden_official.layers.bin").write_bytes(b"".join(blob))
    (ROOT / "golden_official.logits.bin").write_bytes(
        struct.pack(f"<{logits.numel()}f", *logits.tolist())
    )
    print(f"captured {len(captured)} layer outputs")
    values = logits.tolist()
    indexed = sorted(enumerate(values), key=lambda kv: -kv[1])
    mean = sum(values) / len(values)
    var = sum((v - mean) ** 2 for v in values) / len(values)
    payload = {
        "token": token,
        "argmax": indexed[0][0],
        "mean": mean,
        "std": var**0.5,
        "top20": [{"id": i, "logit": v} for i, v in indexed[:20]],
        "probes": [{"id": i, "logit": values[i]} for i in [0, 100, 248044, 248437, 280844]],
    }
    out_path.write_text(json.dumps(payload))
    print(f"wrote {out_path}; argmax={indexed[0][0]} top1={indexed[0][1]:.4f}")


if __name__ == "__main__":
    main()
