"""Single-step DiT parity probe on the official PyTorch path (CPU F32).

Exports a shared input binary (token ids, value/source latents, codes,
t) and a stages binary (prompt_h, lyric_h, velocity) consumed by the
Rust `dit_golden` binary for cosine comparison.
"""
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "ref-official"))

import torch  # noqa: E402
from acemusic.backend.pytorch.dit import AceMusicFlashDiT  # noqa: E402
from acemusic.lm.conditions import Condition, format_condition  # noqa: E402


def dump_stages(path, stages):
    blob = [struct.pack("<I", len(stages))]
    for vec in stages:
        flat = [float(v) for v in vec]
        blob.append(struct.pack("<I", len(flat)))
        blob.append(struct.pack(f"<{len(flat)}f", *flat))
    Path(path).write_bytes(b"".join(blob))


def main():
    request = {
        "caption": "test caption solo piano",
        "lyrics": "la la la",
        "duration_seconds": 30,
        "bpm": 120,
        "timesignature": "4/4",
        "keyscale": "C major",
        "vocal_language": "en",
    }
    dit = AceMusicFlashDiT(ROOT / "models" / "dit", "cpu")
    dit.model.float()
    for embed, tower in dit.encoders.values():
        embed.float()
        tower.float()
    (prompt_h, lyric_h), _hits = dit._conditions(request)
    texts = format_condition(Condition(**request))
    prompt_ids = dit.tokenizer(texts[0], add_special_tokens=False).input_ids
    lyric_ids = dit.tokenizer(texts[1], add_special_tokens=False).input_ids
    print(f"prompt tokens={len(prompt_ids)} lyric tokens={len(lyric_ids)}")

    frames = 8
    codes = [0, 100, 5000, 32767, 42, 42, 1, 999]
    gen = torch.Generator().manual_seed(7)
    value = (torch.randn(frames, 128, generator=gen) * 0.1).float()
    silence = dit.silence.float()
    print("silence shape:", tuple(silence.shape))
    if silence.ndim == 1:
        source = silence.repeat(frames).reshape(frames, 128).clone()
    else:
        reps = (frames + len(silence) - 1) // len(silence)
        source = silence.repeat(reps, 1)[:frames].clone()
    t = 0.5
    with torch.inference_mode():
        velocity = dit.model(
            value,
            source,
            torch.ones(frames, dtype=torch.long),
            torch.tensor(codes, dtype=torch.long),
            torch.tensor([t]),
            prompt_h.float(),
            lyric_h.float(),
        ).float()

    # Shared input binary for the Rust side.
    blob = [
        struct.pack("<III f".replace(" ", ""), frames, len(prompt_ids), len(lyric_ids), t),
        struct.pack(f"<{len(codes)}q", *codes),
        struct.pack(f"<{len(prompt_ids)}q", *prompt_ids),
        struct.pack(f"<{len(lyric_ids)}q", *lyric_ids),
        struct.pack(f"<{value.numel()}f", *value.flatten().tolist()),
        struct.pack(f"<{source.numel()}f", *source.flatten().tolist()),
    ]
    (ROOT / "dit_inputs.bin").write_bytes(b"".join(blob))
    dump_stages(
        ROOT / "dit_official.bin",
        [prompt_h.flatten().tolist(), lyric_h.flatten().tolist(), velocity.flatten().tolist()],
    )
    print("wrote dit_inputs.bin + dit_official.bin; velocity norm:",
          float(velocity.norm()))


if __name__ == "__main__":
    main()
