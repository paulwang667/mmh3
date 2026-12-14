"""Greedy multi-token parity probe on the official Transformers path.

Same setup as the Rust greedy test: prompt [248044], plan stage,
top_k=1 (argmax), no penalty. Prints the generated id sequence.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "ref-official"))

import torch  # noqa: E402
from acemusic.backend.pytorch.lm_transformers import AceMusicFlashTransformersLM  # noqa: E402
from acemusic.lm.stages import Cancel  # noqa: E402


def main():
    lm = AceMusicFlashTransformersLM(ROOT / "models" / "lm", device="cpu", dtype="float32")
    lm.sampling = dict(lm.sampling)
    lm.sampling["plan"] = {"temperature": 1.0, "top_k": 1, "top_p": 1.0, "penalty": 1.0, "window": 0}
    state = {"stage": "plan", "prefix": [], "ids": [248044], "music_tokens": []}
    cancel = Cancel(Path("/nonexistent-ace-golden-cancel"))
    reason, stop = lm.sample(state, seed=0, limit=9, cancel=cancel, emit=lambda *a, **k: None)
    print("reason:", reason, "stop:", stop)
    print("ids:", state["ids"])
    lm.close()


if __name__ == "__main__":
    main()
