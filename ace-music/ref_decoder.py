"""Decoder parity probe: official spectral decoder on a fixed latent.

Writes the latent (input) and decoded stereo wav (interleaved f32) as
raw binaries for comparison with the Rust CPU reference.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "ref-official"))

import torch  # noqa: E402
from acemusic.backend.pytorch.audio_decoder import AceMusicFlashAudioDecoder  # noqa: E402


def main():
    frames = 12
    gen = torch.Generator().manual_seed(3)
    latent = (torch.randn(frames, 128, generator=gen) * 0.5).float()
    (ROOT / "decoder_latent.bin").write_bytes(latent.numpy().tobytes())
    decoder = AceMusicFlashAudioDecoder(ROOT / "models" / "decoder", "cpu")
    with torch.inference_mode():
        wav = decoder.decode(latent)
    (ROOT / "decoder_official.bin").write_bytes(wav.float().numpy().tobytes())
    print(f"latent {tuple(latent.shape)} -> wav {tuple(wav.shape)} norm={float(wav.norm()):.4f}")


if __name__ == "__main__":
    main()
