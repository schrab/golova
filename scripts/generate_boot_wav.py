#!/usr/bin/env python3
"""Generate the prerecorded boot WAV played by the launcher before Piper TTS loads.

Writes assets/boot_golova.wav (16-bit mono PCM WAV) using a local Piper voice.
Example: python3 scripts/generate_boot_wav.py --text "Голова включается." --voice ru_RU-dmitri-medium
"""

import argparse
import sys
import wave
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser(description="Generate boot WAV with Piper")
    ap.add_argument("--text", default="Голова включается.")
    ap.add_argument("--voice", default="ru_RU-dmitri-medium")
    ap.add_argument("--out", default=str(REPO / "assets" / "boot_golova.wav"))
    ap.add_argument("--length-scale", type=float, default=1.0)
    args = ap.parse_args()

    model_path = REPO / "voices" / f"{args.voice}.onnx"
    config_path = REPO / "voices" / f"{args.voice}.onnx.json"
    if not model_path.is_file():
        print(f"voice model not found: {model_path}", file=sys.stderr)
        return 1
    try:
        from piper_tts import PiperVoice, SynthesisConfig
    except Exception as exc:
        print(f"piper_tts import failed: {exc}", file=sys.stderr)
        return 1
    voice = PiperVoice.load(str(model_path), config_path=str(config_path) if config_path.is_file() else None)
    syn = SynthesisConfig(length_scale=args.length_scale) if args.length_scale else None
    chunks = list(voice.synthesize(args.text, syn_config=syn) if syn is not None else voice.synthesize(args.text))
    chunks = [c for c in chunks if getattr(c, "audio_int16_bytes", b"")]
    if not chunks:
        print("no audio generated", file=sys.stderr)
        return 1
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sr = int(getattr(chunks[0], "sample_rate", 0) or 22050)
    pcm = b"".join(c.audio_int16_bytes for c in chunks)
    with wave.open(str(out), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm)
    dur = len(pcm) / 2.0 / sr
    print(f"wrote {out} ({len(pcm)} bytes, {dur:.2f}s @ {sr} Hz)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
