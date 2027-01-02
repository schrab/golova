# SPDX-FileCopyrightText: Copyright (c) 2023-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generate the prerecorded boot WAV played before TTS loads.

Writes assets/boot_golova.wav (16-bit mono PCM WAV). Backends:
  piper  (default) local Piper voice, e.g. --voice ru_RU-dmitri-medium
  silero Silero ONNX speaker via app.silero_tts_client, e.g. --speaker eugene
Output is resampled to --sample-rate (default 22050 Hz, the original format).
Examples:
  python3 scripts/generate_boot_wav.py --text "Голова включается." --voice ru_RU-dmitri-medium
  python3 scripts/generate_boot_wav.py --backend silero --speaker eugene
"""

import argparse
import sys
import wave
from math import gcd
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser(description="Generate boot WAV (Piper or Silero ONNX)")
    ap.add_argument("--text", default="Голова включается.")
    ap.add_argument("--backend", choices=("piper", "silero"), default="piper")
    ap.add_argument("--voice", default="ru_RU-dmitri-medium", help="Piper voice id (piper backend)")
    ap.add_argument("--speaker", default="eugene", help="Silero speaker (silero backend)")
    ap.add_argument("--sample-rate", type=int, default=22050, help="output WAV sample rate")
    ap.add_argument("--out", default=str(REPO / "assets" / "boot_golova.wav"))
    ap.add_argument("--length-scale", type=float, default=1.0, help="Piper only")
    args = ap.parse_args()

    if args.backend == "silero":
        sys.path.insert(0, str(REPO))
        from app.silero_tts_client import SileroOnnxTTS

        tts = SileroOnnxTTS(voice=args.speaker)
        if not tts.load():
            print("silero TTS failed to load", file=sys.stderr)
            return 1
        try:
            res = tts.synthesize(args.text)
        finally:
            tts.unload()
        if res.get("audio") is None:
            print(f"silero synth failed: {res.get('error')}", file=sys.stderr)
            return 1
        audio = np.asarray(res["audio"], dtype=np.int16)
        sr = int(res["sample_rate"])
    else:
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
        sr = int(getattr(chunks[0], "sample_rate", 0) or 22050)
        audio = np.frombuffer(b"".join(c.audio_int16_bytes for c in chunks), dtype=np.int16)

    if sr != args.sample_rate:
        from scipy.signal import resample_poly

        g = gcd(sr, args.sample_rate)
        audio = np.clip(
            resample_poly(audio.astype(np.float64), args.sample_rate // g, sr // g),
            -32768, 32767,
        ).astype(np.int16)
        sr = args.sample_rate

    # Normalize to 0.99 peak so the boot greeting is as loud as live TTS at 100%.
    if audio.size:
        peak = float(np.max(np.abs(audio.astype(np.float64))))
        if peak > 0:
            gain = min((0.99 * 32767.0) / peak, 8.0)
            audio = np.clip(np.round(audio.astype(np.float64) * gain), -32768, 32767).astype(np.int16)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pcm = audio.tobytes()
    with wave.open(str(out), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm)
    peak = int(np.max(np.abs(audio.astype(np.int32)))) if audio.size else 0
    dur = len(pcm) / 2.0 / sr
    print(f"wrote {out} ({len(pcm)} bytes, {dur:.2f}s @ {sr} Hz, peak={peak}, backend={args.backend})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
