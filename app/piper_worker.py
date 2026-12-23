#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2023-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Piper TTS subprocess worker (JSON-lines over stdin/stdout).

Mirrors app/tts_worker.py's protocol so the parent can keep TTS isolated in
its own process:
  request:  {"cmd": "synthesize", "text": "..."}
  response: {"audio_b64": "<int16 LE mono PCM>", "sample_rate": 22050}
            or {"error": "..."}
  init:     {"status": "ready", ...} on stdout; logs go to stderr.
"""

import argparse
import base64
import json
import sys
from pathlib import Path


def _respond(obj: dict):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def _log(msg: str):
    print(msg, file=sys.stderr, flush=True)


def main():
    parser = argparse.ArgumentParser(description="Piper TTS subprocess worker")
    parser.add_argument("--model-dir", required=True, help="Directory containing Piper voice files")
    parser.add_argument("--voice", default="ru_RU-dmitri-medium", help="Voice name without extension")
    parser.add_argument("--length-scale", type=float, default=None)
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    model_path = model_dir / f"{args.voice}.onnx"
    config_path = model_dir / f"{args.voice}.onnx.json"
    if not model_path.exists():
        _respond({"status": "error", "error": f"Voice model not found: {model_path}"})
        sys.exit(1)

    try:
        from piper_tts import PiperVoice, SynthesisConfig

        voice = PiperVoice.load(
            str(model_path), config_path=str(config_path) if config_path.exists() else None
        )
        syn_config = SynthesisConfig(length_scale=args.length_scale) if args.length_scale else None
        sample_rate = int(getattr(voice.config, "sample_rate", 22050))
        _log(f"Piper TTS loaded - voice: {args.voice}, sample_rate: {sample_rate}")
        _respond({"status": "ready", "provider": "piper", "sample_rate": sample_rate})
    except Exception as e:
        _respond({"status": "error", "error": str(e)})
        sys.exit(1)

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            _respond({"error": "Invalid JSON"})
            continue

        cmd = req.get("cmd", "synthesize")
        if cmd == "synthesize":
            text = (req.get("text") or "").strip()
            if not text:
                _respond({"error": "Empty text"})
                continue
            try:
                if syn_config is not None:
                    chunks = list(voice.synthesize(text, syn_config=syn_config))
                else:
                    chunks = list(voice.synthesize(text))
                if not chunks:
                    _respond({"error": "No audio generated"})
                    continue
                pcm = b"".join(c.audio_int16_bytes for c in chunks)
                sr = int(chunks[0].sample_rate or sample_rate)
                _respond({
                    "audio_b64": base64.b64encode(pcm).decode("ascii"),
                    "sample_rate": sr,
                })
            except Exception as e:
                _respond({"error": str(e)})

        elif cmd == "health":
            _respond({"healthy": True})

        elif cmd == "shutdown":
            _respond({"status": "shutdown"})
            break


if __name__ == "__main__":
    main()
