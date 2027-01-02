# SPDX-FileCopyrightText: Copyright (c) 2023-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Silero ONNX TTS worker subprocess (JSON-lines over stdin/stdout).

Synthesis runs here, not in the Golova main process, so ONNX/text-processing
CPU work cannot stall the translator thread that broadcasts chat tokens to
the WebUI (mirrors the Piper worker isolation).

  request:  {"cmd": "synthesize", "text": "...", "speaker": "eugene"}
  response: {"audio_b64": "<int16 LE mono PCM>", "sample_rate": 48000}
            or {"error": "..."}
  init:     {"status": "ready", "sample_rate": 48000, "speakers": [...]}
"""

import argparse
import base64
import json
import sys
from pathlib import Path

import numpy as np


def _respond(obj):
    sys.stdout.write(json.dumps(obj) + chr(10))
    sys.stdout.flush()


def _log(msg):
    print(msg, file=sys.stderr, flush=True)


def main():
    parser = argparse.ArgumentParser(description="Silero ONNX TTS worker")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--version", default="v5_6_ru")
    args = parser.parse_args()

    try:
        from silero_onnx import SileroTTS

        engine = SileroTTS(version=args.version, model_dir=args.model_dir)
        speakers = list(getattr(engine, "speakers", []) or [])
        if not speakers:
            try:
                speakers = list(engine.speakers_for("ru"))
            except Exception:
                speakers = []
        _log(f"Silero ONNX worker loaded version={args.version} speakers={speakers}")
        _respond({"status": "ready", "provider": "silero-onnx",
                  "sample_rate": 48000, "speakers": speakers})
    except Exception as exc:
        _respond({"status": "error", "error": str(exc)})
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
            speaker = (req.get("speaker") or "").strip()
            if not text:
                _respond({"error": "Empty text"})
                continue
            if speakers and speaker not in speakers:
                _respond({"error": f"Unknown speaker: {speaker!r}"})
                continue
            try:
                audio, _dur = engine.synthesize(text, speaker=speaker)
                arr = np.asarray(audio).reshape(-1)
                if arr.dtype == np.int16:
                    pcm = arr.tobytes()
                else:
                    pcm = np.clip(arr.astype(np.float64) * 32767.0,
                                  -32768, 32767).astype("<i2").tobytes()
                _respond({"audio_b64": base64.b64encode(pcm).decode("ascii"),
                          "sample_rate": 48000})
            except Exception as exc:
                _respond({"error": str(exc)})
        elif cmd == "health":
            _respond({"healthy": True})
        elif cmd == "shutdown":
            _respond({"status": "shutdown"})
            break


if __name__ == "__main__":
    main()
