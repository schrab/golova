#!/usr/bin/env python3
"""Resident CUDA Whisper worker for STT_DEVICE=cuda.

Launched by app/stt.py with PYTHONPATH pointing at an isolated directory that
contains the CUDA-enabled CTranslate2 wheel (built for JetPack 7.2 / CUDA 13.2
/ sm_87). That wheel has no CPU backend, so the main process keeps the CPU
CTranslate2 4.9.4 for the en->ru translator and for STT_DEVICE=cpu.

Protocol: one JSON object per line on stdin/stdout. Logs go to stderr.
  -> {"cmd": "init", "model": "small", "device": "cuda", "compute_type": "float16"}
  <- {"ok": true, "ctranslate2": "...", "device": "cuda", "compute_type": "float16", "pid": 123}
  -> {"cmd": "transcribe", "audio_f32_b64": "...", "language": "ru", "task": "translate", "beam_size": 1}
  <- {"ok": true, "text": "...", "language": "ru", "duration": 3.2}
  -> {"cmd": "shutdown"}
"""

import base64
import json
import os
import sys
import time

_PROTO_OUT = sys.stdout
sys.stdout = sys.stderr


def _send(obj):
    _PROTO_OUT.write(json.dumps(obj, ensure_ascii=False) + "\n")
    _PROTO_OUT.flush()


def main():
    line = sys.stdin.readline()
    if not line:
        return 1
    try:
        init = json.loads(line)
    except Exception as e:
        _send({"ok": False, "error": f"bad init json: {e}"})
        return 1
    if init.get("cmd") != "init":
        _send({"ok": False, "error": "expected init command"})
        return 1

    try:
        import ctranslate2
        import numpy as np
        from faster_whisper import WhisperModel

        model_name = init.get("model") or "small"
        device = init.get("device") or "cuda"
        compute_type = init.get("compute_type") or "float16"
        model = WhisperModel(model_name, device=device, compute_type=compute_type)
        _send({
            "ok": True,
            "ctranslate2": ctranslate2.__version__,
            "cuda_devices": ctranslate2.get_cuda_device_count(),
            "device": device,
            "compute_type": compute_type,
            "pid": os.getpid(),
        })
    except Exception as e:
        _send({"ok": False, "error": f"{type(e).__name__}: {e}"})
        return 1

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception as e:
            _send({"ok": False, "error": f"bad json: {e}"})
            continue
        cmd = req.get("cmd")
        if cmd == "shutdown":
            _send({"ok": True})
            return 0
        if cmd != "transcribe":
            _send({"ok": False, "error": f"unknown cmd: {cmd}"})
            continue
        try:
            kwargs = {
                "language": req.get("language") or "ru",
                "beam_size": int(req.get("beam_size") or 1),
                "no_speech_threshold": 0.1,
                "log_prob_threshold": -1.0,
            }
            if req.get("task"):
                kwargs["task"] = req["task"]
            if req.get("audio_f32_b64") is not None:
                raw = base64.b64decode(req["audio_f32_b64"])
                audio = np.frombuffer(raw, dtype=np.float32).copy()
            elif req.get("audio_path"):
                audio = req["audio_path"]
            else:
                raise ValueError("no audio provided")
            t0 = time.perf_counter()
            segments, info = model.transcribe(audio, **kwargs)
            text = " ".join(s.text for s in segments).strip()
            _send({
                "ok": True,
                "text": text,
                "language": info.language,
                "duration": info.duration,
                "elapsed": time.perf_counter() - t0,
            })
        except Exception as e:
            _send({"ok": False, "error": f"{type(e).__name__}: {e}"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
