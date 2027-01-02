# SPDX-FileCopyrightText: Copyright (c) 2023-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Silero ONNX TTS client - PiperTTS-compatible backend (default in RU launcher).

Uses silero-onnx-tts (Silero v5_6_ru exported to ONNX, CPU via onnxruntime;
no torch at inference). Default speaker is eugene (male). Sentence splitting,
paplay playback and stop/barge-in generation handling are inherited from
PiperTTS; only synthesis and voice handling differ. Piper remains available
as the fallback backend (TTS_BACKEND=piper).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from app.piper_tts_client import PiperTTS, split_sentences

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_VERSION = "v5_6_ru"
DEFAULT_SPEAKER = "eugene"
SILERO_SPEAKERS = ["aidar", "baya", "kseniya", "xenia", "eugene"]
SILERO_SPEAKER_LABELS = {
    "aidar": "Aidar (Silero ONNX, male)",
    "baya": "Baya (Silero ONNX, female)",
    "kseniya": "Kseniya (Silero ONNX, female)",
    "xenia": "Xenia (Silero ONNX, female)",
    "eugene": "Eugene (Silero ONNX, male)",
}
SAMPLE_RATE = 48000
_MAX_CHUNK = 120  # Silero apply_tts warns above ~140 symbols; stay below it


def silero_model_dir(model_dir: Optional[Path] = None) -> Path:
    if model_dir is not None:
        return Path(model_dir)
    env = (os.getenv("SILERO_ONNX_MODEL_DIR", "") or "").strip()
    if env:
        return Path(env).expanduser()
    return REPO_ROOT / "models" / "silero_onnx" / DEFAULT_VERSION


def silero_version() -> str:
    return (os.getenv("SILERO_ONNX_VERSION", "") or "").strip() or DEFAULT_VERSION


def _bundle_available(d: Path) -> bool:
    try:
        return d.is_dir() and len(list(d.glob("*.onnx"))) >= 3
    except Exception:
        return False


def silero_speakers(model_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    available = _bundle_available(silero_model_dir(model_dir))
    return [
        {"id": s, "label": SILERO_SPEAKER_LABELS.get(s, s), "available": bool(available)}
        for s in SILERO_SPEAKERS
    ]


def silero_voice_available(speaker: str, model_dir: Optional[Path] = None) -> bool:
    return speaker in SILERO_SPEAKERS and _bundle_available(silero_model_dir(model_dir))


def _split_for_silero(text: str) -> List[str]:
    chunks: List[str] = []
    for part in split_sentences(text):
        while len(part) > _MAX_CHUNK:
            cut = part.rfind(",", 0, _MAX_CHUNK)
            if cut < 40:
                cut = part.rfind(" ", 0, _MAX_CHUNK)
            if cut < 40:
                cut = _MAX_CHUNK - 1
            chunks.append(part[:cut + 1].strip())
            part = part[cut + 1:].strip()
        if part:
            chunks.append(part)
    return chunks


class SileroOnnxTTS(PiperTTS):
    """PiperTTS-compatible client backed by the Silero ONNX engine."""

    def __init__(self, voice: str = DEFAULT_SPEAKER, sink: Optional[str] = None,
                 model_dir: Optional[Path] = None, version: Optional[str] = None):
        normalized = voice if voice in SILERO_SPEAKERS else DEFAULT_SPEAKER
        super().__init__(voice=normalized, sink=sink)
        self.model_dir = silero_model_dir(model_dir)
        self.version = version or silero_version()
        self._engine: Any = None
        self.provider = "silero-onnx"
        self.sample_rate = SAMPLE_RATE

    def load(self) -> bool:
        if self._engine is not None:
            return True
        if not _bundle_available(self.model_dir):
            print(f"Silero ONNX: model bundle missing at {self.model_dir}", flush=True)
            return False
        try:
            from silero_onnx import SileroTTS as _Engine
        except Exception as exc:
            print(f"Silero ONNX: silero_onnx import failed: {exc}", flush=True)
            return False
        try:
            self._engine = _Engine(version=self.version, model_dir=str(self.model_dir))
            res = self.synthesize("Проверка.")
            if res.get("audio") is None:
                raise RuntimeError(res.get("error") or "warmup synthesis failed")
        except Exception as exc:
            print(f"Silero ONNX load failed: {exc}", flush=True)
            self._engine = None
            return False
        self.sample_rate = SAMPLE_RATE
        self.provider = "silero-onnx"
        return True

    def _synth_one(self, text: str) -> Dict[str, Any]:
        try:
            audio, _dur = self._engine.synthesize(text, speaker=self.voice)
        except Exception as exc:
            return {"audio": None, "error": str(exc)}
        arr = np.asarray(audio).reshape(-1)
        if arr.size == 0:
            return {"audio": None, "error": "No audio generated"}
        if arr.dtype == np.int16:
            pcm = arr
        else:
            pcm = np.clip(arr.astype(np.float64) * 32767.0, -32768, 32767).astype(np.int16)
        return {"audio": pcm, "sample_rate": SAMPLE_RATE}

    def synthesize(self, text: str) -> Dict[str, Any]:
        if not text or not text.strip():
            return {"audio": None, "error": "Empty"}
        if self._engine is None:
            return {"audio": None, "error": "Silero ONNX engine not loaded"}
        chunks = _split_for_silero(text)
        if len(chunks) == 1:
            return self._synth_one(chunks[0])
        parts = []
        for chunk in chunks:
            res = self._synth_one(chunk)
            if res.get("audio") is None:
                return res
            parts.append(res["audio"])
        return {"audio": np.concatenate(parts), "sample_rate": SAMPLE_RATE}

    def set_voice(self, voice_id: str) -> bool:
        """Switch speaker at runtime (warmup synth, rollback on failure)."""
        voice_id = (voice_id or "").strip()
        with self._speak_lock:
            if voice_id not in SILERO_SPEAKERS:
                return False
            if voice_id == self.voice and self._engine is not None:
                return True
            old = self.voice
            self.stop_playback()
            self.voice = voice_id
            if self._engine is None:
                if self.load():
                    return True
                self.voice = old
                return False
            res = self.synthesize("Проверка.")
            if res.get("audio") is None:
                print(f"Silero ONNX voice warmup failed for {voice_id}: {res.get('error')}", flush=True)
                self.voice = old
                return False
            return True

    def health_check(self) -> bool:
        return self._engine is not None

    def unload(self):
        self.stop_playback()
        self._engine = None
        self._proc = None
