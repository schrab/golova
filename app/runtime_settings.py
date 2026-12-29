# SPDX-FileCopyrightText: Copyright (c) 2023-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Runtime settings for the live Golova stack (UI control plane).

Precedence at startup: runtime file -> environment variables -> built-in
defaults. Writes are atomic (tmp + os.replace) and guarded by a lock.
"""

from __future__ import annotations

import json
import math
import os
import re
import threading
from pathlib import Path
from typing import Any, Optional

DEFAULT_CAMERA_PRESET = "1232p30_4x3_640x480"
DEFAULT_VLM_PROFILE = "qwen"
DEFAULT_TTS_VOICE = "ru_RU-dmitri-medium"
DEFAULT_PROMPT_PACK = "prompts/golova.json"
MIC_GAIN_MIN = 5.0
MIC_GAIN_MAX = 30.0
MIC_GAIN_STEP = 0.5

_VLM_ALIASES = {
    "qwen": "qwen",
    "qwen3vl": "qwen",
    "qwen3-vl": "qwen",
    "qwen3-vl-2b": "qwen",
    "qwen3vl-2b": "qwen",
    "qwen35": "qwen35",
    "qwen3.5": "qwen35",
    "qwen3.5-2b": "qwen35",
    "qwen35-2b": "qwen35",
    "qwen35-4b": "qwen35-4b",
    "qwen3.5-4b": "qwen35-4b",
    "qwen3.5-4b-q4": "qwen35-4b",
    "lfm3": "lfm3",
    "lfm3-vl": "lfm3",
    "lfm3-vl-2b": "lfm3",
    "lfm3-vl-2b-q4": "lfm3",
    "cosmos": "cosmos",
    "cosmos-llama": "cosmos",
}
VLM_PROFILE_IDS = ("qwen", "qwen35", "qwen35-4b", "lfm3", "cosmos")
_VOICE_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
_PROMPT_PACK_RE = re.compile(r"^(?:/)?[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*\.json$")


def _prompt_pack_ok(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    s = value.strip()
    if not s or ".." in s:
        return False
    return bool(_PROMPT_PACK_RE.match(s))


def normalize_vlm_profile(value: Any) -> Optional[str]:
    return _VLM_ALIASES.get(str(value or "").strip().lower())


def clamp_mic_gain(value: float) -> float:
    v = max(MIC_GAIN_MIN, min(MIC_GAIN_MAX, float(value)))
    return round(v / MIC_GAIN_STEP) * MIC_GAIN_STEP


def _voice_ok(value: Any) -> bool:
    return isinstance(value, str) and bool(_VOICE_RE.match(value.strip()))


class RuntimeSettings:
    """Thread-safe JSON-backed runtime settings with env/default fallbacks."""

    def __init__(
        self,
        path: Optional[str] = None,
        *,
        voices_dir: Optional[str | Path] = None,
    ):
        default_path = Path(__file__).resolve().parent.parent / "runtime_settings.json"
        env_path = os.getenv("GOLOVA_RUNTIME_SETTINGS", "").strip()
        self.path = Path(os.path.expanduser(path or env_path or str(default_path)))
        self.voices_dir = Path(voices_dir) if voices_dir else (Path(__file__).resolve().parent.parent / "voices")
        self._lock = threading.RLock()
        self._data: dict[str, Any] = {}
        self._defaults = self._compute_defaults()
        self._load()

    def _compute_defaults(self) -> dict[str, Any]:
        # Camera: explicit CAMERA_PRESET env or derive from the legacy camera env fields.
        cam = DEFAULT_CAMERA_PRESET
        try:
            from app.camera import CAMERA_PRESETS, camera_preset_from_env
            cam = os.getenv("CAMERA_PRESET", "").strip() or camera_preset_from_env()
            if cam not in CAMERA_PRESETS:
                cam = DEFAULT_CAMERA_PRESET
        except Exception:
            pass
        vlm = normalize_vlm_profile(os.getenv("GOLOVA_VLM_PROFILE", "")) or DEFAULT_VLM_PROFILE
        voice = (os.getenv("PIPER_VOICE", "") or DEFAULT_TTS_VOICE).strip()
        if not _voice_ok(voice):
            voice = DEFAULT_TTS_VOICE
        try:
            mic = float(os.getenv("MIC_GAIN", "20.0"))
            if not math.isfinite(mic):
                mic = 20.0
        except ValueError:
            mic = 20.0
        mic = clamp_mic_gain(mic)
        pack = (os.getenv("GOLOVA_PROMPT_PACK", "") or DEFAULT_PROMPT_PACK).strip()
        if not _prompt_pack_ok(pack):
            pack = DEFAULT_PROMPT_PACK
        return {
            "camera_preset": cam,
            "vlm_profile": vlm,
            "tts_voice": voice,
            "mic_gain": mic,
            "prompt_pack": pack,
        }

    def _validate(self, key: str, value: Any, *, strict: bool) -> Any:
        if key == "camera_preset":
            from app.camera import CAMERA_PRESETS
            if isinstance(value, str) and value in CAMERA_PRESETS:
                return value
            if strict:
                raise ValueError(f"unknown camera_preset: {value!r}")
            return self._defaults[key]
        if key == "vlm_profile":
            normalized = normalize_vlm_profile(value)
            if normalized:
                return normalized
            if strict:
                raise ValueError(f"unknown vlm_profile: {value!r}")
            return self._defaults[key]
        if key == "tts_voice":
            if _voice_ok(value):
                return str(value).strip()
            if strict:
                raise ValueError(f"invalid tts_voice: {value!r}")
            return self._defaults[key]
        if key == "mic_gain":
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                if strict:
                    raise ValueError("mic_gain must be a number")
                return self._defaults[key]
            f = float(value)
            if not math.isfinite(f) or f < MIC_GAIN_MIN or f > MIC_GAIN_MAX:
                if strict:
                    raise ValueError(f"mic_gain must be within {MIC_GAIN_MIN}-{MIC_GAIN_MAX}")
                return self._defaults[key]
            return clamp_mic_gain(f)
        if key == "prompt_pack":
            if _prompt_pack_ok(value):
                return str(value).strip()
            if strict:
                raise ValueError(f"invalid prompt_pack: {value!r}")
            return self._defaults[key]
        raise KeyError(key)

    def _load(self) -> None:
        with self._lock:
            data = dict(self._defaults)
            loaded_file = False
            if self.path.exists():
                try:
                    raw = json.loads(self.path.read_text(encoding="utf-8"))
                    if isinstance(raw, dict):
                        loaded_file = True
                        for key in self._defaults:
                            if key in raw:
                                try:
                                    data[key] = self._validate(key, raw[key], strict=False)
                                except Exception:
                                    data[key] = self._defaults[key]
                except Exception as exc:
                    print(f"[settings] invalid {self.path}: {exc}; using env/defaults", flush=True)
            self._data = data
            if not loaded_file:
                try:
                    self._write_atomic(self._data)
                except Exception as exc:
                    print(f"[settings] could not create {self.path}: {exc}", flush=True)

    def _write_atomic(self, data: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, self.path)

    def get(self, key: str) -> Any:
        with self._lock:
            if key in self._data:
                return self._data[key]
            raise KeyError(key)

    def set(self, key: str, value: Any) -> Any:
        with self._lock:
            if key not in self._defaults:
                raise KeyError(key)
            normalized = self._validate(key, value, strict=True)
            new_data = dict(self._data)
            new_data[key] = normalized
            self._write_atomic(new_data)
            self._data = new_data
            return normalized

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._data)

    @property
    def camera_preset(self) -> str:
        return self.get("camera_preset")

    @property
    def vlm_profile(self) -> str:
        return self.get("vlm_profile")

    @property
    def tts_voice(self) -> str:
        return self.get("tts_voice")

    @property
    def mic_gain(self) -> float:
        return float(self.get("mic_gain"))

    @property
    def prompt_pack(self) -> str:
        return str(self.get("prompt_pack"))
