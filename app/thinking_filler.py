# SPDX-FileCopyrightText: Copyright (c) 2023-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Low-volume thinking filler ("Э-э-э...") played while the VLM thinks.

The filler is synthesized once at startup with the active Piper voice,
cached under ~/golova/cache/thinking_filler.wav, and looped via paplay on
TTS_SINK between STT completion and the first TTS sentence. It must never
overlap real TTS playback.
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
import wave
from pathlib import Path
from typing import Optional

import numpy as np

DEFAULT_FILLER_TEXT = "Э-э-э-э-э-э-э-э-э"
DEFAULT_TARGET_SECS = 2.0
DEFAULT_VOLUME = 0.4


def default_cache_path() -> Path:
    env = (os.getenv("THINKING_FILLER_CACHE") or "").strip()
    if env:
        return Path(os.path.expanduser(env))
    return Path(__file__).resolve().parent.parent / "cache" / "thinking_filler.wav"


def _meta_path(wav_path: Path) -> Path:
    return wav_path.with_suffix(".json")


def _read_meta(wav_path: Path) -> dict:
    try:
        return json.loads(_meta_path(wav_path).read_text(encoding="utf-8"))
    except Exception:
        return {}


def _fade(samples: np.ndarray, sr: int, ms: float = 20.0) -> np.ndarray:
    n = min(len(samples) // 2, int(sr * ms / 1000.0))
    if n <= 0:
        return samples
    ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
    out = samples.copy()
    out[:n] *= ramp
    out[-n:] *= ramp[::-1]
    return out


def ensure_thinking_filler(
    tts,
    voice: str,
    cache_path: Optional[Path] = None,
    volume: Optional[float] = None,
    text: Optional[str] = None,
    log=print,
) -> Optional[str]:
    """Ensure a ~2 s filler WAV exists for voice; regenerate if stale.

    Returns the WAV path on success, None when synthesis/cache is unavailable.
    """
    wav_path = Path(cache_path) if cache_path else default_cache_path()
    try:
        volume = DEFAULT_VOLUME if volume is None else float(volume)
    except (TypeError, ValueError):
        volume = DEFAULT_VOLUME
    volume = max(0.35, min(0.45, volume))
    text = text or os.getenv("THINKING_FILLER_TEXT") or DEFAULT_FILLER_TEXT

    meta = _read_meta(wav_path)
    if (
        wav_path.is_file()
        and meta.get("voice") == voice
        and abs(float(meta.get("volume", -1.0)) - volume) < 1e-6
        and meta.get("text") == text
    ):
        return str(wav_path)

    if tts is None:
        return str(wav_path) if wav_path.is_file() else None

    try:
        result = tts.synthesize(text) or {}
    except Exception as exc:
        log(f"[filler] synthesize failed: {exc}")
        return str(wav_path) if wav_path.is_file() else None
    audio = result.get("audio")
    if audio is None:
        log(f"[filler] synthesize failed: {result.get('error')}")
        return str(wav_path) if wav_path.is_file() else None

    sr = int(result.get("sample_rate") or getattr(tts, "sample_rate", 22050) or 22050)
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return None
    # Piper worker returns int16 PCM; tolerate float arrays too.
    if np.max(np.abs(arr)) > 1.5:
        arr = arr / 32768.0
    target = int(round(DEFAULT_TARGET_SECS * sr))
    if arr.size < target:
        reps = int(np.ceil(target / max(1, arr.size)))
        arr = np.tile(arr, reps)
    arr = arr[:target].copy()
    arr = _fade(arr, sr, 25.0) * float(volume)
    pcm = np.clip(arr * 32768.0, -32768.0, 32767.0).astype(np.int16)

    try:
        wav_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = wav_path.with_suffix(".tmp.wav")
        with wave.open(str(tmp_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())
        os.replace(tmp_path, wav_path)
        _meta_path(wav_path).write_text(
            json.dumps({
                "voice": voice,
                "volume": volume,
                "text": text,
                "sample_rate": sr,
                "duration": len(pcm) / float(sr),
            }, ensure_ascii=False),
            encoding="utf-8",
        )
        log(
            f"[filler] cached {wav_path} voice={voice} "
            f"vol={volume:.2f} dur={len(pcm) / float(sr):.2f}s"
        )
        return str(wav_path)
    except Exception as exc:
        log(f"[filler] cache write failed: {exc}")
        return str(wav_path) if wav_path.is_file() else None


class ThinkingFiller:
    """Loops a cached filler WAV via paplay on TTS_SINK until stopped."""

    def __init__(
        self,
        wav_path: Optional[str] = None,
        sink: Optional[str] = None,
        enabled: bool = True,
        log=print,
    ):
        self.wav_path = str(wav_path) if wav_path else str(default_cache_path())
        self.sink = sink or os.getenv("TTS_SINK") or None
        self.enabled = bool(enabled)
        self._log = log
        self._stop_event = threading.Event()
        self._lock = threading.RLock()
        self._proc_lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._thread: Optional[threading.Thread] = None

    @property
    def active(self) -> bool:
        t = self._thread
        return bool(t is not None and t.is_alive() and not self._stop_event.is_set())

    def start(self) -> bool:
        if not self.enabled or not Path(self.wav_path).is_file():
            return False
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return True
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._run, daemon=True, name="thinking-filler"
            )
            self._thread.start()
            return True

    def _command(self) -> list[str]:
        cmd = ["paplay"]
        if self.sink:
            cmd.append(f"--device={self.sink}")
        cmd.append(self.wav_path)
        return cmd

    @staticmethod
    def _terminate(proc):
        if proc is None or proc.poll() is not None:
            return
        try:
            proc.terminate()
            proc.wait(timeout=0.5)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    def _run(self):
        while not self._stop_event.is_set():
            try:
                proc = subprocess.Popen(
                    self._command(),
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except Exception as exc:
                self._log(f"[filler] paplay failed: {exc}")
                break
            with self._proc_lock:
                self._proc = proc
            if self._stop_event.is_set():
                self._terminate(proc)
            try:
                proc.wait()
            except Exception:
                pass
            with self._proc_lock:
                if self._proc is proc:
                    self._proc = None
            if self._stop_event.is_set():
                break
            if proc.returncode not in (0, None):
                time.sleep(0.05)

    def stop(self) -> bool:
        self._stop_event.set()
        with self._proc_lock:
            proc = self._proc
        self._terminate(proc)
        t = self._thread
        if t is not None and t is not threading.current_thread():
            t.join(timeout=2.0)
        with self._lock:
            if self._thread is not None and not self._thread.is_alive():
                self._thread = None
        return True


import time  # noqa: E402  (used by _run error backoff)
