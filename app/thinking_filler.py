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

DEFAULT_FILLER_TEXT = "Ааааааааааааааа Оооооооо Ууууууууууууууууу Ыыыыыыыы Аааааааааааааааа Оооооооо Ууууууууууууууууу Ыыыыыыыы"
# One long take (tiled to ~30 s) so the paplay loop-restart gap (~0.1 s)
# essentially never happens during a THINKING window; no per-loop fades.
DEFAULT_TARGET_SECS = 30.0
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


def _shorttime_env(arr, sr, win_ms=50.0, hop_ms=10.0):
    win = max(1, int(sr * win_ms / 1000.0))
    hop = max(1, int(sr * hop_ms / 1000.0))
    n = max(1, (len(arr) - win) // hop + 1)
    env = np.sqrt(np.array([(arr[i * hop:i * hop + win] ** 2).mean() for i in range(n)]) + 1e-12)
    return env.astype(np.float32)


def _estimate_pitch(arr, sr, lo_hz=70.0, hi_hz=300.0):
    seg = arr[len(arr) // 4: len(arr) // 4 + min(len(arr) // 2, int(0.3 * sr))]
    if seg.size < int(sr * 0.05):
        return max(1, int(sr / 120.0))
    seg = seg - seg.mean()
    ac = np.correlate(seg, seg, "full")[len(seg) - 1:]
    lo = max(1, int(sr / hi_hz))
    hi = min(len(ac) - 1, int(sr / lo_hz))
    if hi <= lo:
        return max(1, int(sr / 120.0))
    lag = lo + int(np.argmax(ac[lo:hi]))
    return max(1, lag)


def _solid_loop(arr, sr, target):
    """Extend one synthesis into a ~target-length sustained vowel.

    Piper renders a long run of the same vowel as syllabic pulses (~2-4 Hz)
    with deep valleys, so only sub-pulse windows can be flattened flat.
    v7 (final, user-chosen from live A/B of 7 variants): pick up to 3
    non-overlapping steadiest ~250 ms nuclei, flatten each (divide out the
    slow envelope, clamped), trim each to whole pitch periods, splice them
    with 60 ms linear crossfades into one ~0.75 s loop, then loop-extend
    that with a pitch-aligned crossfade. Flattest measured variant (ratio
    ~1.07) and less repetitive than a single-nucleus loop. Falls back to
    plain tiling for short/unvoiced takes.
    """
    arr = np.asarray(arr, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return arr
    peak = float(np.abs(arr).max())
    if peak < 1e-4:
        if arr.size < target:
            arr = np.tile(arr, int(np.ceil(target / max(1, arr.size))))
        return arr[:target].copy()

    hop_s = 0.005
    hop_n = max(1, int(sr * hop_s))
    env = _shorttime_env(arr, sr, win_ms=20.0, hop_ms=5.0)
    speech = env > 0.05 * float(env.max())

    # candidate nuclei: steadiest ~250 ms windows fully inside speech
    w = max(2, int(0.25 / hop_s))
    candidates = []
    for i in range(0, max(1, len(env) - w)):
        if not speech[i:i + w].all():
            continue
        e = env[i:i + w]
        m_ = float(e.mean())
        score = float(e.var()) / (m_ * m_ + 1e-12)
        candidates.append((score, i))
    candidates.sort(key=lambda t: t[0])

    chosen = []
    min_gap = int(0.25 * sr)
    for score, i in candidates:
        start_i = i * hop_n
        if any(abs(start_i - c[0]) < min_gap for c in chosen):
            continue
        seg_i = arr[start_i:start_i + int(w * hop_s * sr)]
        if seg_i.size < int(0.15 * sr):
            continue
        chosen.append((start_i, seg_i))
        if len(chosen) == 3:
            break
    if not chosen:
        start_i = int(np.argmax(env)) * hop_n
        seg_i = arr[start_i:start_i + max(int(0.25 * sr), 1)]
        if seg_i.size < int(0.08 * sr):
            if arr.size < target:
                arr = np.tile(arr, int(np.ceil(target / max(1, arr.size))))
            return arr[:target].copy()
        chosen = [(start_i, seg_i)]

    def _flatten(seg_i):
        win = max(4, int(0.02 * sr))
        hop = max(1, int(0.005 * sr))
        n = max(1, (len(seg_i) - win) // hop + 1)
        se = np.sqrt(np.array([(seg_i[i * hop:i * hop + win] ** 2).mean() for i in range(n)]) + 1e-12)
        se = np.convolve(se, np.ones(9) / 9.0, mode="same")
        g = float(se.mean()) / np.maximum(se, 1e-9)
        g = np.clip(g, 0.6, 1.6)
        centers = np.arange(n) * hop + win / 2.0
        return seg_i * np.interp(np.arange(len(seg_i), dtype=np.float64), centers, g).astype(np.float32)

    parts = []
    for _, seg_i in chosen:
        seg_i = _flatten(seg_i.copy())
        lag = _estimate_pitch(seg_i, sr)
        seg_i = seg_i[: max(1, int(round(seg_i.size / lag))) * lag]
        seg_i = seg_i / max(1e-6, float(np.abs(seg_i).max())) * 0.9
        parts.append((lag, seg_i))

    # splice nuclei with 60 ms linear crossfades
    seg = parts[0][1].copy()
    for lag_i, nxt in parts[1:]:
        f = max(1, int(sr * 0.06))
        if f >= seg.size or f >= nxt.size:
            f = min(seg.size, nxt.size) // 2 or 1
        ramp = np.linspace(0.0, 1.0, f, dtype=np.float32)
        seg[-f:] = seg[-f:] * (1.0 - ramp) + nxt[:f] * ramp
        seg = np.concatenate([seg, nxt[f:]])

    # loop-extend with a pitch-aligned crossfade
    lag = _estimate_pitch(seg, sr)
    fade_n = max(lag, int(round(sr * 0.1 / lag)) * lag)
    if fade_n >= seg.size:
        half = (seg.size // 2 // lag) * lag
        fade_n = max(lag, half or lag)
    out = seg.copy()
    while out.size < target + fade_n:
        ramp = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
        out[-fade_n:] = out[-fade_n:] * (1.0 - ramp) + seg[:fade_n] * ramp
        out = np.concatenate([out, seg[fade_n:]])
    return out[:target].copy()


def _phrase_loop(arr, sr, target):
    """Loop a whole multi-vowel phrase take into a ~target-length clip.

    For phrase fillers (spaces in the text, e.g. the default
    "Aaaa... Ooo... Uuu... Yyy..." vowel cycle) the natural vowel movement
    is the point: no envelope flattening. Trim edge silence, normalize to
    0.9, and loop the whole take with a pitch-aligned linear crossfade so
    the tail of the last vowel morphs into the first vowel of the next
    cycle.
    """
    arr = np.asarray(arr, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return arr
    peak = float(np.abs(arr).max())
    if peak < 1e-4:
        if arr.size < target:
            arr = np.tile(arr, int(np.ceil(target / max(1, arr.size))))
        return arr[:target].copy()
    arr = arr / peak * 0.9
    env = _shorttime_env(arr, sr, win_ms=20.0, hop_ms=5.0)
    thresh = 0.02 * float(env.max())
    idx = np.where(env > thresh)[0]
    hop_n = max(1, int(sr * 0.005))
    pad = int(0.03 * sr)
    if len(idx):
        start = max(0, int(idx[0]) * hop_n - pad)
        end = min(arr.size, (int(idx[-1]) + 1) * hop_n + pad)
        arr = arr[start:end]
    if arr.size < int(0.2 * sr):
        if arr.size < target:
            arr = np.tile(arr, int(np.ceil(target / max(1, arr.size))))
        return arr[:target].copy()
    seg = arr.copy()
    lag = _estimate_pitch(seg, sr)
    seg = seg[: max(1, int(round(seg.size / lag))) * lag]
    fade_n = max(lag, int(round(sr * 0.12 / lag)) * lag)
    if fade_n >= seg.size:
        half = (seg.size // 2 // lag) * lag
        fade_n = max(lag, half or lag)
    out = seg.copy()
    while out.size < target + fade_n:
        ramp = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
        out[-fade_n:] = out[-fade_n:] * (1.0 - ramp) + seg[:fade_n] * ramp
        out = np.concatenate([out, seg[fade_n:]])
    return out[:target].copy()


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
        and int(meta.get("algo", 0)) == 8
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
    if " " in (text or "").strip():
        arr = _phrase_loop(arr, sr, target)
    else:
        arr = _solid_loop(arr, sr, target)
    arr = _fade(arr, sr, 5.0) * float(volume)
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
                "algo": 8,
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
        self._gen = 0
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
            self._gen += 1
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
        gen = self._gen
        while self._gen == gen and not self._stop_event.is_set():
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
            if self._stop_event.is_set() or self._gen != gen:
                self._terminate(proc)
            try:
                proc.wait()
            except Exception:
                pass
            with self._proc_lock:
                if self._proc is proc:
                    self._proc = None
            if self._stop_event.is_set() or self._gen != gen:
                break
            if proc.returncode not in (0, None):
                time.sleep(0.05)

    def stop(self) -> bool:
        self._stop_event.set()
        self._gen += 1
        with self._proc_lock:
            proc = self._proc
        self._terminate(proc)
        # Sledgehammer: kill any paplay still playing the filler WAV (unique
        # path; TTS paplays use temp files). Guarantees no filler/TTS overlap
        # even if a stop/start race missed the tracked process.
        try:
            subprocess.run(
                ["pkill", "-f", f"paplay.*{self.wav_path}"],
                capture_output=True, timeout=1.0,
            )
        except Exception:
            pass
        t = self._thread
        if t is not None and t is not threading.current_thread():
            t.join(timeout=2.0)
        with self._lock:
            if self._thread is not None and not self._thread.is_alive():
                self._thread = None
        return True


import time  # noqa: E402  (used by _run error backoff)
