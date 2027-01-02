# SPDX-FileCopyrightText: Copyright (c) 2023-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Piper TTS client - subprocess-isolated neural TTS (Russian voices).

Playback uses paplay on the default PipeWire/Pulse sink (no sounddevice needed).
Call speak() while the mic is paused so there is no acoustic feedback.
"""

import base64
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

VOICES_DIR = Path(__file__).resolve().parent.parent / "voices"
DEFAULT_VOICE = "ru_RU-dmitri-medium"
VOICE_LABELS = {
    "ru_RU-dmitri-medium": "Dmitri (medium, male)",
    "ru_RU-denis-medium": "Denis (medium, male)",
    "ru_RU-ruslan-medium": "Ruslan (medium, male)",
}


def voice_label(voice_id: str) -> str:
    return VOICE_LABELS.get(voice_id) or voice_id


def scan_voices(voices_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Scan Piper voices: every *.onnx with a matching *.onnx.json is available.

    An .onnx without its .json config is listed with available=False (UI marks
    it unavailable); a config without .onnx is ignored.
    """
    d = Path(voices_dir) if voices_dir is not None else VOICES_DIR
    out: List[Dict[str, Any]] = []
    if not d.is_dir():
        return out
    for onnx in sorted(d.glob("*.onnx")):
        if not onnx.is_file():
            continue
        vid = onnx.stem
        cfg = d / f"{vid}.onnx.json"
        available = onnx.stat().st_size > 0 and cfg.is_file() and cfg.stat().st_size > 0
        entry = {"id": vid, "label": voice_label(vid), "available": bool(available)}
        if not available:
            entry["reason"] = "missing or empty .onnx.json config"
        out.append(entry)
    return out


def voice_available(voice_id: str, voices_dir: Optional[Path] = None) -> bool:
    return any(v["id"] == voice_id and v["available"] for v in scan_voices(voices_dir))

_MD_CLEAN_RE = re.compile(r"[*_`#]+")


def clean_for_speech(text: str) -> str:
    text = _MD_CLEAN_RE.sub("", text or "")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def split_sentences(text: str) -> List[str]:
    """Split text into sendable chunks (sentence boundaries, soft length cap)."""
    text = clean_for_speech(text)
    if not text:
        return []
    parts = re.split(r"(?<=[.!?…])\s+|\n+", text)
    sentences: List[str] = []
    for part in parts:
        part = part.strip()
        while len(part) > 220:
            cut = part.rfind(",", 0, 220)
            if cut < 40:
                cut = part.rfind(" ", 0, 220)
            if cut < 40:
                break
            sentences.append(part[:cut + 1].strip())
            part = part[cut + 1:].strip()
        if part:
            sentences.append(part)
    return sentences


class PiperTTS:
    """Piper TTS client backed by a JSON-lines worker subprocess."""

    def __init__(self, voice: str = DEFAULT_VOICE, length_scale: Optional[float] = None,
                 sink: Optional[str] = None, voices_dir: Optional[Path] = None):
        self.voice = voice or DEFAULT_VOICE
        self.length_scale = length_scale
        self.sink = sink or os.getenv("TTS_SINK") or None
        self.voices_dir = Path(voices_dir) if voices_dir is not None else VOICES_DIR
        self._proc: Optional[subprocess.Popen] = None
        self._worker = Path(__file__).parent / "piper_worker.py"
        self.sample_rate = 22050
        self.provider = "unknown"
        self._play_lock = threading.RLock()
        # Serialize whole speak() calls: presence greeting/follow-up TTS and
        # chat TTS share this client. Without it they run paplay concurrently
        # and the user hears two voices overlapped. stop_playback() does not
        # take this lock, so barge-in can still abort the active speak().
        self._speak_lock = threading.RLock()
        self._active_proc: Optional[subprocess.Popen] = None
        self._play_generation = 0

    def load(self) -> bool:
        self.unload()
        return self._start_worker(self.voice)

    def _start_worker(self, voice_id: str) -> bool:
        model_path = self.voices_dir / f"{voice_id}.onnx"
        cfg_path = self.voices_dir / f"{voice_id}.onnx.json"
        if not model_path.exists() or not cfg_path.exists():
            print(f"Piper TTS: voice model/config missing: {model_path} / {cfg_path}")
            return False
        self._proc = None
        cmd = [sys.executable, str(self._worker), "--model-dir", str(self.voices_dir),
               "--voice", voice_id]
        if self.length_scale:
            cmd += ["--length-scale", str(self.length_scale)]
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=None,  # inherit parent's stderr for log visibility
                text=True,
                bufsize=1,
            )
        except Exception as e:
            print(f"Piper TTS worker spawn failed: {e}")
            self._proc = None
            return False

        line = self._proc.stdout.readline()
        if not line:
            print("Piper TTS worker exited before signalling ready")
            self._proc = None
            return False
        try:
            resp = json.loads(line)
        except json.JSONDecodeError:
            print(f"Piper TTS worker sent invalid init response: {line!r}")
            self._proc = None
            return False
        if resp.get("status") == "ready":
            self.voice = voice_id
            self.provider = resp.get("provider", "piper")
            self.sample_rate = int(resp.get("sample_rate", self.sample_rate))
            return True
        print(f"Piper TTS worker error: {resp.get('error', 'unknown')}")
        self._proc = None
        return False

    def set_voice(self, voice_id: str) -> bool:
        """Switch Piper voice at runtime (restart worker, warm up, rollback on failure)."""
        voice_id = (voice_id or "").strip()
        with self._speak_lock:
            voices = {v["id"]: v for v in scan_voices(self.voices_dir)}
            info = voices.get(voice_id)
            if not info or not info.get("available"):
                return False
            if voice_id == self.voice and self._proc is not None and self._proc.poll() is None:
                return True
            old = self.voice
            self.stop_playback()
            self.unload()
            ok = self._start_worker(voice_id)
            if ok:
                try:
                    res = self.synthesize("Проверка.")
                    if res.get("audio") is None:
                        raise RuntimeError(res.get("error") or "warmup synthesis failed")
                except Exception as exc:
                    print(f"Piper TTS voice warmup failed for {voice_id}: {exc}", flush=True)
                    ok = False
            if not ok:
                self.unload()
                self.voice = old
                if not self._start_worker(old):
                    print(f"Piper TTS failed to restore voice {old}", flush=True)
                return False
            return True

    def _send(self, req: dict) -> Optional[dict]:
        if not self._proc or self._proc.poll() is not None:
            return None
        try:
            self._proc.stdin.write(json.dumps(req) + "\n")
            self._proc.stdin.flush()
            line = self._proc.stdout.readline()
            if not line:
                return None
            return json.loads(line)
        except (BrokenPipeError, json.JSONDecodeError, OSError):
            return None

    def synthesize(self, text: str) -> Dict[str, Any]:
        if not text.strip():
            return {"audio": None, "error": "Empty"}
        resp = self._send({"cmd": "synthesize", "text": text})
        if resp is None:
            return {"audio": None, "error": "Worker not running"}
        if "error" in resp:
            return {"audio": None, "error": resp["error"]}
        audio_bytes = base64.b64decode(resp["audio_b64"])
        audio = np.frombuffer(audio_bytes, dtype=np.int16)
        return {"audio": audio, "sample_rate": int(resp["sample_rate"])}

    def synthesize_to_file(self, text: str, path: str) -> bool:
        r = self.synthesize(text)
        if r.get("audio") is None:
            return False
        with wave.open(path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(r["sample_rate"])
            wf.writeframes(r["audio"].tobytes())
        return True

    def _playback_generation(self) -> int:
        with self._play_lock:
            return self._play_generation

    def _is_current_generation(self, generation: Optional[int]) -> bool:
        if generation is None:
            return True
        with self._play_lock:
            return generation == self._play_generation

    def stop_playback(self) -> bool:
        """Kill active paplay and prevent queued sentences in speak() from starting."""
        with self._play_lock:
            self._play_generation += 1
            proc = self._active_proc
        if proc is None or proc.poll() is not None:
            return False
        try:
            proc.terminate()
        except Exception:
            pass
        try:
            proc.wait(timeout=0.5)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        return True

    def play_file(self, path: str, generation: Optional[int] = None,
                  cancel_event: Optional[threading.Event] = None) -> bool:
        # 100% = full-scale TTS output: pin the stream volume so a remembered
        # per-stream volume can never attenuate speech below the sink level.
        cmd = ["paplay", "--volume=65536"]
        if self.sink:
            cmd.append(f"--device={self.sink}")
        cmd.append(path)
        with self._play_lock:
            if generation is not None and generation != self._play_generation:
                return False
            if cancel_event is not None and cancel_event.is_set():
                return False
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
            except Exception as e:
                print(f"paplay error: {e}")
                return False
            self._active_proc = proc
        try:
            try:
                _out, err_bytes = proc.communicate(timeout=180)
            except subprocess.TimeoutExpired:
                self.stop_playback()
                return False
            if generation is not None and not self._is_current_generation(generation):
                return False
            if proc.returncode != 0:
                err = (err_bytes or b"").decode(errors="replace").strip()[:200]
                print(f"paplay failed ({proc.returncode}): {err}")
                return False
            return True
        finally:
            with self._play_lock:
                if self._active_proc is proc:
                    self._active_proc = None

    def speak(self, text: str, cancel_event: Optional[threading.Event] = None) -> bool:
        """Synthesize and play text sentence by sentence (blocks until finished)."""
        with self._speak_lock:
            spoken = False
            generation = self._playback_generation()
            for sentence in split_sentences(text):
                if cancel_event is not None and cancel_event.is_set():
                    break
                if not self._is_current_generation(generation):
                    break
                result = self.synthesize(sentence)
                if result.get("audio") is None:
                    print(f"Piper TTS synth failed: {result.get('error')}")
                    if self._proc is None or self._proc.poll() is not None:
                        if not self.load():
                            return spoken
                    continue
                if cancel_event is not None and cancel_event.is_set():
                    break
                if not self._is_current_generation(generation):
                    break
                tmp_path = None
                try:
                    fd, tmp_path = tempfile.mkstemp(prefix="tts_", suffix=".wav")
                    os.close(fd)
                    with wave.open(tmp_path, "wb") as wf:
                        wf.setnchannels(1)
                        wf.setsampwidth(2)
                        wf.setframerate(result["sample_rate"])
                        wf.writeframes(result["audio"].tobytes())
                    written = bool(self.play_file(
                        tmp_path, generation=generation, cancel_event=cancel_event
                    ))
                    spoken = written or spoken
                    if not written and (
                        cancel_event is not None and cancel_event.is_set()
                        or not self._is_current_generation(generation)
                    ):
                        break
                except Exception as e:
                    print(f"Piper TTS playback error: {e}")
                finally:
                    if tmp_path:
                        try:
                            os.unlink(tmp_path)
                        except OSError:
                            pass
            return spoken

    def health_check(self) -> bool:
        resp = self._send({"cmd": "health"})
        return resp is not None and resp.get("healthy", False)

    def unload(self):
        self.stop_playback()
        if self._proc and self._proc.poll() is None:
            try:
                self._proc.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
                self._proc.stdin.flush()
                self._proc.wait(timeout=5)
            except Exception:
                self._proc.kill()
        self._proc = None
