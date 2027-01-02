# SPDX-FileCopyrightText: Copyright (c) 2023-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Pipeline — shared audio I/O, VAD, TTS streaming, and mic recording.

Extracts the common infrastructure used by both run_voice_chat.py and
run_vision_chat.py so each entry point only contains its unique logic.
"""

import os
import sys
import time
import wave
import subprocess
import threading
import queue
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Optional, Iterator, Union

import numpy as np
from pathlib import Path
from rich.console import Console

from app.audio import kill_pulseaudio
from app.config import VADConfig
from app.mic_array import (
    VALID_DOWNMIX_MODES,
    ChannelSelector,
    DelaySumState,
    stereo_to_mono,
)

# Suppress noisy ALSA error messages (underrun warnings etc.)
# The callback reference must be kept alive to avoid segfault from GC.
_ALSA_ERR_T = None
_alsa_handler = None
try:
    import ctypes
    _ALSA_ERR_T = ctypes.CFUNCTYPE(None, ctypes.c_char_p, ctypes.c_int,
                                    ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p)
    _alsa_handler = _ALSA_ERR_T(lambda *_: None)
    ctypes.cdll.LoadLibrary('libasound.so.2').snd_lib_error_set_handler(_alsa_handler)
except Exception:
    pass


# ── Audio constants (fixed by hardware, not user-tunable) ────────

SAMPLE_RATE = 16000


def audio_debug(msg: str) -> None:
    """Boundary diagnostics when AUDIO_DEBUG=1 (mic pause/resume, VAD, STT, filter)."""
    if os.getenv("AUDIO_DEBUG", "0").strip().lower() in ("1", "true", "yes", "on"):
        print(f"[audio] {time.monotonic():.3f} {msg}", flush=True)


def _resolve_gain(gain) -> float:
    if isinstance(gain, (int, float)):
        return float(gain)
    if hasattr(gain, "mic_gain"):
        return float(gain.mic_gain)
    if hasattr(gain, "get"):
        return float(gain.get("mic_gain"))
    return float(gain)


def apply_mic_gain(raw: bytes, gain) -> bytes:
    """Raise quiet mic audio with a tanh soft limiter (constant gain cancels in voice fbank CMN).

    Stereo two-INMP441 path: MicRecorder captures --channels=2 and downmixes to
    mono in software (default avg = (L+R)/2). With two coherent mics that is
    ~2x (+6 dB) the old single-mic PipeWire --channels=1 downmix (L+0)/2, so
    MIC_GAIN should be recalibrated ~half to keep the same STT levels. The
    tanh limiter protects loud sound; raw INMP441 speech ~0.0002-0.0003 rms per
    mic. MIC_GAIN is applied only at the STT-buffer stage (VAD uses MIC_VAD_GAIN).
    """
    gain_f = _resolve_gain(gain)
    if not raw or gain_f <= 1.0001:
        return raw
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    y = np.tanh(x * gain_f)
    return np.clip(y * 32768.0, -32768.0, 32767.0).astype(np.int16).tobytes()
SILERO_CHUNK_SAMPLES = 512  # Silero VAD requires exactly 512 samples (32ms) at 16kHz
CHANNELS = 1  # downstream pipeline/WAV format is mono; MicRecorder downmixes capture in software

TTS_BREAKS = frozenset('.,;:!?\n')
AEC_SOURCE_NAME = "i2s_aec_source"
AEC_SINK_NAME = "i2s_aec_sink"

# Re-export the filler helper/class for callers importing from app.pipeline.
from app.thinking_filler import ThinkingFiller, ensure_thinking_filler, DEFAULT_FILLER_TEXT  # noqa: E402,F401

# ── Pipeline turn state machine + barge-in control ──────────────

class PipelineState(str, Enum):
    """Explicit states of one spoken turn (barge-in gates presence)."""
    IDLE = "IDLE"
    LISTENING_UTTERANCE = "LISTENING_UTTERANCE"
    STT = "STT"
    THINKING = "THINKING"
    SPEAKING = "SPEAKING"


class PipelineStateMachine:
    """Locked turn state machine mirrored into pipeline_busy.

    pipeline_busy is set in every non-IDLE state (including
    LISTENING_UTTERANCE) so presence triggers are blocked from the first
    speech_start through playback/barge-in.
    """

    TRANSITIONS = {
        PipelineState.IDLE: {PipelineState.LISTENING_UTTERANCE},
        PipelineState.LISTENING_UTTERANCE: {PipelineState.STT, PipelineState.IDLE},
        PipelineState.STT: {PipelineState.THINKING, PipelineState.IDLE},
        PipelineState.THINKING: {
            PipelineState.SPEAKING,
            PipelineState.LISTENING_UTTERANCE,
            PipelineState.IDLE,
        },
        PipelineState.SPEAKING: {
            PipelineState.LISTENING_UTTERANCE,
            PipelineState.IDLE,
        },
    }

    def __init__(self, pipeline_busy: Optional[threading.Event] = None,
                 on_change: Optional[Callable[[PipelineState, PipelineState], None]] = None):
        self._lock = threading.RLock()
        self._state = PipelineState.IDLE
        self.pipeline_busy = pipeline_busy if pipeline_busy is not None else threading.Event()
        self._on_change = on_change

    @property
    def state(self) -> PipelineState:
        with self._lock:
            return self._state

    def is_busy(self) -> bool:
        return self.state != PipelineState.IDLE

    def transition(
        self,
        new_state: PipelineState,
        *,
        allowed_from: Optional[set[PipelineState]] = None,
        force: bool = False,
    ) -> bool:
        """Atomically transition. Returns False when the transition is illegal."""
        new_state = PipelineState(new_state)
        with self._lock:
            old_state = self._state
            if old_state == new_state:
                return True
            if allowed_from is not None:
                if old_state not in allowed_from:
                    return False
            elif not force and new_state not in self.TRANSITIONS[old_state]:
                return False
            self._state = new_state
            if new_state == PipelineState.IDLE:
                self.pipeline_busy.clear()
            else:
                self.pipeline_busy.set()
            if self._on_change is not None:
                try:
                    self._on_change(old_state, new_state)
                except Exception:
                    pass
            return True


class TurnControl:
    """Cancellation token + handles for one active utterance (barge-in target)."""

    def __init__(self, barge_in_event: Optional[threading.Event] = None):
        self.cancel_event = threading.Event()
        self.barge_in_event = barge_in_event
        self._lock = threading.RLock()
        self._filler = None
        self._pipeline = None
        self._tts = None
        self._song_proc = None
        self._song_render_proc = None
        self._song_dir = None
        self._threads: list[threading.Thread] = []

    @property
    def cancelled(self) -> bool:
        return self.cancel_event.is_set()

    def attach_filler(self, filler):
        with self._lock:
            self._filler = filler
            cancelled = self.cancel_event.is_set()
        if cancelled and filler is not None:
            try:
                filler.stop()
            except Exception:
                pass

    def attach_pipeline(self, pipeline):
        with self._lock:
            self._pipeline = pipeline
            cancelled = self.cancel_event.is_set()
        if cancelled and pipeline is not None:
            try:
                pipeline.cancel()
            except Exception:
                pass

    def attach_tts(self, tts):
        with self._lock:
            self._tts = tts
            cancelled = self.cancel_event.is_set()
        if cancelled and tts is not None:
            stop = getattr(tts, "stop_playback", None)
            if callable(stop):
                try:
                    stop()
                except Exception:
                    pass

    def attach_song_playback(self, song_proc=None, render_proc=None, out_dir=None):
        with self._lock:
            self._song_proc = song_proc
            self._song_render_proc = render_proc
            self._song_dir = out_dir
            cancelled = self.cancel_event.is_set()
        if cancelled:
            self._kill_song_procs()

    def _kill_song_procs(self):
        with self._lock:
            procs = [self._song_proc, self._song_render_proc]
        for proc in procs:
            if proc is None:
                continue
            try:
                if proc.poll() is None:
                    proc.terminate()
            except Exception:
                pass

    def track_thread(self, thread: threading.Thread):
        with self._lock:
            self._threads.append(thread)

    def detach(self):
        with self._lock:
            self._filler = None
            self._pipeline = None
            self._tts = None
            self._song_proc = None
            self._song_render_proc = None
            self._song_dir = None
            self._threads = []

    def cancel(self):
        """Stop filler, cancel streaming/TTS, kill active paplay immediately."""
        self.cancel_event.set()
        with self._lock:
            filler = self._filler
            pipeline = self._pipeline
            tts = self._tts
        if filler is not None:
            try:
                filler.stop()
            except Exception:
                pass
        if pipeline is not None:
            try:
                pipeline.cancel()
            except Exception:
                pass
        elif tts is not None:
            stop = getattr(tts, "stop_playback", None)
            if callable(stop):
                try:
                    stop()
                except Exception:
                    pass
        self._kill_song_procs()

    def clear_barge_event(self):
        if self.barge_in_event is not None:
            self.barge_in_event.clear()


# ── Audio helpers ─────────────────────────────────────────────────

def chunk_rms(raw: bytes) -> float:
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return float(np.sqrt(np.mean(pcm ** 2)))


def save_wav(chunks: list[bytes], path: str):
    with wave.open(path, "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(b"".join(chunks))


def warmup_stt(stt_obj) -> float:
    """Run a dummy transcription to warm up CUDA. Returns elapsed seconds."""
    path = "/tmp/_warmup.wav"
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(np.zeros(SAMPLE_RATE // 2, dtype=np.int16).tobytes())
    t0 = time.perf_counter()
    stt_obj.transcribe(path, sample_rate=SAMPLE_RATE)
    Path(path).unlink(missing_ok=True)
    return time.perf_counter() - t0


def _pa_match(needle: str, haystack: str) -> bool:
    """Match a name hint against a PulseAudio device name, ignoring space/underscore differences."""
    n = needle.lower().replace(" ", "_")
    h = haystack.lower().replace(" ", "_")
    return n in h


def find_pa_source(name_hint: str) -> Optional[str]:
    """Find a PulseAudio input source matching name_hint."""
    try:
        r = subprocess.run(["pactl", "list", "short", "sources"],
                           capture_output=True, text=True, timeout=5)
        for line in r.stdout.splitlines():
            parts = line.split("\t")
            if len(parts) >= 2 and _pa_match(name_hint, parts[1]) and "monitor" not in parts[1].lower():
                return parts[1]
    except Exception:
        pass
    return None


def find_pa_sink(name_hint: str) -> Optional[str]:
    """Find a PulseAudio output sink matching name_hint."""
    for sink in list_pa_sinks():
        if _pa_match(name_hint, sink["id"]):
            return sink["id"]
    return None


def _pa_sink_label(sink_name: str) -> str:
    """Return a concise, user-facing label for a PulseAudio sink."""
    normalized = sink_name.lower()
    if "pollen_robotics_reachy_mini_audio" in normalized:
        return "Reachy Mini"
    if "anker_powerconf" in normalized:
        return "Anker PowerConf"
    if "platform-sound" in normalized:
        return "Jetson Audio"
    return sink_name


def list_pa_sinks() -> list[dict[str, str]]:
    """List available PulseAudio output sinks for the web speaker selector."""
    try:
        r = subprocess.run(["pactl", "list", "short", "sinks"],
                           capture_output=True, text=True, timeout=5)
        sinks = []
        for line in r.stdout.splitlines():
            parts = line.split("\t")
            if len(parts) >= 2:
                name = parts[1]
                if name.startswith(("reachy_aec_", "i2s_aec_")) or "echo-cancel-sink" in name:
                    continue
                sinks.append({"id": name, "label": _pa_sink_label(name)})
        return sinks
    except Exception:
        return []


def get_default_pa_sink() -> Optional[str]:
    """Return PulseAudio's current default sink, if available."""
    try:
        r = subprocess.run(["pactl", "get-default-sink"],
                           capture_output=True, text=True, timeout=5)
        sink = r.stdout.strip()
        return sink or None
    except Exception:
        return None


def get_pa_sink_volume(sink_name: str) -> Optional[int]:
    """Return the average PulseAudio sink volume as a percentage."""
    try:
        r = subprocess.run(
            ["pactl", "get-sink-volume", sink_name],
            capture_output=True, text=True, timeout=5,
        )
        if r.returncode != 0:
            return None
        percentages = []
        for token in r.stdout.replace("/", " ").replace(",", " ").split():
            if token.endswith("%") and token[:-1].isdigit():
                percentages.append(int(token[:-1]))
        if percentages:
            return round(sum(percentages) / len(percentages))
    except Exception:
        pass
    return None


class SpeakerSelector:
    """Thread-safe, live-selectable PulseAudio output routing."""

    def __init__(self, preferred_hint: Optional[str], fallback_hint: Optional[str]):
        self._lock = threading.Lock()
        self._preferred_hint = preferred_hint
        self._fallback_hint = fallback_hint
        self._sink: Optional[str] = None
        self._speakers: list[dict[str, str]] = []
        self.refresh()

    @staticmethod
    def _matching_sink(speakers: list[dict[str, str]], hint: Optional[str]) -> Optional[str]:
        if not hint:
            return None
        for speaker in speakers:
            if _pa_match(hint, speaker["id"]) or _pa_match(hint, speaker["label"]):
                return speaker["id"]
        return None

    def refresh(self) -> dict:
        speakers = list_pa_sinks()
        available = {speaker["id"] for speaker in speakers}
        default_sink = get_default_pa_sink()
        with self._lock:
            selected = self._sink if self._sink in available else None
            selected = selected or self._matching_sink(speakers, self._preferred_hint)
            selected = selected or self._matching_sink(speakers, self._fallback_hint)
            selected = selected or (default_sink if default_sink in available else None)
            selected = selected or (speakers[0]["id"] if speakers else None)
            self._speakers = speakers
            self._sink = selected
            return self._state_unlocked()

    def _state_unlocked(self) -> dict:
        state = {
            "speakers": [dict(speaker) for speaker in self._speakers],
            "selected": self._sink,
        }
        if self._sink:
            volume = get_pa_sink_volume(self._sink)
            if volume is not None:
                state["volume"] = volume
        return state

    def state(self) -> dict:
        return self.refresh()

    def get_sink(self) -> Optional[str]:
        with self._lock:
            return self._sink

    def select(self, sink_id: str) -> dict:
        speakers = list_pa_sinks()
        available = {speaker["id"] for speaker in speakers}
        if sink_id not in available:
            state = self.refresh()
            state["error"] = "Selected speaker is no longer available"
            return state

        try:
            result = subprocess.run(
                ["pactl", "set-default-sink", sink_id],
                capture_output=True, text=True, timeout=5,
            )
            if result.returncode != 0:
                state = self.refresh()
                state["error"] = result.stderr.strip() or "Could not switch speaker"
                return state
        except Exception as exc:
            state = self.refresh()
            state["error"] = str(exc)
            return state

        with self._lock:
            self._speakers = speakers
            self._sink = sink_id
            return self._state_unlocked()

    def set_volume(self, volume: int) -> dict:
        """Set the selected physical sink volume and return refreshed state."""
        volume = max(0, min(100, int(volume)))
        sink_id = self.get_sink()
        if not sink_id:
            state = self.refresh()
            state["error"] = "No speaker output is selected"
            return state

        try:
            result = subprocess.run(
                ["pactl", "set-sink-volume", sink_id, f"{volume}%"],
                capture_output=True, text=True, timeout=5,
            )
            if result.returncode != 0:
                state = self.refresh()
                state["error"] = result.stderr.strip() or "Could not set speaker volume"
                return state
        except Exception as exc:
            state = self.refresh()
            state["error"] = str(exc)
            return state

        return self.refresh()


class PulseAudioAEC:
    """Managed WebRTC echo-cancellation route for one mic and selected speaker."""

    def __init__(
        self,
        source_master: str,
        source_name: str = AEC_SOURCE_NAME,
        sink_name: str = AEC_SINK_NAME,
    ):
        self.source_master = source_master
        self.source_name = source_name
        self.sink_name = sink_name
        self.sink_master: Optional[str] = None
        self.module_id: Optional[int] = None
        self.last_error: Optional[str] = None
        self.channels = 2

    @property
    def active(self) -> bool:
        return self.module_id is not None

    def _managed_module_ids(self) -> list[int]:
        try:
            result = subprocess.run(
                ["pactl", "list", "short", "modules"],
                capture_output=True, text=True, timeout=5,
            )
        except Exception:
            return []

        module_ids = []
        for line in result.stdout.splitlines():
            parts = line.split("\t", 2)
            if len(parts) < 3 or parts[1] != "module-echo-cancel":
                continue
            args = parts[2]
            if f"source_name={self.source_name}" in args or f"sink_name={self.sink_name}" in args:
                try:
                    module_ids.append(int(parts[0]))
                except ValueError:
                    pass
        return module_ids

    def cleanup_stale(self):
        for module_id in self._managed_module_ids():
            try:
                subprocess.run(
                    ["pactl", "unload-module", str(module_id)],
                    capture_output=True, text=True, timeout=5,
                )
            except Exception:
                pass

    def start(self, sink_master: str) -> bool:
        self.stop()
        self.cleanup_stale()
        self.last_error = None
        try:
            channels = int(os.getenv("AEC_CHANNELS", "2"))
        except (TypeError, ValueError):
            channels = 2
        if channels not in (1, 2):
            channels = 2
        self.channels = channels
        print(
            f"[aec] module-echo-cancel channels={channels} "
            f"source_master={self.source_master} sink_master={sink_master}",
            flush=True,
        )
        args = [
            "pactl", "load-module", "module-echo-cancel",
            "aec_method=webrtc",
            "aec_args=analog_gain_control=0 digital_gain_control=0 noise_suppression=0",
            f"source_master={self.source_master}",
            f"sink_master={sink_master}",
            f"source_name={self.source_name}",
            f"sink_name={self.sink_name}",
            "rate=48000",
            f"channels={channels}",
            "source_properties=device.description=Golova_AEC_Microphone",
            "sink_properties=device.description=Golova_AEC_Speaker",
        ]
        try:
            result = subprocess.run(
                args, capture_output=True, text=True, timeout=10,
            )
            if result.returncode != 0:
                self.last_error = result.stderr.strip() or "Could not load WebRTC AEC"
                return False
            self.module_id = int(result.stdout.strip())
            self.sink_master = sink_master
            return True
        except Exception as exc:
            self.last_error = str(exc)
            self.module_id = None
            self.sink_master = None
            return False

    def stop(self):
        module_id = self.module_id
        self.module_id = None
        self.sink_master = None
        if module_id is None:
            return
        try:
            subprocess.run(
                ["pactl", "unload-module", str(module_id)],
                capture_output=True, text=True, timeout=5,
            )
        except Exception:
            pass


def play_audio(audio: np.ndarray, sample_rate: int, sink: Optional[str] = None):
    """Play int16 audio and do not return before its real-time duration."""
    raw = audio.astype(np.int16).tobytes()
    expected_duration = audio.size / sample_rate if sample_rate > 0 else 0.0
    started_at = time.monotonic()
    submitted = False
    try:
        if sink:
            cmd = ["paplay", f"--device={sink}", "--format=s16le",
                   f"--rate={sample_rate}", "--channels=1", "--raw"]
        else:
            cmd = ["aplay", "-f", "S16_LE", "-r", str(sample_rate),
                   "-c", "1", "-t", "raw", "-q"]
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
        p.stdin.write(raw)
        p.stdin.close()
        submitted = True
        p.wait(timeout=30)
    except Exception:
        pass
    finally:
        if submitted:
            remaining = expected_duration - (time.monotonic() - started_at)
            if remaining > 0:
                time.sleep(remaining)


def tts_player(
    tts_obj,
    tts_q: queue.Queue,
    sink: Optional[Union[str, Callable[[], Optional[str]]]] = None,
    on_audio_start: Optional[Callable[[], None]] = None,
    on_audio_end: Optional[Callable[[], None]] = None,
):
    """Synthesize queued text and expose the true first/last audio events."""
    audio_started = False
    try:
        while True:
            text = tts_q.get()
            if text is None:
                return
            r = tts_obj.synthesize(text)
            if r.get("audio") is not None:
                if not audio_started:
                    audio_started = True
                    if on_audio_start:
                        try:
                            on_audio_start()
                        except Exception as exc:
                            print(f"TTS start callback failed: {exc}")
                current_sink = sink() if callable(sink) else sink
                play_audio(r["audio"], r["sample_rate"], sink=current_sink)
    finally:
        if audio_started and on_audio_end:
            try:
                on_audio_end()
            except Exception as exc:
                print(f"TTS end callback failed: {exc}")


# ── Silero VAD ────────────────────────────────────────────────────

class SileroVAD:
    """Stateful streaming wrapper for faster-whisper's Silero VAD model."""

    def __init__(self):
        import onnxruntime as ort
        from faster_whisper.utils import get_assets_path

        model_path = Path(get_assets_path()) / "silero_vad_v6.onnx"
        if not model_path.is_file():
            raise RuntimeError(
                f"faster-whisper does not contain {model_path.name}; "
                "install faster-whisper==1.2.1"
            )

        session_options = ort.SessionOptions()
        session_options.inter_op_num_threads = 1
        session_options.intra_op_num_threads = 1
        session_options.enable_cpu_mem_arena = False
        session_options.log_severity_level = 4
        self._session = ort.InferenceSession(
            str(model_path),
            sess_options=session_options,
            providers=["CPUExecutionProvider"],
        )
        self.reset()

    def __call__(self, raw_audio: bytes) -> float:
        """Return speech probability for raw int16 PCM audio at 16 kHz."""
        pcm = np.frombuffer(raw_audio, dtype=np.int16).astype(np.float32) / 32768.0
        if pcm.size != SILERO_CHUNK_SAMPLES:
            raise ValueError(
                f"Silero VAD expects {SILERO_CHUNK_SAMPLES} samples, got {pcm.size}"
            )

        frame = pcm.reshape(1, -1)
        model_input = np.concatenate((self._context, frame), axis=1)
        output, self._h, self._c = self._session.run(
            ["speech_probs", "hn", "cn"],
            {"input": model_input, "h": self._h, "c": self._c},
        )
        self._context = model_input[:, -64:]
        return float(output.reshape(-1)[0])

    def reset(self):
        self._h = np.zeros((1, 1, 128), dtype=np.float32)
        self._c = np.zeros((1, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, 64), dtype=np.float32)


def load_silero(console: Optional[Console] = None) -> SileroVAD:
    """Load the Silero ONNX model bundled with faster-whisper."""
    t0 = time.perf_counter()
    vad = SileroVAD()
    dt = time.perf_counter() - t0
    if console:
        console.print(f"  ✓ Silero VAD (ONNX, loaded in {dt:.1f}s)")
    return vad


# ── Speech segment ────────────────────────────────────────────────

@dataclass
class SpeechSegment:
    """A completed speech utterance from the VAD."""
    audio: np.ndarray
    raw_chunks: list
    duration: float
    rms: float
    start_time: float
    end_time: float


# ── Mic recorder ──────────────────────────────────────────────────

class MicRecorder:
    """Manages mic recording via parecord/arecord with a background reader thread."""

    def __init__(self, console: Console, chunk_ms: int = 30, gain: float = 1.0,
                 gain_getter: Optional[Callable[[], float]] = None):
        self.console = console
        self.chunk_ms = chunk_ms
        self.gain = max(1.0, float(gain))
        self._gain_getter = gain_getter
        self.chunk_samples = int(SAMPLE_RATE * chunk_ms / 1000)
        try:
            capture_channels = int(os.getenv("MIC_CHANNELS", "2"))
        except (TypeError, ValueError):
            capture_channels = 2
        if capture_channels not in (1, 2):
            capture_channels = 2
        self.capture_channels = capture_channels
        downmix_mode = (os.getenv("MIC_DOWNMIX", "avg") or "avg").strip().lower()
        if downmix_mode not in VALID_DOWNMIX_MODES:
            downmix_mode = "avg"
        self.downmix_mode = downmix_mode
        try:
            delay_samples = int(os.getenv("MIC_DELAY_SAMPLES", "0"))
        except (TypeError, ValueError):
            delay_samples = 0
        self.delay_samples = max(0, delay_samples)
        # Bytes read from parecord per 32 ms chunk: stereo uses 2x the mono size.
        self.chunk_bytes = self.chunk_samples * self.capture_channels * 2
        self._channel_selector = ChannelSelector()
        self._delay_state = DelaySumState(self.delay_samples)
        self._alsa_delay_state = DelaySumState(self.delay_samples * 3)  # 48 kHz ALSA path
        self.audio_q: queue.Queue[bytes] = queue.Queue()
        self.listening = threading.Event()
        self.listening.set()
        self._paused_at: Optional[float] = None
        self._dropped_chunks = 0
        self._orphan_drops = 0
        self._chunk_count = 0
        self._last_chunk_ts: Optional[float] = None
        self._last_nonzero_ts: Optional[float] = None
        self._last_signal_ts: Optional[float] = None
        self._capture_started_ts: Optional[float] = None
        self._rms_window_max = 0.0
        self._rms_window_ts = 0.0
        self._watchdog_started = False
        self._capture_48k_stereo = False
        self._vad_noise_floor = 0.0
        self._waiting_first_chunk = False
        self.speech_active = threading.Event()  # set by vad_loop while a phrase is in progress
        self._speech_lock = threading.Lock()
        self.alive = True
        self._proc: Optional[subprocess.Popen] = None
        self._route_lock = threading.RLock()
        self._hw = ""
        self.pa_source: Optional[str] = None
        self.pa_sink: Optional[str] = None
        self.speaker_selector: Optional[SpeakerSelector] = None
        self.aec: Optional[PulseAudioAEC] = None

    def current_gain(self) -> float:
        """Live mic gain from RuntimeSettings (fallback: initial gain)."""
        if self._gain_getter is not None:
            try:
                return max(1.0, float(self._gain_getter()))
            except Exception:
                pass
        return max(1.0, float(self.gain))

    def start(
        self,
        hw: str,
        mic_hint: str,
        speaker_hint: Optional[str] = None,
        echo_cancellation: bool = True,
        pa_source: Optional[str] = None,
    ) -> bool:
        """Start recording. Returns True on success.

        The launcher owns AEC module loading (i2s_aec_source) and sets
        MIC_SOURCE/TTS_SINK. When pa_source is the AEC source it is used
        directly without loading a second module. Legacy echo_cancellation
        support remains for callers that start MicRecorder directly.
        """
        subprocess.run(["pkill", "-9", "parecord"], capture_output=True)
        subprocess.run(["pkill", "-9", "arecord"], capture_output=True)
        time.sleep(0.3)

        self._hw = hw
        self.pa_source = pa_source or find_pa_source(mic_hint)
        # PipeWire capture at the AEC module's native 48 kHz: 16 kHz stereo
        # parecord against the 48k echo-cancel source leaked TTS echo (~25 dB
        # cancellation instead of ~60 dB, measured live Jan 2 2027). Decimate
        # in software like the ALSA path.
        self._capture_pw_48k = bool(self.pa_source) and (os.getenv("MIC_PW_CAPTURE_16K", "0") != "1")
        if (os.getenv("MIC_BACKEND", "") or "").strip().lower() == "alsa":
            # Pure-ALSA capture (arecord -D plughw:<hw>): bypasses the PipeWire
            # stream machinery whose capture streams intermittently degraded
            # to trickle/burst delivery (live Dec 25 2026). The sink/TTS side
            # stays on PipeWire; MIC_BACKEND=pipewire restores parecord.
            self.pa_source = None
            # The Tegra APE claims any rate but streams at the I2S clock
            # (48 kHz): capture native 48k stereo and decimate in software.
            self._capture_48k_stereo = True
        self.speaker_selector = SpeakerSelector(
            preferred_hint=speaker_hint,
            fallback_hint=mic_hint,
        )
        self.pa_sink = self.speaker_selector.get_sink()

        if self.pa_source:
            preloaded_aec = self.pa_source == AEC_SOURCE_NAME
            if echo_cancellation and self.pa_sink and not preloaded_aec:
                self.aec = PulseAudioAEC(self.pa_source)
                if self.aec.start(self.pa_sink):
                    self.console.print(
                        f"  AEC: [green]WebRTC active[/green] "
                        f"(i2s mic → {_pa_sink_label(self.pa_sink)})"
                    )
                    self.pa_sink = self.aec.sink_name
                else:
                    self.console.print(
                        f"  [yellow]AEC unavailable: {self.aec.last_error}; "
                        "using direct audio[/yellow]"
                    )
            elif preloaded_aec:
                self.console.print(
                    f"  AEC: [green]launcher module[/green] ({self.pa_source} -> {self.pa_sink})"
                )
            else:
                if echo_cancellation:
                    self.console.print("  [yellow]AEC disabled (raw mic)[/yellow]")
                else:
                    self.console.print("  AEC: [yellow]off[/yellow] using raw mic source")
            src_label = self.pa_source.split(".")[-2] if self.pa_source.count(".") >= 2 else self.pa_source
            self.console.print(f"  PA source: {src_label}")
        else:
            self.console.print("  [yellow]PA source not found, using ALSA direct[/yellow]")
            kill_pulseaudio()
            time.sleep(0.5)

        if not self._start_capture():
            if self.aec and self.aec.active:
                self.console.print("  [yellow]AEC capture failed; using direct audio[/yellow]")
                self.aec.stop()
                self.pa_sink = self.speaker_selector.get_sink()
                if not self._start_capture():
                    return False
            else:
                return False

        self._check_capture()
        return True

    def _record_command(self) -> list[str]:
        if self.pa_source:
            source = self.aec.source_name if self.aec and self.aec.active else self.pa_source
            # MIC_CHANNELS=2 (default): capture stereo and downmix to mono in software
            # (avg/loud/delay_sum/left/right). MIC_CHANNELS=1: legacy mono parecord stream,
            # no software conversion.
            return [
                "parecord", "-d", source, "--format=s16le",
                f"--rate={48000 if getattr(self, '_capture_pw_48k', False) else SAMPLE_RATE}",
                f"--channels={self.capture_channels}", "--raw",
            ]
        # Raw hardware capture with true native params (S32_LE 2ch 48k).
        # plughw "accepts" any requested format/rate and then silently
        # streams native S32/48k anyway (live Dec 25 2026: -f S16_LE -r 16000
        # delivered 48 kHz data; the S16 assumption halved+noised every
        # sample). hw:X,0 fails loudly on unsupported params instead.
        return [
            "arecord", "-D", self._hw, "-f", "S32_LE", "-r", "48000",
            "-c", "2", "-t", "raw",
        ]

    def _capture_watchdog(self):
        """Restart capture when the PipeWire stream stalls (no chunks for 5 s).

        Live Dec 25 2026: after sink suspend/resume transitions a long-lived
        parecord stream can be orphaned (node RUNNING, no buffers delivered);
        the mic shows "VAD idle" until the next graph event or a restart.
        A kill+respawn heals it immediately. Quiet audio still produces ~31
        chunks/s, so a 5 s gap means a stalled stream. An orphaned stream can
        also deliver all-zero buffers at full rate: 3 s of strictly zero
        audio (real INMP441 ambient always has nonzero LSBs) triggers the
        same restart.
        """
        wd_ticks = 0
        wd_last_drops = -1
        wd_last_orphans = -1
        wd_last_chunks = int(getattr(self, "_chunk_count", 0))
        wd_trickle_ticks = 0
        while self.alive:
            time.sleep(1.0)
            try:
                # drop-state self-heal (runs every second, logs unconditionally)
                drops = int(getattr(self, "_dropped_chunks", 0))
                orphans = int(getattr(self, "_orphan_drops", 0))
                if wd_last_drops >= 0 and drops - wd_last_drops > 100:
                    # chunks arrive healthy but are dropped: mic left paused
                    self.console.print(
                        f"  [yellow]mic paused unexpectedly ({drops} dropped); auto-resuming[/yellow]"
                    )
                    self.resume()
                if wd_last_orphans >= 0 and orphans - wd_last_orphans > 100:
                    self.console.print(
                        f"  [yellow]mic reader orphaned ({orphans} orphan drops); restarting capture[/yellow]"
                    )
                    with self._route_lock:
                        self._stop_capture()
                        self._start_capture()
                wd_last_drops = drops
                wd_last_orphans = orphans
                # trickle detection: a healthy 16 kHz 32 ms stream delivers
                # ~31 chunks/s. An orphaned one trickles ~1/s -- enough to
                # defeat the no-data/silent checks, nowhere near enough for
                # VAD. Observed live Dec 25 2026 (chunk_age 0.4-1.4 s).
                chunks_now = int(getattr(self, "_chunk_count", 0))
                chunk_rate = chunks_now - wd_last_chunks
                wd_last_chunks = chunks_now
                started_r = getattr(self, "_capture_started_ts", None)
                in_grace = started_r is not None and (time.monotonic() - started_r) < 8.0
                # A busy CPU (VLM decode + Whisper + Piper) can briefly dip
                # delivery below the ~31 chunks/s nominal rate without the
                # stream being dead, so trip only below 15 chunks/s for 3
                # consecutive seconds (a truly orphaned stream trickles ~1/s).
                if not in_grace and chunk_rate < 15:
                    wd_trickle_ticks += 1
                else:
                    wd_trickle_ticks = 0
                if wd_trickle_ticks >= 3:
                    self.console.print(
                        f"  [yellow]mic trickle ({chunk_rate}/s, expect ~31); restarting capture[/yellow]"
                    )
                    audio_debug(f"mic trickle rate={chunk_rate}/s; restarting capture")
                    wd_trickle_ticks = 0
                    with self._route_lock:
                        self._stop_capture()
                        self._start_capture()
                wd_ticks += 1
                if wd_ticks % 5 == 0:
                    # health heartbeat (unconditional: cheap, post-mortem gold)
                    print(
                        "[audio] mic_health listening=%s qsize=%d drops=%d orphans=%d rate=%d/s chunk_age=%.2fs vad_floor=%.5f"
                        % (
                            self.listening.is_set(),
                            self.audio_q.qsize(),
                            drops,
                            orphans,
                            chunk_rate,
                            time.monotonic() - (getattr(self, "_last_chunk_ts", None) or time.monotonic()),
                            getattr(self, "_vad_noise_floor", 0.0),
                        ),
                        flush=True,
                    )
                last = getattr(self, "_last_chunk_ts", None)
                if last is None:
                    continue
                now = time.monotonic()
                # Grace: a fresh capture stream needs ~1.5-3 s before its
                # first buffer arrives; never evaluate (let alone restart)
                # inside that window or we kill every infant stream.
                started = getattr(self, "_capture_started_ts", None)
                if started is not None and (now - started) < 8.0:
                    continue
                stall = now - last
                # Silent-stream check. ALSA (default): only a stream of exact
                # zeros is dead (real ambient always has nonzero LSBs; a quiet
                # room sits at ~4e-5 pre-gain, which is NOT dead -- a fixed rms
                # threshold here false-fired every ~10 s and caused a restart
                # loop + VAD deafness, live Dec 25 2026). The PipeWire backend
                # keeps the dither check via the reader's last-signal timestamp
                # (never the 5 s rms log window, which resets).
                # A dead stream delivers exact zeros (both backends; quiet-room
                # ambient always has nonzero LSBs).
                last_nonzero = getattr(self, "_last_nonzero_ts", None)
                silent = (now - (last_nonzero if last_nonzero is not None else now)) >= 10.0
                silent_max = getattr(self, "_rms_window_max", 0.0)
                healthy_signal = not silent
                if stall < 5.0 and healthy_signal:
                    continue
                self._last_chunk_ts = now  # avoid restart storms
                self._last_nonzero_ts = now
                self._last_signal_ts = now
                kind = "no-data" if stall >= 5.0 else "silent-stream"
                audio_debug(f"mic stall ({kind}) stall={stall:.1f}s rms10s_max={silent_max:.6f}; restarting capture")
                self.console.print(f"  [yellow]mic stalled {stall:.0f}s; restarting capture[/yellow]")
                with self._route_lock:
                    self._stop_capture()
                    ok = self._start_capture()
                if not ok:
                    audio_debug("mic capture restart failed; will retry")
            except Exception as exc:
                audio_debug(f"capture watchdog error: {exc}")

    def _downmix_state(self, delay_samples: Optional[int] = None):
        if self.downmix_mode == "loud":
            return self._channel_selector
        if self.downmix_mode == "delay_sum":
            if delay_samples is None:
                return self._delay_state
            state = self._alsa_delay_state
            if state.delay_samples != delay_samples:
                state.delay_samples = delay_samples
                state.history = None
            return state
        return None

    def _downmix_stereo_bytes(self, raw: bytes) -> bytes:
        """Convert one interleaved s16le stereo chunk to mono s16le."""
        try:
            return stereo_to_mono(
                raw, self.downmix_mode,
                delay_samples=self.delay_samples,
                selector_state=self._downmix_state(),
            )
        except Exception as exc:
            audio_debug(f"stereo downmix failed ({exc}); falling back to left channel")
            usable = len(raw) - (len(raw) % 4)
            if usable <= 0:
                return b""
            arr = np.frombuffer(raw[:usable], dtype=np.int16).reshape(-1, 2)
            return np.ascontiguousarray(arr[:, 0]).tobytes()

    def _alsa_downmix_48k(self, x: np.ndarray) -> np.ndarray:
        """48 kHz stereo float frames -> mono float frames for the ALSA path."""
        if self.capture_channels == 1:
            # Legacy MIC_CHANNELS=1: same behavior as before (hardware (L+R)/2).
            return x.mean(axis=1)
        s16 = np.clip(x * 32768.0, -32768, 32767).astype(np.int16)
        out = stereo_to_mono(
            s16.tobytes(), self.downmix_mode,
            delay_samples=self.delay_samples * 3,
            selector_state=self._downmix_state(self.delay_samples * 3),
        )
        return np.frombuffer(out, dtype=np.int16).astype(np.float32) / 32768.0

    def _start_capture(self) -> bool:
        rec_cmd = self._record_command()
        for attempt in range(3):
            proc = subprocess.Popen(rec_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            time.sleep(0.5)
            if proc.poll() is None:
                self._proc = proc
                self._capture_started_ts = time.monotonic()
                threading.Thread(target=self._reader, args=(proc,), daemon=True).start()
                if not getattr(self, "_watchdog_started", False):
                    self._watchdog_started = True
                    threading.Thread(
                        target=self._capture_watchdog, daemon=True, name="capture-watchdog"
                    ).start()
                return True
            err = proc.stderr.read().decode(errors="replace").strip()
            self.console.print(f"  [red]Mic attempt {attempt+1} failed: {err}[/red]")
            time.sleep(1)
        self._proc = None
        return False

    def _check_capture(self):
        time.sleep(0.5)
        test_chunks = []
        for _ in range(10):
            try:
                test_chunks.append(self.audio_q.get(timeout=0.5))
            except queue.Empty:
                break
        if test_chunks:
            rms = chunk_rms(apply_mic_gain(b"".join(test_chunks), self.current_gain()))
            if rms > 0.003:
                self.console.print("  Mic: [green]✓ live[/green]")
            else:
                self.console.print("  Mic: [yellow]quiet, waiting for speech[/yellow]")
        else:
            running = self._proc is not None and self._proc.poll() is None
            self.console.print(f"  [yellow]Mic: no startup audio; capture running: {running}[/yellow]")

    def _stop_capture(self):
        proc = self._proc
        self._proc = None
        if not proc or proc.poll() is not None:
            return
        try:
            proc.terminate()
            proc.wait(timeout=2)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    def _rebuild_aec_route(self) -> bool:
        with self._route_lock:
            if not self.speaker_selector:
                return False
            physical_sink = self.speaker_selector.get_sink()
            was_listening = self.listening.is_set()
            self.pause()
            self._stop_capture()

            aec_ok = False
            if self.aec and self.pa_source and physical_sink:
                aec_ok = self.aec.start(physical_sink)
            self.pa_sink = self.aec.sink_name if aec_ok else physical_sink

            capture_ok = self._start_capture()
            if not capture_ok and aec_ok:
                self.aec.stop()
                self.pa_sink = physical_sink
                capture_ok = self._start_capture()

            if was_listening:
                self.resume()
            else:
                self.flush()
            return capture_ok

    def get_pa_sink(self) -> Optional[str]:
        with self._route_lock:
            return self.pa_sink

    def _add_aec_state(self, state: dict) -> dict:
        state["aec_enabled"] = bool(self.aec and self.aec.active)
        if self.aec and self.aec.last_error and not self.aec.active:
            state["aec_error"] = self.aec.last_error
        return state

    def speaker_state(self) -> dict:
        if not self.speaker_selector:
            return {"speakers": [], "selected": None, "aec_enabled": False}
        previous_sink = self.speaker_selector.get_sink()
        state = self.speaker_selector.state()
        selected_sink = self.speaker_selector.get_sink()
        if (
            selected_sink
            and previous_sink != selected_sink
            and self.aec
            and self.aec.sink_master != selected_sink
        ):
            self._rebuild_aec_route()
        return self._add_aec_state(state)

    def select_speaker(self, sink_id: str) -> dict:
        if not self.speaker_selector:
            return {
                "speakers": [],
                "selected": None,
                "aec_enabled": False,
                "error": "Speaker routing is not initialized",
            }
        state = self.speaker_selector.select(sink_id)
        if state.get("error"):
            return self._add_aec_state(state)
        if not self._rebuild_aec_route():
            state["error"] = "Could not restart microphone after speaker switch"
        return self._add_aec_state(state)

    def set_speaker_volume(self, volume: int) -> dict:
        if not self.speaker_selector:
            return {
                "speakers": [],
                "selected": None,
                "aec_enabled": False,
                "error": "Speaker routing is not initialized",
            }
        return self._add_aec_state(self.speaker_selector.set_volume(volume))

    def _reader(self, proc: subprocess.Popen):
        self._last_chunk_ts = time.monotonic()
        self._last_nonzero_ts = time.monotonic()
        self._last_signal_ts = time.monotonic()
        self._rms_window_max = 0.0
        self._rms_window_ts = time.monotonic()
        alsa_48k = getattr(self, "_capture_48k_stereo", False)
        pw_48k = (not alsa_48k) and getattr(self, "_capture_pw_48k", False)
        # S32 stereo: 4 B/sample x 2 ch = 8 B per frame; 1536 frames per
        # 512-sample 16k output block = 12288 B (= chunk_samples x 24), independent
        # of the PipeWire stereo capture chunk size (self.chunk_bytes).
        read_n = self.chunk_samples * 3 * self.capture_channels * 2 if (alsa_48k or pw_48k) else self.chunk_bytes
        if alsa_48k or pw_48k:
            # 65-tap Hamming band-pass (300-3700 Hz) + 3:1 decimation.
            # The low-pass-only kernel left room rumble (fan/HVAC, mostly
            # <300 Hz) at the same level as distant speech, so any
            # noise-tracking gate sat right on the user's voice ("loses
            # sensitivity over time", live Dec 25 2026). Standard telephony
            # high-pass removes the rumble and keeps speech intelligible.
            taps = np.arange(65) - 32
            fc1 = 300.0 / 48000.0
            fc2 = 3700.0 / 48000.0
            k = 2 * fc2 * np.sinc(2 * fc2 * taps) - 2 * fc1 * np.sinc(2 * fc1 * taps)
            k = k * np.hamming(65)
            resp = np.abs(np.fft.rfft(k, 4096))
            k = k / resp.max()  # unity passband gain
            self._dec_kernel = k.astype(np.float32)
            self._mono_buf = np.empty(0, dtype=np.float32)
            self._dec_block = 24576  # 16 reads x 1536 samples (0.512 s @ 48k)
            self._dec_overlap = 96    # 3 x kernel half-width; 3-aligned
        while self.alive and proc.poll() is None:
            raw = proc.stdout.read(read_n)
            if not raw:
                if proc.poll() is not None and proc is self._proc:
                    err = proc.stderr.read().decode(errors="replace").strip()
                    if err:
                        self.console.print(f"\n  [red]audio capture died: {err}[/red]")
                break
            if not (alsa_48k or pw_48k) and self.capture_channels == 2:
                # Stereo s16le capture -> software mono downmix before anything
                # downstream (VAD/STT/gain/watchdog) sees the chunk.
                raw = self._downmix_stereo_bytes(raw)
            emit_chunks = [raw]
            if alsa_48k and len(raw) == read_n:
                # 48k stereo -> downmix (stereo_to_mono for MIC_CHANNELS=2, legacy
                # mean for MIC_CHANNELS=1) -> FIR band-pass -> 3:1 decimation ->
                # 512-sample 16k mono chunks. Blocks are emitted as multiple chunks.
                x = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
                x = x.reshape(-1, 2)
                mono = self._alsa_downmix_48k(x)
                self._mono_buf = np.concatenate([self._mono_buf, mono])
                if self._mono_buf.size < self._dec_block:
                    # accumulate; timestamps/rate stay healthy enough that
                    # the 5 s stall check never fires (block fills in ~0.5 s)
                    self._last_chunk_ts = time.monotonic()
                    self._chunk_count = getattr(self, "_chunk_count", 0) + 1
                    continue
                block = self._mono_buf
                ov = self._dec_overlap
                y = np.convolve(block, self._dec_kernel, mode="same")
                core = y[ov:-ov]
                d = np.clip(core[::3] * 32767.0, -32768, 32767).astype(np.int16)
                self._mono_buf = block[-(2 * ov):].copy()
                # split decimated samples into exact 512-sample chunks,
                # carrying any remainder to the next block
                self._emit_buf = np.concatenate([
                    getattr(self, "_emit_buf", np.empty(0, dtype=np.int16)), d
                ])
                n_emit = (self._emit_buf.size // 512) * 512
                emit = self._emit_buf[:n_emit]
                self._emit_buf = self._emit_buf[n_emit:]
                emit_chunks = [emit[i:i + 512].tobytes() for i in range(0, n_emit, 512)]
                if not emit_chunks:
                    self._last_chunk_ts = time.monotonic()
                    continue
            if pw_48k and len(raw) == read_n:
                # PipeWire 48k s16le -> software mono downmix -> same FIR + 3:1
                # decimation as ALSA -> 512-sample 16k mono chunks.
                if self.capture_channels == 2:
                    mono_bytes = self._downmix_stereo_bytes(raw)
                else:
                    mono_bytes = raw
                mono = np.frombuffer(mono_bytes, dtype=np.int16).astype(np.float32) / 32768.0
                self._mono_buf = np.concatenate([self._mono_buf, mono])
                if self._mono_buf.size < self._dec_block:
                    self._last_chunk_ts = time.monotonic()
                    self._chunk_count = getattr(self, "_chunk_count", 0) + 1
                    continue
                block = self._mono_buf
                ov = self._dec_overlap
                y = np.convolve(block, self._dec_kernel, mode="same")
                core = y[ov:-ov]
                d = np.clip(core[::3] * 32767.0, -32768, 32767).astype(np.int16)
                self._mono_buf = block[-(2 * ov):].copy()
                self._emit_buf = np.concatenate([
                    getattr(self, "_emit_buf", np.empty(0, dtype=np.int16)), d
                ])
                n_emit = (self._emit_buf.size // 512) * 512
                emit = self._emit_buf[:n_emit]
                self._emit_buf = self._emit_buf[n_emit:]
                emit_chunks = [emit[i:i + 512].tobytes() for i in range(0, n_emit, 512)]
                if not emit_chunks:
                    self._last_chunk_ts = time.monotonic()
                    continue
            for raw in emit_chunks:
                self._last_chunk_ts = time.monotonic()
                self._chunk_count = getattr(self, "_chunk_count", 0) + 1
                # An orphaned PipeWire stream keeps delivering silent buffers
                # (zeros or LSB dither): track the recent max chunk rms.
                chunk_rms_val = chunk_rms(raw)
                if chunk_rms_val > getattr(self, "_rms_window_max", 0.0):
                    self._rms_window_max = chunk_rms_val
                now_r = time.monotonic()
                if any(raw):
                    self._last_nonzero_ts = now_r
                if chunk_rms_val >= 4e-5:
                    self._last_signal_ts = now_r
                if now_r - getattr(self, "_rms_window_ts", now_r) >= 5.0:
                    audio_debug(
                        f"mic stream rms5s_max={getattr(self, '_rms_window_max', 0.0):.6f}"
                    )
                    self._rms_window_max = 0.0
                    self._rms_window_ts = now_r
                if proc is self._proc and self.listening.is_set():
                    if self._waiting_first_chunk:
                        self._waiting_first_chunk = False
                        audio_debug(f"mic first_chunk_after_resume gain={self.current_gain():.1f} (stream continuous)")
                    # Queue raw chunks; vad_loop normalizes VAD independently and
                    # applies the live STT gain to the utterance buffer only.
                    self.audio_q.put(raw)
                elif proc is self._proc:
                    self._dropped_chunks += 1
                else:
                    # reader still alive but _proc was replaced/stopped: orphan
                    self._orphan_drops = getattr(self, "_orphan_drops", 0) + 1

    def flush(self):
        while not self.audio_q.empty():
            try:
                self.audio_q.get_nowait()
            except queue.Empty:
                break

    def mark_speech(self, active: bool) -> None:
        with self._speech_lock:
            if active:
                self.speech_active.set()
            else:
                self.speech_active.clear()

    def pause_if_quiet(self) -> bool:
        """Atomically pause only if VAD is not mid-phrase (prevents presence cutting speech)."""
        with self._speech_lock:
            if self.speech_active.is_set():
                return False
            self.pause()
            return True

    def pause(self):
        """Stop queuing audio and drain the buffer."""
        self._paused_at = time.monotonic()
        qsize = self.audio_q.qsize()
        self.listening.clear()
        self.flush()
        audio_debug(f"mic pause q_before={qsize} proc_alive={bool(self._proc and self._proc.poll() is None)}")

    def resume(self):
        """Drain any stale audio and resume queuing."""
        qsize = self.audio_q.qsize()
        paused_for = (time.monotonic() - self._paused_at) if self._paused_at else 0.0
        dropped = self._dropped_chunks
        self.flush()
        self.listening.set()
        self._waiting_first_chunk = True
        self._dropped_chunks = 0
        audio_debug(
            f"mic resume paused_for={paused_for:.2f}s q_before={qsize} dropped_while_paused={dropped} "
            f"proc_alive={bool(self._proc and self._proc.poll() is None)}"
        )

    def stop(self):
        self.alive = False
        self.speech_active.clear()
        with self._route_lock:
            self._stop_capture()
            if self.aec:
                self.aec.stop()


# ── VAD loop ──────────────────────────────────────────────────────

def vad_loop(
    mic: MicRecorder,
    console: Console,
    vad_cfg: Optional[VADConfig] = None,
    silero: Optional[SileroVAD] = None,
    on_speech_start: Optional[Callable[[], None]] = None,
    on_utterance_rejected: Optional[Callable[[float, float], None]] = None,
    is_muted: Optional[Callable[[], bool]] = None,
    is_song_playing: Optional[Callable[[], bool]] = None,
    gain_getter: Optional[Callable[[], float]] = None,
    vad_gain: Optional[float] = None,
    leds=None,
) -> Iterator[SpeechSegment]:
    """Yields SpeechSegment each time a complete utterance is detected.

    Uses Silero VAD for speech detection with RMS as a cheap pre-filter
    to skip dead silence without invoking the model. The mic is never
    paused between turns: VAD keeps running on its own thread while a turn
    is processed so speech during THINKING/SPEAKING can trigger barge-in.
    """
    if silero is None:
        raise RuntimeError("Silero VAD is required (installed with faster-whisper)")

    cfg = vad_cfg or VADConfig()
    chunk_ms = cfg.chunk_ms
    silence_chunks = int(cfg.silence_duration_ms / chunk_ms)
    lookback_chunks = int(cfg.lookback_ms / chunk_ms)
    max_chunks = int(cfg.max_speech_secs * 1000 / chunk_ms)

    silero_thresh = cfg.silero_threshold
    rms_silence_floor = min(0.002, cfg.min_utterance_rms)
    # Adaptive noise floor (EMA of non-speech chunk rms). At MIC_GAIN=30 the
    # room ambient (~0.003-0.005 post-gain) sits above the fixed floor, so
    # Silero was consulted on every noise chunk and periodically classified
    # fan/room noise as speech: false "не расслышал" triggers plus speech
    # segments glued together by noise bridges (8+ s mega-segments that STT
    # could not transcribe -- the "deaf until I speak directly" effect, live
    # Dec 25 2026). Gate at 1.5x the tracked envelope before Silero.
    noise_floor = rms_silence_floor

    # VAD always sees a fixed normalization (default 30x, independent of the
    # live STT mic_gain slider); changing UI mic gain cannot retune VAD/energy
    # thresholds. STT audio uses the runtime gain (5..30).
    try:
        vad_gain_val = float(vad_gain) if vad_gain is not None else float(os.getenv("MIC_VAD_GAIN", "30.0"))
    except (TypeError, ValueError):
        vad_gain_val = 30.0
    try:
        led_level_scale = float(os.getenv("LED_LEVEL_SCALE", "40"))
    except (TypeError, ValueError):
        led_level_scale = 40.0
    _song_barge_enabled = (os.getenv("SONG_BARGE_IN", "0") or "0").strip().lower() in ("1", "true", "yes", "on")
    try:
        _song_barge_rms = float(os.getenv("SONG_BARGE_RMS_THRESHOLD", "0.02"))
    except (TypeError, ValueError):
        _song_barge_rms = 0.02
    try:
        _song_barge_ms = int(float(os.getenv("SONG_BARGE_MS", "350")))
    except (TypeError, ValueError):
        _song_barge_ms = 350
    _song_barged = False
    _song_sustain = 0
    _song_monitor_chunks = 0
    stt_gain_getter = gain_getter or (lambda: mic.current_gain())

    lookback: deque[bytes] = deque(maxlen=lookback_chunks)
    speech_raw: list[bytes] = []
    speech_stt: list[bytes] = []
    is_speaking = False
    silence_count = 0
    speech_start_t: float = 0.0

    while mic.alive:
        try:
            raw = mic.audio_q.get(timeout=0.1)
        except queue.Empty:
            continue

        # UI "Mute mic" (the broadcaster's push-to-talk flag): while muted the
        # audio is discarded and any in-progress segment is dropped, so no
        # utterance, STT call or barge-in can happen.
        if is_muted is not None:
            try:
                muted = bool(is_muted())
            except Exception:
                muted = False
            if muted:
                if is_speaking:
                    is_speaking = False
                    speech_raw = []
                    speech_stt = []
                    silence_count = 0
                    lookback.clear()
                    mic.mark_speech(False)
                    try:
                        silero.reset()
                    except Exception:
                        pass
                continue

        vad_raw = apply_mic_gain(raw, vad_gain_val)
        rms = chunk_rms(vad_raw)
        # Song playback: pause Silero (baseline) so the song cannot self-trigger
        # or barge itself in. Optional RMS monitor (SONG_BARGE_IN=1, AEC only)
        # watches chunk RMS and latches a barge-in with pre-roll preserved.
        _song_now = False
        if is_song_playing is not None:
            try:
                _song_now = bool(is_song_playing())
            except Exception:
                _song_now = False
        if not _song_now:
            _song_barged = False
            _song_sustain = 0
        elif not _song_barged:
            if not _song_barge_enabled:
                if is_speaking:
                    is_speaking = False
                    speech_raw = []
                    speech_stt = []
                    silence_count = 0
                    lookback.clear()
                    mic.mark_speech(False)
                    try:
                        silero.reset()
                    except Exception:
                        pass
                continue
            _song_monitor_chunks += 1
            lookback.append(raw)
            if _song_monitor_chunks % 32 == 0:
                audio_debug(f"song barge monitor rms={rms:.4f} thr={_song_barge_rms}")
            if rms >= _song_barge_rms:
                _song_sustain += 1
                if _song_sustain * chunk_ms >= _song_barge_ms:
                    _song_barged = True
                    _song_sustain = 0
                    is_speaking = True
                    speech_start_t = time.monotonic()
                    speech_raw = list(lookback)
                    try:
                        g0 = float(stt_gain_getter())
                    except Exception:
                        g0 = float(mic.current_gain())
                    speech_stt = [apply_mic_gain(c, g0) for c in lookback]
                    lookback.clear()
                    mic.mark_speech(True)
                    audio_debug(f"song barge-in rms={rms:.4f} preroll_chunks={len(speech_raw)}")
                    if on_speech_start is not None:
                        try:
                            on_speech_start()
                        except Exception as exc:
                            audio_debug(f"on_speech_start error: {exc}")
                    speech_raw.append(raw)
                    speech_stt.append(apply_mic_gain(raw, g0))
            else:
                _song_sustain = 0
            continue
        if leds is not None:
            try:
                if getattr(leds, "state", None) == "HEARING":
                    leds.set_audio_level(min(1.0, max(0.0, rms * led_level_scale)))
            except Exception:
                pass
        # Hysteresis: STARTING a segment uses the adaptive gate (1.25x the
        # tracked noise envelope) to block noise false-starts; CONTINUING a
        # segment uses the low base floor so quiet mid-sentence words are
        # never treated as silence. With a single 1.5x gate, quiet onsets
        # were blocked ("must speak loud") and sentences split mid-phrase
        # (live Dec 25 2026).
        # hard cap: loud transient chunks (e.g. an arecord restart pop) used
        # to ratchet the tracked floor up to the old 0.0045 cap, which then
        # blocked normal-distance speech. Clamp the floor to 0.002 so the
        # start gate never exceeds 0.0025 (normal-distance speech onsets are
        # ~0.004-0.012 post-gain).
        noise_floor = min(noise_floor, 0.002)
        start_gate = min(max(rms_silence_floor, 1.25 * noise_floor), 0.0025)
        effective_floor = rms_silence_floor if is_speaking else start_gate
        try:
            mic._vad_noise_floor = noise_floor
        except Exception:
            pass

        if rms < effective_floor:
            is_speech = False
            if not is_speaking:
                # quiet chunk: fold into the adaptive noise envelope
                noise_floor = 0.98 * noise_floor + 0.02 * max(rms, rms_silence_floor)
        else:
            is_speech = silero(vad_raw) > silero_thresh
            if not is_speech and not is_speaking:
                # above the floor but Silero says not speech: it is noise
                noise_floor = 0.9 * noise_floor + 0.1 * rms

        if is_speech:
            silence_count = 0
            if not is_speaking:
                is_speaking = True
                speech_start_t = time.monotonic()
                speech_raw = list(lookback)
                try:
                    g0 = float(stt_gain_getter())
                except Exception:
                    g0 = float(mic.current_gain())
                speech_stt = [apply_mic_gain(c, g0) for c in lookback]
                mic.mark_speech(True)
                audio_debug(f"vad speech_start lookback_chunks={len(lookback)} rms={rms:.4f}")
                if on_speech_start is not None:
                    try:
                        on_speech_start()
                    except Exception as exc:
                        audio_debug(f"on_speech_start error: {exc}")
                sys.stdout.write("  🎤 Listening...\r")
                sys.stdout.flush()
            speech_raw.append(raw)
            try:
                g_now = float(stt_gain_getter())
            except Exception:
                g_now = float(mic.current_gain())
            speech_stt.append(apply_mic_gain(raw, g_now))
            if len(speech_raw) < max_chunks:
                continue
        else:
            if is_speaking:
                speech_raw.append(raw)
                try:
                    g_sil = float(stt_gain_getter())
                except Exception:
                    g_sil = float(mic.current_gain())
                speech_stt.append(apply_mic_gain(raw, g_sil))
                silence_count += 1
                if silence_count < silence_chunks:
                    continue
            else:
                lookback.append(raw)
                continue

        is_speaking = False
        mic.mark_speech(False)
        captured = speech_raw
        captured_stt = speech_stt
        speech_raw = []
        speech_stt = []
        silence_count = 0
        lookback.clear()
        speech_end_t = time.monotonic()

        silero.reset()

        dur_s = len(captured) * chunk_ms / 1000
        raw_audio = b"".join(captured)
        cap_rms = chunk_rms(apply_mic_gain(raw_audio, vad_gain_val))
        stt_audio = b"".join(captured_stt)
        stt_rms = chunk_rms(stt_audio)
        audio_debug(
            f"vad speech_end dur={dur_s:.2f}s rms={cap_rms:.4f} chunks={len(captured)} "
            f"max_rms={max((chunk_rms(c) for c in captured), default=0.0):.4f}"
        )

        sys.stdout.write("                              \r")
        sys.stdout.flush()

        if dur_s < cfg.min_utterance_secs or cap_rms < cfg.min_utterance_rms:
            audio_debug(f"vad reject dur={dur_s:.2f}s rms={cap_rms:.4f} floors=({cfg.min_utterance_secs}, {cfg.min_utterance_rms})")
            console.print(f"[dim]  (noise: {dur_s:.1f}s, rms={cap_rms:.4f})[/dim]")
            if on_utterance_rejected is not None:
                try:
                    on_utterance_rejected(dur_s, cap_rms)
                except Exception as exc:
                    audio_debug(f"on_utterance_rejected error: {exc}")
            continue

        audio_np = np.frombuffer(stt_audio, dtype=np.int16).astype(np.float32) / 32768.0

        yield SpeechSegment(
            audio=audio_np,
            raw_chunks=captured,
            duration=dur_s,
            rms=stt_rms,
            start_time=speech_start_t,
            end_time=speech_end_t,
        )


# ── LLM streaming with TTS ───────────────────────────────────────

def stream_and_speak(
    llm,
    tts_obj,
    prompt: str,
    system_prompt: str,
    pa_sink: Optional[str] = None,
    images_b64: Optional[list[str]] = None,
    few_shot: Optional[list[dict]] = None,
    first_chunk_words: int = 3,
    max_chunk_words: int = 8,
) -> tuple[str, float, Optional[float]]:
    """Stream LLM response while chunking text to TTS for real-time playback.

    Returns (full_response, elapsed_seconds, time_to_first_token).
    """
    tts_q = None
    tts_thread = None
    if tts_obj:
        tts_q = queue.Queue()
        tts_thread = threading.Thread(
            target=tts_player, args=(tts_obj, tts_q, pa_sink), daemon=True,
        )
        tts_thread.start()

    full_resp = ""
    tts_buf = ""
    first_tts_sent = False
    t_llm = time.perf_counter()
    ttft = None

    for chunk_data in llm.generate_stream(
        prompt=prompt, system_prompt=system_prompt,
        images_b64=images_b64, few_shot=few_shot,
    ):
        content, meta = chunk_data if isinstance(chunk_data, tuple) else (chunk_data, {})
        if content:
            if ttft is None:
                ttft = time.perf_counter() - t_llm
            sys.stdout.write(content)
            sys.stdout.flush()
            full_resp += content

            if tts_q is not None:
                tts_buf += content
                words = len(tts_buf.split())
                limit = first_chunk_words if not first_tts_sent else max_chunk_words
                hit_break = any(c in content for c in TTS_BREAKS) and words >= 2
                if hit_break or words >= limit:
                    tts_q.put(tts_buf.strip())
                    tts_buf = ""
                    first_tts_sent = True

    dt_llm = time.perf_counter() - t_llm

    if tts_q is not None:
        if tts_buf.strip():
            tts_q.put(tts_buf.strip())
        tts_q.put(None)
        tts_thread.join()

    return full_resp, dt_llm, ttft
