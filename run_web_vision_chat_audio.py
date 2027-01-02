#!/usr/bin/env python3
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

"""
Minimal Web Vision Chat with mic input + STT (optional Russian mode).

Mic -> Silero VAD -> faster-whisper STT -> VLM (Cosmos Reason2) with camera
frames -> (optional en->ru translation) -> Web UI -> (optional Piper TTS).

Russian "translation sandwich" (ASSISTANT_LANG=ru):
  RU speech --Whisper translate--> EN transcript (UI/log, single STT pass)
            -> Cosmos VLM -> EN answer
            --CT2 en->ru----------> RU answer (UI + Piper TTS)

Environment variables:
  ASSISTANT_LANG   en (default) | ru  - enables sandwich + ru defaults
  STT_MODEL        faster-whisper model (default: small in ru, base.en in en)
  STT_LANG         Whisper language (default: ru in ru, en in en)
  CT2_EN_RU_DIR    CT2 en->ru model dir (default ~/models/ct2/opus-mt-en-ru)
  ENABLE_TTS       1 to speak answers via Piper (default 0)
  PIPER_VOICE      voice name in voices/ without .onnx (default ru_RU-dmitri-medium)
  TTS_SINK         optional paplay --device sink override
  MEMORY_DB        SQLite memory path (default ~/golova-memory.db; 0/off disables)
  MEMORY_SUMMARY_INTERVAL_SECS  rolling day summary interval (default 3600)
  ENABLE_PRESENCE  1 to start face presence trigger/auto-enrollment (default 1; 0 reverts to VAD-only)
  PRESENCE_SUSTAINED_SECS, PRESENCE_ABSENT_RESET_SECS, PRESENCE_POLL_SECS  presence timing
  SILENT_TIMEOUT_SECS (12.0), MAX_FOLLOW_UPS (1)  silent-person re-engagement after greeting
  FACTS_ENABLED    1 to store/extract context facts and inject them into the prompt (0 reverts)
  FACE_MATCH_THRESHOLD, VOICE_MATCH_THRESHOLD, VOICE_ENROLL_MIN_DURATION  A2 recognition tuning
  GOLOVA_MODELS_DIR / FACE_DETECTOR_MODEL / FACE_EMBEDDER_MODEL / VOICE_EMBEDDER_MODEL  ONNX paths
"""

import argparse
import json
import os
import queue
import collections
import difflib
import re
import signal
import sys
import threading
import subprocess
import time
from pathlib import Path

import numpy as np
from rich.console import Console

sys.path.insert(0, str(Path(__file__).parent))

from app.audio import find_alsa_device
from app.camera import Camera
from app.config import VADConfig
from app.llm import LLM
from app.amp_mute import AmpMute, AmpMuteUnavailable
from app.leds import LedsUnavailable, StatusLed, led_state_for_pipeline_state
from app.control import ControlPlane, detect_active_vlm_profile
from app.memory import HOST_FEW_SHOT_RU, MemoryStore, SummaryWorker, _detect_recall_mode, few_shot_enabled
from app.conversation import ConversationHistory
from app.prompts import get_prompt_pack
from app.tools import TOOLS, execute_tool, infer_forced_tool, is_meta_self_intent, is_sing_intent, is_vision_intent, parse_volume_request, run_tool_loop, tools_for_names
from app.runtime_settings import RuntimeSettings
# ── Self-echo (STT catching the bot's own TTS) filter ────────────
_RECENT_SPOKEN = collections.deque(maxlen=64)
_RECENT_SPOKEN_LOCK = threading.Lock()


def _normalize_echo_text(text: str) -> str:
    t = (text or "").lower().replace("ё", "е")
    return " ".join(re.findall(r"[a-zа-я0-9]+", t))


def _record_spoken_text(text: str) -> None:
    norm = _normalize_echo_text(text)
    if not norm:
        return
    now = time.monotonic()
    with _RECENT_SPOKEN_LOCK:
        _RECENT_SPOKEN.append((now, norm))
        while _RECENT_SPOKEN and now - _RECENT_SPOKEN[0][0] > 60.0:
            _RECENT_SPOKEN.popleft()


def _is_self_echo(text: str, max_age: float = 25.0) -> bool:
    nt = _normalize_echo_text(text)
    if len(nt) < 3:
        return False
    now = time.monotonic()
    with _RECENT_SPOKEN_LOCK:
        items = [(ts, s) for ts, s in _RECENT_SPOKEN if now - ts <= max_age]
    if not items:
        return False
    spoken = " ".join(s for _ts, s in items)
    in_playback = any(now - ts <= 4.0 for ts, _s in items)
    if nt in spoken:
        return True
    words = [w for w in nt.split() if len(w) >= 2]
    if not words:
        return False
    spoken_words = list(set(spoken.split()))
    matched = 0
    for w in words:
        hit = w in spoken_words
        if not hit:
            for sw in spoken_words:
                if abs(len(sw) - len(w)) > 3:
                    continue
                ratio = difflib.SequenceMatcher(None, w, sw).ratio()
                if ratio >= 0.75 or (in_playback and len(w) >= 4 and ratio >= 0.5):
                    hit = True
                    break
        if hit:
            matched += 1
    cov = matched / float(len(words))
    if in_playback and cov >= 0.5:
        return True
    return cov >= 0.8


from app.pipeline import (
    PipelineState, PipelineStateMachine, TurnControl, SAMPLE_RATE, MicRecorder,
    ThinkingFiller, audio_debug, ensure_thinking_filler, find_pa_source,
    load_silero, vad_loop, warmup_stt,
)
from app.presence import (
    HOST_PERSONA,
    HOST_PERSONA_RU,
    PresenceLoop,
    RuntimeState,
    learn_context_fact,
    learn_person_name,
)
from app.recognition import FaceRecognizer, VoiceEmbedder
from app.stt import STT, resolve_stt_config
from app.streaming import StreamingRuPipeline, sanitize_assistant_text
from app.translate import tr_en2ru, tr_en2ru_safe  # re-exported for tests
from app.web import Broadcaster, platform_names, start_web_server

console = Console()

FILLERS_RU = {"это", "ну", "эм", "аа", "а", "да", "нет", "спасибо"}
FILLERS_EN = {"um", "uh", "hmm", "mm", "ah", "oh", "eh", "yeah", "yes", "no", "thanks", "thank", "you", "ok", "okay"}


def is_meaningful(text: str, lang: str = "en") -> bool:
    """Drop filler-only/empty utterances; keep any question or meaningful word."""
    text = (text or "").strip()
    if not text:
        return False
    if "?" in text:
        return True
    words = []
    for token in text.split():
        cleaned = token.strip(".,!;:—-").lower()
        if not cleaned:
            continue
        if cleaned in FILLERS_EN or cleaned in FILLERS_RU:
            continue
        words.append(cleaned)
    # Single non-filler words are meaningful ("Britain", "Stop"); the VAD already
    # gates duration/RMS and dropped utterances are logged, not silently discarded.
    return len(words) >= 1


def frame_broadcast(cam, broadcaster, fps=10.0):
    interval = 1.0 / fps
    # Never exit on a transient camera-unhealthy window: reconfigure() briefly
    # stops/restarts the capture thread and health_check() is False meanwhile.
    while True:
        if cam.health_check():
            b64 = cam.read_live()
            if b64:
                broadcaster.send({"type": "frame", "data": b64})
        time.sleep(interval)


def capture_one_frame(cam):
    frame = cam.read_live()
    return frame


_FOLLOWUP_RE = re.compile(
    r"(?:^|\b)(?:а\s+)?(?:подробнее|поподробнее|ещ[её]|дальше|продолжай|почему|зачем|"
    r"как\s+именно|а\s+что|что\s+ещ[её]|и\s+что|tell\s+me\s+more|more\s+details|"
    r"why|how\s+so|continue|go\s+on)(?:\b|$)",
    re.IGNORECASE,
)


def is_followup_question(text: str, has_history: bool = False) -> bool:
    """Short conversational follow-up (no new camera question): keep last image in history only."""
    if not has_history:
        return False
    clean = " ".join((text or "").strip().lower().replace("ё", "е").split())
    if not clean:
        return False
    if len(clean.split()) > 6:
        return False
    return bool(_FOLLOWUP_RE.search(clean))


def resolve_mic_input():
    """Resolve (card, device, mic_hint) for MicRecorder.

    Order: MIC_SOURCE env (launcher AEC route: i2s_aec_source when
    AEC_ENABLED=1, raw I2S source when AEC_ENABLED=0) -> MIC_HINT env
    (ALSA name or PipeWire source hint) -> i2s_mic PipeWire source (I2S
    40-pin mic) -> USB Audio -> any ALSA capture card (APE/platform-sound)
    with a PipeWire source -> PipeWire default source.
    Returns None only when no input exists at all.
    """
    mic_source = (os.getenv("MIC_SOURCE", "") or "").strip()
    if mic_source:
        return 1, 0, mic_source
    hint = (os.getenv("MIC_HINT", "") or "").strip()
    if hint:
        result = find_alsa_device(name_hint=hint)
        if result:
            card, dev, _name = result
            pa_hint = (os.getenv("MIC_PA_HINT", "") or "").strip() or hint
            return card, dev, pa_hint
        if find_pa_source(hint):
            return 1, 0, hint
    if find_pa_source("i2s_mic"):
        return 1, 0, "i2s_mic"
    result = find_alsa_device(name_hint="USB Audio")
    if result:
        card, dev, name = result
        return card, dev, name
    for alsa_hint in ("APE", "platform-sound", "HDA"):
        result = find_alsa_device(name_hint=alsa_hint)
        if result:
            card, dev, name = result
            for pa_hint in ("platform-sound", "analog", name):
                if find_pa_source(pa_hint):
                    return card, dev, pa_hint
            return card, dev, name
    for pa_hint in ("platform-sound", "analog"):
        if find_pa_source(pa_hint):
            return 1, 0, pa_hint
    return None


def _pactl_sink_descriptions() -> dict:
    """Human-readable Description per PulseAudio/PipeWire sink id."""
    try:
        r = subprocess.run(["pactl", "list", "sinks"], capture_output=True, text=True, timeout=3)
    except Exception:
        return {}
    out, cur = {}, None
    for line in r.stdout.splitlines():
        s = line.strip()
        if s.startswith("Name:"):
            cur = s.split(":", 1)[1].strip()
        elif s.startswith("Description:") and cur:
            out[cur] = s.split(":", 1)[1].strip()
    return out


def _i2s2_overlay_active() -> bool:
    """True when the 4-pin I2S2 header pinmux overlay (incl. pin 38) is applied."""
    return os.path.exists(
        "/proc/device-tree/bus@0/pinmux@2430000/exp-header-pinmux/hdr40-pin38"
    )


def _ui_speaker_label(sink_id: str, default_label: str) -> str:
    """Show the APE platform-sound sink as the 40-pin I2S2 DAC when routed there."""
    if _i2s2_overlay_active() and (
        "platform-sound" in sink_id or sink_id == "i2s_out"
    ):
        return "I2S2 DAC"
    return default_label


def _apply_ui_speaker_labels(state: dict) -> dict:
    """Relabel sink entries consistently (I2S2 DAC instead of Jetson Audio)."""
    state = dict(state)
    speakers = list(state.get("speakers") or [])
    if speakers:
        desc = _pactl_sink_descriptions()
        enriched = []
        for sp in speakers:
            item = dict(sp)
            sid = str(item.get("id") or "")
            label = desc.get(sid) or item.get("label") or sid
            item["label"] = _ui_speaker_label(sid, label)
            enriched.append(item)
        state["speakers"] = enriched
    return state


def _speaker_state_for_ui(mic, tts) -> dict:
    """Speaker selector state: real descriptions, or always at least one output entry."""
    try:
        state = dict(mic.speaker_state())
    except Exception as exc:
        state = {"speakers": [], "selected": None, "error": str(exc)}
    if state.get("speakers"):
        return _apply_ui_speaker_labels(state)
    tts_sink = getattr(tts, "sink", None) if tts is not None else None
    if tts_sink:
        low = tts_sink.lower()
        label = "Stub output (null sink)" if ("null" in low or "stub" in low) else f"Default output ({tts_sink})"
        rid = tts_sink
    else:
        try:
            default_sink = subprocess.run(
                ["pactl", "get-default-sink"], capture_output=True, text=True, timeout=3
            ).stdout.strip()
        except Exception:
            default_sink = ""
        desc = _pactl_sink_descriptions()
        if default_sink:
            rid = default_sink
            label = desc.get(default_sink, default_sink)
        else:
            rid = "default"
            label = "Default output"
    state["speakers"] = [{"id": rid, "label": _ui_speaker_label(rid, label)}]
    state["selected"] = rid
    return state


def _select_speaker_for_ui(mic, sink_id: str) -> dict:
    """Select output and return UI-labelled speaker state (no Jetson Audio flash)."""
    return _apply_ui_speaker_labels(mic.select_speaker(sink_id))


def _set_speaker_volume_for_ui(mic, volume: int) -> dict:
    """Set volume and return UI-labelled speaker state (no Jetson Audio flash)."""
    return _apply_ui_speaker_labels(mic.set_speaker_volume(volume))


def _audio_debug_on() -> bool:
    return os.getenv("AUDIO_DEBUG", "0").strip().lower() in ("1", "true", "yes", "on")


def _dump_debug_audio(audio, label: str) -> None:
    """AUDIO_DEBUG diagnostics: log segment RMS/peak and save a WAV for offline inspection."""
    if not _audio_debug_on():
        return
    try:
        import wave
        arr = np.asarray(audio, dtype=np.float32).reshape(-1)
        rms = float(np.sqrt(np.mean(arr * arr))) if arr.size else 0.0
        peak = float(np.max(np.abs(arr))) if arr.size else 0.0
        d = "/tmp/golova_audio_debug"
        os.makedirs(d, exist_ok=True)
        ts = time.strftime("%H%M%S")
        path = os.path.join(d, f"{ts}_{label}.wav")
        with wave.open(path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes((np.clip(arr, -1.0, 1.0) * 32767).astype(np.int16).tobytes())
        print(
            f"[audio-debug] {label} dur={arr.size / SAMPLE_RATE:.2f}s rms={rms:.4f} "
            f"peak={peak:.4f} -> {path}",
            flush=True,
        )
    except Exception as e:
        print(f"[audio-debug] dump error: {e}", flush=True)


def _segment_stats(audio) -> tuple:
    try:
        arr = np.asarray(audio, dtype=np.float32).reshape(-1)
        rms = float(np.sqrt(np.mean(arr * arr))) if arr.size else 0.0
        peak = float(np.max(np.abs(arr))) if arr.size else 0.0
        return round(arr.size / SAMPLE_RATE, 2), round(rms, 4), round(peak, 4)
    except Exception:
        return 0.0, 0.0, 0.0


def open_memory_from_env():
    """Open the SQLite memory store unless disabled via MEMORY_DB=0/off."""
    raw = os.getenv("MEMORY_DB")
    if raw is None:
        db_path = "~/golova-memory.db"
    else:
        raw = raw.strip()
        if not raw or raw.lower() in ("0", "off", "false", "no", "none"):
            return None
        db_path = raw
    try:
        mem = MemoryStore(os.path.expanduser(db_path))
        mem.checkpoint()
        st = mem.stats()
        print(
            f"[mem] db={st['db_path']} events={st['events']} "
            f"summaries={st['summaries']} persons={st['persons']}"
        )
        return mem
    except Exception as e:
        print(f"[mem] disabled: {e}")
        return None


def _norm_for_stt(audio):
    """Scale quiet utterances up to a healthy peak before Whisper.

    The INMP441 path delivers normal-distance speech at ~0.003-0.01 post-gain
    rms; Whisper's greedy decode (beam_size=1) returns empty on the quiet
    end of that range even though the audio is clean. Gently scale anything
    below a 0.25 peak up to it. Loud audio is left untouched.
    """
    a = np.asarray(audio, dtype=np.float32)
    if a.size == 0:
        return a
    peak = float(np.abs(a).max())
    if 1e-5 < peak < 0.25:
        a = a * (0.25 / peak)
    return a


def _iter_llm_stream_cancellable(llm, question, system_prompt, frame, cancel_event, on_thread=None, few_shot=None):
    """Yield llm.generate_stream() items while allowing barge-in to abandon a
    blocked generator promptly. The generator runs in a daemon worker; on
    cancel the consumer stops immediately (worker exits at its next yield)."""
    items: queue.Queue = queue.Queue()

    def _worker():
        try:
            kwargs = {
                "system_prompt": system_prompt,
                "images_b64": [frame] if frame else None,
            }
            if few_shot is not None:
                kwargs["few_shot"] = few_shot
            for item in llm.generate_stream(question, **kwargs):
                if cancel_event is not None and cancel_event.is_set():
                    return
                items.put(("item", item))
        except Exception as exc:
            items.put(("error", exc))
        finally:
            items.put(("end", None))

    worker = threading.Thread(target=_worker, daemon=True, name="llm-stream")
    worker.start()
    if on_thread is not None:
        try:
            on_thread(worker)
        except Exception:
            pass
    cancelled = False
    try:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                break
            try:
                kind, payload = items.get(timeout=0.05)
            except queue.Empty:
                if not worker.is_alive():
                    break
                continue
            if kind == "end":
                break
            if kind == "error":
                raise payload
            yield payload
    finally:
        if not cancelled and not (cancel_event is not None and cancel_event.is_set()):
            worker.join(timeout=1.0)
        else:
            worker.join(timeout=0.05)


def _iter_tool_loop_cancellable(
    llm, messages, tools, execute_fn, cancel_event,
    on_thread=None, max_tool_rounds=3, forced_tool=None,
):
    """Run run_tool_loop in a daemon worker and queue content/tool/final events.

    Yields ("content", text), ("tool", record), ("final", meta) or raises errors;
    allows barge-in to abandon a blocked stream promptly.
    """
    items: queue.Queue = queue.Queue()

    def _worker():
        try:
            def on_content(text):
                if cancel_event is not None and cancel_event.is_set():
                    return
                items.put(("content", text))

            def on_tool_call(rec):
                if cancel_event is not None and cancel_event.is_set():
                    return
                items.put(("tool", rec))

            allowed_names = {
                (t.get("function") or {}).get("name") for t in (tools or [])
            }
            choice_state = {"first": True}

            def _stream_step(msgs, tls):
                tc = "auto"
                if choice_state["first"] and tls and forced_tool in allowed_names:
                    tc = {"type": "function", "function": {"name": forced_tool}}
                choice_state["first"] = False
                return llm.generate_stream_messages(msgs, tools=tls, tool_choice=tc)

            final_text, final_meta, _records = run_tool_loop(
                _stream_step,
                messages, tools, execute_fn,
                max_tool_rounds=max_tool_rounds,
                on_content=on_content,
                on_tool_call=on_tool_call,
                buffer_first_content=bool(forced_tool),
            )
            if not (cancel_event is not None and cancel_event.is_set()):
                items.put(("final", {"final_text": final_text, "meta": final_meta}))
        except Exception as exc:
            items.put(("error", exc))
        finally:
            items.put(("end", None))

    worker = threading.Thread(target=_worker, daemon=True, name="llm-tool-loop")
    worker.start()
    if on_thread is not None:
        try:
            on_thread(worker)
        except Exception:
            pass
    cancelled = False
    try:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                break
            try:
                kind, payload = items.get(timeout=0.05)
            except queue.Empty:
                if not worker.is_alive():
                    break
                continue
            if kind == "end":
                break
            if kind == "error":
                raise payload
            yield kind, payload
    finally:
        if not cancelled and not (cancel_event is not None and cancel_event.is_set()):
            worker.join(timeout=1.0)
        else:
            worker.join(timeout=0.05)


def process_utterance(
    audio,
    *,
    stt,
    llm,
    cam,
    broadcaster,
    console=console,
    ru_mode=False,
    direct_ru=False,
    tts=None,
    memory=None,
    runtime_state=None,
    voice_embedder=None,
    pipeline_busy=None,
    voice_enroll_min_duration=None,
    state_machine=None,
    turn_control=None,
    filler=None,
    barge_in_event=None,
    leds=None,
    conversation=None,
    text_input=None,
    song_playing=None,
    song_generating=None,
):
    """Run one utterance through STT -> VLM -> (translation) -> UI -> TTS.

    State machine: STT -> THINKING (thinking filler) -> SPEAKING (first TTS).
    The mic is never paused here; VAD keeps running so barge-in can cancel
    filler/TTS/streaming via turn_control and transition to LISTENING_UTTERANCE.
    Sends done with interrupted: true and partial en/ru when barge-in wins.
    """
    t0 = time.perf_counter()
    direct = bool(ru_mode and direct_ru)
    sm = state_machine
    tc = turn_control
    if barge_in_event is not None:
        barge_in_event.clear()
    if sm is not None:
        if sm.state == PipelineState.IDLE:
            sm.transition(PipelineState.LISTENING_UTTERANCE)
        if sm.state in (PipelineState.LISTENING_UTTERANCE, PipelineState.IDLE):
            sm.transition(PipelineState.STT)
    elif pipeline_busy is not None:
        pipeline_busy.set()
    if tc is not None and tts is not None:
        tc.attach_tts(tts)

    def _cancelled() -> bool:
        if tc is not None and tc.cancelled:
            return True
        if barge_in_event is not None and barge_in_event.is_set():
            return True
        return False

    pipeline = None
    person_id = None
    done_sent = False
    full = ""
    partial_ru = ""
    en_answer = ""
    answer = ""
    ttft = None
    vlm_time = 0.0
    translate_time = 0.0
    first_ru_time = None
    stt_time = 0.0
    question = ""
    vlm_error = None

    def _led_pulse_camera():
        if leds is not None:
            try:
                leds.pulse_camera(0.25)
            except Exception:
                pass

    def _led_flash_error():
        if leds is not None:
            try:
                leds.flash_error(1.0)
            except Exception:
                pass

    if runtime_state is not None:
        with runtime_state.lock:
            person_id = runtime_state.current_person_id
            runtime_state.last_utterance_at = time.monotonic()
    try:
        duration = None
        if text_input is not None:
            # Typed WebUI chat test: skip STT/VAD entirely and enter the
            # same VLM -> TTS -> history path as a transcribed utterance.
            question = str(text_input).strip()
            duration = 0.0
            console.print(f'You (text): "{question}"')
            audio_debug(f"text input text={question!r}")
            broadcaster.send({
                "type": "transcript",
                "text": question,
                "source": "text",
                "stt_time": 0.0,
                "duration": 0.0,
            })
        elif ru_mode:
            # Sandwich mode: Whisper's translate task turns Russian speech into
            # English (shown in the UI/log and sent to the English-only VLM).
            # direct_ru mode (VLM_DIRECT_RU=1): transcribe Russian speech to
            # Russian text and ask the multilingual VLM in Russian directly
            # (no CT2 en->ru stage).
            if direct:
                res = stt.transcribe(
                    _norm_for_stt(audio), sample_rate=SAMPLE_RATE,
                    task="transcribe", language="ru",
                )
            else:
                res = stt.transcribe(_norm_for_stt(audio), sample_rate=SAMPLE_RATE, task="translate")
            en_text = (res.get("text") or "").strip()
            stt_time = time.perf_counter() - t0
            if _is_self_echo(en_text):
                print(f"[echo] dropped self-echo transcript={en_text!r}", flush=True)
                return ""
            duration = res.get("duration")
            audio_debug(f"stt(ru{' direct' if direct else ''}) dur={duration} stt_time={stt_time:.2f}s text={en_text!r} error={res.get('error')!r}")
            if res.get("error"):
                print(f"STT {'transcribe' if direct else 'translate'} error: {res['error']}")
                _led_flash_error()
            if not en_text:
                _led_flash_error()
                seg_dur, seg_rms, seg_peak = _segment_stats(audio)
                print(
                    f"[stt] empty transcript lang=ru dur={duration} err={res.get('error')!r} "
                    f"audio_dur={seg_dur}s rms={seg_rms} peak={seg_peak}",
                    flush=True,
                )
                _dump_debug_audio(audio, "stt_empty_ru")
                if seg_dur >= 1.5 and seg_rms >= 0.0025:
                    # real speech Whisper could not decode: say so instead of
                    # looking dead ("not reacting" reports, live Dec 25 2026)
                    broadcaster.send({
                        "type": "transcript",
                        "text": "(не расслышал)",
                        "unclear": True,
                        "stt_time": round(stt_time, 2),
                    })
                return ""
            if direct:
                console.print(f'You (ru): "{en_text}"')
            else:
                console.print(f'You (ru->en): "{en_text}"')
            if not is_meaningful(en_text, "ru"):
                print(f"[filter] dropped short/filler lang=ru text={en_text!r}")
                return ""
            audio_debug(f"filter keep lang=ru text={en_text!r}")
            transcript_msg = {
                "type": "transcript",
                "text": en_text,
                "stt_time": round(stt_time, 2),
                "duration": res.get("duration"),
            }
            if not direct:
                transcript_msg["translated"] = True
            broadcaster.send(transcript_msg)
            question = en_text
        else:
            res = stt.transcribe(_norm_for_stt(audio), sample_rate=SAMPLE_RATE)
            text = (res.get("text") or "").strip()
            stt_time = time.perf_counter() - t0
            if _is_self_echo(text):
                print(f"[echo] dropped self-echo transcript={text!r}", flush=True)
                return ""
            duration = res.get("duration")
            audio_debug(f"stt(en) dur={duration} stt_time={stt_time:.2f}s text={text!r} error={res.get('error')!r}")
            if res.get("error"):
                print(f"STT error: {res['error']}")
                _led_flash_error()
            if not text:
                _led_flash_error()
                seg_dur, seg_rms, seg_peak = _segment_stats(audio)
                print(
                    f"[stt] empty transcript lang=en dur={duration} err={res.get('error')!r} "
                    f"audio_dur={seg_dur}s rms={seg_rms} peak={seg_peak}",
                    flush=True,
                )
                _dump_debug_audio(audio, "stt_empty_en")
                return ""
            console.print(f'You: "{text}"')
            if not is_meaningful(text, "en"):
                print(f"[filter] dropped short/filler lang=en text={text!r}")
                return ""
            audio_debug(f"filter keep lang=en text={text!r}")
            broadcaster.send({
                "type": "transcript",
                "text": text,
                "stt_time": round(stt_time, 2),
                "duration": res.get("duration"),
            })
            question = text

        if _cancelled():
            partial_en = ""
            done_msg = {
                "type": "done",
                "ttft": None,
                "vlm_time": 0.0,
                "tokens": 0,
                "interrupted": True,
                "en": partial_en,
            }
            if ru_mode:
                done_msg.update({
                    "ru": "",
                    "stt_time": round(stt_time, 2),
                    "translate_time": 0.0,
                    "first_ru_time": None,
                })
            broadcaster.send(done_msg)
            done_sent = True
            return ""

        if text_input is None and os.getenv("AUDIO_DEBUG_DUMP_ALL", "0").strip().lower() in ("1", "true", "yes", "on"):
            _dump_debug_audio(audio, "utterance")

        # ── A2: voice enrollment for the face-identified visitor ──
        if memory is not None and voice_embedder is not None and person_id is not None:
            try:
                min_dur = (
                    float(os.getenv("VOICE_ENROLL_MIN_DURATION", "1.5"))
                    if voice_enroll_min_duration is None
                    else float(voice_enroll_min_duration)
                )
                if duration is None:
                    try:
                        duration = len(audio) / float(SAMPLE_RATE)
                    except Exception:
                        duration = 0.0
                if float(duration) >= min_dur:
                    person = memory.get_person(int(person_id))
                    if person is not None and person.get("voice_embedding") is None:
                        audio_np = np.asarray(audio, dtype=np.float32).reshape(-1)
                        embedding = voice_embedder.embed(audio_np, SAMPLE_RATE)
                        if embedding is not None and len(embedding) > 0:
                            memory.update_person_voice_embedding(int(person_id), embedding)
                            print(f"[mem] voice enrolled for person #{person_id}")
            except Exception as e:
                print(f"[mem] voice enroll error: {e}")

        frame = None
        try:
            frame = capture_one_frame(cam)
            _led_pulse_camera()
        except Exception as e:
            print(f"Camera read error: {e}")

        use_history = False
        conversation_obj = conversation
        tool_defs = []
        tool_max_rounds = 3
        history_messages = None
        history_prefix_len = 0
        forced_tool = None
        followup = False
        vision_intent = False
        meta_intent = False
        sing_intent = False
        pre_tool_done = False
        direct_answer = None
        pack = get_prompt_pack()
        if (
            conversation_obj is not None
            and getattr(pack, "schema_version", 1) >= 2
            and hasattr(llm, "generate_stream_messages")
        ):
            use_history = True
            system_prompt = pack.system_prompt or llm.system_prompt
            tools_enabled = os.getenv("TOOLS_ENABLED", "1").strip().lower() not in ("0", "false", "no", "off")
            if tools_enabled and getattr(pack, "tools", ()):
                tool_defs = tools_for_names(pack.tools)
            try:
                tool_max_rounds = max(1, int(os.getenv("TOOL_LOOP_MAX", "3")))
            except (TypeError, ValueError):
                tool_max_rounds = 3
            try:
                allowed_tool_names = {(t.get("function") or {}).get("name") for t in tool_defs}
                candidate = infer_forced_tool(question)
                if candidate in allowed_tool_names:
                    forced_tool = candidate
                sing_intent = bool(
                    is_sing_intent(question)
                    and "sing_song" in allowed_tool_names
                    and (os.getenv("ENABLE_CHIMERA", "1") or "1").strip().lower() not in ("0", "false", "no", "off"),
                )
                if sing_intent:
                    forced_tool = "sing_song"
                vision_intent = is_vision_intent(question) and not sing_intent
                meta_intent = is_meta_self_intent(question) and not sing_intent
                history_messages = conversation_obj.snapshot(system_prompt, few_shot=list(pack.few_shot) or None)
                history_prefix_len = len(history_messages)
                followup = is_followup_question(question, has_history=len(conversation_obj) > 0)
                attach_frame = frame
                if forced_tool or followup or meta_intent:
                    # Tool questions and short follow-ups do not need a fresh
                    # frame attached; the latest image stays in history for
                    # visual follow-ups, and tool answers stay concise.
                    attach_frame = None
                history_messages.append(ConversationHistory._user_message(question, attach_frame))
                if forced_tool and forced_tool != "sing_song":
                    # Small VLMs (especially with an image attached) under-call
                    # tools; execute the allow-listed obvious tool deterministically,
                    # then let the model compose the final answer from the tool result.
                    if forced_tool == "recall_memory":
                        tool_args = {"query": question}
                    elif forced_tool == "set_tts_volume":
                        tool_args = {"volume": parse_volume_request(question)}
                    else:
                        tool_args = {}
                    tool_result = execute_tool(forced_tool, tool_args, memory=memory)
                    call_id = f"call_{forced_tool}_pre"
                    history_messages.append({
                        "role": "assistant", "content": "",
                        "tool_calls": [{
                            "id": call_id, "type": "function",
                            "function": {"name": forced_tool, "arguments": json.dumps(tool_args, ensure_ascii=False)},
                        }],
                    })
                    history_messages.append({
                        "role": "tool", "tool_call_id": call_id,
                        "name": forced_tool, "content": str(tool_result),
                    })
                    print(
                        f"[tools] {forced_tool}({json.dumps(tool_args, ensure_ascii=False)}) -> {str(tool_result)[:160]!r}",
                        flush=True,
                    )
                    if forced_tool in ("get_tts_volume", "set_tts_volume"):
                        try:
                            broadcaster.send(broadcaster.get_speaker_state())
                        except Exception:
                            pass
                        # Volume replies are exact: speak the tool result verbatim
                        # ("громкость N") instead of an LLM paraphrase. Set below.
                        if not str(tool_result).startswith("tool error"):
                            direct_answer = str(tool_result).strip()
                    pre_tool_done = True
                else:
                    pre_tool_done = False
                print(
                    f"[conv] turns={len(conversation_obj)} tools={[t['function']['name'] for t in tool_defs]} "
                    f"max_tool_rounds={tool_max_rounds} max_tokens={conversation_obj.max_tokens} "
                    f"forced_tool={forced_tool} pre_tool={pre_tool_done} followup={followup} vision={vision_intent} meta={meta_intent}",
                    flush=True,
                )
                print(
                    f"[vision] frame_attached={attach_frame is not None} "
                    f"bytes={len(attach_frame) if isinstance(attach_frame, (str, bytes)) else 0} "
                    f"intent={vision_intent} forced_tool={forced_tool}",
                    flush=True,
                )
            except Exception as e:
                print(f"[conv] history build error: {e}")
                use_history = False
        if not use_history:
            mem_mode = "fresh"
            if memory is not None:
                try:
                    transcript_ru = question if direct else ""
                    if _detect_recall_mode(question, transcript_ru):
                        mem_mode = "recall"
                    elif person_id is not None:
                        person_row = memory.get_person(int(person_id))
                        if person_row is not None and int(person_row.get("encounter_count") or 1) >= 2:
                            mem_mode = "returning"
                except Exception as e:
                    print(f"[mem] mode detect error: {e}")

            system_prompt = llm.system_prompt
            if memory is not None:
                try:
                    system_prompt = memory.build_prompt(
                        llm.system_prompt, person_id=person_id, mode=mem_mode
                    )
                    context = (
                        system_prompt[len(llm.system_prompt):].strip()
                        if system_prompt.startswith(llm.system_prompt)
                        else system_prompt
                    )
                    print(f"[mem] prompt context: {context[:200]}...")
                except Exception as e:
                    print(f"[mem] prompt build error: {e}")
                    system_prompt = llm.system_prompt

        # STT is complete: mark THINKING and start the low mumble filler.
        if sm is not None:
            sm.transition(PipelineState.THINKING, allowed_from={PipelineState.STT})
        if filler is not None:
            if tc is not None:
                tc.attach_filler(filler)
            if not _cancelled():
                try:
                    filler.start()
                except Exception as e:
                    print(f"[filler] start error: {e}")

        pipeline = None
        vlm_error = None
        t_vlm = time.perf_counter()
        if ru_mode:
            def _on_first_tts():
                if filler is not None:
                    try:
                        filler.stop()
                    except Exception:
                        pass
                if sm is not None and not _cancelled():
                    sm.transition(PipelineState.SPEAKING, allowed_from={PipelineState.THINKING})

            pipeline = StreamingRuPipeline(
                broadcaster=broadcaster,
                translate_fn=(lambda text: text) if direct else tr_en2ru_safe,
                tts=tts,
                console=console,
                vlm_started=t_vlm,
                on_first_tts=_on_first_tts,
            )
            if tc is not None:
                tc.attach_pipeline(pipeline)
        cancel_ev = tc.cancel_event if tc is not None else None
        llm_final_meta: dict = {}
        tool_events = 0
        try:
            try:
                if use_history and history_messages is not None:
                    def _execute_tool_call(tool_name, tool_args):
                        if tool_name == "sing_song":
                            try:
                                from app.songs import prepare_sing_terminal

                                return prepare_sing_terminal(
                                    tool_args if isinstance(tool_args, dict) else {},
                                    transcript=question,
                                    on_render_start=(lambda: song_generating.set() if song_generating is not None else None),
                                    on_render_done=(lambda: song_generating.clear() if song_generating is not None else None),
                                    llm=llm,
                                )
                            except Exception as exc:
                                return {"terminal": True, "announcement": "Голова не смогла спеть.", "mood": None, "lyrics": "", "render_holder": {"error": str(exc)}, "render_thread": None, "render_error": str(exc), "history_text": "{}"}
                        _result = execute_tool(tool_name, tool_args, memory=memory)
                        if tool_name in ("get_tts_volume", "set_tts_volume"):
                            try:
                                broadcaster.send(broadcaster.get_speaker_state())
                            except Exception:
                                pass
                        return _result

                    # Keep the request shape constant (same tools array every turn)
                    # so the llama.cpp prompt prefix stays cache-stable. Vision
                    # turns rely on the system-prompt rule to avoid spurious calls.
                    # Meta-self questions get tools=None (rare; answers from the
                    # system prompt in context, no recall/status leak possible).
                    loop_tools = [] if (meta_intent and not pre_tool_done) else tool_defs
                    loop_forced = None if pre_tool_done else forced_tool
                    if direct_answer:
                        full = direct_answer
                        if pipeline is not None:
                            pipeline.feed(direct_answer)
                    for kind, payload in ([] if direct_answer else _iter_tool_loop_cancellable(
                        llm, history_messages, loop_tools, _execute_tool_call, cancel_ev,
                        on_thread=(tc.track_thread if tc is not None else None),
                        max_tool_rounds=tool_max_rounds,
                        forced_tool=loop_forced,
                    )):
                        if _cancelled():
                            break
                        if kind == "content":
                            content = payload
                            if ttft is None:
                                ttft = time.perf_counter() - t_vlm
                            full += content
                            if pipeline is not None:
                                pipeline.feed(content)
                            console.print(content, end="")
                        elif kind == "final":
                            try:
                                llm_final_meta = (payload or {}).get("meta") or {}
                            except Exception:
                                pass
                        elif kind == "tool":
                            tool_events += 1
                            try:
                                print(
                                    f"\n[tools] {payload.get('name')}({payload.get('arguments')}) "
                                    f"-> {str(payload.get('result'))[:160]!r}",
                                    flush=True,
                                )
                            except Exception:
                                pass
                else:
                    few_shot_arg = HOST_FEW_SHOT_RU if (direct and few_shot_enabled()) else None
                    for content, meta in _iter_llm_stream_cancellable(
                        llm, question, system_prompt, frame, cancel_ev,
                        on_thread=(tc.track_thread if tc is not None else None),
                        few_shot=few_shot_arg,
                    ):
                        if meta:
                            llm_final_meta = meta
                        if _cancelled():
                            break
                        if content:
                            if ttft is None:
                                ttft = time.perf_counter() - t_vlm
                            full += content
                            if pipeline is not None:
                                pipeline.feed(content)
                            console.print(content, end="")
            except Exception as e:
                vlm_error = str(e)
                print(f"VLM query error: {e}")
            vlm_time = time.perf_counter() - t_vlm
            console.print()
            try:
                _timings = llm_final_meta.get("timings") or {}
                print(
                    f"[llm] rounds={tool_events + 1} tool_events={tool_events} "
                    f"prompt_tokens={llm_final_meta.get('prompt_tokens')} "
                    f"cache_n={_timings.get('cache_n')} prompt_n={_timings.get('prompt_n')} "
                    f"frame_attached={bool(frame)} vision={vision_intent} forced_tool={forced_tool}",
                    flush=True,
                )
            except Exception:
                pass

            terminal_tool = llm_final_meta.get("terminal_tool") if isinstance(llm_final_meta, dict) else None
            terminal_song = None
            if terminal_tool:
                _holder = terminal_tool.get("render_holder") or {}
                _rthread = terminal_tool.get("render_thread") or _holder.get("thread")
                if _rthread is not None:
                    _rthread.join(timeout=1.5)
                _announcement = sanitize_assistant_text(str(terminal_tool.get("announcement") or "Голова не смогла спеть."))
                if terminal_tool.get("render_error") or _holder.get("error"):
                    _announcement = "Голова не смогла спеть."
                    terminal_tool = {**terminal_tool, "announcement": _announcement, "render_failed_early": True}
                    for _m in reversed(history_messages or []):
                        if _m.get("role") == "tool" and _m.get("name") == "sing_song":
                            _m["content"] = json.dumps({"ok": False, "sang": False, "error": str(terminal_tool.get("render_error") or _holder.get("error") or "render failed")}, ensure_ascii=False)
                            break
                full = _announcement
                if pipeline is not None:
                    pipeline.feed(_announcement)
                print(f"[sing] terminal mood={terminal_tool.get('mood')} early_failed={bool(terminal_tool.get('render_failed_early'))}", flush=True)

            if _cancelled():
                if filler is not None:
                    try:
                        filler.stop()
                    except Exception:
                        pass
                if pipeline is not None:
                    pipeline.cancel()
                    partial_ru = pipeline.partial_text()
                partial_en = full.strip()
                done_msg = {
                    "type": "done",
                    "ttft": round(ttft, 2) if ttft else None,
                    "vlm_time": round(vlm_time, 2),
                    "tokens": len(partial_en.split()),
                    "interrupted": True,
                    "en": "" if direct else partial_en,
                    "ru": partial_ru if ru_mode else "",
                    "stt_time": round(stt_time, 2),
                }
                if ru_mode:
                    done_msg.update({
                        "translate_time": round(pipeline._translate_time, 2) if pipeline is not None else 0.0,
                        "first_ru_time": (
                            round(pipeline._first_token_time, 2)
                            if pipeline is not None and pipeline._first_token_time is not None else None
                        ),
                    })
                broadcaster.send(done_msg)
                done_sent = True
                return partial_ru if ru_mode and partial_ru else partial_en

            en_answer = sanitize_assistant_text(full.strip())
            if pipeline is not None:
                answer, translate_time, first_ru_time = pipeline.finish_translation()
                answer = sanitize_assistant_text(answer)
            else:
                answer = sanitize_assistant_text(en_answer)
                translate_time = 0.0
                first_ru_time = None

            if _cancelled():
                if filler is not None:
                    try:
                        filler.stop()
                    except Exception:
                        pass
                partial_en = en_answer
                partial_ru = pipeline.partial_text() if pipeline is not None else ""
                done_msg = {
                    "type": "done",
                    "ttft": round(ttft, 2) if ttft else None,
                    "vlm_time": round(vlm_time, 2),
                    "tokens": len(partial_en.split()),
                    "interrupted": True,
                    "en": "" if direct else partial_en,
                    "ru": partial_ru if ru_mode else "",
                    "stt_time": round(stt_time, 2),
                }
                if ru_mode:
                    done_msg.update({
                        "translate_time": round(translate_time, 2),
                        "first_ru_time": round(first_ru_time, 2) if first_ru_time is not None else None,
                    })
                broadcaster.send(done_msg)
                done_sent = True
                return partial_ru if ru_mode and partial_ru else partial_en

            if not en_answer:
                if filler is not None:
                    try:
                        filler.stop()
                    except Exception:
                        pass
                _led_flash_error()
                broadcaster.send({
                    "type": "done",
                    "ttft": round(ttft, 2) if ttft else None,
                    "vlm_time": round(vlm_time, 2),
                    "tokens": 0,
                    "error": vlm_error or "empty VLM response",
                })
                done_sent = True
                return ""

            if pipeline is None:
                broadcaster.send({"type": "token", "text": answer})
            elif direct:
                if first_ru_time is not None:
                    print(f"[stream] first RU sentence at {first_ru_time:.2f}s (direct ru, no translation)")
            else:
                if answer != en_answer:
                    console.print(f"[dim]RU: {answer}[/dim]")
                else:
                    print("[trans] en2ru passthrough (untranslated English answer)")
                if first_ru_time is not None:
                    print(
                        f"[stream] first RU sentence at {first_ru_time:.2f}s, "
                        f"translation total {translate_time:.2f}s"
                    )

            # Stop the filler before any real TTS playback starts and wait for
            # playback; barge-in during SPEAKING is handled by turn_control.
            if pipeline is not None:
                if tts is None and filler is not None:
                    try:
                        filler.stop()
                    except Exception:
                        pass
                pipeline.wait_tts()
            elif tts is not None:
                if filler is not None:
                    try:
                        filler.stop()
                    except Exception:
                        pass
                if sm is not None and not _cancelled():
                    sm.transition(PipelineState.SPEAKING, allowed_from={PipelineState.THINKING})
                try:
                    tts.speak(answer)
                except Exception as e:
                    print(f"TTS error: {e}")

            if terminal_tool and not _cancelled():
                _holder = terminal_tool.get("render_holder") or {}
                _rthread = terminal_tool.get("render_thread") or _holder.get("thread")
                _song_out_dir = _holder.get("out_dir")
                try:
                    if _rthread is not None:
                        _rthread.join(timeout=float(os.getenv("CHIMERA_TIMEOUT_SECS", "60")) + 5)
                    _wav = _holder.get("wav_path")
                    if _wav and not _holder.get("error") and not terminal_tool.get("render_failed_early"):
                        if sm is not None and sm.state == PipelineState.THINKING and not _cancelled():
                            sm.transition(PipelineState.SPEAKING, allowed_from={PipelineState.THINKING})
                        if song_playing is not None:
                            song_playing.set()
                        try:
                            broadcaster.send({
                                "type": "song_lyrics",
                                "mood": terminal_tool.get("mood"),
                                "lyrics": str(terminal_tool.get("lyrics") or "").replace(chr(0x301), ""),
                                "duration_secs": float(_holder.get("duration_secs") or 0.0),
                            })
                        except Exception:
                            pass
                        _song_proc = None
                        try:
                            _cmd = ["paplay", "--volume=65536"]
                            _sink = getattr(tts, "sink", None) or os.getenv("TTS_SINK", "")
                            if _sink:
                                _cmd.append(f"--device={_sink}")
                            _cmd.append(str(_wav))
                            _song_proc = subprocess.Popen(_cmd)
                            if tc is not None:
                                tc.attach_song_playback(_song_proc, _holder.get("proc"), _song_out_dir)
                            while _song_proc.poll() is None:
                                if _cancelled():
                                    try:
                                        _song_proc.terminate()
                                    except Exception:
                                        pass
                                    break
                                time.sleep(0.1)
                            try:
                                _song_proc.wait(timeout=5)
                            except Exception:
                                pass
                        finally:
                            if song_playing is not None:
                                song_playing.clear()
                        if not _cancelled():
                            terminal_song = {"mood": terminal_tool.get("mood"), "lyrics": terminal_tool.get("lyrics") or "", "duration_secs": float(_holder.get("duration_secs") or 0.0)}
                            for _m in reversed(history_messages or []):
                                if _m.get("role") == "tool" and _m.get("name") == "sing_song":
                                    _m["content"] = json.dumps({"ok": True, "sang": True, "mood": terminal_song["mood"], "lyrics": terminal_song["lyrics"], "duration_secs": terminal_song["duration_secs"]}, ensure_ascii=False)
                                    break
                            if history_messages is not None:
                                history_messages.append({"role": "assistant", "content": str(terminal_tool.get("announcement") or "")})
                            print(f"[sing] playback done mood={terminal_song['mood']} dur={terminal_song['duration_secs']:.1f}s", flush=True)
                    elif not terminal_tool.get("render_failed_early"):
                        print(f"[sing] render failed after announcement: {_holder.get('error')}", flush=True)
                        _apology = "Голова не смогла спеть."
                        if tts is not None and not _cancelled():
                            try:
                                tts.speak(_apology)
                            except Exception:
                                pass
                        en_answer = _apology
                        answer = _apology
                        for _m in reversed(history_messages or []):
                            if _m.get("role") == "tool" and _m.get("name") == "sing_song":
                                _m["content"] = json.dumps({"ok": False, "sang": False, "error": str(_holder.get("error") or "render failed")}, ensure_ascii=False)
                                break
                        if history_messages is not None:
                            history_messages.append({"role": "assistant", "content": _apology})
                finally:
                    if song_generating is not None:
                        song_generating.clear()
                    from app.songs import cleanup_render as _cleanup_render

                    _cleanup_render(_holder)

            if _cancelled():
                if filler is not None:
                    try:
                        filler.stop()
                    except Exception:
                        pass
                partial_en = en_answer
                partial_ru = pipeline.partial_text() if pipeline is not None else ""
                done_msg = {
                    "type": "done",
                    "ttft": round(ttft, 2) if ttft else None,
                    "vlm_time": round(vlm_time, 2),
                    "tokens": len(partial_en.split()),
                    "interrupted": True,
                    "en": "" if direct else partial_en,
                    "ru": partial_ru if ru_mode else "",
                    "stt_time": round(stt_time, 2),
                }
                if ru_mode:
                    done_msg.update({
                        "translate_time": round(translate_time, 2),
                        "first_ru_time": round(first_ru_time, 2) if first_ru_time is not None else None,
                    })
                broadcaster.send(done_msg)
                done_sent = True
                return partial_ru if ru_mode and partial_ru else partial_en

            if filler is not None:
                try:
                    filler.stop()
                except Exception:
                    pass

            if use_history and conversation is not None and history_messages is not None:
                try:
                    clean_answer = sanitize_assistant_text(en_answer or answer)
                    degenerate = (
                        len(clean_answer) < 8
                        or clean_answer.strip(" .") in ("Голова не знает", "Голова не помнит")
                    )
                    if degenerate:
                        print(f"[conv] skipped degenerate answer in history: {clean_answer!r}", flush=True)
                        new_msgs = []
                    else:
                        new_msgs = history_messages[history_prefix_len:]
                        if new_msgs and new_msgs[-1].get("role") == "assistant":
                            new_msgs = list(new_msgs)
                            new_msgs[-1] = {**new_msgs[-1], "content": clean_answer}
                        elif new_msgs:
                            new_msgs = list(new_msgs) + [{"role": "assistant", "content": clean_answer}]
                    if new_msgs:
                        conversation.extend(new_msgs)
                    print(
                        f"[conv] committed messages={len(new_msgs)} turns={len(conversation)} tokens={conversation.tokens()}",
                        flush=True,
                    )
                except Exception as e:
                    print(f"[conv] history update error: {e}")

            done_msg = {
                "type": "done",
                "ttft": round(ttft, 2) if ttft else None,
                "vlm_time": round(vlm_time, 2),
                "tokens": len(en_answer.split()),
            }
            if terminal_tool:
                done_msg.update({"tool": "sing_song", "song": terminal_song})
            if ru_mode:
                done_msg.update({
                    "en": "" if direct else en_answer,
                    "ru": answer,
                    "stt_time": round(stt_time, 2),
                    "translate_time": round(translate_time, 2),
                    "first_ru_time": (
                        round(first_ru_time, 2) if first_ru_time is not None else None
                    ),
                })
            broadcaster.send(done_msg)
            done_sent = True

            if memory is not None:
                event_id = None
                try:
                    event_id = memory.log_event(
                        kind="utterance",
                        speaker_id=str(person_id) if person_id is not None else None,
                        text_ru=question if direct else "",
                        text_en=question,
                        answer_ru=answer if ru_mode else "",
                        answer_en=en_answer,
                        frame_b64_ref=None,
                    )
                except Exception as e:
                    print(f"[mem] log_event error: {e}")

                if person_id is not None:
                    try:
                        maybe_learn_person_name = learn_person_name
                        maybe_learn_person_name(
                            memory, person_id, question, en_answer, llm, log=print
                        )
                    except Exception as e:
                        print(f"[mem] name learning error: {e}")

                try:
                    learn_context_fact(
                        memory, question, en_answer, llm,
                        source_event_id=event_id, log=print,
                    )
                except Exception as e:
                    print(f"[mem] fact learning error: {e}")

            audio_debug("tts done (returning to main loop; mic never paused)")
            return answer
        finally:
            if filler is not None:
                try:
                    filler.stop()
                except Exception:
                    pass
            if pipeline is not None:
                pipeline.shutdown()
    finally:
        if filler is not None:
            try:
                filler.stop()
            except Exception:
                pass
        if tc is not None:
            tc.detach()
        if sm is not None:
            if sm.state in (PipelineState.STT, PipelineState.THINKING, PipelineState.SPEAKING):
                sm.transition(PipelineState.IDLE)
        elif pipeline_busy is not None:
            pipeline_busy.clear()
        if runtime_state is not None:
            try:
                with runtime_state.lock:
                    now_done = time.monotonic()
                    runtime_state.last_utterance_at = now_done
                    runtime_state.last_interaction_at = now_done
                    runtime_state.follow_up_count = 0
                    try:
                        runtime_state.last_turn_kind = (
                            "text" if (forced_tool or followup)
                            else ("vision" if frame else "text")
                        )
                    except Exception:
                        runtime_state.last_turn_kind = "text"
            except Exception:
                pass


def play_boot_wav(wav_path=None, sink=None, volume=None, run=subprocess.run) -> bool:
    """Play the prerecorded boot WAV synchronously via paplay (after amp unmute)."""
    if os.getenv("ENABLE_BOOT_SOUND", "1").strip() == "0":
        return False
    wav = str(
        wav_path
        or os.getenv("BOOT_SOUND_FILE")
        or (Path(__file__).resolve().parent / "assets" / "boot_golova.wav")
    )
    if sink is None:
        sink = os.getenv("TTS_SINK", "") or ""
    sink = str(sink).strip()
    if volume is None:
        volume = os.getenv("BOOT_SOUND_VOLUME", "65536") or "65536"  # 100% stream == TTS level
    volume = str(volume).strip()
    if not Path(wav).is_file():
        print(f"[boot] boot sound skipped (missing {wav})", flush=True)
        return False
    cmd = ["paplay"]
    if sink:
        cmd.append(f"--device={sink}")
    if volume:
        cmd.append(f"--volume={volume}")
    cmd.append(wav)
    try:
        res = run(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
        )
        ok = getattr(res, "returncode", 0) == 0
    except Exception as exc:
        print(f"[boot] boot sound failed: {exc}", flush=True)
        return False
    if not ok:
        print(f"[boot] boot sound failed on {sink or 'default'}", flush=True)
        return False
    print(f"[boot] played {wav} on {sink or 'default'} (volume {volume}/65536)", flush=True)
    return True


def mute_amp(amp_mute) -> None:
    """Drive MAX98357A SD LOW immediately (used on shutdown before other cleanup)."""
    if amp_mute is not None:
        try:
            amp_mute.mute()
            print("[amp] SD GPIO low — amplifier muted", flush=True)
        except Exception:
            pass


def _prime_audio_sink(sink=None) -> bool:
    """Play 0.8 s of silence while the amp is still muted.

    Starting the PipeWire graph/clocks cold (first paplay after unmute) causes
    a loud pop through the MAX98357A. Priming while muted makes any stream-start
    transient inaudible; the later unmute then happens with clocks running.
    """
    import tempfile
    import wave as _wave

    try:
        sink = str(sink or os.getenv("TTS_SINK", "") or "").strip()
        sr = 48000
        frames = int(sr * 0.8)
        fd, path = tempfile.mkstemp(prefix="boot_prime_", suffix=".wav")
        os.close(fd)
        try:
            with _wave.open(path, "wb") as wf:
                wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(sr)
                wf.writeframes(b"\x00\x00" * frames)
            cmd = ["paplay"]
            if sink:
                cmd.append(f"--device={sink}")
            cmd.append(path)
            res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5)
            ok = getattr(res, "returncode", 1) == 0
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass
        if ok:
            print("[boot] audio sink primed (silence while muted)", flush=True)
        return bool(ok)
    except Exception as exc:
        print(f"[boot] sink priming skipped: {exc}", flush=True)
        return False


def play_early_boot_greeting(amp_mute) -> bool:
    """Play the boot WAV at process start, before LED animation/model loading.

    Unmutes the amp (SD HIGH + settle) then plays via paplay. Returns True only
    on successful playback; the caller retries in complete_startup_audio() on failure.
    """
    _prime_audio_sink()  # still muted: start clocks/graph silently (no pop)
    if amp_mute is not None:
        try:
            amp_mute.unmute()
            print("[amp] SD GPIO high — amplifier enabled (early)", flush=True)
        except Exception as exc:
            print(f"[amp] early unmute failed: {exc}", flush=True)
    try:
        settle_ms = float(os.getenv("AMP_UNMUTE_SETTLE_MS", "200"))
    except Exception:
        settle_ms = 200.0
    if settle_ms > 0:
        # Early path: clocks just primed, use a longer settle than the warm path.
        time.sleep(max(settle_ms, 300.0) / 1000.0)
    try:
        ok = play_boot_wav()
    except Exception as exc:
        print(f"[boot] early greeting failed: {exc}", flush=True)
        return False
    if ok:
        print("[boot] early greeting played", flush=True)
    return bool(ok)


def complete_startup_audio(amp_mute, leds=None, *, play_wav_fn=None, sleep_fn=time.sleep, early_greeting_played=False):
    """Unmute amp (SD HIGH), settle, play boot WAV, then mark LEDs ready.

    Called once near the end of init after Piper worker, STT warmup, VLM, presence/VAD
    and web server are up. Any failure leaves the amp muted (pulldown LOW).
    """
    order = []
    if amp_mute is not None:
        try:
            amp_mute.unmute()
            order.append("unmute")
            print("[amp] SD GPIO high — amplifier enabled", flush=True)
        except Exception as exc:
            print(f"[amp] unmute failed: {exc}", flush=True)
            order.append("unmute_failed")
    try:
        settle_ms = float(os.getenv("AMP_UNMUTE_SETTLE_MS", "200"))
    except Exception:
        settle_ms = 200.0
    if settle_ms > 0:
        # Early path needs a longer settle than the warm ready-point path.
        sleep_fn(max(settle_ms, 300.0) / 1000.0)
    fn = play_wav_fn or play_boot_wav
    if early_greeting_played:
        order.append("boot_wav_early")
    else:
        try:
            fn()
            order.append("boot_wav")
        except Exception as exc:
            print(f"[boot] boot sound error: {exc}", flush=True)
            order.append("boot_wav_failed")
    if leds is not None:
        try:
            leds.ready()
            order.append("leds_ready")
        except Exception:
            pass
    print("[boot] ready", flush=True)
    return order


def main():
    ap = argparse.ArgumentParser(description="Web Vision Chat with mic + STT")
    ap.add_argument("--port", type=int, default=8092,
                    help="Web server port (default 8092; VLM server is on 8090)")
    ap.add_argument("--model", default=None,
                    help="faster-whisper model id (overrides STT_MODEL)")
    args = ap.parse_args()

    # ── MAX98357A SD mute (hardware amp gate, libgpiod) — very first action ──
    # SD LOW during all init; unmuted only after audio stack is ready (boot WAV is
    # played from Python after unmute + 200 ms settle). Pull-down holds SD LOW if
    # this fails, so a failed init leaves the amp muted.
    amp_mute = None
    if os.getenv("ENABLE_AMP_MUTE", "1").strip() != "0":
        try:
            amp_mute = AmpMute(
                chip=os.getenv("AMP_SD_GPIOCHIP", "gpiochip0"),
                line=int(os.getenv("AMP_SD_LINE", "-1")),
                active_high=os.getenv("AMP_SD_ACTIVE_HIGH", "1") == "1",
            )
            amp_mute.mute()
            print("[amp] SD GPIO low — amplifier muted", flush=True)
        except AmpMuteUnavailable as e:
            print(f"[amp] mute control unavailable: {e} — amp may stay muted via pull-down", flush=True)
            amp_mute = None
        except Exception as e:
            print(f"[amp] mute control unavailable: {e} — amp may stay muted via pull-down", flush=True)
            amp_mute = None

    # Boot greeting first: play "Голова включается" before the LED ring exists
    # (and before model loading), so it sounds at power-on, not at ready time.
    boot_greeting_played = False
    try:
        boot_greeting_played = bool(play_early_boot_greeting(amp_mute))
    except Exception as exc:
        print(f"[boot] early greeting failed: {exc}", flush=True)

    # ── Shutdown signals + optional WS2812B status LED ring (SPI) ──
    # Start the LED boot animation as early as possible so the green circle fills
    # while STT/TTS load; leds.ready() switches BOOT -> IDLE at the ready point.
    stop_requested = threading.Event()

    def _handle_stop_signal(signum, frame):
        if not stop_requested.is_set():
            stop_requested.set()
            print(f"[shutdown] signal {signum} received; stopping...", flush=True)
            raise SystemExit(0)

    for _sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(_sig, _handle_stop_signal)
        except Exception:
            pass

    leds = None
    if os.getenv("ENABLE_STATUS_LEDS", "1").strip() != "0":
        try:
            leds = StatusLed(
                bus=int(os.getenv("LED_SPI_BUS", "0")),
                dev=int(os.getenv("LED_SPI_DEV", "0")),
                count=int(os.getenv("LED_COUNT", "8")),
                brightness=float(os.getenv("LED_BRIGHTNESS", "0.25")),
                fps=int(os.getenv("LED_FPS", "50")),
                color_order=os.getenv("LED_COLOR_ORDER", "GRB"),
                gamma=float(os.getenv("LED_GAMMA", "2.2")),
            )
            leds.start()
            leds.set_state("BOOT")
            print("[leds] status ring ready (boot fill)", flush=True)
        except LedsUnavailable as e:
            print(f"[leds] disabled: {e}", flush=True)
            leds = None
        except Exception as e:
            print(f"[leds] disabled: {e}", flush=True)
            leds = None

    def _on_state_change(old_state, new_state):
        if leds is None:
            return
        try:
            if song_playing is not None and song_playing.is_set():
                leds.set_state("SINGING")
            elif song_generating is not None and song_generating.is_set():
                leds.set_state("GENERATING")
            else:
                leds.set_state(led_state_for_pipeline_state(new_state))
        except Exception:
            pass

    # Runtime UI settings (precedence: runtime_settings.json -> env -> defaults)
    runtime_settings = RuntimeSettings()
    active_vlm = detect_active_vlm_profile()
    if active_vlm and runtime_settings.get("vlm_profile") != active_vlm:
        try:
            runtime_settings.set("vlm_profile", active_vlm)
        except Exception as exc:
            print(f"[settings] vlm_profile sync failed: {exc}", flush=True)

    assistant_lang = (os.getenv("ASSISTANT_LANG", "en").strip().lower() or "en")
    ru_mode = assistant_lang.startswith("ru")
    # Direct Russian VLM mode (VLM_DIRECT_RU=1): multilingual VLM (Qwen3-VL-2B)
    # asked/answered in Russian; 0 = Cosmos + CT2 en->ru sandwich.
    direct_ru = ru_mode and os.getenv("VLM_DIRECT_RU", "0").strip().lower() in ("1", "true", "yes", "on")
    stt_model = args.model or os.getenv("STT_MODEL") or ("small" if ru_mode else "base.en")
    stt_lang = os.getenv("STT_LANG") or ("ru" if ru_mode else "en")
    stt_device, stt_compute = resolve_stt_config()
    enable_tts = os.getenv("ENABLE_TTS", "0").strip().lower() in ("1", "true", "yes", "on")
    enable_presence = os.getenv("ENABLE_PRESENCE", "1").strip().lower() in ("1", "true", "yes", "on")
    enable_aec = os.getenv("AEC_ENABLED", "0").strip().lower() in ("1", "true", "yes", "on")
    enable_thinking_filler = os.getenv("ENABLE_THINKING_FILLER", "1").strip().lower() in ("1", "true", "yes", "on")
    barge_in_enabled = os.getenv("BARGE_IN_ENABLED", "1").strip().lower() in ("1", "true", "yes", "on")
    try:
        filler_volume = max(0.35, min(0.45, float(os.getenv("THINKING_FILLER_VOLUME", "0.4"))))
    except ValueError:
        filler_volume = 0.4
    # Runtime settings override env/defaults (UI mic gain slider, voice, camera preset).
    try:
        mic_gain = max(1.0, float(runtime_settings.get("mic_gain")))
    except Exception:
        mic_gain = 30.0
    piper_voice = str(runtime_settings.get("tts_voice") or "ru_RU-dmitri-medium")
    mic_source_env = (os.getenv("MIC_SOURCE", "") or "").strip()
    tts_sink_env = (os.getenv("TTS_SINK", "") or "").strip()
    print(
        f"[audio] MIC_GAIN={mic_gain} MIC_CHANNELS={os.getenv('MIC_CHANNELS', '2')} "
        f"MIC_DOWNMIX={os.getenv('MIC_DOWNMIX', 'avg')} MIC_DELAY_SAMPLES={os.getenv('MIC_DELAY_SAMPLES', '0')} "
        f"AEC_CHANNELS={os.getenv('AEC_CHANNELS', '2')} AEC_ENABLED={int(enable_aec)} "
        f"MIC_SOURCE={mic_source_env or '<auto>'} TTS_SINK={tts_sink_env or '<default>'} "
        f"ENABLE_THINKING_FILLER={int(enable_thinking_filler)} "
        f"THINKING_FILLER_VOLUME={filler_volume:.2f} BARGE_IN_ENABLED={int(barge_in_enabled)}",
        flush=True,
    )
    memory = open_memory_from_env()

    # ── Mic setup ──────────────────────────────────────────────
    mic_input = resolve_mic_input()
    if not mic_input:
        print("No mic found!")
        sys.exit(1)
    card, dev, mic_hint = mic_input
    hw = f"hw:{card},{dev}"
    print(f"Mic input: {hw} ({mic_hint})", flush=True)
    mic = MicRecorder(
        console, chunk_ms=32, gain=mic_gain,
        gain_getter=lambda: runtime_settings.get("mic_gain"),
    )
    if not mic.start(
        hw,
        mic_hint=mic_hint,
        speaker_hint=tts_sink_env or None,
        echo_cancellation=False,
    ):
        print("Mic start failed")
        sys.exit(1)

    # ── STT setup ──────────────────────────────────────────────
    stt = STT(
        model=stt_model, device=stt_device, compute_type=stt_compute,
        language=stt_lang, beam_size=1,
    )
    if not stt.load():
        print("STT load failed")
        sys.exit(1)
    warmup_stt(stt)
    if ru_mode:
        t_w = time.perf_counter()
        warmup_task = "transcribe" if direct_ru else "translate"
        stt.transcribe(
            np.zeros(SAMPLE_RATE // 2, dtype=np.float32),
            sample_rate=SAMPLE_RATE, task=warmup_task,
        )
        console.print(f"[dim]STT {warmup_task} warmup: {time.perf_counter() - t_w:.1f}s[/dim]")
    silero_model = load_silero(console)

    # ── Camera setup ───────────────────────────────────────────
    cam = Camera(
        device=0, width=640, height=480, jpeg_quality=70,
        preset=runtime_settings.get("camera_preset"),
    )
    print(
        f"[camera] preset={runtime_settings.get('camera_preset')} "
        f"capture={cam._sensor_width}x{cam._sensor_height}@{cam._sensor_fps} -> {cam.width}x{cam.height}",
        flush=True,
    )
    if not cam.start():
        print("Camera failed")
        sys.exit(1)

    # ── LLM (Cosmos Reason2 VLM) setup ─────────────────────────
    # Curious talking-head persona (<=80 estimated tokens / 320 chars so
    # memory.build_prompt's persona clamp keeps it intact).
    system_prompt = HOST_PERSONA_RU if direct_ru else HOST_PERSONA
    try:
        vlm_temperature = float(os.getenv("VLM_TEMPERATURE", "0.7"))
    except (TypeError, ValueError):
        vlm_temperature = 0.7
    llm = LLM(
        model="",
        base_url="http://127.0.0.1:8090",
        backend="openai",
        max_tokens=160,
        temperature=vlm_temperature,
        timeout=120.0,
        system_prompt=system_prompt,
    )
    if not llm.load():
        print("LLM connection failed")
        sys.exit(1)
    print(
        f"[vlm] mode={'direct_ru' if direct_ru else ('sandwich_ru' if ru_mode else 'en')} model={llm.model}",
        flush=True,
    )

    pipeline_busy = threading.Event()
    state_machine = PipelineStateMachine(pipeline_busy=pipeline_busy, on_change=_on_state_change)
    barge_in_event = threading.Event()
    conversation = ConversationHistory()
    try:
        print(
            f"[conv] ready max_turns={conversation.max_turns} max_tokens={conversation.max_tokens} "
            f"prompt_schema=v{get_prompt_pack().schema_version} tools={list(get_prompt_pack().tools)}",
            flush=True,
        )
    except Exception:
        pass
    summary_worker = None
    if memory is not None:
        try:
            mem_interval = float(os.getenv("MEMORY_SUMMARY_INTERVAL_SECS", "3600"))
        except ValueError:
            mem_interval = 3600.0
        summary_worker = SummaryWorker(
            memory, llm, interval=mem_interval, busy_event=pipeline_busy, log=print
        )
        summary_worker.start()
        print(f"[mem] summary job every {mem_interval:.0f}s")

    # ── Optional TTS: Silero ONNX (RU default) with Piper fallback ──
    tts = None
    tts_voice_name = piper_voice
    if enable_tts:
        tts_backend = (os.getenv("TTS_BACKEND", "piper") or "piper").strip().lower()
        if tts_backend == "silero":
            from app.silero_tts_client import SileroOnnxTTS, SILERO_SPEAKERS, DEFAULT_SPEAKER as SILERO_DEFAULT_SPEAKER
            silero_speaker = piper_voice if piper_voice in SILERO_SPEAKERS else (os.getenv("SILERO_SPEAKER", "") or SILERO_DEFAULT_SPEAKER).strip().lower() or SILERO_DEFAULT_SPEAKER
            if silero_speaker not in SILERO_SPEAKERS:
                silero_speaker = SILERO_DEFAULT_SPEAKER
            tts = SileroOnnxTTS(voice=silero_speaker)
            if tts.load():
                tts_voice_name = silero_speaker
                console.print(f"[dim]TTS: Silero ONNX {tts.version} speaker={silero_speaker} ready (sink={tts.sink or 'default'})[/dim]")
            else:
                console.print("[yellow]Silero ONNX TTS failed to load; falling back to Piper[/yellow]")
                tts = None
        if tts is None:
            from app.piper_tts_client import PiperTTS, voice_available, DEFAULT_VOICE
            if not voice_available(piper_voice):
                env_voice = os.getenv("PIPER_VOICE", "") or DEFAULT_VOICE
                fallback_voice = env_voice if voice_available(env_voice) else DEFAULT_VOICE
                print(f"[tts] voice {piper_voice!r} unavailable; falling back to {fallback_voice!r}", flush=True)
                piper_voice = fallback_voice
            tts = PiperTTS(voice=piper_voice)
            if tts.load():
                tts_voice_name = piper_voice
                console.print(f"[dim]TTS: Piper {piper_voice} ready (sink={tts.sink or 'default'})[/dim]")
            else:
                console.print("[yellow]TTS requested but Piper failed to load; continuing text-only[/yellow]")
                tts = None

    # ── Thinking filler (cached ~2 s low mumble, env-gated) ────
    filler = None
    if enable_thinking_filler and tts is not None:
        filler_path = ensure_thinking_filler(
            tts, tts_voice_name, volume=filler_volume, log=lambda m: print(m, flush=True)
        )
        if filler_path:
            filler = ThinkingFiller(
                filler_path,
                sink=tts.sink or tts_sink_env or None,
                enabled=True,
                log=lambda m: print(m, flush=True),
            )
            print(f"[filler] ready path={filler_path} sink={filler.sink or 'default'}", flush=True)

    broadcaster = Broadcaster()
    _orig_broadcast_send = broadcaster.send

    def _recording_send(msg):
        try:
            if isinstance(msg, dict) and msg.get("type") in ("token", "done"):
                parts = [msg.get("text"), msg.get("ru"), msg.get("en")]
                spoken_txt = " ".join(str(x) for x in parts if x)
                if spoken_txt:
                    _record_spoken_text(spoken_txt)
        except Exception:
            pass
        return _orig_broadcast_send(msg)

    broadcaster.send = _recording_send
    text_q: queue.Queue = queue.Queue(maxsize=4)
    song_playing = threading.Event()
    song_generating = threading.Event()

    def _submit_text_input(text: str):
        try:
            text_q.put_nowait(text)
        except queue.Full:
            return 409, {"ok": False, "error": "busy: a text turn is already queued"}
        print(f"[text-input] queued: {text[:120]!r}", flush=True)
        return 202, {"ok": True, "queued": True}

    broadcaster.configure_text_input(_submit_text_input)
    broadcaster.configure_speakers(
        lambda: _speaker_state_for_ui(mic, tts),
        lambda sink_id: _select_speaker_for_ui(mic, sink_id),
        lambda volume: _set_speaker_volume_for_ui(mic, int(volume)),
    )

    def _current_stage() -> str:
        if song_playing is not None and song_playing.is_set():
            return "singing"
        if song_generating is not None and song_generating.is_set():
            return "generating"
        st = state_machine.state
        if st == PipelineState.STT:
            return "transcribing"
        if st == PipelineState.THINKING:
            return "thinking"
        if st == PipelineState.SPEAKING:
            return "speaking"
        speech = getattr(mic, "speech_active", None)
        if speech is not None and speech.is_set():
            return "recording"
        return "listening"

    broadcaster.configure_status(_current_stage)
    broadcaster.configure_vad(
        lambda: "speaking" if getattr(mic, "speech_active", None) is not None and mic.speech_active.is_set() else "idle"
    )

    def _status_broadcast_loop():
        last_stage = None
        while True:
            try:
                stage = _current_stage()
                if stage != last_stage:
                    broadcaster.send({"type": "status", "stage": stage})
                    if leds is not None:
                        try:
                            if stage == "singing":
                                leds.set_state("SINGING")
                            elif stage == "generating":
                                leds.set_state("GENERATING")
                            elif last_stage in ("singing", "generating"):
                                leds.set_state(led_state_for_pipeline_state(state_machine.state))
                        except Exception:
                            pass
                    last_stage = stage
            except Exception:
                pass
            time.sleep(0.1)

    threading.Thread(target=_status_broadcast_loop, daemon=True, name="status-broadcast").start()

    # ── A2: presence trigger + auto-enrollment (ONNX, env-gated) ──
    runtime_state = RuntimeState()
    voice_embedder = None
    presence = None
    presence_models = None
    if enable_presence:
        try:
            models_dir = Path(os.path.expanduser(os.getenv("GOLOVA_MODELS_DIR", "~/golova/models")))
            det_path = os.getenv("FACE_DETECTOR_MODEL") or str(models_dir / "face" / "version-RFB-320.onnx")
            emb_path = os.getenv("FACE_EMBEDDER_MODEL") or str(models_dir / "face" / "w600k_mbf.onnx")
            voice_path = os.getenv("VOICE_EMBEDDER_MODEL") or str(models_dir / "voice" / "wespeaker_resnet34.onnx")
            face_recognizer = FaceRecognizer(det_path, emb_path)
            if os.path.isfile(voice_path):
                voice_embedder = VoiceEmbedder(voice_path)  # lazy-loaded on first enrollment
            else:
                print(f"[presence] voice embedder model missing: {voice_path} (voice enrollment disabled)", flush=True)
            try:
                face_threshold = float(os.getenv("FACE_MATCH_THRESHOLD", "0.35"))
            except ValueError:
                face_threshold = 0.42
            presence_stop = threading.Event()
            presence = PresenceLoop(
                cam, face_recognizer, llm, tts, memory, pipeline_busy, runtime_state,
                presence_stop, mic=mic, ru_mode=ru_mode, direct_ru=direct_ru, console=console,
                persona=system_prompt, face_threshold=face_threshold,
                broadcaster=broadcaster,
                state_machine=state_machine,
                leds=leds,
                conversation=conversation,
                log=lambda msg: print(msg, flush=True),
            )
            presence.start()
            presence_models = {
                "face_detector": det_path,
                "face_embedder": emb_path,
                "voice_embedder": voice_path if voice_embedder is not None else None,
            }
            print(
                f"[presence] enabled detector={os.path.basename(det_path)} "
                f"embedder={os.path.basename(emb_path)} voice={'on' if voice_embedder else 'off'}",
                flush=True,
            )
        except Exception as e:
            print(f"[presence] disabled: {e}", flush=True)
            presence = None
            voice_embedder = None

    console.print(
        f"[dim]Config: lang={assistant_lang} ru_mode={ru_mode} stt={stt.get_info().get('backend', 'stt')}/{stt.get_info().get('model', stt_model)}/{stt.device}/{stt.compute_type} "
        f"stt_lang={stt_lang} tts={bool(tts)} memory={bool(memory)} presence={bool(presence)}[/dim]"
    )

    # ── Web server ─────────────────────────────────────────────
    def build_info_payload() -> dict:
        plat_short, _plat_full = platform_names()
        vad_state = "speaking" if mic.speech_active.is_set() else "idle"
        _stt_info = stt.get_info()
        if _stt_info.get("backend") == "tinyasr":
            stt_label = f"tinyasr {_stt_info.get('model', '')} / {stt.device} / {stt.compute_type}"
        else:
            stt_label = f"faster-whisper {stt_model} / {stt.device} / {stt.compute_type}"
        vlm_label = llm.model or "unknown"
        current_voice = getattr(tts, "voice", None) or runtime_settings.get("tts_voice") or piper_voice
        _tts_engine = "Silero ONNX" if getattr(tts, "provider", "") == "silero-onnx" else "Piper"
        tts_label = f"{_tts_engine} {current_voice}" if tts else "off"
        vad_label = f"Silero VAD {vad_state}"
        return {
            "type": "info",
            "models": {"stt": stt_label, "vlm": vlm_label, "tts": tts_label, "vad": vad_label},
            "platform": plat_short,
            "system": {
                "stt": stt_label,
                "vlm": vlm_label,
                "tts": tts_label,
                "vad": vad_label,
                "status": "Ready",
                "platform": plat_short,
            },
            "config": {
                "assistant_lang": assistant_lang,
                "ru_mode": ru_mode,
                "direct_ru": direct_ru,
                "stt_backend": stt.get_info().get("backend", "faster-whisper"),
                "stt_model": stt.get_info().get("model", stt_model),
                "stt_lang": stt_lang,
                "stt_device": stt.device,
                "stt_compute_type": stt.compute_type,
                "tts": bool(tts),
                "piper_voice": current_voice if tts else None,
                "camera_preset": runtime_settings.get("camera_preset"),
                "vlm_profile": detect_active_vlm_profile() or runtime_settings.get("vlm_profile"),
                "memory": bool(memory),
                "memory_db": memory.db_path if memory else None,
                "presence": bool(presence),
                "presence_models": presence_models,
                "aec_enabled": enable_aec,
                "mic_gain": float(runtime_settings.get("mic_gain")),
                "mic_source": mic_source_env or mic_hint,
                "tts_sink": (tts.sink if tts else None) or tts_sink_env or None,
                "thinking_filler": bool(filler),
                "thinking_filler_volume": filler_volume,
                "barge_in": barge_in_enabled,
            },
        }

    broadcaster.set_info_provider(build_info_payload)
    control = ControlPlane(
        broadcaster=broadcaster,
        settings=runtime_settings,
        camera=cam,
        tts=tts,
        state_machine=state_machine,
    )
    start_web_server(broadcaster, host="0.0.0.0", port=args.port, control=control)
    time.sleep(0.5)
    broadcaster.send(build_info_payload())

    # ── Audio stack ready: unmute amp, settle, boot WAV, LEDs BOOT -> IDLE ──
    complete_startup_audio(amp_mute, leds, early_greeting_played=boot_greeting_played)

    # ── Background: frame broadcast ────────────────────────────
    threading.Thread(
        target=frame_broadcast,
        args=(cam, broadcaster),
        daemon=True,
        name="frame-broadcast",
    ).start()

    # ── Main loop: VAD thread + processing loop (mic never paused) ──
    vad_cfg = VADConfig(chunk_ms=32)  # match MicRecorder chunk_ms / Silero 512 samples
    segment_q: queue.Queue = queue.Queue()
    # song_playing/song_generating events are created near the broadcaster (see _current_stage)
    current_turn_lock = threading.Lock()
    current_turn = {"turn": None}

    def _on_speech_start():
        # Clear stale barge-in flag at each new utterance onset.
        barge_in_event.clear()
        # User speech interrupts any auto presence greeting/follow-up TTS
        # immediately: presence TTS runs outside the state machine and would
        # otherwise overlap with filler/answer TTS (heard as two overlaid voices).
        if presence is not None:
            try:
                presence.interrupt()
            except Exception:
                pass
        st = state_machine.state
        if st == PipelineState.IDLE:
            state_machine.transition(PipelineState.LISTENING_UTTERANCE)
            return
        if barge_in_enabled and st in (PipelineState.THINKING, PipelineState.SPEAKING):
            barge_in_event.set()
            with current_turn_lock:
                turn = current_turn["turn"]
            if turn is not None:
                turn.cancel()
            if state_machine.transition(
                PipelineState.LISTENING_UTTERANCE,
                allowed_from={PipelineState.THINKING, PipelineState.SPEAKING},
            ):
                print(
                    f"[barge-in] speech_start during {st.value}; interrupting response",
                    flush=True,
                )

    def _on_utterance_rejected(dur_s: float, cap_rms: float):
        if state_machine.state == PipelineState.LISTENING_UTTERANCE:
            state_machine.transition(PipelineState.IDLE)
        audio_debug(f"utterance_rejected dur={dur_s:.2f}s rms={cap_rms:.4f}")

    def _vad_worker():
        # A VAD-level exception used to kill the whole service (the main loop
        # exits when this thread dies). Restart the loop instead; the capture
        # watchdog keeps the mic side healthy across restarts.
        while True:
            try:
                for segment in vad_loop(
                    mic,
                    console,
                    vad_cfg=vad_cfg,
                    silero=silero_model,
                    on_speech_start=_on_speech_start,
                    on_utterance_rejected=_on_utterance_rejected,
                    is_muted=lambda: not broadcaster.ptt_active,
                    gain_getter=lambda: runtime_settings.get("mic_gain"),
                    is_song_playing=lambda: song_playing.is_set(),
                    leds=leds,
                ):
                    segment_q.put(segment)
                break  # generator finished (mic stopped) -> exit cleanly
            except Exception as exc:
                print(f"VAD worker error: {exc}; restarting VAD loop", flush=True)
                time.sleep(1.0)

    vad_thread = threading.Thread(target=_vad_worker, daemon=True, name="vad-worker")
    vad_thread.start()
    try:
        while (not stop_requested.is_set()) and (vad_thread.is_alive() or not segment_q.empty()):
            text_input = None
            segment_audio = None
            try:
                text_input = text_q.get_nowait()
            except queue.Empty:
                try:
                    segment = segment_q.get(timeout=0.2)
                except queue.Empty:
                    continue
                segment_audio = segment.audio
            # Each new utterance clears any stale barge-in flag.
            barge_in_event.clear()
            if state_machine.state == PipelineState.IDLE:
                state_machine.transition(PipelineState.LISTENING_UTTERANCE)
            if state_machine.state == PipelineState.LISTENING_UTTERANCE:
                state_machine.transition(PipelineState.STT)
            turn = TurnControl(barge_in_event=barge_in_event)
            with current_turn_lock:
                current_turn["turn"] = turn
            try:
                process_utterance(
                    segment_audio,
                    stt=stt,
                    llm=llm,
                    cam=cam,
                    broadcaster=broadcaster,
                    console=console,
                    ru_mode=ru_mode,
                    direct_ru=direct_ru,
                    tts=tts,
                    memory=memory,
                    runtime_state=runtime_state,
                    voice_embedder=voice_embedder,
                    pipeline_busy=pipeline_busy,
                    state_machine=state_machine,
                    turn_control=turn,
                    filler=filler,
                    barge_in_event=barge_in_event,
                    leds=leds,
                    conversation=conversation,
                    text_input=text_input,
                    song_playing=song_playing,
                    song_generating=song_generating,
                )
            except Exception as e:
                print(f"Utterance processing error: {e}")
                if state_machine.state in (
                    PipelineState.STT, PipelineState.THINKING, PipelineState.SPEAKING
                ):
                    state_machine.transition(PipelineState.IDLE)
            finally:
                with current_turn_lock:
                    if current_turn["turn"] is turn:
                        current_turn["turn"] = None
    finally:
        # Hardware amp gate first: mute SD LOW before stopping TTS/presence so no
        # trailing sound can leak; pull-down keeps it muted after release.
        mute_amp(amp_mute)
        if filler is not None:
            try:
                filler.stop()
            except Exception:
                pass
        state_machine.transition(PipelineState.IDLE, force=True)
        mic.stop()
        vad_thread.join(timeout=2.0)
        if presence is not None:
            try:
                presence.stop()
                presence.join(timeout=5.0)
                presence.join_description_workers(timeout=5.0)
            except Exception:
                pass
        if summary_worker is not None:
            summary_worker.stop()
        if memory is not None:
            try:
                memory.close()
            except Exception:
                pass
        if tts is not None:
            try:
                tts.unload()
            except Exception:
                pass
        if leds is not None:
            try:
                leds.show_shutdown_and_stop()
            except Exception:
                pass
        if amp_mute is not None:
            try:
                amp_mute.close()
            except Exception:
                pass
        cam.close()


if __name__ == "__main__":
    main()
