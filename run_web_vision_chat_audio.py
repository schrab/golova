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
import os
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
from app.memory import MemoryStore, SummaryWorker
from app.pipeline import SAMPLE_RATE, MicRecorder, audio_debug, find_pa_source, load_silero, vad_loop, warmup_stt
from app.presence import (
    HOST_PERSONA,
    PresenceLoop,
    RuntimeState,
    learn_context_fact,
    learn_person_name,
)
from app.recognition import FaceRecognizer, VoiceEmbedder
from app.stt import STT, resolve_stt_config
from app.streaming import StreamingRuPipeline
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
    while cam.health_check():
        b64 = cam.read_live()
        if b64:
            broadcaster.send({"type": "frame", "data": b64})
        time.sleep(interval)


def capture_one_frame(cam):
    frame = cam.read_live()
    return frame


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


def _speaker_state_for_ui(mic, tts) -> dict:
    """Speaker selector state: real descriptions, or always at least one output entry."""
    try:
        state = dict(mic.speaker_state())
    except Exception as exc:
        state = {"speakers": [], "selected": None, "error": str(exc)}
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


def process_utterance(
    audio,
    *,
    stt,
    llm,
    cam,
    broadcaster,
    console=console,
    ru_mode=False,
    tts=None,
    memory=None,
    runtime_state=None,
    voice_embedder=None,
    pipeline_busy=None,
    voice_enroll_min_duration=None,
):
    """Run one utterance through STT -> VLM -> (translation) -> UI -> TTS.

    The caller keeps the mic paused around this call. Always returns a string
    (the final answer text, or '' when skipped/failed) and never raises for
    translation/TTS/VLM errors. A2 additions: enrolls the known visitor's voice
    embedding on utterances >= VOICE_ENROLL_MIN_DURATION, uses person-aware
    prompt context, tags events with speaker_id and learns a name if given.
    """
    t0 = time.perf_counter()
    if pipeline_busy is not None:
        pipeline_busy.set()
    pipeline = None
    person_id = None
    if runtime_state is not None:
        with runtime_state.lock:
            person_id = runtime_state.current_person_id
    try:
        duration = None
        if ru_mode:
            # Single STT pass: Whisper's translate task turns Russian speech into
            # English (shown in the UI/log and sent to the English-only VLM).
            res = stt.transcribe(audio, sample_rate=SAMPLE_RATE, task="translate")
            en_text = (res.get("text") or "").strip()
            stt_time = time.perf_counter() - t0
            duration = res.get("duration")
            audio_debug(f"stt(ru) dur={duration} stt_time={stt_time:.2f}s text={en_text!r} error={res.get('error')!r}")
            if res.get("error"):
                print(f"STT translate error: {res['error']}")
            if not en_text:
                seg_dur, seg_rms, seg_peak = _segment_stats(audio)
                print(
                    f"[stt] empty transcript lang=ru dur={duration} err={res.get('error')!r} "
                    f"audio_dur={seg_dur}s rms={seg_rms} peak={seg_peak}",
                    flush=True,
                )
                _dump_debug_audio(audio, "stt_empty_ru")
                return ""
            console.print(f'You (ru->en): "{en_text}"')
            if not is_meaningful(en_text, "ru"):
                print(f"[filter] dropped short/filler lang=ru text={en_text!r}")
                return ""
            audio_debug(f"filter keep lang=ru text={en_text!r}")
            broadcaster.send({
                "type": "transcript",
                "text": en_text,
                "translated": True,
                "stt_time": round(stt_time, 2),
                "duration": res.get("duration"),
            })
            question = en_text
        else:
            res = stt.transcribe(audio, sample_rate=SAMPLE_RATE)
            text = (res.get("text") or "").strip()
            stt_time = time.perf_counter() - t0
            duration = res.get("duration")
            audio_debug(f"stt(en) dur={duration} stt_time={stt_time:.2f}s text={text!r} error={res.get('error')!r}")
            if res.get("error"):
                print(f"STT error: {res['error']}")
            if not text:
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

        if os.getenv("AUDIO_DEBUG_DUMP_ALL", "0").strip().lower() in ("1", "true", "yes", "on"):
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
        except Exception as e:
            print(f"Camera read error: {e}")

        system_prompt = llm.system_prompt
        if memory is not None:
            try:
                system_prompt = memory.build_prompt(llm.system_prompt, person_id=person_id)
                context = (
                    system_prompt[len(llm.system_prompt):].strip()
                    if system_prompt.startswith(llm.system_prompt)
                    else system_prompt
                )
                print(f"[mem] prompt context: {context[:200]}...")
            except Exception as e:
                print(f"[mem] prompt build error: {e}")
                system_prompt = llm.system_prompt

        full = ""
        ttft = None
        vlm_error = None
        t_vlm = time.perf_counter()
        if ru_mode:
            pipeline = StreamingRuPipeline(
                broadcaster=broadcaster,
                translate_fn=tr_en2ru_safe,
                tts=tts,
                console=console,
                vlm_started=t_vlm,
            )
        try:
            try:
                for content, meta in llm.generate_stream(
                    question, system_prompt=system_prompt,
                    images_b64=[frame] if frame else None
                ):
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

            en_answer = full.strip()
            if pipeline is not None:
                answer, translate_time, first_ru_time = pipeline.finish_translation()
            else:
                answer = en_answer
                translate_time = 0.0
                first_ru_time = None

            if not en_answer:
                broadcaster.send({
                    "type": "done",
                    "ttft": round(ttft, 2) if ttft else None,
                    "vlm_time": round(vlm_time, 2),
                    "tokens": 0,
                    "error": vlm_error or "empty VLM response",
                })
                return ""

            if pipeline is None:
                broadcaster.send({"type": "token", "text": answer})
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

            done_msg = {
                "type": "done",
                "ttft": round(ttft, 2) if ttft else None,
                "vlm_time": round(vlm_time, 2),
                "tokens": len(en_answer.split()),
            }
            if ru_mode:
                done_msg.update({
                    "en": en_answer,
                    "ru": answer,
                    "stt_time": round(stt_time, 2),
                    "translate_time": round(translate_time, 2),
                    "first_ru_time": (
                        round(first_ru_time, 2) if first_ru_time is not None else None
                    ),
                })
            broadcaster.send(done_msg)

            if memory is not None:
                event_id = None
                try:
                    event_id = memory.log_event(
                        kind="utterance",
                        speaker_id=str(person_id) if person_id is not None else None,
                        text_ru="",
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

            if pipeline is not None:
                pipeline.wait_tts()
            elif tts is not None:
                try:
                    tts.speak(answer)
                except Exception as e:
                    print(f"TTS error: {e}")
            audio_debug("tts done (returning to main loop for mic.resume)")
            return answer
        finally:
            if pipeline is not None:
                pipeline.shutdown()
    finally:
        if runtime_state is not None:
            try:
                with runtime_state.lock:
                    now_done = time.monotonic()
                    runtime_state.last_utterance_at = now_done
                    runtime_state.last_interaction_at = now_done
                    runtime_state.follow_up_count = 0
            except Exception:
                pass
        if pipeline_busy is not None:
            pipeline_busy.clear()


def main():
    ap = argparse.ArgumentParser(description="Web Vision Chat with mic + STT")
    ap.add_argument("--port", type=int, default=8092,
                    help="Web server port (default 8092; VLM server is on 8090)")
    ap.add_argument("--model", default=None,
                    help="faster-whisper model id (overrides STT_MODEL)")
    args = ap.parse_args()

    assistant_lang = (os.getenv("ASSISTANT_LANG", "en").strip().lower() or "en")
    ru_mode = assistant_lang.startswith("ru")
    stt_model = args.model or os.getenv("STT_MODEL") or ("small" if ru_mode else "base.en")
    stt_lang = os.getenv("STT_LANG") or ("ru" if ru_mode else "en")
    stt_device, stt_compute = resolve_stt_config()
    enable_tts = os.getenv("ENABLE_TTS", "0").strip().lower() in ("1", "true", "yes", "on")
    enable_presence = os.getenv("ENABLE_PRESENCE", "1").strip().lower() in ("1", "true", "yes", "on")
    enable_aec = os.getenv("AEC_ENABLED", "1").strip().lower() in ("1", "true", "yes", "on")
    # INMP441 I2S mic is quiet (~0.0002-0.0003 rms raw): default 20x with tanh soft limiter.
    # parecord --channels=1 downmixes stereo platform-sound (L+R)/2 (-6 dB); left channel only,
    # so effective left-channel gain is MIC_GAIN * 0.5 (~10x at 20). USB webcam mic can set MIC_GAIN=3.0.
    try:
        mic_gain = max(1.0, float(os.getenv("MIC_GAIN", "20.0")))
    except ValueError:
        mic_gain = 20.0
    piper_voice = os.getenv("PIPER_VOICE", "ru_RU-dmitri-medium")
    mic_source_env = (os.getenv("MIC_SOURCE", "") or "").strip()
    tts_sink_env = (os.getenv("TTS_SINK", "") or "").strip()
    print(
        f"[audio] MIC_GAIN={mic_gain} AEC_ENABLED={int(enable_aec)} "
        f"MIC_SOURCE={mic_source_env or '<auto>'} TTS_SINK={tts_sink_env or '<default>'}",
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
    mic = MicRecorder(console, chunk_ms=32, gain=mic_gain)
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
        stt.transcribe(
            np.zeros(SAMPLE_RATE // 2, dtype=np.float32),
            sample_rate=SAMPLE_RATE, task="translate",
        )
        console.print(f"[dim]STT translate warmup: {time.perf_counter() - t_w:.1f}s[/dim]")
    silero_model = load_silero(console)

    # ── Camera setup ───────────────────────────────────────────
    cam = Camera(device=0, width=640, height=360, jpeg_quality=70)
    if not cam.start():
        print("Camera failed")
        sys.exit(1)

    # ── LLM (Cosmos Reason2 VLM) setup ─────────────────────────
    # Curious talking-head persona (<=80 estimated tokens / 320 chars so
    # memory.build_prompt's persona clamp keeps it intact).
    system_prompt = HOST_PERSONA
    llm = LLM(
        model="",
        base_url="http://127.0.0.1:8090",
        backend="openai",
        max_tokens=160,
        temperature=0.7,
        timeout=120.0,
        system_prompt=system_prompt,
    )
    if not llm.load():
        print("LLM connection failed")
        sys.exit(1)

    pipeline_busy = threading.Event()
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

    # ── Optional Piper TTS worker ──────────────────────────────
    tts = None
    if enable_tts:
        from app.piper_tts_client import PiperTTS
        tts = PiperTTS(voice=piper_voice)
        if tts.load():
            console.print(
                f"[dim]TTS: Piper {piper_voice} ready (sink={tts.sink or 'default'})[/dim]"
            )
        else:
            console.print("[yellow]TTS requested but Piper failed to load; continuing text-only[/yellow]")
            tts = None

    broadcaster = Broadcaster()
    broadcaster.configure_speakers(
        lambda: _speaker_state_for_ui(mic, tts),
        mic.select_speaker,
        mic.set_speaker_volume,
    )
    broadcaster.configure_vad(
        lambda: "speaking" if getattr(mic, "speech_active", None) is not None and mic.speech_active.is_set() else "idle"
    )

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
                face_threshold = float(os.getenv("FACE_MATCH_THRESHOLD", "0.42"))
            except ValueError:
                face_threshold = 0.42
            presence_stop = threading.Event()
            presence = PresenceLoop(
                cam, face_recognizer, llm, tts, memory, pipeline_busy, runtime_state,
                presence_stop, mic=mic, ru_mode=ru_mode, console=console,
                persona=system_prompt, face_threshold=face_threshold,
                broadcaster=broadcaster,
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
        f"[dim]Config: lang={assistant_lang} ru_mode={ru_mode} stt={stt_model}/{stt.device}/{stt.compute_type} "
        f"stt_lang={stt_lang} tts={bool(tts)} memory={bool(memory)} presence={bool(presence)}[/dim]"
    )

    # ── Web server ─────────────────────────────────────────────
    def build_info_payload() -> dict:
        plat_short, _plat_full = platform_names()
        vad_state = "speaking" if mic.speech_active.is_set() else "idle"
        stt_label = f"faster-whisper {stt_model} / {stt.device} / {stt.compute_type}"
        vlm_label = llm.model or "unknown"
        tts_label = f"Piper {piper_voice}" if tts else "off"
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
                "stt_model": stt_model,
                "stt_lang": stt_lang,
                "stt_device": stt.device,
                "stt_compute_type": stt.compute_type,
                "tts": bool(tts),
                "piper_voice": piper_voice if tts else None,
                "memory": bool(memory),
                "memory_db": memory.db_path if memory else None,
                "presence": bool(presence),
                "presence_models": presence_models,
                "aec_enabled": enable_aec,
                "mic_gain": mic_gain,
            },
        }

    broadcaster.set_info_provider(build_info_payload)
    start_web_server(broadcaster, host="0.0.0.0", port=args.port)
    time.sleep(0.5)
    broadcaster.send(build_info_payload())

    # ── Background: frame broadcast ────────────────────────────
    threading.Thread(
        target=frame_broadcast,
        args=(cam, broadcaster),
        daemon=True,
        name="frame-broadcast",
    ).start()

    # ── Main loop: VAD -> STT -> VLM (-> translation -> TTS) ───
    vad_cfg = VADConfig(chunk_ms=32)  # match MicRecorder chunk_ms / Silero 512 samples
    try:
        for segment in vad_loop(mic, console, vad_cfg=vad_cfg, silero=silero_model):
            if pipeline_busy.is_set():
                print("[presence] busy with another turn; skipping utterance segment")
                mic.resume()
                continue
            try:
                process_utterance(
                    segment.audio,
                    stt=stt,
                    llm=llm,
                    cam=cam,
                    broadcaster=broadcaster,
                    console=console,
                    ru_mode=ru_mode,
                    tts=tts,
                    memory=memory,
                    runtime_state=runtime_state,
                    voice_embedder=voice_embedder,
                    pipeline_busy=pipeline_busy,
                )
            except Exception as e:
                print(f"Utterance processing error: {e}")
            mic.resume()
    finally:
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
        cam.close()
        mic.stop()


if __name__ == "__main__":
    main()
