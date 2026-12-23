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
"""

import argparse
import os
import sys
import threading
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
from app.pipeline import SAMPLE_RATE, MicRecorder, load_silero, vad_loop, warmup_stt
from app.stt import STT, resolve_stt_config
from app.streaming import StreamingRuPipeline
from app.translate import tr_en2ru, tr_en2ru_safe  # re-exported for tests
from app.web import Broadcaster, start_web_server

console = Console()

FILLERS_RU = {"это", "ну", "эм", "аа", "а", "да", "нет", "спасибо"}
FILLERS_EN = {"um", "uh", "hmm", "mm", "ah", "oh", "eh", "yeah", "yes", "no", "thanks", "thank", "you", "ok", "okay"}


def is_meaningful(text: str, lang: str = "en") -> bool:
    """Drop short filler-only utterances; keep any question."""
    text = (text or "").strip()
    if not text:
        return False
    if "?" in text:
        return True
    words = [
        w for w in text.split()
        if w.strip(".,!;:—-").lower() not in FILLERS_EN
        and w.strip(".,!;:—-").lower() not in FILLERS_RU
    ]
    if lang.startswith("ru"):
        return len(words) >= 2
    return len(words) > 2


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
):
    """Run one utterance through STT -> VLM -> (translation) -> UI -> TTS.

    The caller keeps the mic paused around this call. Always returns a string
    (the final answer text, or '' when skipped/failed) and never raises for
    translation/TTS/VLM errors.
    """
    t0 = time.perf_counter()
    if ru_mode:
        # Single STT pass: Whisper's translate task turns Russian speech into
        # English (shown in the UI/log and sent to the English-only VLM).
        res = stt.transcribe(audio, sample_rate=SAMPLE_RATE, task="translate")
        en_text = (res.get("text") or "").strip()
        stt_time = time.perf_counter() - t0
        if res.get("error"):
            print(f"STT translate error: {res['error']}")
        if not en_text:
            return ""
        console.print(f'You (ru->en): "{en_text}"')
        if not is_meaningful(en_text, "ru"):
            return ""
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
        if res.get("error"):
            print(f"STT error: {res['error']}")
        if not text:
            return ""
        console.print(f'You: "{text}"')
        if not is_meaningful(text, "en"):
            return ""
        broadcaster.send({
            "type": "transcript",
            "text": text,
            "stt_time": round(stt_time, 2),
            "duration": res.get("duration"),
        })
        question = text

    frame = None
    try:
        frame = capture_one_frame(cam)
    except Exception as e:
        print(f"Camera read error: {e}")

    system_prompt = llm.system_prompt
    if memory is not None:
        try:
            system_prompt = memory.build_prompt(llm.system_prompt)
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
    pipeline = None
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
            try:
                memory.log_event(
                    kind="utterance",
                    speaker_id=None,
                    text_ru="",
                    text_en=question,
                    answer_ru=answer if ru_mode else "",
                    answer_en=en_answer,
                    frame_b64_ref=None,
                )
            except Exception as e:
                print(f"[mem] log_event error: {e}")

        if pipeline is not None:
            pipeline.wait_tts()
        elif tts is not None:
            try:
                tts.speak(answer)
            except Exception as e:
                print(f"TTS error: {e}")
        return answer
    finally:
        if pipeline is not None:
            pipeline.shutdown()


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
    piper_voice = os.getenv("PIPER_VOICE", "ru_RU-dmitri-medium")
    memory = open_memory_from_env()

    # ── Mic setup ──────────────────────────────────────────────
    result = find_alsa_device(name_hint="USB Audio")
    if not result:
        print("No mic found!")
        sys.exit(1)
    card, dev, mic_name = result
    hw = f"hw:{card},{dev}"
    mic = MicRecorder(console, chunk_ms=32)
    if not mic.start(hw, mic_hint=mic_name):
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
    cam = Camera(device=0, width=640, height=480, jpeg_quality=70)
    if not cam.start():
        print("Camera failed")
        sys.exit(1)

    # ── LLM (Cosmos Reason2 VLM) setup ─────────────────────────
    if ru_mode:
        system_prompt = (
            "You are Golova, a vision assistant on an NVIDIA Jetson device with a live camera. "
            "The user's question has been translated from Russian into English. "
            "Answer in one or two short sentences of plain English suitable for speech. "
            "Be direct and concise; no lists, no markdown."
        )
    else:
        system_prompt = (
            "You are Golova, a vision assistant on an NVIDIA Jetson device with a live camera. "
            "Answer in one to two sentences. Be direct and concise."
        )
    llm = LLM(
        model="",
        base_url="http://127.0.0.1:8090",
        backend="openai",
        max_tokens=512,
        temperature=0.7,
        timeout=120.0,
        system_prompt=system_prompt,
    )
    if not llm.load():
        print("LLM connection failed")
        sys.exit(1)

    busy = threading.Event()
    summary_worker = None
    if memory is not None:
        try:
            mem_interval = float(os.getenv("MEMORY_SUMMARY_INTERVAL_SECS", "3600"))
        except ValueError:
            mem_interval = 3600.0
        summary_worker = SummaryWorker(
            memory, llm, interval=mem_interval, busy_event=busy, log=print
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

    console.print(
        f"[dim]Config: lang={assistant_lang} ru_mode={ru_mode} stt={stt_model}/{stt.device}/{stt.compute_type} "
        f"stt_lang={stt_lang} tts={bool(tts)} memory={bool(memory)}[/dim]"
    )

    # ── Web server ─────────────────────────────────────────────
    broadcaster = Broadcaster()
    start_web_server(broadcaster, host="0.0.0.0", port=args.port)
    time.sleep(0.5)
    broadcaster.send({
        "type": "info",
        "models": {"vlm": llm.model},
        "platform": "Reachy Mini Vision Chat (audio)",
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
        },
    })

    # ── Background: frame broadcast ────────────────────────────
    threading.Thread(
        target=frame_broadcast,
        args=(cam, broadcaster),
        daemon=True,
        name="frame-broadcast",
    ).start()

    # ── Main loop: VAD -> STT -> VLM (-> translation -> TTS) ───
    vad_cfg = VADConfig()
    try:
        for segment in vad_loop(mic, console, vad_cfg=vad_cfg, silero=silero_model):
            try:
                busy.set()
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
                )
            except Exception as e:
                print(f"Utterance processing error: {e}")
            finally:
                busy.clear()
            mic.resume()
    finally:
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
