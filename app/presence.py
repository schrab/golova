# SPDX-FileCopyrightText: Copyright (c) 2023-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Presence trigger, auto-enrollment helpers and runtime identity state (A2).

PresenceLoop watches the camera on a slow cadence. When a valid face stays
in view for SUSTAINED_LOOK_SECS it triggers one greeting (VLM + optional
translation + Piper TTS), enrolls the visitor's face in SQLite and starts an
async look-description worker. It will not re-trigger while the face stays in
view; only after the face has been absent for FACE_ABSENT_RESET_SECS does the
loop reset and become ready for the next visitor.

A2.5 silent-person re-engagement: if the visitor stays in view and nobody has
spoken SILENT_TIMEOUT_SECS after the system finished speaking (greeting or
last follow-up) or after the visitor's last utterance, the loop asks one short
follow-up question from a different angle (MAX_FOLLOW_UPS times per presence).
The previous greeting text is included in the follow-up prompt to avoid
repeating the same question. Any completed utterance resets the follow-up
budget; face-absent reset clears all follow-up state.

Env overrides (read at import, and overridable per PresenceLoop instance):
  ENABLE_PRESENCE=1              start the loop in run_web_vision_chat_audio.py
  PRESENCE_POLL_SECS=2.5         camera poll cadence
  PRESENCE_SUSTAINED_SECS=3.0    sustained face threshold
  PRESENCE_ABSENT_RESET_SECS=5.0 face-absent reset threshold
  SILENT_TIMEOUT_SECS=12.0       silence before one re-engagement follow-up
  PRESENCE_FOLLOWUP_ENABLED=0    gate for silent follow-ups (default off until main path stable; 1 = on)
  PRESENCE_FOLLOWUP_IDLE_SECS=30 no follow-up this soon after a user utterance
  PRESENCE_FOLLOWUP_MIN_GAP_SECS=30 min gap between follow-ups
  PRESENCE_FRAME_DELTA_THRESHOLD=0.02 coarse 8x8 frame-delta threshold for signature change
  MAX_FOLLOW_UPS=1               follow-up attempts per presence (1 = one retry)
  PRESENCE_CONVERSATION_HOLD_SECS=20.0  no new greeting this soon after any host/user turn
  FACE_MATCH_THRESHOLD=0.5       cosine face match threshold (recognition.py)
  VOICE_MATCH_THRESHOLD=0.55     cosine voice match threshold (recognition.py)
  VOICE_ENROLL_MIN_DURATION=1.5  min utterance duration for voice enrollment
"""

from __future__ import annotations

import base64
import os
import random
import re
import threading
import time
from typing import Optional

import cv2
import numpy as np

from app.memory import HOST_FEW_SHOT_RU, HOST_PERSONA_RU, facts_enabled, few_shot_enabled
from app.prompts import available_packs_dir, get_prompt_pack, load_prompt_pack
from app.pipeline import PipelineState, audio_debug
from app.streaming import sanitize_assistant_text
from app.recognition import FACE_MATCH_THRESHOLD, MATCH_MIN_FACE_WIDTH_RATIO
from app.translate import tr_en2ru_safe


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return float(default)


def _env_int(name: str, default: int) -> int:
    try:
        return int(float(os.getenv(name, str(default))))
    except (TypeError, ValueError):
        return int(default)


PRESENCE_POLL_SECS = _env_float("PRESENCE_POLL_SECS", 2.5)
SUSTAINED_LOOK_SECS = _env_float("PRESENCE_SUSTAINED_SECS", 3.0)
FACE_ABSENT_RESET_SECS = _env_float("PRESENCE_ABSENT_RESET_SECS", 5.0)
SILENT_TIMEOUT_SECS = _env_float("SILENT_TIMEOUT_SECS", 12.0)
PRESENCE_FOLLOWUP_ENABLED = os.getenv("PRESENCE_FOLLOWUP_ENABLED", "0").strip().lower() not in ("0", "false", "no", "off")
PRESENCE_FOLLOWUP_IDLE_SECS = _env_float("PRESENCE_FOLLOWUP_IDLE_SECS", 30.0)
PRESENCE_FOLLOWUP_MIN_GAP_SECS = _env_float("PRESENCE_FOLLOWUP_MIN_GAP_SECS", 30.0)
PRESENCE_FRAME_DELTA_THRESHOLD = _env_float("PRESENCE_FRAME_DELTA_THRESHOLD", 0.02)
MAX_FOLLOW_UPS = _env_int("MAX_FOLLOW_UPS", 1)
PRESENCE_CONVERSATION_HOLD_SECS = _env_float("PRESENCE_CONVERSATION_HOLD_SECS", 20.0)

# English host persona for ASSISTANT_LANG=en / sandwich mode. Externalized in
# prompts/golova_en.json (<=80 estimated tokens / 320 chars; no location wording).
_EN_PACK = load_prompt_pack(available_packs_dir() / "golova_en.json")
HOST_PERSONA = _EN_PACK.persona

# One of these is chosen per new-person greeting (user prompt, not system persona).
GREETING_VARIANTS = [
    # look-focused
    "Greet the person briefly first. Look at the person in the frame. Notice one specific detail — clothing, "
    "an accessory, a distinctive feature — and mention it in a light friendly "
    "way. Then ask one short question about them.",
    # space-focused
    "Look at the frame. Comment on one concrete thing near the person — an "
    "object, a sign, a color, something on the wall — then ask one light question.",
    # self-curious
    "Greet the person briefly. If you don't know where you are or why you're "
    "here, ask them casually — one short question.",
]

FOLLOW_UP_TEMPLATE = (
    "The person hasn't replied to your previous question ({prev}). "
    "Ask a different light question — about them, or something specific you "
    "see in the frame. Don't repeat the previous question."
)

RETURN_VISIT_HINT = (
    "Greet them first, starting with a greeting word. You remember them as {look}{name_part}. "
    "Mention one detail, ask one simple situational question, and address them as you (never as 'that person'). "
    "If you still don't know where you are, you may ask simply."
)


# ── Direct-Russian mode (VLM_DIRECT_RU=1, e.g. Qwen3-VL-2B) ──────────────
# HOST_PERSONA_RU (compact Голова persona) and HOST_FEW_SHOT_RU live in
# app.memory and are imported above; few-shot examples go through the LLM
# message list (VLM_FEW_SHOT=0 disables). Sandwich mode (VLM_DIRECT_RU=0)
# keeps HOST_PERSONA (English) unchanged.

GREETING_VARIANTS_RU = [
    # look-focused
    "Сначала коротко поздоровайся. Посмотри на собеседника в кадре. Заметь одну нейтральную деталь рядом с ним — предмет, цвет, что-то на стене — "
    "и легко упомяни её, обращаясь к собеседнику на «ты». Затем задай один короткий вопрос. Имя не называй совсем: ты его не знаешь. Никогда не говори о себе «Меня зовут …».",
    # space-focused
    "Сначала коротко поздоровайся. Посмотри на кадр. Прокомментируй один конкретный предмет рядом с собеседником — вещь, "
    "знак, цвет, что-то на стене — и задай один лёгкий вопрос. Имя не называй совсем: ты его не знаешь. Никогда не говори о себе «Меня зовут …».",
    # self-curious
    "Коротко поздоровайся. Если не знаешь, где ты или зачем ты здесь, спроси об этом "
    "непринуждённо — один короткий вопрос. Имя не называй совсем: ты его не знаешь. Никогда не говори о себе «Меня зовут …».",
]

FOLLOW_UP_TEMPLATE_RU = (
    "Человек не ответил на твой предыдущий вопрос ({prev}). Задай другой лёгкий вопрос — "
    "о нём или о чём-то конкретном, что видишь в кадре. Не повторяй предыдущий вопрос."
)

RETURN_VISIT_HINT_RU = (
    "Сначала поприветствуй собеседника, начиная со слова «Привет» или «Здравствуй». "
    "Ты уже встречал этого собеседника{name_part} — имя назови один раз, если оно указано. Упомяни одну деталь в кадре рядом с ним и задай один простой вопрос. "
    "Обращайся к собеседнику на «ты», не называй его человеком в кадре и не описывай его в третьем лице. "
    "Если всё ещё не знаешь, где ты, можешь спросить просто."
)

def _find_context_trigger(question: str, *, include_en: bool = True, include_ru: bool = True):
    """Return the first matching fact-trigger regex match from the active pack."""
    pack = get_prompt_pack()
    if include_en:
        for pattern in pack.compiled_patterns("facts_extraction", "trigger_patterns_en"):
            m = pattern.search(question or "")
            if m:
                return m
    if include_ru:
        for pattern in pack.compiled_patterns("facts_extraction", "trigger_patterns_ru"):
            m = pattern.search(question or "")
            if m:
                return m
    return None


_FACT_FALLBACK_RE = re.compile(
    r"\b((?:this is|this place is|we are in|we'?re in|you are in|you'?re in|"
    r"welcome to|here is|here'?s)\s+[^.!?]+)",
    re.IGNORECASE,
)
_FACT_PLACE_WORD_RE = re.compile(
    r"\b(art|gallery|museum|exhibition|room|space|place|studio|workshop|shop|store|"
    r"office|home|house|building|hall|center|centre|town|city|street|floor|stage|"
    r"theater|theatre|park|school|university|club|cafe|restaurant|library|factory|"
    r"lab|venue|location|area)\b",
    re.IGNORECASE,
)


def _fallback_fact(question: str) -> Optional[str]:
    """Deterministic fallback when the small VLM replies 'none' for a clear place statement."""
    if not question:
        return None
    m = _FACT_FALLBACK_RE.search(question)
    if not m:
        return None
    phrase = " ".join(m.group(1).strip(" ,;:").split())
    if len(phrase) < 4 or not _FACT_PLACE_WORD_RE.search(phrase):
        return None
    return phrase[0].upper() + phrase[1:] if phrase else None


def _fallback_fact_ru(question: str) -> Optional[str]:
    """Russian fallback for a clear place statement in direct_ru mode."""
    m = _find_context_trigger(question, include_en=False, include_ru=True)
    if not m:
        return None
    phrase = " ".join(m.group(0).strip(" ,;:").split())
    return phrase[0].upper() + phrase[1:] if phrase else None


def _short(text: Optional[str], max_words: int = 10) -> str:
    """Shorten a previous question to ~10 words for the follow-up prompt."""
    words = (text or "").split()
    if len(words) <= max_words:
        return " ".join(words)
    return " ".join(words[:max_words]) + "…"


def extract_context_fact(question: str, answer_en: str, llm) -> Optional[str]:
    """Small text-only VLM call to extract a where/purpose fact from the conversation."""
    prompt = (
        f"Person: {question or ''}\n\n"
        f"{get_prompt_pack().facts_extraction['fallback_vlm_prompt']}"
    )
    raw = _query_vlm(
        llm,
        prompt,
        system_prompt="You extract one short fact. Reply with one short sentence or 'none'.",
        max_tokens=32,
        temperature=0.0,
    )
    if not raw:
        return None
    first = " ".join(raw.splitlines()[0].split()).strip().strip('"').strip("'").strip()
    if first.lower().startswith("fact:"):
        first = first[5:].strip()
    first = first.lstrip("-• ").strip().strip('"').strip("'").strip()
    norm = first.strip(".!").strip().lower()
    if not first or norm in ("none", "no", "n/a", "unknown", "no fact", "nothing", "no facts"):
        return _fallback_fact(question) or _fallback_fact_ru(question)
    if len(first) > 200:
        first = first[:199].rstrip() + "…"
    return first


def learn_context_fact(
    memory,
    question: str,
    answer_en: str,
    llm,
    source_event_id: Optional[int] = None,
    log=print,
) -> Optional[str]:
    """Post-response facts hook, gated by a context-trigger regex on the transcript."""
    if memory is None or not facts_enabled():
        return None
    if not _find_context_trigger(question):
        return None
    try:
        fact = extract_context_fact(question, answer_en, llm)
        if not fact:
            return None
        fid = memory.add_fact(fact, source_event_id=source_event_id)
        if fid and log:
            log(f"[mem] context fact saved: {fact} (#{fid})")
        return fact
    except Exception as exc:
        if log:
            log(f"[mem] fact extraction error: {exc}")
        return None


class RuntimeState:
    """Shared identity state between the presence loop and utterance pipeline."""

    def __init__(self):
        self.lock = threading.Lock()
        self.current_person_id: Optional[int] = None
        self.conversation_active: bool = False
        self.greeting_finished_at: Optional[float] = None
        self.last_utterance_at: Optional[float] = None
        self.follow_up_count: int = 0
        self.last_greeting_en: Optional[str] = None
        self.last_turn_kind: Optional[str] = None  # "vision" | "text" | None
        self.last_followup_at: Optional[float] = None
        self.last_presence_signature = None  # (person_id, face_count, 8x8 grid tuple)
        self.last_face_set: Optional[tuple] = None  # (sorted person ids, face_count)
        # Survives face-absent resets: suppresses unsolicited greetings right after a turn.
        self.last_interaction_at: Optional[float] = None


def frame_to_b64(frame, quality: int = 70) -> Optional[str]:
    """Base64 JPEG for a BGR ndarray (or pass through an existing b64 str)."""
    if frame is None:
        return None
    if isinstance(frame, str):
        return frame
    if not isinstance(frame, np.ndarray) or frame.size == 0:
        return None
    ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        return None
    return base64.b64encode(jpg.tobytes()).decode("ascii")


def _query_vlm(
    vlm,
    prompt: str,
    *,
    system_prompt: Optional[str] = None,
    frame=None,
    max_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
    few_shot: Optional[list] = None,
) -> str:
    """Call the real LLM.generate_stream or a minimal fake .query(frame, prompt)."""
    if hasattr(vlm, "generate_stream"):
        kwargs = {"system_prompt": system_prompt}
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        if temperature is not None:
            kwargs["temperature"] = temperature
        if few_shot is not None:
            kwargs["few_shot"] = few_shot
        if frame is not None:
            b64 = frame_to_b64(frame)
            if b64:
                kwargs["images_b64"] = [b64]
        chunks = []
        for content, _meta in vlm.generate_stream(prompt, **kwargs):
            if content:
                chunks.append(content)
        return "".join(chunks).strip()
    if hasattr(vlm, "query"):
        try:
            out = vlm.query(frame, prompt, system_prompt=system_prompt)
        except TypeError:
            out = vlm.query(frame, prompt)
        return (out or "").strip() if isinstance(out, str) else ""
    return ""


# Name extraction regexes live in the active prompt pack (patterns_en/patterns_ru).
_NAME_STOPWORDS = {
    "hungry", "tired", "fine", "good", "here", "ready", "sorry", "from", "looking",
    "happy", "sad", "just", "not", "the", "this", "that", "russian", "english",
    "golova", "okay", "sure", "done", "back", "still", "also", "very", "going",
    "here", "really", "working", "wearing", "curious", "nice", "great", "ok",
}
_NAME_ATTEMPT_RE = re.compile(
    r"(?i:\bname\b|\bnamed\b|\bcalled\b|call me|меня зовут|мо[её] имя|звать|зовут)"
    r"|(?i:\bi'?m|\bi am|\bthis is)\s+[A-ZА-ЯЁ][a-zа-яё]{2,}"
)


def _matched_name(m) -> str:
    groups = m.groupdict()
    if groups.get("name"):
        return str(groups["name"]).strip()
    if m.lastindex:
        return (m.group(1) or "").strip()
    return ""


def extract_name_from_text(text: str) -> Optional[str]:
    """Regex name extraction for 'my name is Ivan', "I'm Ivan", 'This is Ivan', 'Ivan here'."""
    if not text:
        return None
    pack = get_prompt_pack()
    for pattern in pack.compiled_patterns("name_extraction", "patterns_en"):
        m = pattern.search(text)
        if m:
            candidate = _matched_name(m)
            if candidate and candidate.lower() not in _NAME_STOPWORDS:
                return candidate
    for pattern in pack.compiled_patterns("name_extraction", "patterns_ru"):
        m = pattern.search(text)
        if m:
            candidate = _matched_name(m)
            if candidate:
                return candidate
    return None


def extract_name_via_vlm(question: str, answer_en: str, llm) -> Optional[str]:
    """Tiny text-only VLM fallback used when a name attempt is detected."""
    transcript = f"Person: {question or ''}\nAssistant: {answer_en or ''}".strip()
    prompt = f"{transcript}\n\n{get_prompt_pack().name_extraction['fallback_vlm_prompt']}"
    raw = _query_vlm(
        llm,
        prompt,
        system_prompt="You extract a person's name. Reply with just the name or 'none'.",
        max_tokens=16,
        temperature=0.0,
    )
    if not raw:
        return None
    first = raw.splitlines()[0].strip().strip('"').strip("'").strip(".").strip()
    if not first or first.lower() in ("none", "no name", "unknown", "n/a", "null"):
        return None
    m = re.match(
        r"^([A-Za-zА-Яа-яЁё][A-Za-zА-Яа-яЁё'’-]{1,20})"
        r"(?:\s+([A-Za-zА-Яа-яЁё][A-Za-zА-Яа-яЁё'’-]{1,20}))?$",
        first,
    )
    if not m:
        return None
    words = [w for w in m.groups() if w]
    if any(
        w.lower() in _NAME_STOPWORDS
        or w.lower() in {"no", "idea", "none", "not", "unknown", "sorry", "guess", "what"}
        for w in words
    ):
        return None
    if len(words) == 2 and not (words[0][0].isupper() and words[1][0].isupper()):
        return None
    return first


def learn_person_name(
    memory,
    person_id: Optional[int],
    question: str,
    answer_en: str,
    llm,
    log=print,
) -> Optional[str]:
    """Try regex then VLM fallback to learn an unnamed visitor's name."""
    if memory is None or person_id is None:
        return None
    try:
        person = memory.get_person(int(person_id))
    except Exception:
        return None
    if not person or (person.get("name") or "").strip():
        return None
    combined = f"{question or ''} {answer_en or ''}".strip()
    name = extract_name_from_text(question) or extract_name_from_text(combined)
    if not name and _NAME_ATTEMPT_RE.search(combined):
        name = extract_name_via_vlm(question, answer_en, llm)
    if name:
        try:
            memory.update_person_name(int(person_id), name)
            if log:
                log(f"[mem] learned name: {name} (#{person_id})")
        except Exception as exc:
            if log:
                log(f"[mem] name update error: {exc}")
            return None
        return name
    return None


class DescriptionWorker(threading.Thread):
    """One-shot async VLM call that writes a short look description for a person."""

    def __init__(self, vlm, memory, person_id: int, frame, log=print):
        super().__init__(daemon=True, name=f"look-desc-{person_id}")
        self.vlm = vlm
        self.memory = memory
        self.person_id = int(person_id)
        self.frame = frame.copy() if isinstance(frame, np.ndarray) else frame
        self._log = log

    def run(self) -> None:
        try:
            prompt = "Describe the person in this frame in ≤15 words. Output only the description."
            desc = _query_vlm(
                self.vlm,
                prompt,
                system_prompt="You describe people briefly. Output only a short description.",
                frame=self.frame,
                max_tokens=32,
                temperature=0.2,
            )
            desc = " ".join((desc or "").split()).strip().strip('"').strip()
            if desc:
                self.memory.update_person_look_description(self.person_id, desc)
                if self._log:
                    self._log(f"[presence] look description #{self.person_id}: {desc[:80]}")
        except Exception as exc:
            if self._log:
                self._log(f"[presence] description error: {exc}")


class PresenceLoop(threading.Thread):
    """Camera presence trigger with sustained-look and leave/reset policy."""

    def __init__(
        self,
        camera,
        face_recognizer,
        vlm,
        tts,
        memory,
        pipeline_busy: threading.Event,
        runtime_state: RuntimeState,
        stop_event: threading.Event,
        *,
        mic=None,
        ru_mode: bool = False,
        direct_ru: bool = False,
        translator=None,
        console=None,
        persona: Optional[str] = None,
        poll_secs: Optional[float] = None,
        sustained_secs: Optional[float] = None,
        absent_reset_secs: Optional[float] = None,
        silent_timeout_secs: Optional[float] = None,
        followup_enabled: Optional[bool] = None,
        followup_idle_secs: Optional[float] = None,
        followup_min_gap_secs: Optional[float] = None,
        frame_delta_threshold: Optional[float] = None,
        followup_require_change: bool = True,
        max_follow_ups: Optional[int] = None,
        conversation_hold_secs: Optional[float] = None,
        face_threshold: Optional[float] = None,
        match_min_width_ratio: Optional[float] = None,
        clock=None,
        broadcaster=None,
        state_machine=None,
        leds=None,
        conversation=None,
        log=print,
    ):
        super().__init__(daemon=True, name="presence")
        self.camera = camera
        self.face_recognizer = face_recognizer
        self.vlm = vlm
        self.tts = tts
        self.memory = memory
        self.pipeline_busy = pipeline_busy
        self.runtime_state = runtime_state
        self.stop_event = stop_event
        self.mic = mic
        self.ru_mode = bool(ru_mode)
        self.direct_ru = bool(direct_ru)
        self.translator = translator or tr_en2ru_safe
        self.console = console
        self.persona = persona if persona is not None else (getattr(vlm, "system_prompt", "") or "")
        self.poll_secs = PRESENCE_POLL_SECS if poll_secs is None else float(poll_secs)
        self.sustained_secs = SUSTAINED_LOOK_SECS if sustained_secs is None else float(sustained_secs)
        self.absent_reset_secs = FACE_ABSENT_RESET_SECS if absent_reset_secs is None else float(absent_reset_secs)
        self.silent_timeout_secs = SILENT_TIMEOUT_SECS if silent_timeout_secs is None else float(silent_timeout_secs)
        self.followup_enabled = PRESENCE_FOLLOWUP_ENABLED if followup_enabled is None else bool(followup_enabled)
        self.followup_idle_secs = (
            PRESENCE_FOLLOWUP_IDLE_SECS if followup_idle_secs is None else float(followup_idle_secs)
        )
        self.followup_min_gap_secs = (
            PRESENCE_FOLLOWUP_MIN_GAP_SECS if followup_min_gap_secs is None else float(followup_min_gap_secs)
        )
        self.frame_delta_threshold = (
            PRESENCE_FRAME_DELTA_THRESHOLD if frame_delta_threshold is None else float(frame_delta_threshold)
        )
        self.followup_require_change = bool(followup_require_change)
        self.max_follow_ups = MAX_FOLLOW_UPS if max_follow_ups is None else int(max_follow_ups)
        self.conversation_hold_secs = (
            PRESENCE_CONVERSATION_HOLD_SECS if conversation_hold_secs is None else float(conversation_hold_secs)
        )
        self.face_threshold = FACE_MATCH_THRESHOLD if face_threshold is None else float(face_threshold)
        self.match_min_width_ratio = (
            MATCH_MIN_FACE_WIDTH_RATIO if match_min_width_ratio is None else float(match_min_width_ratio)
        )
        self._clock = clock or time.monotonic
        self.broadcaster = broadcaster
        self.state_machine = state_machine
        self.leds = leds
        self.conversation = conversation
        self._log = log

        self.last_face_seen: Optional[float] = None
        self.face_present_since: Optional[float] = None
        self.triggered = False
        self._desc_threads: list[DescriptionWorker] = []
        self._last_greeting = None
        self._last_follow_up = None
        self._cancel_lock = threading.Lock()
        self._active_speech_cancel: Optional[threading.Event] = None

    def stop(self) -> None:
        self.stop_event.set()

    def interrupt(self) -> bool:
        """Stop an in-flight greeting/follow-up spoken reply (user speech_start).

        Main chat TTS and presence TTS share one PiperTTS; without this a
        user speaking over a greeting/follow-up caused the two TTS replies to
        overlap (heard as distorted/double voice).
        """
        with self._cancel_lock:
            ev = self._active_speech_cancel
            if ev is None or ev.is_set():
                return False
            ev.set()
        stop = getattr(self.tts, "stop_playback", None)
        if callable(stop):
            try:
                stop()
            except Exception:
                pass
        return True

    def _get_frame(self):
        if hasattr(self.camera, "get_frame"):
            return self.camera.get_frame()
        if hasattr(self.camera, "latest_raw"):
            return self.camera.latest_raw()
        if hasattr(self.camera, "read_raw_live"):
            return self.camera.read_raw_live()
        return None

    def run(self) -> None:
        while not self.stop_event.is_set():
            try:
                frame = self._get_frame()
                now = self._clock()
                if frame is None:
                    self._handle_face_absent(now)
                else:
                    faces = self.face_recognizer.detect(frame)
                    best = self.face_recognizer.pick_best(faces, frame.shape) if faces else None
                    if best is not None:
                        self._handle_face_present(best, frame, now, face_count=len(faces))
                    else:
                        self._handle_face_absent(now)
            except Exception as exc:
                self._log(f"[presence] loop error: {exc}")
            self.stop_event.wait(self.poll_secs)

    def _user_speaking(self) -> bool:
        ev = getattr(self.mic, "speech_active", None)
        return bool(ev is not None and ev.is_set())

    @staticmethod
    def _frame_grid(frame) -> tuple:
        """Coarse 8x8 grayscale mean grid signature for a camera frame."""
        if frame is None:
            return ()
        try:
            arr = frame
            if isinstance(arr, str):
                return (float(len(arr) % 997),)
            if not isinstance(arr, np.ndarray) or arr.size == 0:
                return ()
            if arr.ndim == 3:
                gray = arr.mean(axis=2) if arr.shape[2] >= 3 else arr[:, :, 0]
            else:
                gray = arr
            gray = np.asarray(gray, dtype=np.float64)
            if gray.size == 0:
                return ()
            # Resize/crop to 8x8 block means without cv2 dependency on size.
            h, w = gray.shape
            gh = max(1, h // 8)
            gw = max(1, w // 8)
            cropped = gray[: gh * 8, : gw * 8]
            if cropped.shape[0] < 8 or cropped.shape[1] < 8:
                gray2 = np.resize(gray, (8, 8))
                return tuple(float(round(float(v) / 255.0, 4)) for v in gray2.ravel())
            blocks = cropped.reshape(8, gh, 8, gw).mean(axis=(1, 3))
            scale = 255.0 if float(blocks.max(initial=0) or 0) > 2.0 else 1.0
            return tuple(float(round(float(v) / scale, 4)) for v in blocks.ravel())
        except Exception:
            return ()

    def _presence_signature(self, face, frame, person_id=None, face_count: int = 1):
        try:
            pid = int(person_id) if person_id is not None else None
        except Exception:
            pid = None
        try:
            fc = int(face_count or 1)
        except Exception:
            fc = 1
        return (pid, fc, self._frame_grid(frame))

    def _signature_face_set(self, sig) -> tuple:
        if not sig:
            return ((), 0)
        pid, fc = sig[0], sig[1]
        return (((pid,) if pid is not None else ()), int(fc or 0))

    def _signature_changed(self, old, new) -> bool:
        if old is None:
            return True
        if not new:
            return False
        if old[0] != new[0] or old[1] != new[1]:
            return True
        old_grid, new_grid = old[2] if len(old) > 2 else (), new[2] if len(new) > 2 else ()
        if not old_grid or not new_grid or len(old_grid) != len(new_grid):
            return True
        delta = sum(abs(float(a) - float(b)) for a, b in zip(old_grid, new_grid)) / float(len(new_grid))
        return delta > float(self.frame_delta_threshold)

    def _followup_gate(self, face, frame, now: float, face_count: int = 1) -> tuple[bool, str]:
        """Return (allowed, reason) for a silent presence follow-up."""
        if not self.followup_enabled:
            return False, "disabled"
        if self.pipeline_busy.is_set():
            return False, "pipeline_busy"
        sm = getattr(self, "state_machine", None)
        if sm is not None:
            try:
                if getattr(sm, "state", None) != PipelineState.IDLE:
                    return False, "state_not_idle"
            except Exception:
                pass
        if self._user_speaking():
            return False, "vad_speaking"
        with self.runtime_state.lock:
            last_utt = self.runtime_state.last_utterance_at
            last_follow = self.runtime_state.last_followup_at
            last_sig = self.runtime_state.last_presence_signature
            last_kind = self.runtime_state.last_turn_kind
            person_id = self.runtime_state.current_person_id
        if last_utt is not None and 0 <= (now - float(last_utt)) < float(self.followup_idle_secs):
            return False, f"recent_utterance({now - float(last_utt):.1f}s<{self.followup_idle_secs:.1f}s)"
        if last_follow is not None and 0 <= (now - float(last_follow)) < float(self.followup_min_gap_secs):
            return False, f"min_gap({now - float(last_follow):.1f}s<{self.followup_min_gap_secs:.1f}s)"
        sig = self._presence_signature(face, frame, person_id=person_id, face_count=face_count)
        if self.followup_require_change and last_sig is not None and not self._signature_changed(last_sig, sig):
            return False, "signature_unchanged"
        if last_kind not in (None, "vision") and last_sig is not None:
            if self._signature_face_set(sig) == self._signature_face_set(last_sig):
                return False, "text_turn_face_set_unchanged"
        return True, "ok"

    def _handle_face_present(self, face, frame, now: float, face_count: int = 1) -> None:
        self.last_face_seen = now
        if self.face_present_since is None:
            self.face_present_since = now
        if not self.triggered:
            if now - self.face_present_since >= self.sustained_secs and not self.pipeline_busy.is_set():
                with self.runtime_state.lock:
                    last_interaction = self.runtime_state.last_interaction_at
                hold_active = (
                    last_interaction is not None
                    and 0 <= (now - last_interaction) < self.conversation_hold_secs
                )
                if self._user_speaking():
                    audio_debug(
                        f"presence skipped: vad_speaking trigger "
                        f"(sustained={now - self.face_present_since:.1f}s)"
                    )
                elif hold_active:
                    audio_debug(
                        f"presence skipped: conversation_hold "
                        f"({now - last_interaction:.1f}s < {self.conversation_hold_secs:.1f}s)"
                    )
                elif self._trigger(face, frame, now):
                    self.triggered = True
            return

        # A2.5: face still present and post-greeting silence reached the timeout.
        # Never pause the mic while VAD reports an in-progress phrase: a greeting or
        # follow-up would cut the speaker off mid-utterance.
        if self.pipeline_busy.is_set():
            return
        with self.runtime_state.lock:
            finished = self.runtime_state.greeting_finished_at
            last_utt = self.runtime_state.last_utterance_at
            count = int(self.runtime_state.follow_up_count or 0)
            last_greeting = self.runtime_state.last_greeting_en
        if finished is None or count >= self.max_follow_ups:
            return
        reference = finished if last_utt is None else max(finished, last_utt)
        if now - reference >= self.silent_timeout_secs:
            if self._user_speaking():
                audio_debug(
                    f"presence skipped: vad_speaking follow-up "
                    f"(silent={now - reference:.1f}s)"
                )
                return
            allowed, reason = self._followup_gate(face, frame, now, face_count=face_count)
            if not allowed:
                audio_debug(f"presence skipped: followup_gate {reason}")
                return
            self._send_follow_up(face, frame, now, last_greeting)

    def _handle_face_absent(self, now: float) -> None:
        if self.last_face_seen is not None and now - self.last_face_seen >= self.absent_reset_secs:
            self.triggered = False
            self.face_present_since = None
            with self.runtime_state.lock:
                self.runtime_state.current_person_id = None
                self.runtime_state.conversation_active = False
                self.runtime_state.greeting_finished_at = None
                self.runtime_state.last_utterance_at = None
                self.runtime_state.follow_up_count = 0
                self.runtime_state.last_greeting_en = None
                self.runtime_state.last_followup_at = None
                self.runtime_state.last_presence_signature = None
                self.runtime_state.last_face_set = None
                self.runtime_state.last_turn_kind = None

    def _broadcast_presence(self, response_en: str, spoken: str, kind: str, person_id, person=None, timings=None):
        """Mirror a presence greeting/follow-up into the Web UI chat log."""
        b = self.broadcaster
        if b is None or not response_en:
            return
        if isinstance(timings, (int, float)):
            timings = {"vlm": float(timings)}
        timings = timings or {}
        text = spoken or response_en
        try:
            if not (isinstance(timings, dict) and timings.get("posted")):
                b.send({"type": "token", "text": text})
            b.send({
                "type": "done",
                "ttft": None,
                "vlm_time": round(float(timings.get("vlm", 0.0)), 2),
                "translate_time": round(float(timings.get("translate", 0.0)), 2),
                "tts_time": round(float(timings.get("tts", 0.0)), 2),
                "total_time": round(float(timings.get("total", 0.0)), 2),
                "tokens": len(response_en.split()),
                "presence": kind,
                "person_id": person_id,
                "speaker": (person or {}).get("name"),
                "en": response_en,
                "ru": spoken if self.ru_mode else "",
            })
        except Exception as exc:
            self._log(f"[presence] broadcast error: {exc}")

    def _presence_led(self, state: str) -> None:
        """Set LED state for presence speech only while the turn FSM is IDLE."""
        if self.leds is None:
            return
        try:
            sm = self.state_machine
            if sm is not None and getattr(sm, "state", None) != PipelineState.IDLE:
                return
            self.leds.set_state(state)
        except Exception:
            pass

    def _presence_pulse_camera(self) -> None:
        if self.leds is not None:
            try:
                self.leds.pulse_camera(0.25)
            except Exception:
                pass

    def _generate_and_speak(self, frame, system_prompt: str, prompt: str, *, max_tokens: int = 64, temperature: float = 0.7, known_name: str = ""):
        """Shared VLM -> optional ru translation -> Piper TTS path for greeting/follow-up.

        Returns (response_en, spoken, timings) where timings separates VLM generation
        from translation and blocking TTS playback. Returns response_en=None when
        interrupted by user speech so callers skip broadcasting a cancelled reply.
        """
        cancel_ev = threading.Event()
        with self._cancel_lock:
            self._active_speech_cancel = cancel_ev
        t_gen = time.perf_counter()
        vlm_elapsed = 0.0
        translate_elapsed = 0.0
        tts_elapsed = 0.0
        posted = False  # token already mirrored to UI before playback
        self._presence_led("THINKING")

        def _timings():
            return {
                "vlm": vlm_elapsed,
                "translate": translate_elapsed,
                "tts": tts_elapsed,
                "total": time.perf_counter() - t_gen,
                "posted": posted,
            }

        try:
            response_en = _query_vlm(
                self.vlm,
                prompt,
                system_prompt=system_prompt,
                frame=frame,
                max_tokens=max_tokens,
                temperature=temperature,
                few_shot=HOST_FEW_SHOT_RU if (self.direct_ru and few_shot_enabled()) else None,
            )
            vlm_elapsed = time.perf_counter() - t_gen
            if cancel_ev.is_set():
                return None, "", _timings()
            spoken = ""
            if response_en:
                if self.ru_mode and not self.direct_ru:
                    t_tr = time.perf_counter()
                    try:
                        spoken = self.translator(response_en) or response_en
                    except Exception as exc:
                        self._log(f"[trans] presence en2ru failed: {exc}; using English")
                        spoken = response_en
                    translate_elapsed = time.perf_counter() - t_tr
                else:
                    spoken = response_en
                spoken = sanitize_assistant_text(spoken or "")
                if self.direct_ru:
                    response_en = spoken
                if cancel_ev.is_set():
                    return None, "", _timings()
                if not known_name and spoken:
                    spoken = re.sub(r"\b[МмТт]еня зовут [А-ЯЁA-Z][\w-]*\.?\s*", "", spoken)
                    spoken = re.sub(r"\b[Тт]ебя зовут [А-ЯЁA-Z][\w-]*\.?\s*", "", spoken).strip()
                    if self.direct_ru:
                        response_en = spoken
                # Re-check busy gate right before speaking: a user turn (e.g. sing)
                # may have started while the VLM generated this greeting.
                if self.pipeline_busy is not None and self.pipeline_busy.is_set():
                    return None, "", _timings()
                if self.state_machine is not None and self.state_machine.state != PipelineState.IDLE:
                    return None, "", _timings()
                if self.broadcaster is not None and spoken:
                    try:
                        self.broadcaster.send({"type": "token", "text": spoken})
                        posted = True
                    except Exception:
                        posted = False
                if self.tts is not None:
                    self._presence_led("SPEAKING")
                    self._log(f"[presence] tts speaker={getattr(self.tts, 'voice', None)} provider={getattr(self.tts, 'provider', None)}")
                    t_tts = time.perf_counter()
                    try:
                        try:
                            self.tts.speak(spoken, cancel_event=cancel_ev)
                        except TypeError as exc:
                            # Test doubles / older TTS clients with speak(text) only.
                            if "cancel_event" in str(exc):
                                self.tts.speak(spoken)
                            else:
                                raise
                    except Exception as exc:
                        self._log(f"[presence] TTS error: {exc}")
                    tts_elapsed = time.perf_counter() - t_tts
                else:
                    self._log(f"[presence] (no TTS) {spoken[:160]!r}")
            if cancel_ev.is_set():
                if posted and self.broadcaster is not None:
                    try:
                        self.broadcaster.send({
                            "type": "done",
                            "interrupted": True,
                            "presence": "presence",
                            "en": response_en,
                            "ru": spoken if self.ru_mode else "",
                            "tokens": len((response_en or "").split()),
                        })
                    except Exception:
                        pass
                return None, "", _timings()
            return response_en, spoken, _timings()
        finally:
            self._presence_led("IDLE")
            with self._cancel_lock:
                if self._active_speech_cancel is cancel_ev:
                    self._active_speech_cancel = None

    def _release_busy(self):
        """Clear busy only when the turn state machine (if any) is IDLE."""
        sm = self.state_machine
        if sm is not None:
            if sm.state == PipelineState.IDLE:
                self.pipeline_busy.clear()
            return
        self.pipeline_busy.clear()

    def _pause_mic_if_quiet(self) -> tuple[bool, bool]:
        """Atomically check VAD speech state and pause mic; returns (ok, paused)."""
        if self._user_speaking():
            return False, False
        if self.mic is None:
            return True, False
        fn = getattr(self.mic, "pause_if_quiet", None)
        if callable(fn):
            try:
                if not fn():
                    return False, False
                return True, True
            except Exception:
                return True, False
        try:
            self.mic.pause()
            return True, True
        except Exception:
            return True, False

    def _trigger(self, face, frame, now: float) -> bool:
        if self.pipeline_busy.is_set():
            return False
        if self._user_speaking():
            audio_debug("presence skipped: vad_speaking trigger (pre-check)")
            return False
        self.pipeline_busy.set()
        # Never pause the mic during TTS: AEC removes echo and VAD stays alive.
        if self._user_speaking():
            audio_debug("presence skipped: vad_speaking trigger (re-check)")
            self._release_busy()
            return False
        try:
            if self.conversation is not None:
                try:
                    self.conversation.clear()
                except Exception:
                    pass
            wall = time.time()
            person_id: Optional[int] = None
            is_new = False
            person = None
            frame_w = None
            if isinstance(frame, np.ndarray) and frame.ndim >= 2:
                frame_w = float(frame.shape[1])
            face_w_ratio = 1.0
            if frame_w and face_w_ratio:
                try:
                    face_w_ratio = float(face.bbox[2]) / frame_w
                except Exception:
                    face_w_ratio = 1.0
            can_match = bool(
                self.memory is not None
                and getattr(face, "embedding", None) is not None
                and face_w_ratio >= self.match_min_width_ratio
            )
            if self.memory is not None and face_w_ratio < self.match_min_width_ratio:
                self._log(
                    f"[presence] face too small for match/enroll: width={face_w_ratio:.2f} "
                    f"(<{self.match_min_width_ratio:.2f}); greeting only"
                )
            if can_match:
                try:
                    nearest_id, nearest_score = self.memory.nearest_person_by_face(face.embedding)
                    person_id = (
                        nearest_id
                        if nearest_id is not None and nearest_score >= self.face_threshold
                        else None
                    )
                    if person_id is None:
                        person_id = self.memory.create_person(face.embedding, first_seen=wall)
                        is_new = True
                        if nearest_id is not None and nearest_score >= 0.35:
                            self._log(
                                f"[presence] possible duplicate face: new #{person_id} "
                                f"cosine={nearest_score:.3f} with #{nearest_id} "
                                f"(below {self.face_threshold:.2f} threshold; review with --persons)"
                            )
                    else:
                        if nearest_score < 0.5:
                            self._log(
                                f"[presence] low-confidence face match person=#{person_id} "
                                f"cosine={nearest_score:.3f} (threshold {self.face_threshold:.2f}; review)"
                            )
                        self.memory.increment_encounter(person_id, wall)
                    person = self.memory.get_person(person_id)
                except Exception as exc:
                    self._log(f"[presence] person store error: {exc}")
                    person_id = None

            with self.runtime_state.lock:
                self.runtime_state.current_person_id = person_id
                self.runtime_state.conversation_active = True
                self.runtime_state.greeting_finished_at = None
                self.runtime_state.last_utterance_at = None
                self.runtime_state.follow_up_count = 0
                self.runtime_state.last_greeting_en = None
                self.runtime_state.last_followup_at = None
                self.runtime_state.last_presence_signature = None
                self.runtime_state.last_face_set = None

            system_prompt = self.persona or ""
            if self.memory is not None and person_id is not None:
                try:
                    system_prompt = self.memory.build_prompt(
                        system_prompt, person_id=person_id, mode="returning"
                    )
                except Exception as exc:
                    self._log(f"[presence] prompt build error: {exc}")

            variants = GREETING_VARIANTS_RU if self.direct_ru else GREETING_VARIANTS
            return_hint = RETURN_VISIT_HINT_RU if self.direct_ru else RETURN_VISIT_HINT
            if person_id is None or is_new:
                greeting_prompt = random.choice(variants)
            else:
                look = ((person or {}).get("look_description") or "").strip().rstrip(".")
                if look:
                    look = look[:1].lower() + look[1:]
                name = ((person or {}).get("name") or "").strip()
                if self.direct_ru:
                    name_part = f" (имя: {name})" if name else ""
                    if not look:
                        look = "кто-то, кого ты уже встречал"
                else:
                    name_part = f", named {name}" if name else ""
                    if not look:
                        look = "someone you have met before"
                greeting_prompt = return_hint.format(look=look, name_part=name_part)
            self._presence_pulse_camera()
            response_en, spoken, gen_timings = self._generate_and_speak(
                frame, system_prompt, greeting_prompt, max_tokens=64, temperature=0.7,
                known_name=(((person or {}).get("name") or "") if (person_id is not None and not is_new) else ""),
            )
            if response_en:
                self._last_greeting = (response_en, spoken)
                if self.conversation is not None:
                    try:
                        self.conversation.add_assistant(spoken or response_en)
                    except Exception:
                        pass
                self._broadcast_presence(response_en, spoken, "greeting", person_id, person, gen_timings)
                self._log(
                    f"[presence] greeting person=#{person_id} new={is_new} "
                    f"name={(person or {}).get('name')} met={(person or {}).get('encounter_count')} "
                    f"vlm={gen_timings['vlm']:.2f}s trans={gen_timings['translate']:.2f}s "
                    f"tts={gen_timings['tts']:.2f}s total={gen_timings['total']:.2f}s "
                    f"en={response_en[:120]!r}"
                )
                with self.runtime_state.lock:
                    self.runtime_state.last_greeting_en = response_en
            elif response_en is not None:
                self._log("[presence] VLM returned an empty greeting")

            if self.memory is not None and person_id is not None:
                if person is not None and not (person.get("look_description") or "").strip():
                    try:
                        worker = DescriptionWorker(
                            self.vlm, self.memory, person_id, frame, log=self._log
                        )
                        self._desc_threads.append(worker)
                        worker.start()
                    except Exception as exc:
                        self._log(f"[presence] description worker error: {exc}")
                if person is not None and not (person.get("name") or "").strip():
                    try:
                        self.memory.mark_name_asked(person_id)
                    except Exception as exc:
                        self._log(f"[presence] name_asked update error: {exc}")
            return True
        finally:
            finished = self._clock()
            with self.runtime_state.lock:
                self.runtime_state.conversation_active = False
                self.runtime_state.greeting_finished_at = finished
                self.runtime_state.last_interaction_at = finished
                try:
                    sig = self._presence_signature(face, frame, person_id=person_id)
                    self.runtime_state.last_presence_signature = sig
                    self.runtime_state.last_face_set = self._signature_face_set(sig)
                except Exception:
                    pass
            self._release_busy()

    def _send_follow_up(self, face, frame, now: float, last_greeting: Optional[str]) -> bool:
        """A2.5: gated short follow-up after post-greeting silence (see _followup_gate)."""
        if self.pipeline_busy.is_set():
            return False
        if self._user_speaking():
            audio_debug("presence skipped: vad_speaking follow-up (pre-check)")
            return False
        allowed, reason = self._followup_gate(face, frame, now)
        if not allowed:
            audio_debug(f"presence skipped: followup_gate {reason}")
            return False
        self.pipeline_busy.set()
        if self._user_speaking():
            audio_debug("presence skipped: vad_speaking follow-up (re-check)")
            self._release_busy()
            return False
        fired = False
        try:
            with self.runtime_state.lock:
                person_id = self.runtime_state.current_person_id
                self.runtime_state.conversation_active = True

            system_prompt = self.persona or ""
            if self.memory is not None and person_id is not None:
                try:
                    system_prompt = self.memory.build_prompt(
                        system_prompt, person_id=person_id, mode="returning"
                    )
                except Exception as exc:
                    self._log(f"[presence] follow-up prompt build error: {exc}")

            previous = _short(last_greeting, max_words=10)
            template = FOLLOW_UP_TEMPLATE_RU if self.direct_ru else FOLLOW_UP_TEMPLATE
            prompt = template.format(prev=f"'{previous}'")
            self._presence_pulse_camera()
            response_en, spoken, gen_timings = self._generate_and_speak(
                frame, system_prompt, prompt, max_tokens=64, temperature=0.7
            )
            fired = True
            self._last_follow_up = (response_en, spoken)
            if response_en and self.conversation is not None:
                try:
                    self.conversation.add_assistant(spoken or response_en)
                except Exception:
                    pass
            if response_en:
                person = None
                if self.memory is not None and person_id is not None:
                    try:
                        person = self.memory.get_person(int(person_id))
                    except Exception:
                        person = None
                self._broadcast_presence(response_en, spoken, "follow-up", person_id, person, gen_timings)
                with self.runtime_state.lock:
                    self.runtime_state.last_greeting_en = response_en
                self._log(
                    f"[presence] follow-up person=#{person_id} "
                    f"vlm={gen_timings['vlm']:.2f}s trans={gen_timings['translate']:.2f}s "
                    f"tts={gen_timings['tts']:.2f}s total={gen_timings['total']:.2f}s "
                    f"en={response_en[:120]!r}"
                )
            elif response_en is not None:
                self._log("[presence] VLM returned an empty follow-up")
            return True
        finally:
            finished = self._clock()
            with self.runtime_state.lock:
                self.runtime_state.conversation_active = False
                if fired:
                    self.runtime_state.follow_up_count = int(self.runtime_state.follow_up_count or 0) + 1
                    self.runtime_state.greeting_finished_at = finished
                    self.runtime_state.last_interaction_at = finished
                    self.runtime_state.last_followup_at = finished
                    try:
                        sig = self._presence_signature(
                            face, frame, person_id=self.runtime_state.current_person_id
                        )
                        self.runtime_state.last_presence_signature = sig
                        self.runtime_state.last_face_set = self._signature_face_set(sig)
                    except Exception:
                        pass
            self._release_busy()

    def join_description_workers(self, timeout: Optional[float] = None) -> None:
        for worker in list(self._desc_threads):
            worker.join(timeout=timeout)
