# SPDX-FileCopyrightText: Copyright (c) 2023-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Incremental sentence splitting and streaming RU translation/TTS pipeline.

The Russian "translation sandwich" previously translated the completed English
VLM answer to Russian and only then started TTS. Here complete English
sentences are translated as soon as the VLM stream emits a sentence boundary,
broadcast to the UI immediately, and queued to a sequential TTS worker while
the VLM keeps generating.

Barge-in support: cancel() sets a stop flag atomically, discards queued
sentences/TTS work, stops active paplay playback and prevents any further
token broadcasts from the translator worker.
"""

from __future__ import annotations

import queue
import re
import threading
import time
from typing import Callable, Optional

_BOUNDARY_RE = re.compile(r'[.!?…]+["\')\]\]]*(?=\s)|\n+')
_PREAMBLE_RE = re.compile(r"^\s*(?:Вот данные:|Данные:|Итак[,.]?|Купим:|Это верно\.\s+(?=\S))\s*", re.IGNORECASE)
_TAIL_NOT_KNOW_RE = re.compile(r"(.+[.!?])\s*Голова не (?:помнит|знает)\.?\s*$")
_LEAD_SEE_RE = re.compile(
    r"^\s*Голова (?:видит|знает),?\s+(?:что\s+)?"
    r"(?=(?:сейчас|сегодня|тебя зовут|твоё имя|твое имя|температура|свободная память|свободной памяти|аптайм|сколько|это)\b)",
    re.IGNORECASE,
)
_SELF_VERB_RE = re.compile(
    r"\b[Яя] (вижу|знаю|помню|держу|показываю|смотрю|думаю)\b"
)
_SELF_VERB_MAP = {
    "вижу": "видит", "знаю": "знает", "помню": "помнит", "держу": "держит",
    "показываю": "показывает", "смотрю": "смотрит", "думаю": "думает",
}
_TEMP_SYMBOL_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s*(?:°\s*[CcСс]\b|℃)")


def sanitize_assistant_text(text: str) -> str:
    """Minimal belt-and-braces post-processing for small-model answer slips.

    Strips a leading preamble (repeatedly) and rewrites only the common
    self-first-person patterns. The universal prompt rules are primary.
    """
    out = (text or "").strip()
    while True:
        stripped = _PREAMBLE_RE.sub("", out, count=1).strip()
        if stripped == out:
            break
        out = stripped
    out = re.sub(r"\bЯ не знаю\b", "Голова не знает", out)
    out = re.sub(r"\bЯ не помню\b", "Голова не помнит", out)
    out = _LEAD_SEE_RE.sub("", out, count=1).lstrip()
    out = _SELF_VERB_RE.sub(lambda m: "Голова " + _SELF_VERB_MAP.get(m.group(1).lower(), m.group(1)), out)
    out = re.sub(r"\b[Яя]\b", "Голова", out)
    m_tail = _TAIL_NOT_KNOW_RE.match(out)
    if m_tail:
        out = m_tail.group(1).strip()
    # TTS cannot pronounce the degree symbol; spell just градуса/градусов.
    def _temp_word(m):
        num = m.group(1)
        if "." in num or "," in num:
            return f"{num} градуса"
        try:
            ivalue = int(num)
        except ValueError:
            return f"{num} градуса"
        if ivalue == 1:
            return f"{num} градус"
        return f"{num} градусов"

    out = _TEMP_SYMBOL_RE.sub(_temp_word, out)
    return out


def extract_sentences(text: str) -> tuple[list[str], str]:
    """Return (complete_sentences, remainder) from *text*.

    A sentence boundary is final punctuation followed by whitespace, or a
    newline. Trailing punctuation with no following whitespace remains in the
    remainder until the next chunk or flush, so streaming tokens split at
    arbitrary positions are handled safely.
    """
    sentences: list[str] = []
    pos = 0
    for match in _BOUNDARY_RE.finditer(text):
        if match.group(0).startswith("\n"):
            end = match.start()
        else:
            end = match.end()
        sentence = text[pos:end].strip()
        if sentence:
            sentences.append(sentence)
        pos = match.end()
    remainder = text[pos:].lstrip() if pos else text
    return sentences, remainder


class SentenceStream:
    """Incrementally split a streaming English response into sentences."""

    def __init__(self):
        self._buffer = ""

    def feed(self, text: str) -> list[str]:
        if not text:
            return []
        self._buffer += text
        sentences, self._buffer = extract_sentences(self._buffer)
        return sentences

    def flush(self) -> list[str]:
        sentence = self._buffer.strip()
        self._buffer = ""
        return [sentence] if sentence else []


class StreamingRuPipeline:
    """Overlap EN->RU translation and TTS with VLM token generation.

    feed() is called from the VLM stream loop; complete sentences are handed to
    a translator worker, which broadcasts each translated sentence as a
    token WS message in order and (when TTS is enabled) queues it for a
    separate sequential TTS worker. finish_translation() flushes the tail and
    returns the joined Russian answer; wait_tts()/shutdown() drains playback.
    cancel() aborts the streaming/TTS workers on barge-in: no token is
    broadcast after cancel() returns and queued sentences are discarded.
    """

    def __init__(
        self,
        broadcaster,
        translate_fn: Callable[[str], str],
        tts=None,
        console=None,
        vlm_started: Optional[float] = None,
        broadcast_tokens: bool = True,
        on_first_tts: Optional[Callable[[], None]] = None,
    ):
        self._broadcaster = broadcaster
        self._translate_fn = translate_fn
        self._tts = tts
        self._console = console
        self._vlm_started = vlm_started
        self._broadcast_tokens = broadcast_tokens
        self._on_first_tts = on_first_tts

        self._sentence_q: queue.Queue[Optional[str]] = queue.Queue()
        self._tts_q: Optional[queue.Queue[Optional[str]]] = (
            queue.Queue() if tts is not None else None
        )
        self._parts: list[str] = []
        self._translate_time = 0.0
        self._first_token_time: Optional[float] = None
        self._lock = threading.RLock()
        self._cancel_event = threading.Event()
        self._stream = SentenceStream()
        self._translation_closed = False
        self._shutdown_done = False

        self._tts_thread: Optional[threading.Thread] = None
        if self._tts_q is not None:
            self._tts_thread = threading.Thread(
                target=self._tts_loop, daemon=True, name="ru-tts"
            )
            self._tts_thread.start()
        self._translator_thread = threading.Thread(
            target=self._translate_loop, daemon=True, name="ru-translate"
        )
        self._translator_thread.start()

    @property
    def cancelled(self) -> bool:
        return self._cancel_event.is_set()

    def feed(self, text: str) -> None:
        if self.cancelled:
            return
        for sentence in self._stream.feed(text):
            if self.cancelled:
                return
            self._sentence_q.put(sentence)

    def _drain_queue(self, q) -> None:
        if q is None:
            return
        while True:
            try:
                q.get_nowait()
            except queue.Empty:
                return

    def _translate_loop(self) -> None:
        try:
            while True:
                sentence = self._sentence_q.get()
                if sentence is None:
                    break
                if self._cancel_event.is_set():
                    break
                t0 = time.perf_counter()
                try:
                    ru = self._translate_fn(sentence) or sentence
                except Exception as exc:
                    print(f"[trans] en2ru failed: {exc}; passing through raw text")
                    ru = sentence
                elapsed = time.perf_counter() - t0
                ru = sanitize_assistant_text(ru or "")
                if not ru:
                    continue
                with self._lock:
                    if self._cancel_event.is_set():
                        break
                    self._translate_time += elapsed
                    chunk = ru if not self._parts else " " + ru
                    self._parts.append(ru)
                    if self._first_token_time is None and self._vlm_started is not None:
                        self._first_token_time = time.perf_counter() - self._vlm_started
                    if self._broadcast_tokens:
                        try:
                            self._broadcaster.send({"type": "token", "text": chunk})
                        except Exception as exc:
                            if self._console is not None:
                                self._console.print(f"[trans] token broadcast failed: {exc}")
                    if self._tts_q is not None:
                        self._tts_q.put(ru)
        finally:
            if self._tts_q is not None:
                self._tts_q.put(None)

    def _tts_loop(self) -> None:
        q = self._tts_q
        if q is None:
            return
        first = True
        while True:
            sentence = q.get()
            if sentence is None:
                return
            if self._cancel_event.is_set():
                self._drain_queue(q)
                return
            if first:
                first = False
                if self._on_first_tts is not None:
                    try:
                        self._on_first_tts()
                    except Exception as exc:
                        print(f"[tts] first_tts callback failed: {exc}")
                if self._cancel_event.is_set():
                    self._drain_queue(q)
                    return
            try:
                self._tts.speak(sentence)
            except Exception as exc:
                print(f"TTS error: {exc}")
            if self._cancel_event.is_set():
                self._drain_queue(q)
                return

    def cancel(self) -> None:
        """Barge-in: stop playback, discard queued sentences, abort workers."""
        with self._lock:
            if self._cancel_event.is_set():
                return
            self._cancel_event.set()
        # Discard translated sentences awaiting TTS and untranslated sentences.
        self._drain_queue(self._tts_q)
        self._drain_queue(self._sentence_q)
        self._sentence_q.put(None)
        if self._tts_q is not None:
            self._tts_q.put(None)
        stop = getattr(self._tts, "stop_playback", None)
        if callable(stop):
            try:
                stop()
            except Exception:
                pass

    abort = cancel

    def partial_text(self) -> str:
        with self._lock:
            return " ".join(self._parts)

    def finish_translation(self) -> tuple[str, float, Optional[float]]:
        if not self._translation_closed:
            self._translation_closed = True
            if not self._cancel_event.is_set():
                for sentence in self._stream.flush():
                    self._sentence_q.put(sentence)
            self._sentence_q.put(None)
            self._translator_thread.join()
        with self._lock:
            return (
                " ".join(self._parts),
                self._translate_time,
                self._first_token_time,
            )

    def wait_tts(self) -> None:
        if self._tts_thread is not None:
            self._tts_thread.join()

    def shutdown(self) -> None:
        if self._shutdown_done:
            return
        self._shutdown_done = True
        if not self._translation_closed:
            self._translation_closed = True
            self._sentence_q.put(None)
        self._translator_thread.join()
        self.wait_tts()
