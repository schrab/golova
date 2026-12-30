#!/usr/bin/env python3
"""Offline tests for Golova memory Phase A1 (temp DBs, no models/mic/camera)."""

import os
import sys
import tempfile
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import numpy as np

DUMMY_AUDIO = np.zeros(1600, dtype=np.float32)

import app.memory as memory_mod
from app.presence import extract_context_fact, learn_context_fact
from app.memory import (
    HOST_FEW_SHOT_RU,
    HOST_PERSONA_RU,
    MemoryStore,
    SummaryWorker,
    _deserialize_embedding,
    _detect_recall_mode,
    _serialize_embedding,
    estimate_tokens,
    local_day_start,
)


class FakeLLM:
    def __init__(self, reply="Иван спрашивал о погоде, а робот описал красный флаг на стене.", fail=False):
        self.reply = reply
        self.fail = fail
        self.calls = []

    def generate_stream(self, prompt, system_prompt=None, max_tokens=None, temperature=None, images_b64=None, **_):
        self.calls.append({
            "prompt": prompt,
            "system_prompt": system_prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "images_b64": images_b64,
        })
        if self.fail:
            raise RuntimeError("VLM down")
        yield (self.reply, {})


def test_event_log_persistence(tmp):
    db = os.path.join(tmp, "m.db")
    mem = MemoryStore(db)
    assert mem._db.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
    eid = mem.log_event(
        kind="utterance",
        speaker_id=None,
        text_ru="",
        text_en="What is on the wall?",
        answer_ru="На стене флаг.",
        answer_en="There is a flag on the wall.",
    )
    assert eid == 1
    rows = mem.recent_events(5)
    assert len(rows) == 1
    assert rows[0]["text_en"] == "What is on the wall?"
    assert rows[0]["answer_ru"] == "На стене флаг."
    assert mem.stats()["events"] == 1
    mem.close()
    mem2 = MemoryStore(db)
    assert mem2.stats()["events"] == 1
    assert mem2.recent_events(1)[0]["id"] == 1
    assert mem2.get_summary("day") is None
    mem2.close()


def test_summarize_flow(tmp):
    db = os.path.join(tmp, "m2.db")
    mem = MemoryStore(db)
    import app.translate as tr
    orig = tr.tr_en2ru_safe

    def _forbid_translation(*args, **kwargs):
        raise AssertionError("summarizer must not call CT2 translation")

    tr.tr_en2ru_safe = _forbid_translation
    try:
        now = time.time()
        mem.log_event(
            text_ru="Что ты видишь?",
            text_en="What do you see?",
            answer_en="I see a flag.",
            answer_ru="Я вижу флаг.",
            ts=now - 60,
        )
        llm = FakeLLM()
        row = mem.summarize(llm, now=now)
        assert row is not None
        assert row["text"] == llm.reply
        assert row["text_ru"] == ""
        assert len(llm.calls) == 1
        call = llm.calls[0]
        assert call["max_tokens"] == 120 and call["temperature"] == 0.2
        assert call["images_b64"] is None
        assert "русск" in (call["system_prompt"] or "").lower()
        assert "Что ты видишь?" in call["prompt"]
        assert "Я вижу флаг." in call["prompt"]
        assert "What do you see?" not in call["prompt"]

        # no new events -> no LLM call
        assert mem.summarize(llm, now=now + 10) is None
        assert len(llm.calls) == 1

        # new event same day -> merges previous summary, saves another day row
        mem.log_event(
            text_en="Who is there?",
            answer_en="A person is sitting indoors.",
            ts=now + 20,
        )
        llm2 = FakeLLM(reply="Иван спрашивал о сцене; робот увидел флаг и человека в помещении.")
        row3 = mem.summarize(llm2, now=now + 30)
        assert row3 is not None
        assert len(llm2.calls) == 1
        assert llm.reply in llm2.calls[0]["prompt"]
        assert "Who is there?" in llm2.calls[0]["prompt"]
        assert len(mem.recent_summaries("day")) == 2
        latest = mem.get_day_summary(day_start=local_day_start(now))
        assert latest is not None and latest["text"] == llm2.reply

        # failing LLM -> None, nothing saved
        mem.log_event(text_en="Another question?", answer_en="Another answer.", ts=now + 40)
        assert mem.summarize(FakeLLM(fail=True), now=now + 50) is None
        assert len(mem.recent_summaries("day")) == 2
    finally:
        tr.tr_en2ru_safe = orig
        mem.close()


def test_prompt_context_and_budget(tmp):
    db = os.path.join(tmp, "m3.db")
    mem = MemoryStore(db)
    now = time.time()
    today0 = local_day_start(now)
    yesterday0 = today0 - 86400
    mem.save_summary(
        yesterday0,
        today0 - 3600,
        "day",
        "Yesterday Ivan asked about the garage camera and Maria showed the kitchen.",
    )
    for i in range(1, 5):
        mem.log_event(
            text_en=f"Old question {i}",
            answer_en=f"Old answer {i}",
            ts=yesterday0 + 3600 * i,
        )
    mem.log_event(
        text_en="Today raw question",
        answer_en="Today raw answer",
        ts=today0 + 60,
    )
    persona = "You are Golova, a vision assistant. Answer briefly in English."
    prompt = mem.build_prompt(persona, now=today0 + 120, speaker=None, mode="recall")
    assert prompt.startswith(persona)
    assert "Yesterday: Yesterday Ivan asked about the garage camera" in prompt
    # top-3 earlier events only (newest three of the four), no raw today turns
    assert "Old question 4" in prompt and "Old question 3" in prompt and "Old question 2" in prompt
    assert "Old question 1" not in prompt
    assert "Today raw question" not in prompt
    assert "Speaking with someone you have not met before." in prompt
    assert estimate_tokens(prompt) <= memory_mod.MAX_PROMPT_TOKENS

    # today's summary present: clamped, both today + yesterday kept within budget
    mem.save_summary(today0, today0 + 130, "day", "Today: " + "x" * 3000)
    prompt2 = mem.build_prompt(persona, now=today0 + 200, speaker="ivan", mode="recall")
    assert "Today so far: Today:" in prompt2
    assert "Yesterday:" in prompt2
    assert "Current speaker: ivan." in prompt2
    assert "x" * 500 not in prompt2
    assert estimate_tokens(prompt2) <= memory_mod.MAX_PROMPT_TOKENS
    mem.close()


def test_worst_case_prompt_budget(tmp):
    db = os.path.join(tmp, "m3b.db")
    mem = MemoryStore(db)
    now = time.time()
    today0 = local_day_start(now)
    yesterday0 = today0 - 86400
    mem.save_summary(yesterday0, today0 - 60, "day", "y " * 5000)
    mem.save_summary(today0, today0 + 30, "day", "t " * 5000)
    for i in range(5):
        mem.log_event(
            text_en=("question " * 100) + str(i),
            answer_en=("answer " * 100) + str(i),
            ts=yesterday0 + 3600 * (i + 1),
        )
    prompt = mem.build_prompt(("p " * 5000), now=today0 + 60, speaker=("speaker " * 50), mode="recall")
    tokens = estimate_tokens(prompt)
    assert tokens <= memory_mod.MAX_PROMPT_TOKENS, f"{tokens} tokens > {memory_mod.MAX_PROMPT_TOKENS}; re-measure before adding prompt lines"

    # Worst case with a known but unnamed person (speaker line + look + name hint).
    pid = mem.create_person(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), first_seen=now)
    mem.update_person_look_description(pid, "a tall person in a dark coat holding a red cup near the door")
    prompt_known = mem.build_prompt(("p " * 5000), now=today0 + 60, person_id=pid, mode="recall")
    assert "someone you have met before" in prompt_known
    assert "ask casually" in prompt_known
    tokens_known = estimate_tokens(prompt_known)
    assert tokens_known <= memory_mod.MAX_PROMPT_TOKENS, f"{tokens_known} tokens > {memory_mod.MAX_PROMPT_TOKENS} (known unnamed)"

    # Full worst case: known unnamed person + 3 long facts + summaries + recall.
    mem.add_fact("this place is an art space with several rooms and a long hallway near the river bridge")
    mem.add_fact("people come here to look at paintings and talk about local history and culture")
    mem.add_fact("the host is located in the old town near the river bridge and the central square")
    prompt_facts = mem.build_prompt(("p " * 5000), now=today0 + 60, person_id=pid, mode="recall")
    assert "Things you've been told about yourself:" in prompt_facts
    tokens_facts = estimate_tokens(prompt_facts)
    assert tokens_facts <= memory_mod.MAX_PROMPT_TOKENS, f"{tokens_facts} tokens > {memory_mod.MAX_PROMPT_TOKENS} (known + facts)"
    # Named variant with facts also stays inside the cap.
    mem.update_person_name(pid, "Alexander")
    prompt_named = mem.build_prompt(("p " * 5000), now=today0 + 60, person_id=pid, mode="recall")
    tokens_named = estimate_tokens(prompt_named)
    assert tokens_named <= memory_mod.MAX_PROMPT_TOKENS, f"{tokens_named} tokens > {memory_mod.MAX_PROMPT_TOKENS} (named + facts)"
    print(f"  prompt budget worst-case: unknown={tokens}, known_unnamed={tokens_known}, known_facts={tokens_facts}, named_facts={tokens_named}", flush=True)
    mem.close()


def test_prompt_over_budget_clamps(tmp):
    import contextlib
    import io
    db = os.path.join(tmp, "m3c.db")
    mem = MemoryStore(db)
    now = time.time()
    persona = "You are Golova. " + ("detail " * 200)
    old_limit = memory_mod.MAX_PROMPT_TOKENS
    buf = io.StringIO()
    try:
        memory_mod.MAX_PROMPT_TOKENS = 60
        with contextlib.redirect_stdout(buf):
            prompt = mem.build_prompt(persona, now=now)
        assert estimate_tokens(prompt) <= 60, estimate_tokens(prompt)
        assert len(prompt) <= 60 * memory_mod.CHARS_PER_TOKEN
        assert "prompt over budget" in buf.getvalue()
    finally:
        memory_mod.MAX_PROMPT_TOKENS = old_limit
        mem.close()


def test_persona_length(_tmp=None):
    # v2 neutral prompt carries universal rules; budget raised from legacy 480 chars.
    assert len(HOST_PERSONA_RU) <= 1750
    assert memory_mod.estimate_tokens(HOST_PERSONA_RU) <= 430


def test_persona_third_person_rule(_tmp=None):
    # v2 neutral default pack: no third-person gimmick; short tool-oriented prompt.
    assert "третьем лице" not in HOST_PERSONA_RU
    assert "никогда «я»" not in HOST_PERSONA_RU
    for tool in ("get_time", "get_date", "get_system_stats", "recall_memory"):
        assert tool in HOST_PERSONA_RU, tool


def test_persona_no_place_words(_tmp=None):
    import re
    assert not re.search(r"галере|музе|выставк|gallery|museum|exhibition", HOST_PERSONA_RU, re.IGNORECASE)


def test_persona_no_cast_prose(_tmp=None):
    import re
    assert not re.search(r"конь|амбар|корова", HOST_PERSONA_RU, re.IGNORECASE)


def _legacy_character_pack():
    from app.prompts import load_prompt_pack
    from pathlib import Path
    return load_prompt_pack(Path(__file__).resolve().parent.parent / "prompts" / "golova_character.json")


def test_few_shot_shape(_tmp=None):
    # v2 default has no mandatory few-shot; legacy v1 character pack keeps its pairs.
    assert HOST_FEW_SHOT_RU == []
    legacy = _legacy_character_pack().few_shot
    assert isinstance(legacy, list) and legacy
    for i, msg in enumerate(legacy):
        assert set(msg.keys()) == {"role", "content"}, msg
        assert msg["role"] == ("user" if i % 2 == 0 else "assistant"), msg
        assert isinstance(msg["content"], str) and msg["content"].strip()
    assert legacy[0]["role"] == "user"


def test_few_shot_has_cast(_tmp=None):
    legacy = _legacy_character_pack().few_shot
    assistant = " ".join(m["content"].lower() for m in legacy if m["role"] == "assistant")
    assert "конь" in assistant and "амбар" in assistant


def test_few_shot_no_name_collision(_tmp=None):
    legacy = _legacy_character_pack().few_shot
    joined = " ".join(m["content"] for m in legacy)
    assert "Александр" not in joined
    assert "Иван" not in joined
    assert "тебя зовут" not in joined
    assert "ты уже приходил" in joined


def test_hint_pools_removed(_tmp=None):
    for name in ("DIALECT_HINTS_RU", "CHARACTER_EXAMPLES_RU", "KEY_PHRASES_RU",
                 "ALL_STYLE_HINTS_RU", "_pick_style_hint", "STYLE_HINT_MAX_TOKENS"):
        assert not hasattr(memory_mod, name), name


def test_no_reminder_line(tmp):
    db = os.path.join(tmp, "no_reminder.db")
    mem = MemoryStore(db)
    try:
        for mode in ("fresh", "returning", "recall"):
            prompt = mem.build_prompt(HOST_PERSONA_RU, mode=mode)
            assert "напоминание:" not in prompt.lower()
    finally:
        mem.close()


def _seed_full_memory(tmp, name):
    db = os.path.join(tmp, name)
    mem = MemoryStore(db)
    now = time.time()
    today0 = local_day_start(now)
    yesterday0 = today0 - 86400
    mem.save_summary(yesterday0, today0 - 3600, "day", "Вчера Иван спрашивал про камеру.")
    mem.save_summary(today0, today0 + 30, "day", "Сегодня Александр показывал стол.")
    for i in range(1, 5):
        mem.log_event(
            text_ru=f"Старый вопрос {i}",
            text_en=f"Old question {i}",
            answer_ru=f"Старый ответ {i}",
            answer_en=f"Old answer {i}",
            ts=yesterday0 + 3600 * i,
        )
    pid = mem.create_person(np.array([1.0, 0.0, 0.0], dtype=np.float32), first_seen=now)
    mem.update_person_look_description(pid, "высокий человек в тёмном пальто с красной кружкой")
    mem.update_person_name(pid, "Александр")
    mem.add_fact("это художественное пространство с длинным коридором у реки")
    return mem, pid, now, today0


def test_build_prompt_fresh_minimal(tmp):
    mem, pid, now, today0 = _seed_full_memory(tmp, "fresh_min.db")
    try:
        prompt = mem.build_prompt(HOST_PERSONA_RU, now=today0 + 60, person_id=pid, mode="fresh")
        assert prompt.startswith(HOST_PERSONA_RU)
        assert "Собеседник: Александр." in prompt
        for banned in ("Today so far", "Yesterday", "Relevant earlier moments",
                       "You remember them as", "Things you've been told",
                       "высокий человек", "художественное пространство"):
            assert banned not in prompt, banned
    finally:
        mem.close()


def test_build_prompt_returning_minimal(tmp):
    mem, pid, now, today0 = _seed_full_memory(tmp, "returning_min.db")
    try:
        mem.increment_encounter(pid, now)
        prompt = mem.build_prompt(HOST_PERSONA_RU, now=today0 + 60, person_id=pid, mode="returning")
        assert prompt.startswith(HOST_PERSONA_RU)
        assert "Собеседник: Александр." in prompt
        for banned in ("Today so far", "Yesterday", "Relevant earlier moments",
                       "You remember them as", "Things you've been told",
                       "высокий человек", "художественное пространство"):
            assert banned not in prompt, banned
    finally:
        mem.close()


def test_build_prompt_recall_full(tmp):
    mem, pid, now, today0 = _seed_full_memory(tmp, "recall_full.db")
    try:
        prompt = mem.build_prompt(HOST_PERSONA_RU, now=today0 + 60, person_id=pid, mode="recall")
        assert prompt.startswith(HOST_PERSONA_RU)
        assert "Today so far:" in prompt
        assert "You remember them as" in prompt
        assert "высокий человек в тёмном пальто" in prompt
        assert "Things you've been told about yourself:" in prompt
    finally:
        mem.close()


def test_prompt_budget_per_mode(tmp):
    mem, pid, now, today0 = _seed_full_memory(tmp, "budget_modes.db")
    try:
        mem.increment_encounter(pid, now)
        seen = {}
        for mode in ("fresh", "returning", "recall"):
            prompt = mem.build_prompt(HOST_PERSONA_RU, now=today0 + 60, person_id=pid, mode=mode)
            seen[mode] = estimate_tokens(prompt)
            assert seen[mode] <= memory_mod.MAX_PROMPT_TOKENS, (
                mode, seen[mode], memory_mod.MAX_PROMPT_TOKENS)
        print(f"  prompt budget per mode: {seen} (max {memory_mod.MAX_PROMPT_TOKENS})", flush=True)
    finally:
        mem.close()


def test_recall_keyword_detection(_tmp=None):
    # v2: memory is retrieved on demand via recall_memory tool, not keyword-injected.
    from app.prompts import get_prompt_pack
    assert get_prompt_pack().recall_keywords == ()
    assert not _detect_recall_mode("", "Ты меня помнишь?")
    legacy = _legacy_character_pack()
    assert legacy.recall_keywords and "помнишь" in legacy.recall_keywords


def test_repeat_penalty_default(_tmp=None):
    import app.llm as llm_mod
    captured = {}

    class FakeResp:
        status_code = 200
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False
        def iter_lines(self):
            yield "data: [DONE]"

    class FakeClient:
        def __init__(self, *a, **kw):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False
        def stream(self, method, url, json=None):
            captured.clear()
            captured.update(json or {})
            return FakeResp()

    orig_client = llm_mod.httpx.Client
    orig_env = os.environ.get("VLM_REPEAT_PENALTY")
    llm_mod.httpx.Client = FakeClient
    try:
        os.environ.pop("VLM_REPEAT_PENALTY", None)
        llm = llm_mod.LLM(model="test", backend="openai")
        llm._loaded = True
        list(llm.generate_stream("привет"))
        assert captured.get("repeat_penalty") == 1.05, captured
        os.environ["VLM_REPEAT_PENALTY"] = "1.2"
        list(llm.generate_stream("привет"))
        assert captured.get("repeat_penalty") == 1.2, captured
        os.environ["VLM_REPEAT_PENALTY"] = "1.0"
        list(llm.generate_stream("привет"))
        assert "repeat_penalty" not in captured, captured
    finally:
        llm_mod.httpx.Client = orig_client
        if orig_env is None:
            os.environ.pop("VLM_REPEAT_PENALTY", None)
        else:
            os.environ["VLM_REPEAT_PENALTY"] = orig_env


def test_thinking_leak_guard(_tmp=None):
    import contextlib
    import io
    import app.llm as llm_mod

    class FakeResp:
        status_code = 200
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False
        def iter_lines(self):
            yield 'data: {"choices":[{"delta":{"reasoning_content":"думаю "}}]}'
            yield 'data: {"choices":[{"delta":{"reasoning_content":"ещё"}}]}'
            yield "data: [DONE]"

    class FakeClient:
        def __init__(self, *a, **kw):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False
        def stream(self, method, url, json=None):
            return FakeResp()

    orig = llm_mod.httpx.Client
    llm_mod.httpx.Client = FakeClient
    try:
        llm = llm_mod.LLM(model="test", backend="openai")
        llm._loaded = True
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            list(llm.generate_stream("привет"))
        assert "[llm] thinking leaked" in buf.getvalue(), buf.getvalue()
    finally:
        llm_mod.httpx.Client = orig


def test_summary_worker_and_busy(tmp):
    db = os.path.join(tmp, "m4.db")
    mem = MemoryStore(db)
    now = time.time()
    mem.log_event(text_en="Hello?", answer_en="Hello!", ts=now - 30)
    worker = SummaryWorker(mem, FakeLLM(), interval=60, log=lambda m: None)
    row = worker.run_once(now=now)
    assert row is not None

    busy = threading.Event()
    busy.set()
    worker2 = SummaryWorker(mem, FakeLLM(fail=True), interval=60, busy_event=busy, log=lambda m: None)
    assert worker2.run_once(now=now + 10, wait_idle_secs=0.1) is None
    mem.close()


def test_process_utterance_logging(tmp):
    db = os.path.join(tmp, "m5.db")
    mem = MemoryStore(db)
    import run_web_vision_chat_audio as chat

    class FakeSTT:
        def transcribe(self, audio, sample_rate=16000, task=None, language=None):
            return {"text": "What is on the camera?", "language": "ru", "duration": 1.5}

    class FakeChatLLM:
        def __init__(self):
            self.system_prompt = "You are Golova, a vision assistant."
            self.calls = []

        def generate_stream(self, prompt, system_prompt=None, max_tokens=None, temperature=None, images_b64=None, **_):
            self.calls.append({"prompt": prompt, "system_prompt": system_prompt, "images_b64": images_b64})
            yield ("I see a flag on the wall.", {})

    class FakeCam:
        def read_live(self):
            return None

    class BC:
        def __init__(self):
            self.msgs = []

        def send(self, m):
            self.msgs.append(m)

    orig_tr = chat.tr_en2ru_safe
    chat.tr_en2ru_safe = lambda s: "Я вижу флаг на стене."
    try:
        llm = FakeChatLLM()
        bc = BC()
        ans = chat.process_utterance(
            DUMMY_AUDIO, stt=FakeSTT(), llm=llm, cam=FakeCam(), broadcaster=bc,
            ru_mode=True, memory=mem,
        )
        assert ans == "Голова видит флаг на стене."  # sanitizer: Я вижу -> Голова видит
        assert [m["type"] for m in bc.msgs] == ["transcript", "token", "done"]
        assert bc.msgs[2]["ru"] == "Голова видит флаг на стене."
        assert llm.calls[0]["system_prompt"].startswith("You are Golova")
        assert "Собеседник: незнакомец." in llm.calls[0]["system_prompt"]
        assert "Today so far:" not in llm.calls[0]["system_prompt"]
        rows = mem.recent_events(5)
        assert len(rows) == 1
        ev = rows[0]
        assert ev["kind"] == "utterance"
        assert ev["text_en"] == "What is on the camera?"
        assert ev["answer_en"] == "I see a flag on the wall."
        assert ev["answer_ru"] == "Голова видит флаг на стене."
        assert ev["speaker_id"] is None
        assert ev["frame_b64_ref"] is None
    finally:
        chat.tr_en2ru_safe = orig_tr
        mem.close()


def test_process_utterance_without_memory_unchanged(tmp):
    import run_web_vision_chat_audio as chat

    class FakeSTT:
        def transcribe(self, audio, sample_rate=16000, task=None, language=None):
            return {"text": "What is this?", "language": "en", "duration": 1.0}

    class FakeChatLLM:
        def __init__(self):
            self.system_prompt = "You are Golova."
            self.calls = []

        def generate_stream(self, prompt, system_prompt=None, max_tokens=None, temperature=None, images_b64=None, **_):
            self.calls.append(system_prompt)
            yield ("It is a flag.", {})

    class FakeCam:
        def read_live(self):
            return None

    class BC:
        def __init__(self):
            self.msgs = []

        def send(self, m):
            self.msgs.append(m)

    llm = FakeChatLLM()
    bc = BC()
    ans = chat.process_utterance(DUMMY_AUDIO, stt=FakeSTT(), llm=llm, cam=FakeCam(), broadcaster=bc, ru_mode=False)
    assert ans == "It is a flag."
    assert llm.calls == ["You are Golova."]
    assert [m["type"] for m in bc.msgs] == ["transcript", "token", "done"]


def test_memory_env_switch(tmp):
    import run_web_vision_chat_audio as chat
    old = os.environ.get("MEMORY_DB")
    try:
        os.environ["MEMORY_DB"] = "0"
        assert chat.open_memory_from_env() is None
        os.environ["MEMORY_DB"] = "off"
        assert chat.open_memory_from_env() is None
        db = os.path.join(tmp, "env.db")
        os.environ["MEMORY_DB"] = db
        mem = chat.open_memory_from_env()
        assert mem is not None
        assert mem.db_path == os.path.abspath(db)
        mem.close()
    finally:
        if old is None:
            os.environ.pop("MEMORY_DB", None)
        else:
            os.environ["MEMORY_DB"] = old


def test_wal_checkpoint(tmp):
    db = os.path.join(tmp, "wal.db")
    mem = MemoryStore(db)
    assert mem._db.execute("PRAGMA wal_autocheckpoint").fetchone()[0] == 1000
    for i in range(20):
        mem.log_event(text_en=f"question {i}", answer_en=f"answer {i}")
    wal = db + "-wal"
    assert os.path.exists(wal), "WAL file missing"
    before = os.path.getsize(wal)
    assert before > 0, before
    res = mem.checkpoint()
    assert res.get("busy") == 0, res
    after = os.path.getsize(wal)
    assert after == 0, f"WAL not truncated: {after} (before {before})"
    assert mem.stats()["events"] == 20
    mem.close()
    mem2 = MemoryStore(db)
    assert mem2.stats()["events"] == 20
    assert [r["text_en"] for r in mem2.recent_events(20)] == [f"question {i}" for i in reversed(range(20))]
    mem2.close()
    print(f"  wal checkpoint: {before} -> {after} bytes", flush=True)



def test_persons_schema_and_crud(tmp):
    db = os.path.join(tmp, "persons.db")
    mem = MemoryStore(db)
    cols = {r["name"] for r in mem._db.execute("PRAGMA table_info(persons)").fetchall()}
    assert {"id", "name", "look_description", "face_embedding", "voice_embedding",
            "first_seen", "last_seen", "encounter_count", "name_asked"}.issubset(cols), cols
    idx = [r["name"] for r in mem._db.execute("PRAGMA index_list(persons)").fetchall()]
    assert "idx_persons_last_seen" in idx, idx

    face = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    now = time.time()
    pid = mem.create_person(face, first_seen=now)
    assert isinstance(pid, int) and pid > 0
    p = mem.get_person(pid)
    assert p["name"] is None and p["look_description"] is None
    assert p["voice_embedding"] is None
    assert np.allclose(p["face_embedding"], face)
    assert p["first_seen"] == now and p["encounter_count"] == 1
    assert mem.get_meta("face_embedding_dim") == "4"

    # face matching round-trip and wrong embedding
    assert mem.find_person_by_face(face, threshold=0.5) == pid
    assert mem.find_person_by_face(np.array([0.99, 0.1, 0.0, 0.0], dtype=np.float32), threshold=0.5) == pid
    assert mem.find_person_by_face(np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32), threshold=0.5) is None
    # near-miss (cosine ~0.4) is visible to duplicate review even though below threshold
    near_face = np.array([0.4, 0.9165, 0.0, 0.0], dtype=np.float32)
    nid, nscore = mem.nearest_person_by_face(near_face)
    assert nid == pid and 0.39 <= nscore <= 0.41, (nid, nscore)
    assert mem.find_person_by_face(near_face, threshold=0.5) is None

    # voice embedding update/find
    voice = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    assert mem.update_person_voice_embedding(pid, voice)
    assert np.allclose(mem.get_person(pid)["voice_embedding"], voice)
    assert mem.find_person_by_voice(voice, threshold=0.6) == pid
    # real return utterances scored 0.575-0.668; default 0.55 accepts ~0.57 but 0.6 would not
    near = np.array([0.8216, 0.57, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    assert mem.find_person_by_voice(near) == pid
    assert mem.find_person_by_voice(near, threshold=0.6) is None
    assert mem.find_person_by_voice(np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)) is None
    assert mem.get_meta("voice_embedding_dim") == "8"
    # clearing a voice embedding allows re-enrollment on a different mic
    assert mem.clear_person_voice_embedding(pid)
    assert mem.get_person(pid)["voice_embedding"] is None
    assert mem.find_person_by_voice(voice, threshold=0.6) is None
    assert not mem.clear_person_voice_embedding(99999)
    # clearing a face embedding removes it from face matching so the person re-enrolls on a new camera
    assert mem.clear_person_face_embedding(pid)
    assert mem.get_person(pid)["face_embedding"] is None
    assert mem.find_person_by_face(face, threshold=0.5) is None
    assert mem.nearest_person_by_face(face)[0] is None
    assert not mem.clear_person_face_embedding(99999)

    # updates and encounter counters
    long_desc = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen"
    assert mem.update_person_look_description(pid, long_desc)
    desc = mem.get_person(pid)["look_description"]
    assert len(desc.split()) == 15 and desc.split()[-1] == "fifteen"
    assert mem.update_person_name(pid, "Ivan")
    assert mem.get_person(pid)["name"] == "Ivan"
    assert mem.mark_name_asked(pid) == 1
    assert mem.mark_name_asked(pid) == 2
    assert mem.increment_encounter(pid, now + 10) == 2
    assert mem.get_person(pid)["last_seen"] == now + 10

    # unnamed vs named listing and purge_unnamed
    pid2 = mem.create_person(np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32), first_seen=now + 1)
    assert [p["id"] for p in mem.list_persons(unnamed_only=True)] == [pid2]
    assert {p["id"] for p in mem.list_persons()} == {pid, pid2}
    mem.log_event(text_en="unnamed q", speaker_id=str(pid2), answer_en="a")
    mem.log_event(text_en="named q", speaker_id=str(pid), answer_en="a")
    mem.log_event(text_en="no speaker", speaker_id=None, answer_en="a")
    assert mem.purge_unnamed() == 1
    assert mem.get_person(pid2) is None and mem.get_person(pid) is not None
    remaining = [e["text_en"] for e in mem.recent_events(10)]
    assert "unnamed q" not in remaining and "named q" in remaining and "no speaker" in remaining
    mem.close()


def test_embedding_serialization_and_prompt_branches(tmp):
    vec = np.array([0.25, -1.5, 3.0, 0.0], dtype=np.float32)
    blob = _serialize_embedding(vec)
    assert isinstance(blob, bytes) and len(blob) == 16
    back = _deserialize_embedding(blob, dim=4)
    assert back.dtype == np.float32 and np.array_equal(back, vec)
    try:
        _deserialize_embedding(blob, dim=5)
        raise AssertionError("expected dimension error")
    except ValueError:
        pass

    db = os.path.join(tmp, "branches.db")
    mem = MemoryStore(db)
    try:
        persona = "You are a curious talking head."
        unknown = mem.build_prompt(persona, mode="recall")
        assert "Speaking with someone you have not met before." in unknown
        assert estimate_tokens(unknown) <= memory_mod.MAX_PROMPT_TOKENS

        pid = mem.create_person(np.array([1.0, 0.0, 0.0], dtype=np.float32))
        known = mem.build_prompt(persona, person_id=pid, mode="recall")
        assert "Speaking with someone you have met before (met 1x)." in known
        assert "You remember them as:" not in known
        assert "ask casually" in known  # name_asked=0 < 2

        mem.update_person_look_description(pid, "man in a gray hoodie")
        mem.mark_name_asked(pid)
        mem.mark_name_asked(pid)
        no_hint = mem.build_prompt(persona, person_id=pid, mode="recall")
        assert "someone you have met before (met 1x)" in no_hint
        assert "You remember them as: man in a gray hoodie." in no_hint
        assert "ask casually" not in no_hint

        mem.update_person_name(pid, "Ivan")
        mem.increment_encounter(pid)
        named = mem.build_prompt(persona, person_id=pid, mode="recall")
        assert "Speaking with Ivan (met 2x)." in named
        assert "gray hoodie" in named
        assert "ask casually" not in named
    finally:
        mem.close()


def test_process_utterance_voice_enroll_and_name(tmp):
    import run_web_vision_chat_audio as chat
    from app.presence import RuntimeState

    class FakeSTT:
        def __init__(self, text, duration):
            self.text, self.duration = text, duration

        def transcribe(self, audio, sample_rate=16000, task=None, language=None):
            return {"text": self.text, "language": "en", "duration": self.duration}

    class NameLLM:
        system_prompt = "You are a curious talking head."

        def __init__(self, reply="Nice to meet you!"):
            self.calls = []
            self.reply = reply

        def generate_stream(self, prompt, system_prompt=None, max_tokens=None, temperature=None, images_b64=None, **_):
            self.calls.append({"prompt": prompt, "system_prompt": system_prompt, "images_b64": images_b64})
            if "did the person give a name" in prompt:
                yield ("Ivan", {})
            else:
                yield (self.reply, {})

    class FakeCam:
        def read_live(self):
            return None

    class BC:
        def __init__(self):
            self.msgs = []

        def send(self, m):
            self.msgs.append(m)

    class FakeVoiceEmbedder:
        def __init__(self):
            self.calls = 0

        def embed(self, audio, sample_rate=16000):
            self.calls += 1
            return np.array([0.5, -0.5, 0.5, -0.5], dtype=np.float32)

    db = os.path.join(tmp, "enroll.db")
    mem = MemoryStore(db)
    try:
        persona = "You are a curious talking head."
        pid = mem.create_person(np.array([1.0, 0.0, 0.0], dtype=np.float32))
        state = RuntimeState()
        state.current_person_id = pid
        state.follow_up_count = 1
        state.last_utterance_at = None
        voice = FakeVoiceEmbedder()
        busy = threading.Event()
        llm = NameLLM()
        audio = np.zeros(32000, dtype=np.float32)
        ans = chat.process_utterance(
            audio, stt=FakeSTT("My name is Ivan.", 2.0), llm=llm, cam=FakeCam(),
            broadcaster=BC(), ru_mode=False, memory=mem, runtime_state=state,
            voice_embedder=voice, pipeline_busy=busy, console=__import__("rich.console", fromlist=["Console"]).Console(quiet=True),
        )
        assert ans == "Nice to meet you!"
        assert voice.calls == 1
        p = mem.get_person(pid)
        assert p["voice_embedding"] is not None and np.allclose(p["voice_embedding"], [0.5, -0.5, 0.5, -0.5])
        assert p["name"] == "Ivan"
        ev = mem.recent_events(1)[0]
        assert ev["speaker_id"] == str(pid)
        assert "curious talking head" in llm.calls[0]["system_prompt"]
        assert not busy.is_set()
        # A2.5: completed utterance updates silent-timeout state and resets follow-up budget
        assert state.follow_up_count == 0
        assert state.last_utterance_at is not None and state.last_utterance_at > 0

        # short utterance: no voice enrollment; VLM fallback learns a lowercase name attempt
        state.current_person_id = pid + 1  # missing person; use a new unnamed person
        pid2 = mem.create_person(np.array([0.0, 0.0, 1.0], dtype=np.float32))
        state.current_person_id = pid2
        voice2 = FakeVoiceEmbedder()
        llm2 = NameLLM(reply="Hello there!")
        ans2 = chat.process_utterance(
            np.zeros(16000, dtype=np.float32), stt=FakeSTT("my name is ivan", 1.0),
            llm=llm2, cam=FakeCam(), broadcaster=BC(), ru_mode=False, memory=mem,
            runtime_state=state, voice_embedder=voice2, pipeline_busy=busy,
            console=__import__("rich.console", fromlist=["Console"]).Console(quiet=True),
        )
        assert ans2 == "Hello there!"
        assert voice2.calls == 0  # duration 1.0 < 1.5
        assert mem.get_person(pid2)["name"] == "Ivan"  # VLM fallback
        assert any("did the person give a name" in c["prompt"] for c in llm2.calls)
    finally:
        mem.close()


def test_facts_schema_add_get_purge(tmp):
    db = os.path.join(tmp, "facts.db")
    mem = MemoryStore(db)
    cols = {r["name"] for r in mem._db.execute("PRAGMA table_info(facts)").fetchall()}
    assert {"id", "text", "source_event_id", "first_seen", "last_confirmed"}.issubset(cols), cols
    idx = [r["name"] for r in mem._db.execute("PRAGMA index_list(facts)").fetchall()]
    assert "idx_facts_first_seen" in idx, idx
    assert mem.stats()["facts"] == 0
    assert mem.add_fact("   ") == 0

    f1 = mem.add_fact("This is an art space.", source_event_id=7)
    assert isinstance(f1, int) and f1 > 0
    rows = mem.list_facts()
    assert len(rows) == 1 and rows[0]["text"] == "This is an art space."
    assert rows[0]["source_event_id"] == 7
    last1 = rows[0]["last_confirmed"]

    time.sleep(0.01)
    f2 = mem.add_fact("Workshops happen here on weekends.")
    assert f2 != f1
    assert mem.get_facts() == ["Workshops happen here on weekends.", "This is an art space."]
    assert mem.get_facts(limit=1) == ["Workshops happen here on weekends."]
    assert mem.get_facts(limit=0) == []

    # Near duplicate: token overlap 4/5 = 0.8 (>= 0.8) updates last_confirmed, no new row.
    time.sleep(0.01)
    dup = mem.add_fact("This is a big art space", source_event_id=9)
    assert dup == f1
    assert len(mem.list_facts()) == 2
    assert mem.get_facts(limit=1)[0] == "This is an art space."
    r1 = [r for r in mem.list_facts() if r["id"] == f1][0]
    assert r1["last_confirmed"] > last1
    assert r1["source_event_id"] == 7  # original provenance kept

    time.sleep(0.01)
    f3 = mem.add_fact("The host stands in the old town.")
    assert f3 not in (f1, f2) and len(mem.list_facts()) == 3

    # purge_unnamed must NOT touch facts
    mem.create_person(np.array([1.0, 0.0, 0.0], dtype=np.float32))
    assert mem.purge_unnamed() == 1
    assert len(mem.list_facts()) == 3

    assert mem.purge_facts() == 3
    assert mem.get_facts() == [] and mem.stats()["facts"] == 0
    mem.add_fact("One more fact.")
    mem.purge()
    assert mem.get_facts() == []
    mem.close()


def test_facts_prompt_injection_and_env_switch(tmp):
    from app.presence import HOST_PERSONA
    db = os.path.join(tmp, "facts_prompt.db")
    mem = MemoryStore(db)
    old = os.environ.get("FACTS_ENABLED")
    try:
        base = mem.build_prompt(HOST_PERSONA, mode="recall")
        assert "Things you've been told about yourself:" not in base
        mem.add_fact("This is an art space.")
        fresh = mem.build_prompt(HOST_PERSONA, mode="fresh")
        assert "Things you've been told about yourself:" not in fresh
        with_facts = mem.build_prompt(HOST_PERSONA, mode="recall")
        assert "Things you've been told about yourself:" in with_facts
        assert "This is an art space." in with_facts
        assert estimate_tokens(with_facts) <= memory_mod.MAX_PROMPT_TOKENS
        assert with_facts != base

        os.environ["FACTS_ENABLED"] = "0"
        off = mem.build_prompt(HOST_PERSONA, mode="recall")
        assert "Things you've been told about yourself:" not in off
        assert off == base  # byte-identical to no-facts prompt
        # extraction hook also disabled cleanly
        class NoCallLLM:
            def generate_stream(self, *a, **kw):
                raise AssertionError("VLM should not be called when FACTS_ENABLED=0")
        assert learn_context_fact(mem, "This is an art space.", "ok", NoCallLLM(), log=None) is None
        assert len(mem.list_facts()) == 1
    finally:
        if old is None:
            os.environ.pop("FACTS_ENABLED", None)
        else:
            os.environ["FACTS_ENABLED"] = old
        mem.close()


def test_process_utterance_facts_extraction(tmp):
    import run_web_vision_chat_audio as chat
    from rich.console import Console
    from app.presence import HOST_PERSONA

    class FactSTT:
        def __init__(self, text):
            self.text = text
        def transcribe(self, audio, sample_rate=16000, task=None, language=None):
            return {"text": self.text, "language": "en", "duration": 1.0}

    class FactLLM:
        system_prompt = HOST_PERSONA
        def __init__(self):
            self.calls = []
        def generate_stream(self, prompt, system_prompt=None, max_tokens=None, temperature=None, images_b64=None, **_):
            self.calls.append(prompt)
            if "Did the person state where they are" in prompt:
                yield ("This is an art space.", {})
            else:
                yield ("I see a red flag.", {})

    class FakeCam:
        def read_live(self):
            return None

    class BC:
        def __init__(self):
            self.msgs = []
        def send(self, m):
            self.msgs.append(m)

    db = os.path.join(tmp, "facts_e2e.db")
    mem = MemoryStore(db)
    old = os.environ.get("FACTS_ENABLED")
    os.environ["FACTS_ENABLED"] = "1"
    try:
        console = Console(quiet=True)
        llm = FactLLM()
        ans = chat.process_utterance(
            DUMMY_AUDIO, stt=FactSTT("This is an art space. What do you see?"), llm=llm,
            cam=FakeCam(), broadcaster=BC(), ru_mode=False, memory=mem, console=console,
        )
        assert ans == "I see a red flag."
        facts = mem.list_facts()
        assert len(facts) == 1 and facts[0]["text"] == "This is an art space."
        ev = mem.recent_events(1)[0]
        assert facts[0]["source_event_id"] == ev["id"]
        assert sum(1 for c in llm.calls if "Did the person state where they are" in c) == 1
        nxt = mem.build_prompt(HOST_PERSONA, mode="recall")
        assert "Things you've been told about yourself:" in nxt and "This is an art space." in nxt

        # Non-trigger question: no extraction VLM call, no new fact.
        llm2 = FactLLM()
        ans2 = chat.process_utterance(
            DUMMY_AUDIO, stt=FactSTT("What do you see?"), llm=llm2, cam=FakeCam(),
            broadcaster=BC(), ru_mode=False, memory=mem, console=console,
        )
        assert ans2 == "I see a red flag."
        assert not any("Did the person state where they are" in c for c in llm2.calls)
        assert len(mem.list_facts()) == 1

        # FACTS_ENABLED=0: trigger question does not extract.
        os.environ["FACTS_ENABLED"] = "0"
        llm3 = FactLLM()
        chat.process_utterance(
            DUMMY_AUDIO, stt=FactSTT("This is a room. What do you see?"), llm=llm3,
            cam=FakeCam(), broadcaster=BC(), ru_mode=False, memory=mem, console=console,
        )
        assert not any("Did the person state where they are" in c for c in llm3.calls)
        assert len(mem.list_facts()) == 1
    finally:
        if old is None:
            os.environ.pop("FACTS_ENABLED", None)
        else:
            os.environ["FACTS_ENABLED"] = old
        mem.close()


def test_facts_extraction_fallback_and_trigger_gate(tmp):
    db = os.path.join(tmp, "facts_fallback.db")
    mem = MemoryStore(db)

    class NoneLLM:
        def __init__(self):
            self.calls = 0
        def generate_stream(self, prompt, **kw):
            self.calls += 1
            yield ("none", {})

    class BoomLLM:
        def generate_stream(self, prompt, **kw):
            raise AssertionError("trigger gate should avoid calling the VLM")

    old = os.environ.get("FACTS_ENABLED")
    os.environ["FACTS_ENABLED"] = "1"
    try:
        none_llm = NoneLLM()
        fact = learn_context_fact(mem, "This is a gallery. What do you see?", "A man.", none_llm, log=None)
        assert fact == "This is a gallery", fact
        assert none_llm.calls == 1
        assert mem.get_facts() == ["This is a gallery"]
        # "it's a" triggers the VLM, but VLM says none and fallback refuses non-place phrases
        none_llm2 = NoneLLM()
        assert learn_context_fact(mem, "It's a nice day.", "Yes.", none_llm2, log=None) is None
        assert none_llm2.calls == 1
        assert len(mem.list_facts()) == 1
        # no trigger -> no VLM call at all
        assert learn_context_fact(mem, "What do you see?", "A man.", BoomLLM(), log=None) is None
        # direct helper sanity
        assert extract_context_fact("This is an art space.", "ok", NoneLLM()) == "This is an art space"
    finally:
        if old is None:
            os.environ.pop("FACTS_ENABLED", None)
        else:
            os.environ["FACTS_ENABLED"] = old
        mem.close()


def test_is_meaningful_filter(_tmp=None):
    import run_web_vision_chat_audio as chat
    assert chat.is_meaningful("Britain", "ru")
    assert chat.is_meaningful("Britain", "en")
    assert chat.is_meaningful("Stop", "en")
    assert chat.is_meaningful("Что видишь?", "ru")
    assert chat.is_meaningful("capital of Great Britain", "ru")
    assert not chat.is_meaningful("thanks", "en")
    assert not chat.is_meaningful("thank you", "en")
    assert not chat.is_meaningful("спасибо", "ru")
    assert not chat.is_meaningful("yes", "en")
    assert not chat.is_meaningful("", "ru")
    assert not chat.is_meaningful("...", "ru")
    assert not chat.is_meaningful("oh uh", "en")


def test_merge_person(tmp):
    db = os.path.join(tmp, "merge.db")
    mem = MemoryStore(db)
    keep_emb = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    drop_emb = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    keep = mem.create_person(keep_emb, first_seen=100.0)
    mem.update_person_name(keep, "Alexander")
    mem.update_person_look_description(keep, "man with a red flag")
    mem.update_person_voice_embedding(keep, np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
    mem.increment_encounter(keep, 200.0)
    mem.mark_name_asked(keep)
    drop = mem.create_person(drop_emb, first_seen=50.0)
    mem.update_person_look_description(drop, "shorter description")
    mem.increment_encounter(drop, 300.0)
    mem.log_event(text_en="kept event", speaker_id=str(keep), answer_en="a")
    mem.log_event(text_en="moved event", speaker_id=str(drop), answer_en="b")
    assert mem.merge_person(keep, drop)
    assert mem.get_person(drop) is None
    p = mem.get_person(keep)
    assert p["name"] == "Alexander" and p["look_description"] == "man with a red flag"
    assert p["encounter_count"] == 4 and abs(p["last_seen"] - 300.0) < 1e-6 and p["first_seen"] == 50.0
    assert np.allclose(p["voice_embedding"], [1.0, 0.0, 0.0, 0.0])
    evs = {e["text_en"]: e for e in mem.recent_events(10)}
    assert evs["moved event"]["speaker_id"] == str(keep)
    assert evs["kept event"]["speaker_id"] == str(keep)
    keep2 = mem.create_person(np.array([0.0, 0.0, 1.0], dtype=np.float32), first_seen=400.0)
    drop2 = mem.create_person(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), first_seen=410.0)
    mem.update_person_voice_embedding(drop2, np.array([0.5, 0.5], dtype=np.float32))
    assert mem.merge_person(keep2, drop2)
    assert np.allclose(mem.get_person(keep2)["voice_embedding"], [0.5, 0.5])
    assert not mem.merge_person(keep2, keep2)
    assert not mem.merge_person(999, 1000)
    # drop has a name, keep does not -> keep receives the name
    k3 = mem.create_person(np.array([0.7, 0.7], dtype=np.float32), first_seen=500.0)
    d3 = mem.create_person(np.array([0.2, 0.9], dtype=np.float32), first_seen=510.0)
    mem.update_person_name(d3, "Maria")
    assert mem.merge_person(k3, d3)
    assert mem.get_person(k3)["name"] == "Maria"
    # both have names -> keep's name is preserved (never overwritten)
    k4 = mem.create_person(np.array([0.3, 0.8], dtype=np.float32), first_seen=600.0)
    d4 = mem.create_person(np.array([0.4, 0.7], dtype=np.float32), first_seen=610.0)
    mem.update_person_name(k4, "KeepName")
    mem.update_person_name(d4, "DropName")
    assert mem.merge_person(k4, d4)
    assert mem.get_person(k4)["name"] == "KeepName"
    mem.close()


def test_mic_gain_soft_limiter(_tmp=None):
    from app.pipeline import apply_mic_gain
    quiet = (0.01 * np.sin(np.linspace(0, 2 * np.pi * 50, 512)) * 32768.0).astype(np.int16).tobytes()
    boosted = apply_mic_gain(quiet, 3.0)
    assert apply_mic_gain(quiet, 1.0) == quiet
    def rms(raw):
        x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        return float(np.sqrt(np.mean(x * x)))
    r0, r1 = rms(quiet), rms(boosted)
    assert r0 > 0.005 and 2.5 * r0 <= r1 <= 3.1 * r0, (r0, r1)
    loud = (0.9 * np.sin(np.linspace(0, 2 * np.pi * 50, 512)) * 32768.0).astype(np.int16).tobytes()
    loud_out = np.frombuffer(apply_mic_gain(loud, 3.0), dtype=np.int16)
    assert int(np.abs(loud_out).max()) < 32767  # tanh soft limiter, no hard clipping
    silent = np.zeros(512, dtype=np.int16).tobytes()
    assert apply_mic_gain(silent, 3.0) == silent


def main():
    tests = [
        ("event_log_persistence", test_event_log_persistence),
        ("summarize_flow", test_summarize_flow),
        ("prompt_context_and_budget", test_prompt_context_and_budget),
        ("worst_case_prompt_budget", test_worst_case_prompt_budget),
        ("prompt_over_budget_clamps", test_prompt_over_budget_clamps),
        ("persona_length", test_persona_length),
        ("persona_third_person_rule", test_persona_third_person_rule),
        ("persona_no_place_words", test_persona_no_place_words),
        ("persona_no_cast_prose", test_persona_no_cast_prose),
        ("few_shot_shape", test_few_shot_shape),
        ("few_shot_has_cast", test_few_shot_has_cast),
        ("few_shot_no_name_collision", test_few_shot_no_name_collision),
        ("hint_pools_removed", test_hint_pools_removed),
        ("no_reminder_line", test_no_reminder_line),
        ("build_prompt_fresh_minimal", test_build_prompt_fresh_minimal),
        ("build_prompt_returning_minimal", test_build_prompt_returning_minimal),
        ("build_prompt_recall_full", test_build_prompt_recall_full),
        ("prompt_budget_per_mode", test_prompt_budget_per_mode),
        ("recall_keyword_detection", test_recall_keyword_detection),
        ("repeat_penalty_default", test_repeat_penalty_default),
        ("thinking_leak_guard", test_thinking_leak_guard),
        ("summary_worker_and_busy", test_summary_worker_and_busy),
        ("process_utterance_logging", test_process_utterance_logging),
        ("process_utterance_without_memory_unchanged", test_process_utterance_without_memory_unchanged),
        ("memory_env_switch", test_memory_env_switch),
        ("wal_checkpoint", test_wal_checkpoint),
        ("persons_schema_and_crud", test_persons_schema_and_crud),
        ("embedding_serialization_and_prompt_branches", test_embedding_serialization_and_prompt_branches),
        ("process_utterance_voice_enroll_and_name", test_process_utterance_voice_enroll_and_name),
        ("facts_schema_add_get_purge", test_facts_schema_add_get_purge),
        ("facts_prompt_injection_and_env_switch", test_facts_prompt_injection_and_env_switch),
        ("process_utterance_facts_extraction", test_process_utterance_facts_extraction),
        ("facts_extraction_fallback_and_trigger_gate", test_facts_extraction_fallback_and_trigger_gate),
        ("is_meaningful_filter", test_is_meaningful_filter),
        ("merge_person", test_merge_person),
        ("mic_gain_soft_limiter", test_mic_gain_soft_limiter),
    ]
    ok = True
    with tempfile.TemporaryDirectory(prefix="golova_mem_test_") as tmp:
        for name, fn in tests:
            t0 = time.perf_counter()
            try:
                fn(tmp)
                print(f"PASS {name} ({time.perf_counter() - t0:.2f}s)", flush=True)
            except Exception as e:
                ok = False
                import traceback
                print(f"FAIL {name}: {e}", flush=True)
                traceback.print_exc()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
