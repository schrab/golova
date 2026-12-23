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

import app.memory as memory_mod
from app.memory import MemoryStore, SummaryWorker, estimate_tokens, local_day_start


class FakeLLM:
    def __init__(self, reply="Ivan asked about the weather and the robot described a red flag on the wall.", fail=False):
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
    tr.tr_en2ru_safe = lambda s: "[RU] " + s
    try:
        now = time.time()
        mem.log_event(
            text_en="What do you see?",
            answer_en="I see a flag.",
            answer_ru="Я вижу флаг.",
            ts=now - 60,
        )
        llm = FakeLLM()
        row = mem.summarize(llm, now=now)
        assert row is not None
        assert row["text"] == llm.reply
        assert row["text_ru"] == "[RU] " + llm.reply
        assert len(llm.calls) == 1
        call = llm.calls[0]
        assert call["max_tokens"] == 120 and call["temperature"] == 0.2
        assert call["images_b64"] is None
        assert "What do you see?" in call["prompt"]
        assert "I see a flag." in call["prompt"]

        # no new events -> no LLM call
        assert mem.summarize(llm, now=now + 10) is None
        assert len(llm.calls) == 1

        # new event same day -> merges previous summary, saves another day row
        mem.log_event(
            text_en="Who is there?",
            answer_en="A person is sitting indoors.",
            ts=now + 20,
        )
        llm2 = FakeLLM(reply="Ivan asked about the scene; the robot saw a flag and a person indoors.")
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
    prompt = mem.build_prompt(persona, now=today0 + 120, speaker=None)
    assert prompt.startswith(persona)
    assert "Yesterday: Yesterday Ivan asked about the garage camera" in prompt
    # top-3 earlier events only (newest three of the four), no raw today turns
    assert "Old question 4" in prompt and "Old question 3" in prompt and "Old question 2" in prompt
    assert "Old question 1" not in prompt
    assert "Today raw question" not in prompt
    assert "Current speaker: unknown." in prompt
    assert estimate_tokens(prompt) <= memory_mod.MAX_PROMPT_TOKENS

    # today's summary present: clamped, both today + yesterday kept within budget
    mem.save_summary(today0, today0 + 130, "day", "Today: " + "x" * 3000)
    prompt2 = mem.build_prompt(persona, now=today0 + 200, speaker="ivan")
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
    prompt = mem.build_prompt(("p " * 5000), now=today0 + 60, speaker=("speaker " * 50))
    tokens = estimate_tokens(prompt)
    assert tokens <= 330, f"{tokens} tokens > 330"
    assert tokens <= memory_mod.MAX_PROMPT_TOKENS
    mem.close()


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
            "dummy", stt=FakeSTT(), llm=llm, cam=FakeCam(), broadcaster=bc,
            ru_mode=True, memory=mem,
        )
        assert ans == "Я вижу флаг на стене."
        assert [m["type"] for m in bc.msgs] == ["transcript", "token", "done"]
        assert bc.msgs[2]["ru"] == "Я вижу флаг на стене."
        assert llm.calls[0]["system_prompt"].startswith("You are Golova")
        assert "Today so far:" in llm.calls[0]["system_prompt"]
        rows = mem.recent_events(5)
        assert len(rows) == 1
        ev = rows[0]
        assert ev["kind"] == "utterance"
        assert ev["text_en"] == "What is on the camera?"
        assert ev["answer_en"] == "I see a flag on the wall."
        assert ev["answer_ru"] == "Я вижу флаг на стене."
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
    ans = chat.process_utterance("dummy", stt=FakeSTT(), llm=llm, cam=FakeCam(), broadcaster=bc, ru_mode=False)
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


def main():
    tests = [
        ("event_log_persistence", test_event_log_persistence),
        ("summarize_flow", test_summarize_flow),
        ("prompt_context_and_budget", test_prompt_context_and_budget),
        ("worst_case_prompt_budget", test_worst_case_prompt_budget),
        ("summary_worker_and_busy", test_summary_worker_and_busy),
        ("process_utterance_logging", test_process_utterance_logging),
        ("process_utterance_without_memory_unchanged", test_process_utterance_without_memory_unchanged),
        ("memory_env_switch", test_memory_env_switch),
        ("wal_checkpoint", test_wal_checkpoint),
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
