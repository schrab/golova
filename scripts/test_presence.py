#!/usr/bin/env python3
"""Offline tests for A2 presence loop and name learning (mocked camera/VLM)."""

import os
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from app.memory import MemoryStore  # noqa: E402
from app.presence import (  # noqa: E402
    PresenceLoop,
    RuntimeState,
    extract_name_from_text,
    extract_name_via_vlm,
)
from app.recognition import Face  # noqa: E402


class FakeVLM:
    system_prompt = "You are a curious gallery host."

    def __init__(self, greeting="Hello! What is your name?", description="A tall man with a beard and a gray shirt."):
        self.greeting = greeting
        self.description = description
        self.calls = []

    def generate_stream(self, prompt, system_prompt=None, max_tokens=None, temperature=None, images_b64=None, **_):
        self.calls.append({"prompt": prompt, "system_prompt": system_prompt, "images_b64": images_b64})
        if "Describe the person" in prompt:
            yield (self.description, {})
        else:
            yield (self.greeting, {})

    def greeting_calls(self):
        return [c for c in self.calls if "A visitor just stopped" in c["prompt"]]


class FakeTTS:
    def __init__(self):
        self.spoken = []

    def speak(self, text):
        self.spoken.append(text)
        return True


class FakeMic:
    def __init__(self):
        self.pauses = 0
        self.resumes = 0

    def pause(self):
        self.pauses += 1

    def resume(self):
        self.resumes += 1


class FakeCamera:
    def __init__(self):
        self.frame = np.zeros((480, 640, 3), dtype=np.uint8)

    def get_frame(self):
        return self.frame


class ScriptedRecognizer:
    def __init__(self, face):
        self.face = face

    def detect(self, frame):
        return [self.face] if self.face is not None else []

    def pick_best(self, faces, shape):
        return faces[0] if faces else None


def make_face(embedding):
    return Face(bbox=(250.0, 140.0, 140.0, 160.0), score=0.95, embedding=np.asarray(embedding, dtype=np.float32))


def make_loop(tmp, name, embedding=(1.0, 0.0, 0.0, 0.0), ru_mode=False, translator=None):
    db = os.path.join(tmp, name)
    mem = MemoryStore(db)
    vlm = FakeVLM()
    tts = FakeTTS()
    mic = FakeMic()
    camera = FakeCamera()
    state = RuntimeState()
    busy = threading.Event()
    stop_event = threading.Event()
    face = make_face(embedding)
    logs = []
    loop = PresenceLoop(
        camera, ScriptedRecognizer(face), vlm, tts, mem, busy, state, stop_event,
        mic=mic, ru_mode=ru_mode, translator=translator, persona=vlm.system_prompt,
        log=logs.append,
    )
    return {
        "mem": mem, "vlm": vlm, "tts": tts, "mic": mic, "camera": camera,
        "state": state, "busy": busy, "stop": stop_event, "face": face,
        "loop": loop, "logs": logs, "frame": camera.frame,
    }


def test_state_transitions_and_reset(tmp):
    c = make_loop(tmp, "p1.db")
    loop, mem, frame, face = c["loop"], c["mem"], c["frame"], c["face"]
    try:
        loop._handle_face_absent(0.0)
        loop._handle_face_present(face, frame, 1.0)
        loop._handle_face_present(face, frame, 2.0)
        assert not loop.triggered and not c["vlm"].calls and not mem.list_persons()

        loop._handle_face_present(face, frame, 4.1)  # sustained 3.1s -> first trigger
        assert loop.triggered
        loop.join_description_workers(timeout=2.0)
        assert len(c["vlm"].greeting_calls()) == 1
        assert len(c["tts"].spoken) == 1 and c["tts"].spoken[0] == "Hello! What is your name?"
        assert c["mic"].pauses == 1 and c["mic"].resumes == 1
        assert not c["busy"].is_set()
        persons = mem.list_persons()
        assert len(persons) == 1
        pid = persons[0]["id"]
        p = mem.get_person(pid)
        assert p["face_embedding"] is not None
        assert p["look_description"] == "A tall man with a beard and a gray shirt."
        assert p["name_asked"] == 1
        assert c["state"].current_person_id == pid
        assert not c["state"].conversation_active
        greet = c["vlm"].greeting_calls()[0]
        assert greet["images_b64"] and len(greet["images_b64"]) == 1
        assert "returning visitor (met 1x)" in greet["system_prompt"]
        assert "ask casually" in greet["system_prompt"]

        # Present face stays: no re-trigger.
        loop._handle_face_present(face, frame, 5.0)
        assert len(c["vlm"].greeting_calls()) == 1
        assert len(c["tts"].spoken) == 1

        # Absent < 5s: no reset yet.
        loop._handle_face_absent(6.0)
        assert loop.triggered and c["state"].current_person_id == pid

        # Absent >= 5s: reset and clear current_person_id.
        loop._handle_face_absent(10.1)
        assert not loop.triggered and loop.face_present_since is None
        assert c["state"].current_person_id is None
        assert not c["state"].conversation_active

        # New sustained look triggers again and matches the same person (met 2x).
        loop._handle_face_present(face, frame, 11.0)
        loop._handle_face_present(face, frame, 14.1)
        assert len(c["vlm"].greeting_calls()) == 2
        assert len(c["tts"].spoken) == 2
        assert c["mic"].pauses == 2 and c["mic"].resumes == 2
        assert len(mem.list_persons()) == 1
        p2 = mem.get_person(pid)
        assert p2["encounter_count"] == 2
        assert p2["name_asked"] == 2
        assert c["state"].current_person_id == pid
    finally:
        loop.join_description_workers(timeout=2.0)
        mem.close()


def test_face_present_too_short_no_trigger(tmp):
    c = make_loop(tmp, "p2.db")
    loop, mem, frame, face = c["loop"], c["mem"], c["frame"], c["face"]
    try:
        loop._handle_face_present(face, frame, 1.0)
        loop._handle_face_present(face, frame, 2.0)  # only 1.0s < 3.0s
        loop._handle_face_absent(7.1)  # absent 5.1s -> reset
        assert not loop.triggered
        assert not c["vlm"].calls
        assert not mem.list_persons()
        assert c["state"].current_person_id is None
    finally:
        mem.close()


def test_busy_skips_then_triggers(tmp):
    c = make_loop(tmp, "p3.db")
    loop, mem, frame, face = c["loop"], c["mem"], c["frame"], c["face"]
    try:
        loop._handle_face_present(face, frame, 1.0)
        c["busy"].set()
        loop._handle_face_present(face, frame, 4.1)
        assert not loop.triggered and not c["vlm"].greeting_calls()
        c["busy"].clear()
        loop._handle_face_present(face, frame, 4.2)
        assert loop.triggered and len(c["vlm"].greeting_calls()) == 1
        assert not c["busy"].is_set()
        loop.join_description_workers(timeout=2.0)
    finally:
        mem.close()


def test_matched_and_new_person(tmp):
    c = make_loop(tmp, "p4.db")
    mem, loop = c["mem"], c["loop"]
    try:
        existing = mem.create_person(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), first_seen=100.0)
        # Same embedding -> match existing, increment encounter
        loop._handle_face_present(c["face"], c["frame"], 0.0)
        loop._handle_face_present(c["face"], c["frame"], 3.1)
        assert len(mem.list_persons()) == 1
        assert c["state"].current_person_id == existing
        assert mem.get_person(existing)["encounter_count"] == 2
        loop.join_description_workers(timeout=2.0)
        # Reset then orthogonal face -> new person row
        loop._handle_face_absent(30.0)
        loop.triggered = False
        loop.face_present_since = None
        new_face = make_face((0.0, 1.0, 0.0, 0.0))
        t_before = time.time()
        loop._handle_face_present(new_face, c["frame"], 31.0)
        loop._handle_face_present(new_face, c["frame"], 34.1)
        t_after = time.time()
        persons = mem.list_persons()
        assert len(persons) == 2
        newp = [p for p in persons if p["id"] != existing][0]
        assert c["state"].current_person_id == newp["id"]
        assert newp["encounter_count"] == 1
        assert t_before - 1 <= newp["first_seen"] <= t_after + 1
        assert newp["face_embedding"] is not None
        loop.join_description_workers(timeout=2.0)
    finally:
        mem.close()


def test_near_face_duplicate_logged(tmp):
    c = make_loop(tmp, "p4b.db", embedding=(0.4, 0.9165, 0.0, 0.0))
    mem, loop = c["mem"], c["loop"]
    try:
        existing = mem.create_person(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), first_seen=100.0)
        loop._handle_face_present(c["face"], c["frame"], 0.0)
        loop._handle_face_present(c["face"], c["frame"], 3.1)
        persons = mem.list_persons()
        assert len(persons) == 2, persons
        assert c["state"].current_person_id != existing
        logged = "\n".join(c["logs"])
        assert "possible duplicate face" in logged, logged
        assert f"with #{existing}" in logged, logged
        loop.join_description_workers(timeout=2.0)
    finally:
        mem.close()


def test_ru_greeting_translation(tmp):
    c = make_loop(tmp, "p5.db", ru_mode=True, translator=lambda s: "RU: " + s)
    loop, mem = c["loop"], c["mem"]
    try:
        loop._handle_face_present(c["face"], c["frame"], 0.0)
        loop._handle_face_present(c["face"], c["frame"], 3.1)
        assert c["tts"].spoken == ["RU: Hello! What is your name?"]
        assert loop._last_greeting == ("Hello! What is your name?", "RU: Hello! What is your name?")
        loop.join_description_workers(timeout=2.0)
    finally:
        mem.close()


def test_threaded_run_triggers_once(tmp):
    db = os.path.join(tmp, "p6.db")
    mem = MemoryStore(db)
    face = make_face((1.0, 0.0, 0.0, 0.0))
    vlm = FakeVLM()
    tts = FakeTTS()
    camera = FakeCamera()
    state = RuntimeState()
    busy = threading.Event()
    stop_event = threading.Event()
    loop = PresenceLoop(
        camera, ScriptedRecognizer(face), vlm, tts, mem, busy, state, stop_event,
        persona=vlm.system_prompt, poll_secs=0.01, sustained_secs=0.03,
        absent_reset_secs=0.05, log=lambda m: None,
    )
    try:
        loop.start()
        time.sleep(0.3)
        stop_event.set()
        loop.join(timeout=2.0)
        loop.join_description_workers(timeout=2.0)
        assert not loop.is_alive()
        assert len(vlm.greeting_calls()) == 1
        assert len(tts.spoken) == 1
        assert len(mem.list_persons()) == 1
        assert state.current_person_id == mem.list_persons()[0]["id"]
    finally:
        stop_event.set()
        mem.close()


def test_repeated_new_persons_no_thread_leak(tmp):
    db = os.path.join(tmp, "p7.db")
    mem = MemoryStore(db)
    vlm = FakeVLM()
    tts = FakeTTS()
    camera = FakeCamera()
    state = RuntimeState()
    busy = threading.Event()
    stop_event = threading.Event()
    rec = ScriptedRecognizer(None)
    loop = PresenceLoop(
        camera, rec, vlm, tts, mem, busy, state, stop_event,
        persona=vlm.system_prompt, log=lambda m: None,
    )
    rng = np.random.default_rng(7)
    try:
        base = len(threading.enumerate())
        for i in range(12):
            emb = rng.standard_normal(64).astype(np.float32)
            emb /= np.linalg.norm(emb)
            face = Face(bbox=(250.0, 140.0, 140.0, 160.0), score=0.95, embedding=emb)
            rec.face = face
            loop.triggered = False
            loop.face_present_since = None
            loop._handle_face_present(face, camera.frame, float(i) * 10.0)
            loop._handle_face_present(face, camera.frame, float(i) * 10.0 + 3.1)
        loop.join_description_workers(timeout=5.0)
        persons = mem.list_persons()
        assert len(persons) == 12, len(persons)
        assert all(p["look_description"] for p in persons)
        assert len(tts.spoken) == 12
        alive = [t.name for t in threading.enumerate() if t.name.startswith("look-desc-")]
        assert not alive, alive
        assert len(threading.enumerate()) <= base + 1
    finally:
        mem.close()


def test_name_extraction(_tmp=None):
    assert extract_name_from_text("My name is Ivan.") == "Ivan"
    assert extract_name_from_text("Hi, I'm called Maria.") == "Maria"
    assert extract_name_from_text("Call me Alex, please.") == "Alex"
    assert extract_name_from_text("Hi, I'm Dispatcher.") == "Dispatcher"
    assert extract_name_from_text("Hello, I am Ivan.") == "Ivan"
    assert extract_name_from_text("This is Maria.") == "Maria"
    assert extract_name_from_text("Alexander here.") == "Alexander"
    assert extract_name_from_text("my name Ivan") == "Ivan"
    assert extract_name_from_text("me Ivan") == "Ivan"
    assert extract_name_from_text("I am hungry.") is None
    assert extract_name_from_text("I'm Tired.") is None
    assert extract_name_from_text("This is a flag.") is None
    assert extract_name_from_text("This is Golova.") is None
    assert extract_name_from_text("What is your name?") is None
    assert extract_name_from_text("Меня зовут Иван.") == "Иван"

    class NameVLM:
        def __init__(self, reply):
            self.reply = reply

        def generate_stream(self, prompt, **kwargs):
            yield (self.reply, {})

    assert extract_name_via_vlm("what's my name", "hello", NameVLM("none")) is None
    assert extract_name_via_vlm("what's my name", "hello", NameVLM("Ivan.")) == "Ivan"
    assert extract_name_via_vlm("what's my name", "hello", NameVLM("no idea at all")) is None


def main():
    tests = [
        test_state_transitions_and_reset,
        test_face_present_too_short_no_trigger,
        test_busy_skips_then_triggers,
        test_matched_and_new_person,
        test_near_face_duplicate_logged,
        test_ru_greeting_translation,
        test_threaded_run_triggers_once,
        test_repeated_new_persons_no_thread_leak,
        test_name_extraction,
    ]
    ok = True
    with tempfile.TemporaryDirectory(prefix="golova_presence_test_") as tmp:
        for fn in tests:
            t0 = time.perf_counter()
            try:
                fn(tmp)
                print(f"PASS {fn.__name__} ({time.perf_counter() - t0:.2f}s)", flush=True)
            except Exception as e:
                ok = False
                import traceback
                print(f"FAIL {fn.__name__}: {e}", flush=True)
                traceback.print_exc()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
