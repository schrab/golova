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

from app.memory import MemoryStore, PERSONA_MAX_TOKENS, estimate_tokens as memory_mod_tokens  # noqa: E402
from app.presence import (  # noqa: E402
    FOLLOW_UP_TEMPLATE,
    FOLLOW_UP_TEMPLATE_RU,
    GREETING_VARIANTS,
    GREETING_VARIANTS_RU,
    HOST_PERSONA,
    HOST_PERSONA_RU,
    RETURN_VISIT_HINT,
    RETURN_VISIT_HINT_RU,
    PresenceLoop,
    RuntimeState,
    extract_context_fact,
    extract_name_from_text,
    extract_name_via_vlm,
)
from app.recognition import Face  # noqa: E402
from app.conversation import ConversationHistory  # noqa: E402


class FakeVLM:
    system_prompt = HOST_PERSONA

    def __init__(self, greeting="Hello! What is your name?", description="A tall man with a beard and a gray shirt.",
                 follow_up="What do you think of this room?"):
        self.greeting = greeting
        self.description = description
        self.follow_up = follow_up
        self.calls = []

    def generate_stream(self, prompt, system_prompt=None, max_tokens=None, temperature=None, images_b64=None, few_shot=None, **_):
        self.calls.append({"prompt": prompt, "system_prompt": system_prompt, "images_b64": images_b64, "few_shot": few_shot})
        if "Describe the person" in prompt:
            yield (self.description, {})
        elif "hasn't replied" in prompt:
            yield (self.follow_up, {})
        else:
            yield (self.greeting, {})

    def greeting_calls(self):
        return [
            c for c in self.calls
            if "Describe the person" not in c["prompt"] and "hasn't replied" not in c["prompt"]
        ]

    def follow_up_calls(self):
        return [c for c in self.calls if "hasn't replied" in c["prompt"]]


class FakeTTS:
    def __init__(self):
        self.spoken = []
        self.delay = 0.0

    def speak(self, text):
        if self.delay:
            time.sleep(self.delay)
        self.spoken.append(text)
        return True


class FakeMic:
    def __init__(self):
        self.pauses = 0
        self.resumes = 0
        self.speech_active = threading.Event()

    def pause(self):
        self.pauses += 1

    def pause_if_quiet(self):
        if self.speech_active.is_set():
            return False
        self.pauses += 1
        return True

    def resume(self):
        self.resumes += 1


class FakeCamera:
    def __init__(self):
        self.frame = np.zeros((480, 640, 3), dtype=np.uint8)

    def get_frame(self):
        return self.frame


class FakeBroadcaster:
    def __init__(self):
        self.messages = []
        self._lock = threading.Lock()

    def send(self, msg):
        with self._lock:
            self.messages.append(dict(msg))


class ScriptedRecognizer:
    def __init__(self, face):
        self.face = face

    def detect(self, frame):
        return [self.face] if self.face is not None else []

    def pick_best(self, faces, shape):
        return faces[0] if faces else None


def make_face(embedding):
    return Face(bbox=(250.0, 140.0, 140.0, 160.0), score=0.95, embedding=np.asarray(embedding, dtype=np.float32))


class FakeClock:
    def __init__(self, start=1000.0):
        self.t = float(start)

    def __call__(self):
        return self.t

    def advance(self, secs):
        self.t += float(secs)


def make_loop(tmp, name, embedding=(1.0, 0.0, 0.0, 0.0), ru_mode=False, translator=None,
              clock=None, silent_timeout_secs=None, max_follow_ups=None, vlm=None,
              followup_enabled=True, followup_idle_secs=0.0, followup_min_gap_secs=0.0,
              followup_require_change=False, frame_delta_threshold=0.02):
    db = os.path.join(tmp, name)
    mem = MemoryStore(db)
    vlm = vlm or FakeVLM()
    tts = FakeTTS()
    mic = FakeMic()
    camera = FakeCamera()
    state = RuntimeState()
    busy = threading.Event()
    stop_event = threading.Event()
    face = make_face(embedding)
    logs = []
    broadcaster = FakeBroadcaster()
    conversation = ConversationHistory()
    loop = PresenceLoop(
        camera, ScriptedRecognizer(face), vlm, tts, mem, busy, state, stop_event, conversation=conversation,
        mic=mic, ru_mode=ru_mode, translator=translator, persona=vlm.system_prompt,
        silent_timeout_secs=silent_timeout_secs, max_follow_ups=max_follow_ups,
        followup_enabled=followup_enabled, followup_idle_secs=followup_idle_secs,
        followup_min_gap_secs=followup_min_gap_secs,
        followup_require_change=followup_require_change,
        frame_delta_threshold=frame_delta_threshold,
        broadcaster=broadcaster, clock=clock, log=logs.append,
    )
    return {
        "mem": mem, "vlm": vlm, "tts": tts, "mic": mic, "camera": camera,
        "state": state, "busy": busy, "stop": stop_event, "face": face,
        "loop": loop, "logs": logs, "frame": camera.frame, "broadcaster": broadcaster,
        "conversation": conversation,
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
        # Mic is never paused during presence TTS (AEC + barge-in).
        assert c["mic"].pauses == 0 and c["mic"].resumes == 0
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
        assert "Собеседник: встречались раньше." in greet["system_prompt"]
        assert "Speaking with someone you have met before" not in greet["system_prompt"]
        assert "Today so far:" not in greet["system_prompt"]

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
        assert c["mic"].pauses == 0 and c["mic"].resumes == 0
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


def test_presence_blocked_in_all_non_idle_states(tmp):
    from app.pipeline import PipelineState, PipelineStateMachine
    c = make_loop(tmp, "p3b.db")
    loop, mem, frame, face = c["loop"], c["mem"], c["frame"], c["face"]
    sm = PipelineStateMachine(pipeline_busy=c["busy"])
    loop.state_machine = sm
    try:
        loop._handle_face_present(face, frame, 1.0)
        for st in (
            PipelineState.LISTENING_UTTERANCE,
            PipelineState.STT,
            PipelineState.THINKING,
            PipelineState.SPEAKING,
        ):
            sm.transition(st, force=True)
            assert c["busy"].is_set(), st
            loop._handle_face_present(face, frame, 4.2)
            assert not loop.triggered, st
            assert not c["vlm"].greeting_calls(), st
        sm.transition(PipelineState.IDLE, force=True)
        assert not c["busy"].is_set()
        loop._handle_face_present(face, frame, 4.3)
        assert loop.triggered and len(c["vlm"].greeting_calls()) == 1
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
    loop.face_threshold = 0.42  # scenario is just below the old match threshold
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
        assert any(m.get("type") == "token" and m.get("text") == "RU: Hello! What is your name?" for m in c["broadcaster"].messages)
        assert any(m.get("type") == "done" and m.get("ru") == "RU: Hello! What is your name?" for m in c["broadcaster"].messages)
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


def trigger_greeting(c, clock):
    loop, frame, face = c["loop"], c["frame"], c["face"]
    loop._handle_face_present(face, frame, clock.t)
    clock.advance(3.1)
    loop._handle_face_present(face, frame, clock.t)
    loop.join_description_workers(timeout=2.0)


def test_silent_timeout_fires_one_follow_up(tmp):
    clock = FakeClock(1000.0)
    c = make_loop(tmp, "p8.db", clock=clock, silent_timeout_secs=12.0, max_follow_ups=1)
    loop, frame, face = c["loop"], c["frame"], c["face"]
    try:
        trigger_greeting(c, clock)
        assert len(c["vlm"].greeting_calls()) == 1
        assert c["state"].greeting_finished_at is not None
        clock.advance(11.9)
        loop._handle_face_present(face, frame, clock.t)
        assert c["vlm"].follow_up_calls() == [] and c["state"].follow_up_count == 0
        clock.advance(0.2)  # 12.1 s after greeting finished
        loop._handle_face_present(face, frame, clock.t)
        assert len(c["vlm"].follow_up_calls()) == 1
        assert c["state"].follow_up_count == 1
        assert len(c["tts"].spoken) == 2
        assert c["mic"].pauses == 0 and c["mic"].resumes == 0
        assert not c["busy"].is_set()
        assert "follow-up" in "\n".join(c["logs"])
    finally:
        c["mem"].close()


def test_follow_up_fires_once_then_stops(tmp):
    clock = FakeClock(2000.0)
    c = make_loop(tmp, "p9.db", clock=clock, silent_timeout_secs=12.0, max_follow_ups=1)
    loop, frame, face = c["loop"], c["frame"], c["face"]
    try:
        trigger_greeting(c, clock)
        clock.advance(12.1)
        loop._handle_face_present(face, frame, clock.t)
        assert len(c["vlm"].follow_up_calls()) == 1 and c["state"].follow_up_count == 1
        clock.advance(30.0)
        loop._handle_face_present(face, frame, clock.t)
        loop._handle_face_present(face, frame, clock.t)
        assert len(c["vlm"].follow_up_calls()) == 1
        assert c["state"].follow_up_count == 1
        assert len(c["tts"].spoken) == 2
    finally:
        c["mem"].close()


def test_utterance_before_timeout_delays_follow_up(tmp):
    clock = FakeClock(3000.0)
    c = make_loop(tmp, "p10.db", clock=clock, silent_timeout_secs=12.0, max_follow_ups=1)
    loop, frame, face = c["loop"], c["frame"], c["face"]
    try:
        trigger_greeting(c, clock)
        clock.advance(5.0)
        with c["state"].lock:
            c["state"].last_utterance_at = clock.t
            c["state"].follow_up_count = 0
        clock.advance(8.0)  # 13 s after greeting, but only 8 s after utterance
        loop._handle_face_present(face, frame, clock.t)
        assert c["vlm"].follow_up_calls() == [] and c["state"].follow_up_count == 0
        clock.advance(4.1)  # 12.1 s after utterance
        loop._handle_face_present(face, frame, clock.t)
        assert len(c["vlm"].follow_up_calls()) == 1
        assert c["state"].follow_up_count == 1
    finally:
        c["mem"].close()


def test_utterance_after_follow_up_resets_budget(tmp):
    clock = FakeClock(4000.0)
    c = make_loop(tmp, "p11.db", clock=clock, silent_timeout_secs=12.0, max_follow_ups=1)
    loop, frame, face = c["loop"], c["frame"], c["face"]
    try:
        trigger_greeting(c, clock)
        clock.advance(12.1)
        loop._handle_face_present(face, frame, clock.t)
        assert len(c["vlm"].follow_up_calls()) == 1 and c["state"].follow_up_count == 1
        clock.advance(3.0)
        with c["state"].lock:
            c["state"].last_utterance_at = clock.t
            c["state"].follow_up_count = 0
        clock.advance(12.1)
        loop._handle_face_present(face, frame, clock.t)
        assert len(c["vlm"].follow_up_calls()) == 2
        assert c["state"].follow_up_count == 1
        assert len(c["tts"].spoken) == 3
        second_follow_up_prompt = c["vlm"].follow_up_calls()[1]["prompt"]
        assert "What do you think of this room?" in second_follow_up_prompt
    finally:
        c["mem"].close()


def test_absent_resets_follow_up_state(tmp):
    clock = FakeClock(5000.0)
    c = make_loop(tmp, "p12.db", clock=clock, silent_timeout_secs=12.0, max_follow_ups=1)
    loop, frame, face = c["loop"], c["frame"], c["face"]
    try:
        trigger_greeting(c, clock)
        clock.advance(12.1)
        loop._handle_face_present(face, frame, clock.t)
        assert c["state"].follow_up_count == 1 and c["state"].last_greeting_en
        with c["state"].lock:
            c["state"].last_utterance_at = clock.t
        clock.advance(10.5)  # last face seen at trigger's follow-up time; > 5s absent
        loop._handle_face_absent(clock.t)
        assert not loop.triggered and loop.face_present_since is None
        assert c["state"].current_person_id is None
        assert c["state"].greeting_finished_at is None
        assert c["state"].last_utterance_at is None
        assert c["state"].follow_up_count == 0
        assert c["state"].last_greeting_en is None
    finally:
        c["mem"].close()


def test_busy_during_silent_window_skips_then_fires(tmp):
    clock = FakeClock(6000.0)
    c = make_loop(tmp, "p13.db", clock=clock, silent_timeout_secs=12.0, max_follow_ups=1)
    loop, frame, face = c["loop"], c["frame"], c["face"]
    try:
        trigger_greeting(c, clock)
        clock.advance(12.1)
        c["busy"].set()
        loop._handle_face_present(face, frame, clock.t)
        assert c["vlm"].follow_up_calls() == [] and c["state"].follow_up_count == 0
        c["busy"].clear()
        loop._handle_face_present(face, frame, clock.t)
        assert len(c["vlm"].follow_up_calls()) == 1
        assert c["state"].follow_up_count == 1
        assert not c["busy"].is_set()
    finally:
        c["mem"].close()


def test_follow_up_prompt_includes_previous_greeting(tmp):
    clock = FakeClock(7000.0)
    vlm = FakeVLM(greeting="Nice to meet you! What do you like about art?", follow_up="Do you like the red flag?")
    c = make_loop(tmp, "p14.db", clock=clock, silent_timeout_secs=12.0, max_follow_ups=1, vlm=vlm)
    loop, frame, face = c["loop"], c["frame"], c["face"]
    try:
        trigger_greeting(c, clock)
        clock.advance(12.1)
        loop._handle_face_present(face, frame, clock.t)
        follow = vlm.follow_up_calls()
        assert len(follow) == 1
        prompt = follow[0]["prompt"]
        assert "hasn't replied to your previous question" in prompt
        assert "Nice to meet you! What do you like about art?" in prompt
        assert "different light question" in prompt and "Don't repeat the previous question" in prompt
        assert follow[0]["images_b64"] and len(follow[0]["images_b64"]) == 1
        assert "curious talking head" in follow[0]["system_prompt"]
        assert c["tts"].spoken[-1] == "Do you like the red flag?"
    finally:
        c["mem"].close()


def test_greeting_sanitizes_and_resets_history(tmp):
    clock = FakeClock(17000.0)
    vlm = FakeVLM(greeting="Я вижу человека в кадре. Вы как дела?")
    c = make_loop(tmp, "p_gate_greet.db", clock=clock, vlm=vlm)
    loop, mem, frame, face = c["loop"], c["mem"], c["frame"], c["face"]
    conv = c["conversation"]
    try:
        loop.direct_ru = True
        loop.persona = HOST_PERSONA_RU
        conv.add_user("старый вопрос про правила")
        conv.add_assistant("старый ответ про время")
        trigger_greeting(c, clock)
        loop.join_description_workers(timeout=2.0)
        spoken = c["tts"].spoken[-1] if c["tts"].spoken else ""
        assert "Я вижу" not in spoken and "Вы " not in spoken, spoken
        assert spoken.startswith("Голова видит"), spoken
        msgs = conv.snapshot_messages()
        assert len(msgs) == 1 and msgs[0]["role"] == "assistant", msgs
        assert msgs[0]["content"] == spoken, msgs
        assert not any("старый" in str(m.get("content")) for m in msgs), msgs
        for variant in GREETING_VARIANTS_RU:
            assert "поздоров" in variant.lower(), variant
        assert "поприветствуй" in RETURN_VISIT_HINT_RU.lower() and "Привет" in RETURN_VISIT_HINT_RU, RETURN_VISIT_HINT_RU
    finally:
        mem.close()


def test_followup_blocked_recent_utterance(tmp):
    clock = FakeClock(12000.0)
    c = make_loop(tmp, "p_gate1.db", clock=clock, silent_timeout_secs=12.0, max_follow_ups=1,
                  followup_idle_secs=30.0, followup_min_gap_secs=0.0, followup_require_change=False)
    loop, frame, face = c["loop"], c["frame"], c["face"]
    try:
        trigger_greeting(c, clock)
        with c["state"].lock:
            c["state"].last_utterance_at = clock.t
            c["state"].last_turn_kind = "vision"
        clock.advance(13.0)  # silent timeout met, idle gate (30s) not met
        loop._handle_face_present(face, frame, clock.t)
        assert c["vlm"].follow_up_calls() == [] and c["state"].follow_up_count == 0
        clock.advance(18.0)  # 31s after utterance
        loop._handle_face_present(face, frame, clock.t)
        assert len(c["vlm"].follow_up_calls()) == 1 and c["state"].follow_up_count == 1
    finally:
        c["mem"].close()


def test_followup_blocked_unchanged_signature_then_frame_change(tmp):
    clock = FakeClock(13000.0)
    c = make_loop(tmp, "p_gate2.db", clock=clock, silent_timeout_secs=12.0, max_follow_ups=1,
                  followup_idle_secs=0.0, followup_min_gap_secs=0.0, followup_require_change=True)
    loop, frame, face = c["loop"], c["frame"], c["face"]
    try:
        trigger_greeting(c, clock)
        clock.advance(13.0)
        loop._handle_face_present(face, frame, clock.t)
        assert c["vlm"].follow_up_calls() == [] and c["state"].follow_up_count == 0
        frame[:] = 255  # new face/scene after idle: coarse frame signature changed
        loop._handle_face_present(face, frame, clock.t)
        assert len(c["vlm"].follow_up_calls()) == 1 and c["state"].follow_up_count == 1
    finally:
        c["mem"].close()


def test_followup_min_gap_and_disabled(tmp):
    clock = FakeClock(14000.0)
    c = make_loop(tmp, "p_gate3.db", clock=clock, silent_timeout_secs=12.0, max_follow_ups=5,
                  followup_idle_secs=0.0, followup_min_gap_secs=30.0, followup_require_change=False)
    loop, frame, face = c["loop"], c["frame"], c["face"]
    try:
        trigger_greeting(c, clock)
        clock.advance(12.1)
        loop._handle_face_present(face, frame, clock.t)
        assert len(c["vlm"].follow_up_calls()) == 1
        with c["state"].lock:
            c["state"].follow_up_count = 0
        clock.advance(12.1)  # silent met, but <30s since last follow-up
        loop._handle_face_present(face, frame, clock.t)
        assert len(c["vlm"].follow_up_calls()) == 1
        clock.advance(19.0)  # 31.1s since last follow-up
        loop._handle_face_present(face, frame, clock.t)
        assert len(c["vlm"].follow_up_calls()) == 2
    finally:
        c["mem"].close()
    clock2 = FakeClock(15000.0)
    c2 = make_loop(tmp, "p_gate3_off.db", clock=clock2, silent_timeout_secs=12.0, max_follow_ups=1,
                   followup_enabled=False, followup_idle_secs=0.0,
                   followup_min_gap_secs=0.0, followup_require_change=False)
    try:
        trigger_greeting(c2, clock2)
        clock2.advance(60.0)
        c2["loop"]._handle_face_present(c2["face"], c2["frame"], clock2.t)
        assert c2["vlm"].follow_up_calls() == [] and c2["state"].follow_up_count == 0
    finally:
        c2["mem"].close()


def test_followup_text_turn_face_set_unchanged_blocks(tmp):
    clock = FakeClock(16000.0)
    c = make_loop(tmp, "p_gate4.db", clock=clock, silent_timeout_secs=12.0, max_follow_ups=1,
                  followup_idle_secs=0.0, followup_min_gap_secs=0.0, followup_require_change=True)
    loop, frame, face = c["loop"], c["frame"], c["face"]
    try:
        trigger_greeting(c, clock)
        clock.advance(13.0)
        with c["state"].lock:
            c["state"].last_turn_kind = "text"
        frame[:] = 255  # frame changed, but face set unchanged after a text turn
        loop._handle_face_present(face, frame, clock.t)
        assert c["vlm"].follow_up_calls() == []
        with c["state"].lock:
            c["state"].last_turn_kind = "vision"
        loop._handle_face_present(face, frame, clock.t)
        assert len(c["vlm"].follow_up_calls()) == 1
    finally:
        c["mem"].close()


def test_max_follow_ups_zero_never_follows(tmp):
    clock = FakeClock(8000.0)
    c = make_loop(tmp, "p15.db", clock=clock, silent_timeout_secs=12.0, max_follow_ups=0)
    loop, frame, face = c["loop"], c["frame"], c["face"]
    try:
        trigger_greeting(c, clock)
        for _ in range(4):
            clock.advance(20.0)
            loop._handle_face_present(face, frame, clock.t)
        assert c["vlm"].follow_up_calls() == []
        assert c["state"].follow_up_count == 0
        assert len(c["tts"].spoken) == 1
        assert c["mic"].pauses == 0 and c["mic"].resumes == 0
    finally:
        c["mem"].close()


def test_greeting_variant_rotation_new_person(tmp):
    clock = FakeClock(9000.0)
    c = make_loop(tmp, "p16.db", clock=clock)
    loop, frame, face = c["loop"], c["frame"], c["face"]
    try:
        trigger_greeting(c, clock)
        calls = c["vlm"].greeting_calls()
        assert len(calls) == 1
        prompt = calls[0]["prompt"]
        assert prompt in GREETING_VARIANTS, prompt
        assert sum(1 for v in GREETING_VARIANTS if v in prompt) == 1
        # variant is a user prompt; system persona stays constant and free of location words
        assert "curious talking head" in calls[0]["system_prompt"]
    finally:
        c["mem"].close()


def test_return_visit_uses_return_hint(tmp):
    clock = FakeClock(9500.0)
    c = make_loop(tmp, "p17.db", clock=clock)
    loop, mem, frame, face = c["loop"], c["mem"], c["frame"], c["face"]
    try:
        pid = mem.create_person(face.embedding, first_seen=100.0)
        mem.update_person_look_description(pid, "a person in a blue coat")
        mem.update_person_name(pid, "Alexander")
        trigger_greeting(c, clock)
        calls = c["vlm"].greeting_calls()
        assert len(calls) == 1
        prompt = calls[0]["prompt"]
        assert prompt.startswith("Greet them first"), prompt
        assert "a person in a blue coat" in prompt
        assert "named Alexander" in prompt
        assert "address them as you" in prompt
        for variant in GREETING_VARIANTS:
            assert variant not in prompt
        assert "curious talking head" in calls[0]["system_prompt"]
    finally:
        c["mem"].close()


def test_direct_ru_presence(tmp):
    c = make_loop(tmp, "p_direct.db", ru_mode=True)
    loop, mem, frame, face = c["loop"], c["mem"], c["frame"], c["face"]
    try:
        loop.direct_ru = True
        loop.persona = HOST_PERSONA_RU

        def _boom(text):
            raise AssertionError("translator must not be called in direct_ru mode")

        loop.translator = _boom
        loop._handle_face_present(face, frame, 0.0)
        loop._handle_face_present(face, frame, 3.1)
        assert loop.triggered
        loop.join_description_workers(timeout=2.0)
        calls = c["vlm"].greeting_calls()
        assert len(calls) == 1
        assert calls[0]["prompt"] in GREETING_VARIANTS_RU, calls[0]["prompt"]
        from app.memory import HOST_FEW_SHOT_RU
        assert HOST_PERSONA_RU in calls[0]["system_prompt"], calls[0]["system_prompt"]
        assert "Собеседник:" in calls[0]["system_prompt"]
        assert calls[0]["few_shot"] == HOST_FEW_SHOT_RU, calls[0].get("few_shot")
        assert c["tts"].spoken and c["tts"].spoken[0] == c["vlm"].greeting
        done = [m for m in c["broadcaster"].messages if m.get("type") == "done"][-1]
        assert done["presence"] == "greeting", done
        assert done["ru"] == c["tts"].spoken[0], done
    finally:
        mem.close()


def test_direct_ru_follow_up_uses_russian_template(tmp):
    clock = FakeClock(9100.0)
    c = make_loop(tmp, "p_direct_fu.db", ru_mode=True, clock=clock,
                  silent_timeout_secs=12.0, max_follow_ups=1)
    loop, mem, frame, face = c["loop"], c["mem"], c["frame"], c["face"]
    try:
        loop.direct_ru = True
        loop.persona = HOST_PERSONA_RU
        loop.translator = lambda text: (_ for _ in ()).throw(AssertionError("translator called"))
        trigger_greeting(c, clock)
        clock.advance(13.0)
        loop._handle_face_present(face, frame, clock())
        follow = [m for m in c["vlm"].calls if "не ответил" in m["prompt"]]
        assert len(follow) == 1, [m["prompt"] for m in c["vlm"].calls]
        assert FOLLOW_UP_TEMPLATE_RU.split("{prev}")[0].strip()[:20] in follow[0]["prompt"]
        loop.join_description_workers(timeout=2.0)
    finally:
        mem.close()


def test_face_width_010_enrolls(tmp):
    clock = FakeClock(11500.0)
    c = make_loop(tmp, "p21b.db", clock=clock)
    loop, mem, frame, face = c["loop"], c["mem"], c["frame"], c["face"]
    try:
        # 58 px at 640 = 9.1%: meets the 0.09 match/enroll gate (live 4:3 ratio 0.095-0.10).
        face.bbox = (280.0, 180.0, 58.0, 80.0)
        trigger_greeting(c, clock)
        assert loop.triggered and len(c["tts"].spoken) == 1
        assert len(mem.list_persons()) == 1
        assert c["state"].current_person_id == mem.list_persons()[0]["id"]
        assert "face too small for match/enroll" not in "\n".join(c["logs"])
        loop.join_description_workers(timeout=2.0)
    finally:
        mem.close()


def test_prompt_strings_no_banned_location_words(tmp):
    banned = ("exhibition", "gallery", "museum", "visitor")
    low_persona = HOST_PERSONA.lower()
    assert "friendly and appropriate" in low_persona
    assert "bodies or appearance" in low_persona
    assert "clothing" not in low_persona
    assert len(HOST_PERSONA) <= 320 and memory_mod_tokens(HOST_PERSONA) <= 80
    strings = [HOST_PERSONA, FOLLOW_UP_TEMPLATE, RETURN_VISIT_HINT, *GREETING_VARIANTS]
    for s in strings:
        low = s.lower()
        for word in banned:
            assert word not in low, f"banned word {word!r} in prompt string: {s!r}"
    # Direct-Russian prompt strings: same guards (length clamp + no location words).
    assert len(HOST_PERSONA_RU) <= 3800 and memory_mod_tokens(HOST_PERSONA_RU) <= 950, (
        len(HOST_PERSONA_RU), memory_mod_tokens(HOST_PERSONA_RU))
    ru_banned = ("выставк", "галере", "музе", "посетител")
    ru_strings = [HOST_PERSONA_RU, FOLLOW_UP_TEMPLATE_RU, RETURN_VISIT_HINT_RU, *GREETING_VARIANTS_RU]
    for s in ru_strings:
        low = s.lower()
        for word in ru_banned:
            assert word not in low, f"banned ru word {word!r} in prompt string: {s!r}"
    class CaptureLLM:
        def __init__(self):
            self.prompts = []
        def generate_stream(self, prompt, system_prompt=None, **kwargs):
            self.prompts.append((prompt, system_prompt or ""))
            yield ("none", {})

    cap = CaptureLLM()
    assert extract_name_via_vlm("what's my name", "hello", cap) is None
    extract_context_fact("This is an art space.", "Nice.", cap)  # may return fallback fact; prompt is still captured
    for prompt, system_prompt in cap.prompts:
        low = (prompt + "\n" + system_prompt).lower()
        assert all(w not in low for w in banned), (prompt, system_prompt)
    db = os.path.join(tmp, "p18.db")
    mem = MemoryStore(db)
    try:
        unknown = mem.build_prompt(HOST_PERSONA)
        assert all(w not in unknown.lower() for w in banned), unknown
        pid = mem.create_person(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
        known = mem.build_prompt(HOST_PERSONA, person_id=pid)
        assert all(w not in known.lower() for w in banned), known
    finally:
        mem.close()


def test_face_cosine_0485_matches_existing(tmp):
    import math
    emb = (0.485, math.sqrt(1.0 - 0.485 ** 2), 0.0, 0.0)
    c = make_loop(tmp, "p19.db", embedding=emb)
    mem, loop = c["mem"], c["loop"]
    try:
        existing = mem.create_person(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), first_seen=100.0)
        trigger_greeting(c, FakeClock(1900.0))
        assert len(mem.list_persons()) == 1, mem.list_persons()
        assert c["state"].current_person_id == existing
        assert mem.get_person(existing)["encounter_count"] == 2
        logged = "\n".join(c["logs"])
        assert "low-confidence face match person=#" in logged, logged
        assert "0.485" in logged, logged
        loop.join_description_workers(timeout=2.0)
    finally:
        mem.close()


def test_speech_active_blocks_trigger_and_followup(tmp):
    clock = FakeClock(10000.0)
    c = make_loop(tmp, "p20.db", clock=clock, silent_timeout_secs=12.0, max_follow_ups=1)
    loop, frame, face, mic = c["loop"], c["frame"], c["face"], c["mic"]
    try:
        # mid-phrase: do not trigger a greeting
        mic.speech_active.set()
        loop._handle_face_present(face, frame, clock.t)
        clock.advance(3.1)
        loop._handle_face_present(face, frame, clock.t)
        assert not loop.triggered and not c["tts"].spoken
        mic.speech_active.clear()
        loop._handle_face_present(face, frame, clock.t)
        assert loop.triggered and len(c["tts"].spoken) == 1
        loop.join_description_workers(timeout=2.0)
        # mid-phrase at the silent deadline: do not fire follow-up
        clock.advance(12.1)
        mic.speech_active.set()
        loop._handle_face_present(face, frame, clock.t)
        assert c["vlm"].follow_up_calls() == [] and c["state"].follow_up_count == 0
        mic.speech_active.clear()
        loop._handle_face_present(face, frame, clock.t)
        assert len(c["vlm"].follow_up_calls()) == 1 and c["state"].follow_up_count == 1
    finally:
        c["mem"].close()


def test_small_face_greets_without_match_or_enroll(tmp):
    clock = FakeClock(11000.0)
    c = make_loop(tmp, "p21.db", clock=clock)
    loop, mem, frame, face = c["loop"], c["mem"], c["frame"], c["face"]
    try:
        # 52 px at 640 = 8.1%: above 8% trigger gate, below 9% match/enroll gate.
        face.bbox = (280.0, 180.0, 52.0, 80.0)
        trigger_greeting(c, clock)
        assert loop.triggered and len(c["tts"].spoken) == 1
        assert mem.list_persons() == []
        assert c["state"].current_person_id is None
        greet = c["vlm"].greeting_calls()[0]
        assert greet["prompt"] in GREETING_VARIANTS
        assert "face too small for match/enroll" in "\n".join(c["logs"])
        # Step closer (140 px = 21.9% >= 9%) and reset presence: now matched/enrolled.
        face.bbox = (250.0, 140.0, 140.0, 160.0)
        loop.triggered = False
        loop.face_present_since = None
        clock.advance(20.0)
        trigger_greeting(c, clock)
        assert len(mem.list_persons()) == 1
        assert c["state"].current_person_id == mem.list_persons()[0]["id"]
        loop.join_description_workers(timeout=2.0)
    finally:
        mem.close()


def test_conversation_hold_blocks_new_greeting(tmp):
    clock = FakeClock(12000.0)
    c = make_loop(tmp, "p22.db", clock=clock)
    loop, state, frame, face = c["loop"], c["state"], c["frame"], c["face"]
    try:
        with state.lock:
            state.last_interaction_at = clock.t
        loop._handle_face_present(face, frame, clock.t)
        clock.advance(3.1)
        loop._handle_face_present(face, frame, clock.t)
        assert not loop.triggered and not c["tts"].spoken
        clock.advance(20.0)  # hold expired
        loop._handle_face_present(face, frame, clock.t)
        assert loop.triggered and len(c["tts"].spoken) == 1
        loop.join_description_workers(timeout=2.0)
    finally:
        c["mem"].close()


def test_presence_broadcasts_greeting_and_followup(tmp):
    clock = FakeClock(13000.0)
    c = make_loop(tmp, "p23.db", clock=clock, silent_timeout_secs=12.0, max_follow_ups=1)
    loop, frame, face = c["loop"], c["frame"], c["face"]
    c["tts"].delay = 0.08
    try:
        trigger_greeting(c, clock)
        msgs = c["broadcaster"].messages
        assert any(m["type"] == "token" and m["text"] == "Hello! What is your name?" for m in msgs), msgs
        greet_done = [m for m in msgs if m["type"] == "done" and m.get("presence") == "greeting"]
        assert len(greet_done) == 1 and greet_done[0]["en"] == "Hello! What is your name?"
        g = greet_done[0]
        assert g["vlm_time"] < 0.05, g
        assert g["tts_time"] >= 0.06, g
        assert g["total_time"] >= g["tts_time"], g
        assert "translate_time" in g
        clock.advance(12.1)
        loop._handle_face_present(face, frame, clock.t)
        msgs = c["broadcaster"].messages
        assert any(m["type"] == "token" and m["text"] == "What do you think of this room?" for m in msgs), msgs
        fu_done = [m for m in msgs if m["type"] == "done" and m.get("presence") == "follow-up"]
        assert len(fu_done) == 1 and fu_done[0]["en"] == "What do you think of this room?"
        f = fu_done[0]
        assert f["vlm_time"] < 0.05 and f["tts_time"] >= 0.06 and f["total_time"] >= f["tts_time"], f
    finally:
        c["mem"].close()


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
        test_presence_blocked_in_all_non_idle_states,
        test_silent_timeout_fires_one_follow_up,
        test_follow_up_fires_once_then_stops,
        test_utterance_before_timeout_delays_follow_up,
        test_utterance_after_follow_up_resets_budget,
        test_absent_resets_follow_up_state,
        test_busy_during_silent_window_skips_then_fires,
        test_follow_up_prompt_includes_previous_greeting,
        test_greeting_sanitizes_and_resets_history,
        test_followup_blocked_recent_utterance,
        test_followup_blocked_unchanged_signature_then_frame_change,
        test_followup_min_gap_and_disabled,
        test_followup_text_turn_face_set_unchanged_blocks,
        test_max_follow_ups_zero_never_follows,
        test_greeting_variant_rotation_new_person,
        test_return_visit_uses_return_hint,
        test_prompt_strings_no_banned_location_words,
        test_direct_ru_presence,
        test_direct_ru_follow_up_uses_russian_template,
        test_face_cosine_0485_matches_existing,
        test_speech_active_blocks_trigger_and_followup,
        test_small_face_greets_without_match_or_enroll,
        test_face_width_010_enrolls,
        test_conversation_hold_blocks_new_greeting,
        test_presence_broadcasts_greeting_and_followup,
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
