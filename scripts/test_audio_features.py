#!/usr/bin/env python3
"""Offline tests for AEC/filler/barge-in audio features (no models/audio)."""

import os
import subprocess
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from app.pipeline import PipelineState, PipelineStateMachine, TurnControl  # noqa: E402
from app.streaming import StreamingRuPipeline  # noqa: E402
from app.thinking_filler import ThinkingFiller, ensure_thinking_filler  # noqa: E402


class FakeBroadcaster:
    def __init__(self):
        self.messages = []
        self._lock = threading.Lock()

    def send(self, msg):
        with self._lock:
            self.messages.append(dict(msg))

    def of_type(self, kind):
        with self._lock:
            return [m for m in self.messages if m.get("type") == kind]


def test_state_machine_and_busy():
    busy = threading.Event()
    sm = PipelineStateMachine(pipeline_busy=busy)
    assert sm.state == PipelineState.IDLE and not busy.is_set()
    assert not sm.transition(PipelineState.SPEAKING)  # illegal from IDLE
    assert sm.transition(PipelineState.LISTENING_UTTERANCE) and busy.is_set()
    assert sm.transition(PipelineState.STT) and busy.is_set()
    assert sm.transition(PipelineState.THINKING) and busy.is_set()
    assert sm.transition(PipelineState.SPEAKING) and busy.is_set()
    # Barge-in allowed from THINKING and SPEAKING.
    assert sm.transition(PipelineState.LISTENING_UTTERANCE, allowed_from={PipelineState.SPEAKING})
    assert sm.transition(PipelineState.IDLE) and not busy.is_set()
    sm.transition(PipelineState.LISTENING_UTTERANCE)
    sm.transition(PipelineState.STT)
    sm.transition(PipelineState.THINKING)
    assert sm.transition(PipelineState.LISTENING_UTTERANCE, allowed_from={PipelineState.THINKING})
    assert sm.state == PipelineState.LISTENING_UTTERANCE and busy.is_set()


class FakeSynthTTS:
    sample_rate = 22050

    def __init__(self):
        self.calls = []

    def synthesize(self, text):
        self.calls.append(text)
        n = int(0.3 * self.sample_rate)
        arr = (0.8 * np.sin(np.linspace(0, 20, n)) * 32767).astype(np.int16)
        return {"audio": arr, "sample_rate": self.sample_rate}


def test_thinking_filler_cache_and_volume(tmp):
    tts = FakeSynthTTS()
    wav_path = Path(tmp) / "cache" / "thinking_filler.wav"
    out = ensure_thinking_filler(tts, "voice-a", cache_path=wav_path, volume=0.4, log=lambda m: None)
    assert out == str(wav_path) and wav_path.is_file(), out
    assert len(tts.calls) == 1
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        frames = wf.getnframes()
        data = np.frombuffer(wf.readframes(frames), dtype=np.int16)
    assert abs(frames / sr - 30.0) < 0.5, frames / sr  # one long ~30 s take, not a 2 s loop
    peak = np.abs(data.astype(np.float32) / 32768.0).max()
    assert 0.25 <= peak <= 0.45, peak  # ~0.4 volume; splice crossfades may dip
    # Same voice/volume/text -> cached, no new synthesis.
    ensure_thinking_filler(tts, "voice-a", cache_path=wav_path, volume=0.4, log=lambda m: None)
    assert len(tts.calls) == 1
    # Voice changed -> regenerate.
    ensure_thinking_filler(tts, "voice-b", cache_path=wav_path, volume=0.4, log=lambda m: None)
    assert len(tts.calls) == 2
    # Missing file -> regenerate.
    wav_path.unlink()
    ensure_thinking_filler(tts, "voice-b", cache_path=wav_path, volume=0.4, log=lambda m: None)
    assert len(tts.calls) == 3 and wav_path.is_file()


class FakePopen:
    counter = 0
    instances = []

    def __init__(self, cmd, stdout=None, stderr=None):
        FakePopen.counter += 1
        self.cmd = list(cmd)
        self.pid = FakePopen.counter
        self.returncode = None
        self.terminated = False
        self.killed = False
        self._done = threading.Event()
        FakePopen.instances.append(self)

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        self._done.wait(timeout=timeout)
        return self.returncode

    def terminate(self):
        self.terminated = True
        self.returncode = -15
        self._done.set()

    def kill(self):
        self.killed = True
        self.returncode = -9
        self._done.set()


class FakePopenLoop(FakePopen):
    def __init__(self, cmd, stdout=None, stderr=None):
        super().__init__(cmd, stdout, stderr)
        self._done.set()  # exit immediately so the loop respawns
        self.returncode = 0


def test_thinking_filler_loops_paplay_on_tts_sink(tmp):
    wav_path = Path(tmp) / "filler.wav"
    wav_path.write_bytes(b"RIFF")
    insts = []

    def fake_popen(cmd, stdout=None, stderr=None):
        p = FakePopenLoop(cmd, stdout, stderr)
        insts.append(p)
        return p

    orig = subprocess.Popen
    subprocess.Popen = fake_popen
    try:
        filler = ThinkingFiller(str(wav_path), sink="alsa_output.platform-sound.analog-stereo", enabled=True, log=lambda m: None)
        assert filler.start()
        deadline = time.time() + 2.0
        while time.time() < deadline and len(insts) < 2:
            time.sleep(0.02)
        assert len(insts) >= 2, len(insts)
        assert insts[0].cmd[0] == "paplay"
        assert "--device=alsa_output.platform-sound.analog-stereo" in insts[0].cmd
        assert insts[0].cmd[-1] == str(wav_path)
        filler.stop()
        count = len(insts)
        time.sleep(0.15)
        assert len(insts) == count, "filler kept spawning after stop()"
        assert not filler.active
    finally:
        subprocess.Popen = orig


class FakeTTS:
    def __init__(self, block=False):
        self.spoken = []
        self.stop_calls = 0
        self._lock = threading.Lock()
        self._release = threading.Event()
        self._started = threading.Event()
        self.block = block

    def speak(self, text):
        with self._lock:
            self.spoken.append(text)
        self._started.set()
        if self.block:
            self._release.wait(timeout=5.0)
        return True

    def stop_playback(self):
        with self._lock:
            self.stop_calls += 1
        self._release.set()
        return True

    def wait_started(self, timeout=3.0):
        assert self._started.wait(timeout=timeout)


def test_streaming_cancel_discards_queue_and_stops_playback():
    broadcaster = FakeBroadcaster()
    tts = FakeTTS(block=True)
    pipe = StreamingRuPipeline(
        broadcaster=broadcaster,
        translate_fn=lambda s: s,
        tts=tts,
        broadcast_tokens=True,
    )
    try:
        pipe.feed("One. Two. Three. Four.")
        tts.wait_started()
        pipe.cancel()
        after_cancel = len(broadcaster.of_type("token"))
        partial = pipe.partial_text()
        pipe.feed("Five. Six.")
        answer, _, _ = pipe.finish_translation()
        pipe.wait_tts()
        time.sleep(0.1)
        assert tts.stop_calls >= 1
        assert len(broadcaster.of_type("token")) == after_cancel
        assert "Five" not in answer and "Six" not in answer
        assert tts.spoken == ["One."], tts.spoken
        assert partial.startswith("One."), partial
    finally:
        pipe.shutdown()


def test_barge_in_during_thinking_clears_flag_next_utterance():
    import run_web_vision_chat_audio as chat

    class FakeSTT:
        def transcribe(self, audio, sample_rate=16000, task=None):
            return {"text": "Hello there friend", "duration": 1.0}

    class FakeCam:
        def read_live(self):
            return None

    class SlowLLM:
        system_prompt = "You are Golova."

        def generate_stream(self, question, system_prompt=None, images_b64=None):
            time.sleep(2.0)
            yield ("late answer", {})

    class FakeFiller:
        def __init__(self):
            self.starts = 0
            self.stops = 0
            self._active = False

        def start(self):
            self.starts += 1
            self._active = True
            return True

        def stop(self):
            self.stops += 1
            self._active = False
            return True

        @property
        def active(self):
            return self._active

    sm = PipelineStateMachine()
    barge = threading.Event()
    tc = TurnControl(barge_in_event=barge)
    filler = FakeFiller()
    broadcaster = FakeBroadcaster()
    result = {}

    def run():
        result["out"] = chat.process_utterance(
            np.zeros(1600, dtype=np.float32),
            stt=FakeSTT(), llm=SlowLLM(), cam=FakeCam(), broadcaster=broadcaster,
            ru_mode=False, tts=None, memory=None, state_machine=sm,
            turn_control=tc, filler=filler, barge_in_event=barge,
        )

    t = threading.Thread(target=run, daemon=True)
    t.start()
    deadline = time.time() + 2.0
    while time.time() < deadline and not (sm.state == PipelineState.THINKING and filler.active):
        time.sleep(0.01)
    assert sm.state == PipelineState.THINKING and filler.active, sm.state
    # Simulate VAD speech_start barge-in during THINKING.
    barge.set()
    tc.cancel()
    sm.transition(PipelineState.LISTENING_UTTERANCE, allowed_from={PipelineState.THINKING, PipelineState.SPEAKING})
    t.join(timeout=1.5)
    assert not t.is_alive(), "process_utterance wedged after barge-in during THINKING"
    assert not filler.active
    done = broadcaster.of_type("done")
    assert len(done) == 1 and done[0].get("interrupted") is True, done
    assert broadcaster.of_type("token") == [], broadcaster.messages

    # barge_in_event cleared at start of the next utterance: normal completion.
    barge.set()

    class FastLLM:
        system_prompt = "You are Golova."

        def generate_stream(self, question, system_prompt=None, images_b64=None):
            yield ("Fine answer", {})

    sm.transition(PipelineState.IDLE)
    broadcaster2 = FakeBroadcaster()
    tc2 = TurnControl(barge_in_event=barge)
    out = chat.process_utterance(
        np.zeros(1600, dtype=np.float32),
        stt=FakeSTT(), llm=FastLLM(), cam=FakeCam(), broadcaster=broadcaster2,
        ru_mode=False, tts=None, memory=None, state_machine=sm,
        turn_control=tc2, filler=filler, barge_in_event=barge,
    )
    assert out == "Fine answer", out
    assert not barge.is_set()
    done2 = broadcaster2.of_type("done")
    assert len(done2) == 1 and not done2[0].get("interrupted"), done2


def test_barge_in_during_speaking_mid_sentence():
    import run_web_vision_chat_audio as chat

    class FakeSTT:
        def transcribe(self, audio, sample_rate=16000, task=None):
            return {"text": "Tell me a story", "duration": 1.0}

    class FakeCam:
        def read_live(self):
            return None

    class MultiSentenceLLM:
        system_prompt = "You are Golova."

        def generate_stream(self, question, system_prompt=None, images_b64=None):
            for s in ("First sentence here. ", "Second sentence now. ", "Third sentence later. "):
                yield (s, {})
                time.sleep(0.01)

    tts = FakeTTS(block=True)
    broadcaster = FakeBroadcaster()
    sm = PipelineStateMachine()
    barge = threading.Event()
    tc = TurnControl(barge_in_event=barge)
    orig_tr = chat.tr_en2ru_safe
    chat.tr_en2ru_safe = lambda s: s
    result = {}

    def run():
        result["out"] = chat.process_utterance(
            np.zeros(1600, dtype=np.float32),
            stt=FakeSTT(), llm=MultiSentenceLLM(), cam=FakeCam(), broadcaster=broadcaster,
            ru_mode=True, tts=tts, memory=None, state_machine=sm,
            turn_control=tc, barge_in_event=barge,
        )

    try:
        t = threading.Thread(target=run, daemon=True)
        t.start()
        tts.wait_started()
        deadline = time.time() + 2.0
        while time.time() < deadline and sm.state != PipelineState.SPEAKING:
            time.sleep(0.01)
        assert sm.state == PipelineState.SPEAKING, sm.state
        # Barge-in mid-sentence (sentence 1 of 3 playing, others queued).
        barge.set()
        tc.cancel()
        sm.transition(PipelineState.LISTENING_UTTERANCE, allowed_from={PipelineState.THINKING, PipelineState.SPEAKING})
        tokens_at_cancel = len(broadcaster.of_type("token"))
        t.join(timeout=2.0)
        assert not t.is_alive(), "process_utterance wedged after barge-in during SPEAKING"
        done = broadcaster.of_type("done")
        assert len(done) == 1 and done[0].get("interrupted") is True, done
        assert done[0]["ru"] == "First sentence here.", done[0]
        assert done[0]["en"].startswith("First sentence here."), done[0]
        assert done[0]["en"] in "First sentence here. Second sentence now. Third sentence later.", done[0]
        assert tts.stop_calls >= 1
        assert tts.spoken == ["First sentence here."], tts.spoken
        tokens = [m["text"] for m in broadcaster.of_type("token")]
        assert len(tokens) == tokens_at_cancel, tokens
        # Barge-in left the turn machine LISTENING_UTTERANCE for the new speech
        # segment (presence stays blocked until that segment is processed or rejected).
        assert sm.state == PipelineState.LISTENING_UTTERANCE, sm.state
        assert sm.is_busy() and sm.pipeline_busy.is_set()
    finally:
        chat.tr_en2ru_safe = orig_tr


def main():
    tests = [
        test_state_machine_and_busy,
        test_streaming_cancel_discards_queue_and_stops_playback,
        test_barge_in_during_thinking_clears_flag_next_utterance,
        test_barge_in_during_speaking_mid_sentence,
    ]
    ok = True
    with tempfile.TemporaryDirectory(prefix="golova_audio_test_") as tmp:
        for fn in tests:
            t0 = time.perf_counter()
            try:
                fn()
                print(f"PASS {fn.__name__} ({time.perf_counter() - t0:.2f}s)", flush=True)
            except Exception as e:
                ok = False
                import traceback
                print(f"FAIL {fn.__name__}: {e}", flush=True)
                traceback.print_exc()
        for fn in (test_thinking_filler_cache_and_volume, test_thinking_filler_loops_paplay_on_tts_sink):
            t0 = time.perf_counter()
            try:
                with tempfile.TemporaryDirectory(prefix="golova_filler_test_", dir=tmp) as ttmp:
                    fn(ttmp)
                print(f"PASS {fn.__name__} ({time.perf_counter() - t0:.2f}s)", flush=True)
            except Exception as e:
                ok = False
                import traceback
                print(f"FAIL {fn.__name__}: {e}", flush=True)
                traceback.print_exc()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
