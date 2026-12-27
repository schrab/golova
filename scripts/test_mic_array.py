#!/usr/bin/env python3
"""Offline tests for second-INMP441 stereo capture / software downmix / stereo AEC args."""

import contextlib
import os
import subprocess
import sys
import time
import types
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from app.mic_array import (  # noqa: E402
    ChannelSelector,
    DelaySumState,
    stereo_to_mono,
)
import app.pipeline as pipeline_mod  # noqa: E402
from app.pipeline import MicRecorder, PulseAudioAEC, SAMPLE_RATE  # noqa: E402


@contextlib.contextmanager
def env_vars(**updates):
    old = {}
    for k, v in updates.items():
        old[k] = os.environ.get(k)
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = str(v)
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def stereo_bytes(left, right):
    arr = np.column_stack([
        np.asarray(left, dtype=np.int16),
        np.asarray(right, dtype=np.int16),
    ])
    return arr.astype(np.int16).tobytes()


def mono_values(raw):
    return np.frombuffer(raw, dtype=np.int16)


class FakeConsole:
    def print(self, *args, **kwargs):
        pass


class FakeStdout:
    def __init__(self, chunks):
        self.chunks = list(chunks)

    def read(self, n):
        if not self.chunks:
            return b""
        return self.chunks.pop(0)


class FakeStderr:
    def __init__(self, data=b""):
        self.data = data

    def read(self):
        return self.data


class FakeProc:
    def __init__(self, chunks):
        self.stdout = FakeStdout(chunks)
        self.stderr = FakeStderr()

    def poll(self):
        return None if self.stdout.chunks else 0


def test_avg_left_only():
    left = np.array([1000, -1001, 3, -3, 32767, -32768], dtype=np.int16)
    right = np.zeros_like(left)
    out = mono_values(stereo_to_mono(stereo_bytes(left, right), "avg"))
    expected = np.right_shift(left.astype(np.int32), 1).astype(np.int16)
    assert np.array_equal(out, expected), (out, expected)


def test_avg_right_only():
    left = np.zeros(8, dtype=np.int16)
    right = np.array([1000, -1001, 7, -7, 32767, -32768, 0, 1], dtype=np.int16)
    out = mono_values(stereo_to_mono(stereo_bytes(left, right), "avg"))
    expected = np.right_shift(right.astype(np.int32), 1).astype(np.int16)
    assert np.array_equal(out, expected), (out, expected)


def test_avg_both_equal():
    n = 64
    left = np.full(n, 1000, dtype=np.int16)
    right = np.full(n, 1000, dtype=np.int16)
    out = mono_values(stereo_to_mono(stereo_bytes(left, right), "avg"))
    assert np.all(out == 1000), out[:8]


def test_avg_clips():
    n = 16
    hi = np.full(n, 32767, dtype=np.int16)
    lo = np.full(n, -32768, dtype=np.int16)
    out_hi = mono_values(stereo_to_mono(stereo_bytes(hi, hi), "avg"))
    out_lo = mono_values(stereo_to_mono(stereo_bytes(lo, lo), "avg"))
    assert np.all(out_hi == 32767), out_hi[:4]
    assert np.all(out_lo == -32768), out_lo[:4]


def test_left_right_modes():
    left = np.array([1, -2, 300, -4000, 32767, -32768], dtype=np.int16)
    right = np.array([-10, 20, -3000, 4000, -123, 456], dtype=np.int16)
    raw = stereo_bytes(left, right)
    out_l = mono_values(stereo_to_mono(raw, "left"))
    out_r = mono_values(stereo_to_mono(raw, "right"))
    assert np.array_equal(out_l, left), out_l
    assert np.array_equal(out_r, right), out_r


def test_loud_picks_louder():
    rng = np.random.default_rng(1234)
    n = 512
    noise_left = np.clip(rng.normal(0, 30, n), -32768, 32767).astype(np.int16)
    clean_right = (np.sin(np.linspace(0, 20, n)) * 12000).astype(np.int16)
    raw = stereo_bytes(noise_left, clean_right)
    sel = ChannelSelector(alpha=1.0)
    out = mono_values(stereo_to_mono(raw, "loud", selector_state=sel))
    assert sel.choice == 1, sel.choice
    assert np.array_equal(out, clean_right), (out[:5], clean_right[:5])
    # A small residual difference must keep the current right selection.
    left2 = np.full(64, 1000, dtype=np.int16)
    right2 = np.full(64, 1120, dtype=np.int16)
    out2 = mono_values(stereo_to_mono(stereo_bytes(left2, right2), "loud", selector_state=sel))
    assert sel.choice == 1 and np.array_equal(out2, right2)


def test_delay_sum_zero_equals_avg():
    rng = np.random.default_rng(7)
    stereo = rng.integers(-30000, 30000, size=(128, 2), dtype=np.int16)
    raw = stereo.tobytes()
    avg = stereo_to_mono(raw, "avg")
    dsum = stereo_to_mono(raw, "delay_sum", delay_samples=0)
    assert dsum == avg
    dsum_state = stereo_to_mono(
        raw, "delay_sum", delay_samples=0, selector_state=DelaySumState(0)
    )
    assert dsum_state == avg


def test_delay_sum_delays():
    n = 16
    left = np.zeros(n, dtype=np.int16)
    right = np.zeros(n, dtype=np.int16)
    right[0] = 1000
    right[10] = 2000
    raw = stereo_bytes(left, right)
    out = mono_values(stereo_to_mono(raw, "delay_sum", delay_samples=4))
    assert out[0] == 0 and out[4] == 500 and out[14] == 1000, out
    assert out[5] == 0 and out[11] == 0

    # Stateful ring buffer: an impulse at the last sample of chunk 1 arrives
    # at sample 3 of chunk 2 (delay 4).
    st = DelaySumState(4)
    r1 = np.zeros(8, dtype=np.int16)
    r1[-1] = 1000
    out1 = mono_values(stereo_to_mono(stereo_bytes(np.zeros(8, np.int16), r1),
                                      "delay_sum", delay_samples=4, selector_state=st))
    assert np.all(out1 == 0), out1
    out2 = mono_values(stereo_to_mono(stereo_bytes(np.zeros(8, np.int16), np.zeros(8, np.int16)),
                                      "delay_sum", delay_samples=4, selector_state=st))
    assert out2[3] == 500 and out2[2] == 0 and out2[4] == 0, out2


def test_micrecorder_chunk_bytes_stereo():
    with env_vars(MIC_CHANNELS="2", MIC_DOWNMIX="avg", MIC_DELAY_SAMPLES="0"):
        rec = MicRecorder(FakeConsole(), chunk_ms=32, gain=1.0)
        assert rec.capture_channels == 2
        assert rec.chunk_bytes == rec.chunk_samples * 4 == 512 * 4
        rec.pa_source = "fake_source"
        cmd = rec._record_command()
        assert cmd[0] == "parecord" and "--channels=2" in cmd, cmd
        assert f"--rate={SAMPLE_RATE}" in cmd

        left = np.full(512, 1000, dtype=np.int16)
        right = np.full(512, 2000, dtype=np.int16)
        raw = stereo_bytes(left, right)
        proc = FakeProc([raw])
        rec.alive = True
        rec._proc = proc
        rec._reader(proc)
        out = rec.audio_q.get_nowait()
        assert len(out) == rec.chunk_samples * 2 == 1024, len(out)
        vals = mono_values(out)
        assert vals.size == 512 and np.all(vals == 1500), vals[:5]


def test_micrecorder_legacy_mono():
    with env_vars(MIC_CHANNELS="1", MIC_DOWNMIX="avg", MIC_DELAY_SAMPLES="0"):
        rec = MicRecorder(FakeConsole(), chunk_ms=32, gain=1.0)
        assert rec.capture_channels == 1
        assert rec.chunk_bytes == rec.chunk_samples * 2 == 512 * 2
        rec.pa_source = "fake_source"
        cmd = rec._record_command()
        assert cmd[0] == "parecord" and "--channels=1" in cmd, cmd

        mono = np.arange(512, dtype=np.int16).tobytes()
        proc = FakeProc([mono])
        rec.alive = True
        rec._proc = proc
        rec._reader(proc)
        out = rec.audio_q.get_nowait()
        assert out == mono and len(out) == rec.chunk_samples * 2


def test_aec_channels_env():
    calls = []
    real_run = pipeline_mod.subprocess.run

    def fake_run(args, *a, **kw):
        calls.append(list(args))
        if "load-module" in args:
            return types.SimpleNamespace(returncode=0, stdout="77", stderr="")
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    pipeline_mod.subprocess.run = fake_run
    try:
        with env_vars(AEC_CHANNELS="2"):
            aec2 = PulseAudioAEC("alsa_input.platform-sound.analog-stereo")
            assert aec2.start("alsa_output.platform-sound.analog-stereo") is True
            load2 = [c for c in calls if "module-echo-cancel" in c and "load-module" in c][-1]
            assert "channels=2" in load2, load2
            assert aec2.channels == 2
        calls.clear()
        with env_vars(AEC_CHANNELS="1"):
            aec1 = PulseAudioAEC("alsa_input.platform-sound.analog-stereo")
            assert aec1.start("alsa_output.platform-sound.analog-stereo") is True
            load1 = [c for c in calls if "module-echo-cancel" in c and "load-module" in c][-1]
            assert "channels=1" in load1, load1
            assert aec1.channels == 1
    finally:
        pipeline_mod.subprocess.run = real_run


def test_selector_hysteresis():
    sel = ChannelSelector(hysteresis_db=3.0, alpha=1.0)
    left = np.full(512, 1000, dtype=np.int16)
    right = np.full(512, 1000, dtype=np.int16)
    assert sel.pick(np.column_stack([left, right])) == 0

    # Right ~1 dB louder: below 3 dB hysteresis, must not switch.
    slight_right = np.column_stack([left, np.full(512, 1120, dtype=np.int16)])
    for _ in range(10):
        assert sel.pick(slight_right) == 0
    # Right clearly louder (~6 dB): switch to right.
    loud_right = np.column_stack([left, np.full(512, 2000, dtype=np.int16)])
    assert sel.pick(loud_right) == 1
    # Left ~1 dB louder: must not switch back.
    slight_left = np.column_stack([np.full(512, 1120, dtype=np.int16), np.full(512, 1000, dtype=np.int16)])
    for _ in range(10):
        assert sel.pick(slight_left) == 1
    # Left clearly louder: switch back.
    loud_left = np.column_stack([np.full(512, 2000, dtype=np.int16), np.full(512, 1000, dtype=np.int16)])
    assert sel.pick(loud_left) == 0


def test_alsa_downmix_modes():
    with env_vars(MIC_CHANNELS="2", MIC_DOWNMIX="right", MIC_DELAY_SAMPLES="0"):
        rec = MicRecorder(FakeConsole(), chunk_ms=32, gain=1.0)
        x = np.zeros((64, 2), dtype=np.float32)
        x[:, 0] = 0.1
        x[:, 1] = 0.5
        mono = rec._alsa_downmix_48k(x)
        assert np.allclose(mono, 0.5, atol=2e-5), mono[:4]
    with env_vars(MIC_CHANNELS="1", MIC_DOWNMIX="avg", MIC_DELAY_SAMPLES="0"):
        rec = MicRecorder(FakeConsole(), chunk_ms=32, gain=1.0)
        x = np.zeros((64, 2), dtype=np.float32)
        x[:, 0] = 0.1
        x[:, 1] = 0.5
        mono = rec._alsa_downmix_48k(x)
        assert np.allclose(mono, 0.3, atol=1e-6), mono[:4]


def main():
    tests = [
        test_avg_left_only,
        test_avg_right_only,
        test_avg_both_equal,
        test_avg_clips,
        test_left_right_modes,
        test_loud_picks_louder,
        test_delay_sum_zero_equals_avg,
        test_delay_sum_delays,
        test_micrecorder_chunk_bytes_stereo,
        test_micrecorder_legacy_mono,
        test_aec_channels_env,
        test_selector_hysteresis,
        test_alsa_downmix_modes,
    ]
    ok = True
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
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
