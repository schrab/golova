#!/usr/bin/env python3
"""Offline tests for the WS2812B SPI driver, renderer and StatusLed thread."""

import contextlib
import math
import os
import sys
import tempfile
import time
import types
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import app.leds as leds_mod
from app.leds import (
    LED_STATES,
    LedsUnavailable,
    SPI_SPEED_HZ,
    StatusLed,
    Ws2812Spi,
    _encode_byte,
    _scale_channel,
    encode_buffer,
    led_state_for_pipeline_state,
    render,
)
from app.pipeline import PipelineState, PipelineStateMachine


class FakeSpiDev:
    instances = []

    def __init__(self):
        self.opened = None
        self.writes = []
        self.closed = False
        self.max_speed_hz = None
        self.mode = None
        self.bits_per_word = None
        FakeSpiDev.instances.append(self)

    def open(self, bus, dev):
        self.opened = (bus, dev)

    def writebytes2(self, buf):
        self.writes.append(bytes(buf))

    def writebytes(self, buf):
        self.writes.append(bytes(buf))

    def close(self):
        self.closed = True


@contextlib.contextmanager
def fake_spidev():
    old = sys.modules.get("spidev")
    FakeSpiDev.instances.clear()
    mod = types.SimpleNamespace(SpiDev=FakeSpiDev)
    sys.modules["spidev"] = mod
    try:
        yield mod
    finally:
        if old is None:
            sys.modules.pop("spidev", None)
        else:
            sys.modules["spidev"] = old


class FakeLed:
    def __init__(self):
        self.states = []
        self.levels = []
        self.camera_pulses = []
        self.errors = []

    def set_state(self, state):
        self.states.append(state)

    def set_audio_level(self, level):
        self.levels.append(level)

    def pulse_camera(self, duration=0.25):
        self.camera_pulses.append(duration)

    def flash_error(self, duration=1.0):
        self.errors.append(duration)


def test_encode_zero_byte(_tmp=None):
    assert _encode_byte(0x00) == bytes([0b10010010, 0b01001001, 0b00100100])
    assert Ws2812Spi._encode_byte(0x00) == _encode_byte(0x00)


def test_encode_one_byte(_tmp=None):
    assert _encode_byte(0xFF) == bytes([0b11011011, 0b01101101, 0b10110110])


def test_encode_single_red_pixel_grb(_tmp=None):
    with fake_spidev():
        spi = Ws2812Spi(0, 0, 1, brightness=1.0, color_order="GRB", gamma=1.0)
        assert spi._spi.max_speed_hz == SPI_SPEED_HZ
        assert spi._spi.opened == (0, 0)
        spi.show([(255, 0, 0)])
        buf = FakeSpiDev.instances[-1].writes[-1]
        assert len(buf) == 1 * 9 + 20, len(buf)
        expected = _encode_byte(0) + _encode_byte(255) + _encode_byte(0)
        assert buf[:9] == expected, (buf[:9].hex(), expected.hex())
        spi.close()
        assert FakeSpiDev.instances[-1].closed is True


def test_frame_reset_pulse(_tmp=None):
    with fake_spidev():
        spi = Ws2812Spi(0, 0, 8, brightness=1.0, gamma=1.0)
        spi.show([(10, 20, 30)] * 8)
        buf = FakeSpiDev.instances[-1].writes[-1]
        assert len(buf) == 8 * 9 + 20, len(buf)
        reset = buf[8 * 9:]
        assert len(reset) >= 15 and all(b == 0 for b in reset)
        spi.close()


def test_brightness_and_gamma_clamp(_tmp=None):
    assert _scale_channel(255, 0.0, 2.2) == 0
    assert _scale_channel(255, -1.0, 2.2) == 0
    half = _scale_channel(255, 0.5, 1.0)
    assert half == 128, half
    assert _scale_channel(1000, 1.0, 1.0) == 255
    assert _scale_channel(-50, 1.0, 1.0) == 0
    assert _scale_channel(255, 2.0, 1.0) == 255  # brightness clamps to 1.0
    assert 0 <= _scale_channel(200, 0.25, 2.2) <= 255
    # Encoded frame for brightness=0 has zero color value in every WS2812 byte.
    with fake_spidev():
        spi = Ws2812Spi(0, 0, 2, brightness=0.0, gamma=1.0)
        spi.show([(255, 255, 255)] * 2)
        buf = FakeSpiDev.instances[-1].writes[-1]
        zero = _encode_byte(0)
        assert buf[:18] == zero * 6, buf[:18].hex()
        spi.close()


def test_render_each_state(_tmp=None):
    for state in LED_STATES:
        for t in (0.0, 0.13, 0.9, 2.8):
            frame = render(state, t, 0.5, 8)
            assert len(frame) == 8, (state, len(frame))
            for px in frame:
                assert isinstance(px, tuple) and len(px) == 3, (state, px)
                for ch in px:
                    assert isinstance(ch, int) and 0 <= ch <= 255, (state, px)
    assert render("UNKNOWN", 0.0, 0.5, 8) == [(0, 0, 0)] * 8
    assert render("OFF", 0.0, 1.0, 0) == []


def test_hearing_level_monotonic(_tmp=None):
    def avg(level):
        frame = render("HEARING", 0.0, level, 8)
        return sum(sum(px) for px in frame) / float(len(frame))
    assert avg(0.1) < avg(0.9)
    assert avg(0.0) == 0.0


def test_pulse_camera_transient(_tmp=None):
    with fake_spidev():
        led = StatusLed(0, 0, 8, brightness=0.25, fps=50)
        led.set_state("IDLE")
        assert led._select_state(time.monotonic()) == "IDLE"
        led.pulse_camera(0.05)
        assert led._select_state(time.monotonic()) == "CAMERA_READ"
        time.sleep(0.08)
        assert led._select_state(time.monotonic()) == "IDLE"
        led.stop()


def test_flash_error_transient(_tmp=None):
    with fake_spidev():
        led = StatusLed(0, 0, 8, brightness=0.25, fps=50)
        led.set_state("THINKING")
        led.flash_error(0.05)
        assert led._select_state(time.monotonic()) == "ERROR"
        time.sleep(0.08)
        assert led._select_state(time.monotonic()) == "THINKING"
        led.stop()


def test_leds_unavailable_when_spidev_missing(_tmp=None):
    old = sys.modules.get("spidev")
    sys.modules["spidev"] = None
    try:
        for fn in (lambda: Ws2812Spi(0, 0, 8), lambda: StatusLed(0, 0, 8)):
            try:
                fn()
                raise AssertionError("expected LedsUnavailable")
            except LedsUnavailable as exc:
                assert "spidev" in str(exc).lower() or "SPI" in str(exc)
    finally:
        if old is None:
            sys.modules.pop("spidev", None)
        else:
            sys.modules["spidev"] = old


def test_state_machine_hook(_tmp=None):
    fake = FakeLed()
    sm = PipelineStateMachine(
        on_change=lambda old, new: fake.set_state(led_state_for_pipeline_state(new))
    )
    assert sm.transition(PipelineState.LISTENING_UTTERANCE)
    assert sm.transition(PipelineState.STT)
    assert sm.transition(PipelineState.THINKING)
    assert sm.transition(PipelineState.SPEAKING)
    assert sm.transition(PipelineState.IDLE)
    assert fake.states == ["HEARING", "TRANSCRIBING", "THINKING", "SPEAKING", "IDLE"], fake.states
    # Barge-in: THINKING -> LISTENING_UTTERANCE must fire HEARING immediately.
    fake.states.clear()
    assert sm.transition(PipelineState.LISTENING_UTTERANCE)
    assert sm.transition(PipelineState.STT)
    assert sm.transition(PipelineState.THINKING)
    assert sm.transition(PipelineState.LISTENING_UTTERANCE, allowed_from={PipelineState.THINKING})
    assert fake.states == ["HEARING", "TRANSCRIBING", "THINKING", "HEARING"], fake.states


def test_audio_level_clamped(_tmp=None):
    with fake_spidev():
        led = StatusLed(0, 0, 8)
        led.set_audio_level(1.5)
        assert led._audio_level == 1.0
        led.set_audio_level(-0.5)
        assert led._audio_level == 0.0
        led.set_audio_level(float("nan"))
        assert led._audio_level == 0.0
        led.set_audio_level(0.5)
        assert led._audio_level == 0.5
        led._level_smoothed = 0.0
        led._audio_level = 1.0
        led._render_now(time.monotonic())
        assert abs(led._level_smoothed - 0.3) < 1e-6, led._level_smoothed
        led.stop()


def test_camera_pulse_wiring_presence_trigger(tmp):
    # Verify PresenceLoop._trigger pulses camera before the greeting VLM call.
    sys.path.insert(0, str(REPO / "scripts"))
    import test_presence as tp

    clock = tp.FakeClock(1000.0)
    env = tp.make_loop(tmp, "leds_presence.db", clock=clock)
    loop = env["loop"]
    fake = FakeLed()
    loop.leds = fake
    try:
        tp.trigger_greeting(env, clock)
        assert fake.camera_pulses, "presence greeting did not call pulse_camera"
        assert fake.states == ["THINKING", "SPEAKING", "IDLE"], fake.states
    finally:
        env["mem"].close()


def test_idle_warm_independent_breathing(_tmp=None):
    frame = render("IDLE", 0.37, 0.5, 8)
    assert len(frame) == 8
    for r, g, b in frame:
        assert g == 0 and b == 0 and r > 0, (r, g, b)  # dim red idle
    assert len(set(frame)) > 1, frame  # pixels breathe independently (not in sync)
    frame2 = render("IDLE", 1.23, 0.5, 8)
    assert len(set(frame2)) > 1 and frame2 != frame


def test_camera_read_strobe_white(_tmp=None):
    white = [(255, 255, 255)] * 8
    black = [(0, 0, 0)] * 8
    assert render("CAMERA_READ", 0.0, 0.5, 8) == white
    assert render("CAMERA_READ", 0.075, 0.5, 8) == black
    assert render("CAMERA_READ", 0.12, 0.5, 8) == white
    assert render("CAMERA_READ", 0.175, 0.5, 8) == black


def test_boot_fill_loops_until_ready(_tmp=None):
    green = (0, 255, 0)
    black = (0, 0, 0)
    f0 = render("BOOT", 0.0, 0.0, 8)
    assert f0[0] == green and f0[1:] == [black] * 7, f0
    f1 = render("BOOT", 1.0, 0.0, 8)
    assert f1[:2] == [green, green] and f1[2:] == [black] * 6, f1
    f79 = render("BOOT", 7.9, 0.0, 8)
    assert f79 == [green] * 8, f79
    f80 = render("BOOT", 8.0, 0.0, 8)
    assert f80[0] == green and f80[1:] == [black] * 7, f80  # fill cycle loops, never pauses to IDLE
    with fake_spidev():
        led = StatusLed(0, 0, 8)
        led.set_state("BOOT")
        led._state_started = time.monotonic() - 8.01
        led._render_now(time.monotonic())
        assert led.state == "BOOT"
        led.ready()
        assert led.state == "IDLE"
        led.stop()


def test_shutdown_fade(_tmp=None):
    full = render("SHUTDOWN", 0.0, 0.0, 8)
    assert full == [(255, 200, 120)] * 8, full
    mid = render("SHUTDOWN", 1.0, 0.0, 8)
    assert 0 < mid[0][0] < 255 and len(set(mid)) == 1, mid
    assert render("SHUTDOWN", 2.0, 0.0, 8) == [(0, 0, 0)] * 8
    assert render("SHUTDOWN", 3.0, 0.0, 8) == [(0, 0, 0)] * 8
    with fake_spidev():
        led = StatusLed(0, 0, 8)
        led.show_shutdown_and_stop(0.05)
        assert led.state == "OFF"
        assert FakeSpiDev.instances[-1].closed is True


def test_boot_ready_transitions_to_idle(_tmp=None):
    with fake_spidev():
        led = StatusLed(0, 0, 8)
        led.set_state("BOOT")
        f_boot = led._render_now(time.monotonic())
        assert led.state == "BOOT"
        assert f_boot[0] == (0, 255, 0)
        led.ready()
        assert led.state == "IDLE"
        f_idle = led._render_now(time.monotonic())
        assert led.state == "IDLE"
        assert f_idle != f_boot
        for r, g, b in f_idle:
            assert r >= g >= b, (r, g, b)
        led.stop()


def main():
    tests = [
        ("encode_zero_byte", test_encode_zero_byte),
        ("encode_one_byte", test_encode_one_byte),
        ("encode_single_red_pixel_grb", test_encode_single_red_pixel_grb),
        ("frame_reset_pulse", test_frame_reset_pulse),
        ("brightness_and_gamma_clamp", test_brightness_and_gamma_clamp),
        ("render_each_state", test_render_each_state),
        ("hearing_level_monotonic", test_hearing_level_monotonic),
        ("pulse_camera_transient", test_pulse_camera_transient),
        ("flash_error_transient", test_flash_error_transient),
        ("leds_unavailable_when_spidev_missing", test_leds_unavailable_when_spidev_missing),
        ("state_machine_hook", test_state_machine_hook),
        ("audio_level_clamped", test_audio_level_clamped),
        ("camera_pulse_wiring_presence_trigger", test_camera_pulse_wiring_presence_trigger),
        ("idle_warm_independent_breathing", test_idle_warm_independent_breathing),
        ("camera_read_strobe_white", test_camera_read_strobe_white),
        ("boot_fill_loops_until_ready", test_boot_fill_loops_until_ready),
        ("shutdown_fade", test_shutdown_fade),
        ("boot_ready_transitions_to_idle", test_boot_ready_transitions_to_idle),
    ]
    ok = True
    with tempfile.TemporaryDirectory(prefix="golova_leds_test_") as tmp:
        for name, fn in tests:
            t0 = time.perf_counter()
            try:
                tdir = os.path.join(tmp, name)
                os.makedirs(tdir, exist_ok=True)
                fn(tdir)
                print(f"PASS {name} ({time.perf_counter() - t0:.2f}s)", flush=True)
            except Exception as e:
                ok = False
                import traceback
                print(f"FAIL {name}: {e}", flush=True)
                traceback.print_exc()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
