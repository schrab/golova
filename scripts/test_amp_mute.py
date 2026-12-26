#!/usr/bin/env python3
"""Offline tests for MAX98357A SD GPIO mute (libgpiod 1.x mocked) and startup order."""

import os
import sys
import tempfile
import time
import types
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from app.amp_mute import AmpMute, AmpMuteUnavailable


class FakeLine:
    def __init__(self, chip, offset):
        self.chip = chip
        self.offset = offset
        self.requested = None
        self.values = []
        self.value = None
        self.released = False

    def request(self, consumer, type_, default_val=None, default_vals=None):
        initial = default_val if default_val is not None else (default_vals[0] if default_vals else None)
        self.requested = (consumer, type_, initial)
        self.value = initial

    def set_value(self, value):
        self.value = int(value)
        self.values.append(self.value)

    def release(self):
        self.released = True


class FakeChip:
    OPEN_BY_NAME = 1
    OPEN_BY_PATH = 2
    instances = []

    def __init__(self, name, how=None):
        if "bad" in str(name) or "nope" in str(name):
            raise RuntimeError(f"cannot open chip {name}")
        self.name = name
        self.how = how
        self.lines = {}
        self.closed = False
        FakeChip.instances.append(self)

    def get_line(self, offset):
        if int(offset) < 0 or int(offset) > 163:
            raise IndexError(f"invalid line offset {offset}")
        line = FakeLine(self, int(offset))
        self.lines[int(offset)] = line
        return line

    def close(self):
        self.closed = True


def _fake_gpiod():
    return types.SimpleNamespace(Chip=FakeChip, LINE_REQ_DIR_OUT=3)


class Env:
    def __init__(self, mod):
        self.mod = mod
        self.old = None

    def __enter__(self):
        FakeChip.instances.clear()
        self.old = sys.modules.get("gpiod")
        sys.modules["gpiod"] = self.mod
        return self

    def __exit__(self, *exc):
        if self.old is None:
            sys.modules.pop("gpiod", None)
        else:
            sys.modules["gpiod"] = self.old


def test_constructor_drives_muted(_tmp=None):
    with Env(_fake_gpiod()):
        amp = AmpMute(chip="gpiochip0", line=126, active_high=True)
        chip = FakeChip.instances[-1]
        line = chip.lines[126]
        assert line.requested and line.requested[1] == 3, line.requested
        assert line.value == 0 and line.values == [0], line.values
        assert amp.is_active is False
        amp.close()
        assert line.released and chip.closed


def test_mute_and_unmute(_tmp=None):
    with Env(_fake_gpiod()):
        amp = AmpMute("gpiochip0", 126, active_high=True)
        line = FakeChip.instances[-1].lines[126]
        line.values.clear()
        amp.unmute()
        assert line.values == [1] and line.value == 1
        amp.mute()
        assert line.values == [1, 0] and line.value == 0
        amp.close()


def test_active_high_inverted(_tmp=None):
    with Env(_fake_gpiod()):
        amp = AmpMute("gpiochip0", 126, active_high=False)
        line = FakeChip.instances[-1].lines[126]
        assert line.values == [1], line.values  # muted = HIGH when inverted
        line.values.clear()
        amp.unmute()
        amp.mute()
        assert line.values == [0, 1], line.values
        amp.close()


def test_idempotent(_tmp=None):
    with Env(_fake_gpiod()):
        amp = AmpMute("gpiochip0", 126)
        line = FakeChip.instances[-1].lines[126]
        line.values.clear()
        amp.mute()
        amp.mute()
        assert line.values == []
        amp.unmute()
        amp.unmute()
        assert line.values == [1]
        amp.mute()
        amp.mute()
        assert line.values == [1, 0]
        amp.close()


def test_unavailable_raises(_tmp=None):
    # unset/invalid line
    for bad in (-1, None, "not-an-int"):
        try:
            AmpMute("gpiochip0", bad)
            raise AssertionError(f"expected AmpMuteUnavailable for line {bad!r}")
        except AmpMuteUnavailable as exc:
            assert "AMP_SD_LINE" in str(exc) or "invalid" in str(exc).lower(), str(exc)
    # missing chip
    with Env(_fake_gpiod()):
        try:
            AmpMute("badchip", 126)
            raise AssertionError("expected AmpMuteUnavailable")
        except AmpMuteUnavailable as exc:
            assert "cannot open" in str(exc) and "badchip" in str(exc), str(exc)
    # missing gpiod module
    old = sys.modules.get("gpiod")
    sys.modules["gpiod"] = None
    try:
        try:
            AmpMute("gpiochip0", 126)
            raise AssertionError("expected AmpMuteUnavailable")
        except AmpMuteUnavailable as exc:
            assert "gpiod" in str(exc).lower(), str(exc)
    finally:
        if old is None:
            sys.modules.pop("gpiod", None)
        else:
            sys.modules["gpiod"] = old


class FakeAmp:
    def __init__(self, events):
        self.events = events
        self.state = "muted"
        self.closed = False

    def mute(self):
        self.state = "muted"
        self.events.append("mute")

    def unmute(self):
        self.state = "unmuted"
        self.events.append("unmute")

    def close(self):
        self.closed = True
        self.events.append("close")


class FakeLeds:
    def __init__(self, events):
        self.events = events

    def ready(self):
        self.events.append("leds_ready")


def test_startup_sequence(_tmp=None):
    import run_web_vision_chat_audio as chat
    events = []
    amp = FakeAmp(events)
    leds = FakeLeds(events)
    # FakeAmp starts muted (constructor equivalent); complete_startup_audio must
    # unmute first, then settle, play boot WAV, then mark LEDs ready.
    order = chat.complete_startup_audio(
        amp, leds,
        play_wav_fn=lambda: events.append("boot_wav"),
        sleep_fn=lambda s: events.append(f"sleep:{s:.2f}"),
    )
    assert events == ["unmute", "sleep:0.20", "boot_wav", "leds_ready"], events
    assert order == ["unmute", "boot_wav", "leds_ready"], order
    assert amp.state == "unmuted"


def test_shutdown_mutes(_tmp=None):
    import run_web_vision_chat_audio as chat
    events = []
    amp = FakeAmp(events)
    chat.mute_amp(amp)
    assert amp.state == "muted" and "mute" in events
    # Verify main's finally mutes the amp before TTS unload and LED shutdown fade.
    import inspect
    src = inspect.getsource(chat.main)
    fin = src[src.rindex("    finally:"):]
    idx_mute = fin.index("mute_amp(amp_mute)")
    idx_tts = fin.index("tts.unload()")
    idx_leds = fin.index("leds.show_shutdown_and_stop()")
    assert idx_mute < idx_tts < idx_leds, (idx_mute, idx_tts, idx_leds)


def test_boot_wav_after_unmute(_tmp=None):
    import run_web_vision_chat_audio as chat
    events = []
    amp = FakeAmp(events)
    chat.complete_startup_audio(
        amp, None,
        play_wav_fn=lambda: events.append("boot_wav"),
        sleep_fn=lambda s: events.append("sleep"),
    )
    assert events == ["unmute", "sleep", "boot_wav"], events
    # play_boot_wav builds the paplay command with device/volume and handles 0 disable.
    old_enable = os.environ.get("ENABLE_BOOT_SOUND")
    old_file = os.environ.get("BOOT_SOUND_FILE")
    old_sink = os.environ.get("TTS_SINK")
    old_vol = os.environ.get("BOOT_SOUND_VOLUME")
    try:
        os.environ["ENABLE_BOOT_SOUND"] = "1"
        os.environ["BOOT_SOUND_FILE"] = str(REPO / "assets" / "boot_golova.wav")
        os.environ["TTS_SINK"] = "echo-cancel-sink"
        os.environ["BOOT_SOUND_VOLUME"] = "32768"
        calls = []
        class R:
            returncode = 0
        res = chat.play_boot_wav(run=lambda cmd, **kw: (calls.append(cmd), R())[1])
        assert res is True
        assert calls and calls[0][0] == "paplay"
        assert "--device=echo-cancel-sink" in calls[0]
        assert "--volume=32768" in calls[0]
        assert calls[0][-1].endswith("boot_golova.wav")
        os.environ["ENABLE_BOOT_SOUND"] = "0"
        calls.clear()
        assert chat.play_boot_wav(run=lambda cmd, **kw: calls.append(cmd)) is False
        assert calls == []
    finally:
        for key, val in (("ENABLE_BOOT_SOUND", old_enable), ("BOOT_SOUND_FILE", old_file),
                         ("TTS_SINK", old_sink), ("BOOT_SOUND_VOLUME", old_vol)):
            if val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = val


def main():
    tests = [
        ("constructor_drives_muted", test_constructor_drives_muted),
        ("mute_and_unmute", test_mute_and_unmute),
        ("active_high_inverted", test_active_high_inverted),
        ("idempotent", test_idempotent),
        ("unavailable_raises", test_unavailable_raises),
        ("startup_sequence", test_startup_sequence),
        ("shutdown_mutes", test_shutdown_mutes),
        ("boot_wav_after_unmute", test_boot_wav_after_unmute),
    ]
    ok = True
    with tempfile.TemporaryDirectory(prefix="golova_amp_test_") as tmp:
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
