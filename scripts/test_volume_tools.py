#!/usr/bin/env python3
"""Tests for get/set_tts_volume tools with a mocked pactl subprocess."""
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import app.tools as tools  # noqa: E402

STATE = {"pct": 90, "sink": "alsa_output.platform-sound.analog-stereo", "calls": []}


class _R:
    def __init__(self, rc=0, out="", err=""):
        self.returncode = rc; self.stdout = out; self.stderr = err


def fake_run(cmd, **kw):
    STATE["calls"].append(list(cmd))
    if cmd[:2] == ["pactl", "get-default-sink"]:
        return _R(out=STATE["sink"] + chr(10))
    if cmd[:2] == ["pactl", "list"]:
        return _R(out="48\t" + STATE["sink"] + "\tPipeWire\ts16le 2ch 48000Hz\tRUNNING" + chr(10))
    if cmd[1] == "get-sink-volume":
        v = int(STATE["pct"] * 655.36)
        return _R(out=f"Volume: front-left: {v} / {STATE['pct']}% / -1.0 dB, front-right: {v} / {STATE['pct']}% / -1.0 dB" + chr(10) + "        balance 0.00" + chr(10))
    if cmd[1] == "set-sink-volume":
        STATE["pct"] = int(str(cmd[3]).rstrip("%"))
        return _R()
    return _R(rc=1, err="unknown cmd")


def main():
    with patch.object(tools.subprocess, "run", fake_run):
        out = tools.get_tts_volume()
        assert out == "громкость 90", out
        out = tools.set_tts_volume(100)
        assert out == "громкость 100" and STATE["pct"] == 100, (out, STATE)
        assert ["pactl", "set-sink-volume", STATE["sink"], "100%"] in STATE["calls"], STATE["calls"]
        out = tools.set_tts_volume(150)
        assert STATE["pct"] == 100, STATE  # clamped to 100 == full output
        assert tools.set_tts_volume("abc").startswith("tool error"), tools.set_tts_volume("abc")
        assert tools.set_tts_volume(True).startswith("tool error")
        assert tools.parse_volume_request("установи громкость на 100 процентов") == 100
        assert tools.parse_volume_request("сделай максимальную громкость") == 100
        STATE["pct"] = 80
        assert tools.parse_volume_request("сделай громче") == 90
        assert tools.parse_volume_request("сделай тише") == 70
        STATE["pct"] = 90
        via_exec = tools.execute_tool("get_tts_volume", {})
        assert via_exec == "громкость 90", via_exec
        via_exec = tools.execute_tool("set_tts_volume", {"volume": 50})
        assert via_exec == "громкость 50" and STATE["pct"] == 50, (via_exec, STATE)
    assert tools.infer_forced_tool("какая сейчас громкость") == "get_tts_volume"
    assert tools.infer_forced_tool("сделай громче") == "set_tts_volume"
    print("ALL_VOLUME_TOOL_TESTS_OK")


if __name__ == "__main__":
    main()
