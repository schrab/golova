#!/usr/bin/env python3
"""Offline tests for STT device/compute env resolution (no models loaded)."""
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from app.stt import resolve_stt_config, STT


def check(env, explicit, expected):
    old = {k: os.environ.get(k) for k in ("STT_DEVICE", "STT_COMPUTE", "STT_COMPUTE_TYPE")}
    try:
        for k in old:
            os.environ.pop(k, None)
        os.environ.update(env)
        got = resolve_stt_config(*explicit)
        assert got == expected, f"env={env} explicit={explicit}: got {got}, expected {expected}"
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def main():
    check({}, (), ("cpu", "int8"))
    check({"STT_DEVICE": "cuda"}, (), ("cuda", "float16"))
    check({"STT_DEVICE": "cuda", "STT_COMPUTE": "auto"}, (), ("cuda", "float16"))
    check({"STT_DEVICE": "cuda", "STT_COMPUTE": "int8_float16"}, (), ("cuda", "int8_float16"))
    check({"STT_DEVICE": "cpu", "STT_COMPUTE": "auto"}, (), ("cpu", "int8"))
    check({"STT_COMPUTE_TYPE": "int8"}, (), ("cpu", "int8"))
    check({"STT_COMPUTE": "auto", "STT_COMPUTE_TYPE": "int8"}, (), ("cpu", "int8"))
    check({"STT_DEVICE": "bogus"}, (), ("cpu", "int8"))
    check({}, ("cuda", "float16"), ("cuda", "float16"))
    check({}, ("cpu", "int8"), ("cpu", "int8"))
    # constructor defaults read env without loading a model
    os.environ["STT_DEVICE"] = "cuda"
    try:
        s = STT(model="small")
        assert (s.device, s.compute_type) == ("cuda", "float16")
        assert s.get_info()["compute_type"] == "float16"
    finally:
        os.environ.pop("STT_DEVICE", None)
    s2 = STT(model="small")
    assert (s2.device, s2.compute_type) == ("cpu", "int8")
    print("PASS stt_config_resolution")


if __name__ == "__main__":
    main()
