#!/usr/bin/env python3
"""Tests for the tinyasr Russian STT backend and STT_BACKEND selection."""

import contextlib
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from app.stt import STT  # noqa: E402
from app.tinyasr import (  # noqa: E402
    DEFAULT_LIB,
    DEFAULT_MODEL_DIR,
    DEFAULT_MODEL_FILE,
    DEFAULT_VAD_FILE,
    TinyASR,
    TinyASRUnavailable,
    _read_wav,
    _resample_linear,
)


@contextlib.contextmanager
def env_vars(**updates):
    old = {k: os.environ.get(k) for k in updates}
    try:
        for k, v in updates.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = str(v)
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_backend_resolution():
    with env_vars(STT_BACKEND=None):
        assert STT.resolve_backend("ru") == "tinyasr"
        assert STT.resolve_backend("ru-RU") == "tinyasr"
        assert STT.resolve_backend("en") == "faster-whisper"
        st_ru = STT(model="small", language="ru")
        assert st_ru.backend == "tinyasr"
        st_en = STT(model="base.en", language="en")
        assert st_en.backend == "faster-whisper"
    with env_vars(STT_BACKEND="faster-whisper"):
        assert STT.resolve_backend("ru") == "faster-whisper"
        assert STT(model="small", language="ru").backend == "faster-whisper"
    with env_vars(STT_BACKEND="auto"):
        assert STT.resolve_backend("ru") == "tinyasr"
        assert STT.resolve_backend("en") == "faster-whisper"
    with env_vars(STT_BACKEND="tinyasr"):
        assert STT.resolve_backend("en") == "tinyasr"
    with env_vars(STT_BACKEND="bogus"):
        assert STT.resolve_backend("ru") == "faster-whisper"


def test_tinyasr_missing_library():
    try:
        TinyASR(lib_path="/nonexistent/libtinyasr.so", language="ru")
        raise AssertionError("expected TinyASRUnavailable")
    except TinyASRUnavailable:
        pass


def test_tinyasr_boot_wav():
    lib = os.getenv("TINYASR_LIB", DEFAULT_LIB)
    model_dir = os.path.expanduser(os.getenv("TINYASR_MODEL_DIR", DEFAULT_MODEL_DIR))
    asr = os.path.join(model_dir, os.getenv("TINYASR_MODEL_FILE", DEFAULT_MODEL_FILE))
    vad = os.path.join(model_dir, os.getenv("TINYASR_VAD_FILE", DEFAULT_VAD_FILE))
    if not (os.path.isfile(lib) and os.path.isfile(asr) and os.path.isfile(vad)):
        print(f"SKIP tinyasr live model (lib={lib} model_dir={model_dir})")
        return
    boot = REPO / "assets" / "boot_golova.wav"
    assert boot.is_file(), boot
    t = TinyASR(lib_path=lib, model_dir=model_dir, language="ru")
    try:
        assert t.version >= 10, t.version
        assert "ru" in t.languages and "en" in t.languages and "uk" in t.languages, t.languages
        res = t.transcribe(str(boot))
        assert not res.get("error"), res
        txt = res.get("text", "").lower()
        assert "голова" in txt and "включа" in txt, res
        assert res.get("duration", 0) > 1.0 and res.get("elapsed", 99) < 2.0, res
        info = t.info()
        assert info["model"] == os.path.basename(asr) and info["languages"], info
        # numeric 16k array path through the STT wrapper
        with env_vars(STT_BACKEND="tinyasr", TINYASR_LIB=lib, TINYASR_MODEL_DIR=model_dir):
            st = STT(model="small", device="cpu", compute_type="int8", language="ru")
            assert st.backend == "tinyasr"
            assert st.load() is True
            try:
                a, sr = _read_wav(str(boot))
                a16 = _resample_linear(a, sr, 16000)
                r2 = st.transcribe(a16, sample_rate=16000, task="transcribe", language="ru")
                assert "голова" in r2.get("text", "").lower(), r2
                inf = st.get_info()
                assert inf["backend"] == "tinyasr" and inf["model"] == os.path.basename(asr), inf
                assert st.health_check() is True
                r3 = st.transcribe(a16, sample_rate=16000, task="translate", language="ru")
                assert "error" in r3, r3
            finally:
                st.unload()
    finally:
        t.close()


def main():
    tests = [test_backend_resolution, test_tinyasr_missing_library, test_tinyasr_boot_wav]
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
