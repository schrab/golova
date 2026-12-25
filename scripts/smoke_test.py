#!/usr/bin/env python3
"""Component smoke test for golova (no mic/camera required).

Checks:
  1. VLM server health on :8090
  2. CT2 en->ru translation
  3. Piper TTS synthesis to a temp WAV
  4. faster-whisper Russian speech -> English translation using Piper-generated audio
  5. SQLite memory log + prompt injection + persistence across reopen

Usage: python3 scripts/smoke_test.py
Exit code 0 if all checks pass.
"""

import os
import sys
import tempfile
import time
import wave
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))


def _resample_to_16k(frames: bytes, channels: int, rate: int) -> np.ndarray:
    x = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        x = x.reshape(-1, channels).mean(axis=1)
    n = int(round(len(x) * 16000 / rate))
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)


def test_vlm_health():
    import httpx
    r = httpx.get(os.getenv("VLM_URL", "http://127.0.0.1:8090") + "/health", timeout=5)
    assert r.status_code == 200, f"HTTP {r.status_code}"
    return "HTTP 200"


def test_translate():
    from app.translate import tr_en2ru
    out = tr_en2ru("The capital of France is Paris.")
    assert "Париж" in out, f"unexpected translation: {out!r}"
    return out


def test_piper():
    from app.piper_tts_client import PiperTTS
    tts = PiperTTS()
    assert tts.load(), "Piper worker failed to load"
    try:
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "t.wav")
            assert tts.synthesize_to_file("Привет, мир.", p), "synthesis failed"
            size = os.path.getsize(p)
            assert size > 1000, f"wav too small: {size}"
            return f"{size} bytes"
    finally:
        tts.unload()


def test_stt():
    from app.stt import STT, resolve_stt_config
    from app.piper_tts_client import PiperTTS
    lang = os.getenv("ASSISTANT_LANG", "ru").lower()
    ru = lang.startswith("ru")
    model = os.getenv("STT_MODEL") or ("small" if ru else "base.en")

    tts = PiperTTS()
    assert tts.load(), "Piper worker failed to load"
    try:
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "s.wav")
            assert tts.synthesize_to_file(
                "Какой сегодня прекрасный день. Расскажи, что ты видишь на камере?" if ru
                else "What do you see on the camera?", p
            ), "synthesis failed"
            with wave.open(p, "rb") as wf:
                frames = wf.readframes(wf.getnframes())
                rate, channels = wf.getframerate(), wf.getnchannels()
    finally:
        tts.unload()

    audio = _resample_to_16k(frames, channels, rate)
    device, compute_type = resolve_stt_config()
    stt = STT(model=model, device=device, compute_type=compute_type,
              language="ru" if ru else "en", beam_size=1)
    assert stt.load(), "STT failed to load"
    try:
        res = stt.transcribe(audio, sample_rate=16000, task="translate" if ru else None)
        assert not res.get("error"), res.get("error")
        text = (res.get("text") or "").strip()
        assert text, "empty transcript"
        return f"{model}/{stt.device}/{stt.compute_type}: {text!r}"
    finally:
        stt.unload()


def test_memory():
    from app.memory import MemoryStore
    with tempfile.TemporaryDirectory() as d:
        db = os.path.join(d, "smoke-memory.db")
        mem = MemoryStore(db)
        try:
            mem.log_event(text_en="Smoke question?", answer_en="Smoke answer.")
            prompt = mem.build_prompt("You are Golova.", mode="recall")
            assert "Today so far:" in prompt, "summary line missing from recall prompt"
            assert "Speaking with someone you have not met before." in prompt, "speaker line missing from recall prompt"
            fresh = mem.build_prompt("You are Golova.", mode="fresh")
            assert "Собеседник: незнакомец." in fresh, "minimal speaker line missing from fresh prompt"
            assert "Today so far:" not in fresh, "memory leaked into fresh prompt"
        finally:
            mem.close()
        mem2 = MemoryStore(db)
        try:
            assert mem2.stats()["events"] == 1, "event did not persist"
            assert len(mem2.recent_events(1)) == 1
            return f"events={mem2.stats()['events']}, prompt={len(prompt)} chars"
        finally:
            mem2.close()


def test_a2_presence_assets():
    import cv2
    import numpy as np
    from app.memory import MemoryStore
    from app.recognition import FaceRecognizer, VoiceEmbedder

    models = REPO / "models"
    det = models / "face" / "version-RFB-320.onnx"
    emb = models / "face" / "w600k_mbf.onnx"
    voice = models / "voice" / "wespeaker_resnet34.onnx"
    fr = FaceRecognizer(str(det), str(emb))
    faces = fr.detect(np.zeros((480, 640, 3), dtype=np.uint8))
    assert faces == [], f"blank frame returned faces: {faces}"
    ve = VoiceEmbedder(str(voice))
    assert ve.load(), "voice embedder failed to load"
    with tempfile.TemporaryDirectory() as d:
        mem = MemoryStore(os.path.join(d, "smoke-a2.db"))
        try:
            cols = {r["name"] for r in mem._db.execute("PRAGMA table_info(persons)").fetchall()}
            assert {"face_embedding", "voice_embedding", "look_description", "encounter_count"}.issubset(cols)
            assert mem.stats()["persons"] == 0
            fcols = {r["name"] for r in mem._db.execute("PRAGMA table_info(facts)").fetchall()}
            assert {"id", "text", "source_event_id", "first_seen", "last_confirmed"}.issubset(fcols)
            assert mem.stats()["facts"] == 0
        finally:
            mem.close()
    launcher = (REPO / "scripts" / "start_minimal_audio.sh").read_text()
    assert 'ENABLE_PRESENCE="${ENABLE_PRESENCE:-1}"' in launcher, "launcher ENABLE_PRESENCE default is not 1"
    assert 'FACTS_ENABLED="${FACTS_ENABLED:-1}"' in launcher, "launcher FACTS_ENABLED default is not 1"
    return f"face_dim={fr.embedding_dim}, voice_dim={ve.embedding_dim}, presence_default=1, facts_default=1"


def main():
    tests = [
        ("vlm_health", test_vlm_health),
        ("translate_en2ru", test_translate),
        ("piper_tts", test_piper),
        ("stt_translate" if os.getenv("ASSISTANT_LANG", "ru").lower().startswith("ru") else "stt", test_stt),
        ("memory_sqlite", test_memory),
        ("a2_presence_assets", test_a2_presence_assets),
    ]
    ok = True
    for name, fn in tests:
        t0 = time.perf_counter()
        try:
            info = fn()
            print(f"PASS {name} ({time.perf_counter() - t0:.2f}s): {info}", flush=True)
        except Exception as e:
            ok = False
            print(f"FAIL {name} ({time.perf_counter() - t0:.2f}s): {e}", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
