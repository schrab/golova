#!/usr/bin/env python3
"""Offline tests for A2 ONNX face/voice recognition (no camera/mic needed)."""

import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from app.recognition import (  # noqa: E402
    FACE_MATCH_THRESHOLD,
    VOICE_MATCH_THRESHOLD,
    Face,
    FaceRecognizer,
    VoiceEmbedder,
    cosine_similarity,
)

MODELS = REPO / "models"
FACE_DET = MODELS / "face" / "version-RFB-320.onnx"
FACE_EMB = MODELS / "face" / "w600k_mbf.onnx"
VOICE_MODEL = MODELS / "voice" / "wespeaker_resnet34.onnx"


def test_face_detector_blank():
    fr = FaceRecognizer(str(FACE_DET), str(FACE_EMB))
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    assert fr.detect(blank) == []
    solid = np.full((240, 320, 3), 128, dtype=np.uint8)
    assert fr.detect(solid) == []
    assert fr.detect(None) == []
    assert fr.embedding_dim == 512


def test_face_embedder_similarity():
    fr = FaceRecognizer(str(FACE_DET), str(FACE_EMB))
    bbox = (0.0, 0.0, 160.0, 160.0)
    solid = np.full((160, 160, 3), 128, dtype=np.uint8)
    rng = np.random.default_rng(42)
    noise = rng.integers(0, 256, (160, 160, 3), dtype=np.uint8)
    e1 = fr._embed_face(solid, bbox)
    e2 = fr._embed_face(solid, bbox)
    e3 = fr._embed_face(noise, bbox)
    assert e1.shape == (512,)
    assert abs(cosine_similarity(e1, e2) - 1.0) < 1e-4
    assert cosine_similarity(e1, e3) < FACE_MATCH_THRESHOLD
    print(f"  face embedder: same={cosine_similarity(e1, e2):.4f} diff={cosine_similarity(e1, e3):.4f}", flush=True)


def test_voice_embedder():
    ve = VoiceEmbedder(str(VOICE_MODEL))
    assert not ve.loaded
    assert ve.load()
    assert ve.embedding_dim == 256
    sr = 16000
    t = np.arange(int(2.0 * sr), dtype=np.float32) / sr
    sine = (0.3 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    # A speech-trained embedder maps two pure sine tones to similar vectors
    # (measured cosine ~0.75); a chirp vs a tone separates cleanly (measured ~0.17).
    chirp = (0.3 * np.sin(2.0 * np.pi * (100.0 + 400.0 * t) * t)).astype(np.float32)
    e1 = ve.embed(sine, sr)
    e2 = ve.embed(sine.copy(), sr)
    e3 = ve.embed(chirp, sr)
    assert e1.shape == (256,)
    assert abs(cosine_similarity(e1, e2) - 1.0) < 1e-4
    assert cosine_similarity(e1, e3) < VOICE_MATCH_THRESHOLD
    # Resampling path (8 kHz -> 16 kHz) still returns a finite unit vector.
    t8 = np.arange(int(2.0 * 8000), dtype=np.float32) / 8000.0
    tone8 = (0.3 * np.sin(2.0 * np.pi * 440.0 * t8)).astype(np.float32)
    e8 = ve.embed(tone8, 8000)
    assert e8.shape == (256,) and np.all(np.isfinite(e8)) and abs(float(np.linalg.norm(e8)) - 1.0) < 1e-3
    print(f"  voice embedder: same={cosine_similarity(e1, e2):.4f} diff={cosine_similarity(e1, e3):.4f}", flush=True)


def test_pick_best():
    fr = FaceRecognizer(str(FACE_DET), str(FACE_EMB))
    emb = np.ones(4, dtype=np.float32)
    shape = (480, 640, 3)
    center_large = Face(bbox=(250.0, 140.0, 140.0, 160.0), score=0.9, embedding=emb)
    edge_large = Face(bbox=(0.0, 0.0, 110.0, 110.0), score=0.95, embedding=emb)
    corner_small = Face(bbox=(600.0, 440.0, 30.0, 30.0), score=0.99, embedding=emb)
    low_score = Face(bbox=(270.0, 160.0, 100.0, 100.0), score=0.2, embedding=emb)
    small_center = Face(bbox=(275.0, 195.0, 90.0, 90.0), score=0.99, embedding=emb)  # 14.1% width
    tiny_center = Face(bbox=(300.0, 220.0, 50.0, 50.0), score=0.99, embedding=emb)  # 7.8% width < 8%
    best = fr.pick_best([edge_large, corner_small, low_score, center_large], shape)
    assert best is center_large
    # Trigger gate is 8% width: 90px (14.1%) can greet; 50px (7.8%) is ignored.
    assert fr.pick_best([small_center], shape) is small_center
    assert fr.pick_best([tiny_center, corner_small, low_score], shape) is None
    assert fr.pick_best([], shape) is None
    assert fr.pick_best([Face(bbox=(270.0, 160.0, 100.0, 100.0), score=0.9, embedding=None)], shape) is None


def test_cosine_similarity():
    a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    assert abs(cosine_similarity(a, a) - 1.0) < 1e-6
    assert abs(cosine_similarity(a, -a) + 1.0) < 1e-6
    assert abs(cosine_similarity(a, np.array([0.0, 1.0, 0.0], dtype=np.float32))) < 1e-6
    assert cosine_similarity(a, np.zeros(3, dtype=np.float32)) == 0.0
    assert cosine_similarity(a, np.array([1.0, 0.0], dtype=np.float32)) == 0.0
    assert cosine_similarity(np.array([], dtype=np.float32), np.array([], dtype=np.float32)) == 0.0


def main():
    tests = [
        test_face_detector_blank,
        test_face_embedder_similarity,
        test_voice_embedder,
        test_pick_best,
        test_cosine_similarity,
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
