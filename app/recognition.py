# SPDX-FileCopyrightText: Copyright (c) 2023-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ONNX-only face detection/embedding and speaker embedding (no torch).

Models (see scripts/download_models.py, stored under <repo>/models/):
  - UltraFace RFB-320 ONNX detector       models/face/version-RFB-320.onnx
  - InsightFace w600k_mbf ONNX embedder   models/face/w600k_mbf.onnx   (512-d)
  - WeSpeaker ResNet34 ONNX embedder      models/voice/wespeaker_resnet34.onnx (256-d)

The WeSpeaker ONNX graph consumes 80-bin Kaldi fbank features ([B, T, 80]),
not raw audio. compute_fbank() is a pure NumPy port of torchaudio's Kaldi
fbank frontend as used by WeSpeaker (hamming window, 25 ms / 10 ms, 16 kHz
16-bit PCM scale, per-utterance CMN), so no extra dependency is required.
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from typing import Optional, Sequence

import cv2
import numpy as np

FACE_MATCH_THRESHOLD = float(os.getenv("FACE_MATCH_THRESHOLD", "0.35"))  # same-person cosines at desk distance land at 0.36-0.50; 0.42 split them into duplicates
VOICE_MATCH_THRESHOLD = float(os.getenv("VOICE_MATCH_THRESHOLD", "0.55"))
MIN_FACE_WIDTH_RATIO = float(os.getenv("MIN_FACE_WIDTH_RATIO", "0.08"))  # trigger/greeting gate
MATCH_MIN_FACE_WIDTH_RATIO = float(os.getenv("MATCH_MIN_FACE_WIDTH_RATIO", "0.09"))  # match/enroll gate (640x480 4:3 live face ratio 0.095-0.10)

DETECTOR_SCORE_THRESHOLD = 0.5
DETECTOR_NMS_IOU = 0.3
DETECTOR_INPUT_HW = (240, 320)  # the only resolution RFB-320 priors are valid at
FACE_INPUT_SIZE = 112
FACE_CROP_MARGIN = 1.2
VOICE_SAMPLE_RATE = 16000


def _session(model_path: str, providers: Sequence[str]):
    if not model_path or not os.path.isfile(model_path):
        raise FileNotFoundError(f"ONNX model not found: {model_path}")
    import onnxruntime as ort

    return ort.InferenceSession(str(model_path), providers=list(providers))


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity of two vectors; 0.0 for empty/mismatched/zero vectors."""
    va = np.asarray(a, dtype=np.float32).reshape(-1)
    vb = np.asarray(b, dtype=np.float32).reshape(-1)
    if va.size == 0 or vb.size == 0 or va.size != vb.size:
        return 0.0
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(va, vb) / (na * nb))


# ── UltraFace RFB-320 SSD priors/decoding ────────────────────────────────
_FEATURE_MAP_WIDTHS = (40, 20, 10, 5)
_FEATURE_MAP_HEIGHTS = (30, 15, 8, 4)
_MIN_BOXES = ((10, 16, 24), (32, 48), (64, 96), (128, 192, 256))
_REFERENCE_W, _REFERENCE_H = 320, 240


def _generate_priors() -> np.ndarray:
    priors = []
    for level, (w_cells, h_cells) in enumerate(zip(_FEATURE_MAP_WIDTHS, _FEATURE_MAP_HEIGHTS)):
        for j in range(h_cells):
            for i in range(w_cells):
                xc = (i + 0.5) / w_cells
                yc = (j + 0.5) / h_cells
                for min_box in _MIN_BOXES[level]:
                    priors.append([xc, yc, min_box / _REFERENCE_W, min_box / _REFERENCE_H])
    return np.clip(np.array(priors, dtype=np.float32), 0.0, 1.0)


_PRIORS = _generate_priors()


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - x.max(axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=axis, keepdims=True)


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1).clip(0) * (y2 - y1).clip(0)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = (xx2 - xx1).clip(0) * (yy2 - yy1).clip(0)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= iou_threshold]
    return keep


@dataclass
class Face:
    """Detected face in original frame pixels: bbox=(x, y, w, h)."""

    bbox: tuple[float, float, float, float]
    score: float
    embedding: Optional[np.ndarray] = None


class FaceRecognizer:
    """UltraFace RFB-320 detector + InsightFace w600k_mbf embedder (ONNX CPU)."""

    def __init__(
        self,
        detector_path: str,
        embedder_path: str,
        providers: Sequence[str] = ("CPUExecutionProvider",),
    ):
        self.detector_path = detector_path
        self.embedder_path = embedder_path
        self._det = _session(detector_path, providers)
        self._emb = _session(embedder_path, providers)
        self._det_input = self._det.get_inputs()[0].name
        self._emb_input = self._emb.get_inputs()[0].name
        out_shape = self._emb.get_outputs()[0].shape
        self.embedding_dim = int(out_shape[-1]) if out_shape and isinstance(out_shape[-1], int) else None

    def detect(self, frame_bgr: np.ndarray) -> list[Face]:
        """Detect faces in a BGR frame and attach 512-d embeddings."""
        if frame_bgr is None or not isinstance(frame_bgr, np.ndarray) or frame_bgr.size == 0:
            return []
        if frame_bgr.ndim != 3 or frame_bgr.shape[2] < 3:
            return []
        h, w = frame_bgr.shape[:2]
        if h < 2 or w < 2:
            return []

        rgb = cv2.cvtColor(frame_bgr[:, :, :3], cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (_REFERENCE_W, _REFERENCE_H), interpolation=cv2.INTER_LINEAR)
        arr = (resized.astype(np.float32) - 127.0) / 128.0
        inp = np.ascontiguousarray(arr.transpose(2, 0, 1)[None, ...])
        confidences, locations = self._det.run(None, {self._det_input: inp})
        conf = np.asarray(confidences[0], dtype=np.float32)
        loc = np.asarray(locations[0], dtype=np.float32)
        if conf.size == 0:
            return []

        scores = _softmax(conf, axis=-1)[:, 1]
        centers = loc[:, :2] * 0.1 * _PRIORS[:, 2:] + _PRIORS[:, :2]
        sizes = np.exp(loc[:, 2:] * 0.2) * _PRIORS[:, 2:]
        boxes = np.concatenate([centers - sizes / 2.0, centers + sizes / 2.0], axis=-1)
        boxes = boxes.copy()
        boxes[:, [0, 2]] *= _REFERENCE_W
        boxes[:, [1, 3]] *= _REFERENCE_H

        keep_mask = scores > DETECTOR_SCORE_THRESHOLD
        boxes, scores = boxes[keep_mask], scores[keep_mask]
        if boxes.shape[0] == 0:
            return []
        keep_idx = _nms(boxes, scores, DETECTOR_NMS_IOU)
        boxes, scores = boxes[keep_idx], scores[keep_idx]

        faces: list[Face] = []
        for box, score in zip(boxes, scores):
            x1, y1, x2, y2 = box
            x1 = float(np.clip(x1 * w / _REFERENCE_W, 0, w))
            x2 = float(np.clip(x2 * w / _REFERENCE_W, 0, w))
            y1 = float(np.clip(y1 * h / _REFERENCE_H, 0, h))
            y2 = float(np.clip(y2 * h / _REFERENCE_H, 0, h))
            bw, bh = x2 - x1, y2 - y1
            if bw < 2 or bh < 2:
                continue
            bbox = (x1, y1, bw, bh)
            faces.append(Face(bbox=bbox, score=float(score), embedding=self._embed_face(frame_bgr, bbox)))
        return faces

    def _embed_face(self, frame_bgr: np.ndarray, bbox: tuple[float, float, float, float]) -> np.ndarray:
        x, y, bw, bh = bbox
        cx, cy = x + bw / 2.0, y + bh / 2.0
        side = max(bw, bh) * FACE_CROP_MARGIN
        h, w = frame_bgr.shape[:2]
        x1 = max(0, int(round(cx - side / 2.0)))
        y1 = max(0, int(round(cy - side / 2.0)))
        x2 = min(w, int(round(cx + side / 2.0)))
        y2 = min(h, int(round(cy + side / 2.0)))
        crop = frame_bgr[y1:y2, x1:x2]
        if crop.size == 0:
            return np.zeros(self.embedding_dim or 512, dtype=np.float32)
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        img = cv2.resize(rgb, (FACE_INPUT_SIZE, FACE_INPUT_SIZE), interpolation=cv2.INTER_LINEAR)
        blob = cv2.dnn.blobFromImage(
            img, 1.0 / 127.5, (FACE_INPUT_SIZE, FACE_INPUT_SIZE),
            (127.5, 127.5, 127.5), swapRB=False,
        ).astype(np.float32)
        out = self._emb.run(None, {self._emb_input: blob})[0][0]
        vec = np.asarray(out, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else vec

    def pick_best(self, faces: Sequence[Face], frame_shape: Sequence[int]) -> Optional[Face]:
        """Pick the largest, most-central face that passes size/score filters.

        rank = 0.6 * centrality + 0.4 * normalized_area, where centrality is 1
        at the frame center and 0 at/outside the frame corners and normalized
        area reaches 1 at 25% of the frame area. Ties prefer a larger bbox.
        """
        if not faces:
            return None
        frame_h = float(frame_shape[0])
        frame_w = float(frame_shape[1])
        if frame_h <= 0 or frame_w <= 0:
            return None
        half_diag = float(np.hypot(frame_w / 2.0, frame_h / 2.0)) or 1.0
        frame_area = frame_w * frame_h
        best: Optional[Face] = None
        best_key = (-1.0, -1.0)
        for face in faces:
            if face.embedding is None or float(face.score) < DETECTOR_SCORE_THRESHOLD:
                continue
            x, y, bw, bh = face.bbox
            if bw < MIN_FACE_WIDTH_RATIO * frame_w or bh <= 0 or bw <= 0:
                continue
            cx, cy = x + bw / 2.0, y + bh / 2.0
            dist = float(np.hypot(cx - frame_w / 2.0, cy - frame_h / 2.0))
            centrality = max(0.0, 1.0 - dist / half_diag)
            area_norm = min(1.0, (bw * bh / frame_area) / 0.25)
            rank = 0.6 * centrality + 0.4 * area_norm
            key = (rank, bw * bh)
            if key > best_key:
                best_key = key
                best = face
        return best


# ── Kaldi fbank frontend for WeSpeaker (NumPy port of torchaudio kaldi.fbank) ──
def _mel_banks(num_bins: int, nfft: int, sample_freq: float, low_freq: float, high_freq: float) -> np.ndarray:
    nyquist = 0.5 * sample_freq
    if high_freq <= 0.0:
        high_freq += nyquist
    nfft_bins = nfft // 2
    fft_bin_width = sample_freq / nfft

    def mel(f: float) -> float:
        return 1127.0 * float(np.log(1.0 + f / 700.0))

    mel_low = mel(low_freq)
    mel_high = mel(high_freq)
    delta = (mel_high - mel_low) / (num_bins + 1)
    bins = np.arange(num_bins, dtype=np.float64)[:, None]
    left = mel_low + bins * delta
    center = mel_low + (bins + 1.0) * delta
    right = mel_low + (bins + 2.0) * delta
    mel_f = 1127.0 * np.log(1.0 + (fft_bin_width * np.arange(nfft_bins, dtype=np.float64)) / 700.0)
    mel_f = mel_f[None, :]
    up = (mel_f - left) / (center - left)
    down = (right - mel_f) / (right - center)
    banks = np.maximum(0.0, np.minimum(up, down)).astype(np.float32)
    return np.pad(banks, ((0, 0), (0, 1)))  # [num_bins, nfft//2 + 1]


_VOICE_MEL = _mel_banks(80, 512, 16000.0, 20.0, 0.0)
_VOICE_WINDOW = (0.54 - 0.46 * np.cos(2.0 * np.pi * np.arange(400) / 399.0)).astype(np.float32)


def _to_16k_mono(audio_f32: np.ndarray, sample_rate: int) -> np.ndarray:
    x = np.asarray(audio_f32, dtype=np.float32)
    if x.ndim > 1:
        x = x.reshape(x.shape[0], -1).mean(axis=1)
    x = x.reshape(-1)
    if int(sample_rate) != VOICE_SAMPLE_RATE and x.size > 0:
        n = int(round(len(x) * VOICE_SAMPLE_RATE / float(sample_rate)))
        if n > 0:
            x = np.interp(
                np.linspace(0, len(x) - 1, n), np.arange(len(x)), x
            ).astype(np.float32)
    return np.ascontiguousarray(x, dtype=np.float32)


def compute_fbank(audio_f32: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
    """80-dim log-mel Kaldi fbank (hamming, 25ms/10ms) + per-utterance CMN.

    Matches WeSpeaker's torchaudio.compliance.kaldi.fbank call: waveform scaled
    to 16-bit PCM range, preemphasis 0.97, DC removal per frame, snip_edges,
    power spectrum, log mel bins, and CMN over time. Returns [T, 80] float32.
    """
    x = _to_16k_mono(audio_f32, sample_rate) * 32768.0
    win, shift, nfft = 400, 160, 512
    if x.size < win:
        x = np.pad(x, (0, win - x.size))
    num_frames = 1 + (x.size - win) // shift
    idx = np.arange(win, dtype=np.int64)[None, :] + shift * np.arange(num_frames, dtype=np.int64)[:, None]
    frames = x[idx].astype(np.float32, copy=True)
    frames -= frames.mean(axis=1, keepdims=True)
    pre = frames[:, 1:] - 0.97 * frames[:, :-1]
    frames = np.concatenate([frames[:, :1] * 0.03, pre], axis=1)
    frames *= _VOICE_WINDOW[None, :]
    if nfft > win:
        frames = np.concatenate(
            [frames, np.zeros((num_frames, nfft - win), dtype=np.float32)], axis=1
        )
    spectrum = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    mel = spectrum.astype(np.float32) @ _VOICE_MEL.T
    mel = np.log(np.maximum(mel, np.finfo(np.float32).eps))
    mel -= mel.mean(axis=0, keepdims=True)
    return mel.astype(np.float32)


class VoiceEmbedder:
    """WeSpeaker ResNet34 speaker embedder (ONNX, lazy-loaded, 256-d)."""

    def __init__(
        self,
        model_path: str,
        providers: Sequence[str] = ("CPUExecutionProvider",),
    ):
        self.model_path = model_path
        self.providers = tuple(providers)
        self._session = None
        self._input_name: Optional[str] = None
        self.embedding_dim: Optional[int] = None
        self._lock = threading.Lock()

    def load(self) -> bool:
        with self._lock:
            if self._session is not None:
                return True
            sess = _session(self.model_path, self.providers)
            self._session = sess
            self._input_name = sess.get_inputs()[0].name
            shape = sess.get_outputs()[0].shape
            if shape and isinstance(shape[-1], int):
                self.embedding_dim = int(shape[-1])
            return True

    @property
    def loaded(self) -> bool:
        return self._session is not None

    def embed(self, audio_f32: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
        if self._session is None:
            self.load()
        feats = compute_fbank(audio_f32, sample_rate)  # [T, 80]
        feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
        out = self._session.run(None, {self._input_name: feats[None, ...]})[0][0]
        vec = np.asarray(out, dtype=np.float32).reshape(-1)
        if self.embedding_dim is None:
            self.embedding_dim = int(vec.size)
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else vec
