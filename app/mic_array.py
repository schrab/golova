# SPDX-FileCopyrightText: Copyright (c) 2023-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stereo I2S microphone array helpers (two INMP441 mics on I2S2).

The two INMP441 mics share BCLK/WS/SD and are strapped to opposite L/R
channels (mic 1 L/R->GND = left/ch0, mic 2 L/R->3.3V = right/ch1).  Capture
stays stereo and is downmixed to the same mono 16 kHz s16le chunks the
single-mic pipeline already expects; MIC_GAIN/MIC_VAD_GAIN are applied later
at the existing STT/VAD stages.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

VALID_DOWNMIX_MODES = ("avg", "left", "right", "loud", "delay_sum")


class ChannelSelector:
    """Stateful per-channel RMS selector with hysteresis for `loud` downmix.

    Smoothed RMS per channel is updated with an EMA (alpha).  The selected
    channel only switches when the other channel is louder by at least
    `hysteresis_db` dB, preventing flicker on near-equal speech levels.
    """

    def __init__(self, hysteresis_db: float = 3.0, alpha: float = 0.1):
        self.hysteresis_db = float(hysteresis_db)
        self.alpha = float(alpha)
        self.left_rms = 0.0
        self.right_rms = 0.0
        self.choice = 0  # 0 = left, 1 = right

    def pick(self, stereo_int16: np.ndarray) -> int:
        arr = np.asarray(stereo_int16)
        if arr.size == 0:
            return self.choice
        if arr.ndim == 1:
            if arr.size % 2:
                return self.choice
            arr = arr.reshape(-1, 2)
        if arr.ndim != 2 or arr.shape[1] < 2:
            return self.choice

        x = arr[:, :2].astype(np.float64) / 32768.0
        left_rms = float(np.sqrt(np.mean(x[:, 0] ** 2)))
        right_rms = float(np.sqrt(np.mean(x[:, 1] ** 2)))
        alpha = max(0.0, min(1.0, self.alpha))
        self.left_rms = (1.0 - alpha) * self.left_rms + alpha * left_rms
        self.right_rms = (1.0 - alpha) * self.right_rms + alpha * right_rms

        ratio = 10.0 ** (self.hysteresis_db / 20.0)
        if self.choice == 0:
            if self.right_rms > self.left_rms * ratio:
                self.choice = 1
        else:
            if self.left_rms > self.right_rms * ratio:
                self.choice = 0
        return self.choice


def _delay_right(right: np.ndarray, history: np.ndarray, delay: int) -> tuple[np.ndarray, np.ndarray]:
    """Delay an int32 right-channel chunk by `delay` samples using history."""
    right = np.asarray(right, dtype=np.int32)
    if delay <= 0:
        return right, np.empty(0, dtype=np.int32)
    hist = np.asarray(history, dtype=np.int32)
    if hist.size != delay:
        hist = np.zeros(delay, dtype=np.int32)
    n = right.size
    if n >= delay:
        delayed = np.empty(n, dtype=np.int32)
        delayed[:delay] = hist
        delayed[delay:] = right[: n - delay]
        new_hist = right[n - delay:].astype(np.int32, copy=True)
    else:
        combined = np.concatenate([hist, right])
        delayed = combined[:n].astype(np.int32, copy=True)
        new_hist = combined[n:].astype(np.int32, copy=True)
    return delayed, new_hist


class DelaySumState:
    """Persistent right-channel delay line for `delay_sum` downmix."""

    def __init__(self, delay_samples: int = 0):
        self.delay_samples = max(0, int(delay_samples))
        self.history: Optional[np.ndarray] = None

    def apply(self, right: np.ndarray) -> np.ndarray:
        if self.delay_samples <= 0:
            return np.asarray(right, dtype=np.int32)
        hist = self.history if self.history is not None else np.zeros(self.delay_samples, dtype=np.int32)
        delayed, self.history = _delay_right(right, hist, self.delay_samples)
        return delayed


def _pick_loud(stereo: np.ndarray, selector_state: Any) -> int:
    if isinstance(selector_state, ChannelSelector):
        return selector_state.pick(stereo)
    if isinstance(selector_state, dict):
        sel = ChannelSelector()
        sel.left_rms = float(selector_state.get("left_rms", 0.0))
        sel.right_rms = float(selector_state.get("right_rms", 0.0))
        sel.choice = int(selector_state.get("choice", 0))
        sel.hysteresis_db = float(selector_state.get("hysteresis_db", sel.hysteresis_db))
        sel.alpha = float(selector_state.get("alpha", sel.alpha))
        choice = sel.pick(stereo)
        selector_state.update(
            left_rms=sel.left_rms,
            right_rms=sel.right_rms,
            choice=sel.choice,
        )
        return choice
    return ChannelSelector().pick(stereo)


def _delay_sum_mono(left: np.ndarray, right: np.ndarray, delay: int, selector_state: Any) -> np.ndarray:
    left32 = left.astype(np.int32)
    right32 = right.astype(np.int32)
    delay = max(0, int(delay))
    if isinstance(selector_state, DelaySumState):
        st = selector_state
        if st.delay_samples != delay:
            st.delay_samples = delay
            st.history = None
        delayed = st.apply(right32)
    elif isinstance(selector_state, dict):
        hist = selector_state.get("delay_history")
        if hist is None or getattr(hist, "size", -1) != delay:
            hist = np.zeros(delay, dtype=np.int32)
        delayed, new_hist = _delay_right(right32, hist, delay)
        selector_state["delay_history"] = new_hist
    else:
        hist = np.zeros(delay, dtype=np.int32)
        delayed, _ = _delay_right(right32, hist, delay)
    out = np.right_shift(left32 + delayed, 1)
    return np.clip(out, -32768, 32767).astype(np.int16)


def stereo_to_mono(raw: bytes, mode: str = "avg", *,
                   delay_samples: int = 0,
                   selector_state: Any = None) -> bytes:
    """Convert interleaved s16le stereo bytes to mono s16le bytes.

    modes:
      avg       - (L + R) / 2  (integer rounding, clipped)
      left      - L only
      right     - R only
      loud      - pick channel with higher smoothed RMS (stateful, hysteresis)
      delay_sum - (L + delayed R) / 2  (delayed by delay_samples; 0 == avg)

    `selector_state` holds the persistent ChannelSelector (loud) or
    DelaySumState/dict (delay_sum) across chunks; when omitted, a stateless
    single-chunk conversion is performed.  No MIC_GAIN/MIC_VAD_GAIN is applied
    here.
    """
    if not raw:
        return b""
    usable = len(raw) - (len(raw) % 4)
    if usable <= 0:
        return b""
    if usable != len(raw):
        raw = raw[:usable]

    mode = (mode or "avg").strip().lower()
    if mode not in VALID_DOWNMIX_MODES:
        raise ValueError(
            f"unknown MIC_DOWNMIX mode {mode!r}; expected one of {', '.join(VALID_DOWNMIX_MODES)}"
        )

    stereo = np.frombuffer(raw, dtype=np.int16).reshape(-1, 2)
    if mode == "left":
        return np.ascontiguousarray(stereo[:, 0]).tobytes()
    if mode == "right":
        return np.ascontiguousarray(stereo[:, 1]).tobytes()
    if mode == "loud":
        choice = _pick_loud(stereo, selector_state)
        return np.ascontiguousarray(stereo[:, choice]).tobytes()
    if mode == "delay_sum":
        out = _delay_sum_mono(
            stereo[:, 0], stereo[:, 1],
            max(0, int(delay_samples)), selector_state,
        )
        return out.tobytes()

    # avg: (L + R) >> 1 (arithmetic shift = floor division), never overflows int16
    left32 = stereo[:, 0].astype(np.int32)
    right32 = stereo[:, 1].astype(np.int32)
    out = np.right_shift(left32 + right32, 1)
    out = np.clip(out, -32768, 32767).astype(np.int16)
    return out.tobytes()
