# SPDX-FileCopyrightText: Copyright (c) 2023-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""WS2812B status LED ring driven over SPI (Jetson 40-pin SPI1 MOSI pin 19).

Self-contained: SPI bitstream encoder (3 SPI bits per WS2812B bit at 2.4 MHz),
pure animation renderer, and a daemon StatusLed thread. Only spidev + stdlib.
Degrades safely: missing spidev / unavailable SPI device raises LedsUnavailable,
which the service caller catches and turns into a no-op (leds=None).
"""

from __future__ import annotations

import math
import threading
import time

SPI_SPEED_HZ = 2_400_000
BITS_PER_PIXEL = 24
SPI_BYTES_PER_PIXEL = 9  # 24 WS2812 bits * 3 SPI bits / 8
RESET_BYTES = 20  # >= 50 us low at 2.4 MHz (20 zero bytes = 160 SPI bits)

LED_STATES = {
    "OFF",
    "BOOT",
    "IDLE",
    "CAMERA_READ",
    "HEARING",
    "TRANSCRIBING",
    "THINKING",
    "SPEAKING",
    "GENERATING",
    "SINGING",
    "ERROR",
    "SHUTDOWN",
}

BOOT_LED_INTERVAL_SECS = 1.0
SHUTDOWN_FADE_SECS = 2.0

# Palette (pre-brightness / pre-gamma; encoder applies brightness + gamma).
C_OFF = (0, 0, 0)
C_IDLE = (255, 0, 0)               # dim red idle (20-30% breathing)
C_CAMERA = (255, 255, 255)    # strobe white on camera access
C_HEARING = (0, 255, 80)      # green
C_TRANSCRIBING = (255, 140, 0)  # amber
C_THINKING = (140, 60, 255)   # violet
C_SPEAKING = (0, 200, 200)    # teal
C_GENERATING = (255, 64, 192)  # pink-magenta render comet
C_SINGING = (255, 176, 32)     # saturated orange singing bounce
C_ERROR = (255, 0, 0)         # red
C_BOOT = (0, 255, 0)          # green boot fill
C_SHUTDOWN = (255, 200, 120)  # warm amber shutdown fade

_COLOR_ORDERS = ("RGB", "RBG", "GRB", "GBR", "BRG", "BGR")


class LedsUnavailable(RuntimeError):
    """spidev missing or SPI device cannot be opened."""


def _encode_byte(b: int) -> bytes:
    """Encode one WS2812B byte as 3 SPI bytes (0 -> 100, 1 -> 110, MSB first)."""
    b = int(b) & 0xFF
    value = 0
    for bit_idx in range(7, -1, -1):
        value = (value << 3) | (0b110 if ((b >> bit_idx) & 1) else 0b100)
    return bytes(((value >> 16) & 0xFF, (value >> 8) & 0xFF, value & 0xFF))


def _scale_channel(value: int, brightness: float, gamma: float) -> int:
    """Apply gamma + global brightness to one 8-bit channel, clamp 0..255."""
    try:
        v = float(value)
    except Exception:
        v = 0.0
    if v <= 0.0 or brightness <= 0.0 or not math.isfinite(v):
        return 0
    v = max(0.0, min(255.0, v))
    try:
        b = float(brightness)
        if not math.isfinite(b):
            b = 0.0
        b = max(0.0, min(1.0, b))
    except Exception:
        b = 0.0
    try:
        g = float(gamma)
        if not math.isfinite(g) or g <= 0.0:
            g = 1.0
    except Exception:
        g = 1.0
    scaled = 255.0 * ((v / 255.0) ** g) * b
    return max(0, min(255, int(round(scaled))))


def _normalize_order(color_order: str) -> str:
    order = str(color_order or "GRB").strip().upper()
    if order not in _COLOR_ORDERS:
        raise ValueError(f"invalid color_order: {color_order!r} (expected one of {_COLOR_ORDERS})")
    return order


def encode_buffer(
    frame,
    count=None,
    *,
    brightness: float = 0.25,
    color_order: str = "GRB",
    gamma: float = 2.2,
) -> bytearray:
    """Encode RGB pixels into one WS2812B SPI bytearray (9 bytes/pixel + reset)."""
    order = _normalize_order(color_order)
    n = len(frame) if count is None else int(count)
    if n < 0:
        raise ValueError("count must be >= 0")
    out = bytearray(n * SPI_BYTES_PER_PIXEL + RESET_BYTES)
    pos = 0
    for i in range(n):
        pixel = frame[i] if i < len(frame) else (0, 0, 0)
        try:
            r, g, b = pixel
        except Exception:
            r = g = b = 0
        channels = {"R": r, "G": g, "B": b}
        for channel in order:
            value = _scale_channel(channels[channel], brightness, gamma)
            out[pos:pos + 3] = _encode_byte(value)
            pos += 3
    return out


def _scale_color(color, scale: float):
    s = max(0.0, min(1.0, float(scale)))
    r, g, b = color
    return (
        max(0, min(255, int(round(r * s)))),
        max(0, min(255, int(round(g * s)))),
        max(0, min(255, int(round(b * s)))),
    )


def _comet_frame(color, head: int, count: int, breath: float = 1.0):
    factors = [0.0] * count
    head = int(head) % count
    factors[head] = 1.0
    for k in (1, 2):
        if count > k:
            pos = (head - k) % count
            factors[pos] = max(factors[pos], 0.55 ** k)
    return [_scale_color(color, min(1.0, factors[i] * breath)) for i in range(count)]


def render(state: str, t: float, level: float, count: int):
    """Pure animation renderer -> list of (r,g,b) tuples (pre-encoder 0..255)."""
    count = int(count)
    if count <= 0:
        return []
    t = float(t)
    try:
        lvl = float(level)
        if not math.isfinite(lvl):
            lvl = 0.0
    except Exception:
        lvl = 0.0
    lvl = max(0.0, min(1.0, lvl))
    if state not in LED_STATES:
        state = "OFF"

    if state == "OFF":
        return [C_OFF] * count

    if state == "BOOT":
        # Fill the ring green one LED per second, looping the fill until ready()
        # (loading takes longer than one fill; animation must not pause to IDLE).
        cycle = max(1, count) * BOOT_LED_INTERVAL_SECS
        tc = (t % cycle) if t >= 0 else 0.0
        lit = min(count, int(tc // BOOT_LED_INTERVAL_SECS) + 1)
        return [_scale_color(C_BOOT, 1.0 if i < lit else 0.0) for i in range(count)]

    if state == "SHUTDOWN":
        # Warm amber fade out over 2 s while the service stops.
        scale = max(0.0, 1.0 - t / SHUTDOWN_FADE_SECS)
        return [_scale_color(C_SHUTDOWN, scale)] * count

    if state == "IDLE":
        # Dim red breathing at 20-30% brightness, independent per-pixel frequency (1.3 + 0.37*i rad/s).
        out = []
        for i in range(count):
            omega = 1.3 + 0.37 * i
            phase = 0.5 - 0.5 * math.cos(omega * t + i * 1.7)
            scale = 0.20 + 0.10 * phase  # 20%..30% brightness
            out.append(_scale_color(C_IDLE, scale))
        return out

    if state == "CAMERA_READ":
        # Strobe 100% white while reading the camera: 10 Hz (50 ms on / 50 ms off).
        on = (t % 0.1) < 0.05
        return [_scale_color(C_CAMERA, 1.0 if on else 0.0)] * count

    if state == "HEARING":
        # Per-pixel level-reactive green with slight +-5% breathing.
        out = []
        for i in range(count):
            breath = 1.0 + 0.05 * math.sin(2.0 * math.pi * t / 1.2 + 2.0 * math.pi * i / max(1, count))
            out.append(_scale_color(C_HEARING, max(0.0, min(1.0, lvl * breath))))
        return out

    if state in ("TRANSCRIBING", "THINKING"):
        if state == "TRANSCRIBING":
            period = 1.2
            breath = 1.0
        else:
            period = 0.9
            breath = 1.0 + 0.20 * math.sin(2.0 * math.pi * t / 1.5)
        head = int((t / period) * count) % count
        color = C_TRANSCRIBING if state == "TRANSCRIBING" else C_THINKING
        return _comet_frame(color, head, count, breath=breath)

    if state == "SPEAKING":
        # Rotating soft cosine lobe around one pixel, 1 rev / 1.5 s.
        center = (t / 1.5) * count % count
        out = []
        for i in range(count):
            delta = ((i - center + count / 2.0) % count) - count / 2.0
            lobe = max(0.0, math.cos(2.0 * math.pi * delta / count))
            scale = 0.08 + 0.92 * lobe
            out.append(_scale_color(C_SPEAKING, scale))
        return out

    if state == "GENERATING":
        # Reverse comet while Chimera renders the song (faster than THINKING).
        head = (-int((t / 0.7) * count)) % count
        breath = 1.0 + 0.15 * math.sin(2.0 * math.pi * t / 1.1)
        return _comet_frame(C_GENERATING, head, count, breath=breath)

    if state == "SINGING":
        # Warm orange equalizer bounce while the song plays.
        out = []
        for i in range(count):
            wave = 0.5 + 0.5 * math.sin(2.0 * math.pi * (t * 1.3 + (i / max(1, count)) * 2.0) + i * 0.9)
            out.append(_scale_color(C_SINGING, 0.15 + 0.85 * (wave ** 2)))
        return out

    if state == "ERROR":
        # Double-blink: 100 ms on, 100 ms off, 100 ms on, 700 ms off (1 s cycle).
        phase = t % 1.0
        on = (phase < 0.10) or (0.20 <= phase < 0.30)
        return [_scale_color(C_ERROR, 1.0 if on else 0.0)] * count

    return [C_OFF] * count


def led_state_for_pipeline_state(state) -> str:
    """Map PipelineState (or its string value) to a StatusLed state."""
    value = getattr(state, "value", state)
    text = str(value).upper()
    if text in LED_STATES:
        return text
    mapping = {
        "IDLE": "IDLE",
        "LISTENING_UTTERANCE": "HEARING",
        "STT": "TRANSCRIBING",
        "THINKING": "THINKING",
        "SPEAKING": "SPEAKING",
    }
    return mapping.get(text, "IDLE")


class Ws2812Spi:
    """Encode RGB pixels to a WS2812B SPI bitstream and write via spidev."""

    def __init__(self, bus: int = 0, dev: int = 0, count: int = 8,
                 brightness: float = 0.25, color_order: str = "GRB",
                 gamma: float = 2.2):
        self.bus = int(bus)
        self.dev = int(dev)
        self.count = int(count)
        if self.count < 1:
            raise ValueError("count must be >= 1")
        self.brightness = float(brightness)
        self.color_order = _normalize_order(color_order)
        self.gamma = float(gamma)
        self._frame_bytes = self.count * SPI_BYTES_PER_PIXEL
        self._buffer_len = self._frame_bytes + RESET_BYTES
        self._closed = False
        try:
            import spidev  # type: ignore
        except Exception as exc:
            raise LedsUnavailable(f"spidev not available: {exc}") from exc
        try:
            spi = spidev.SpiDev()
            spi.open(self.bus, self.dev)
            spi.max_speed_hz = SPI_SPEED_HZ
            spi.mode = 0
            spi.bits_per_word = 8
            self._spi = spi
        except Exception as exc:
            raise LedsUnavailable(f"SPI device {self.bus}.{self.dev} open failed: {exc}") from exc

    @staticmethod
    def _encode_byte(b: int) -> bytes:
        return _encode_byte(b)

    def build_buffer(self, frame) -> bytearray:
        return encode_buffer(
            frame,
            self.count,
            brightness=self.brightness,
            color_order=self.color_order,
            gamma=self.gamma,
        )

    def show(self, frame) -> None:
        if self._closed:
            return
        buf = self.build_buffer(frame)
        writer = getattr(self._spi, "writebytes2", None)
        if callable(writer):
            writer(buf)
        else:
            self._spi.writebytes(buf)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._spi.close()
        except Exception:
            pass


class StatusLed(threading.Thread):
    """Daemon renderer thread driving a WS2812B ring from pipeline state."""

    def __init__(self, bus: int = 0, dev: int = 0, count: int = 8,
                 brightness: float = 0.25, fps: int = 50,
                 color_order: str = "GRB", gamma: float = 2.2):
        super().__init__(daemon=True, name="status-led")
        self.bus = int(bus)
        self.dev = int(dev)
        self.count = max(1, int(count))
        self.brightness = float(brightness)
        self.fps = max(1, int(fps))
        self.color_order = _normalize_order(color_order)
        self.gamma = float(gamma)
        try:
            self._spi = Ws2812Spi(
                self.bus, self.dev, self.count,
                brightness=self.brightness,
                color_order=self.color_order,
                gamma=self.gamma,
            )
        except LedsUnavailable:
            raise
        except Exception as exc:
            raise LedsUnavailable(str(exc)) from exc
        self._state = "OFF"
        self._audio_level = 0.0
        self._level_smoothed = 0.0
        self._override_state = None
        self._override_started = 0.0
        self._override_until = 0.0
        self._stop_event = threading.Event()
        self._t0 = time.monotonic()
        self._state_started = self._t0
        self._show_failed = False

    @property
    def state(self) -> str:
        return self._state

    def set_state(self, state: str) -> None:
        if state in LED_STATES:
            if state != self._state:
                self._state = state
                self._state_started = time.monotonic()

    def ready(self) -> None:
        """Finish the BOOT fill early and switch to IDLE when the service is ready."""
        if self._state == "BOOT":
            self._state = "IDLE"
            self._state_started = time.monotonic()

    def set_audio_level(self, rms: float) -> None:
        try:
            v = float(rms)
        except Exception:
            v = 0.0
        if not math.isfinite(v):
            v = 0.0
        self._audio_level = max(0.0, min(1.0, v))

    def pulse_camera(self, duration: float = 0.25) -> None:
        now = time.monotonic()
        self._override_state = "CAMERA_READ"
        self._override_started = now
        self._override_until = now + max(0.0, float(duration))

    def flash_error(self, duration: float = 1.0) -> None:
        now = time.monotonic()
        self._override_state = "ERROR"
        self._override_started = now
        self._override_until = now + max(0.0, float(duration))

    def _select_state(self, now: float) -> str:
        if self._override_state and now < self._override_until:
            return self._override_state
        return self._state

    def _render_now(self, now: float):
        self._level_smoothed = max(
            0.0,
            min(1.0, 0.7 * self._level_smoothed + 0.3 * self._audio_level),
        )
        if self._override_state and now < self._override_until:
            state = self._override_state
            t = now - self._override_started
        else:
            # BOOT loops until ready(); never auto-IDLE while still loading.
            state = self._state
            t = now - self._state_started
        return render(state, t, self._level_smoothed, self.count)

    def run(self) -> None:
        self._t0 = time.monotonic()
        period = 1.0 / self.fps
        next_tick = self._t0
        try:
            while not self._stop_event.is_set():
                now = time.monotonic()
                try:
                    frame = self._render_now(now)
                    self._spi.show(frame)
                except Exception as exc:
                    if not self._show_failed:
                        self._show_failed = True
                        print(f"[leds] show error: {exc}; disabling LED output", flush=True)
                    break
                next_tick += period
                now2 = time.monotonic()
                sleep_for = next_tick - now2
                if sleep_for < -period * 2:
                    next_tick = now2
                if sleep_for > 0:
                    self._stop_event.wait(sleep_for)
        finally:
            try:
                if not self._show_failed:
                    self._spi.show(render("OFF", 0.0, 0.0, self.count))
            except Exception:
                pass
            try:
                self._spi.close()
            except Exception:
                pass

    def show_shutdown_and_stop(self, duration: float = SHUTDOWN_FADE_SECS) -> None:
        """Play the shutdown fade for duration seconds, then turn OFF and stop."""
        self._override_state = None
        self._state = "SHUTDOWN"
        self._state_started = time.monotonic()
        if self.is_alive() and threading.current_thread() is not self:
            deadline = self._state_started + max(0.0, float(duration))
            while self.is_alive() and time.monotonic() < deadline:
                time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))
        self.set_state("OFF")
        self.stop()

    def stop(self) -> None:
        self._state = "OFF"
        self._override_state = None
        self._stop_event.set()
        if self.is_alive() and threading.current_thread() is not self:
            self.join(timeout=1.0)
            return
        if not self.is_alive():
            try:
                if not self._show_failed:
                    self._spi.show(render("OFF", 0.0, 0.0, self.count))
            except Exception:
                pass
            try:
                self._spi.close()
            except Exception:
                pass
