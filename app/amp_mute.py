# SPDX-FileCopyrightText: Copyright (c) 2023-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MAX98357A SD pin mute control via libgpiod.

MAX98357A SD LOW = shutdown/muted, HIGH = active (with a 10 kOhm pull-down to GND
on the current wiring, so the amp is muted until explicitly unmuted).
Uses libgpiod (gpiod Python bindings, 1.x or 2.x); sysfs GPIO is deprecated on JetPack 7.
Any failure raises AmpMuteUnavailable so the caller can log once and continue.
"""

from __future__ import annotations

import threading
from typing import Optional


class AmpMuteUnavailable(RuntimeError):
    """libgpiod missing, line invalid, or GPIO line could not be opened/driven."""


class AmpMute:
    """Drive the MAX98357A SD pin: LOW = shutdown/muted, HIGH = active."""

    def __init__(self, chip: str = "gpiochip0", line: int = -1,
                 active_high: bool = True):
        self.chip_name = str(chip or "gpiochip0").strip()
        if not self.chip_name:
            self.chip_name = "gpiochip0"
        try:
            self.line_offset = int(line)
        except Exception as exc:
            raise AmpMuteUnavailable(f"invalid AMP_SD_LINE={line!r}: {exc}") from exc
        if self.line_offset < 0:
            raise AmpMuteUnavailable(
                f"AMP_SD_LINE is not configured ({line!r}); resolve header pin 16 "
                "line with gpioinfo / Jetson.GPIO pin data before enabling amp mute"
            )
        self.active_high = bool(active_high)
        self._lock = threading.RLock()
        self._line = None
        self._chip = None
        self._req = None
        self._api: Optional[str] = None
        self._active: Optional[bool] = None
        self._closed = False

        try:
            import gpiod  # type: ignore
        except Exception as exc:
            raise AmpMuteUnavailable(f"gpiod not available: {exc}") from exc

        muted_val = self._electrical(False)
        try:
            if hasattr(gpiod, "LINE_REQ_DIR_OUT"):  # libgpiod 1.x
                how = (
                    gpiod.Chip.OPEN_BY_PATH
                    if self.chip_name.startswith("/")
                    else getattr(gpiod.Chip, "OPEN_BY_NAME", 0)
                )
                chip_obj = gpiod.Chip(self.chip_name, how)
                self._chip = chip_obj
                ln = chip_obj.get_line(self.line_offset)
                self._line = ln
                self._api = "v1"
                try:
                    ln.request("golova_amp", gpiod.LINE_REQ_DIR_OUT, default_val=muted_val)
                except TypeError:
                    ln.request("golova_amp", gpiod.LINE_REQ_DIR_OUT, default_vals=[muted_val])
                ln.set_value(muted_val)
            elif hasattr(gpiod, "LineSettings"):  # libgpiod 2.x
                path = self.chip_name if self.chip_name.startswith("/") else f"/dev/{self.chip_name}"
                chip_obj = gpiod.Chip(path)
                self._chip = chip_obj
                self._api = "v2"
                from gpiod import line as gline  # type: ignore
                val = gline.Value.ACTIVE if muted_val else gline.Value.INACTIVE
                settings = gpiod.LineSettings(direction=gline.Direction.OUTPUT, output_value=val)
                req = chip_obj.request_lines(consumer="golova_amp", config={self.line_offset: settings})
                self._req = req
                req.set_value(self.line_offset, val)
            else:
                raise RuntimeError("unsupported gpiod API (need libgpiod 1.x or 2.x bindings)")
        except Exception as exc:
            self._cleanup_partial()
            raise AmpMuteUnavailable(
                f"cannot open {self.chip_name} line {self.line_offset}: {exc}"
            ) from exc
        self._active = False  # construction drove the line to muted

    def _electrical(self, active: bool) -> int:
        if self.active_high:
            return 1 if active else 0
        return 0 if active else 1

    def _write(self, value: int) -> None:
        with self._lock:
            if self._closed:
                raise AmpMuteUnavailable("amp mute GPIO line is closed")
            if self._api == "v1":
                self._line.set_value(int(value))
            elif self._api == "v2":
                from gpiod import line as gline  # type: ignore
                val = gline.Value.ACTIVE if value else gline.Value.INACTIVE
                self._req.set_value(self.line_offset, val)
            else:
                raise AmpMuteUnavailable("amp mute GPIO line is not open")

    def _drive(self, active: bool) -> None:
        with self._lock:
            if self._closed:
                return
            if self._active is active:
                return
            value = self._electrical(active)
            try:
                self._write(value)
            except AmpMuteUnavailable:
                raise
            except Exception as exc:
                raise AmpMuteUnavailable(
                    f"failed to drive {self.chip_name} line {self.line_offset}: {exc}"
                ) from exc
            self._active = active

    def mute(self) -> None:
        """Drive SD to the muted/shutdown state (idempotent)."""
        self._drive(False)

    def unmute(self) -> None:
        """Drive SD to the active state (idempotent)."""
        self._drive(True)

    @property
    def is_active(self) -> Optional[bool]:
        return self._active

    def _cleanup_partial(self) -> None:
        if self._line is not None:
            try:
                self._line.release()
            except Exception:
                pass
            self._line = None
        if self._req is not None:
            try:
                self._req.release()
            except Exception:
                pass
            self._req = None
        if self._chip is not None:
            try:
                self._chip.close()
            except Exception:
                pass
            self._chip = None

    def close(self) -> None:
        """Release the GPIO line and close the chip (idempotent)."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._cleanup_partial()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False
