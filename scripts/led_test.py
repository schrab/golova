#!/usr/bin/env python3
"""Standalone WS2812B status ring test CLI (no bot pipeline needed).

Examples:
  python3 scripts/led_test.py --pattern rainbow
  python3 scripts/led_test.py --pattern chase --seconds 5
  python3 scripts/led_test.py --state IDLE --seconds 5
  python3 scripts/led_test.py --state THINKING --seconds 3
  python3 scripts/led_test.py --brightness 0.5 --state SPEAKING
"""

import argparse
import colorsys
import math
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from app.leds import (
    LED_STATES,
    LedsUnavailable,
    StatusLed,
    Ws2812Spi,
    _scale_color,
)


def _rainbow_frame(count):
    out = []
    for i in range(count):
        r, g, b = colorsys.hsv_to_rgb((i / max(1, count)) % 1.0, 1.0, 1.0)
        out.append((int(round(r * 255)), int(round(g * 255)), int(round(b * 255))))
    return out


def _run_pattern(args):
    spi = Ws2812Spi(
        args.bus, args.dev, args.count,
        brightness=args.brightness,
        color_order=args.color_order,
        gamma=args.gamma,
    )
    count = args.count
    try:
        if args.pattern == "rainbow":
            print(f"[led_test] rainbow count={count} brightness={args.brightness} order={args.color_order}", flush=True)
            spi.show(_rainbow_frame(count))
            time.sleep(max(0.0, args.seconds))
        elif args.pattern == "chase":
            print(f"[led_test] chase count={count} brightness={args.brightness} order={args.color_order}", flush=True)
            t0 = time.monotonic()
            fps = max(1, args.fps)
            period = 1.0 / fps
            while time.monotonic() - t0 < max(0.0, args.seconds):
                t = time.monotonic() - t0
                head = int((t / 0.9) * count) % count
                frame = [(0, 0, 0)] * count
                frame[head] = (255, 255, 255)
                for k in (1, 2):
                    if count > k:
                        frame[(head - k) % count] = _scale_color((255, 255, 255), 0.55 ** k)
                spi.show(frame)
                sleep_for = period - ((time.monotonic() - t0) % period)
                if sleep_for > 0:
                    time.sleep(sleep_for)
    finally:
        try:
            spi.show([(0, 0, 0)] * count)
        except Exception:
            pass
        spi.close()


def _run_state(args):
    led = StatusLed(
        args.bus, args.dev, args.count,
        brightness=args.brightness,
        fps=args.fps,
        color_order=args.color_order,
        gamma=args.gamma,
    )
    print(f"[led_test] state={args.state} seconds={args.seconds} brightness={args.brightness} count={args.count}", flush=True)
    led.start()
    led.set_state(args.state)
    if args.state == "HEARING":
        led.set_audio_level(0.6)
    try:
        time.sleep(max(0.0, args.seconds))
    finally:
        led.set_state("OFF")
        led.stop()


def main():
    p = argparse.ArgumentParser(description="WS2812B status LED ring test")
    p.add_argument("--pattern", choices=("rainbow", "chase"), default=None)
    p.add_argument("--state", choices=sorted(LED_STATES), default=None)
    p.add_argument("--seconds", type=float, default=5.0)
    p.add_argument("--brightness", type=float, default=0.25)
    p.add_argument("--count", type=int, default=8)
    p.add_argument("--bus", type=int, default=0)
    p.add_argument("--dev", type=int, default=0)
    p.add_argument("--fps", type=int, default=50)
    p.add_argument("--color-order", default="GRB")
    p.add_argument("--gamma", type=float, default=2.2)
    args = p.parse_args()
    if args.pattern is None and args.state is None:
        args.state = "IDLE"
    try:
        if args.pattern:
            _run_pattern(args)
        else:
            _run_state(args)
    except LedsUnavailable as exc:
        print(f"[led_test] unavailable: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
