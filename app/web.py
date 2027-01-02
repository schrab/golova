# SPDX-FileCopyrightText: Copyright (c) 2023-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Web UI — lightweight FastAPI server with WebSocket broadcasting.

Provides a Broadcaster class for thread-safe message delivery from the
pipeline thread to all connected browser clients, and a FastAPI app
that serves the single-page frontend and a WebSocket endpoint.

WebSocket message types (unchanged, except the optional `interrupted` field):

  transcript  {type, text, translated?, stt_time?, duration?, ts?, time?}
  token       {type, text, ts?, time?}
  done        {type, ttft, vlm_time, tokens, en?, ru?, stt_time?, translate_time?, ts?, time?,
               first_ru_time?, error?}
              Barge-in adds `"interrupted": true` to `done` when speech during
              THINKING/SPEAKING cancelled the turn. Partial `en`/`ru` reflect what
              was generated so far; tokens already sent stay rendered in the UI
              (no new tokens follow the barge-in). Normal completion omits the field.
  vad_state, ptt_state, speaker_state, info, frame  (UI/status push payloads)
"""

import asyncio
import json
import os
import platform
import re
import threading
import time
from pathlib import Path
from typing import Callable, Optional

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

STATIC_DIR = Path(__file__).parent.parent / "static"


def platform_names() -> tuple[str, str]:
    """Return (short, full) platform name from the Jetson device tree."""
    full = ""
    try:
        full = Path("/proc/device-tree/model").read_bytes().decode("utf-8", "replace").strip("\x00 ").strip()
    except Exception:
        full = ""
    if not full:
        full = platform.platform()
    short = full
    for key in ("Orin Nano", "Orin NX", "Orin AGX", "Xavier NX", "Xavier AGX", "TX2", "Nano"):
        if key.lower() in full.lower():
            short = f"Jetson {key}"
            break
    else:
        short = full[:40]
    return short, full


def _gpu_pct() -> Optional[float]:
    """Jetson GPU load from sysfs (0..1000 -> 0..100%); None when unavailable."""
    for path in ("/sys/devices/platform/gpu.0/load", "/sys/devices/gpu.0/load"):
        try:
            raw = float(Path(path).read_text().strip())
            return round(max(0.0, min(100.0, raw / 10.0)), 1)
        except Exception:
            continue
    return None


def _read_cpu_temp_c() -> Optional[float]:
    """CPU temperature in Celsius from Jetson thermal_zone sysfs."""
    try:
        temps = {}
        for zone in Path("/sys/class/thermal").glob("thermal_zone*"):
            try:
                name = (zone / "type").read_text().strip()
                temps[name] = float((zone / "temp").read_text().strip()) / 1000.0
            except Exception:
                continue
        for key in ("cpu-thermal", "tj-thermal", "soc0-thermal", "soc1-thermal", "gpu-thermal"):
            if key in temps:
                return round(temps[key], 1)
    except Exception:
        pass
    return None


def _read_power_w() -> Optional[float]:
    """VDD_IN board power in watts from the INA3221 hwmon (in1 mV * curr1 mA / 1e6)."""
    try:
        for hw in sorted(Path("/sys/class/hwmon").glob("hwmon*")):
            try:
                if (hw / "name").read_text().strip().lower() != "ina3221":
                    continue
            except Exception:
                continue
            for idx in range(1, 4):
                try:
                    label = (hw / f"in{idx}_label").read_text().strip().upper()
                    if label != "VDD_IN":
                        continue
                    volts = float((hw / f"in{idx}_input").read_text().strip()) / 1000.0
                    amps = float((hw / f"curr{idx}_input").read_text().strip()) / 1000.0
                    return round(volts * amps, 2)
                except Exception:
                    continue
    except Exception:
        pass
    return None


def _nvpmodel_info() -> dict:
    """Current nvpmodel power mode, supported mode names and nominal limit (W)."""
    modes: list[str] = []
    names: dict[int, str] = {}
    try:
        for line in Path("/etc/nvpmodel.conf").read_text(encoding="utf-8", errors="replace").splitlines():
            m = re.match(r"\s*<\s*POWER_MODEL\s+ID=(\d+)\s+NAME=([^>\s]+)", line)
            if m:
                mid = int(m.group(1))
                name = m.group(2).strip()
                names[mid] = name
                modes.append(name)
    except Exception:
        pass
    current_id = None
    try:
        m = re.search(r"pmode:(\d+)", Path("/var/lib/nvpmodel/status").read_text())
        if m:
            current_id = int(m.group(1))
    except Exception:
        pass
    mode = names.get(current_id) if current_id is not None else None
    limit_w = None
    if mode:
        m = re.match(r"(\d+(?:\.\d+)?)\s*W", mode, re.IGNORECASE)
        if m:
            limit_w = float(m.group(1))
        elif "MAXN" in mode.upper():
            limit_w = 25.0
    return {
        "name": mode,
        "id": current_id,
        "modes": modes,
        "limit_w": limit_w,
    }


def _ram_usage_mb() -> tuple[int, int]:
    total_kb = avail_kb = None
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemTotal:"):
                total_kb = int(line.split()[1])
            elif line.startswith("MemAvailable:"):
                avail_kb = int(line.split()[1])
            if total_kb is not None and avail_kb is not None:
                break
    except Exception:
        pass
    if not total_kb or avail_kb is None:
        return 0, 0
    total_mb = int(round(total_kb / 1024.0))
    used_mb = int(round((total_kb - avail_kb) / 1024.0))
    return used_mb, total_mb


class SystemStats(threading.Thread):
    """Background CPU sampler + live RAM/GPU/platform snapshot for /stats."""

    def __init__(self):
        super().__init__(daemon=True, name="system-stats")
        self._lock = threading.Lock()
        self._prev_cpu: Optional[tuple[float, float]] = None
        self._cpu_pct = 0.0
        self._stop = threading.Event()
        self._first_sample = True
        self._sample_cpu()

    def _sample_cpu(self) -> None:
        try:
            parts = Path("/proc/stat").read_text().splitlines()[0].split()
            vals = [float(x) for x in parts[1:]]
            if len(vals) < 4:
                return
            idle = vals[3] + (vals[4] if len(vals) > 4 else 0.0)
            total = sum(vals)
            with self._lock:
                if self._prev_cpu is not None:
                    d_total = total - self._prev_cpu[1]
                    d_idle = idle - self._prev_cpu[0]
                    if d_total > 0:
                        self._cpu_pct = round(max(0.0, min(100.0, (d_total - d_idle) / d_total * 100.0)), 1)
                self._prev_cpu = (idle, total)
        except Exception:
            pass

    def run(self) -> None:
        while not self._stop.wait(1.0):
            self._sample_cpu()

    def snapshot(self) -> dict:
        with self._lock:
            cpu = self._cpu_pct
        used_mb, total_mb = _ram_usage_mb()
        short, full = platform_names()
        pm = _nvpmodel_info()
        return {
            "cpu_pct": cpu,
            "gpu_pct": _gpu_pct(),
            "ram_used_mb": used_mb,
            "ram_total_mb": total_mb,
            "cpu_temp_c": _read_cpu_temp_c(),
            "power_w": _read_power_w(),
            "power_mode": pm.get("name"),
            "power_mode_id": pm.get("id"),
            "power_modes": pm.get("modes") or [],
            "power_limit_w": pm.get("limit_w"),
            "platform": short,
            "platform_full": full,
        }


_SYSTEM_STATS: Optional[SystemStats] = None
_SYSTEM_STATS_LOCK = threading.Lock()


def get_system_stats() -> SystemStats:
    global _SYSTEM_STATS
    with _SYSTEM_STATS_LOCK:
        if _SYSTEM_STATS is None:
            _SYSTEM_STATS = SystemStats()
            _SYSTEM_STATS.start()
        return _SYSTEM_STATS


class Broadcaster:
    """Thread-safe fan-out from the synchronous pipeline to async WebSocket clients.

    Each connected client gets its own asyncio.Queue.  The pipeline calls
    send() from any thread; messages are routed into the event loop via
    call_soon_threadsafe.

    Also holds shared push-to-talk (PTT) state: set = unmuted / listening
    by default, cleared = muted. Any client can toggle via WebSocket.
    """

    def __init__(self):
        self._clients: dict[asyncio.Queue, None] = {}
        self._lock = threading.Lock()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._ptt = threading.Event()
        self._ptt.set()
        self._speaker_getter: Optional[Callable[[], dict]] = None
        self._speaker_setter: Optional[Callable[[str], dict]] = None
        self._speaker_volume_setter: Optional[Callable[[int], dict]] = None
        self._info_provider: Optional[Callable[[], dict]] = None
        self._vad_getter: Optional[Callable[[], str]] = None
        self._status_getter: Optional[Callable[[], str]] = None
        self._text_submitter: Optional[Callable[[str], tuple]] = None

    def set_loop(self, loop: asyncio.AbstractEventLoop):
        self._loop = loop

    def register(self, q: asyncio.Queue):
        with self._lock:
            self._clients[q] = None

    def unregister(self, q: asyncio.Queue):
        with self._lock:
            self._clients.pop(q, None)

    @property
    def client_count(self) -> int:
        with self._lock:
            return len(self._clients)

    @property
    def ptt_active(self) -> bool:
        return self._ptt.is_set()

    def set_ptt(self, active: bool):
        if active:
            self._ptt.set()
        else:
            self._ptt.clear()
        self.send({"type": "ptt_state", "active": active})

    def configure_speakers(
        self,
        getter: Callable[[], dict],
        setter: Callable[[str], dict],
        volume_setter: Optional[Callable[[int], dict]] = None,
    ):
        """Attach live speaker state, selection, and volume callbacks."""
        self._speaker_getter = getter
        self._speaker_setter = setter
        self._speaker_volume_setter = volume_setter

    def set_info_provider(self, provider: Callable[[], dict]):
        """Provide a fresh info message for every newly connected UI client."""
        self._info_provider = provider

    def get_info_payload(self) -> Optional[dict]:
        if not self._info_provider:
            return None
        try:
            return self._info_provider()
        except Exception as exc:
            return {"type": "info", "error": str(exc)}

    def configure_vad(self, getter: Callable[[], str]):
        self._vad_getter = getter

    def configure_status(self, getter: Callable[[], str]):
        self._status_getter = getter

    def configure_text_input(self, submitter: Callable[[str], tuple]):
        """Attach the text-chat queue submitter (see POST /api/chat/text)."""
        self._text_submitter = submitter

    def submit_text(self, text: str) -> tuple:
        """Queue a typed chat turn; returns (http_status, payload)."""
        if self._text_submitter is None:
            return 501, {"ok": False, "error": "text input not configured"}
        try:
            status, payload = self._text_submitter(text)
            return int(status), dict(payload)
        except Exception as exc:
            return 500, {"ok": False, "error": str(exc)}

    def get_status(self) -> Optional[str]:
        if not self._status_getter:
            return None
        try:
            return str(self._status_getter())
        except Exception:
            return None

    def get_vad_state(self) -> Optional[str]:
        if not self._vad_getter:
            return None
        try:
            return str(self._vad_getter())
        except Exception:
            return None

    def get_speaker_state(self) -> dict:
        if not self._speaker_getter:
            return {"type": "speaker_state", "speakers": [], "selected": None}
        try:
            return {"type": "speaker_state", **self._speaker_getter()}
        except Exception as exc:
            return {
                "type": "speaker_state",
                "speakers": [],
                "selected": None,
                "error": str(exc),
            }

    def select_speaker(self, sink_id: str):
        if not self._speaker_setter:
            state = {
                "speakers": [],
                "selected": None,
                "error": "Speaker routing is not initialized",
            }
        else:
            try:
                state = self._speaker_setter(sink_id)
            except Exception as exc:
                state = {**self.get_speaker_state(), "error": str(exc)}
                state.pop("type", None)
        self.send({"type": "speaker_state", **state})

    def set_speaker_volume(self, volume: int):
        if not self._speaker_volume_setter:
            state = {
                **self.get_speaker_state(),
                "error": "Speaker volume control is not initialized",
            }
            state.pop("type", None)
        else:
            try:
                state = self._speaker_volume_setter(volume)
            except Exception as exc:
                state = {**self.get_speaker_state(), "error": str(exc)}
                state.pop("type", None)
        self.send({"type": "speaker_state", **state})

    @staticmethod
    def _enqueue_latest(q: asyncio.Queue, msg: dict):
        """Keep a slow client's queue current without leaking payloads to logs."""
        try:
            q.put_nowait(msg)
            return
        except asyncio.QueueFull:
            pass

        # Camera frames are large and quickly become stale. Evict the oldest
        # queued *frame* to make room; never evict chat/status messages, and
        # drop an incoming frame rather than any queued chat message. This
        # also stops QueueFull escaping into the event-loop callback.
        dropped = False
        try:
            dq = q._queue  # asyncio.Queue internal deque (CPython)
            for item in list(dq):
                if isinstance(item, dict) and item.get("type") == "frame":
                    dq.remove(item)
                    dropped = True
                    break
        except Exception:
            dropped = False
        if not dropped:
            if isinstance(msg, dict) and msg.get("type") == "frame":
                return
            try:
                q.get_nowait()
            except asyncio.QueueEmpty:
                pass

        try:
            q.put_nowait(msg)
        except asyncio.QueueFull:
            pass

    _CHAT_TYPES = frozenset({"transcript", "token", "done"})

    def send(self, msg: dict):
        """Enqueue *msg* for every connected client (thread-safe)."""
        loop = self._loop
        if not loop:
            return
        # Chat messages carry a server timestamp for the WebUI bubbles:
        # ts = epoch seconds, time = local HH:MM:SS. Other types unchanged.
        if isinstance(msg, dict) and msg.get("type") in self._CHAT_TYPES and "ts" not in msg:
            now = time.time()
            msg = {
                **msg,
                "ts": now,
                "time": time.strftime("%H:%M:%S", time.localtime(now)),
            }
        with self._lock:
            for q in self._clients:
                try:
                    loop.call_soon_threadsafe(self._enqueue_latest, q, msg)
                except Exception:
                    pass


def create_app(broadcaster: Broadcaster, control: Optional[object] = None) -> FastAPI:
    app = FastAPI(title="Golova")

    @app.on_event("startup")
    async def _startup():
        broadcaster.set_loop(asyncio.get_event_loop())
        get_system_stats()

    @app.get("/stats")
    async def _stats():
        stats = get_system_stats().snapshot()
        vad = broadcaster.get_vad_state()
        if vad:
            stats["vad"] = vad
        stage = broadcaster.get_status()
        if stage:
            stats["stage"] = stage
        return JSONResponse(stats)

    @app.get("/")
    async def _index():
        path = STATIC_DIR / "index.html"
        if path.exists():
            return FileResponse(
                path, media_type="text/html",
                headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
            )
        return HTMLResponse("<h1>static/index.html not found</h1>", status_code=404)

    @app.websocket("/ws")
    async def _ws(ws: WebSocket):
        await ws.accept()
        q: asyncio.Queue = asyncio.Queue(maxsize=128)
        broadcaster.register(q)

        info = broadcaster.get_info_payload()
        if info:
            q.put_nowait(info)
        q.put_nowait({"type": "ptt_state", "active": broadcaster.ptt_active})
        stage = broadcaster.get_status()
        if stage:
            q.put_nowait({"type": "status", "stage": stage})
        q.put_nowait(broadcaster.get_speaker_state())

        async def _sender():
            try:
                while True:
                    msg = await q.get()
                    await ws.send_text(json.dumps(msg))
            except (WebSocketDisconnect, Exception):
                pass

        async def _receiver():
            try:
                while True:
                    data = await ws.receive_text()
                    try:
                        msg = json.loads(data)
                        if msg.get("type") == "ptt":
                            broadcaster.set_ptt(bool(msg.get("active", False)))
                        elif msg.get("type") == "set_speaker":
                            sink_id = msg.get("sink")
                            if isinstance(sink_id, str) and sink_id:
                                await asyncio.to_thread(
                                    broadcaster.select_speaker, sink_id,
                                )
                        elif msg.get("type") == "set_speaker_volume":
                            volume = msg.get("volume")
                            if (
                                isinstance(volume, (int, float))
                                and not isinstance(volume, bool)
                            ):
                                await asyncio.to_thread(
                                    broadcaster.set_speaker_volume, int(volume),
                                )
                    except (ValueError, KeyError):
                        pass
            except (WebSocketDisconnect, Exception):
                pass

        send_task = asyncio.ensure_future(_sender())
        recv_task = asyncio.ensure_future(_receiver())
        try:
            done, pending = await asyncio.wait(
                [send_task, recv_task],
                return_when=asyncio.FIRST_COMPLETED,
            )
            for task in pending:
                task.cancel()
        except Exception:
            send_task.cancel()
            recv_task.cancel()
        finally:
            broadcaster.unregister(q)


    # ── Control-plane HTTP API (allow-listed actions only) ─────────────
    import hmac as _hmac
    from app.control import ControlError

    def _api_error(status: int, message: str, **extra):
        body = {"ok": False, "error": str(message)}
        for k, v in extra.items():
            if k not in ("ok", "error") and v is not None:
                body[k] = v
        return JSONResponse(status_code=status, content=body)

    def _auth_ok(request: Request) -> bool:
        expected = (os.getenv("GOLOVA_CONTROL_TOKEN", "") or "").strip()
        if not expected:
            return True
        got = request.headers.get("x-control-token", "") or ""
        return _hmac.compare_digest(got, expected)

    async def _json_body(request: Request) -> dict:
        try:
            data = await request.json()
        except Exception:
            raise ControlError(400, "malformed JSON body")
        if not isinstance(data, dict):
            raise ControlError(400, "JSON object body required")
        return data

    def _no_control():
        return _api_error(501, "control plane not configured")

    @app.post("/api/chat/text")
    async def api_chat_text(request: Request):
        # Chat-testing text input: queues a typed turn into the same
        # pipeline path as a transcribed utterance (no STT/VAD involved).
        if not _auth_ok(request):
            return _api_error(403, "invalid or missing control token")
        try:
            data = await _json_body(request)
            text = data.get("text")
            if not isinstance(text, str) or not text.strip():
                return _api_error(400, "text required")
            text = text.strip()
            if len(text) > 1000:
                return _api_error(400, "text too long (max 1000 chars)")
            status, payload = await asyncio.to_thread(broadcaster.submit_text, text)
            return JSONResponse(status_code=status, content=payload)
        except ControlError as exc:
            return _api_error(exc.status_code, exc.message, **exc.extra)
        except Exception as exc:
            return _api_error(500, str(exc))

    @app.get("/api/control/state")
    async def api_control_state():
        if control is None:
            return _no_control()
        try:
            return JSONResponse(await asyncio.to_thread(control.control_state))
        except Exception as exc:
            return _api_error(500, str(exc))

    @app.get("/api/camera/presets")
    async def api_camera_presets():
        if control is None:
            return _no_control()
        try:
            return JSONResponse(await asyncio.to_thread(control.camera_presets_payload))
        except Exception as exc:
            return _api_error(500, str(exc))

    @app.post("/api/camera/apply")
    async def api_camera_apply(request: Request):
        if not _auth_ok(request):
            return _api_error(403, "invalid or missing control token")
        if control is None:
            return _no_control()
        try:
            data = await _json_body(request)
            result = await asyncio.to_thread(control.apply_camera, data.get("preset"))
            return JSONResponse(status_code=200, content=result)
        except ControlError as exc:
            return _api_error(exc.status_code, exc.message, **exc.extra)
        except Exception as exc:
            return _api_error(500, str(exc))

    @app.get("/api/vlm/profiles")
    async def api_vlm_profiles():
        if control is None:
            return _no_control()
        try:
            return JSONResponse(await asyncio.to_thread(control.vlm_profiles_payload))
        except Exception as exc:
            return _api_error(500, str(exc))

    @app.post("/api/vlm/switch")
    async def api_vlm_switch(request: Request):
        if not _auth_ok(request):
            return _api_error(403, "invalid or missing control token")
        if control is None:
            return _no_control()
        try:
            data = await _json_body(request)
            result = await asyncio.to_thread(control.switch_vlm, data.get("profile"))
            return JSONResponse(status_code=202, content=result)
        except ControlError as exc:
            return _api_error(exc.status_code, exc.message, **exc.extra)
        except Exception as exc:
            return _api_error(500, str(exc))

    @app.get("/api/persona/packs")
    async def api_persona_packs():
        if control is None:
            return _no_control()
        try:
            return JSONResponse(await asyncio.to_thread(control.persona_packs_payload))
        except Exception as exc:
            return _api_error(500, str(exc))

    @app.post("/api/persona/switch")
    async def api_persona_switch(request: Request):
        if not _auth_ok(request):
            return _api_error(403, "invalid or missing control token")
        if control is None:
            return _no_control()
        try:
            data = await _json_body(request)
            result = await asyncio.to_thread(control.switch_persona, data.get("pack"))
            return JSONResponse(status_code=202, content=result)
        except ControlError as exc:
            return _api_error(exc.status_code, exc.message, **exc.extra)
        except Exception as exc:
            return _api_error(500, str(exc))

    @app.post("/api/control/restart-bot")
    async def api_restart_bot(request: Request):
        if not _auth_ok(request):
            return _api_error(403, "invalid or missing control token")
        if control is None:
            return _no_control()
        try:
            result = await asyncio.to_thread(control.restart_bot)
            return JSONResponse(status_code=202, content=result)
        except ControlError as exc:
            return _api_error(exc.status_code, exc.message, **exc.extra)
        except Exception as exc:
            return _api_error(500, str(exc))

    @app.post("/api/control/reboot")
    async def api_reboot(request: Request):
        if not _auth_ok(request):
            return _api_error(403, "invalid or missing control token")
        if control is None:
            return _no_control()
        try:
            data = await _json_body(request)
            result = await asyncio.to_thread(control.reboot, data.get("confirm"))
            return JSONResponse(status_code=202, content=result)
        except ControlError as exc:
            return _api_error(exc.status_code, exc.message, **exc.extra)
        except Exception as exc:
            return _api_error(500, str(exc))

    @app.post("/api/control/shutdown")
    async def api_shutdown(request: Request):
        if not _auth_ok(request):
            return _api_error(403, "invalid or missing control token")
        if control is None:
            return _no_control()
        try:
            data = await _json_body(request)
            result = await asyncio.to_thread(control.shutdown, data.get("confirm"))
            return JSONResponse(status_code=202, content=result)
        except ControlError as exc:
            return _api_error(exc.status_code, exc.message, **exc.extra)
        except Exception as exc:
            return _api_error(500, str(exc))

    @app.get("/api/audio/settings")
    async def api_audio_settings():
        if control is None:
            return _no_control()
        try:
            return JSONResponse(await asyncio.to_thread(control.audio_settings_payload))
        except Exception as exc:
            return _api_error(500, str(exc))

    @app.post("/api/audio/mic-gain")
    async def api_mic_gain(request: Request):
        if not _auth_ok(request):
            return _api_error(403, "invalid or missing control token")
        if control is None:
            return _no_control()
        try:
            data = await _json_body(request)
            result = await asyncio.to_thread(control.set_mic_gain, data.get("gain"))
            return JSONResponse(status_code=200, content=result)
        except ControlError as exc:
            return _api_error(exc.status_code, exc.message, **exc.extra)
        except Exception as exc:
            return _api_error(500, str(exc))

    @app.get("/api/tts/voices")
    async def api_tts_voices():
        if control is None:
            return _no_control()
        try:
            return JSONResponse(await asyncio.to_thread(control.tts_voices_payload))
        except Exception as exc:
            return _api_error(500, str(exc))

    @app.post("/api/tts/voice")
    async def api_tts_voice(request: Request):
        if not _auth_ok(request):
            return _api_error(403, "invalid or missing control token")
        if control is None:
            return _no_control()
        try:
            data = await _json_body(request)
            result = await asyncio.to_thread(control.set_tts_voice, data.get("voice"))
            return JSONResponse(status_code=200, content=result)
        except ControlError as exc:
            return _api_error(exc.status_code, exc.message, **exc.extra)
        except Exception as exc:
            return _api_error(500, str(exc))

    return app


def start_web_server(
    broadcaster: Broadcaster,
    host: str = "0.0.0.0",
    port: int = 8090,
    control: Optional[object] = None,
) -> threading.Thread:
    """Start uvicorn in a daemon thread.  Returns immediately."""
    import uvicorn

    app = create_app(broadcaster, control=control)

    def _run():
        uvicorn.run(app, host=host, port=port, log_level="warning")

    t = threading.Thread(target=_run, daemon=True, name="web-server")
    t.start()
    return t
