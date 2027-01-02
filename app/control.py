# SPDX-FileCopyrightText: Copyright (c) 2023-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Allow-listed control plane for the Golova Web UI.

No arbitrary shell commands or paths: only camera presets, VLM profiles,
mic gain and Piper voices from static allow-lists, plus four root-helper
verbs (restart-bot, restart-vlm, reboot, shutdown) spawned detached via sudo -n.
"""

from __future__ import annotations

import math
import os
import subprocess
import threading
from pathlib import Path
from typing import Any, Callable, Optional

from app.camera import CAMERA_PRESETS, CAMERA_PRESET_ORDER
from app.pipeline import PipelineState
from app.piper_tts_client import scan_voices, voice_label
from app.prompts import list_prompt_packs
from app.runtime_settings import (
    MIC_GAIN_MAX,
    MIC_GAIN_MIN,
    MIC_GAIN_STEP,
    VLM_PROFILE_IDS,
    normalize_vlm_profile,
)

VLM_PROFILES: dict[str, dict[str, str]] = {
    "qwen": {
        "label": "Qwen3-VL-2B (direct Russian)",
        "unit": "qwen3vl-2b",
        "model_name": "Qwen3-VL-2B",
    },
    "qwen35": {
        "label": "Qwen3.5-2B (direct Russian)",
        "unit": "qwen35-2b",
        "model_name": "Qwen3.5-2B",
    },
    "qwen35-4b": {
        "label": "Qwen3.5-4B (direct Russian)",
        "unit": "qwen35-4b",
        "model_name": "Qwen3.5-4B",
    },
    "lfm3": {
        "label": "LFM3-VL-2B (direct Russian)",
        "unit": "lfm3-vl-2b",
        "model_name": "LFM3-VL-2B",
    },
    "cosmos": {
        "label": "Cosmos-Reason2-2B (EN→RU sandwich)",
        "unit": "cosmos-llama",
        "model_name": "Cosmos-Reason2-2B",
    },
}
DEFAULT_HELPER_PATH = "/usr/local/bin/golova-control"


class ControlError(Exception):
    """HTTP-mapped control-plane failure."""

    def __init__(self, status_code: int, message: str, **extra: Any):
        super().__init__(message)
        self.status_code = int(status_code)
        self.message = str(message)
        self.extra = extra


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def detect_active_vlm_profile(runner: Optional[Callable] = None) -> Optional[str]:
    """Detect active VLM profile from systemd units (never trust JSON only)."""
    run = runner or subprocess.run
    for profile in VLM_PROFILE_IDS:
        unit = VLM_PROFILES[profile]["unit"]
        try:
            res = run(
                ["systemctl", "is-active", unit],
                capture_output=True,
                text=True,
                timeout=3.0,
                check=False,
            )
            out = (getattr(res, "stdout", "") or "").strip()
            if getattr(res, "returncode", 1) == 0 and out == "active":
                return profile
        except Exception:
            continue
    return None


def switch_vlm_with_rollback(
    profile: str,
    previous: Optional[str],
    run_helper: Callable[[list[str]], Any],
    health_check: Callable[[], bool],
) -> tuple[bool, Optional[str]]:
    """Run a VLM switch helper; roll back once if health check fails.

    Used by the root helper worker and unit tests. run_helper receives the
    helper argv after the helper path, e.g. ["restart-vlm", "qwen35"].
    """
    if profile not in VLM_PROFILES:
        raise ValueError(f"unknown VLM profile: {profile!r}")
    try:
        run_helper(["restart-vlm", profile])
    except Exception as exc:
        return False, f"helper failed: {exc}"
    if health_check():
        return True, None
    if previous and previous in VLM_PROFILES and previous != profile:
        try:
            run_helper(["restart-vlm", previous])
        except Exception as exc:
            return False, f"switch health check failed; rollback helper error: {exc}"
        return False, f"switch health check failed; rolled back to {previous}"
    return False, "switch health check failed (no rollback target)"


class ControlPlane:
    """Runtime control methods shared by HTTP endpoints and the UI."""

    def __init__(
        self,
        broadcaster: Any,
        settings: Any,
        camera: Any = None,
        tts: Any = None,
        state_machine: Any = None,
        *,
        voices_dir: Optional[Path] = None,
        helper_path: Optional[str] = None,
        dry_run: Optional[bool] = None,
    ):
        self.broadcaster = broadcaster
        self.settings = settings
        self.camera = camera
        self.tts = tts
        self.state_machine = state_machine
        self.voices_dir = Path(voices_dir) if voices_dir is not None else None
        self.helper_path = str(helper_path or os.getenv("GOLOVA_CONTROL_HELPER", DEFAULT_HELPER_PATH))
        self._dry_run_override = dry_run
        self.last_helper_command: Optional[list[str]] = None
        self._lock = threading.RLock()

    @property
    def dry_run(self) -> bool:
        if self._dry_run_override is not None:
            return bool(self._dry_run_override)
        return _env_flag("GOLOVA_CONTROL_DRY_RUN", False)

    def helper_available(self) -> bool:
        if self.dry_run:
            return True
        p = Path(self.helper_path)
        return p.is_file() and os.access(p, os.X_OK)

    def _pipeline_busy(self) -> bool:
        sm = self.state_machine
        if sm is None:
            return False
        st = getattr(sm, "state", None)
        if st is None:
            return False
        if st == PipelineState.IDLE:
            return False
        if isinstance(st, str) and st.strip().upper() == "IDLE":
            return False
        return True

    def _state_str(self) -> str:
        sm = self.state_machine
        st = getattr(sm, "state", None) if sm is not None else None
        if hasattr(st, "value"):
            return str(st.value)
        return str(st) if st is not None else "IDLE"

    def _broadcast_info(self) -> None:
        if not self.broadcaster:
            return
        try:
            payload = self.broadcaster.get_info_payload()
            if payload:
                self.broadcaster.send(payload)
        except Exception:
            pass

    def _spawn_helper(self, args: list[str]) -> None:
        if not self.helper_available():
            raise ControlError(501, "control helper not installed")
        cmd = ["sudo", "-n", self.helper_path] + list(args)
        self.last_helper_command = cmd
        if self.dry_run:
            return
        try:
            subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
                close_fds=True,
                env=os.environ.copy(),
            )
        except Exception as exc:
            raise ControlError(500, f"control helper failed to start: {exc}")

    # ── camera ────────────────────────────────────────────────
    def camera_presets_list(self) -> list[dict[str, Any]]:
        current = self.settings.get("camera_preset")
        out = []
        for pid in CAMERA_PRESET_ORDER:
            p = CAMERA_PRESETS[pid]
            out.append({
                "id": pid,
                "label": p["label"],
                "sensor_mode": p["sensor_mode"],
                "capture_w": p["capture_w"],
                "capture_h": p["capture_h"],
                "sensor_fps": p["sensor_fps"],
                "out_w": p["out_w"],
                "out_h": p["out_h"],
                "recommended": bool(p.get("recommended")),
                "current": pid == current,
                "active": pid == current,
            })
        return out

    def camera_presets_payload(self) -> dict[str, Any]:
        presets = self.camera_presets_list()
        current = self.settings.get("camera_preset")
        return {"ok": True, "presets": presets, "current": current}

    def apply_camera(self, preset: Any) -> dict[str, Any]:
        if not isinstance(preset, str) or preset not in CAMERA_PRESETS:
            raise ControlError(400, f"unknown camera preset: {preset!r}")
        with self._lock:
            if self._pipeline_busy():
                raise ControlError(409, "Finish the current turn first")
            if self.camera is None:
                raise ControlError(501, "camera control unavailable")
            p = CAMERA_PRESETS[preset]
            try:
                ok = self.camera.reconfigure(
                    p["sensor_mode"], p["capture_w"], p["capture_h"],
                    p["sensor_fps"], p["out_w"], p["out_h"],
                )
            except Exception as exc:
                raise ControlError(500, f"camera reconfigure failed: {exc}")
            if not ok:
                err = getattr(self.camera, "last_error", "") or "camera failed to open requested mode"
                raise ControlError(500, f"camera reconfigure failed: {err}")
            self.settings.set("camera_preset", preset)
            self._broadcast_info()
            return {"ok": True, "message": f"Camera: {p['label']}", "state": self.control_state()}

    # ── VLM ───────────────────────────────────────────────────
    def active_vlm_profile(self) -> str:
        detected = detect_active_vlm_profile()
        if detected:
            return detected
        try:
            stored = self.settings.get("vlm_profile")
            if stored in VLM_PROFILES:
                return stored
        except Exception:
            pass
        return "qwen"

    def vlm_profiles_list(self) -> list[dict[str, Any]]:
        active = self.active_vlm_profile()
        return [
            {
                "id": pid,
                "label": info["label"],
                "active": pid == active,
                "model_name": info["model_name"],
            }
            for pid, info in VLM_PROFILES.items()
        ]

    def vlm_profiles_payload(self) -> dict[str, Any]:
        return {"ok": True, "profiles": self.vlm_profiles_list(), "active": self.active_vlm_profile()}

    def switch_vlm(self, profile: Any) -> dict[str, Any]:
        if not isinstance(profile, str) or profile not in VLM_PROFILES:
            raise ControlError(400, f"unknown VLM profile: {profile!r}", allowed=list(VLM_PROFILES))
        with self._lock:
            if self._pipeline_busy():
                raise ControlError(409, "Finish the current turn first")
            previous = self.active_vlm_profile()
            self._spawn_helper(["restart-vlm", profile])
            try:
                self.settings.set("vlm_profile", profile)
            except Exception:
                pass
            self._broadcast_info()
            return {
                "ok": True,
                "action": "switch_vlm",
                "profile": profile,
                "previous": previous,
                "message": f"Switching VLM to {VLM_PROFILES[profile]['label']}; voice service will restart",
                "state": self.control_state(),
            }

    # ── persona prompt packs ─────────────────────────────────
    def persona_packs_list(self) -> list[dict[str, Any]]:
        return list_prompt_packs(self.settings)

    def persona_packs_payload(self) -> dict[str, Any]:
        packs = self.persona_packs_list()
        active = next((p.get("name") for p in packs if p.get("active")), None)
        return {"ok": True, "packs": packs, "active": active}

    def switch_persona(self, pack: Any) -> dict[str, Any]:
        if not isinstance(pack, str) or not pack.strip():
            raise ControlError(400, "pack must be a non-empty string")
        wanted = pack.strip()
        packs = self.persona_packs_list()
        info = next(
            (p for p in packs if p.get("name") == wanted or p.get("id") == wanted),
            None,
        )
        if info is None:
            raise ControlError(
                400,
                f"unknown persona pack: {wanted!r}",
                allowed=[p.get("name") for p in packs],
            )
        with self._lock:
            if self._pipeline_busy():
                raise ControlError(409, "Finish the current turn first")
            if not self.helper_available():
                raise ControlError(501, "control helper not installed")
            previous = next((p.get("name") for p in packs if p.get("active")), None)
            rel = f"prompts/{info['id']}.json"
            try:
                prev_setting = self.settings.get("prompt_pack")
            except Exception:
                prev_setting = None
            self.settings.set("prompt_pack", rel)
            try:
                self._spawn_helper(["restart-bot"])
            except Exception:
                if prev_setting is not None:
                    try:
                        self.settings.set("prompt_pack", prev_setting)
                    except Exception:
                        pass
                raise
            self._broadcast_info()
            return {
                "ok": True,
                "action": "switch_persona",
                "pack": info.get("name"),
                "previous": previous,
                "message": f"Switching persona to {info.get('name')}; voice service will restart",
                "state": self.control_state(),
            }

    # ── restart / reboot ─────────────────────────────────────
    def restart_bot(self) -> dict[str, Any]:
        with self._lock:
            self._spawn_helper(["restart-bot"])
            return {
                "ok": True,
                "action": "restart_bot",
                "message": "Restarting voice service",
                "state": self.control_state(),
            }

    def reboot(self, confirm: Any) -> dict[str, Any]:
        if confirm != "REBOOT":
            raise ControlError(400, 'reboot requires {"confirm": "REBOOT"}')
        with self._lock:
            self._spawn_helper(["reboot"])
            return {
                "ok": True,
                "action": "reboot",
                "message": "Jetson is rebooting",
                "state": self.control_state(),
            }

    def shutdown(self, confirm: Any) -> dict[str, Any]:
        if confirm != "SHUTDOWN":
            raise ControlError(400, 'shutdown requires {"confirm": "SHUTDOWN"}')
        with self._lock:
            self._spawn_helper(["shutdown"])
            return {
                "ok": True,
                "action": "shutdown",
                "message": "Jetson is shutting down",
                "state": self.control_state(),
            }

    # ── mic gain ─────────────────────────────────────────────
    def audio_settings_payload(self) -> dict[str, Any]:
        return {
            "ok": True,
            "mic_gain": float(self.settings.get("mic_gain")),
            "min": MIC_GAIN_MIN,
            "max": MIC_GAIN_MAX,
            "step": MIC_GAIN_STEP,
            "vad": {
                "engine": "Silero VAD",
                "gain_independent": True,
                "vad_gain": float(os.getenv("MIC_VAD_GAIN", "30.0")),
                "note": "Mic gain applies to the STT utterance buffer; VAD uses a fixed 30x normalized path so gain changes do not retune speech detection.",
            },
        }

    def set_mic_gain(self, gain: Any) -> dict[str, Any]:
        if isinstance(gain, bool) or not isinstance(gain, (int, float)):
            raise ControlError(400, "gain must be a number")
        f = float(gain)
        if not math.isfinite(f):
            raise ControlError(400, "gain must be finite")
        if f < MIC_GAIN_MIN or f > MIC_GAIN_MAX:
            raise ControlError(400, f"gain must be within {MIC_GAIN_MIN}-{MIC_GAIN_MAX}")
        value = round(f / MIC_GAIN_STEP) * MIC_GAIN_STEP
        with self._lock:
            new_val = self.settings.set("mic_gain", value)
            self._broadcast_info()
            return {
                "ok": True,
                "message": f"Mic gain ×{float(new_val):.1f}",
                "mic_gain": float(new_val),
                "state": self.control_state(),
            }

    # ── TTS voices ───────────────────────────────────────────
    def tts_voices_payload(self) -> dict[str, Any]:
        if getattr(self.tts, "provider", "") == "silero-onnx":
            from app.silero_tts_client import silero_speakers
            voices = silero_speakers()
        else:
            voices = scan_voices(self.voices_dir)
        by_id = {v["id"]: v for v in voices}
        configured = self.settings.get("tts_voice")
        active = None
        if by_id.get(configured, {}).get("available"):
            active = configured
        else:
            tts_voice = getattr(self.tts, "voice", None)
            if tts_voice in by_id and by_id[tts_voice].get("available"):
                active = tts_voice
            else:
                for v in voices:
                    if v.get("available"):
                        active = v["id"]
                        break
        out = []
        for v in voices:
            entry = dict(v)
            entry["active"] = (v["id"] == active)
            out.append(entry)
        return {"ok": True, "voices": out, "active": active}

    def set_tts_voice(self, voice: Any) -> dict[str, Any]:
        if not isinstance(voice, str) or not voice.strip():
            raise ControlError(400, "voice must be a non-empty string")
        voice = voice.strip()
        payload = self.tts_voices_payload()
        info = {v["id"]: v for v in payload["voices"]}.get(voice)
        if info is None:
            raise ControlError(400, f"unknown TTS voice: {voice!r}")
        if not info.get("available"):
            raise ControlError(400, f"TTS voice unavailable: {voice!r}")
        with self._lock:
            if self._pipeline_busy():
                raise ControlError(409, "Finish the current answer before changing voice")
            if self.tts is None:
                raise ControlError(501, "TTS is not enabled")
            try:
                ok = self.tts.set_voice(voice)
            except Exception as exc:
                raise ControlError(500, f"voice switch failed: {exc}")
            if not ok:
                raise ControlError(500, f"voice switch failed: {voice}")
            self.settings.set("tts_voice", voice)
            self._broadcast_info()
            return {
                "ok": True,
                "message": "Voice: " + (voice if getattr(self.tts, "provider", "") == "silero-onnx" else voice_label(voice)),
                "voice": voice,
                "state": self.control_state(),
            }

    # ── aggregate state ──────────────────────────────────────
    def control_state(self) -> dict[str, Any]:
        active_vlm = self.active_vlm_profile()
        voices_payload = self.tts_voices_payload()
        return {
            "ok": True,
            "settings": self.settings.snapshot(),
            "pipeline_state": self._state_str(),
            "camera": {
                "preset": self.settings.get("camera_preset"),
                "presets": self.camera_presets_list(),
            },
            "vlm": {
                "profile": active_vlm,
                "profiles": self.vlm_profiles_list(),
            },
            "persona": self.persona_packs_payload(),
            "tts": {
                "voice": voices_payload["active"],
                "voices": voices_payload["voices"],
            },
            "audio": self.audio_settings_payload(),
            "capabilities": {
                "control_helper": self.helper_available(),
                "dry_run": self.dry_run,
                "control_token_required": bool((os.getenv("GOLOVA_CONTROL_TOKEN", "") or "").strip()),
            },
        }
