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

"""Camera — CSI IMX219 (GStreamer/Argus) or USB webcam capture with a shared
latest frame and VLM ring buffer.

The background thread owns hardware reads and publishes frames into a
timestamped ring buffer. Consumers such as the web UI, face detector, and VLM
capture use the latest buffered frame instead of competing for VideoCapture.
The public interface stays the same: `get_frame()` returns a BGR NumPy frame
at `width` x `height` (default 640x480).
"""

import base64
import glob
import os
import threading
import time
from collections import deque
from typing import Optional

import cv2
import numpy as np

CSI_SOURCE_ALIASES = ("csi", "gst", "gstreamer", "imx219")
USB_SOURCE_ALIASES = ("usb", "v4l2", "webcam")

# IMX219 sensor modes matched to output aspect ratio (output width stays 640
# so face-width ratio thresholds remain valid). Order is UI order.
CAMERA_PRESETS = {
    "1080p30_16x9_640x360": {
        "label": "16:9 — 1920×1080@30 → 640×360",
        "sensor_mode": 2, "capture_w": 1920, "capture_h": 1080,
        "sensor_fps": 30, "out_w": 640, "out_h": 360, "recommended": False,
    },
    "1232p30_4x3_640x480": {
        "label": "4:3 — 1640×1232@30 → 640×480 (recommended)",
        "sensor_mode": 3, "capture_w": 1640, "capture_h": 1232,
        "sensor_fps": 30, "out_w": 640, "out_h": 480, "recommended": True,
    },
    "720p30_16x9_640x360": {
        "label": "16:9 — 1280×720@30 → 640×360",
        "sensor_mode": 4, "capture_w": 1280, "capture_h": 720,
        "sensor_fps": 30, "out_w": 640, "out_h": 360, "recommended": False,
    },
    "2464p21_4x3_640x480": {
        "label": "4:3 — 3280×2464@21 → 640×480 (full sensor, slower)",
        "sensor_mode": 0, "capture_w": 3280, "capture_h": 2464,
        "sensor_fps": 21, "out_w": 640, "out_h": 480, "recommended": False,
    },
}
CAMERA_PRESET_ORDER = tuple(CAMERA_PRESETS.keys())


def camera_preset_from_env() -> str:
    """Resolve a camera preset from env fields (CAMERA_PRESET or legacy capture env)."""
    explicit = (os.getenv("CAMERA_PRESET", "") or "").strip()
    if explicit in CAMERA_PRESETS:
        return explicit
    try:
        w = _env_int("CAMERA_CAPTURE_WIDTH", 1920)
        h = _env_int("CAMERA_CAPTURE_HEIGHT", 1080)
        fps = _env_int("CAMERA_SENSOR_FPS", 30)
        mode_raw = (os.getenv("CAMERA_SENSOR_MODE", "") or "").strip()
        out_w = _env_int("CAMERA_OUTPUT_WIDTH", 0)
        out_h = _env_int("CAMERA_OUTPUT_HEIGHT", 0)
    except Exception:
        return "1232p30_4x3_640x480"
    for pid, p in CAMERA_PRESETS.items():
        if p["capture_w"] != w or p["capture_h"] != h or p["sensor_fps"] != fps:
            continue
        if mode_raw:
            try:
                if int(mode_raw) != p["sensor_mode"]:
                    continue
            except ValueError:
                pass
        if out_w and out_w != p["out_w"]:
            continue
        if out_h and out_h != p["out_h"]:
            continue
        return pid
    return "1232p30_4x3_640x480"


def csi_plugin_available() -> bool:
    """True when the NVIDIA Argus GStreamer source plugin is installed."""
    return bool(glob.glob("/usr/lib/*/gstreamer-1.0/libgstnvarguscamerasrc.so"))


def build_csi_pipeline(
    sensor_id: int = 0,
    width: int = 1920,
    height: int = 1080,
    fps: int = 30,
    sensor_mode: Optional[str] = None,
    out_width: Optional[int] = 640,
    out_height: Optional[int] = 360,
) -> str:
    """GStreamer pipeline for the IMX219 exposed by Argus.

    With a single-camera overlay (IMX219-A on CAM0 or IMX219-C on CAM1), Argus
    enumerates the sensor as sensor-id=0. Default capture is 1920x1080@30
    (sensor mode 2, full 16:9 view); nvvidconv scales on VIC to 640x360 BGRx
    (VIC cannot output BGR directly). Skipping CPU videoconvert cuts main
    process CPU by ~3x vs 720p60 + videoconvert, and capture_fps=10 keeps the
    UI smooth. The 4-channel BGRx frame is sliced to BGR in Camera.
    """
    src = f"nvarguscamerasrc sensor-id={int(sensor_id)}"
    if sensor_mode not in (None, ""):
        src += f" sensor_mode={int(sensor_mode)}"
    if out_width and out_height:
        out_caps = (
            f"video/x-raw, format=BGRx, width={int(out_width)}, height={int(out_height)} ! "
        )
    else:
        out_caps = "video/x-raw, format=BGRx ! "
    return (
        f"{src} ! "
        f"video/x-raw(memory:NVMM), width={int(width)}, height={int(height)}, "
        f"framerate={int(fps)}/1 ! "
        "nvvidconv ! "
        f"{out_caps}"
        "appsink drop=true max-buffers=1"
    )


def fit_frame(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    """Center-crop to the target aspect ratio, then resize to width x height."""
    h, w = frame.shape[:2]
    if w == width and h == height:
        return frame
    target_aspect = width / float(height)
    src_aspect = w / float(h)
    if src_aspect > target_aspect * 1.005:
        new_w = max(1, int(round(h * target_aspect)))
        x0 = (w - new_w) // 2
        frame = frame[:, x0:x0 + new_w]
    elif src_aspect < target_aspect / 1.005:
        new_h = max(1, int(round(w / target_aspect)))
        y0 = (h - new_h) // 2
        frame = frame[y0:y0 + new_h, :]
    if frame.shape[1] != width or frame.shape[0] != height:
        frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    return frame


def _env_int(name: str, default: int) -> int:
    raw = (os.getenv(name, "") or "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default

try:
    from reachy_mini.media.camera_utils import find_camera
    from reachy_mini.media.camera_constants import CameraResolution
    from reachy_mini.media.camera_utils import scale_intrinsics
    HAS_REACHY_CAM = True
except ImportError:
    HAS_REACHY_CAM = False

MAX_SPEECH_SECS = 16
PRE_SPEECH_SECS = 0.5


class Camera:
    """CSI IMX219 GStreamer capture (default auto on Jetson) with USB V4L2
    fallback, a background capture thread and timestamped ring buffer sized
    to cover the maximum speech duration plus lookback."""

    def __init__(
        self,
        device: int = 0,
        width: int = 640,
        height: int = 360,
        jpeg_quality: int = 80,
        capture_fps: float = 10.0,
        preset: Optional[str] = None,
    ):
        self.device = device
        self.width = width
        self.height = height
        self.jpeg_quality = jpeg_quality
        self.capture_fps = capture_fps
        # Camera source: auto (CSI IMX219 then USB/V4L2 fallback), csi/gst/imx219
        # (force CSI GStreamer), usb/v4l2/webcam (force old V4L2 path).
        self.source = (os.getenv("CAMERA_SOURCE", "auto") or "auto").strip().lower()
        self.sensor_id = _env_int("CAMERA_SENSOR_ID", 0)
        self.sensor_mode = (os.getenv("CAMERA_SENSOR_MODE", "") or "").strip() or None
        self._sensor_width = _env_int("CAMERA_CAPTURE_WIDTH", 1920)
        self._sensor_height = _env_int("CAMERA_CAPTURE_HEIGHT", 1080)
        self._sensor_fps = _env_int("CAMERA_SENSOR_FPS", 30)
        self._pipeline_override = (os.getenv("CAMERA_PIPELINE", "") or "").strip() or None
        if preset and preset in CAMERA_PRESETS:
            self._apply_preset_fields(CAMERA_PRESETS[preset])
        self.preset_id: Optional[str] = preset if preset in CAMERA_PRESETS else None
        self.last_error: str = ""
        self._reconfig_lock = threading.RLock()
        self.backend: Optional[str] = None
        self._native_size: Optional[tuple[int, int]] = None
        self._cap: Optional[cv2.VideoCapture] = None
        self.camera_specs = None
        self.camera_K: Optional[np.ndarray] = None
        self.camera_D: Optional[np.ndarray] = None
        self._cap_lock = threading.Lock()
        # Reachy's camera can ignore the requested 640x480 mode and return
        # 1920x1080 BGR frames. Keeping a 16.5 second raw ring at 10 FPS would
        # retain about 979 MiB. Preserve the temporal window as JPEG bytes and
        # keep only the newest frame raw for face tracking.
        self._ring: deque[tuple[float, bytes]] = deque(
            maxlen=max(1, int(capture_fps * (MAX_SPEECH_SECS + PRE_SPEECH_SECS)))
        )
        self._latest: Optional[tuple[float, np.ndarray]] = None
        self._latest_jpeg: Optional[bytes] = None
        self._lock = threading.Lock()
        self._alive = False
        self._thread: Optional[threading.Thread] = None
        self._capture_gen: int = 0
        self._actual_fps: float = 0.0

    def _apply_preset_fields(self, p: dict) -> None:
        self.sensor_mode = str(p["sensor_mode"])
        self._sensor_width = int(p["capture_w"])
        self._sensor_height = int(p["capture_h"])
        self._sensor_fps = int(p["sensor_fps"])
        self.width = int(p["out_w"])
        self.height = int(p["out_h"])

    def csi_pipeline(self) -> str:
        if self._pipeline_override:
            return self._pipeline_override
        return build_csi_pipeline(
            sensor_id=self.sensor_id,
            width=self._sensor_width,
            height=self._sensor_height,
            fps=self._sensor_fps,
            sensor_mode=self.sensor_mode,
            out_width=self.width,
            out_height=self.height,
        )

    def _open_csi(self) -> bool:
        pipeline = self.csi_pipeline()
        try:
            cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
        except Exception as exc:
            print(f"[camera] CSI GStreamer error: {exc}", flush=True)
            return False
        if cap is None or not cap.isOpened():
            if cap is not None:
                cap.release()
            print(f"[camera] CSI GStreamer open failed: {pipeline}", flush=True)
            return False
        self._cap = cap
        self.backend = "gst"
        self.camera_specs = None
        self._set_camera_calibration(width=self.width, height=self.height)
        print(
            f"[camera] opened CSI GStreamer sensor-id={self.sensor_id} "
            f"capture={self._sensor_width}x{self._sensor_height}@{self._sensor_fps} "
            f"output={self.width}x{self.height}",
            flush=True,
        )
        return True

    def open(self) -> bool:
        if self._cap is not None and self._cap.isOpened():
            return True

        if self.source in CSI_SOURCE_ALIASES or self.source == "auto":
            if self.source != "auto" or csi_plugin_available():
                if self._open_csi():
                    return True
                if self.source != "auto":
                    return False

        if self.source in CSI_SOURCE_ALIASES:
            return False

        # Try Reachy Mini SDK camera detection first (finds correct device by USB VID/PID)
        if HAS_REACHY_CAM:
            try:
                cap, specs = find_camera()
                if cap is not None and cap.isOpened():
                    self._cap = cap
                    self.backend = "reachy"
                    self.camera_specs = specs
                    self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                    self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                    self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    self._sync_actual_frame_geometry()
                    return True
            except Exception:
                pass

        # Fallback: open by device index
        self._cap = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
        if not self._cap.isOpened():
            self._cap = cv2.VideoCapture(self.device)
        if not self._cap.isOpened():
            self._cap = None
            return False
        self.backend = "v4l2"
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._sync_actual_frame_geometry()
        return True

    def _sync_actual_frame_geometry(self) -> None:
        """Record the mode accepted by the camera and calibrate for that mode."""
        if self._cap is None:
            return
        actual_width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if actual_width > 0:
            self.width = actual_width
        if actual_height > 0:
            self.height = actual_height
        self._set_camera_calibration(width=self.width, height=self.height)

    def _set_camera_calibration(self, *, width: int, height: int) -> None:
        """Scale SDK camera intrinsics to the frame size used by OpenCV."""
        specs = self.camera_specs
        if specs is None:
            return
        self.camera_D = specs.D
        try:
            # The SDK calibration is stored against the native calibration
            # frame. This mirrors reachy_mini.media.camera_base.CameraBase.
            original_size = (
                CameraResolution.R3840x2592at30fps.value[0],
                CameraResolution.R3840x2592at30fps.value[1],
            )
            self.camera_K = scale_intrinsics(
                specs.K,
                original_size,
                (width, height),
                crop_scale=1.0,
            )
        except Exception:
            self.camera_K = specs.K

    def start(self) -> bool:
        """Open the camera and start the background capture thread."""
        if not self.open():
            return False
        self._start_thread()
        return True

    def _capture_loop(self, gen: Optional[int] = None):
        interval = 1.0 / self.capture_fps
        t_last = 0.0
        n_frames = 0
        t_start = time.monotonic()
        while self._alive and (gen is None or gen == self._capture_gen):
            now = time.monotonic()
            sleep_for = interval - (now - t_last)
            if sleep_for > 0:
                time.sleep(sleep_for)
            t_last = time.monotonic()
            if gen is not None and gen != self._capture_gen:
                break

            cap = self._cap
            if cap is None or not cap.isOpened():
                break
            with self._cap_lock:
                ret, frame = cap.read()
            if gen is not None and gen != self._capture_gen:
                break
            if not ret:
                continue
            if frame.ndim == 3 and frame.shape[2] == 4:
                frame = np.ascontiguousarray(frame[:, :, :3])
            native_h, native_w = frame.shape[:2]
            self._native_size = (int(native_w), int(native_h))
            frame = fit_frame(frame, self.width, self.height)
            t_frame = time.monotonic()
            jpg = self._encode_frame_bytes(frame)
            with self._lock:
                self._latest = (t_frame, frame)
                self._latest_jpeg = jpg
                if jpg is not None:
                    self._ring.append((t_frame, jpg))
            n_frames += 1
            elapsed = time.monotonic() - t_start
            if elapsed > 0:
                self._actual_fps = n_frames / elapsed

    def _encode_frame_bytes(self, frame: np.ndarray) -> Optional[bytes]:
        ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
        if not ok:
            return None
        return jpg.tobytes()

    def _encode_frame(self, frame: np.ndarray) -> Optional[str]:
        jpg = self._encode_frame_bytes(frame)
        if jpg is None:
            return None
        return base64.b64encode(jpg).decode("ascii")

    @staticmethod
    def _base64_jpeg(jpg: bytes) -> str:
        return base64.b64encode(jpg).decode("ascii")

    def get_speech_frames(
        self,
        speech_start: float,
        speech_end: float,
        max_frames: int = 3,
    ) -> list[str]:
        """Return frames from the speech window [speech_start, speech_end].

        When max_frames == 1, returns the most recent frame (best context).
        When max_frames > 1, evenly samples across the window including
        PRE_SPEECH_SECS lookback for temporal context.
        If no frame falls in the window, falls back to the newest ring frame
        (or latest JPEG), which can be newer than speech_end.
        """
        if max_frames > 1:
            window_start = speech_start - PRE_SPEECH_SECS
        else:
            window_start = speech_start

        with self._lock:
            candidates = [(t, jpg) for t, jpg in self._ring
                          if window_start <= t <= speech_end]

        if not candidates:
            with self._lock:
                if self._ring:
                    candidates = [(self._ring[-1][0], self._ring[-1][1])]
                elif self._latest_jpeg is not None:
                    candidates = [(speech_end, self._latest_jpeg)]
                else:
                    return []

        if max_frames == 1:
            selected = [candidates[-1][1]]
        elif len(candidates) <= max_frames:
            selected = [jpg for _, jpg in candidates]
        else:
            step = len(candidates) / max_frames
            selected = [candidates[int(i * step)][1] for i in range(max_frames)]

        return [self._base64_jpeg(jpg) for jpg in selected]

    def capture_single(self) -> Optional[str]:
        """Grab the latest frame from the ring buffer."""
        with self._lock:
            jpg = self._latest_jpeg
        return self._base64_jpeg(jpg) if jpg is not None else None

    def latest_raw(self, *, copy: bool = True) -> Optional[np.ndarray]:
        """Return the newest raw BGR frame captured by the background thread."""
        with self._lock:
            if self._latest is None:
                return None
            _, frame = self._latest
            return frame.copy() if copy else frame

    def get_frame(self) -> Optional[np.ndarray]:
        """Newest raw BGR frame for recognition/presence consumers."""
        return self.latest_raw()

    def read_live(self) -> Optional[str]:
        """Encode the latest buffered frame for live UI/VLM consumers."""
        with self._lock:
            jpg = self._latest_jpeg
        return self._base64_jpeg(jpg) if jpg is not None else None

    def read_raw_live(self) -> Optional[np.ndarray]:
        """Return the latest raw BGR frame.

        Kept for compatibility with existing tracking/diagnostic callers.
        Hardware reads are owned by the background capture thread.
        """
        return self.latest_raw()

    @property
    def buffer_count(self) -> int:
        with self._lock:
            return len(self._ring)

    @property
    def actual_fps(self) -> float:
        return self._actual_fps

    @property
    def native_size(self) -> Optional[tuple[int, int]]:
        return self._native_size

    def health_check(self) -> bool:
        return self._cap is not None and self._cap.isOpened() and self._alive

    def _stop_thread_and_cap(self) -> None:
        self._alive = False
        self._capture_gen = getattr(self, "_capture_gen", 0) + 1
        th = self._thread
        if th is not None and th is not threading.current_thread():
            th.join(timeout=3.0)
        self._thread = None
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
        with self._lock:
            self._ring.clear()
            self._latest = None
            self._latest_jpeg = None
        self.backend = None
        self._native_size = None
        self.camera_specs = None
        self.camera_K = None
        self.camera_D = None

    def _start_thread(self) -> None:
        self._capture_gen = getattr(self, "_capture_gen", 0) + 1
        gen = self._capture_gen
        self._alive = True
        self._thread = threading.Thread(target=self._capture_loop, args=(gen,), daemon=True)
        self._thread.start()

    def _wait_first_frame(self, timeout: float = 5.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._lock:
                if self._latest is not None:
                    return True
            time.sleep(0.05)
        return False

    def reconfigure(self, sensor_mode: int, capture_w: int, capture_h: int,
                    sensor_fps: int, out_w: int, out_h: int) -> bool:
        """Hot-switch IMX219 sensor mode/resolution and restart the capture thread.

        Returns True after a first frame arrives. On any failure the previous
        parameters are restored, the old pipeline reopened and False returned.
        """
        with self._reconfig_lock:
            self.last_error = ""
            old = {
                "sensor_mode": self.sensor_mode,
                "_sensor_width": self._sensor_width,
                "_sensor_height": self._sensor_height,
                "_sensor_fps": self._sensor_fps,
                "width": self.width,
                "height": self.height,
                "source": self.source,
                "preset_id": self.preset_id,
            }
            old_backend = self.backend
            self._stop_thread_and_cap()
            self.sensor_mode = str(int(sensor_mode))
            self._sensor_width = int(capture_w)
            self._sensor_height = int(capture_h)
            self._sensor_fps = int(sensor_fps)
            self.width = int(out_w)
            self.height = int(out_h)
            self.source = "csi"
            self.preset_id = None
            ok = False
            try:
                ok = self._open_csi()
            except Exception as exc:
                self.last_error = f"open failed: {exc}"
                ok = False
            if ok:
                self._start_thread()
                if self._wait_first_frame(5.0):
                    return True
                self.last_error = "camera reopened but no frame arrived within 5s"
            elif not self.last_error:
                self.last_error = "failed to open CSI pipeline for requested camera mode"
            # restore previous mode
            self._stop_thread_and_cap()
            self.sensor_mode = old["sensor_mode"]
            self._sensor_width = old["_sensor_width"]
            self._sensor_height = old["_sensor_height"]
            self._sensor_fps = old["_sensor_fps"]
            self.width = old["width"]
            self.height = old["height"]
            self.source = "csi" if old_backend == "gst" else old["source"]
            self.preset_id = old["preset_id"]
            try:
                if self.open():
                    self._start_thread()
                    self._wait_first_frame(3.0)
            except Exception as exc:
                print(f"[camera] restore after failed reconfigure error: {exc}", flush=True)
            return False

    def close(self):
        self._alive = False
        if self._thread is not None:
            self._thread.join(timeout=2)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self.backend = None
        self._native_size = None
        self.camera_specs = None
        self.camera_K = None
        self.camera_D = None
        self._ring.clear()
        self._latest = None
        self._latest_jpeg = None
