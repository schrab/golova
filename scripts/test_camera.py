#!/usr/bin/env python3
"""Offline tests for Camera CSI/GStreamer selection and 640x480 output."""

import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import app.camera as cam_mod


class FakeGstCap:
    def __init__(self, frame, opened=True):
        self.frame = frame
        self.opened = opened
        self.released = False

    def isOpened(self):
        return self.opened

    def read(self):
        if not self.opened:
            return False, None
        return True, self.frame.copy()

    def set(self, *args):
        return True

    def get(self, prop):
        if prop == cam_mod.cv2.CAP_PROP_FRAME_WIDTH:
            return self.frame.shape[1]
        if prop == cam_mod.cv2.CAP_PROP_FRAME_HEIGHT:
            return self.frame.shape[0]
        return 0

    def release(self):
        self.released = True


class FakeV4l2Cap:
    def __init__(self, width=640, height=480):
        self.width = width
        self.height = height
        self.released = False

    def isOpened(self):
        return True

    def read(self):
        return True, np.zeros((self.height, self.width, 3), dtype=np.uint8)

    def set(self, *args):
        return True

    def get(self, prop):
        if prop == cam_mod.cv2.CAP_PROP_FRAME_WIDTH:
            return self.width
        if prop == cam_mod.cv2.CAP_PROP_FRAME_HEIGHT:
            return self.height
        return 0

    def release(self):
        self.released = True


def with_env(values, fn):
    old = {k: os.environ.get(k) for k in values}
    try:
        for k, v in values.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        return fn()
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_pipeline_string():
    p = cam_mod.build_csi_pipeline()
    assert p.startswith("nvarguscamerasrc sensor-id=0 ! "), p
    assert "video/x-raw(memory:NVMM), width=1920, height=1080, framerate=30/1" in p, p
    assert "nvvidconv ! video/x-raw, format=BGRx, width=640, height=360 ! appsink drop=true max-buffers=1" in p, p
    p2 = cam_mod.build_csi_pipeline(sensor_id=1, width=1920, height=1080, fps=30, sensor_mode="4")
    assert "nvarguscamerasrc sensor-id=1 sensor_mode=4" in p2, p2
    assert "width=1920, height=1080" in p2, p2


def test_csi_open_and_downscale():
    frame = np.zeros((360, 640, 4), dtype=np.uint8)
    frame[..., :3] = 77
    calls = []

    def fake_vc(src, backend=None):
        calls.append((src, backend))
        return FakeGstCap(frame)

    old_vc = cam_mod.cv2.VideoCapture
    cam_mod.cv2.VideoCapture = fake_vc
    try:
        def run():
            cam = cam_mod.Camera(width=640, height=360, capture_fps=30)
            assert cam.open() is True
            assert cam.backend == "gst", cam.backend
            assert len(calls) == 1 and calls[0][1] == cam_mod.cv2.CAP_GSTREAMER, calls
            assert calls[0][0] == cam_mod.build_csi_pipeline(), calls[0][0]
            assert cam.start() is True
            deadline = time.time() + 2.0
            raw = None
            while time.time() < deadline:
                raw = cam.get_frame()
                if raw is not None:
                    break
                time.sleep(0.02)
            native = cam.native_size
            cam.close()
            assert raw is not None, "no frame captured"
            assert raw.shape == (360, 640, 3), raw.shape
            assert int(raw.mean()) == 77, int(raw.mean())
            assert native == (640, 360), native
            assert cam.backend is None
        return with_env({"CAMERA_SOURCE": "csi"}, run)
    finally:
        cam_mod.cv2.VideoCapture = old_vc


def test_fit_frame_aspect():
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[:, :160] = 255
    frame[:, -160:] = 255
    out = cam_mod.fit_frame(frame, 640, 480)
    assert out.shape == (480, 640, 3), out.shape
    assert float(out[:, 0].mean()) < 10 and float(out[:, -1].mean()) < 10
    small = cam_mod.fit_frame(frame, 320, 240)
    assert small.shape == (240, 320, 3), small.shape


def test_forced_usb_skips_csi():
    calls = []

    def fake_vc(src, backend=None):
        calls.append((src, backend))
        if isinstance(src, str):
            return FakeGstCap(None, opened=False)
        return FakeV4l2Cap()

    old_vc = cam_mod.cv2.VideoCapture
    old_reachy = cam_mod.HAS_REACHY_CAM
    cam_mod.cv2.VideoCapture = fake_vc
    cam_mod.HAS_REACHY_CAM = False
    try:
        def run():
            cam = cam_mod.Camera(width=640, height=480)
            assert cam.open() is True
            assert cam.backend == "v4l2", cam.backend
            assert len(calls) == 1 and not isinstance(calls[0][0], str), calls
            cam.close()
        return with_env({"CAMERA_SOURCE": "usb"}, run)
    finally:
        cam_mod.cv2.VideoCapture = old_vc
        cam_mod.HAS_REACHY_CAM = old_reachy


def test_auto_falls_back_to_v4l2_when_csi_fails():
    calls = []

    def fake_vc(src, backend=None):
        calls.append((src, backend))
        if isinstance(src, str):
            return FakeGstCap(None, opened=False)
        return FakeV4l2Cap()

    old_vc = cam_mod.cv2.VideoCapture
    old_reachy = cam_mod.HAS_REACHY_CAM
    old_plugin = cam_mod.csi_plugin_available
    cam_mod.cv2.VideoCapture = fake_vc
    cam_mod.HAS_REACHY_CAM = False
    cam_mod.csi_plugin_available = lambda: True
    try:
        def run():
            cam = cam_mod.Camera(width=640, height=480)
            assert cam.open() is True
            assert cam.backend == "v4l2", cam.backend
            assert len(calls) == 2, calls
            assert calls[0][1] == cam_mod.cv2.CAP_GSTREAMER, calls[0]
            assert not isinstance(calls[1][0], str), calls[1]
            cam.close()
        return with_env({"CAMERA_SOURCE": "auto"}, run)
    finally:
        cam_mod.cv2.VideoCapture = old_vc
        cam_mod.HAS_REACHY_CAM = old_reachy
        cam_mod.csi_plugin_available = old_plugin


def main():
    test_pipeline_string()
    test_csi_open_and_downscale()
    test_fit_frame_aspect()
    test_forced_usb_skips_csi()
    test_auto_falls_back_to_v4l2_when_csi_fails()
    print("PASS test_camera (5 cases)")


if __name__ == "__main__":
    main()
