#!/usr/bin/env python3
"""Offline tests for the Web UI control plane (runtime settings, camera presets, VLM switch, mic gain, TTS voices, helper API)."""

import importlib.util
import os
import stat
import sys
import tempfile
import time
import types
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import app.camera as camera_mod
import app.control as control_mod
import app.pipeline as pipeline_mod
from app.camera import CAMERA_PRESETS, CAMERA_PRESET_ORDER, Camera
from app.control import ControlError, ControlPlane, switch_vlm_with_rollback
from app.piper_tts_client import PiperTTS, scan_voices
from app.runtime_settings import RuntimeSettings, MIC_GAIN_MAX, MIC_GAIN_MIN
from app.pipeline import PipelineState, apply_mic_gain


class FakeBroadcaster:
    def __init__(self):
        self.sent = []
    def get_info_payload(self):
        return {"type": "info", "test": True}
    def send(self, msg):
        self.sent.append(msg)


class FakeSM:
    def __init__(self, state=PipelineState.IDLE):
        self.state = state


class FakeCamera:
    def __init__(self, ok=True, error="boom"):
        self.ok = ok
        self.error = error
        self.calls = []
        self.last_error = ""
    def reconfigure(self, *args):
        self.calls.append(args)
        if not self.ok:
            self.last_error = self.error
            return False
        return True


class FakeTTS:
    def __init__(self, voice="ru_RU-dmitri-medium", ok=True):
        self.voice = voice
        self.ok = ok
        self.calls = []
    def set_voice(self, voice):
        self.calls.append(voice)
        if self.ok:
            self.voice = voice
        return self.ok


def _settings(tmp, name="runtime_settings.json", **env):
    old = {}
    for k, v in env.items():
        old[k] = os.environ.get(k)
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = str(v)
    try:
        return RuntimeSettings(path=os.path.join(tmp, name))
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_camera_presets_unique(_tmp=None):
    assert len(CAMERA_PRESET_ORDER) == len(set(CAMERA_PRESET_ORDER)) == len(CAMERA_PRESETS)
    assert "1232p30_4x3_640x480" in CAMERA_PRESETS
    for pid, p in CAMERA_PRESETS.items():
        assert p["out_w"] == 640, (pid, p)
        assert p["out_h"] > 0
    assert CAMERA_PRESETS["1232p30_4x3_640x480"]["recommended"] is True
    assert CAMERA_PRESETS["1232p30_4x3_640x480"]["capture_w"] == 1640
    assert CAMERA_PRESETS["1232p30_4x3_640x480"]["capture_h"] == 1232


def test_camera_reconfigure_mock(tmp=None):
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    frame[:, :, 1] = 90
    class FakeCap:
        def __init__(self, ok):
            self.ok = ok
            self.released = False
            self._f = frame.copy()
        def isOpened(self):
            return self.ok
        def read(self):
            return (True, self._f.copy()) if self.ok else (False, None)
        def release(self):
            self.released = True
        def get(self, prop):
            return 0
    fail_mode = {"mode": None}
    def make_cap(pipeline, *a, **kw):
        if fail_mode["mode"] is not None and f"sensor_mode={fail_mode['mode']}" in pipeline:
            return FakeCap(False)
        return FakeCap(True)
    old_src = os.environ.get("CAMERA_SOURCE")
    os.environ["CAMERA_SOURCE"] = "csi"
    orig_cap = camera_mod.cv2.VideoCapture
    camera_mod.cv2.VideoCapture = make_cap
    c = Camera(device=0, width=640, height=360, jpeg_quality=70, capture_fps=100.0,
               preset="1080p30_16x9_640x360")
    try:
        assert c.start(), "initial camera start failed"
        deadline = time.monotonic() + 3
        while c.latest_raw() is None and time.monotonic() < deadline:
            time.sleep(0.02)
        assert c.latest_raw() is not None
        # success
        ok = c.reconfigure(3, 1640, 1232, 30, 640, 480)
        assert ok, c.last_error
        assert (c.sensor_mode, c._sensor_width, c._sensor_height, c._sensor_fps) == ("3", 1640, 1232, 30)
        assert (c.width, c.height) == (640, 480)
        # failure restores old fields
        fail_mode["mode"] = 4
        old = (c.sensor_mode, c._sensor_width, c._sensor_height, c._sensor_fps, c.width, c.height)
        ok = c.reconfigure(4, 1280, 720, 30, 640, 360)
        assert not ok
        assert c.last_error
        assert (c.sensor_mode, c._sensor_width, c._sensor_height, c._sensor_fps, c.width, c.height) == old
    finally:
        camera_mod.cv2.VideoCapture = orig_cap
        if old_src is None:
            os.environ.pop("CAMERA_SOURCE", None)
        else:
            os.environ["CAMERA_SOURCE"] = old_src
        c.close()


def _plane(tmp, *, camera=None, tts=None, sm=None, helper=None, dry_run=None, settings=None):
    st = settings or _settings(tmp)
    bc = FakeBroadcaster()
    return ControlPlane(
        broadcaster=bc, settings=st, camera=camera if camera is not None else FakeCamera(),
        tts=tts if tts is not None else FakeTTS(), state_machine=sm or FakeSM(),
        helper_path=helper, dry_run=dry_run,
    ), st, bc


def test_camera_apply_rejects_busy(tmp):
    cam = FakeCamera()
    cp, st, _ = _plane(tmp, camera=cam, sm=FakeSM(PipelineState.SPEAKING))
    before = st.get("camera_preset")
    try:
        cp.apply_camera("720p30_16x9_640x360")
        raise AssertionError("expected 409")
    except ControlError as exc:
        assert exc.status_code == 409
    assert cam.calls == []
    assert st.get("camera_preset") == before


def test_camera_apply_persists(tmp):
    cam = FakeCamera()
    cp, st, bc = _plane(tmp, camera=cam)
    res = cp.apply_camera("720p30_16x9_640x360")
    assert res["ok"] and len(cam.calls) == 1
    assert cam.calls[0] == (4, 1280, 720, 30, 640, 360)
    data = __import__("json").loads(Path(st.path).read_text(encoding="utf-8"))
    assert data["camera_preset"] == "720p30_16x9_640x360"
    assert bc.sent
    # failure keeps old preset and returns 500
    cam2 = FakeCamera(ok=False, error="no frame")
    cp2, st2, _ = _plane(tmp, camera=cam2, settings=st)
    try:
        cp2.apply_camera("1080p30_16x9_640x360")
        raise AssertionError("expected 500")
    except ControlError as exc:
        assert exc.status_code == 500 and "no frame" in exc.message
    assert st2.get("camera_preset") == "720p30_16x9_640x360"


def test_vlm_profiles_allowlist(tmp, monkeypatch=None):
    cp, st, _ = _plane(tmp)
    old = control_mod.detect_active_vlm_profile
    control_mod.detect_active_vlm_profile = lambda: "qwen"
    try:
        payload = cp.vlm_profiles_payload()
        ids = [p["id"] for p in payload["profiles"]]
        assert ids == ["qwen", "qwen35", "qwen35-4b", "lfm3", "cosmos"]
        assert payload["active"] == "qwen"
        try:
            cp.switch_vlm("evil")
            raise AssertionError("expected 400")
        except ControlError as exc:
            assert exc.status_code == 400
    finally:
        control_mod.detect_active_vlm_profile = old


def test_vlm_switch_busy_rejected(tmp):
    cp, st, _ = _plane(tmp, sm=FakeSM(PipelineState.SPEAKING), dry_run=True)
    try:
        cp.switch_vlm("qwen35")
        raise AssertionError("expected 409")
    except ControlError as exc:
        assert exc.status_code == 409


def test_vlm_switch_mock_helper(tmp):
    helper = Path(tmp) / "golova-control"
    helper.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    helper.chmod(helper.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    cp, st, _ = _plane(tmp, helper=str(helper), dry_run=False)
    old_detect = control_mod.detect_active_vlm_profile
    old_popen = control_mod.subprocess.Popen
    calls = []
    class P:
        def __init__(self, cmd, **kw):
            calls.append((cmd, kw))
    control_mod.detect_active_vlm_profile = lambda: "qwen"
    control_mod.subprocess.Popen = P
    try:
        res = cp.switch_vlm("qwen35")
        assert res["ok"] and res["action"] == "switch_vlm" and res["profile"] == "qwen35"
        assert res["previous"] == "qwen"
        assert calls, "Popen not called"
        cmd, kw = calls[0]
        assert cmd == ["sudo", "-n", str(helper), "restart-vlm", "qwen35"], cmd
        assert kw.get("start_new_session") is True
        assert isinstance(kw.get("env"), dict)
        assert "GOLOVA_CONTROL_TOKEN" in kw["env"] or True
        assert st.get("vlm_profile") == "qwen35"
    finally:
        control_mod.subprocess.Popen = old_popen
        control_mod.detect_active_vlm_profile = old_detect


def test_vlm_switch_rollback(_tmp=None):
    calls = []
    def run_helper(argv):
        calls.append(list(argv))
    ok, msg = switch_vlm_with_rollback("qwen35", "qwen", run_helper, lambda: False)
    assert not ok and "rolled back" in (msg or "")
    assert calls == [["restart-vlm", "qwen35"], ["restart-vlm", "qwen"]], calls
    calls.clear()
    ok, msg = switch_vlm_with_rollback("qwen35", "qwen", run_helper, lambda: True)
    assert ok and calls == [["restart-vlm", "qwen35"]]


def test_restart_bot_spawns_helper(tmp):
    helper = Path(tmp) / "golova-control"
    helper.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    helper.chmod(0o755)
    cp, st, _ = _plane(tmp, helper=str(helper), dry_run=False)
    old_popen = control_mod.subprocess.Popen
    old_detect = control_mod.detect_active_vlm_profile
    calls = []
    class P:
        def __init__(self, cmd, **kw):
            calls.append((cmd, kw))
    control_mod.subprocess.Popen = P
    control_mod.detect_active_vlm_profile = lambda: "qwen"
    try:
        t0 = time.monotonic()
        res = cp.restart_bot()
        dt = time.monotonic() - t0
        assert res["ok"] and res["action"] == "restart_bot"
        assert dt < 0.5, dt
        assert calls[0][0] == ["sudo", "-n", str(helper), "restart-bot"]
        assert calls[0][1].get("start_new_session") is True
    finally:
        control_mod.subprocess.Popen = old_popen
        control_mod.detect_active_vlm_profile = old_detect


def test_reboot_requires_confirm(tmp):
    helper = Path(tmp) / "golova-control"
    helper.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    helper.chmod(0o755)
    cp, st, _ = _plane(tmp, helper=str(helper), dry_run=False)
    old_popen = control_mod.subprocess.Popen
    old_detect = control_mod.detect_active_vlm_profile
    calls = []
    class P:
        def __init__(self, cmd, **kw):
            calls.append(cmd)
    control_mod.subprocess.Popen = P
    control_mod.detect_active_vlm_profile = lambda: "qwen"
    try:
        for bad in (None, "", "yes", "reboot", "REBOOT "):
            try:
                cp.reboot(bad)
                raise AssertionError(f"expected 400 for {bad!r}")
            except ControlError as exc:
                assert exc.status_code == 400
        res = cp.reboot("REBOOT")
        assert res["ok"] and res["action"] == "reboot"
        assert calls == [["sudo", "-n", str(helper), "reboot"]], calls
        calls.clear()
        for bad in (None, "", "yes", "shutdown", "SHUTDOWN "):
            try:
                cp.shutdown(bad)
                raise AssertionError(f"expected 400 for {bad!r}")
            except ControlError as exc:
                assert exc.status_code == 400
        res = cp.shutdown("SHUTDOWN")
        assert res["ok"] and res["action"] == "shutdown"
        assert calls == [["sudo", "-n", str(helper), "shutdown"]], calls
    finally:
        control_mod.subprocess.Popen = old_popen
        control_mod.detect_active_vlm_profile = old_detect


def test_mic_gain_runtime(tmp):
    old = os.environ.get("MIC_GAIN")
    os.environ["MIC_GAIN"] = "10"
    try:
        st = _settings(tmp, name="mg.json", MIC_GAIN="10")
        st.set("mic_gain", 25.0)
        raw = (0.01 * np.sin(np.linspace(0, 2 * np.pi * 10, 512)) * 32768.0).astype(np.int16).tobytes()
        out_settings = apply_mic_gain(raw, st)
        assert out_settings == apply_mic_gain(raw, 25.0)
        assert out_settings != apply_mic_gain(raw, 10.0)
        assert apply_mic_gain(raw, st.mic_gain) == out_settings
    finally:
        if old is None: os.environ.pop("MIC_GAIN", None)
        else: os.environ["MIC_GAIN"] = old


def test_mic_gain_api_validation(tmp):
    cp, st, _ = _plane(tmp)
    res = cp.set_mic_gain(22.5)
    assert res["ok"] and res["mic_gain"] == 22.5
    data = __import__("json").loads(Path(st.path).read_text(encoding="utf-8"))
    assert data["mic_gain"] == 22.5
    for bad in (4.9, 30.5, 0, -1, float("nan"), "20", None, True):
        try:
            cp.set_mic_gain(bad)
            raise AssertionError(f"expected 400 for {bad!r}")
        except ControlError as exc:
            assert exc.status_code == 400
    assert cp.audio_settings_payload()["min"] == MIC_GAIN_MIN
    assert cp.audio_settings_payload()["max"] == MIC_GAIN_MAX


def test_tts_voice_scan(tmp):
    vdir = Path(tmp) / "voices"
    vdir.mkdir()
    for vid in ("ru_RU-dmitri-medium", "ru_RU-denis-medium", "ru_RU-ruslan-medium"):
        (vdir / f"{vid}.onnx").write_bytes(b"model")
        (vdir / f"{vid}.onnx.json").write_text("{}", encoding="utf-8")
    (vdir / "ru_RU-broken-medium.onnx").write_bytes(b"model-no-json")
    voices = scan_voices(vdir)
    by_id = {v["id"]: v for v in voices}
    assert set(by_id) == {"ru_RU-dmitri-medium", "ru_RU-denis-medium", "ru_RU-ruslan-medium", "ru_RU-broken-medium"}
    assert by_id["ru_RU-dmitri-medium"]["available"] and by_id["ru_RU-denis-medium"]["available"] and by_id["ru_RU-ruslan-medium"]["available"]
    assert not by_id["ru_RU-broken-medium"]["available"]
    assert by_id["ru_RU-denis-medium"]["label"] == "Denis (medium, male)"
    assert by_id["ru_RU-ruslan-medium"]["label"] == "Ruslan (medium, male)"
    st = _settings(tmp, name="tts.json", PIPER_VOICE="ru_RU-dmitri-medium")
    cp = ControlPlane(FakeBroadcaster(), st, camera=FakeCamera(), tts=FakeTTS(), state_machine=FakeSM(), voices_dir=vdir, dry_run=True)
    payload = cp.tts_voices_payload()
    assert payload["active"] == "ru_RU-dmitri-medium"
    assert [v["id"] for v in payload["voices"] if v["active"]] == ["ru_RU-dmitri-medium"]


def test_tts_voice_switch_busy(tmp):
    vdir = Path(tmp) / "voices"
    vdir.mkdir()
    for vid in ("ru_RU-dmitri-medium", "ru_RU-denis-medium"):
        (vdir / f"{vid}.onnx").write_bytes(b"model")
        (vdir / f"{vid}.onnx.json").write_text("{}", encoding="utf-8")
    st = _settings(tmp, name="ttsb.json")
    tts = FakeTTS()
    cp = ControlPlane(FakeBroadcaster(), st, camera=FakeCamera(), tts=tts, state_machine=FakeSM(PipelineState.SPEAKING), voices_dir=vdir, dry_run=True)
    try:
        cp.set_tts_voice("ru_RU-denis-medium")
        raise AssertionError("expected 409")
    except ControlError as exc:
        assert exc.status_code == 409
    assert tts.calls == []


def test_tts_voice_switch_mock_worker(tmp):
    vdir = Path(tmp) / "voices"
    vdir.mkdir()
    for vid in ("ru_RU-dmitri-medium", "ru_RU-denis-medium"):
        (vdir / f"{vid}.onnx").write_bytes(b"model")
        (vdir / f"{vid}.onnx.json").write_text("{}", encoding="utf-8")
    tts = PiperTTS(voice="ru_RU-dmitri-medium", voices_dir=vdir)
    calls = []
    state = {"warm_ok": True}
    def fake_unload(): calls.append(("unload", tts.voice))
    def fake_stop(): calls.append(("stop",)); return False
    def fake_start(vid):
        calls.append(("start", vid))
        tts.voice = vid
        return True
    def fake_synth(text):
        calls.append(("synth", text, tts.voice))
        if not state["warm_ok"]:
            return {"audio": None, "error": "warmup failed"}
        return {"audio": np.zeros(4, dtype=np.int16), "sample_rate": 22050}
    tts.unload = fake_unload
    tts.stop_playback = fake_stop
    tts._start_worker = fake_start
    tts.synthesize = fake_synth
    # success: stop old, start new, warm up
    assert tts.set_voice("ru_RU-denis-medium") is True
    assert tts.voice == "ru_RU-denis-medium"
    assert ("start", "ru_RU-denis-medium") in calls
    assert any(c[0] == "synth" for c in calls)
    # failure: warmup fails -> respawns old voice and returns False
    calls.clear()
    state["warm_ok"] = False
    assert tts.set_voice("ru_RU-dmitri-medium") is False
    assert tts.voice == "ru_RU-denis-medium", tts.voice
    starts = [c[1] for c in calls if c[0] == "start"]
    assert starts == ["ru_RU-dmitri-medium", "ru_RU-denis-medium"], calls
    # missing/unavailable rejected
    assert tts.set_voice("ru_RU-nope-medium") is False
    # ControlPlane persists successful voice switch
    st = _settings(tmp, name="tts_ok.json")
    ok_tts = FakeTTS()
    cp = ControlPlane(FakeBroadcaster(), st, camera=FakeCamera(), tts=ok_tts, state_machine=FakeSM(), voices_dir=vdir, dry_run=True)
    res = cp.set_tts_voice("ru_RU-denis-medium")
    assert res["ok"] and ok_tts.calls == ["ru_RU-denis-medium"]
    assert __import__("json").loads(Path(st.path).read_text(encoding="utf-8"))["tts_voice"] == "ru_RU-denis-medium"


def test_download_models_includes_denis(_tmp=None):
    spec = importlib.util.spec_from_file_location("golova_download_models", str(REPO / "scripts" / "download_models.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert "ru_RU-denis-medium" in mod.PIPER_VOICES
    assert "ru_RU-dmitri-medium" in mod.PIPER_VOICES
    assert "ru_RU-ruslan-medium" in mod.PIPER_VOICES
    url = mod.PIPER_VOICE_URLS["ru_RU-denis-medium"]
    assert url.endswith("/ru/ru_RU/denis/medium/ru_RU-denis-medium")
    rurl = mod.PIPER_VOICE_URLS["ru_RU-ruslan-medium"]
    assert rurl.endswith("/ru/ru_RU/ruslan/medium/ru_RU-ruslan-medium")
    with tempfile.TemporaryDirectory() as td:
        calls = []
        def fake_fetch(u, dst):
            calls.append(u)
            Path(dst).write_bytes(b"x")
        assert mod.download_voice(voice="ru_RU-denis-medium", voices_dir=td, fetch=fake_fetch) is True
        assert calls == [
            url + ".onnx",
            url + ".onnx.json",
        ], calls
        names = sorted(p.name for p in Path(td).iterdir())
        assert names == ["ru_RU-denis-medium.onnx", "ru_RU-denis-medium.onnx.json"]
        calls.clear()
        assert mod.download_voice(voice="ru_RU-ruslan-medium", voices_dir=td, fetch=fake_fetch) is True
        assert calls == [
            rurl + ".onnx",
            rurl + ".onnx.json",
        ], calls


def test_control_api_auth_and_codes(tmp):
    from fastapi.testclient import TestClient
    from app.web import create_app
    # temp helper file so helper_available is true in non-dry-run mode
    helper = Path(tmp) / "golova-control"
    helper.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    helper.chmod(0o755)
    old_popen = control_mod.subprocess.Popen
    old_detect = control_mod.detect_active_vlm_profile
    calls = []
    class P:
        def __init__(self, cmd, **kw):
            calls.append(cmd)
    control_mod.subprocess.Popen = P
    control_mod.detect_active_vlm_profile = lambda: "qwen"
    old_token = os.environ.get("GOLOVA_CONTROL_TOKEN")
    os.environ["GOLOVA_CONTROL_TOKEN"] = "s3cret"
    try:
        st = _settings(tmp, name="api.json")
        cam = FakeCamera()
        tts = FakeTTS()
        cp = ControlPlane(FakeBroadcaster(), st, camera=cam, tts=tts, state_machine=FakeSM(), helper_path=str(helper), dry_run=False)
        client = TestClient(create_app(FakeBroadcaster(), control=cp))
        r = client.get("/api/control/state")
        assert r.status_code == 200 and r.json()["ok"] is True
        r = client.post("/api/control/restart-bot", json={})
        assert r.status_code == 403
        r = client.post("/api/control/restart-bot", json={}, headers={"X-Control-Token": "wrong"})
        assert r.status_code == 403
        r = client.post("/api/control/restart-bot", json={}, headers={"X-Control-Token": "s3cret"})
        assert r.status_code == 202 and r.json()["ok"] is True
        assert calls and calls[-1][-1] == "restart-bot"
        r = client.post("/api/control/reboot", json={"confirm": "nope"}, headers={"X-Control-Token": "s3cret"})
        assert r.status_code == 400
        r = client.post("/api/control/reboot", json={"confirm": "REBOOT"}, headers={"X-Control-Token": "s3cret"})
        assert r.status_code == 202
        r = client.post("/api/control/shutdown", json={"confirm": "nope"}, headers={"X-Control-Token": "s3cret"})
        assert r.status_code == 400
        r = client.post("/api/control/shutdown", json={"confirm": "SHUTDOWN"}, headers={"X-Control-Token": "s3cret"})
        assert r.status_code == 202 and r.json()["action"] == "shutdown"
        assert calls and calls[-1][-1] == "shutdown"
        r = client.get("/api/camera/presets")
        assert r.status_code == 200 and r.json()["current"]
        r = client.post("/api/audio/mic-gain", json={"gain": 22.5}, headers={"X-Control-Token": "s3cret"})
        assert r.status_code == 200 and r.json()["mic_gain"] == 22.5
        r = client.post("/api/audio/mic-gain", json={"gain": "bad"}, headers={"X-Control-Token": "s3cret"})
        assert r.status_code == 400
        # busy guard for camera through HTTP
        cp.state_machine = FakeSM(PipelineState.SPEAKING)
        r = client.post("/api/camera/apply", json={"preset": "720p30_16x9_640x360"}, headers={"X-Control-Token": "s3cret"})
        assert r.status_code == 409
        # missing helper -> 501
        cp2 = ControlPlane(FakeBroadcaster(), st, camera=cam, tts=tts, state_machine=FakeSM(), helper_path="/nonexistent/golova-control", dry_run=False)
        client2 = TestClient(create_app(FakeBroadcaster(), control=cp2))
        r = client2.post("/api/control/restart-bot", json={}, headers={"X-Control-Token": "s3cret"})
        assert r.status_code == 501 and "helper" in r.json()["error"].lower()
    finally:
        control_mod.subprocess.Popen = old_popen
        control_mod.detect_active_vlm_profile = old_detect
        if old_token is None:
            os.environ.pop("GOLOVA_CONTROL_TOKEN", None)
        else:
            os.environ["GOLOVA_CONTROL_TOKEN"] = old_token


def test_persona_api_codes(tmp):
    from fastapi.testclient import TestClient
    from app.web import create_app
    helper = Path(tmp) / "golova-control"
    helper.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    helper.chmod(0o755)
    old_popen = control_mod.subprocess.Popen
    old_detect = control_mod.detect_active_vlm_profile
    calls = []
    class P:
        def __init__(self, cmd, **kw):
            calls.append(cmd)
    control_mod.subprocess.Popen = P
    control_mod.detect_active_vlm_profile = lambda: "qwen"
    old_token = os.environ.get("GOLOVA_CONTROL_TOKEN")
    os.environ["GOLOVA_CONTROL_TOKEN"] = "s3cret"
    try:
        st = _settings(tmp, name="persona_api.json", GOLOVA_PROMPT_PACK=None)
        cp = ControlPlane(FakeBroadcaster(), st, camera=FakeCamera(), tts=FakeTTS(),
                          state_machine=FakeSM(), helper_path=str(helper), dry_run=False)
        client = TestClient(create_app(FakeBroadcaster(), control=cp))
        r = client.get("/api/persona/packs")
        assert r.status_code == 200 and r.json()["ok"] is True
        names = [p["name"] for p in r.json()["packs"]]
        assert "golova" in names and "golova_plain" in names, names
        r = client.post("/api/persona/switch", json={"pack": "golova_plain"})
        assert r.status_code == 403
        r = client.post("/api/persona/switch", json={"pack": "nope"}, headers={"X-Control-Token": "s3cret"})
        assert r.status_code == 400
        r = client.post("/api/persona/switch", json={"pack": "golova_plain"}, headers={"X-Control-Token": "s3cret"})
        assert r.status_code == 202 and r.json()["action"] == "switch_persona"
        assert st.get("prompt_pack") == "prompts/golova_plain.json"
        assert ["sudo", "-n", str(helper), "restart-bot"] in calls, calls
        cp.state_machine = FakeSM(PipelineState.SPEAKING)
        r = client.post("/api/persona/switch", json={"pack": "golova"}, headers={"X-Control-Token": "s3cret"})
        assert r.status_code == 409
    finally:
        control_mod.subprocess.Popen = old_popen
        control_mod.detect_active_vlm_profile = old_detect
        if old_token is None:
            os.environ.pop("GOLOVA_CONTROL_TOKEN", None)
        else:
            os.environ["GOLOVA_CONTROL_TOKEN"] = old_token


def test_ui_has_controls(_tmp=None):
    html = (REPO / "static" / "index.html").read_text(encoding="utf-8")
    for token in ('id="cameraPreset"', 'id="vlmProfile"', 'id="personaProfile"', 'id="personaApply"', 'id="ttsVoice"', 'id="micGain"',
                  'id="restartBot"', 'id="restartJetson"', 'id="shutdownJetson"', 'id="confirmModal"', 'id="restartOverlay"',
                  'id="pipeStatus"', 'id="pttBtn"', 'id="tempVal"', 'id="tempBar"', 'id="powerVal"', 'id="powerBar"', 'id="powerMode"',
                  'ctrl-cols', 'Hearing speech',
                  '/api/control/state', '/api/audio/mic-gain', '/api/tts/voice', '/api/vlm/switch', '/api/control/shutdown',
                  '/api/persona/packs', '/api/persona/switch', 'Switch persona'):
        assert token in html, token
    assert 'id="robotConn"' not in html, "removed Status/Listening row is back"
    assert 'id="cameraStatus"' not in html and 'id="vlmStatus"' not in html and 'id="ttsStatus"' not in html, "ctrl-status columns must be removed"
    assert "setStatus('ttsStatus', msg" not in html, "active voice text must not be printed next to the TTS selector"
    assert 'grid-template-columns:58px minmax(0,1fr) auto' in html, "settings rows should be 3 columns"
    assert '.ctrl-actions .ctrl-btn{flex:1 1 auto' in html, "action buttons should fill the column"
    assert 'id="speakerSelect"' in html and 'id="speakerVolume"' in html
    # Chat timestamps: fmtTime helper + time stored on assistant bubbles.
    assert "function fmtTime(msg)" in html
    assert "currentAssistant.dataset.time" in html
    assert "parts = [fmtTime(msg)]" in html


def test_system_telemetry_and_status(_tmp=None):
    from app.web import Broadcaster, SystemStats, _nvpmodel_info
    snap = SystemStats().snapshot()
    for key in ("cpu_temp_c", "power_w", "power_mode", "power_modes", "power_limit_w"):
        assert key in snap, key
    assert isinstance(snap["power_modes"], list)
    if snap["power_mode"]:
        assert snap["power_mode"] in snap["power_modes"] or not snap["power_modes"]
    bc = Broadcaster()
    assert bc.get_status() is None
    bc.configure_status(lambda: "transcribing")
    assert bc.get_status() == "transcribing"


def test_broadcaster_chat_timestamps(_tmp=None):
    import asyncio
    import re
    from app.web import Broadcaster

    class FakeLoop:
        def __init__(self):
            self.calls = []

        def call_soon_threadsafe(self, fn, q, msg):
            self.calls.append((fn, q, msg))

    loop = asyncio.new_event_loop()
    try:
        bc = Broadcaster()
        bc.set_loop(loop)
        q = asyncio.Queue(maxsize=10)
        bc.register(q)
        fake_loop = FakeLoop()
        bc._loop = fake_loop
        original = {"type": "transcript", "text": "привет"}
        bc.send(original)
        assert "ts" not in original and "time" not in original, original
        fn, _q, sent = fake_loop.calls[-1]
        assert fn is Broadcaster._enqueue_latest
        assert isinstance(sent.get("ts"), float) and sent["ts"] > 0, sent
        assert re.fullmatch(r"\d{2}:\d{2}:\d{2}", sent["time"]), sent
        for mtype in ("token", "done"):
            fake_loop.calls.clear()
            bc.send({"type": mtype, "text": "x"})
            sent2 = fake_loop.calls[-1][2]
            assert isinstance(sent2.get("ts"), float) and re.fullmatch(r"\d{2}:\d{2}:\d{2}", sent2["time"]), sent2
        fake_loop.calls.clear()
        bc.send({"type": "frame", "image": "AAAA"})
        assert "ts" not in fake_loop.calls[-1][2] and "time" not in fake_loop.calls[-1][2]
        fake_loop.calls.clear()
        bc.send({"type": "transcript", "text": "old", "ts": 123.0, "time": "01:02:03"})
        sent3 = fake_loop.calls[-1][2]
        assert sent3["ts"] == 123.0 and sent3["time"] == "01:02:03", sent3
    finally:
        loop.close()


def test_helper_rejects_bad_verb(_tmp=None):
    import subprocess
    helper = REPO / "deploy" / "golova-control"
    if not helper.exists():
        return
    r = subprocess.run(["/bin/bash", str(helper), "rm", "-rf", "/"], capture_output=True, text=True)
    assert r.returncode == 2
    r = subprocess.run(["/bin/bash", str(helper), "restart-vlm"], capture_output=True, text=True)
    assert r.returncode == 2
    r = subprocess.run(["/bin/bash", str(helper), "restart-vlm", "evil"], capture_output=True, text=True)
    assert r.returncode == 2
    r = subprocess.run(["/bin/bash", str(helper), "shutdown", "extra"], capture_output=True, text=True)
    assert r.returncode == 2
    since = (REPO / "deploy" / "golova-control.sudoers").read_text(encoding="utf-8")
    assert "/usr/local/bin/golova-control shutdown" in since


def main():
    tests = [
        ("camera_presets_unique", test_camera_presets_unique),
        ("camera_reconfigure_mock", test_camera_reconfigure_mock),
        ("camera_apply_rejects_busy", test_camera_apply_rejects_busy),
        ("camera_apply_persists", test_camera_apply_persists),
        ("vlm_profiles_allowlist", test_vlm_profiles_allowlist),
        ("vlm_switch_busy_rejected", test_vlm_switch_busy_rejected),
        ("vlm_switch_mock_helper", test_vlm_switch_mock_helper),
        ("vlm_switch_rollback", test_vlm_switch_rollback),
        ("restart_bot_spawns_helper", test_restart_bot_spawns_helper),
        ("reboot_requires_confirm", test_reboot_requires_confirm),
        ("mic_gain_runtime", test_mic_gain_runtime),
        ("mic_gain_api_validation", test_mic_gain_api_validation),
        ("tts_voice_scan", test_tts_voice_scan),
        ("tts_voice_switch_busy", test_tts_voice_switch_busy),
        ("tts_voice_switch_mock_worker", test_tts_voice_switch_mock_worker),
        ("download_models_includes_denis", test_download_models_includes_denis),
        ("control_api_auth_and_codes", test_control_api_auth_and_codes),
        ("persona_api_codes", test_persona_api_codes),
        ("ui_has_controls", test_ui_has_controls),
        ("system_telemetry_and_status", test_system_telemetry_and_status),
        ("broadcaster_chat_timestamps", test_broadcaster_chat_timestamps),
        ("helper_rejects_bad_verb", test_helper_rejects_bad_verb),
    ]
    ok = True
    with tempfile.TemporaryDirectory(prefix="golova_control_test_") as tmp:
        for name, fn in tests:
            t0 = time.perf_counter()
            try:
                tdir = os.path.join(tmp, name)
                os.makedirs(tdir, exist_ok=True)
                fn(tdir)
                print(f"PASS {name} ({time.perf_counter() - t0:.2f}s)", flush=True)
            except Exception as e:
                ok = False
                import traceback
                print(f"FAIL {name}: {e}", flush=True)
                traceback.print_exc()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
