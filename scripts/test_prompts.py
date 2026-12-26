#!/usr/bin/env python3
"""Offline tests for JSON prompt packs, loader fallback, and persona switching."""

import contextlib
import io
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import app.control as control_mod
import app.prompts as prompts_mod
from app.control import ControlError, ControlPlane
from app.memory import (
    HOST_FEW_SHOT_RU,
    HOST_PERSONA_RU,
    SUMMARY_SYSTEM_PROMPT,
    _detect_recall_mode,
)
from app.pipeline import PipelineState
from app.prompts import (
    CHARS_PER_TOKEN,
    PERSONA_MAX_TOKENS,
    get_prompt_pack,
    list_prompt_packs,
    load_prompt_pack,
    reload_prompt_pack,
)
from app.runtime_settings import RuntimeSettings


class FakeBroadcaster:
    def get_info_payload(self):
        return {"type": "info", "test": True}

    def send(self, msg):
        pass


class FakeSM:
    def __init__(self, state=PipelineState.IDLE):
        self.state = state


def _default_data():
    return json.loads((REPO / "prompts" / "golova.json").read_text(encoding="utf-8"))


def _write_pack(tmp, data, name="pack.json"):
    p = Path(tmp) / name
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return p


def _capture_load(path):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        pack = load_prompt_pack(path)
    return pack, buf.getvalue()


@contextlib.contextmanager
def _isolated_pack_env(tmp, prompt_pack=None):
    """Point pack resolution at tmp packs without reading live runtime_settings.json."""
    old_pack = os.environ.get("GOLOVA_PROMPT_PACK")
    old_rt = os.environ.get("GOLOVA_RUNTIME_SETTINGS")
    os.environ["GOLOVA_RUNTIME_SETTINGS"] = str(Path(tmp) / "no_runtime_settings.json")
    try:
        if prompt_pack is None:
            os.environ.pop("GOLOVA_PROMPT_PACK", None)
        else:
            os.environ["GOLOVA_PROMPT_PACK"] = str(prompt_pack)
        reload_prompt_pack()
        yield
    finally:
        if old_pack is None:
            os.environ.pop("GOLOVA_PROMPT_PACK", None)
        else:
            os.environ["GOLOVA_PROMPT_PACK"] = old_pack
        if old_rt is None:
            os.environ.pop("GOLOVA_RUNTIME_SETTINGS", None)
        else:
            os.environ["GOLOVA_RUNTIME_SETTINGS"] = old_rt
        reload_prompt_pack()


def test_default_pack_loads(_tmp=None):
    pack = load_prompt_pack(REPO / "prompts" / "golova.json")
    assert pack.schema_version == 1
    assert pack.name == "golova" and pack.language == "ru"
    assert pack.persona and "Имя собеседника" in pack.persona
    assert len(pack.few_shot) == 8
    for key in ("known_named", "known_unnamed", "unknown", "name_ask_hint",
                "returning_with_look", "returning_unnamed_with_look"):
        assert key in pack.speaker and isinstance(pack.speaker[key], str)
    for key in ("today", "today_empty", "yesterday", "recall_events", "recall_event_line",
                "recall_separator", "facts", "speaker_prefix", "time_format", "time_format_short"):
        assert key in pack.memory_labels
    for key in ("system", "user_template", "event_line", "empty_marker", "max_words"):
        assert key in pack.summary
    names = [p["name"] for p in list_prompt_packs()]
    assert "golova" in names and "golova_plain" in names, names
    print(f"  persona_len={len(pack.persona)} tokens={pack.persona_tokens} few_shot={len(pack.few_shot)}")


def test_plain_pack_loads(tmp):
    pack = load_prompt_pack(REPO / "prompts" / "golova_plain.json")
    assert pack.name == "golova_plain"
    assert isinstance(pack.persona, str) and pack.persona
    assert pack.language == "ru"
    assert len(pack.few_shot) == 2
    # empty persona is allowed (minimal/invalid fallback and custom packs)
    data = _default_data()
    data["persona"] = ""
    data["few_shot"] = []
    p = _write_pack(tmp, data, "empty.json")
    empty = load_prompt_pack(p)
    assert empty.persona == "" and empty.few_shot == []


def test_pack_missing_file_falls_back(tmp):
    pack, log = _capture_load(Path(tmp) / "does_not_exist.json")
    assert pack.name == "minimal"
    assert pack.persona == "" and pack.few_shot == []
    assert "[prompts]" in log and "falling back" not in log  # warning logged, no crash
    print(f"  log={log.strip()}")


def test_pack_invalid_json_falls_back(tmp):
    p = Path(tmp) / "broken.json"
    p.write_text("{not json", encoding="utf-8")
    pack, log = _capture_load(p)
    assert pack.name == "minimal"
    assert "[prompts] invalid pack:" in log, log
    assert pack.persona == ""


def test_pack_missing_key_falls_back(tmp):
    data = _default_data()
    data.pop("persona")
    p = _write_pack(tmp, data, "missing.json")
    pack, log = _capture_load(p)
    assert pack.name == "minimal"
    assert "[prompts] invalid pack:" in log and "persona" in log, log
    # extra keys are rejected too
    data = _default_data()
    data["unexpected_key"] = "x"
    p = _write_pack(tmp, data, "extra.json")
    pack, log = _capture_load(p)
    assert pack.name == "minimal"
    assert "[prompts] invalid pack:" in log and "extra" in log, log


def test_pack_persona_over_budget_warns(tmp):
    data = _default_data()
    # Soft warning threshold is 130 tokens (520 chars): 130 tokens does NOT warn.
    data["persona"] = "x" * (130 * CHARS_PER_TOKEN)
    p = _write_pack(tmp, data, "at_soft.json")
    pack, log = _capture_load(p)
    assert pack.name == "golova"
    assert "warning" not in log.lower(), log
    # 131 tokens warns, but still loads (hard clamp is PERSONA_MAX_TOKENS=140).
    data["persona"] = "x" * (131 * CHARS_PER_TOKEN)
    p = _write_pack(tmp, data, "soft_plus.json")
    pack, log = _capture_load(p)
    assert pack.name == "golova"
    assert "warning" in log.lower() and "persona" in log.lower(), log
    # Well past the hard clamp still warns and loads (downstream clamps at 140).
    data["persona"] = "я" * (PERSONA_MAX_TOKENS * CHARS_PER_TOKEN + 50)
    p = _write_pack(tmp, data, "long.json")
    pack, log = _capture_load(p)
    assert pack.name == "golova"
    assert pack.persona == data["persona"]
    assert "warning" in log.lower() and "persona" in log.lower(), log


def test_pack_invalid_regex_falls_back(tmp):
    for section, key, bad in (
        ("name_extraction", "patterns_ru", ["(unclosed"]),
        ("facts_extraction", "trigger_patterns_en", ["[unclosed"]),
    ):
        data = _default_data()
        data[section][key] = bad
        p = _write_pack(tmp, data, "bad_regex_" + key + ".json")
        pack, log = _capture_load(p)
        assert pack.name == "minimal", (section, key, pack.name)
        assert pack.persona == "" and pack.few_shot == []
        assert "[prompts] invalid pack:" in log, log
        assert key in log or "regex" in log.lower(), log


def test_few_shot_shape(_tmp=None):
    pack = load_prompt_pack(REPO / "prompts" / "golova.json")
    assert isinstance(pack.few_shot, list) and pack.few_shot
    assert pack.few_shot[0]["role"] == "user"
    for i, item in enumerate(pack.few_shot):
        assert set(item) == {"role", "content"}, (i, item)
        assert item["role"] in ("user", "assistant"), (i, item)
        assert isinstance(item["content"], str) and item["content"].strip(), (i, item)
    roles = [m["role"] for m in pack.few_shot]
    assert roles == ["user", "assistant"] * (len(roles) // 2)


def test_few_shot_no_proper_names(_tmp=None):
    raw = (REPO / "prompts" / "golova.json").read_text(encoding="utf-8")
    data = json.loads(raw)
    joined = " ".join(m["content"] for m in data["few_shot"])
    for name in ("Иван", "Александр", "Альберт"):
        assert name not in joined, name


def test_speaker_templates_format(_tmp=None):
    pack = load_prompt_pack(REPO / "prompts" / "golova.json")
    vals = {
        "name": "Александр",
        "met": 2,
        "look": " You remember them as: тест.",
        "text": "сводка",
        "items": "a; b",
        "time": "12:00",
        "q": "вопрос",
        "a": "ответ",
        "facts": "факт",
        "speaker": "Александр",
        "previous": "старая сводка",
        "events": "новые события",
    }
    for key, tmpl in pack.speaker.items():
        tmpl.format(**vals)
    for key in ("today", "today_empty", "yesterday", "recall_events", "recall_event_line",
                "recall_separator", "facts", "speaker_prefix"):
        pack.memory_labels[key].format(**vals)
    for key in ("user_template", "event_line"):
        pack.summary[key].format(**vals)


def test_recall_keywords_used(tmp):
    pack = load_prompt_pack(REPO / "prompts" / "golova.json")
    for kw in pack.recall_keywords:
        assert _detect_recall_mode("", kw), kw
    assert not _detect_recall_mode("", "Какая сегодня погода?")
    data = _default_data()
    data["recall_keywords"] = ["customkw"]
    p = _write_pack(tmp, data, "keys.json")
    with _isolated_pack_env(tmp, p):
        assert _detect_recall_mode("", "customkw") is True
        assert _detect_recall_mode("", "Ты меня помнишь?") is False


def test_prompt_persona_used(_tmp=None):
    default = load_prompt_pack(REPO / "prompts" / "golova.json")
    assert HOST_PERSONA_RU == default.persona
    assert HOST_FEW_SHOT_RU == list(default.few_shot)
    assert SUMMARY_SYSTEM_PROMPT == default.summary["system"]
    assert len(HOST_FEW_SHOT_RU) == 8
    # English fallback persona is externalized in prompts/golova_en.json.
    from app.presence import HOST_PERSONA
    en = load_prompt_pack(REPO / "prompts" / "golova_en.json")
    assert en.language == "en"
    assert HOST_PERSONA == en.persona
    assert "friendly and appropriate" in HOST_PERSONA.lower()


def _control_plane(tmp, sm=None, dry_run=False):
    helper = Path(tmp) / "golova-control"
    helper.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    helper.chmod(0o755)
    settings = RuntimeSettings(path=str(Path(tmp) / "runtime_settings.json"))
    cp = ControlPlane(
        broadcaster=FakeBroadcaster(),
        settings=settings,
        camera=None,
        tts=None,
        state_machine=sm or FakeSM(),
        helper_path=str(helper),
        dry_run=dry_run,
    )
    return cp, settings, helper


def test_pack_switch_persists(tmp):
    with _isolated_pack_env(tmp):
        cp, settings, helper = _control_plane(tmp)
        old_popen = control_mod.subprocess.Popen
        calls = []

        class P:
            def __init__(self, cmd, **kw):
                calls.append((cmd, kw))

        control_mod.subprocess.Popen = P
        try:
            res = cp.switch_persona("golova_plain")
            assert res["ok"] and res["action"] == "switch_persona"
            assert res["pack"] == "golova_plain"
            assert settings.get("prompt_pack") == "prompts/golova_plain.json"
            persisted = json.loads(Path(settings.path).read_text(encoding="utf-8"))
            assert persisted["prompt_pack"] == "prompts/golova_plain.json"
            helper_calls = [(cmd, kw) for cmd, kw in calls if cmd[:3] == ["sudo", "-n", str(helper)]]
            assert [cmd for cmd, _ in helper_calls] == [["sudo", "-n", str(helper), "restart-bot"]], calls
            assert helper_calls[0][1].get("start_new_session") is True
            assert all("restart-vlm" not in " ".join(cmd) for cmd, _ in helper_calls)
            payload = cp.persona_packs_payload()
            assert payload["active"] == "golova_plain"
        finally:
            control_mod.subprocess.Popen = old_popen


def test_pack_switch_busy(tmp):
    with _isolated_pack_env(tmp):
        cp, settings, _ = _control_plane(tmp, sm=FakeSM(PipelineState.SPEAKING), dry_run=True)
        before = settings.get("prompt_pack")
        try:
            cp.switch_persona("golova_plain")
            raise AssertionError("expected 409")
        except ControlError as exc:
            assert exc.status_code == 409
        assert settings.get("prompt_pack") == before


def test_pack_switch_unknown_rejected(tmp):
    with _isolated_pack_env(tmp):
        cp, settings, _ = _control_plane(tmp, dry_run=True)
        before = settings.get("prompt_pack")
        for bad in ("../etc/passwd", "nope", "", None, 123):
            try:
                cp.switch_persona(bad)
                raise AssertionError(f"expected 400 for {bad!r}")
            except ControlError as exc:
                assert exc.status_code == 400
        assert settings.get("prompt_pack") == before


def test_reload_prompt_pack(tmp):
    data = _default_data()
    p = _write_pack(tmp, data, "reload.json")
    with _isolated_pack_env(tmp, p):
        first = get_prompt_pack()
        assert first.persona == data["persona"]
        data["persona"] = "Ты — тестовый пакет."
        p.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        base_ns = p.stat().st_mtime_ns + 1_000_000_000
        os.utime(p, ns=(base_ns, base_ns))
        # mtime-keyed cache picks up the change without an explicit reload
        changed = get_prompt_pack()
        assert changed.persona == "Ты — тестовый пакет."
        data["persona"] = "Ты — после reload."
        p.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        base_ns += 2_000_000_000
        os.utime(p, ns=(base_ns, base_ns))
        reloaded = reload_prompt_pack()
        assert reloaded.persona == "Ты — после reload."


def main():
    tests = [
        ("default_pack_loads", test_default_pack_loads),
        ("plain_pack_loads", test_plain_pack_loads),
        ("pack_missing_file_falls_back", test_pack_missing_file_falls_back),
        ("pack_invalid_json_falls_back", test_pack_invalid_json_falls_back),
        ("pack_missing_key_falls_back", test_pack_missing_key_falls_back),
        ("pack_persona_over_budget_warns", test_pack_persona_over_budget_warns),
        ("pack_invalid_regex_falls_back", test_pack_invalid_regex_falls_back),
        ("few_shot_shape", test_few_shot_shape),
        ("few_shot_no_proper_names", test_few_shot_no_proper_names),
        ("speaker_templates_format", test_speaker_templates_format),
        ("recall_keywords_used", test_recall_keywords_used),
        ("prompt_persona_used", test_prompt_persona_used),
        ("pack_switch_persists", test_pack_switch_persists),
        ("pack_switch_busy", test_pack_switch_busy),
        ("pack_switch_unknown_rejected", test_pack_switch_unknown_rejected),
        ("reload_prompt_pack", test_reload_prompt_pack),
    ]
    ok = True
    with tempfile.TemporaryDirectory(prefix="golova_prompts_test_") as tmp:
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
