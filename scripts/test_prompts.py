#!/usr/bin/env python3
"""Offline tests for JSON prompt packs v2 (default tool-oriented) + v1 backward compat."""

import contextlib
import io
import json
import os
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import app.control as control_mod
import app.prompts as prompts_mod
from app.control import ControlError, ControlPlane
from app.memory import (
    HOST_FEW_SHOT_RU,
    HOST_PERSONA_RU,
    SUMMARY_SYSTEM_PROMPT,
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


def _v2_data():
    return json.loads((REPO / "prompts" / "golova.json").read_text(encoding="utf-8"))


def _v1_data():
    return json.loads((REPO / "prompts" / "golova_character.json").read_text(encoding="utf-8"))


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


def test_default_pack_v2_loads(_tmp=None):
    pack = load_prompt_pack(REPO / "prompts" / "golova.json")
    assert pack.schema_version == 2, pack.schema_version
    assert pack.name == "golova" and pack.language == "ru"
    assert pack.system_prompt and "get_time" in pack.system_prompt
    assert "в основном в третьем лице" in pack.system_prompt
    assert "«Тебя зовут X»" not in pack.system_prompt and "«Твоё имя X»" not in pack.system_prompt
    assert "подставляй настоящее имя" in pack.system_prompt
    assert "один раз назови имя" in pack.system_prompt and "Не описывай собеседника в третьем лице" in pack.system_prompt
    # Universal behavioural rules (written once, not per-bug patches).
    for needle in ("в основном в третьем лице", "Изредка можно сказать «я»", "обращайся на «ты»",
                   "Тебя зовут <имя>", "Вот данные:",
                   "только значением из результата", "N градусов", "recall_memory",
                   "Числа бери только из результата",
                   "не добавляй в конце фразу",
                   "опиши, что видит камера", "get_tts_volume", "set_tts_volume", "sing_song"):
        assert needle in pack.system_prompt, needle
    assert len(pack.system_prompt) <= 3800, len(pack.system_prompt)
    for needle in ("Не описывай свои мысли", "На вопросы о правилах",
                   "программа с камерой, микрофоном и памятью", "не видно чётко",
                   "начни с приветственного слова"):
        assert needle in pack.system_prompt, needle
    assert "не добавляй в конце фразу" in pack.system_prompt
    assert "На вопросы о том, что видно в камере, инструменты не вызывай" in pack.system_prompt
    assert "°C" not in pack.system_prompt and "℃" not in pack.system_prompt
    assert "Цельсия" not in pack.system_prompt
    assert "11:54" not in pack.system_prompt and "55,7" not in pack.system_prompt and "2480" not in pack.system_prompt
    assert "Голова видит" not in pack.system_prompt and "Голова не помнит" not in pack.system_prompt and "Голова не знает" not in pack.system_prompt
    assert list(pack.tools) == ["get_time", "get_date", "get_system_stats", "recall_memory", "sing_song", "get_tts_volume", "set_tts_volume"], pack.tools
    for tool in pack.tools:
        assert tool in pack.system_prompt, (tool, pack.system_prompt)
    assert pack.few_shot == []
    assert pack.persona == ""
    for key in ("system", "user_template", "event_line", "empty_marker", "max_words"):
        assert key in pack.summary, key
    assert "{previous}" in pack.summary["user_template"] and "{events}" in pack.summary["user_template"]
    for section in ("name_extraction", "facts_extraction"):
        assert getattr(pack, section)
    names = [p["name"] for p in list_prompt_packs()]
    assert "golova" in names and "golova_character" in names and "golova_plain" in names, names
    assert HOST_PERSONA_RU == pack.system_prompt
    assert HOST_FEW_SHOT_RU == []
    assert SUMMARY_SYSTEM_PROMPT == pack.summary["system"]
    print(f"  system_len={len(pack.system_prompt)} tools={pack.tools}")


def test_v1_backward_compat(_tmp=None):
    pack = load_prompt_pack(REPO / "prompts" / "golova_character.json")
    assert pack.schema_version == 1
    assert pack.persona and "Имя собеседника" in pack.persona
    assert len(pack.few_shot) == 8
    assert pack.system_prompt == pack.persona and pack.tools == ()
    for key in ("known_named", "known_unnamed", "unknown", "name_ask_hint",
                "returning_with_look", "returning_unnamed_with_look"):
        assert key in pack.speaker and isinstance(pack.speaker[key], str)
    for key in ("today", "today_empty", "yesterday", "recall_events", "recall_event_line",
                "recall_separator", "facts", "speaker_prefix", "time_format", "time_format_short"):
        assert key in pack.memory_labels
    for key in ("system", "user_template", "event_line", "empty_marker", "max_words"):
        assert key in pack.summary
    assert pack.recall_keywords
    plain = load_prompt_pack(REPO / "prompts" / "golova_plain.json")
    assert plain.schema_version == 1 and plain.name == "golova_plain"
    assert len(plain.few_shot) == 2
    en = load_prompt_pack(REPO / "prompts" / "golova_en.json")
    assert en.schema_version == 1 and en.language == "en"
    assert "friendly and appropriate" in en.persona.lower()
    # v1 character pack still enforces persona budget warning
    data = _v1_data()
    data["persona"] = "x" * (131 * CHARS_PER_TOKEN)
    p = _write_pack(_tmp or tempfile.mkdtemp(), data, "char_long.json")
    pack2, log = _capture_load(p)
    assert pack2.name == "golova_character" and "warning" in log.lower() and "persona" in log.lower(), log


def test_v2_validation_and_fallback(tmp):
    base = _v2_data()

    def must_fallback(data, name, needle=None):
        p = _write_pack(tmp, data, name)
        pack, log = _capture_load(p)
        assert pack.name == "minimal" and pack.schema_version == 2, (name, pack.name, pack.schema_version)
        assert pack.system_prompt and pack.tools and pack.few_shot == []
        assert "[prompts] invalid pack:" in log, log
        if needle:
            assert needle.lower() in log.lower(), (needle, log)
        return pack

    must_fallback(_v2_data() | {"schema_version": 3}, "v3.json", "unsupported")
    d = _v2_data(); d.pop("system_prompt"); must_fallback(d, "no_sys.json", "system_prompt")
    d = _v2_data(); d.pop("tools"); must_fallback(d, "no_tools.json", "tools")
    d = _v2_data(); d["tools"] = ["get_time", "rm_rf"]; must_fallback(d, "bad_tool.json", "unknown tool")
    d = _v2_data(); d["tools"] = ["get_time", "get_time"]; must_fallback(d, "dup_tool.json", "duplicate")
    d = _v2_data(); d["system_prompt"] = "You are a helper."; must_fallback(d, "undocumented.json", "system_prompt")
    d = _v2_data(); d["unexpected_key"] = "x"; must_fallback(d, "extra.json", "extra")
    d = _v2_data(); d["memory_summary"] = {"system": "x"}; must_fallback(d, "bad_mem.json", "user_template")
    d = _v2_data(); d["few_shot"] = [{"role": "assistant", "content": "x"}]; must_fallback(d, "bad_fs.json", "few_shot")
    d = _v2_data(); d["name_extraction"]["patterns_ru"] = ["(unclosed"]; must_fallback(d, "bad_re.json", "regex")
    d = _v2_data(); d["tools"] = [{"name": "no_such_tool"}]; must_fallback(d, "obj_tool_bad.json", "unknown tool")
    # Tool names as objects with valid mentions are accepted.
    d = _v2_data(); d["tools"] = [{"name": "get_time"}]
    d["system_prompt"] = "Use get_time for time."
    p = _write_pack(tmp, d, "obj_tool_ok.json")
    ok = load_prompt_pack(p)
    assert ok.name == "golova" and ok.tools == ("get_time",), ok
    # Missing file / broken JSON fall back to minimal v2.
    pack, log = _capture_load(Path(tmp) / "missing.json")
    assert pack.name == "minimal" and pack.schema_version == 2 and "[prompts]" in log
    broken = Path(tmp) / "broken.json"; broken.write_text("{oops", encoding="utf-8")
    pack2, log2 = _capture_load(broken)
    assert pack2.name == "minimal" and "[prompts] invalid pack:" in log2


def test_v2_memory_summary_defaults(tmp):
    d = _v2_data()
    d["memory_summary"] = {
        "system": "Кратко веди журнал.",
        "user_template": "Было:\n{previous}\nНовое:\n{events}",
    }
    p = _write_pack(tmp, d, "min_mem.json")
    pack = load_prompt_pack(p)
    assert pack.name == "golova"
    assert pack.summary["event_line"] and pack.summary["empty_marker"] and pack.summary["max_words"] == 50
    assert pack.memory_labels["time_format_short"] == "%H:%M"


def test_reload_prompt_pack(tmp):
    data = _v2_data()
    p = _write_pack(tmp, data, "reload.json")
    with _isolated_pack_env(tmp, p):
        first = get_prompt_pack()
        assert first.system_prompt == data["system_prompt"]
        data["system_prompt"] = "Ты — тестовый помощник. Доступные инструменты: get_time, get_date, get_system_stats, recall_memory, sing_song, get_tts_volume, set_tts_volume."
        p.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        base_ns = p.stat().st_mtime_ns + 1_000_000_000
        os.utime(p, ns=(base_ns, base_ns))
        changed = get_prompt_pack()
        assert changed.system_prompt == data["system_prompt"]
        data["system_prompt"] = "Ты — после reload. Инструменты: get_time, get_date, get_system_stats, recall_memory, sing_song, get_tts_volume, set_tts_volume."
        p.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        base_ns += 2_000_000_000
        os.utime(p, ns=(base_ns, base_ns))
        reloaded = reload_prompt_pack()
        assert reloaded.system_prompt == data["system_prompt"]


def _control_plane(tmp, sm=None, dry_run=False):
    helper = Path(tmp) / "golova-control"
    helper.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    helper.chmod(0o755)
    settings = RuntimeSettings(path=str(Path(tmp) / "runtime_settings.json"))
    cp = ControlPlane(
        broadcaster=FakeBroadcaster(), settings=settings, camera=None, tts=None,
        state_machine=sm or FakeSM(), helper_path=str(helper), dry_run=dry_run,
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
            payload = cp.persona_packs_payload()
            assert payload["active"] == "golova_plain"
            # v1 character pack is also selectable
            res2 = cp.switch_persona("golova_character")
            assert res2["ok"] and res2["pack"] == "golova_character"
        finally:
            control_mod.subprocess.Popen = old_popen


def test_pack_switch_busy_and_unknown(tmp):
    with _isolated_pack_env(tmp):
        cp, settings, _ = _control_plane(tmp, sm=FakeSM(PipelineState.SPEAKING), dry_run=True)
        before = settings.get("prompt_pack")
        try:
            cp.switch_persona("golova_plain")
            raise AssertionError("expected 409")
        except ControlError as exc:
            assert exc.status_code == 409
        assert settings.get("prompt_pack") == before
    with _isolated_pack_env(tmp):
        cp, settings, _ = _control_plane(tmp, dry_run=True)
        for bad in ("../etc/passwd", "nope", "", None, 123):
            try:
                cp.switch_persona(bad)
                raise AssertionError(f"expected 400 for {bad!r}")
            except ControlError as exc:
                assert exc.status_code == 400


def main():
    tests = [
        ("default_pack_v2_loads", test_default_pack_v2_loads),
        ("v1_backward_compat", test_v1_backward_compat),
        ("v2_validation_and_fallback", test_v2_validation_and_fallback),
        ("v2_memory_summary_defaults", test_v2_memory_summary_defaults),
        ("reload_prompt_pack", test_reload_prompt_pack),
        ("pack_switch_persists", test_pack_switch_persists),
        ("pack_switch_busy_and_unknown", test_pack_switch_busy_and_unknown),
    ]
    ok = True
    with tempfile.TemporaryDirectory(prefix="golova_prompts_test_") as tmp:
        for name, fn in tests:
            t0 = time.perf_counter()
            try:
                if name in ("v2_validation_and_fallback", "v2_memory_summary_defaults", "reload_prompt_pack",
                            "pack_switch_persists", "pack_switch_busy_and_unknown"):
                    with tempfile.TemporaryDirectory(prefix="golova_pt_", dir=tmp) as ttmp:
                        fn(ttmp)
                else:
                    fn()
                print(f"PASS {name} ({time.perf_counter() - t0:.2f}s)", flush=True)
            except Exception as e:
                ok = False
                import traceback
                print(f"FAIL {name}: {e}", flush=True)
                traceback.print_exc()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
