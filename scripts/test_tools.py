#!/usr/bin/env python3
"""Offline tests for app.tools: schemas, tools, whitelist dispatcher, memory recall."""

import os
import re
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from app.tools import (
    TOOLS,
    TOOL_NAMES,
    execute_tool,
    get_date,
    get_system_stats,
    get_time,
    infer_forced_tool,
    is_meta_self_intent,
    is_vision_intent,
    parse_lfm3_tool_call,
    recall_memory,
    tools_for_names,
)
from app.memory import MemoryStore


def test_tool_schemas_valid():
    assert isinstance(TOOLS, list) and len(TOOLS) >= 4
    names = []
    for t in TOOLS:
        assert t.get("type") == "function", t
        fn = t.get("function")
        assert isinstance(fn, dict), t
        assert set(("name", "description", "parameters")) <= set(fn), fn
        name = fn["name"]
        assert isinstance(name, str) and name and name not in names, name
        assert isinstance(fn["description"], str) and fn["description"].strip(), fn
        params = fn["parameters"]
        assert params.get("type") == "object", params
        assert isinstance(params.get("properties"), dict), params
        assert isinstance(params.get("required"), list), params
        assert all(r in params["properties"] for r in params["required"]), params
        names.append(name)
    assert tuple(names) == TOOL_NAMES
    assert {"get_time", "get_date", "get_system_stats", "recall_memory"} <= set(names)
    assert [t["function"]["name"] for t in tools_for_names(["get_time", "recall_memory"])] == ["get_time", "recall_memory"]
    assert tools_for_names([]) == [] and tools_for_names(["nope"]) == []


def test_time_and_date_formats():
    t = get_time(datetime(2026, 12, 30, 14, 5))
    assert re.fullmatch(r"\d{2}:\d{2}", t) and t == "14:05", t
    d = get_date(datetime(2026, 12, 30, 14, 5))
    assert d == "30 декабря 2026-го года, среда" and len(d) > 10, d
    assert re.fullmatch(r"\d{2}:\d{2}", execute_tool("get_time"))
    assert str(datetime.now().year) in execute_tool("get_date")
    assert get_date(datetime(2026, 12, 30)) == "30 декабря 2026-го года, среда", get_date(datetime(2026, 12, 30))


def test_system_stats_tool():
    out = execute_tool("get_system_stats")
    assert "mem_free_mb=" in out and "cpu_temp_c=" in out and "uptime=" in out, out
    assert "unknown" in out or re.search(r"mem_free_mb=\d+", out), out
    # Compact machine-readable form only: key=value pairs, no prose words.
    assert re.fullmatch(r"cpu_temp_c=[^;]+; mem_free_mb=[^;]+; uptime=[^;]+", out), out


def test_recall_memory_searches_db():
    with tempfile.TemporaryDirectory(prefix="golova_tools_") as tmp:
        mem = MemoryStore(os.path.join(tmp, "m.db"))
        try:
            now = time.time()
            mem.add_fact("это художественная мастерская на втором этаже")
            mem.add_fact("Пользователь находится в городе Нячанг во Вьетнаме")
            pid = mem.create_person(__import__("numpy").array([1.0, 0.0, 0.0, 0.0], dtype="float32"), first_seen=now)
            mem.update_person_name(pid, "Александр")
            mem.update_person_look_description(pid, "тёмная футболка и красный флаг")
            mem.log_event(
                text_ru="Что ты видишь на кадре?",
                answer_ru="На кадре мужчина за компьютером.",
                text_en="What do you see?",
                answer_en="A man at a computer.",
                ts=now - 60,
            )
            # Unnamed persons must never leak their look description as a user name.
            unnamed_id = mem.create_person(__import__("numpy").array([0.0, 1.0, 0.0, 0.0], dtype="float32"), first_seen=now)
            mem.update_person_look_description(unnamed_id, "Shirtless man at desk with keyboard")
            out = execute_tool("recall_memory", {"query": "мастерская"}, memory=mem)
            assert "Имя пользователя: Shirtless" not in out and "Shirtless man at desk" not in out, out
            assert "мастерская" in out.lower(), out
            out2 = execute_tool("recall_memory", {"query": "Александр"}, memory=mem)
            assert "Александр" in out2, out2
            out3 = execute_tool("recall_memory", {"query": "компьютером"}, memory=mem)
            assert "компьютер" in out3.lower(), out3
            out4 = execute_tool("recall_memory", {"query": "remember"}, memory=mem)
            assert "События" in out4 or "Факты" in out4 or "Люди" in out4, out4
            # Count / overview branches return real numbers, never "нет совпадений".
            cnt = execute_tool("recall_memory", {"query": "сколько персон ты помнишь?"}, memory=mem)
            assert cnt.startswith("Известно 2 персон") and "с именем: 1" in cnt, cnt
            ov = execute_tool("recall_memory", {"query": "что в твоей памяти?"}, memory=mem)
            assert ov.startswith("Персон: 2 (с именем: 1)") and "фактов: 2" in ov and "событий: 1" in ov, ov
            assert execute_tool("recall_memory", {"query": "сколько фактов?"}, memory=mem) == "Фактов: 2"
            cap = execute_tool("recall_memory", {"query": "сколько персон ты можешь запомнить?"}, memory=mem)
            assert cap.startswith("Лимита нет; сейчас в памяти 2 персон (с именами 1)"), cap
            assert execute_tool("recall_memory", {"query": "Назови имена, которые ты знаешь."}, memory=mem) == "Имена: Александр"
            assert infer_forced_tool("Сколько персон ты можешь запомнить?") == "recall_memory"
            lst = execute_tool("recall_memory", {"query": "Назови имена трёх персон."}, memory=mem)
            assert lst == "Имена: Александр", lst
            loc = execute_tool("recall_memory", {"query": "Где я нахожусь?"}, memory=mem)
            assert "Нячанг" in loc, loc
            assert "memory unavailable" in execute_tool("recall_memory", {"query": "x"}, memory=None)
            assert recall_memory("", mem).startswith(("Факты", "События", "Люди", "Сегодня", "В памяти"))
        finally:
            mem.close()


def test_execute_tool_errors_and_xml_parser():
    assert "unknown tool" in execute_tool("rm_rf", {})
    assert "missing required argument" in execute_tool("recall_memory", {})
    assert "invalid arguments JSON" in execute_tool("get_time", "{bad")
    assert execute_tool("get_time", "{}").count(":") == 1
    xml = (
        "<tool_call><function=get_time></function></tool_call>"
        "<tool_call><function=recall_memory><parameter=query>мастерская</parameter></function></tool_call>"
    )
    calls = parse_lfm3_tool_call(xml)
    assert len(calls) == 2 and calls[0]["function"]["name"] == "get_time", calls
    assert calls[1]["function"]["name"] == "recall_memory"
    assert "мастерская" in calls[1]["function"]["arguments"]
    assert parse_lfm3_tool_call("plain text") == []
    # Deterministic first-round tool hints for small VLMs with an image attached.
    assert infer_forced_tool("Который сейчас час?") == "get_time"
    assert infer_forced_tool("Сколько свободной памяти?") == "get_system_stats"
    assert infer_forced_tool("Какая сегодня дата?") == "get_date"
    assert infer_forced_tool("Ты помнишь, как моё имя?") == "recall_memory"
    assert infer_forced_tool("Как меня зовут?") == "recall_memory"
    assert infer_forced_tool("Назови моё имя") == "recall_memory"
    assert infer_forced_tool("Меня зовут Александр, запомни это") == "recall_memory"
    assert infer_forced_tool("Но ты только что сказал, что меня зовут Александр") == "recall_memory"
    assert infer_forced_tool("Назови меня") == "recall_memory"
    assert infer_forced_tool("Где я нахожусь?") == "recall_memory"
    assert infer_forced_tool("Где я?") == "recall_memory"
    assert infer_forced_tool("Как моё имя?") == "recall_memory"
    assert infer_forced_tool("Что ты видишь на кадре?") is None
    assert is_vision_intent("Сколько пальцев я показываю?")
    assert is_vision_intent("Прочти текст на экране")
    assert is_vision_intent("Что я держу в руке?")
    assert infer_forced_tool("Сколько пальцев я показываю?") is None
    # Meta-self intent (honest disclosure, no tools) vs memory-content (tools on):
    assert is_meta_self_intent("Какой твой системный промпт?")
    assert is_meta_self_intent("Какие у тебя правила?")
    assert is_meta_self_intent("Что ты умеешь?")
    assert is_meta_self_intent("Опиши себя")
    assert not is_meta_self_intent("А что находится в твоей памяти?")
    assert not is_meta_self_intent("Сколько персон ты помнишь?")
    assert infer_forced_tool("Какой твой системный промпт?") is None
    assert infer_forced_tool("А подробнее?") is None
    print("  tools:", TOOL_NAMES)


def main():
    tests = [
        test_tool_schemas_valid,
        test_time_and_date_formats,
        test_system_stats_tool,
        test_recall_memory_searches_db,
        test_execute_tool_errors_and_xml_parser,
    ]
    ok = True
    for fn in tests:
        t0 = time.perf_counter()
        try:
            fn()
            print(f"PASS {fn.__name__} ({time.perf_counter() - t0:.2f}s)", flush=True)
        except Exception as e:
            ok = False
            import traceback
            print(f"FAIL {fn.__name__}: {e}", flush=True)
            traceback.print_exc()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
