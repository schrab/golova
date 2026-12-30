#!/usr/bin/env python3
"""Tests for bounded tool loop: parsed tool_calls, XML fallback, cap, repeated-call nudge."""

import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from app.tools import run_tool_loop, parse_lfm3_tool_call


def test_openai_tool_calls_then_final():
    calls = {"n": 0, "seen_messages": [], "tools_seen": []}
    tool_call = {
        "id": "call_1", "type": "function",
        "function": {"name": "get_time", "arguments": "{}"},
    }

    def stream_fn(messages, tools):
        calls["n"] += 1
        calls["tools_seen"].append(tools)
        calls["seen_messages"].append([dict(m) for m in messages])
        if calls["n"] == 1:
            yield ("", {"done": True, "tool_calls": [tool_call]})
        else:
            assert any(m.get("role") == "tool" and m.get("content") == "14:05" for m in messages), messages
            yield ("Сейчас ", {})
            yield ("14:05.", {"done": True})

    executed = []
    def exec_fn(name, args):
        executed.append((name, args))
        return "14:05"

    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "time?"}]
    chunks = []
    text, meta, records = run_tool_loop(
        stream_fn, messages, [{"type": "function", "function": {"name": "get_time"}}],
        exec_fn, max_tool_rounds=3, on_content=chunks.append,
    )
    assert text == "Сейчас 14:05.", text
    assert "".join(chunks) == "Сейчас 14:05.", chunks
    assert executed == [("get_time", {})], executed
    assert len(records) == 1 and records[0]["result"] == "14:05"
    assert messages[-1] == {"role": "assistant", "content": "Сейчас 14:05."}
    assert messages[-2]["role"] == "tool" and messages[-2]["content"] == "14:05"
    assert calls["n"] == 2 and calls["tools_seen"][0] and calls["tools_seen"][1]


def test_xml_tool_call_fallback():
    xml = "<tool_call><function=recall_memory><parameter=query>мастерская</parameter></function></tool_call>"
    calls = {"n": 0}
    def stream_fn(messages, tools):
        calls["n"] += 1
        if calls["n"] == 1:
            yield (xml, {"done": True})
        else:
            assert any(m.get("role") == "tool" and "мастерская" in m.get("content", "") for m in messages)
            yield ("В памяти есть мастерская.", {"done": True})

    def exec_fn(name, args):
        assert name == "recall_memory" and args == {"query": "мастерская"}, (name, args)
        return "Факты: это мастерская"

    messages = [{"role": "user", "content": "что там?"}]
    chunks = []
    text, meta, records = run_tool_loop(
        stream_fn, messages, [{"type": "function", "function": {"name": "recall_memory"}}],
        exec_fn, max_tool_rounds=3, on_content=chunks.append,
    )
    assert text == "В памяти есть мастерская.", text
    assert chunks == ["В памяти есть мастерская."], chunks  # XML itself was not streamed
    assert len(records) == 1 and records[0]["name"] == "recall_memory"
    assert calls["n"] == 2


def test_loop_cap_forces_final_without_tools():
    calls = {"n": 0, "tools": []}
    def stream_fn(messages, tools):
        calls["n"] += 1
        calls["tools"].append(tools)
        if tools is not None:
            yield ("", {"done": True, "tool_calls": [{
                "id": f"c{calls['n']}", "type": "function",
                "function": {"name": "get_time", "arguments": "{}"},
            }]})
        else:
            assert calls["n"] >= 3
            yield ("Финальный ответ.", {"done": True})

    messages = [{"role": "user", "content": "time?"}]
    chunks = []
    text, meta, records = run_tool_loop(
        stream_fn, messages, [{"type": "function", "function": {"name": "get_time"}}],
        lambda n, a: "14:05", max_tool_rounds=2, on_content=chunks.append,
    )
    assert text == "Финальный ответ." and chunks == ["Финальный ответ."]
    assert calls["tools"][-1] is None, calls["tools"]
    assert sum(1 for t in calls["tools"] if t is not None) <= 2
    assert len(records) >= 2


def test_repeated_tool_call_nudges_and_forces_final():
    calls = {"n": 0, "tools": []}
    same = {"id": "dup", "type": "function", "function": {"name": "get_time", "arguments": "{}"}}
    def stream_fn(messages, tools):
        calls["n"] += 1
        calls["tools"].append(tools)
        if tools is not None:
            yield ("", {"done": True, "tool_calls": [same]})
        else:
            assert any("уже вызывался" in str(m.get("content")) or "already called" in str(m.get("content")).lower() for m in messages), messages
            yield ("Уже ответил: 14:05.", {"done": True})

    executions = []
    messages = [{"role": "user", "content": "time?"}]
    text, meta, records = run_tool_loop(
        stream_fn, messages, [{"type": "function", "function": {"name": "get_time"}}],
        lambda n, a: executions.append((n, a)) or "14:05",
        max_tool_rounds=3,
    )
    assert text == "Уже ответил: 14:05.", text
    assert executions == [("get_time", {})], executions  # repeated call not executed twice
    assert calls["tools"][-1] is None, calls["tools"]
    assert any("уже вызывался" in str(m.get("content")) for m in messages)


def main():
    tests = [
        test_openai_tool_calls_then_final,
        test_xml_tool_call_fallback,
        test_loop_cap_forces_final_without_tools,
        test_repeated_tool_call_nudges_and_forces_final,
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
