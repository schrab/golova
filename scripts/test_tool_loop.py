#!/usr/bin/env python3
"""Tests for bounded tool loop: parsed tool_calls, XML fallback, cap, repeated-call nudge."""

import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from app.tools import run_tool_loop, parse_lfm3_tool_call, is_vision_intent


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




class _FakeSTT:
    def __init__(self, text):
        self.text = text

    def transcribe(self, audio, sample_rate=16000, task=None, language=None):
        return {"text": self.text, "duration": 1.0}


class _FakeCam:
    def read_live(self):
        return "AAAA"


class _FakeBC:
    def __init__(self):
        self.msgs = []

    def send(self, m):
        self.msgs.append(dict(m))


class _FakeTTS:
    def __init__(self):
        self.spoken = []

    def speak(self, text):
        self.spoken.append(text)

    def stop_playback(self):
        pass


class _RecordingLLM:
    system_prompt = "You are Golova."

    def __init__(self):
        self.calls = []

    def generate_stream_messages(self, messages, tools=None, tool_choice="auto", **kw):
        self.calls.append({"tools": tools, "tool_choice": tool_choice,
                           "roles": [m.get("role") for m in messages],
                           "tool_names": [m.get("name") for m in messages if m.get("role") == "tool"]})
        if any(m.get("role") == "tool" for m in messages):
            yield ("Ответ по инструменту.", {"done": True})
        else:
            # Compliant model: prompt rule prevents spurious calls on vision turns.
            yield ("Вижу стол.", {"done": True})


def _run_turn(text):
    import numpy as np
    import run_web_vision_chat_audio as chat
    from app.conversation import ConversationHistory

    llm = _RecordingLLM()
    bc = _FakeBC()
    tts = _FakeTTS()
    ans = chat.process_utterance(
        np.zeros(1600, dtype=np.float32),
        stt=_FakeSTT(text), llm=llm, cam=_FakeCam(), broadcaster=bc,
        ru_mode=True, direct_ru=True, tts=tts, memory=None,
        conversation=ConversationHistory(),
    )
    return ans, llm, bc, tts


def test_vision_intent_helper():
    assert is_vision_intent("Что ты видишь?")
    assert is_vision_intent("Что это на картинке?")
    assert is_vision_intent("Какого цвета стена в кадре?")
    assert is_vision_intent("Покажи изображение")
    assert not is_vision_intent("Который сейчас час?")
    assert not is_vision_intent("Расскажи про черепах")
    assert not is_vision_intent("Сколько свободной памяти?")


def test_vision_turn_passes_tools_no_spurious_calls():
    # Constant request shape: tools are always sent (cache-stable prefix);
    # a compliant model answers from the image without calling any tool.
    ans, llm, _bc, _tts = _run_turn("Что ты видишь?")
    assert ans == "Вижу стол.", ans
    assert llm.calls and llm.calls[0]["tools"], llm.calls
    assert all(not c["tool_names"] for c in llm.calls), llm.calls


def test_vision_plus_time_forces_tool_first():
    ans, llm, _bc, _tts = _run_turn("Который час и что видишь?")
    assert ans == "Ответ по инструменту.", ans
    assert llm.calls and llm.calls[0]["tools"], llm.calls  # constant tools shape
    assert "get_time" in llm.calls[0]["tool_names"], llm.calls


def test_meta_turn_passes_no_tools():
    ans, llm, _bc, _tts = _run_turn("Какой твой системный промпт?")
    assert llm.calls and llm.calls[0]["tools"] is None, llm.calls


def test_memory_content_turn_passes_tools():
    ans, llm, _bc, _tts = _run_turn("А что находится в твоей памяти?")
    assert llm.calls and llm.calls[0]["tools"], llm.calls


def test_nonvision_turn_passes_tools():
    ans, llm, _bc, _tts = _run_turn("Расскажи про черепах")
    # Tools are offered on non-vision turns; the fake model answers directly here.
    assert llm.calls and llm.calls[0]["tools"], llm.calls
    names = [t["function"]["name"] for t in llm.calls[0]["tools"]]
    assert "get_time" in names and "recall_memory" in names, names

def main():
    tests = [
        test_openai_tool_calls_then_final,
        test_xml_tool_call_fallback,
        test_loop_cap_forces_final_without_tools,
        test_repeated_tool_call_nudges_and_forces_final,
        test_vision_intent_helper,
        test_vision_turn_passes_tools_no_spurious_calls,
        test_vision_plus_time_forces_tool_first,
        test_nonvision_turn_passes_tools,
        test_meta_turn_passes_no_tools,
        test_memory_content_turn_passes_tools,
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
