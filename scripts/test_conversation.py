#!/usr/bin/env python3
"""Tests for app.conversation.ConversationHistory: add/trim/token budget/images."""

import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from app.conversation import ConversationHistory, estimate_message_tokens, IMAGE_TOKEN_COST


def test_add_and_snapshot():
    h = ConversationHistory(max_turns=4, max_tokens=1500)
    h.add_user("Привет, как дела?")
    h.add_assistant("Всё хорошо, чем помочь?")
    h.add_user("Который час?")
    h.add_assistant("Сейчас 14:05.")
    snap = h.snapshot("SYSTEM PROMPT", few_shot=None)
    assert snap[0] == {"role": "system", "content": "SYSTEM PROMPT"}
    roles = [m["role"] for m in snap[1:]]
    assert roles == ["user", "assistant", "user", "assistant"], roles
    assert snap[1]["content"] == "Привет, как дела?"
    assert snap[-1]["content"] == "Сейчас 14:05."
    # snapshot is a copy, mutating it must not change history
    snap[-1]["content"] = "MUTATED"
    assert h.messages[-1]["content"] == "Сейчас 14:05."


def test_trim_max_turns():
    h = ConversationHistory(max_turns=2, max_tokens=10000)
    for i in range(5):
        h.add_user(f"вопрос {i}")
        h.add_assistant(f"ответ {i}")
    assert len(h.messages) == 4
    assert h.messages[0]["content"] == "вопрос 3"
    assert h.messages[1]["content"] == "ответ 3"
    assert h.messages[2]["content"] == "вопрос 4"
    h.add_user("шестой вопрос")
    h.add_assistant("шестой ответ")
    assert h.messages[0]["content"] == "вопрос 4"
    assert len([m for m in h.messages if m["role"] == "user"]) == 2


def test_trim_token_budget():
    h = ConversationHistory(max_turns=20, max_tokens=80)
    h.add_user("короткий старый вопрос")
    h.add_assistant("короткий старый ответ")
    old_len = len(h.messages)
    h.add_user("новый вопрос")
    h.add_assistant("x" * 400)  # ~100 tokens alone > budget
    h.add_user("последний вопрос")
    h.add_assistant("кратко")
    assert h.tokens() <= 80 or len(h.messages) <= 2, (h.tokens(), h.messages)
    # newest turn survives
    users = [m for m in h.messages if m["role"] == "user"]
    assert users[-1]["content"] == "последний вопрос"
    assert any(m.get("content") == "кратко" for m in h.messages)


def test_images_kept_only_on_latest_turn():
    h = ConversationHistory(max_turns=6, max_tokens=10000)
    h.add_user("первый кадр", image_b64="AAA")
    h.add_assistant("вижу стол")
    assert isinstance(h.messages[0]["content"], list)
    assert any(p.get("type") == "image_url" for p in h.messages[0]["content"])
    h.add_user("второй кадр", image_b64="BBB")
    h.add_assistant("вижу чашку")
    first = h.messages[0]
    second = h.messages[2]
    assert isinstance(first["content"], str) and "первый кадр" in first["content"]
    assert isinstance(second["content"], list)
    assert any(p.get("type") == "image_url" and "BBB" in p["image_url"]["url"] for p in second["content"])
    assert h.snapshot("S")[3]["role"] == "user"


def test_tool_messages_extend_and_trim():
    h = ConversationHistory(max_turns=2, max_tokens=2000)
    h.extend([
        {"role": "user", "content": "Который час?"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "get_time", "arguments": "{}"}}
        ]},
        {"role": "tool", "tool_call_id": "c1", "name": "get_time", "content": "14:05"},
        {"role": "assistant", "content": "Сейчас 14:05."},
    ])
    roles = [m["role"] for m in h.snapshot_messages()]
    assert roles == ["user", "assistant", "tool", "assistant"], roles
    assert h.snapshot_messages()[1]["tool_calls"][0]["function"]["name"] == "get_time"
    h.add_user("а подробнее?")
    h.add_assistant("Да, 14 часов 5 минут.")
    assert len([m for m in h.messages if m["role"] == "user"]) == 2


def test_age_expiry():
    import time as _time
    h = ConversationHistory(max_turns=10, max_tokens=10000, max_age_secs=600)
    h.add_user("старый вопрос")
    h.add_assistant("старый ответ")
    for m in h.messages:
        m["_ts"] = _time.time() - 601
    h.add_user("новый вопрос")
    texts = [str(m.get("content")) for m in h.snapshot_messages()]
    assert texts == ["новый вопрос"], texts


def test_env_defaults_and_clear():
    old_t = __import__("os").environ.get("CONVERSATION_MAX_TURNS")
    old_k = __import__("os").environ.get("CONVERSATION_MAX_TOKENS")
    __import__("os").environ["CONVERSATION_MAX_TURNS"] = "3"
    __import__("os").environ["CONVERSATION_MAX_TOKENS"] = "500"
    try:
        h = ConversationHistory()
        assert h.max_turns == 3 and h.max_tokens == 500
        h.add_user("hi")
        assert len(h) == 1
        h.clear()
        assert len(h) == 0 and h.tokens() == 0
    finally:
        if old_t is None: __import__("os").environ.pop("CONVERSATION_MAX_TURNS", None)
        else: __import__("os").environ["CONVERSATION_MAX_TURNS"] = old_t
        if old_k is None: __import__("os").environ.pop("CONVERSATION_MAX_TOKENS", None)
        else: __import__("os").environ["CONVERSATION_MAX_TOKENS"] = old_k


def test_image_token_estimate():
    msg = {"role": "user", "content": [
        {"type": "text", "text": "describe"},
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAA"}},
    ]}
    assert estimate_message_tokens(msg) >= IMAGE_TOKEN_COST


def main():
    tests = [
        test_add_and_snapshot,
        test_trim_max_turns,
        test_trim_token_budget,
        test_images_kept_only_on_latest_turn,
        test_tool_messages_extend_and_trim,
        test_age_expiry,
        test_env_defaults_and_clear,
        test_image_token_estimate,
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
