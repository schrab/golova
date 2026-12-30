# SPDX-FileCopyrightText: Copyright (c) 2023-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Short-term conversation history for Golova's chat + tool loop.

Holds user/assistant/tool messages (without the stable system prompt / tool
schema prefix), trims oldest turns to a turn and token budget, and keeps only
the latest user image in history for follow-ups.
"""

from __future__ import annotations

import copy
import os
import time
from typing import Any, Optional

CHARS_PER_TOKEN = 4
IMAGE_TOKEN_COST = 300


def _env_int(name: str, default: int) -> int:
    try:
        v = int(float(os.getenv(name, str(default))))
        return v if v > 0 else default
    except Exception:
        return default


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, dict):
                if p.get("type") == "text":
                    parts.append(str(p.get("text") or ""))
                elif p.get("type") == "image_url":
                    parts.append(" ")
        return "".join(parts)
    return str(content or "")


def estimate_message_tokens(msg: dict[str, Any]) -> int:
    content = msg.get("content")
    tokens = 0
    if isinstance(content, list):
        for p in content:
            if not isinstance(p, dict):
                continue
            if p.get("type") == "text":
                t = str(p.get("text") or "")
                tokens += max(1, len(t) // CHARS_PER_TOKEN) if t else 0
            elif p.get("type") == "image_url":
                tokens += IMAGE_TOKEN_COST
    else:
        t = str(content or "")
        if t:
            tokens += max(1, len(t) // CHARS_PER_TOKEN)
    for tc in msg.get("tool_calls") or []:
        try:
            fn = tc.get("function") or {}
            tokens += max(1, len(str(fn.get("name") or "") + str(fn.get("arguments") or "")) // CHARS_PER_TOKEN)
        except Exception:
            tokens += 8
    return tokens


class ConversationHistory:
    """In-memory chat history with oldest-turn trimming and last-image retention."""

    def __init__(self, max_turns: Optional[int] = None, max_tokens: Optional[int] = None,
                 max_age_secs: Optional[int] = None):
        self.max_turns = int(max_turns if max_turns is not None else _env_int("CONVERSATION_MAX_TURNS", 4))
        self.max_tokens = int(max_tokens if max_tokens is not None else _env_int("CONVERSATION_MAX_TOKENS", 700))
        self.max_age_secs = int(max_age_secs if max_age_secs is not None else _env_int("CONVERSATION_MAX_AGE_SECS", 600))
        self.messages: list[dict[str, Any]] = []

    @staticmethod
    def _user_message(text: str, image_b64: Optional[str] = None) -> dict[str, Any]:
        text = str(text or "").strip()
        if image_b64:
            return {
                "role": "user",
                "content": [
                    {"type": "text", "text": text},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
                ],
            }
        return {"role": "user", "content": text}

    def add_user(self, text: str, image_b64: Optional[str] = None) -> dict[str, Any]:
        msg = self._user_message(text, image_b64)
        msg["_ts"] = time.time()
        self.messages.append(msg)
        self.trim()
        return msg

    def add_assistant(self, text: str) -> dict[str, Any]:
        msg = {"role": "assistant", "content": str(text or "").strip(), "_ts": time.time()}
        self.messages.append(msg)
        self.trim()
        return msg

    def extend(self, messages: list[dict[str, Any]]) -> None:
        for m in messages or []:
            if not isinstance(m, dict):
                continue
            role = m.get("role")
            if role in ("user", "assistant", "tool"):
                item = copy.deepcopy(m)
                item.setdefault("_ts", time.time())
                self.messages.append(item)
        self.trim()

    def reset(self) -> None:
        self.clear()

    def _expire_old(self) -> None:
        if not self.max_age_secs or self.max_age_secs <= 0:
            return
        cutoff = time.time() - float(self.max_age_secs)
        while self.messages:
            ts = self.messages[0].get("_ts")
            if ts is None or float(ts) >= cutoff:
                break
            starts = self._turn_starts()
            if len(starts) >= 2:
                del self.messages[starts[0]:starts[1]]
            else:
                del self.messages[0]

    def tokens(self) -> int:
        return sum(estimate_message_tokens(m) for m in self.messages)

    def clear(self) -> None:
        self.messages.clear()

    def _turn_starts(self) -> list[int]:
        return [i for i, m in enumerate(self.messages) if m.get("role") == "user"]

    @staticmethod
    def _strip_image(msg: dict[str, Any]) -> dict[str, Any]:
        content = msg.get("content")
        if not isinstance(content, list):
            return msg
        has_image = any(isinstance(p, dict) and p.get("type") == "image_url" for p in content)
        if not has_image:
            return msg
        texts = [str(p.get("text") or "") for p in content if isinstance(p, dict) and p.get("type") == "text"]
        out = copy.deepcopy(msg)
        out["content"] = " ".join(t for t in texts if t).strip()
        return out

    def trim(self, max_turns: Optional[int] = None, max_tokens: Optional[int] = None) -> None:
        self._expire_old()
        mt = self.max_turns if max_turns is None else int(max_turns)
        mk = self.max_tokens if max_tokens is None else int(max_tokens)
        # Drop oldest complete turns until turn/token budgets fit.
        while self.messages:
            starts = self._turn_starts()
            n_turns = len(starts)
            over_turns = n_turns > mt
            over_tokens = self.tokens() > mk
            if not over_turns and not over_tokens:
                break
            if n_turns >= 2:
                first_start = starts[0]
                next_start = starts[1]
                del self.messages[first_start:next_start]
            elif n_turns == 1 and len(self.messages) > 1:
                # single over-budget turn: drop messages before final assistant? drop oldest non-user
                idx = next((i for i, m in enumerate(self.messages) if m.get("role") != "user"), None)
                if idx is None:
                    break
                del self.messages[idx]
            else:
                # one user turn over token budget: keep it but strip older image
                break
        # Strip images from every user message except the latest one that has an image.
        last_img_idx = None
        for i, m in enumerate(self.messages):
            if m.get("role") != "user":
                continue
            c = m.get("content")
            if isinstance(c, list) and any(isinstance(p, dict) and p.get("type") == "image_url" for p in c):
                last_img_idx = i
        for i, m in enumerate(self.messages):
            if m.get("role") == "user" and i != last_img_idx:
                self.messages[i] = self._strip_image(m)
        # If still over token budget and only one turn, drop oldest non-assistant? Keep latest assistant if possible.
        while self.tokens() > mk and len(self.messages) > 1:
            # protect the current (last) user turn; drop earliest assistant/tool/user pair if multiple
            starts = self._turn_starts()
            if len(starts) >= 2:
                del self.messages[starts[0]:starts[1]]
            else:
                # drop tool/assistant messages before the last assistant, keep last user and last assistant
                idx = next((i for i, m in enumerate(self.messages) if m.get("role") in ("assistant", "tool")), None)
                if idx is None or idx >= len(self.messages) - 1:
                    break
                del self.messages[idx]

    def snapshot_messages(self) -> list[dict[str, Any]]:
        self.trim()
        return [{k: copy.deepcopy(v) for k, v in m.items() if not str(k).startswith("_")} for m in self.messages]

    def snapshot(self, system_prompt: str, few_shot: Optional[list[dict[str, Any]]] = None) -> list[dict[str, Any]]:
        """Stable system prompt (+ optional static few-shot) followed by trimmed history."""
        self.trim()
        out: list[dict[str, Any]] = []
        if system_prompt:
            out.append({"role": "system", "content": system_prompt})
        if few_shot:
            out.extend(copy.deepcopy(few_shot))
        out.extend({k: copy.deepcopy(v) for k, v in m.items() if not str(k).startswith("_")} for m in self.messages)
        return out

    def __len__(self) -> int:
        return len(self.messages)
