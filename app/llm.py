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

"""LLM — Ollama or OpenAI-compatible backend (llama.cpp).

Supports single-turn legacy prompts (generate_stream) and the message+tools
API used by the tool loop (generate_stream_messages). OpenAI-compatible
streaming parses both content deltas and tool_calls deltas; the final done
metadata carries tool_calls when present.
"""

import httpx
import json
import os
from typing import Optional, Iterator, Dict, Any


class LLM:
    def __init__(
        self,
        model: str = "",
        base_url: str = "http://localhost:8080",
        backend: str = "openai",
        max_tokens: int = 512,
        temperature: float = 0.7,
        system_prompt: str = "",
        timeout: float = 120.0,
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.backend = (backend or "openai").lower()
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.system_prompt = system_prompt
        self.timeout = timeout
        self._loaded = False

    def load(self) -> bool:
        try:
            with httpx.Client(timeout=10.0) as client:
                if self.backend == "openai":
                    r = client.get(f"{self.base_url}/v1/models")
                    if r.status_code != 200:
                        return False
                    models = [m.get("id", "") for m in r.json().get("data", [])]
                    if not models:
                        return False
                    if not self.model or self.model not in models:
                        self.model = models[0]
                else:
                    r = client.get(f"{self.base_url}/api/tags")
                    if r.status_code != 200:
                        return False
                    names = [m.get("name", "") for m in r.json().get("models", [])]
                    base = self.model.split(":")[0]
                    if base not in [n.split(":")[0] for n in names] and self.model not in names:
                        print(f"Model '{self.model}' not found. Available: {', '.join(names)}")
                        return False
            self._loaded = True
            return True
        except Exception as e:
            print(f"LLM connection error: {e}")
            return False

    def _messages(
        self, prompt: str, system_prompt: Optional[str] = None,
        few_shot: Optional[list[dict]] = None,
    ) -> list:
        msgs = []
        sp = system_prompt or self.system_prompt
        if sp:
            msgs.append({"role": "system", "content": sp})
        if few_shot:
            msgs.extend(few_shot)
        msgs.append({"role": "user", "content": prompt})
        return msgs

    def _messages_multimodal(
        self, prompt: str, images_b64: list[str],
        system_prompt: Optional[str] = None,
        few_shot: Optional[list[dict]] = None,
    ) -> list:
        msgs = []
        sp = system_prompt or self.system_prompt
        if sp:
            msgs.append({"role": "system", "content": sp})
        if few_shot:
            msgs.extend(few_shot)
        content: list[dict] = [{"type": "text", "text": prompt}]
        for b64 in images_b64:
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
            })
        msgs.append({"role": "user", "content": content})
        return msgs

    def generate_stream_messages(
        self,
        messages: list[dict],
        *,
        tools: Optional[list[dict]] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        tool_choice: Optional[str] = "auto",
    ) -> Iterator[tuple]:
        """Stream chat completions for a full message list, optionally with tools."""
        if not self._loaded:
            yield ("", {})
            return
        mt = max_tokens or self.max_tokens
        t = temperature if temperature is not None else self.temperature
        msgs = list(messages)
        if self.backend == "openai":
            yield from self._stream_openai(msgs, mt, t, tools=tools, tool_choice=tool_choice)
        else:
            yield from self._stream_ollama(msgs, mt, t)

    def generate_stream(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        images_b64: Optional[list[str]] = None,
        few_shot: Optional[list[dict]] = None,
        messages: Optional[list[dict]] = None,
        tools: Optional[list[dict]] = None,
        tool_choice: Optional[str] = "auto",
    ) -> Iterator[tuple]:
        """Yields (content, metadata) tuples. Pass images_b64 for multimodal VLM requests.

        Legacy single-turn entry point (presence/summarizer/tests); new chat flow
        uses generate_stream_messages() with ConversationHistory + run_tool_loop.
        """
        if not self._loaded:
            yield ("", {})
            return
        mt = max_tokens or self.max_tokens
        t = temperature if temperature is not None else self.temperature
        if messages is not None:
            msgs = list(messages)
        elif images_b64:
            msgs = self._messages_multimodal(prompt, images_b64, system_prompt, few_shot)
        else:
            msgs = self._messages(prompt, system_prompt, few_shot)

        if self.backend == "openai":
            yield from self._stream_openai(msgs, mt, t, tools=tools, tool_choice=tool_choice)
        else:
            yield from self._stream_ollama(msgs, mt, t)

    @staticmethod
    def _apply_sampling_env(body: dict) -> None:
        """Optional LFM3/model-card sampling overrides from environment."""
        specs = (
            ("VLM_TOP_K", "top_k", int),
            ("VLM_TOP_P", "top_p", float),
            ("VLM_MIN_P", "min_p", float),
        )
        for env_name, key, cast in specs:
            raw = os.getenv(env_name)
            if raw is None or not str(raw).strip():
                continue
            try:
                val = cast(str(raw).strip())
                if key == "top_k" and val <= 0:
                    continue
                body[key] = val
            except (TypeError, ValueError):
                pass

    def _stream_openai(
        self, messages, max_tokens, temperature,
        tools: Optional[list[dict]] = None,
        tool_choice: Optional[str] = "auto",
    ) -> Iterator[tuple]:
        try:
            with httpx.Client(timeout=self.timeout) as client:
                body = {
                    "model": self.model, "messages": messages, "stream": True,
                    "max_tokens": max_tokens, "temperature": temperature,
                }
                if tools:
                    body["tools"] = tools
                    if tool_choice:
                        body["tool_choice"] = tool_choice
                self._apply_sampling_env(body)
                # Qwen3-VL-2B repeats sentences without a light repeat_penalty;
                # 1.05 stops loops without penalising repeated names (1.15
                # corrupted "Александр" -> "Альберт" when name appeared in
                # speaker + memory). Qwen3.5/LFM3 prefer env-specific values.
                try:
                    rp = float(os.getenv("VLM_REPEAT_PENALTY", "1.05"))
                except ValueError:
                    rp = 1.05
                if rp > 1.0:
                    body["repeat_penalty"] = rp
                reasoning_chars = 0
                saw_content = False
                tool_calls_acc: dict[int, dict] = {}
                finish_reason = None
                last_timings: dict = {}
                prompt_tokens_seen = None

                def _tool_calls_list() -> list[dict]:
                    out = []
                    for idx in sorted(tool_calls_acc):
                        slot = tool_calls_acc[idx]
                        fn = slot.get("function") or {}
                        if not str(fn.get("name") or "").strip():
                            continue
                        out.append({
                            "id": slot.get("id") or f"call_{idx}",
                            "type": slot.get("type") or "function",
                            "function": {
                                "name": str(fn.get("name") or "").strip(),
                                "arguments": str(fn.get("arguments") or "{}"),
                            },
                        })
                    return out

                def _done_meta(extra: Optional[dict] = None) -> dict:
                    meta = {"done": True}
                    calls = _tool_calls_list()
                    if calls:
                        meta["tool_calls"] = calls
                    if last_timings:
                        meta["timings"] = dict(last_timings)
                    if prompt_tokens_seen is not None:
                        meta["prompt_tokens"] = prompt_tokens_seen
                    if extra:
                        meta.update(extra)
                    return meta

                def _warn_if_thinking_leaked() -> None:
                    # Qwen3.5 templates think unless --chat-template-kwargs
                    # '{"enable_thinking":false}' is honored. If only
                    # reasoning_content arrived (empty content), flag it.
                    if not saw_content and reasoning_chars > 0:
                        print(
                            f"[llm] thinking leaked: reasoning_content={reasoning_chars} chars, content empty",
                            flush=True,
                        )

                with client.stream("POST", f"{self.base_url}/v1/chat/completions", json=body) as r:
                    if r.status_code != 200:
                        err = r.read().decode(errors="replace")[:300]
                        print(f"\n  [LLM error {r.status_code}] {err}")
                        yield ("", {})
                        return
                    for line in r.iter_lines():
                        if not line or not line.strip().startswith("data:"):
                            continue
                        line = line.strip()
                        if line == "data: [DONE]":
                            _warn_if_thinking_leaked()
                            yield ("", _done_meta())
                            return
                        try:
                            data = json.loads(line[5:])
                            if isinstance(data.get("timings"), dict):
                                last_timings.update(data["timings"])
                            usage = data.get("usage")
                            if isinstance(usage, dict) and usage.get("prompt_tokens") is not None:
                                prompt_tokens_seen = usage.get("prompt_tokens")
                            choice = (data.get("choices") or [{}])[0]
                            if choice.get("finish_reason"):
                                finish_reason = choice.get("finish_reason")
                            delta = choice.get("delta") or {}
                            for tc in delta.get("tool_calls") or []:
                                if not isinstance(tc, dict):
                                    continue
                                try:
                                    idx = int(tc.get("index", 0) or 0)
                                except (TypeError, ValueError):
                                    idx = 0
                                slot = tool_calls_acc.setdefault(idx, {
                                    "id": "", "type": "function",
                                    "function": {"name": "", "arguments": ""},
                                })
                                if tc.get("id"):
                                    slot["id"] = str(tc["id"])
                                if tc.get("type"):
                                    slot["type"] = str(tc["type"])
                                fn = tc.get("function") or {}
                                if fn.get("name") is not None:
                                    slot["function"]["name"] += str(fn.get("name") or "")
                                if fn.get("arguments") is not None:
                                    slot["function"]["arguments"] += str(fn.get("arguments") or "")
                            if usage:
                                _warn_if_thinking_leaked()
                                yield ("", _done_meta({"eval_count": usage.get("completion_tokens", 0)}))
                                return
                            reasoning = delta.get("reasoning_content") or delta.get("reasoning") or ""
                            if reasoning:
                                reasoning_chars += len(reasoning)
                            content = delta.get("content", "")
                            if content:
                                saw_content = True
                                yield (content, {})
                        except json.JSONDecodeError:
                            continue
                    _warn_if_thinking_leaked()
                    yield ("", _done_meta())
        except Exception as e:
            print(f"LLM stream error: {e}")
            yield ("", {})

    def _stream_ollama(self, messages, max_tokens, temperature) -> Iterator[tuple]:
        try:
            with httpx.Client(timeout=self.timeout) as client:
                with client.stream("POST", f"{self.base_url}/api/chat", json={
                    "model": self.model, "messages": messages, "stream": True,
                    "keep_alive": "1h",
                    "options": {"num_predict": max_tokens, "temperature": temperature},
                }) as r:
                    if r.status_code != 200:
                        yield ("", {})
                        return
                    for line in r.iter_lines():
                        if not line:
                            continue
                        try:
                            data = json.loads(line)
                            content = data.get("message", {}).get("content", "")
                            done = data.get("done", False)
                            meta = {}
                            if done:
                                meta = {"done": True, "eval_count": data.get("eval_count", 0)}
                            if content:
                                yield (content, meta)
                            elif done:
                                yield ("", meta)
                        except json.JSONDecodeError:
                            continue
        except Exception as e:
            print(f"LLM stream error: {e}")
            yield ("", {})

    def health_check(self) -> bool:
        if not self._loaded:
            return False
        try:
            with httpx.Client(timeout=5.0) as client:
                url = f"{self.base_url}/v1/models" if self.backend == "openai" else f"{self.base_url}/api/tags"
                return client.get(url).status_code == 200
        except Exception:
            return False

    def unload(self):
        self._loaded = False
