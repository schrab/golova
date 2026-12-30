# SPDX-FileCopyrightText: Copyright (c) 2023-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Externalized prompt packs (prompt-as-data) for Golova.

Schema v2 (default tool-oriented shape): short stable system_prompt, explicit
tool allowlist, optional few_shot, memory_summary prompt, name/fact extraction.
Schema v1 (legacy character packs such as golova_character.json / golova_en.json
/ golova_plain.json) remains readable with its persona/speaker/memory_labels
fields. The active pack resolves as:

    runtime_settings.json:prompt_pack -> GOLOVA_PROMPT_PACK -> prompts/golova.json

Invalid or missing packs never crash the service: the loader logs a warning
and returns a built-in minimal v2 pack. Packs are validated strictly, and
regexes are compiled once and cached on the PromptPack instance.
"""

from __future__ import annotations

import json
import os
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from string import Formatter
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PACK_REL = "prompts/golova.json"
SCHEMA_VERSION = 2
SUPPORTED_SCHEMA_VERSIONS = (1, 2)
PERSONA_MAX_TOKENS = 140
PERSONA_WARN_TOKENS = 130  # soft warning threshold: 10 tokens of grace before the clamp
CHARS_PER_TOKEN = 4

_TOP_KEYS_V1 = frozenset({
    "schema_version", "name", "language", "description", "persona", "few_shot",
    "speaker", "memory_labels", "summary", "recall_keywords",
    "name_extraction", "facts_extraction",
})
_TOP_KEYS_V2_REQUIRED = frozenset({
    "schema_version", "name", "language", "system_prompt", "tools", "few_shot",
    "memory_summary", "name_extraction", "facts_extraction",
})
_TOP_KEYS_V2_ALLOWED = _TOP_KEYS_V2_REQUIRED | frozenset({"description", "persona"})
_MEMORY_SUMMARY_V2_REQUIRED = frozenset({"system", "user_template"})
_MEMORY_SUMMARY_V2_ALLOWED = _MEMORY_SUMMARY_V2_REQUIRED | frozenset({"event_line", "empty_marker", "max_words"})
_DEFAULT_MEMORY_LABELS = {
    "today": "Today so far: {text}",
    "today_empty": "Today so far: nothing recorded yet.",
    "yesterday": "Yesterday: {text}",
    "recall_events": "Relevant earlier moments: {items}",
    "recall_event_line": "[{time}] Q: {q} A: {a}",
    "recall_separator": "; ",
    "facts": "Things you've been told about yourself: {facts}",
    "speaker_prefix": "Current speaker: ",
    "time_format": "%b %d %H:%M",
    "time_format_short": "%H:%M",
}
_DEFAULT_SPEAKER = {
    "known_named": "Speaking with {name}.",
    "known_unnamed": "Speaking with someone you have met before.",
    "unknown": "Speaking with someone you have not met before.",
    "name_ask_hint": "You have not learned their name yet — ask casually.",
    "returning_with_look": "Speaking with {name} (met {met}x).{look}",
    "returning_unnamed_with_look": "Speaking with someone you have met before (met {met}x).{look}",
}
# Internal defaults for legacy memory.build_prompt / presence helpers on ru v2
# packs (these speaker templates are NOT part of the v2 schema and never injected
# into the main chat system prompt; the chat flow uses history + tools).
_DEFAULT_SPEAKER_RU = {
    "known_named": "Собеседник: {name}.",
    "known_unnamed": "Собеседник: встречались раньше.",
    "unknown": "Собеседник: незнакомец.",
    "name_ask_hint": "You have not learned their name yet — ask casually.",
    "returning_with_look": "Speaking with {name} (met {met}x).{look}",
    "returning_unnamed_with_look": "Speaking with someone you have met before (met {met}x).{look}",
}
_DEFAULT_SUMMARY_TAIL = {
    "event_line": "[{time}] {speaker}: Q: {q} | A: {a}",
    "empty_marker": "(none)",
    "max_words": 50,
}
_SPEAKER_KEYS = frozenset({
    "known_named", "known_unnamed", "unknown", "name_ask_hint",
    "returning_with_look", "returning_unnamed_with_look",
})
_MEMORY_LABEL_KEYS = frozenset({
    "today", "today_empty", "yesterday", "recall_events", "recall_event_line",
    "recall_separator", "facts", "speaker_prefix", "time_format", "time_format_short",
})
_SUMMARY_KEYS = frozenset({
    "system", "user_template", "event_line", "empty_marker", "max_words",
})
_NAME_EXTRACTION_KEYS = frozenset({"patterns_ru", "patterns_en", "fallback_vlm_prompt"})
_FACTS_EXTRACTION_KEYS = frozenset({
    "trigger_patterns_ru", "trigger_patterns_en", "fallback_vlm_prompt",
})

_TEMPLATE_FIELDS = {
    "speaker": {
        "known_named": {"name"},
        "known_unnamed": set(),
        "unknown": set(),
        "name_ask_hint": set(),
        "returning_with_look": {"name", "met", "look"},
        "returning_unnamed_with_look": {"met", "look"},
    },
    "memory_labels": {
        "today": {"text"},
        "today_empty": set(),
        "yesterday": {"text"},
        "recall_events": {"items"},
        "recall_event_line": {"time", "q", "a"},
        "recall_separator": set(),
        "facts": {"facts"},
        "speaker_prefix": set(),
    },
    "summary": {
        "user_template": {"previous", "events"},
        "event_line": {"time", "speaker", "q", "a"},
    },
}


@dataclass(frozen=True)
class PromptPack:
    name: str
    language: str
    description: str
    persona: str
    few_shot: list
    speaker: dict
    memory_labels: dict
    summary: dict
    recall_keywords: tuple
    name_extraction: dict
    facts_extraction: dict
    path: str
    schema_version: int = SCHEMA_VERSION
    system_prompt: str = ""
    tools: tuple = ()
    _compiled: dict = field(default_factory=dict, repr=False, compare=False)

    @property
    def persona_tokens(self) -> int:
        """Cheap 4 chars/token estimate matching app.memory.estimate_tokens."""
        text = self.system_prompt or self.persona
        return 0 if not text else max(1, len(text) // CHARS_PER_TOKEN)

    def compiled_patterns(self, section: str, key: str) -> tuple:
        """Return cached compiled regexes for a pattern list in the pack."""
        if section not in ("name_extraction", "facts_extraction"):
            raise KeyError(section)
        cache_key = section + "." + key
        with _COMPILE_LOCK:
            cached = self._compiled.get(cache_key)
            if cached is not None:
                return cached
            raw = (self.name_extraction if section == "name_extraction" else self.facts_extraction).get(key)
            if not isinstance(raw, list):
                raw = []
            # English name patterns carry their own inline (?i:...) only where
            # intended; Russian patterns, and all fact triggers, are case-insensitive.
            flags = 0
            if section == "facts_extraction" or key.endswith("_ru"):
                flags = re.IGNORECASE
            compiled = tuple(re.compile(str(p), flags) for p in raw)
            self._compiled[cache_key] = compiled
            return compiled


_COMPILE_LOCK = threading.RLock()
_CACHE: dict = {}
_CACHE_LOCK = threading.RLock()


def available_packs_dir() -> Path:
    """Directory scanned by the control plane for selectable prompt packs."""
    return REPO_ROOT / "prompts"


def _runtime_settings_prompt_pack() -> Optional[str]:
    raw_path = (os.getenv("GOLOVA_RUNTIME_SETTINGS", "") or "").strip()
    p = Path(os.path.expanduser(raw_path)) if raw_path else (REPO_ROOT / "runtime_settings.json")
    try:
        if not p.is_file():
            return None
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None
    if isinstance(data, dict):
        val = data.get("prompt_pack")
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def resolve_prompt_pack_path(settings: Any = None) -> Path:
    """Resolve active pack: RuntimeSettings prompt_pack -> env -> default."""
    raw: Optional[str] = None
    if settings is not None:
        try:
            val = settings.get("prompt_pack")
            if isinstance(val, str) and val.strip():
                raw = val.strip()
        except Exception:
            raw = None
    if raw is None:
        raw = _runtime_settings_prompt_pack()
    if raw is None:
        raw = (os.getenv("GOLOVA_PROMPT_PACK", "") or "").strip() or DEFAULT_PACK_REL
    p = Path(os.path.expanduser(str(raw)))
    if not p.is_absolute():
        p = REPO_ROOT / p
    return p


def _check_exact_keys(section: str, data: Any, expected: frozenset) -> None:
    if not isinstance(data, dict):
        raise ValueError(f"{section}: expected object")
    keys = set(data.keys())
    missing = expected - keys
    extra = keys - expected
    if missing:
        raise ValueError(f"{section}: missing keys: {', '.join(sorted(missing))}")
    if extra:
        raise ValueError(f"{section}: extra keys: {', '.join(sorted(extra))}")


def _check_str(obj: dict, key: str, section: str, *, allow_empty: bool = True) -> str:
    val = obj.get(key)
    if not isinstance(val, str):
        raise ValueError(f"{section}.{key}: expected string")
    if not allow_empty and not val.strip():
        raise ValueError(f"{section}.{key}: must not be empty")
    return val


def _check_template(section: str, template: str, allowed: set) -> None:
    try:
        parts = list(Formatter().parse(template))
    except Exception as exc:
        raise ValueError(f"{section}: invalid template: {exc}")
    for _literal, field_name, _format_spec, _conversion in parts:
        if field_name is None:
            continue
        root = field_name.split(".")[0].split("[")[0]
        if root not in allowed:
            raise ValueError(f"{section}: unknown placeholder {{{root}}}")


def _check_regex_list(section: str, items: Any, key: str, flags: int) -> None:
    if not isinstance(items, list) or any(not isinstance(x, str) or not x for x in items):
        raise ValueError(f"{section}.{key}: expected list of non-empty regex strings")
    for pat in items:
        try:
            re.compile(pat, flags)
        except re.error as exc:
            raise ValueError(f"{section}.{key}: invalid regex: {exc}")


def _validate_extractions(data: Any) -> tuple[dict, dict]:
    name_ext = data.get("name_extraction")
    _check_exact_keys("pack.name_extraction", name_ext, _NAME_EXTRACTION_KEYS)
    _check_regex_list("pack.name_extraction", name_ext.get("patterns_ru"), "patterns_ru", re.IGNORECASE)
    _check_regex_list("pack.name_extraction", name_ext.get("patterns_en"), "patterns_en", 0)
    _check_str(name_ext, "fallback_vlm_prompt", "pack.name_extraction", allow_empty=False)

    facts_ext = data.get("facts_extraction")
    _check_exact_keys("pack.facts_extraction", facts_ext, _FACTS_EXTRACTION_KEYS)
    _check_regex_list(
        "pack.facts_extraction", facts_ext.get("trigger_patterns_ru"), "trigger_patterns_ru", re.IGNORECASE
    )
    _check_regex_list(
        "pack.facts_extraction", facts_ext.get("trigger_patterns_en"), "trigger_patterns_en", re.IGNORECASE
    )
    _check_str(facts_ext, "fallback_vlm_prompt", "pack.facts_extraction", allow_empty=False)
    return dict(name_ext), dict(facts_ext)


def _validate_v1(data: Any, path: Any) -> PromptPack:
    _check_exact_keys("pack", data, _TOP_KEYS_V1)
    version = data.get("schema_version")
    if isinstance(version, bool) or not isinstance(version, int):
        raise ValueError("pack.schema_version: expected integer")
    if version != 1:
        raise ValueError(f"pack.schema_version: unsupported version {version!r}")

    name = _check_str(data, "name", "pack", allow_empty=False).strip()
    language = _check_str(data, "language", "pack", allow_empty=False).strip()
    description = _check_str(data, "description", "pack")
    persona = _check_str(data, "persona", "pack")

    few_shot = data.get("few_shot")
    if not isinstance(few_shot, list):
        raise ValueError("pack.few_shot: expected list")
    for idx, item in enumerate(few_shot):
        _check_exact_keys(f"few_shot[{idx}]", item, frozenset({"role", "content"}))
        role = item.get("role")
        if role not in ("user", "assistant"):
            raise ValueError(f"few_shot[{idx}].role: expected user or assistant")
        if not isinstance(item.get("content"), str):
            raise ValueError(f"few_shot[{idx}].content: expected string")
    if few_shot and few_shot[0].get("role") != "user":
        raise ValueError("pack.few_shot: must start with a user message")

    speaker = data.get("speaker")
    _check_exact_keys("pack.speaker", speaker, _SPEAKER_KEYS)
    for key in _SPEAKER_KEYS:
        _check_str(speaker, key, "pack.speaker")
        _check_template("pack.speaker." + key, speaker[key], _TEMPLATE_FIELDS["speaker"][key])

    labels = data.get("memory_labels")
    _check_exact_keys("pack.memory_labels", labels, _MEMORY_LABEL_KEYS)
    for key in _MEMORY_LABEL_KEYS:
        _check_str(labels, key, "pack.memory_labels")
        if key in _TEMPLATE_FIELDS["memory_labels"]:
            _check_template(
                "pack.memory_labels." + key,
                labels[key],
                _TEMPLATE_FIELDS["memory_labels"][key],
            )

    summary = data.get("summary")
    _check_exact_keys("pack.summary", summary, _SUMMARY_KEYS)
    for key in ("system", "user_template", "event_line", "empty_marker"):
        _check_str(summary, key, "pack.summary", allow_empty=(key == "empty_marker"))
    for key in ("user_template", "event_line"):
        _check_template(
            "pack.summary." + key,
            summary[key],
            _TEMPLATE_FIELDS["summary"][key],
        )
    max_words = summary.get("max_words")
    if isinstance(max_words, bool) or not isinstance(max_words, int) or max_words <= 0:
        raise ValueError("pack.summary.max_words: expected positive integer")

    keywords = data.get("recall_keywords")
    if not isinstance(keywords, list) or any(not isinstance(x, str) or not x for x in keywords):
        raise ValueError("pack.recall_keywords: expected list of non-empty strings")

    name_ext, facts_ext = _validate_extractions(data)

    pack = PromptPack(
        name=name,
        language=language,
        description=description,
        persona=persona,
        few_shot=[dict(item) for item in few_shot],
        speaker=dict(speaker),
        memory_labels=dict(labels),
        summary=dict(summary),
        recall_keywords=tuple(keywords),
        name_extraction=name_ext,
        facts_extraction=facts_ext,
        path=str(path),
        schema_version=1,
        system_prompt=persona,
        tools=(),
    )
    for section, key in (
        ("name_extraction", "patterns_ru"),
        ("name_extraction", "patterns_en"),
        ("facts_extraction", "trigger_patterns_ru"),
        ("facts_extraction", "trigger_patterns_en"),
    ):
        pack.compiled_patterns(section, key)
    return pack


def _validate_v2(data: Any, path: Any) -> PromptPack:
    if not isinstance(data, dict):
        raise ValueError("pack: expected object")
    keys = set(data.keys())
    missing = _TOP_KEYS_V2_REQUIRED - keys
    extra = keys - _TOP_KEYS_V2_ALLOWED
    if missing:
        raise ValueError(f"pack: missing keys: {', '.join(sorted(missing))}")
    if extra:
        raise ValueError(f"pack: extra keys: {', '.join(sorted(extra))}")
    version = data.get("schema_version")
    if isinstance(version, bool) or not isinstance(version, int) or version != 2:
        raise ValueError(f"pack.schema_version: expected 2, got {version!r}")

    name = _check_str(data, "name", "pack", allow_empty=False).strip()
    language = _check_str(data, "language", "pack", allow_empty=False).strip()
    description = _check_str(data, "description", "pack") if "description" in data else ""
    if "persona" in data:
        _check_str(data, "persona", "pack")
    system_prompt = _check_str(data, "system_prompt", "pack", allow_empty=False).strip()

    tools_raw = data.get("tools")
    if not isinstance(tools_raw, list):
        raise ValueError("pack.tools: expected list of tool names")
    tool_names: list[str] = []
    for idx, item in enumerate(tools_raw):
        if isinstance(item, str):
            tname = item.strip()
        elif isinstance(item, dict):
            tname = str(item.get("name") or "").strip()
            if not tname:
                raise ValueError(f"pack.tools[{idx}].name: expected non-empty string")
        else:
            raise ValueError(f"pack.tools[{idx}]: expected tool name string")
        if not tname:
            raise ValueError(f"pack.tools[{idx}]: empty tool name")
        try:
            from app.tools import TOOL_NAMES
            if tname not in TOOL_NAMES:
                raise ValueError(f"pack.tools[{idx}]: unknown tool {tname!r}")
        except ImportError:
            pass
        if tname in tool_names:
            raise ValueError(f"pack.tools[{idx}]: duplicate tool {tname!r}")
        if tname not in system_prompt:
            raise ValueError(
                f"pack.tools[{idx}]: tool {tname!r} is not listed in system_prompt (explicit allowlist required)"
            )
        tool_names.append(tname)

    few_shot = data.get("few_shot")
    if not isinstance(few_shot, list):
        raise ValueError("pack.few_shot: expected list")
    for idx, item in enumerate(few_shot):
        _check_exact_keys(f"few_shot[{idx}]", item, frozenset({"role", "content"}))
        role = item.get("role")
        if role not in ("user", "assistant"):
            raise ValueError(f"few_shot[{idx}].role: expected user or assistant")
        if not isinstance(item.get("content"), str):
            raise ValueError(f"few_shot[{idx}].content: expected string")
    if few_shot and few_shot[0].get("role") != "user":
        raise ValueError("pack.few_shot: must start with a user message")

    mem = data.get("memory_summary")
    if not isinstance(mem, dict):
        raise ValueError("pack.memory_summary: expected object")
    m_missing = _MEMORY_SUMMARY_V2_REQUIRED - set(mem.keys())
    m_extra = set(mem.keys()) - _MEMORY_SUMMARY_V2_ALLOWED
    if m_missing:
        raise ValueError(f"pack.memory_summary: missing keys: {', '.join(sorted(m_missing))}")
    if m_extra:
        raise ValueError(f"pack.memory_summary: extra keys: {', '.join(sorted(m_extra))}")
    sum_system = _check_str(mem, "system", "pack.memory_summary", allow_empty=False)
    sum_user = _check_str(mem, "user_template", "pack.memory_summary", allow_empty=False)
    _check_template("pack.memory_summary.user_template", sum_user, {"previous", "events"})
    event_line = mem.get("event_line", _DEFAULT_SUMMARY_TAIL["event_line"])
    empty_marker = mem.get("empty_marker", _DEFAULT_SUMMARY_TAIL["empty_marker"])
    max_words = mem.get("max_words", _DEFAULT_SUMMARY_TAIL["max_words"])
    if not isinstance(event_line, str):
        raise ValueError("pack.memory_summary.event_line: expected string")
    _check_template("pack.memory_summary.event_line", event_line, _TEMPLATE_FIELDS["summary"]["event_line"])
    if not isinstance(empty_marker, str):
        raise ValueError("pack.memory_summary.empty_marker: expected string")
    if isinstance(max_words, bool) or not isinstance(max_words, int) or max_words <= 0:
        raise ValueError("pack.memory_summary.max_words: expected positive integer")
    summary = {
        "system": sum_system,
        "user_template": sum_user,
        "event_line": event_line,
        "empty_marker": empty_marker,
        "max_words": max_words,
    }
    name_ext, facts_ext = _validate_extractions(data)

    pack = PromptPack(
        name=name,
        language=language,
        description=description,
        persona="",
        few_shot=[dict(item) for item in few_shot],
        speaker=dict(_DEFAULT_SPEAKER_RU if language.lower().startswith("ru") else _DEFAULT_SPEAKER),
        memory_labels=dict(_DEFAULT_MEMORY_LABELS),
        summary=summary,
        recall_keywords=(),
        name_extraction=name_ext,
        facts_extraction=facts_ext,
        path=str(path),
        schema_version=2,
        system_prompt=system_prompt,
        tools=tuple(tool_names),
    )
    for section, key in (
        ("name_extraction", "patterns_ru"),
        ("name_extraction", "patterns_en"),
        ("facts_extraction", "trigger_patterns_ru"),
        ("facts_extraction", "trigger_patterns_en"),
    ):
        pack.compiled_patterns(section, key)
    return pack


def _validate_and_build(data: Any, path: Any) -> PromptPack:
    if not isinstance(data, dict):
        raise ValueError("pack: expected object")
    version = data.get("schema_version")
    if isinstance(version, bool) or not isinstance(version, int):
        raise ValueError("pack.schema_version: expected integer")
    if version == 1:
        return _validate_v1(data, path)
    if version == 2:
        return _validate_v2(data, path)
    raise ValueError(f"pack.schema_version: unsupported version {version!r}")


_MINIMAL_DATA = {
    "schema_version": 2,
    "name": "minimal",
    "language": "en",
    "description": "Built-in minimal fallback pack (schema v2, neutral tool-oriented)",
    "system_prompt": (
        "You are a helpful voice assistant with a camera. Answer briefly and to the point. "
        "Use tools for current time, date, system state, or memory; do not invent facts. "
        "Available tools: get_time, get_date, get_system_stats, recall_memory."
    ),
    "tools": ["get_time", "get_date", "get_system_stats", "recall_memory"],
    "few_shot": [],
    "memory_summary": {
        "system": (
            "You keep a short memory journal. Write only the updated summary in plain sentences, "
            "at most 50 words. Keep names, places, questions and answers. No markdown or lists."
        ),
        "user_template": (
            "Previous summary:\n{previous}\n\nNew events:\n{events}\n\n"
            "Write the updated summary merging the new events. If the previous summary is empty, "
            "summarize only the new events. At most 50 words, plain sentences, no markdown."
        ),
        "event_line": "[{time}] {speaker}: Q: {q} | A: {a}",
        "empty_marker": "(none)",
        "max_words": 50,
    },
    "name_extraction": {
        "patterns_ru": [r"(?:меня зовут|моё имя|мое имя)\s+([А-ЯЁ][а-яё]{2,20})"],
        "patterns_en": [
            r"(?i:my name is|my name's|my name|i'?m called|i am called|call me|me)\s+([A-Z][a-z]{2,20})",
            r"(?i:i'?m|i am)\s+([A-Z][a-z]{2,20})",
            r"(?i:this is)\s+([A-Z][a-z]{2,20})",
            r"([A-Z][a-z]{2,20})\s+here",
        ],
        "fallback_vlm_prompt": "From this conversation, did the person give a name? Reply with just the name or 'none'.",
    },
    "facts_extraction": {
        "trigger_patterns_ru": [
            r"(?:мы\s+(?:сейчас\s+)?(?:в|находимся\s+в)|я\s+(?:сейчас\s+)?(?:в|нахожусь\s+в)|"
            r"это\s+(?:художественная\s+)?(?:галерея|музей|мастерская|студия|выставка|кафе|"
            r"магазин|офис|квартира|дом|комната|место|зал|клуб|школа|университет|театр|парк|"
            r"улица|этаж|здание|центр))"
        ],
        "trigger_patterns_en": [
            r"(this is|you'?re in|you are in|welcome to|it'?s a|it'?s the|"
            r"this place|we'?re in|we are in|here is|here'?s)"
        ],
        "fallback_vlm_prompt": "Did the person state where they are or what this place is? Reply with that fact as one short sentence, or 'none'.",
    },
}


def _minimal_pack(path: Any) -> PromptPack:
    return _validate_and_build(_MINIMAL_DATA, path)


def load_prompt_pack(path: Any) -> PromptPack:
    """Read + validate a pack; on any problem log a warning and return minimal."""
    p = Path(os.path.expanduser(str(path)))
    if not p.is_file():
        print(f"[prompts] missing pack {p}; using built-in minimal pack", flush=True)
        return _minimal_pack(p)
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"[prompts] invalid pack: {p}: {exc}; using built-in minimal pack", flush=True)
        return _minimal_pack(p)
    try:
        pack = _validate_and_build(data, p)
    except Exception as exc:
        print(f"[prompts] invalid pack: {p}: {exc}; using built-in minimal pack", flush=True)
        return _minimal_pack(p)
    if pack.schema_version == 1 and len(pack.persona) > PERSONA_WARN_TOKENS * CHARS_PER_TOKEN:
        print(
            f"[prompts] warning: pack {pack.name} persona is {len(pack.persona)} chars "
            f"> soft limit {PERSONA_WARN_TOKENS * CHARS_PER_TOKEN} ({PERSONA_WARN_TOKENS} tokens); "
            f"hard clamp is PERSONA_MAX_TOKENS={PERSONA_MAX_TOKENS} tokens ({PERSONA_MAX_TOKENS * CHARS_PER_TOKEN} chars)",
            flush=True,
        )
    print(
        f"[prompts] loaded pack={pack.name} schema=v{pack.schema_version} path={p} "
        f"system_tokens={pack.persona_tokens} tools={len(pack.tools)} "
        f"few_shot={len(pack.few_shot) // 2} pairs",
        flush=True,
    )
    return pack


def _read_valid_quiet(path: Any) -> Optional[PromptPack]:
    p = Path(path)
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return _validate_and_build(data, p)
    except Exception:
        return None


def get_prompt_pack() -> PromptPack:
    """Return the cached active prompt pack (cache key: path + mtime)."""
    path = resolve_prompt_pack_path()
    try:
        mtime = path.stat().st_mtime_ns
    except OSError:
        mtime = -1
    key = (str(path), mtime)
    with _CACHE_LOCK:
        hit = _CACHE.get(key)
    if hit is not None:
        return hit
    pack = load_prompt_pack(str(path))
    with _CACHE_LOCK:
        _CACHE.clear()
        _CACHE[key] = pack
    return pack


def reload_prompt_pack() -> PromptPack:
    """Clear the cache and reload the active pack from disk."""
    with _CACHE_LOCK:
        _CACHE.clear()
    return get_prompt_pack()


def list_prompt_packs(settings: Any = None) -> list:
    """List valid packs in prompts/ with name, path, description, active flag."""
    packs_dir = available_packs_dir()
    active_path = resolve_prompt_pack_path(settings=settings)
    try:
        active_res = str(active_path.resolve())
    except Exception:
        active_res = str(active_path)
    out = []
    if not packs_dir.is_dir():
        return out
    for f in sorted(packs_dir.glob("*.json")):
        pack = _read_valid_quiet(f)
        if pack is None:
            continue
        try:
            is_active = str(f.resolve()) == active_res
        except Exception:
            is_active = False
        out.append({
            "id": f.stem,
            "name": pack.name,
            "description": pack.description,
            "path": f"prompts/{f.name}",
            "active": bool(is_active),
        })
    return out
