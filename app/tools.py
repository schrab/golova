# SPDX-FileCopyrightText: Copyright (c) 2023-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Allow-listed tools for Golova's vision chat.

The model only sees the tools allowed by the active prompt pack and listed here.
execute_tool() is a strict dispatcher: unknown names and bad arguments return a
plain error string (never crash), which the tool loop feeds back verbatim.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from datetime import datetime
from typing import Any, Optional

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_time",
            "description": "Текущее локальное время (ЧЧ:ММ)",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_date",
            "description": "Текущая локальная дата (ГГГГ-ММ-ДД, день недели)",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_system_stats",
            "description": "Свободная память, температура CPU, uptime",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "recall_memory",
            "description": "Найти факты, события или людей из памяти по запросу",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "Что вспомнить"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "sing_song",
            "description": "Спеть песню. Вызывай, когда просят спеть или сочинить. Не пиши ничего до вызова. Если пользователь задаёт тему (про кота, про дождь) — передай theme (модель сама сочинит текст) и mood; для длинной песни передай verses=2 или 3 только если пользователь сам назвал число куплетов или просит длинную. Если пользователь дал готовые слова — передай lyrics по строкам, каждая строка с новой строки. По умолчанию verses=1. После вызова больше ничего не говори.",
            "parameters": {
                "type": "object",
                "properties": {
                    "lyrics": {"type": "string", "description": "1–2 короткие строки по-русски, до ~140 символов и ~24 гласных. Можно не указывать."},
                    "verses": {"type": "integer", "minimum": 1, "maximum": 3, "default": 1, "description": "Сколько куплетов спеть: 1 — короткая, 2–3 — длинная песня"},
                    "mood": {"type": "string", "enum": ["sad", "happy", "weird"]},
                    "theme": {"type": "string", "description": "О чём песня, 2–4 слова (для объявления)."},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_tts_volume",
            "description": "Получить текущую громкость TTS. Вызывай, если пользователь спрашивает про громкость.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_tts_volume",
            "description": "Изменить громкость TTS. Вызывай, если пользователь просит сделать тише/громче или задать конкретное значение. После вызова ответь «громкость N».",
            "parameters": {
                "type": "object",
                "properties": {"volume": {"type": "integer", "description": "Громкость от 0 до 100"}},
                "required": ["volume"],
            },
        },
    },
]
TOOL_NAMES = tuple(t["function"]["name"] for t in TOOLS)
_TOOLS_BY_NAME = {t["function"]["name"]: t for t in TOOLS}

# Deterministic first-round tool forcing for small VLMs (LFM3-VL under-calls
# tools when an image is attached). The model still emits the tool_call and
# composes the final answer; we only choose the allow-listed tool name.
_TOOL_INTENT_HINTS = (
    ("get_time", (
        "который час", "который сейчас час", "сколько сейчас времени", "сколько времени",
        "текущее время", "время сейчас", "what time", "current time", "time is it",
    )),
    ("get_date", (
        "какая сегодня дата", "какое сегодня число", "какой сегодня день", "какая дата",
        "текущая дата", "today's date", "what date", "what is the date", "what day is",
    )),
    ("get_system_stats", (
        "свободной памяти", "свободная память", "сколько памяти", "сколько свободно",
        "температура", "температуру", "uptime", "состояние системы", "системная статистика",
        "статистика системы", "free memory", "how much memory", "system stats", "cpu temp",
    )),
    ("recall_memory", (
        "что было вчера", "что ты помнишь", "ты помнишь", "помнишь", "кто я",
        "вспомни", "что мы говорили", "что я говорил", "что я тебе говорил",
        "где ты", "где комната", "где находится", "какое это место", "где мы",
        "где я нахожусь", "где я", "я нахожусь", "где мы находимся", "мое местоположение",
        "как меня зовут", "как меня звать", "меня зовут", "назови меня", "как зовут",
        "моё имя", "мое имя", "твоё имя", "назови моё имя", "назови мое имя",
        "сколько персон", "сколько людей", "сколько человек", "можешь запомнить",
        "remember", "recall", "what happened yesterday", "do you remember", "where are you",
    )),
    ("sing_song", (
        "спой", "спеть", "напой", "споем", "поем", "песенку", "песню", "песня", "sing a song", "sing song",
    )),
    ("set_tts_volume", (
        "сделай громче", "громче", "сделай тише", "тише", "убавь", "прибавь", "установи громкость", "поставь громкость", "на максимум", "turn it up", "turn it down", "set volume",
    )),
    ("get_tts_volume", (
        "громкость", "какая громкость", "текущая громкость", "громкость сейчас", "сколько громкость", "громкость голоса какая", "current volume", "what volume",
    )),
)


def infer_forced_tool(text: str) -> Optional[str]:
    """Return the allow-listed tool name for an obvious tool question, else None."""
    low = (text or "").lower().replace("ё", "е")
    for tool_name, hints in _TOOL_INTENT_HINTS:
        for hint in hints:
            if hint.replace("ё", "е") in low:
                return tool_name
    return None


_VISION_INTENT_RE = re.compile(
    r"(?:видишь|вижу|видит|кадр|картинк|изображени|цвет|покажи|показываю|показываешь|"
    r"посмотри|глянь|видно|на экране|держу|держишь|держит|пальц|палец|"
    r"прочти|прочитай|прочитать|текст|надпис|"
    r"что это|что там|что на|что вокруг|"
    r"\b(?:look|see|image|picture|frame|color|colour|fingers?)\b)",
    re.IGNORECASE,
)


_SING_INTENT_RE = re.compile(
    r"(?:спой|спеть|споем|напой|поем|пой|песен\w*|песн\w*|sing|song)",
    re.IGNORECASE,
)


def is_sing_intent(text: str) -> bool:
    """True for sing requests; checked before vision so singing about the scene still sings."""
    low = (text or "").lower().replace("ё", "е")
    return bool(_SING_INTENT_RE.search(low))


def is_vision_intent(text: str) -> bool:
    """True for camera/scene questions that should not carry tool schemas.

    Checked AFTER infer_forced_tool() in the chat flow: obvious tool questions
    (time/date/stats/memory) keep the forced pre-tool path even if they also
    mention the picture.
    """
    low = (text or "").lower().replace("ё", "е")
    return bool(_VISION_INTENT_RE.search(low))


_META_SELF_INTENT_RE = re.compile(
    r"(?:системн\w*\s+промпт|твои\s+правила|у\s+тебя\s+правила|правила\s+поведения|"
    r"твои\s+инструкции|у\s+тебя\s+инструкции|\bинструкции\b|"
    r"твои\s+настройки|у\s+тебя\s+настройки|как\s+ты\s+устроен|"
    r"твои\s+возможности|что\s+ты\s+умеешь|что\s+ты\s+такое|"
    r"кто\s+ты\s+такой|опиши\s+себя)",
    re.IGNORECASE,
)


def is_meta_self_intent(text: str) -> bool:
    """True for questions about the bot's own rules/prompt/settings/capabilities.

    Memory-content questions («что в твоей памяти», «сколько персон ты помнишь»)
    are NOT meta-self questions and keep the normal tool path.
    """
    low = (text or "").lower().replace("ё", "е")
    return bool(_META_SELF_INTENT_RE.search(low))


def tools_for_names(names) -> list[dict[str, Any]]:
    """Return canonical OpenAI-style schemas for the allowed tool names."""
    if not names:
        return []
    wanted = {str(n).strip() for n in names if str(n).strip()}
    if (os.getenv("ENABLE_CHIMERA", "1") or "1").strip().lower() in ("0", "false", "no", "off"):
        wanted.discard("sing_song")
    return [dict(t) for t in TOOLS if t["function"]["name"] in wanted]


def get_time(now: Optional[datetime] = None) -> str:
    return (now or datetime.now()).strftime("%H:%M")


_WEEKDAYS_RU = ("понедельник", "вторник", "среда", "четверг", "пятница", "суббота", "воскресенье")
_MONTHS_RU = ("января", "февраля", "марта", "апреля", "мая", "июня",
              "июля", "августа", "сентября", "октября", "ноября", "декабря")


def get_date(now: Optional[datetime] = None) -> str:
    dt = now or datetime.now()
    return f"{dt.day} {_MONTHS_RU[dt.month - 1]} {dt.year}-го года, {_WEEKDAYS_RU[dt.weekday()]}"


def get_system_stats() -> str:
    """Compact real stats from /proc/meminfo, thermal zones, and /proc/uptime."""
    mem_mb = None
    try:
        for line in open("/proc/meminfo", encoding="utf-8"):
            if line.startswith("MemAvailable:"):
                parts = line.split()
                mem_mb = int(parts[1]) // 1024
                break
    except Exception:
        pass
    temp_c = None
    try:
        import glob
        for path in sorted(glob.glob("/sys/class/thermal/thermal_zone*")):
            try:
                t = int(open(os.path.join(path, "temp"), encoding="utf-8").read().strip())
                val = t / 1000.0 if abs(t) > 200 else float(t)
                if temp_c is None or val > temp_c:
                    temp_c = val
            except Exception:
                continue
    except Exception:
        pass
    uptime_s = None
    try:
        uptime_s = float(open("/proc/uptime", encoding="utf-8").read().split()[0])
    except Exception:
        pass
    # Compact machine-readable form only (no prose): cpu_temp_c=55.7; mem_free_mb=2480; uptime=21h47m
    cpu = f"cpu_temp_c={temp_c:.1f}" if temp_c is not None else "cpu_temp_c=unknown"
    mem = f"mem_free_mb={mem_mb}" if mem_mb is not None else "mem_free_mb=unknown"
    if uptime_s is not None:
        h = int(uptime_s // 3600)
        m = int((uptime_s % 3600) // 60)
        up = f"uptime={h}h{m:02d}m"
    else:
        up = "uptime=unknown"
    return f"{cpu}; {mem}; {up}"


_DEFAULT_PERSONA_TOKENS = {
    "помн", "вспомн", "вчера", "сегодня", "было", "кто", "меня", "remember",
    "yesterday", "today", "memory", "what", "did", "talk", "name", "имя", "зовут",
    "где", "нахожусь", "находится", "место",
}


def _tok_hit(token: str, blob: str) -> bool:
    """Substring match with light Russian stemming (5-char prefix for long tokens)."""
    if token in blob:
        return True
    return len(token) >= 6 and token[:5] in blob


def recall_memory(query: str, memory=None, *, max_items: int = 5, now: Optional[float] = None) -> str:
    """Search memory for facts, events, people and summaries matching query tokens."""
    if memory is None:
        return "memory unavailable"
    q = str(query or "").strip()
    low_q = q.lower()
    # Count / overview branches (real answers instead of "нет совпадений").
    try:
        _stats = memory.stats() if hasattr(memory, "stats") else {}
    except Exception:
        _stats = {}
    try:
        _persons = memory.list_persons()
    except Exception:
        _persons = []
    _named = [(p.get("name") or "").strip() for p in _persons if (p.get("name") or "").strip()]
    _total_persons = int(_stats.get("persons", len(_persons)) or 0)
    _facts_n = int(_stats.get("facts", 0) or 0)
    _events_n = int(_stats.get("events", 0) or 0)
    if re.search(r"назови имена|имена.*персон|имена, которые ты знаешь|имена которые ты знаешь|каких персон", low_q):
        unique = list(dict.fromkeys(_named))
        return ("Имена: " + ", ".join(unique)) if unique else "Имён пока нет."
    if re.search(r"можешь запомнить|можешь сохранить|лимит.*персон|сколько.*помещается", low_q):
        return f"Лимита нет; сейчас в памяти {_total_persons} персон (с именами {len(_named)})."
    if re.search(r"сколько персон|сколько людей|сколько человек|какие персоны|список людей|назови имена|имена.*персон|каких персон|имена, которые ты знаешь|имена которые ты знаешь", low_q):
        names = ", ".join(dict.fromkeys(_named))
        return f"Известно {_total_persons} персон: {names or 'без имён'}; с именем: {len(_named)}"
    if re.search(r"что в твоей памяти|что находится в твоей памяти|что у тебя в памяти|что ты помнишь вообще|обзор памяти", low_q):
        return (
            f"Персон: {_total_persons} (с именем: {len(_named)}); "
            f"фактов: {_facts_n}; событий: {_events_n}"
        )
    if re.search(r"сколько событий", low_q):
        return f"Событий: {_events_n}"
    if re.search(r"сколько фактов", low_q):
        return f"Фактов: {_facts_n}"
    tokens = [w for w in re.findall(r"[0-9a-zA-ZА-Яа-яЁё_-]{3,}", q.lower())]
    broad = (not tokens) or any(t in _DEFAULT_PERSONA_TOKENS for t in tokens)
    lines: list[str] = []
    try:
        facts = memory.get_facts(limit=50)
    except Exception:
        facts = []
    matched_facts = []
    for f in facts:
        fl = f.lower()
        if broad or not tokens or any(_tok_hit(t, fl) for t in tokens):
            matched_facts.append(f)
    if matched_facts:
        lines.append("Факты: " + "; ".join(matched_facts[:3]))

    try:
        persons = memory.list_persons()
    except Exception:
        persons = []
    named_people = []
    for p in persons:
        nm = (p.get("name") or "").strip()
        if not nm:
            continue  # unnamed rows must never be reported as the user's name
        look = " ".join((p.get("look_description") or "").split())
        blob = (nm + " " + look).lower()
        if broad or any(_tok_hit(t, blob) for t in tokens):
            named_people.append((nm, look))
    if named_people:
        unique_names = []
        for nm, _look in named_people:
            if nm not in unique_names:
                unique_names.append(nm)
        lines.append("Имя пользователя: " + ", ".join(unique_names[:3]))
        lines.append("Люди: " + "; ".join(
            (f"{nm}: {look}" if look else nm)[:120] for nm, look in named_people[:3]
        ))

    events = []
    try:
        events = memory.recent_events(80)
    except Exception:
        events = []
    matched_events = []
    for ev in events:
        blob = " ".join(str(ev.get(k) or "") for k in ("text_ru", "text_en", "answer_ru", "answer_en"))
        if not blob.strip():
            continue
        if broad or any(_tok_hit(t, blob.lower()) for t in tokens):
            ts = ev.get("ts")
            try:
                hhmm = datetime.fromtimestamp(float(ts)).strftime("%H:%M")
            except Exception:
                hhmm = "--:--"
            qtxt = (ev.get("text_ru") or ev.get("text_en") or "").strip()
            atxt = (ev.get("answer_ru") or ev.get("answer_en") or "").strip()
            matched_events.append(f"[{hhmm}] В: {qtxt[:100]} | О: {atxt[:160]}")
    if matched_events:
        lines.append("События: " + " || ".join(matched_events[:max_items]))

    try:
        now_t = time.time() if now is None else float(now)
        for label, summary in (("Сегодня", memory.get_day_summary(now=now_t)), ("Вчера", memory.get_yesterday_summary(now=now_t))):
            if summary:
                stext = (summary.get("text") or "").strip()
                if stext and (broad or any(_tok_hit(t, stext.lower()) for t in tokens)):
                    lines.append(f"{label}: {stext[:300]}")
    except Exception:
        pass

    if not lines:
        return "В памяти нет совпадений."
    out = "\n".join(lines)
    return out[:1200]


def _volume_sink_name() -> str:
    """Physical output sink whose volume the WebUI slider controls (never the AEC virtual sink)."""
    try:
        out = subprocess.run(["pactl", "get-default-sink"], capture_output=True, text=True, timeout=3).stdout.strip()
    except Exception:
        out = ""
    if out and "echo-cancel" not in out:
        return out
    try:
        listing = subprocess.run(["pactl", "list", "short", "sinks"], capture_output=True, text=True, timeout=3).stdout
        for line in listing.splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[1].startswith("alsa_output."):
                return parts[1]
    except Exception:
        pass
    return out or "@DEFAULT_SINK@"


def _get_volume_percent(sink=None) -> Optional[int]:
    sink = sink or _volume_sink_name()
    try:
        from app.pipeline import get_pa_sink_volume

        return get_pa_sink_volume(sink)
    except Exception:
        return None


def get_tts_volume() -> str:
    pct = _get_volume_percent()
    if pct is None:
        return "tool error (get_tts_volume): cannot read current volume"
    return f"громкость {pct}"


def set_tts_volume(volume) -> str:
    if isinstance(volume, bool) or volume is None:
        return "tool error (set_tts_volume): missing or invalid 'volume' (0-100)"
    try:
        value = int(round(float(volume)))
    except (TypeError, ValueError):
        return "tool error (set_tts_volume): missing or invalid 'volume' (0-100)"
    value = max(0, min(100, value))  # 100 == full-scale TTS output through the sink
    sink = _volume_sink_name()
    try:
        res = subprocess.run(["pactl", "set-sink-volume", sink, f"{value}%"], capture_output=True, text=True, timeout=5)
    except Exception as exc:
        return f"tool error (set_tts_volume): {exc}"
    if res.returncode != 0:
        return f"tool error (set_tts_volume): {(res.stderr or '').strip()[:160]}"
    actual = _get_volume_percent(sink)
    return f"громкость {actual if actual is not None else value}"


def parse_volume_request(text: str) -> Optional[int]:
    """Extract an absolute/relative volume 0-100 from a free-form request (forced path)."""
    low = (text or "").lower().replace("ё", "е")
    if "максимал" in low or "полная громкость" in low or "на всю" in low:
        return 100
    if "выключ" in low or "без звука" in low or "минимум" in low:
        return 0
    if "половин" in low:
        return 50
    m = re.search(r"(\d{1,3})\s*(?:%|процент)", low)
    if m:
        return max(0, min(100, int(m.group(1))))
    if "громче" in low or "прибав" in low or "увелич" in low:
        cur = _get_volume_percent()
        return max(0, min(100, cur + 10)) if cur is not None else None
    if "тише" in low or "убав" in low or "уменьш" in low:
        cur = _get_volume_percent()
        return max(0, min(100, cur - 10)) if cur is not None else None
    return None


def execute_tool(name: str, arguments: Any = None, *, memory=None, llm=None) -> str:
    """Whitelisted dispatcher. Returns a string result or verbatim error text."""
    tool = str(name or "").strip()
    if tool not in _TOOLS_BY_NAME:
        return f"unknown tool: {tool}"
    args: dict[str, Any]
    if arguments is None or arguments == "":
        args = {}
    elif isinstance(arguments, dict):
        args = arguments
    elif isinstance(arguments, str):
        try:
            parsed = json.loads(arguments)
            args = parsed if isinstance(parsed, dict) else {}
        except Exception as exc:
            return f"tool error ({tool}): invalid arguments JSON: {exc}"
    else:
        return f"tool error ({tool}): arguments must be an object"
    if tool == "sing_song":
        if (os.getenv("ENABLE_CHIMERA", "1") or "1").strip().lower() in ("0", "false", "no", "off"):
            return "tool error (sing_song): disabled (ENABLE_CHIMERA=0)"
        try:
            from app.songs import prepare_sing_terminal

            return prepare_sing_terminal(args, transcript=str(args.get("transcript") or args.get("request") or ""), llm=llm)
        except Exception as exc:
            return f"tool error ({tool}): {exc}"
    if tool == "get_tts_volume":
        return get_tts_volume()
    if tool == "set_tts_volume":
        return set_tts_volume(args.get("volume"))
    try:
        if tool == "get_time":
            return get_time()
        if tool == "get_date":
            return get_date()
        if tool == "get_system_stats":
            return get_system_stats()
        if tool == "recall_memory":
            query = str(args.get("query") or "").strip()
            if not query:
                return "tool error (recall_memory): missing required argument 'query'"
            return recall_memory(query, memory)
    except Exception as exc:
        return f"tool error ({tool}): {exc}"
    return f"unknown tool: {tool}"


_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE)
_FUNC_RE = re.compile(r"<function=([^>\s]+)\s*>(.*?)(?:</function>|(?=<tool_call>)|$)", re.DOTALL | re.IGNORECASE)
_PARAM_RE = re.compile(r"<parameter=([^>\s]+)\s*>(.*?)</parameter>", re.DOTALL | re.IGNORECASE)


def parse_lfm3_tool_call(text: str) -> list[dict[str, Any]]:
    """Parse LFM3 XML tool calls: <tool_call><function=n><parameter=k>v</parameter></function></tool_call>.

    Returns OpenAI-style tool_calls list (id, type, function{name, arguments JSON string}).
    """
    if not text or "<tool_call" not in text.lower():
        return []
    calls = []
    idx = 0
    for m in _TOOL_CALL_RE.finditer(text):
        body = m.group(1)
        fm = _FUNC_RE.search(body)
        if not fm:
            continue
        name = fm.group(1).strip()
        args = {}
        for pm in _PARAM_RE.finditer(fm.group(2)):
            key = pm.group(1).strip()
            val = pm.group(2).strip()
            # Strip matching XML-ish wrappers? Keep verbatim; scalar strings suffice for our tools.
            args[key] = val
        calls.append({
            "id": f"call_lfm3_{idx}",
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
        })
        idx += 1
    return calls


def _normalize_tool_calls(raw_calls) -> list[dict[str, Any]]:
    out = []
    for i, tc in enumerate(raw_calls or []):
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
        name = str(fn.get("name") or tc.get("name") or "").strip()
        if not name:
            continue
        raw_args = fn.get("arguments", tc.get("arguments", {}))
        if isinstance(raw_args, str):
            args_str = raw_args
            try:
                parsed = json.loads(raw_args) if raw_args.strip() else {}
                args_obj = parsed if isinstance(parsed, dict) else {}
            except Exception:
                args_obj = {}
        elif isinstance(raw_args, dict):
            args_obj = raw_args
            args_str = json.dumps(raw_args, ensure_ascii=False)
        else:
            args_obj = {}
            args_str = "{}"
        out.append({
            "id": str(tc.get("id") or f"call_{i}"),
            "type": "function",
            "function": {"name": name, "arguments": args_str},
            "_args_obj": args_obj,
        })
    return out


def _call_signature(tc: dict[str, Any]) -> str:
    fn = tc.get("function") or {}
    name = fn.get("name") or ""
    args = fn.get("arguments") or "{}"
    try:
        obj = json.loads(args) if isinstance(args, str) else args
        args = json.dumps(obj, sort_keys=True, ensure_ascii=False)
    except Exception:
        pass
    return f"{name}:{args}"


def run_tool_loop(
    stream_fn,
    messages: list[dict[str, Any]],
    tools: Optional[list[dict[str, Any]]],
    execute_fn,
    *,
    max_tool_rounds: int = 3,
    on_content=None,
    on_tool_call=None,
    buffer_first_content: bool = False,
) -> tuple[str, dict[str, Any], list[dict[str, Any]]]:
    """Run a bounded tool-calling loop.

    stream_fn(messages, tools) yields (content_chunk, meta) like LLM.generate_stream_messages.
    Content of the final answer is forwarded to on_content(text) as it streams.
    messages is mutated with assistant tool_calls / tool result messages and the final assistant message.
    Returns (final_text, final_meta, tool_records).
    """
    records: list[dict[str, Any]] = []
    seen_calls: set[str] = set()
    max_rounds = max(1, int(max_tool_rounds))
    rounds = 0
    force_final = False
    call_tools = list(tools) if tools else None
    final_meta: dict[str, Any] = {}

    def _run_round(use_tools, hold_content=False):
        round_chunks: list[str] = []
        tool_calls_meta: list[Any] = []
        meta_acc: dict[str, Any] = {}
        xml_buffer: list[str] = []
        xml_mode = False
        streamed = False
        for content, meta in stream_fn(messages, use_tools):
            if meta:
                meta_acc.update(meta)
                if meta.get("tool_calls"):
                    tool_calls_meta.extend(meta["tool_calls"])
            if content:
                round_chunks.append(content)
                # If a non-parsed model emits XML tool calls as content, buffer it.
                if not streamed and not xml_mode:
                    lstripped = "".join(round_chunks).lstrip()
                    if lstripped.startswith("<tool_call") or "<tool_call" in lstripped[:30].lower():
                        xml_mode = True
                if xml_mode:
                    xml_buffer.append(content)
                elif not hold_content:
                    streamed = True
                    if on_content is not None:
                        on_content(content)
        text = "".join(round_chunks)
        calls = _normalize_tool_calls(tool_calls_meta)
        if not calls and xml_mode:
            calls = _normalize_tool_calls(parse_lfm3_tool_call("".join(xml_buffer)))
        if hold_content and not calls and not xml_mode and on_content is not None:
            # First tool-forced round had no tool call after all: flush held answer.
            for chunk in round_chunks:
                on_content(chunk)
        return text, calls, meta_acc

    while True:
        if rounds >= max_rounds and call_tools and not force_final:
            # cap tool rounds: one final answer call without tools
            force_final = True
        use_tools = call_tools if (call_tools and not force_final) else None
        hold = bool(buffer_first_content and rounds == 0 and use_tools)
        rounds += 1
        text, calls, meta = _run_round(use_tools, hold_content=hold)
        final_meta = meta
        if not calls:
            final_text = text.strip()
            if messages is not None and use_tools is not None:
                # no final assistant message appended for plain legacy fake path; append here
                pass
            try:
                messages.append({"role": "assistant", "content": final_text})
            except Exception:
                pass
            return final_text, final_meta, records

        # Execute tool calls
        if force_final:
            # Should not happen without tools; avoid infinite loop.
            final_text = text.strip()
            try:
                messages.append({"role": "assistant", "content": final_text})
            except Exception:
                pass
            return final_text, final_meta, records

        # When a round emits tool_calls, discard any preamble text so it is not
        # spoken/kept in history; the final answer comes after tool results.
        assistant_msg = {"role": "assistant", "content": "", "tool_calls": []}
        repeated = False
        terminal_result = None
        results = []
        for tc in calls:
            fn = tc["function"]
            name = fn["name"]
            args_obj = tc.get("_args_obj")
            if args_obj is None:
                try:
                    args_obj = json.loads(fn.get("arguments") or "{}")
                    if not isinstance(args_obj, dict):
                        args_obj = {}
                except Exception:
                    args_obj = {}
            public_tc = {
                "id": tc["id"], "type": "function",
                "function": {"name": name, "arguments": fn.get("arguments") or "{}"},
            }
            assistant_msg["tool_calls"].append(public_tc)
            sig = _call_signature(public_tc)
            if sig in seen_calls:
                repeated = True
                result = "tool already called; use its previous result and answer the user now"
            else:
                seen_calls.add(sig)
                try:
                    result = execute_fn(name, args_obj)
                except Exception as exc:
                    result = f"tool error ({name}): {exc}"
                if isinstance(result, dict) and result.get("terminal"):
                    terminal_result = result
                    result = str(result.get("history_text") or "{}")
                else:
                    result = str(result)
            results.append((tc["id"], name, result, args_obj))
        try:
            messages.append(assistant_msg)
        except Exception:
            pass
        for call_id, name, result, args_obj in results:
            try:
                messages.append({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "name": name,
                    "content": result,
                })
            except Exception:
                pass
            rec = {"name": name, "arguments": args_obj, "result": result, "id": call_id}
            records.append(rec)
            if on_tool_call is not None:
                try:
                    on_tool_call(rec)
                except Exception:
                    pass
        if terminal_result is not None:
            # Terminal tool (e.g. sing_song): song/announcement already handled by
            # the caller; do not run another LLM round and add no final text.
            final_meta["terminal_tool"] = terminal_result
            return "", final_meta, records
        if repeated:
            try:
                messages.append({
                    "role": "user",
                    "content": "Инструмент уже вызывался. Используй полученный результат и ответь пользователю сейчас.",
                })
            except Exception:
                pass
            force_final = True
            if rounds >= max_rounds + 1:
                break
        # continue loop for next model round
    return "", final_meta, records
