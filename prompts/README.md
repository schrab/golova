# Golova prompt packs

Prompt packs externalize all prompt prose (persona, few-shot examples, memory/summary
templates, recall keywords, name/fact extraction patterns) as JSON files so they can be
curated and A/B-tested without editing Python. Prompt-building logic (mode selection,
section ordering, token budgets) stays in `app/memory.py` and `app/presence.py`.

## Files

- `golova.json` — default Голова persona (Option A), equivalent to the previous
  module constants in `app/memory.py` and `app/presence.py`.
- `golova_plain.json` — plain Russian assistant with no character (A/B control).
- `golova_en.json` — English talking-head persona for `ASSISTANT_LANG=en` / `VLM_DIRECT_RU=0` (sandwich) mode; `app/presence.py` binds `HOST_PERSONA` from it at import.
- `golova_en.json` — English talking-head persona for `ASSISTANT_LANG=en` / `VLM_DIRECT_RU=0` (sandwich) mode; `app/presence.py` binds `HOST_PERSONA` from it at import.
- `README.md` — this schema and workflow.

Active pack resolution (first match wins):

1. `runtime_settings.json:prompt_pack` (e.g. `"prompts/golova.json"`)
2. `GOLOVA_PROMPT_PACK` environment variable (relative to the repo root or absolute)
3. `prompts/golova.json`
4. built-in minimal pack (empty persona, empty few-shot, English labels) if the chosen
   file is missing or invalid; the service never crashes on a bad pack.

Switching packs through the control plane writes `runtime_settings.json:prompt_pack`
and restarts `golova-audio` (the voice service, ~8 s), not the VLM. This keeps
persona changes consistent with the VLM switch model and avoids hot-reload races.

## Schema (`schema_version: 1`)

All top-level and nested keys below are required and extra/missing keys invalidate the
pack (the loader logs `[prompts] invalid pack: ...` and uses the minimal fallback).

| Key | Type | Purpose |
|---|---|---|
| `schema_version` | int (1) | Only major version 1 is accepted |
| `name` | str | Pack id (matches file stem, e.g. `golova` / `golova_plain`) |
| `language` | str | Prompt language tag (`ru`) |
| `description` | str | Shown in the UI Persona dropdown |
| `persona` | str | System persona (hard-clamped to `PERSONA_MAX_TOKENS=140` tokens / 560 chars; loader warns above the soft limit `PERSONA_WARN_TOKENS=130` tokens / 520 chars, i.e. 10 tokens before the clamp; current golova persona is 110 tokens) |
| `few_shot` | list | Flat `[{"role":"user"|"assistant","content":"..."}]`; starts with user |
| `speaker` | object | Speaker templates: `known_named`, `known_unnamed`, `unknown`, `name_ask_hint`, `returning_with_look`, `returning_unnamed_with_look` |
| `memory_labels` | object | `today`, `today_empty`, `yesterday`, `recall_events`, `recall_event_line`, `recall_separator`, `facts`, `speaker_prefix`, `time_format`, `time_format_short` |
| `summary` | object | `system`, `user_template`, `event_line`, `empty_marker`, `max_words` |
| `recall_keywords` | list of str | Substrings that trigger recall mode (lowercased comparison) |
| `name_extraction` | object | `patterns_ru`, `patterns_en` (regex lists), `fallback_vlm_prompt` |
| `facts_extraction` | object | `trigger_patterns_ru`, `trigger_patterns_en` (regex lists), `fallback_vlm_prompt` |

Template placeholders (validated at load time; formatted at use time, not at load time):

- `speaker.known_named`: `{name}`
- `speaker.returning_with_look`: `{name}`, `{met}`, `{look}`
- `speaker.returning_unnamed_with_look`: `{met}`, `{look}`
- `memory_labels.today` / `yesterday`: `{text}`
- `memory_labels.recall_events`: `{items}`; `recall_event_line`: `{time}`, `{q}`, `{a}`
- `memory_labels.facts`: `{facts}`
- `summary.user_template`: `{previous}`, `{events}`
- `summary.event_line`: `{time}`, `{speaker}`, `{q}`, `{a}`

Regex compilation is validated during pack loading (bad patterns in `patterns_*` or `trigger_patterns_*` make the pack invalid → `[prompts] invalid pack: ...` warning and built-in minimal fallback, never a crash on the first extraction call); compiled patterns are cached on the pack (never compiled per turn):

- `name_extraction.patterns_en` — compiled without extra flags (put inline `(?i:...)` only where intended; names require uppercase first letter).
- `name_extraction.patterns_ru` — compiled case-insensitive.
- `facts_extraction.trigger_patterns_en` / `trigger_patterns_ru` — compiled case-insensitive.
- Patterns may use a named group `(?P<name>...)` or a normal capture group `(...)`.

## Adding / editing a pack

1. Copy `prompts/golova.json` to `prompts/<name>.json` and edit prose/templates/regexes.
   Use `name` equal to the file stem.
2. Validate locally: `python3 -c "from app.prompts import load_prompt_pack; p=load_prompt_pack('prompts/<name>.json'); print(p.name, p.persona_tokens, len(p.few_shot))"`
3. Restart the bot (or select the pack in the UI) and check the startup log:
   `[prompts] loaded pack=<name> path=... persona_tokens=... few_shot=N pairs`.
4. A broken/missing file logs a warning and falls back to the minimal pack; the service
   still runs and answers without a persona.

## A/B persona vs plain

Select `golova_plain` in Controls → Persona (or `POST /api/persona/switch
{"pack":"golova_plain"}`), run the voice checks, then switch back to `golova`.
Each switch restarts `golova-audio` (~8 s) and persists the choice in
`runtime_settings.json:prompt_pack`.

## API

- `GET /api/persona/packs` → `{"ok":true,"packs":[{id,name,description,path,active}],"active":"golova"}`
- `POST /api/persona/switch` `{"pack":"golova_plain"}` → 400 unknown / 409 busy /
  501 missing helper / 202 restart scheduled; requires `X-Control-Token` when configured.
