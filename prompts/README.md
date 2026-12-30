# Golova prompt packs

Prompt packs externalize prompt prose, tool allowlists, memory-summary prompts and
name/fact extraction patterns as JSON files. Schema **v2** (default) is the neutral
tool-oriented pack used by the chat history + tool loop; schema **v1** character packs
are still readable for rollback/A-B.

## Files

- `golova.json` — default schema v2 neutral pack (short English tool-oriented system prompt that replies in Russian, explicit tool allowlist `get_time`, `get_date`, `get_system_stats`, `recall_memory`, optional few-shot = [], memory_summary, extraction regexes).
- `golova_character.json` — legacy schema v1 Голова third-person character pack (old persona, 4 few-shot pairs, speaker/memory templates, recall keywords).
- `golova_plain.json` — plain Russian assistant (schema v1, A/B control).
- `golova_en.json` — English talking-head persona (schema v1) for `ASSISTANT_LANG=en` / sandwich mode; `app/presence.py` binds `HOST_PERSONA` from it.
- `README.md` — this schema and workflow.

Active pack resolution (first match wins):

1. `runtime_settings.json:prompt_pack` (e.g. `"prompts/golova.json"`)
2. `GOLOVA_PROMPT_PACK` environment variable (relative to repo root or absolute)
3. `prompts/golova.json`
4. built-in minimal schema v2 pack if the chosen file is missing or invalid; the service never crashes on a bad pack.

## Schema v2 (default, tool-oriented)

Required top-level keys: `schema_version` (2), `name`, `language`, `system_prompt`,
`tools`, `few_shot`, `memory_summary`, `name_extraction`, `facts_extraction`;
optional `description`, `persona`. Extra/missing keys invalidate the pack.

| Key | Type | Purpose |
|---|---|---|
| `schema_version` | int (2) | Schema version |
| `name` / `language` / `description` | str | Pack id, language tag (`ru`), UI description |
| `system_prompt` | str | Short stable system prompt; must explicitly list every tool in `tools` (default 433 chars / 108 tokens for LFM3) |
| `tools` | list | Tool allowlist — names (strings) or objects with `name`; must exist in `app/tools.py` and appear in `system_prompt`; duplicates/unknown tools invalidate the pack |
| `few_shot` | list | Optional `[{"role":"user"|"assistant","content":"..."}]`, starts with user; default `[]` |
| `memory_summary` | object | `system`, `user_template` (`{previous}`, `{events}`); optional `event_line` (`{time}`, `{speaker}`, `{q}`, `{a}`), `empty_marker`, `max_words` (defaults 50) |
| `name_extraction` | object | `patterns_ru`, `patterns_en`, `fallback_vlm_prompt` |
| `facts_extraction` | object | `trigger_patterns_ru`, `trigger_patterns_en`, `fallback_vlm_prompt` |

The v2 chat flow never injects the old persona/speaker/memory blob into each prompt:
the stable `system_prompt` + tool schemas form the cached prefix, `ConversationHistory`
carries user/assistant/tool messages, and `recall_memory` fetches facts/events/people on
demand. See `app/tools.py` (TOOLS, execute_tool, run_tool_loop) and
`app/conversation.py` (ConversationHistory).

## Schema v1 (legacy character packs)

All v1 keys remain required for v1 packs: `schema_version` (1), `name`, `language`,
`description`, `persona`, `few_shot`, `speaker`, `memory_labels`, `summary`,
`recall_keywords`, `name_extraction`, `facts_extraction`. The loader validates exact
keys/types, template placeholders and regexes; `persona` is clamped to
`PERSONA_MAX_TOKENS=140` with a soft warning above 130 tokens. Legacy v1 packs use the
old `memory.build_prompt()` path and presence helpers (no tools/history loop).

Template placeholders validated at load time:

- `speaker.known_named`: `{name}`; `speaker.returning_with_look`: `{name}`, `{met}`, `{look}`; `speaker.returning_unnamed_with_look`: `{met}`, `{look}`
- `memory_labels.today` / `yesterday`: `{text}`; `recall_events`: `{items}`; `recall_event_line`: `{time}`, `{q}`, `{a}`; `facts`: `{facts}`
- `summary.user_template`: `{previous}`, `{events}`; `summary.event_line`: `{time}`, `{speaker}`, `{q}`, `{a}`

Regexes are validated at load (bad regex → warning + built-in minimal v2 pack); compiled
patterns cached on the pack. `name_extraction.patterns_en` compiled without extra flags,
`patterns_ru` case-insensitive; `facts_extraction.trigger_patterns_*` case-insensitive.

## Adding / editing a pack

1. Copy `prompts/golova.json` to `prompts/<name>.json` and edit `system_prompt` / `tools` / regexes (keep `name` equal to the file stem).
2. Validate locally: `python3 -c "from app.prompts import load_prompt_pack; p=load_prompt_pack('prompts/<name>.json'); print(p.name, p.schema_version, p.tools)"`
3. Restart the bot (or select the pack in Controls → Persona) and check `[prompts] loaded pack=<name> schema=v... tools=...`.
4. Invalid/missing files log `[prompts] invalid pack: ...` / `missing pack ...` and fall back to the minimal v2 pack; the service keeps running.

## Switching / API

Controls → Persona (or `POST /api/persona/switch {"pack":"golova_plain"}`) validates the
allow-listed pack name, persists `runtime_settings.json:prompt_pack`, restarts
`golova-audio` (~8-25 s) via `golova-control restart-bot`, and returns 202. Both v2 and
v1 packs are listed. Requires `X-Control-Token` when configured.

- `GET /api/persona/packs` → `{"ok":true,"packs":[{id,name,description,path,active}],"active":"golova"}`
- `POST /api/persona/switch` `{"pack":"golova_plain"}` → 400 unknown / 409 busy / 501 missing helper / 202 restart scheduled.
