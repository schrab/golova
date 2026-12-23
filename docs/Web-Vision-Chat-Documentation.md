# Web Vision Chat — Reachy Mini Jetson Assistant (Vision + Audio + Russian)

**Date:** Thu Dec 24 2026  
**Target:** NVIDIA Jetson Orin Nano 8GB (Super), JetPack 7.2 (L4T r38), Python 3.12  
**Host:** `enochroot@jetson` (`/home/enochroot`)  
**Project repo:** `/home/enochroot/golova` (git, branch `main`, remote `git@github.com:schrab/golova.git` / https://github.com/schrab/golova.git; repo-local `core.sshCommand` selects `~/.ssh/id_ed25519_enticore` which authenticates as `schrab`)  
**Docs:** in repo at `/home/enochroot/golova/docs/` and mirrored at `/home/enochroot/docs/` (all workspace `.md` files; keep in sync)

---

## 1. Architecture Overview

| Layer | File | Port | Purpose |
|-------|------|------|---------|
| VLM server | `cosmos-llama.service` | **8090** | Cosmos-Reason2-2B Q4_K_M + mmproj served by llama.cpp |
| Minimal Web Vision Chat | `run_web_vision_chat_minimal.py` | **8091** | Web UI + live camera feed + periodic VLM queries (no audio) |
| Web Vision Chat + Audio | `run_web_vision_chat_audio.py` | **8092** | Web UI + mic + Silero VAD + faster-whisper STT + translation sandwich + Cosmos VLM + Piper TTS (no Reachy, no face tracking) |

**Data flow (audio version, default Russian mode `ASSISTANT_LANG=ru`):**
```
Mic (USB Audio) -> Silero VAD (vad_loop) -> faster-whisper small (int8, CPU)
    |  task="translate"  (single STT pass, Russian speech -> English text)
    v
English transcript (shown in UI as `transcript`, printed on console)
    + Camera frame (/dev/video0) -> Cosmos VLM (llama.cpp :8090)
    v
English VLM answer
    |  CT2 opus-mt-en-ru int8 (in-process, lazy-loaded, app/translate.py)
    v
Russian answer -> WebSocket `token` (Russian text) + `done` (en + ru + timings)
    -> Piper TTS worker (ru_RU-dmitri-medium) -> `paplay` (sentence by sentence)
    -> mic.resume() only after playback finishes (no feedback loop)
```

English mode (`ASSISTANT_LANG=en`) runs the original path: English STT (base.en) -> VLM -> UI, no translation, no TTS.

**Excluded:** Reachy robot control, face tracking, wake-word detection. (Kokoro TTS remains in `app/tts.py` but is not used — no Russian voice in Kokoro v1.0.)

---

## 2. VLM Server — cosmos-llama.service (port 8090)

### Model files
- `/home/enochroot/models/Cosmos-Reason2-2B-GGUF/Cosmos-Reason2-2B-Q4_K_M.gguf`
- `/home/enochroot/models/Cosmos-Reason2-2B-GGUF/mmproj-Cosmos-Reason2-2B-F16.gguf`

### llama-server launch command (working)
```
/opt/jetson-gemma4-assistant/bin-turboquant/llama-server \
  -m /home/enochroot/models/Cosmos-Reason2-2B-GGUF/Cosmos-Reason2-2B-Q4_K_M.gguf \
  --mmproj /home/enochroot/models/Cosmos-Reason2-2B-GGUF/mmproj-Cosmos-Reason2-2B-F16.gguf \
  --host 0.0.0.0 --port 8090 \
  -ngl 999 -c 8192 -np 1 \
  --jinja \
  --image-min-tokens 1024 \
  --cache-ram 0 --no-cache-prompt --no-cache-idle-slots
```

### CRITICAL: Do NOT use `-ctk turbo3 -ctv turbo3`

These turboquant-specific flags **broke generation**, causing repetition loops and garbage output ("I am a I am a...", "2 2 2 2..."). Serving **without** them produces coherent responses.

### systemd unit — `/etc/systemd/system/cosmos-llama.service`

The `ExecStart` line must **not** contain `-ctk turbo3 -ctv turbo3` and **should** contain `--image-min-tokens 1024`. Env `LD_LIBRARY_PATH=/opt/jetson-gemma4-assistant/bin-turboquant:/usr/local/cuda-13.2/targets/sbsa-linux/lib`.

If you edit the file:
```bash
sudo systemctl daemon-reload
sudo systemctl restart cosmos-llama
```

### Verification
```bash
curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:8090/health   # -> 200
curl -s http://127.0.0.1:8090/v1/models                                # -> ["Cosmos-Reason2-2B-Q4_K_M.gguf"]
```

**Context window:** 8192 tokens (`-c 8192`). KV cache disabled (`--cache-ram 0`).

---

## 3. Minimal Web Vision Chat — `run_web_vision_chat_minimal.py` (port 8091)

- Live camera feed from `/dev/video0` (640x480, JPEG q80) as `frame` WS messages at 10 fps
- Periodic VLM queries (every 20 s) using the latest frame
- Single accumulated `token` + `done` messages
- **No audio, no Reachy, no face tracking**

**Launchers:** repo `~/golova/scripts/start_minimal_ws.sh` (`cd` to repo root, `python3 run_web_vision_chat_minimal.py --port 8091`); convenience wrapper `~/start_minimal_ws.sh` execs it.

```bash
setsid nohup bash ~/start_minimal_ws.sh > ~/run_web_vision_chat_minimal.log 2>&1 < /dev/null &
```

---

## 4. Web Vision Chat + Audio — `run_web_vision_chat_audio.py` (port 8092)

**Location:** `/home/enochroot/golova/run_web_vision_chat_audio.py`

### Pipeline
- Mic capture via `MicRecorder` on USB Audio (`hw:0,0` = "HD Webcam C525"), WebRTC AEC via `pactl`/`parecord` (PulseAudio/PipeWire)
- Silero VAD (`vad_loop`) segments utterances; mic is paused during STT/VLM/TTS and resumed afterwards
- faster-whisper STT: CPU, `int8`, `beam_size=1`, `language=ru`, `task="translate"` (Russian mode)
- Filler filter: any question kept; otherwise >=2 meaningful words in ru mode (>=3 in en mode), both Russian/English filler lists
- Per utterance: capture latest camera frame -> Cosmos VLM (English prompt in ru mode: system prompt asks for 1-2 short plain-English sentences, no markdown)
- Russian mode: English answer -> CT2 en->ru -> WebSocket messages:
  - `{"type":"transcript","text":"<EN translated>","translated":true,"stt_time":..,"duration":..}`
  - `{"type":"token","text":"<RU answer>"}`
  - `{"type":"done","ttft":..,"vlm_time":..,"tokens":..,"stt_time":..,"translate_time":..,"en":"<EN answer>","ru":"<RU answer>"}`
- TTS (when `ENABLE_TTS=1`): `PiperTTS.speak(ru_answer)` splits text into sentences, synthesizes each in the worker, writes a temp WAV (22.05 kHz) and plays via `paplay`; runs before `mic.resume()`
- Errors never crash the loop: translation failure -> English passthrough; VLM failure -> `done` with `error` (mic resumes); Piper worker crash -> respawned on next sentence, text-only continues if it cannot

### Launcher: repo `~/golova/scripts/start_minimal_audio.sh` (wrapper `~/start_minimal_audio.sh` execs it)
```bash
#!/bin/bash
# Golova audio Vision Chat launcher (Russian sandwich + Piper TTS by default).
# Env overrides: ASSISTANT_LANG=en (revert to English), STT_MODEL=base, ENABLE_TTS=0, ...
cd "$(dirname "$0")/.." || exit 1
export ASSISTANT_LANG="${ASSISTANT_LANG:-ru}"
if [ "$ASSISTANT_LANG" = "ru" ]; then
  export STT_MODEL="${STT_MODEL:-small}"
  export STT_LANG="${STT_LANG:-ru}"
  export ENABLE_TTS="${ENABLE_TTS:-1}"
  export PIPER_VOICE="${PIPER_VOICE:-ru_RU-dmitri-medium}"
else
  export STT_MODEL="${STT_MODEL:-base.en}"
  export STT_LANG="${STT_LANG:-en}"
  export ENABLE_TTS="${ENABLE_TTS:-0}"
fi
export CT2_EN_RU_DIR="${CT2_EN_RU_DIR:-$HOME/models/ct2/opus-mt-en-ru}"
exec python3 run_web_vision_chat_audio.py --port 8092 "$@"
```

### Start / restart
```bash
# stop (self-safe pattern; plain pkill -f can kill the ssh shell itself)
pkill -f "[r]un_web_vision_chat_audio.py --port 8092"
# start
setsid nohup bash ~/start_minimal_audio.sh >> ~/run_web_vision_chat_audio.log 2>&1 < /dev/null &
# startup takes ~8-12 s (STT load + translate warmup + Piper load)
curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:8092/   # -> 200
tail -20 ~/run_web_vision_chat_audio.log
```

### Environment variables (config surface)
| Variable | Default | Meaning |
|---|---|---|
| `ASSISTANT_LANG` | `en` in script, launcher sets `ru` | `ru` enables translation sandwich + ru-STT + TTS defaults |
| `STT_MODEL` | `small` (ru) / `base.en` (en) | faster-whisper model id (multilingual required for ru / translate) |
| `STT_LANG` | `ru` (ru) / `en` (en) | Whisper source language |
| `STT_COMPUTE_TYPE` | `int8` | CTranslate2 compute type on CPU |
| `CT2_EN_RU_DIR` | `~/models/ct2/opus-mt-en-ru` | en->ru CT2 model directory |
| `CT2_INTRA_THREADS` | `2` | CTranslate2 CPU threads for translator |
| `ENABLE_TTS` | `0` (launcher: `1` in ru) | enable Piper TTS playback |
| `PIPER_VOICE` | `ru_RU-dmitri-medium` | voice name in `voices/` without `.onnx` |
| `TTS_SINK` | unset (default sink) | optional `paplay --device=<sink>` override |
| `MEMORY_DB` | `~/golova-memory.db` (set by launcher) | SQLite memory path; `0`/`off` disables memory entirely (revertible) |
| `MEMORY_SUMMARY_INTERVAL_SECS` | `3600` | rolling day-summary job interval (seconds) |

### Revert to English mode
```bash
pkill -f "[r]un_web_vision_chat_audio.py --port 8092"
setsid nohup env ASSISTANT_LANG=en bash ~/start_minimal_audio.sh >> ~/run_web_vision_chat_audio.log 2>&1 < /dev/null &
```
(or override individual vars, e.g. `STT_MODEL=base` for lower latency, `ENABLE_TTS=0` for text-only.)

---

### Memory System (Phase A1 — SQLite events + rolling summary)

`app/memory.py` adds a local SQLite store (WAL mode, default `~/golova-memory.db`, ~40 KB empty) behind `MEMORY_DB`.

| Table | Contents |
|---|---|
| `events` | one row per answered utterance: `ts`, `kind`, `speaker_id`, `text_en` (transcript), `answer_ru`, `answer_en`, `frame_b64_ref` |
| `summaries` | rolling daily summaries: `ts_start` (local midnight), `ts_end`, `scope='day'`, `text` (EN, ≤70 words), `text_ru` |
| `persons` | reserved for voice/face identity (A2/A3) |

How it works:
- **Logging:** `process_utterance()` writes one event after the answer is sent (EN transcript + EN/RU answers).
- **Hourly summary:** a background `SummaryWorker` thread runs every `MEMORY_SUMMARY_INTERVAL_SECS` (default 3600 s), waits while an utterance is being processed, sends the previous summary + new events (text only, no image) to Cosmos VLM with `max_tokens=120`, `temperature=0.2`, then translates the summary to Russian via CT2 and saves a new `day` row. No new events -> no VLM call.
- **Prompt injection:** each question gets a fresh system prompt built from persona (≤70 tok) + today's summary (≤95 tok) + yesterday's summary (≤45 tok) + top-3 earlier events before today (≤75 tok) + speaker line (≤15 tok). Raw history is never replayed. `build_prompt()` asserts the prompt is ≤**330 tokens** (4 chars/token estimate); the service logs the first 200 chars of the injected memory context.
- **CLI:** `python3 -m app.memory --stats --events 5`, `--summarize` (one manual summary run via VLM), `--purge --yes` (delete all memory).
- **Disable / revert:** `MEMORY_DB=0` (or `off`) skips opening the DB; the prompt stays byte-identical to the pre-memory persona.

### A1 verification (Dec 24 2026)

| Check | Result |
|---|---|
| `python3 scripts/test_memory.py` (offline: persistence, summarize/merge, prompt budget incl. worst-case ≤330 tok, worker busy-skip, `process_utterance` logging with/without memory, env switch) | 8/8 PASS |
| `python3 scripts/smoke_test.py` (adds `memory_sqlite` check) | 5/5 PASS |
| Integration via real Cosmos VLM + live camera frame (temp DB) | answer 3.68 s logged with EN transcript + EN/RU answers; summary generated in 0.81 s (RU translation present); next-day prompt contained `Yesterday: …` + earlier moments |
| Service restart with memory (cold start HTTP 200 ~10 s) | startup log `[mem] db=/home/enochroot/golova-memory.db events=0 summaries=0 persons=0`, `summary job every 3600s`; 2.0 GiB available, Swap 0B, OOM 0 |

Note: synthetic TTS playback through the speakers cannot serve as a live mic test while WebRTC AEC is enabled — the echo canceller cancels speaker output in `reachy_aec_source` by design (raw mic also barely couples to the speaker: RMS ~0.014 vs ~0.010 ambient even at 100% volume). Live `/ws` voice checks still need a real voice; `process_utterance` was validated directly against the real VLM/camera.

---

## 5. Russian Language Support ("Translation Sandwich")

Cosmos-Reason2-2B is English-only and there is no RAM for a second big VLM, so Russian is achieved with small CPU components around the unchanged VLM:

| Stage | Component | Model / location | Notes |
|---|---|---|---|
| RU speech -> EN text | faster-whisper `small` int8 CPU, `task="translate"` | `~/.cache/huggingface/hub/models--Systran--faster-whisper-small` (~464 MB) | Single STT pass; the English transcript is shown in the UI |
| EN VLM answer -> RU text | CTranslate2 `opus-mt-en-ru` int8, in-process lazy-loaded | `~/models/ct2/opus-mt-en-ru` (82 MB, from `sankity/opus-mt-en-ru-ct2-int8`) | `app/translate.py`; uses `source.spm` for encode, `target.spm` for decode |
| RU answer -> speech | Piper TTS (`piper-tts 1.9.2`) subprocess worker | `voices/ru_RU-dmitri-medium.onnx` + `.onnx.json` (63 MB) | `app/piper_worker.py` + `app/piper_tts_client.py`; playback by `paplay` |

**Critical translator detail:** the CT2 model config has `add_source_eos: false`. Appending `"</s>"` to the source tokens is **required**; without it MarianMT degenerates into repetition loops ("Столица Франции, столице Франции, находится Париж, Париж..."). With `["...", "</s>"]` and `beam_size=2` outputs are clean and fast (~0.12-0.35 s/sentence). Input is split by sentence before translation.

**Quality / latency measured on the Jetson (CPU int8):**
| Step | Latency |
|---|---|
| Whisper `small` int8 translate (warmed, 2-3 s utterance) | ~3.2-4.0 s (first call after warmup ~6.5 s; startup now warms it) |
| Whisper `base` multilingual int8 translate (same utterance) | ~1.2-1.4 s (faster but less accurate Russian) |
| CT2 en->ru (warm, per sentence) | ~0.12-0.35 s (first load ~0.4-0.7 s) |
| Piper load / synth 2.4 s speech | ~1.0 s / ~0.26 s |
| Cosmos VLM with frame (1-2 sentences) | ~2.7-4.1 s |
| Live pipeline: STT -> UI token+done | ~6.5-8 s total (text appears before TTS starts) |

### Dependencies installed on the Jetson
```bash
apt-get install -y zram-tools pulseaudio-utils
pip install --break-system-packages faster-whisper sentencepiece piper-tts
# earlier: onnxruntime opencv-python-headless fastapi "uvicorn[standard]" websockets wsproto
```
No torch/transformers were installed (CT2 model is a pre-converted HF repo; conversion on the Jetson avoided).

### zram — currently DISABLED (on request, Dec 24 2026)
zram was configured in Phase 0 as crash insurance and then disabled per user request:
- `zramswap.service`: inactive + disabled (`sudo systemctl disable --now zramswap`)
- `zram` kernel module unloaded; `/dev/zram0` gone; `swapon --show` is empty (Swap: 0B)
- `/etc/sysctl.d/99-zram-tuning.conf` removed; `vm.swappiness=60`, `vm.page-cluster=3` (defaults restored)
- `zram-tools` package remains installed; `/etc/default/zramswap` keeps the tuned values (`ALGO=lzo-rle`, `PERCENT=25`, `PRIORITY=100`)

To re-enable later (note: this kernel's zram supports `lzo`, `lzo-rle`, `zstd` — **not lz4**, so zram-tools' default `lz4` fails):
```bash
printf 'ALGO=lzo-rle\nPERCENT=25\nPRIORITY=100\n' | sudo tee /etc/default/zramswap
printf 'vm.swappiness=20\nvm.page-cluster=0\n' | sudo tee /etc/sysctl.d/99-zram-tuning.conf
sudo sysctl -p /etc/sysctl.d/99-zram-tuning.conf
sudo systemctl enable --now zramswap
```

### Memory budget (measured, all components running)
```
Mem: 7.3Gi total, ~5.5-6.1Gi used, ~1.4-2.0Gi available (≈1.9Gi after cold restart; ≈1.4Gi after warmup + live queries)
Swap: 0B (zram disabled)
```
Process RSS: `llama-server` ~4.26 GB; audio chat (Whisper small int8 + CT2 translator, post-warmup + live queries) ~1.1 GB; Piper worker ~0.3 GB.

**Memory gates after each phase:** available >= 500 MiB, `curl :8090/health` = 200, no real OOM-killer entries in `dmesg` (the boot line about `systemd-oomd.socket` being skipped is not an OOM event). All passed.

**If pressure appears:** Cosmos `-c 8192` -> `-c 4096`, Whisper `small` -> `base` multilingual, or `ENABLE_TTS=0`.

---

## 6. Key Files on the Jetson

| File | Purpose |
|------|---------|
| `~/golova/` | **Project git repo** (self-contained, remote `https://github.com/schrab/golova.git`) |
| `~/golova/run_web_vision_chat_minimal.py` | Vision-only Web Vision Chat (8091) |
| `~/golova/run_web_vision_chat_audio.py` | Audio Web Vision Chat with Russian sandwich + TTS (8092) |
| `~/golova/app/` | Needed app modules (`audio`, `camera`, `config`, `llm`, `pipeline`, `stt`, `web`, `translate`, `piper_tts_client`, `piper_worker`) |
| `~/golova/app/translate.py` | Inline CT2 en->ru translator (`tr_en2ru`, `tr_en2ru_safe`) |
| `~/golova/app/stt.py` | STT class (accepts `task=` / `language=` per call) |
| `~/golova/app/memory.py` | SQLite memory store + `SummaryWorker` + bounded prompt builder (CLI) |
| `~/golova/scripts/test_memory.py` | Offline memory tests (8 cases, temp DBs, no models/mic/camera) |
| `~/golova-memory.db` | Live SQLite memory DB (WAL; created at first start; `MEMORY_DB` overrides) |
| `~/golova/app/piper_worker.py` | Piper TTS JSON-lines subprocess worker |
| `~/golova/app/piper_tts_client.py` | `PiperTTS` client + sentence splitting + `paplay` + respawn |
| `~/golova/scripts/start_minimal_audio.sh`, `start_minimal_ws.sh` | Repo launchers (Russian defaults, env-overridable) |
| `~/golova/scripts/download_models.py` | Fetch CT2 en->ru model + Piper voice (not committed) |
| `~/golova/scripts/smoke_test.py` | Component smoke test (translator, Piper, STT, VLM health, SQLite memory) |
| `~/golova/deploy/cosmos-llama.service` | VLM server systemd unit (repo copy) |
| `~/golova/voices/ru_RU-dmitri-medium.onnx(.json)` | Russian Piper voice (`.onnx` gitignored, downloaded) |
| `~/golova/docs/` | All docs (repo copy) |
| `~/reachy-mini-jetson-assistant/` | Legacy upstream clone + backups (`run_web_vision_chat_audio.py.bak`, `app/stt.py.bak`), kept as fallback |
| `~/models/ct2/opus-mt-en-ru/` | CT2 int8 en->ru model (`model.bin`, `source.spm`, `target.spm`, `config.json`) |
| `~/start_minimal_audio.sh` | Wrapper -> `~/golova/scripts/start_minimal_audio.sh` |
| `~/start_minimal_ws.sh` | Wrapper -> `~/golova/scripts/start_minimal_ws.sh` |
| `~/run_web_vision_chat_audio.log` | Audio version logs |
| `~/run_web_vision_chat_minimal.log` | Minimal version logs |
| `~/cosmos-llama.service.bak` | Backup of VLM systemd unit |
| `~/baseline_mem.txt` | Memory snapshot before Russian work |
| `/etc/systemd/system/cosmos-llama.service` | VLM server unit |
| `/etc/default/zramswap` | tuned zram config retained, service disabled (no swap) |
| `~/docs/` | Mirror of all workspace documentation `.md` files |
| `/etc/cron.d/jetson-vision-chat` | Weekly (Sun 04:00) `truncate -s 0` of `~/run_web_vision_chat_*.log` (logrotate is not installed) |

---

## 7. Verification / Test Recipes

### Full component smoke test (no mic/camera needed)
```bash
cd ~/golova
python3 scripts/smoke_test.py
```

### Translator only
```bash
cd ~/golova
python3 -c "from app.translate import tr_en2ru; print(tr_en2ru('The person is wearing a black top. Two sentences here. What is on the camera?'))"
```

### Piper voice smoke test
```bash
cd ~/golova
python3 - <<'PY'
from app.piper_tts_client import PiperTTS
tts = PiperTTS(); assert tts.load()
assert tts.synthesize_to_file("Привет, мир. Я вижу тебя на камере.", "/tmp/t.wav")
tts.unload()
PY
paplay /tmp/t.wav
```

### WebSocket check
Connect to `ws://<jetson-ip>:8092/ws`: live `frame` messages stream; ask in Russian -> receive `transcript` (English, `translated:true`), `token` (Russian), `done` with `en`/`ru`/`stt_time`/`translate_time`/`vlm_time`, and audible Russian speech from speakers.

### Memory checks
```bash
cd ~/golova
python3 scripts/test_memory.py          # 8/8 offline tests
python3 -m app.memory --stats --events 5 # counts + recent events
python3 -m app.memory --summarize       # manual hourly summary run (real VLM)
MEMORY_DB=0 bash ~/start_minimal_audio.sh  # memory off (revertible)
```

### No-zram test run (Dec 24 2026, zram disabled, Swap 0B)

Service was stopped for the component/E2E tests so test memory was not stacked on the running service (~2.8 GiB available before tests), then restarted.

| Test | Result | Memory checkpoint |
|---|---|---|
| Piper worker load + synth WAV | OK | 2.60 GiB available |
| Whisper `small` int8 translate (3.4 s RU utterance) | load 1.85 s; 3.61 s / 3.49 s; "Have a wonderful day today. Tell me what you see on the camera." | 2.05 GiB available |
| CT2 en->ru | 0.34 s first (incl. load), 0.59 s for 2-sentence answer | 1.98 GiB available |
| Live camera frame (/dev/video0) + Cosmos VLM | frame captured, VLM 4.16 s (TTFT 2.74 s) | 1.98 GiB available |
| Full `process_utterance` E2E (STT -> VLM -> CT2 -> WS msgs -> Piper -> paplay) | 20.71 s incl. ~10 s spoken answer; `transcript`/`token`/`done` correct; token == done.ru, Cyrillic, en != ru | 1.95 GiB available; peak test RSS 769 MB |
| Degradation: translator missing, Piper killed+respawn, VLM raises, filler filter | all passed | 2.69 GiB available |
| Service restart (cold start) | HTTP 200 after 10 s | 5.5 GiB used / **1.8 GiB available**, Swap 0B |
| Live WebSocket run (35 s, Russian speech through mic) | 393 frames; 2 complete `transcript` -> `token` -> `done` (en+ru) cycles | 1.8 GiB available, Swap 0B |

No OOM-killer entries in `dmesg` at any checkpoint (`oom_killer=0`).

### Degradation tests (passed)
| Case | Behavior |
|---|---|
| Missing/broken translator dir | `[trans] en2ru failed: ... passing through raw text`, English answer still sent |
| VLM raises / Cosmos down | `VLM query error` logged, `done` with `error` field sent, mic resumes, loop continues |
| Piper worker killed | Next `speak()` respawns worker and continues; if load fails -> text-only, no crash |
| STT/garbage/short filler | Filtered, mic resumes immediately |
| OOM pressure | No swap/zram currently (disabled on request); ~1.8 GiB available headroom. Mitigate with `-c 4096`, `STT_MODEL=base`, `ENABLE_TTS=0`, or re-enable zram as above |

---

## 8. Key Learnings / Troubleshooting

| Issue | Cause | Fix |
|-------|-------|-----|
| VLM repetition loops / garbage | `-ctk turbo3 -ctv turbo3` llama-server flags | Remove flags; use `--jinja --image-min-tokens 1024` |
| CT2 en->ru output repeats itself | missing source EOS for MarianMT (`add_source_eos: false`) | Append `</s>` to source tokens, `beam_size=2` |
| `from piper_tts import ...` imports our own module | `app/piper_tts.py` shadowed the installed package when running from `app/` | Client module renamed to `app/piper_tts_client.py` |
| zram-tools service fails "setting compression algo to lz4" | kernel only has `lzo/lzo-rle/zstd` | Set `ALGO=lzo-rle` in `/etc/default/zramswap` and restart |
| `pkill -f "run_web_vision_chat_audio.py --port 8092"` kills ssh session | pattern matches the remote shell command itself | Use `pkill -f "[r]un_web_vision_chat_audio.py --port 8092"` |
| STT feels slow (4 s+) in ru mode | `small` int8 on Orin CPU | Use `STT_MODEL=base` (~1.2-1.4 s, slightly lower Russian accuracy) |
| WebSocket rejected / wrong path | wrong path or missing WS deps | `ws://<host>:<port>/ws`; install `uvicorn[standard] websockets wsproto` |
| Token fragmentation (word salad UI) | one `token` per streamed fragment | Accumulate full answer, send single `token` + `done` |
| Camera "can't open by index" | another process holds `/dev/video0` | Stop the other vision-chat instance first |
| TTS feedback loop | mic active during playback | `speak()` runs before `mic.resume()`; optional `TTS_SINK` to route elsewhere |
| Deprecation warning `import piper` | piper-tts 1.9.2 renamed package | Use `from piper_tts import PiperVoice, SynthesisConfig` |

---

## 9. URLs

- **VLM server API:** `http://<jetson-ip>:8090` (health `/health`, models `/v1/models`)
- **Web Vision Chat + Audio (current, Russian):** `http://<jetson-ip>:8092` (WebSocket `ws://<jetson-ip>:8092/ws`)
- **Minimal Web Vision Chat (vision only):** `http://<jetson-ip>:8091` (WebSocket `ws://<jetson-ip>:8091/ws`)

---

## 10. Git repository (golova)

- **Location:** `/home/enochroot/golova` (self-contained; the runtime service now runs from here)
- **Remote:** `git@github.com:schrab/golova.git` (HTTPS: `https://github.com/schrab/golova.git`), branch `main`
- **Auth:** repo-local `core.sshCommand = ssh -i /home/enochroot/.ssh/id_ed25519_enticore -o IdentitiesOnly=yes` (the default key authenticates as a different account; the enticore key authenticates as `schrab`)
- **Committed:** sources, app modules, configs, UI, launchers, scripts (`download_models.py`, `smoke_test.py`), docs, deploy unit template, voice `.onnx.json`. **Not committed** (see `.gitignore`): `voices/*.onnx` (63 MB, fetched by `scripts/download_models.py`), Whisper/CT2 model caches under `~/models` and `~/.cache/huggingface`, `__pycache__`, logs, backups.
- **Large models at runtime:**
  - `~/models/Cosmos-Reason2-2B-GGUF/` (VLM GGUF + mmproj) — not downloaded by the script; see `deploy/cosmos-llama.service`
  - `~/models/ct2/opus-mt-en-ru/` (82 MB) — `python3 scripts/download_models.py`
  - `~/golova/voices/ru_RU-dmitri-medium.onnx` (63 MB) — `python3 scripts/download_models.py`
- **Launchers:** repo scripts `~/golova/scripts/start_minimal_audio.sh` (8092) and `start_minimal_ws.sh` (8091); home wrappers `~/start_minimal_audio.sh` and `~/start_minimal_ws.sh` just `exec` them.
- **Old clone** `~/reachy-mini-jetson-assistant` is left untouched (upstream NVIDIA repo + backups `run_web_vision_chat_audio.py.bak`, `app/stt.py.bak`).
- **Reproduce from scratch:**
```bash
git clone git@github.com:schrab/golova.git ~/golova
cd ~/golova
python3 scripts/download_models.py
# place Cosmos-Reason2-2B GGUF + mmproj in ~/models/Cosmos-Reason2-2B-GGUF/
# install deps: pip install --break-system-packages -r requirements.txt
python3 scripts/smoke_test.py
setsid nohup bash ~/start_minimal_audio.sh >> ~/run_web_vision_chat_audio.log 2>&1 < /dev/null &
```
- **Verify running instance after the move:** process cwd is `/home/enochroot/golova`, Piper worker cmdline uses `/home/enochroot/golova/app/piper_worker.py --model-dir /home/enochroot/golova/voices`; cold start HTTP 200 in ~10 s; smoke test 5/5 PASS (incl. memory); live WebSocket run (Russian speech -> `transcript` -> `token` -> `done`) OK with ~2.0 GiB available and no OOM events (zram still disabled, Swap 0B).
- **Phase A1 (memory) shipped:** `app/memory.py`, `scripts/test_memory.py`, launcher `MEMORY_DB`/`MEMORY_SUMMARY_INTERVAL_SECS` exports, smoke test memory check, docs updated; memory DB `~/golova-memory.db` (WAL).
