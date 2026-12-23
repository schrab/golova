# golova — Reachy Mini Vision Chat on NVIDIA Jetson (EN + RU)

Minimal, self-contained web vision chat for an NVIDIA Jetson Orin Nano with a USB webcam:
live camera feed in the browser, Silero VAD, faster-whisper STT, Cosmos-Reason2-2B VLM
served by `llama-server`, and a Russian "translation sandwich"
(Whisper translate ru→en → VLM → CTranslate2 opus-mt-en-ru) with Piper Russian TTS.

No Reachy robot control, no face tracking, no wake word.

> Based on [NVIDIA-AI-IOT/reachy-mini-jetson-assistant](https://github.com/NVIDIA-AI-IOT/reachy-mini-jetson-assistant)
> (Apache-2.0). See `LICENSE`, `NOTICE`, `THIRD-PARTY-NOTICES.md`.

## Architecture

| Component | File | Port |
|---|---|---|
| VLM server (Cosmos-Reason2-2B Q4_K_M + mmproj, llama.cpp) | `deploy/cosmos-llama.service` | 8090 |
| Minimal vision-only web chat | `run_web_vision_chat_minimal.py` | 8091 |
| Audio web chat (Russian sandwich + Piper TTS) | `run_web_vision_chat_audio.py` | 8092 |

```
Mic (USB Audio) -> Silero VAD -> faster-whisper (language=ru, task=translate) -> EN transcript (UI/log)
Camera (/dev/video0) + EN transcript -> Cosmos-Reason2-2B (:8090) -> EN answer
EN answer -> CT2 opus-mt-en-ru int8 (in-process, app/translate.py) -> RU answer (WS token/done)
RU answer -> Piper TTS worker (ru_RU-dmitri-medium) -> paplay -> mic.resume()
```

English mode (`ASSISTANT_LANG=en`) skips translation and TTS and uses `base.en` STT.

## Repository layout

```
golova/
├── run_web_vision_chat_audio.py    # audio chat: VAD + STT + translation sandwich + TTS (port 8092)
├── run_web_vision_chat_minimal.py  # vision-only chat (port 8091)
├── app/
│   ├── audio.py, camera.py, config.py, llm.py, pipeline.py, web.py
│   ├── stt.py                      # faster-whisper wrapper (supports per-call task/language)
│   ├── translate.py                # CT2 en->ru MarianMT translator (lazy-loaded)
│   ├── piper_tts_client.py         # Piper worker client + sentence splitting + paplay
│   ├── piper_worker.py             # Piper subprocess worker (JSON lines)
│   └── memory.py                   # SQLite memory (events, daily summaries, persons) + prompt builder + summary worker
├── static/index.html               # web UI
├── config/*.yaml                   # VAD and app settings
├── scripts/
│   ├── start_minimal_audio.sh      # launcher (Russian defaults, env-overridable)
│   ├── start_minimal_ws.sh         # launcher for vision-only chat
│   ├── download_models.py          # download CT2 en->ru model + Piper voice
│   ├── smoke_test.py               # component smoke test (translator, Piper, STT, VLM health, SQLite memory)
│   └── test_memory.py              # offline memory tests (8 cases, temp DBs)
├── deploy/cosmos-llama.service     # systemd unit for llama-server :8090
├── docs/                           # project documentation (start with Web-Vision-Chat-Documentation.md)
├── voices/*.onnx.json              # Piper voice configs (large .onnx ignored, fetched by download_models.py)
├── requirements.txt
└── .gitignore
```

Models and large binaries are **not** committed (see `.gitignore`):
- VLM GGUF/mmproj: `~/models/Cosmos-Reason2-2B-GGUF/` (1.28 GB + 0.82 GB)
- CT2 en->ru: `~/models/ct2/opus-mt-en-ru/` (82 MB, fetched by `scripts/download_models.py`)
- Piper voice: `voices/ru_RU-dmitri-medium.onnx` (63 MB, fetched by `scripts/download_models.py`)
- Whisper `small`: auto-downloaded by faster-whisper to `~/.cache/huggingface/` on first use

## Requirements

- NVIDIA Jetson Orin Nano 8GB, JetPack 7.2, Python 3.12 (tested with `llama-server` from
  `/opt/jetson-gemma4-assistant/bin-turboquant/llama-server`)
- USB webcam + mic (tested: "HD Webcam C525"), PulseAudio/PipeWire tools (`paplay`, `parecord`, `pactl` from `pulseaudio-utils`)
- Python packages:

```bash
pip install --break-system-packages -r requirements.txt
```

- Models:

```bash
python3 scripts/download_models.py     # CT2 opus-mt-en-ru + Piper ru_RU-dmitri-medium voice
# Whisper model downloads automatically on first start.
# VLM GGUF + mmproj must be placed in ~/models/Cosmos-Reason2-2B-GGUF/ (see docs).
```

## Quick start

```bash
# VLM server (systemd, port 8090) — unit template in deploy/cosmos-llama.service
sudo cp deploy/cosmos-llama.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now cosmos-llama

# Audio vision chat with Russian support (port 8092)
setsid nohup bash scripts/start_minimal_audio.sh >> ~/run_web_vision_chat_audio.log 2>&1 < /dev/null &

# Vision-only chat (port 8091)
setsid nohup bash scripts/start_minimal_ws.sh > ~/run_web_vision_chat_minimal.log 2>&1 < /dev/null &

# Open http://<jetson-ip>:8092/ (WebSocket path: /ws)
```

On the Jetson the convenience wrappers `~/start_minimal_audio.sh` and `~/start_minimal_ws.sh`
exec the scripts in this repo.

Stop (self-safe pkill; plain `pkill -f` can kill the ssh shell):

```bash
pkill -f "[r]un_web_vision_chat_audio.py --port 8092"
```

## Environment variables

| Variable | Default (launcher) | Meaning |
|---|---|---|
| `ASSISTANT_LANG` | `ru` | `ru` enables translation sandwich + ru STT + TTS defaults; `en` reverts |
| `STT_MODEL` | `small` (ru) / `base.en` (en) | faster-whisper model id |
| `STT_LANG` | `ru` (ru) / `en` (en) | Whisper source language |
| `STT_COMPUTE_TYPE` | `int8` | CTranslate2 compute type |
| `CT2_EN_RU_DIR` | `~/models/ct2/opus-mt-en-ru` | en->ru CT2 model directory |
| `CT2_INTRA_THREADS` | `2` | translator CPU threads |
| `ENABLE_TTS` | `1` (ru) / `0` (en) | enable Piper TTS playback |
| `PIPER_VOICE` | `ru_RU-dmitri-medium` | voice name in `voices/` without `.onnx` |
| `TTS_SINK` | unset | optional `paplay --device=<sink>` override |
| `MEMORY_DB` | `~/golova-memory.db` | SQLite memory path; `0`/`off` disables memory |
| `MEMORY_SUMMARY_INTERVAL_SECS` | `3600` | rolling day-summary interval (seconds) |

Revert to English mode without editing files:

```bash
setsid nohup env ASSISTANT_LANG=en bash scripts/start_minimal_audio.sh >> ~/run_web_vision_chat_audio.log 2>&1 < /dev/null &
```

## WebSocket messages (port 8092)

- `frame` — camera JPEG base64 stream (10 fps)
- `transcript` — `{"text": "...", "translated": true, "stt_time": ..., "duration": ...}` (English in ru mode)
- `token` — full answer text (Russian in ru mode), sent once
- `done` — `{"ttft": ..., "vlm_time": ..., "tokens": ..., "stt_time": ..., "translate_time": ..., "en": "...", "ru": "..."}` (in ru mode)
- `info` — models/config at startup; `ptt_state`, `speaker_state` — existing minimal UI messages

## Testing

```bash
python3 scripts/smoke_test.py
```

Tests translator, Piper synth, Whisper translate, VLM health and SQLite memory; no mic/camera needed.
`python3 scripts/test_memory.py` runs 8 offline memory tests (events, summary merge, 330-token prompt budget,
summary worker, `process_utterance` logging, env switch). `python3 -m app.memory --stats --events 5`
inspects the live database. Performance/latency numbers and the no-zram test run are documented in
`docs/Web-Vision-Chat-Documentation.md`.

## Memory (Phase A1)

`app/memory.py` keeps a SQLite WAL database at `~/golova-memory.db` with `events` (one row per answered
utterance), `summaries` (rolling daily summary in EN + RU, regenerated hourly by the VLM with
`max_tokens=120`, `temperature=0.2`) and `persons` (reserved for voice/face identity). Each question gets
a bounded system prompt (≤330 tokens): persona + today's/yesterday's summary + up to 3 earlier events +
speaker line; raw history is never replayed. Set `MEMORY_DB=0` to disable.

## Notes

- zram is currently **disabled** on the Jetson (Swap 0B); steady-state free memory is ~1.8 GiB.
  Avoid loading extra models concurrently; see troubleshooting in the docs.
- Re-enable zram instructions are in `docs/Web-Vision-Chat-Documentation.md` §5.
- Log rotation: weekly `truncate -s 0` via `/etc/cron.d/jetson-vision-chat` (outside the repo).
