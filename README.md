# golova — Reachy Mini Vision Chat on NVIDIA Jetson (EN + RU)

Minimal, self-contained web vision chat for an NVIDIA Jetson Orin Nano with a USB webcam:
live camera feed in the browser, Silero VAD, faster-whisper STT (CUDA fp16 worker, CPU fallback),
Cosmos-Reason2-2B VLM served by `llama-server`, and a Russian "translation sandwich"
(Whisper translate ru→en → VLM → CTranslate2 opus-mt-en-ru) with Piper Russian TTS. In Russian mode
complete VLM sentences are translated and sent to the UI/Piper as they stream, overlapping TTS with VLM generation.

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
Mic (USB Audio) -> Silero VAD -> faster-whisper (language=ru, task=translate; CUDA fp16 worker, CPU fallback) -> EN transcript (UI/log)
Camera (/dev/video0) + EN transcript -> Cosmos-Reason2-2B (:8090) -> EN answer (streamed)
complete EN sentence -> CT2 opus-mt-en-ru int8 (app/translate.py via app/streaming.py) -> RU sentence -> WS token + Piper TTS queue
Piper TTS worker (ru_RU-dmitri-medium) -> paplay (starts while VLM still generating) -> mic.resume() after playback
```

English mode (`ASSISTANT_LANG=en`) skips translation and TTS and uses `base.en` STT.

## Repository layout

```
golova/
├── run_web_vision_chat_audio.py    # audio chat: VAD + STT + translation sandwich + TTS (port 8092)
├── run_web_vision_chat_minimal.py  # vision-only chat (port 8091)
├── app/
│   ├── audio.py, camera.py, config.py, llm.py, pipeline.py, web.py
│   ├── stt.py                      # faster-whisper wrapper (STT_DEVICE/STT_COMPUTE, CUDA worker client, CPU fallback)
│   ├── stt_cuda_worker.py          # resident CUDA Whisper subprocess (isolated CUDA CTranslate2 wheel)
│   ├── translate.py                # CT2 en->ru MarianMT translator (lazy-loaded, CPU int8)
│   ├── streaming.py                # incremental sentence splitter + streaming translation/TTS pipeline
│   ├── piper_tts_client.py         # Piper worker client + sentence splitting + paplay
│   ├── piper_worker.py             # Piper subprocess worker (JSON lines)
│   └── memory.py                   # SQLite memory (events, daily summaries, persons) + prompt builder + summary worker
├── static/index.html               # web UI
├── config/*.yaml                   # VAD and app settings
├── scripts/
│   ├── start_minimal_audio.sh      # launcher (Russian defaults, env-overridable)
│   ├── start_minimal_ws.sh         # launcher for vision-only chat
│   ├── download_models.py          # download CT2 en->ru model + Piper voice
│   ├── setup_cuda_stt.sh           # isolated CUDA CTranslate2 + cuDNN setup / --check
│   ├── smoke_test.py               # component smoke test (translator, Piper, STT, VLM health, SQLite memory)
│   ├── test_stt_config.py          # STT_DEVICE/STT_COMPUTE resolution tests
│   ├── test_streaming.py           # offline streaming translation/TTS pipeline tests
│   └── test_memory.py              # offline memory tests (9 cases, temp DBs)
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
- CUDA CTranslate2 wheel (JetPack 7.2 / CUDA 13.2 / sm_87): extracted to `~/golova-cuda/ct2` by
  `scripts/setup_cuda_stt.sh`, never installed into site-packages (main environment keeps CPU CT2 4.9.4)

## Requirements

- NVIDIA Jetson Orin Nano 8GB, JetPack 7.2, Python 3.12 (tested with `llama-server` from
  `/opt/jetson-gemma4-assistant/bin-turboquant/llama-server`)
- USB webcam + mic (tested: "HD Webcam C525"), PulseAudio/PipeWire tools (`paplay`, `parecord`, `pactl` from `pulseaudio-utils`)
- Python packages:

```bash
pip install --break-system-packages -r requirements.txt
# optional CUDA Whisper (needs sudo for libcudnn9-cuda-13 + ldconfig):
bash scripts/setup_cuda_stt.sh        # verify only: bash scripts/setup_cuda_stt.sh --check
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
| `STT_DEVICE` | `cuda` (launcher; validated) | `cuda` = isolated CUDA Whisper worker, `cpu` = old CPU path |
| `STT_COMPUTE` | `auto` (`float16` on cuda, `int8` on cpu) | CTranslate2 compute type |
| `STT_COMPUTE_TYPE` | unset | legacy alias used only when `STT_COMPUTE` is unset/`auto` |
| `STT_CUDA_SITE` | `~/golova-cuda/ct2` | isolated CUDA CTranslate2 directory |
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
- `token` — in Russian mode, one message per complete translated sentence, streamed in order (chunks after the first start with a space; the UI concatenates them)
- `done` — `{"ttft": ..., "vlm_time": ..., "tokens": ..., "stt_time": ..., "translate_time": ..., "first_ru_time": ..., "en": "...", "ru": "..."}` (in ru mode)
- `info` — models/config at startup (includes `stt_device`/`stt_compute_type`, `memory`); `ptt_state`, `speaker_state` — existing minimal UI messages

## Testing

```bash
python3 scripts/test_stt_config.py           # STT_DEVICE/STT_COMPUTE resolution (offline)
python3 scripts/test_streaming.py            # streaming translation/TTS pipeline (offline)
python3 scripts/test_memory.py               # 9 offline memory tests
STT_DEVICE=cpu  python3 scripts/smoke_test.py
STT_DEVICE=cuda python3 scripts/smoke_test.py
```

Smoke tests translator, Piper synth, Whisper translate, VLM health and SQLite memory; no mic/camera needed.
`python3 -m app.memory --stats --events 5` inspects the live database. Performance/latency numbers,
the CUDA benchmark/soak and the no-zram test run are documented in `docs/Web-Vision-Chat-Documentation.md`.

## CUDA Whisper (Phase B0+B)

On JetPack 7.2 (CUDA 13.2, sm_87) Whisper `small` runs on the GPU in `float16` via a resident worker
process (`app/stt_cuda_worker.py`). The CUDA-enabled CTranslate2 wheel
(`4.8.1+reachy.jp72.cu132.sm87`, SHA256 `cd553ca1932127d16e4c2d2e38599b2e70a2a4ee8b7d06b1ec0eb37a1d38185a`)
is built **without the CPU backend**, so it lives isolated in `~/golova-cuda/ct2` and is loaded only by
the worker; the main environment keeps CPU `ctranslate2==4.9.4` for the en→ru translator and the
`STT_DEVICE=cpu` fallback. `scripts/setup_cuda_stt.sh` installs `libcudnn9-cuda-13`, adds
`/etc/ld.so.conf.d/cuda-13-2.conf`, verifies and extracts the wheel.

- Launcher default: `STT_DEVICE=cuda`, `STT_COMPUTE=auto` (→ `float16`). Revert with `STT_DEVICE=cpu`.
- Worker failure at load/transcribe falls back to CPU int8 automatically (or reports an error and respawns).
- Measured (warmed, 3.4 s Russian utterance): median **0.56 s** vs ~3.5 s CPU; worker RSS ~1.56 GB.
- Stability run was stopped early at user request after 11 samples (~5.5 min) + 17 real live utterances:
  1.39-1.61 GiB available, 0 OOM, chat/VLM HTTP 200, Russian answers verified. A full 30-min soak was not run.
- Cosmos VLM is managed by `cosmos-llama.service` with `-c 4096` (reduced from 8192) to keep ≥1.5 GiB available.
- VLM `-ngl` sweep (real image, 3 prompts × 2 runs): full offload `-ngl 999` (all 28 layers) is fastest
  (TTFT 2.51 s, 36.6 tok/s decode) vs 24/20/16/12/0 layers (3.18-5.63 s, 25.8-15.4 tok/s). The current
  llama.cpp build (`b2-60fb491`, sm_87) already includes the Orin MMVQ `small_k` kernel.
- VLM `--image-min-tokens` sweep (8 real frames × 2 prompts): `1024` → TTFT 2.46 s / total 4.29 s;
  `768` → 1.75 s / 3.49 s; `512` → **1.25 s / 2.89 s** (−49% TTFT, −33% total, prompt tokens 1085 → 589).
  Quality check stayed comparable at 512 (all main objects recognized; 768 had 2 self-contradictory clothing
  claims, 512 none). The unit now runs `--image-min-tokens 512`; revert to 1024 in `deploy/cosmos-llama.service`.

## Streaming translation + TTS (P1)

In Russian mode `app/streaming.py` detects complete English sentences on the VLM stream and translates
them on a worker thread immediately; a second worker sends each translated sentence to Piper/paplay
while the VLM is still generating. `done` and memory logging happen after VLM+translation, then the
pipeline waits for playback before `mic.resume()`.

- Real benchmark (Cosmos :8090, real camera frame, CPU CT2, real Piper + `paplay` to a null sink; 3 prompts
  with 2-4 sentence answers): median savings vs the serialized pipeline were **1.88 s** for first UI text,
  **1.88 s** for first audio, and **1.88 s** for total time (range 0.94-2.72 s). Single-sentence answers
  see ~0 gain; in the 4-sentence run first audio started before the VLM finished.
- Always on in ru mode; no new dependency or env flag. Revert with `ASSISTANT_LANG=en` or git revert.
- Offline tests: `python3 scripts/test_streaming.py` (4/4 PASS). The existing UI already appends tokens
  (`textContent += msg.text`); rendered `static/index.html` with three sentence tokens and it showed the full
  concatenated answer in one bubble (no frontend change needed). Numbers and derivation are in
  `docs/Web-Vision-Chat-Documentation.md` §4.

## Memory (Phase A1)

`app/memory.py` keeps a SQLite WAL database at `~/golova-memory.db` with `events` (one row per answered
utterance), `summaries` (rolling daily summary in EN + RU, regenerated hourly by the VLM with
`max_tokens=120`, `temperature=0.2`) and `persons` (reserved for voice/face identity). Each question gets
a bounded system prompt (≤330 tokens): persona + today's/yesterday's summary + up to 3 earlier events +
speaker line; raw history is never replayed. WAL is bounded with `wal_autocheckpoint=1000`,
`journal_size_limit=4 MB`, and `PRAGMA wal_checkpoint(TRUNCATE)` on startup, `close()`, and each hourly
summary tick (live WAL 222 KB → 0 B after restart). Set `MEMORY_DB=0` to disable.

## Notes

- zram is currently **disabled** on the Jetson (Swap 0B); steady-state available memory with CUDA
  Whisper + Cosmos `-c 4096` is ~1.5-1.8 GiB. Avoid loading extra models concurrently; see troubleshooting in the docs.
- Re-enable zram instructions are in `docs/Web-Vision-Chat-Documentation.md` §5.
- Camera frames are JPEG q70 (was q80; measured live WS average 36,992 → 27,344 bytes, −26%) in both audio and minimal chats.
- Cosmos VLM runs `-ngl 999 -c 4096 --image-min-tokens 512` (~2.0 GiB available with CUDA Whisper worker + TTS loaded).
- Log rotation: weekly `truncate -s 0` via `/etc/cron.d/jetson-vision-chat` (outside the repo).
