# Golova — Web Vision Chat (Jetson Assistant, Vision + Audio + Russian)

**Date:** Thu Dec 24 2026  
**Target:** NVIDIA Jetson Orin Nano 8GB (Super), JetPack 7.2 (L4T r38), Python 3.12  
**Host:** `enochroot@jetson` (`/home/enochroot`)  
**Project repo:** `/home/enochroot/golova` (git, branch `main`, remote `git@github.com:schrab/golova.git` / https://github.com/schrab/golova.git; repo-local `core.sshCommand` selects `~/.ssh/id_ed25519_enticore` which authenticates as `schrab`)  
**Docs:** in repo at `/home/enochroot/golova/docs/` and mirrored at `/home/enochroot/docs/` (all workspace `.md` files; keep in sync)

---

## 1. Architecture Overview

| Layer | File | Port | Purpose |
|-------|------|------|---------|
| VLM server (default) | `qwen35-4b.service` | **8090** | Qwen3.5-4B Q4_K_M + mmproj Q8_0 served by llama.cpp (`-t 4 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 --reasoning off`); direct Russian (`VLM_DIRECT_RU=1`); Qwen3.5-2B / Qwen3-VL-2B switchable via `switch_vlm.sh` |
| VLM server (lightweight/fast profile) | `lfm3-vl-2b.service` | **8090** | LFM3-VL-2B Q4_K_M + mmproj Q8_0 served by upstream llama.cpp b13805; direct Russian; 24-layer hybrid (6 global attn) with small KV; profile `lfm3` |
| VLM server (revert) | `cosmos-llama.service` | **8090** | Cosmos-Reason2-2B Q4_K_M + mmproj served by llama.cpp; EN->RU sandwich (`VLM_DIRECT_RU=0`) |
| Minimal Web Vision Chat | `run_web_vision_chat_minimal.py` | **8091** | Web UI + live camera feed + periodic VLM queries (no audio) |
| Web Vision Chat + Audio | `run_web_vision_chat_audio.py` | **8092** | Web UI + mic + Silero VAD + tinyasr Russian STT (faster-whisper fallback) + VLM (Qwen3.5-4B direct Russian default; Qwen3.5-2B/Qwen3-VL-2B switchable; Cosmos + CT2 sandwich revert) + Piper TTS (static head, no Reachy motors) |
| A2 presence / auto-enrollment | `app/presence.py`, `app/recognition.py` | — | ONNX UltraFace detector, InsightFace w600k_mbf face embedder (512-d), WeSpeaker ResNet34 voice embedder (256-d, NumPy Kaldi fbank); presence trigger, look description, name learning |

**Data flow (audio version, default Russian mode `ASSISTANT_LANG=ru`):**
```
I2S2 mics (2x INMP441: left ch0 L/R->GND, right ch1 L/R->3.3V) -> stereo PipeWire AEC/raw (channels=2) or ALSA S32_LE 2ch 48k -> app/mic_array.py stereo_to_mono (MIC_DOWNMIX=avg default) + band-pass FIR (ALSA fallback) -> 16k mono -> MIC_VAD_GAIN / MIC_GAIN (tanh) -> Silero VAD (adaptive noise floor; webrtc AEC default AEC_ENABLED=1 channels=2, 0 opts out to raw I2S)
    |  (VAD on its own thread; mic never paused; speech_start during THINKING/SPEAKING -> barge-in)
    v
tinyasr en-ru-uk.tzf INT4 Zipformer CPU (stt_time ~0.1 s; default for direct Russian) / faster-whisper small CUDA fp16 worker (fallback + translate)
    |  direct_ru (VLM_DIRECT_RU=1, default): task="transcribe" -> Russian transcript
    |  sandwich (VLM_DIRECT_RU=0, Cosmos revert): task="translate" -> English transcript
    v
Transcript (shown in UI as `transcript`, printed on console)
    + Camera frame (IMX219 CSI via nvarguscamerasrc/GStreamer, 640x360 widescreen) -> VLM (llama.cpp :8090)
      direct_ru: Qwen3-VL-2B with Russian persona/prompts -> Russian answer streamed directly
      sandwich:  Cosmos-Reason2-2B -> English answer -> CT2 opus-mt-en-ru int8 per sentence
    v
Russian sentence -> WebSocket `token` (one per sentence) + `done` (ru; en only in sandwich mode + timings)
    -> Piper TTS worker (ru_RU-dmitri-medium) -> `paplay --device=TTS_SINK` (physical I2S sink = AEC sink_master) sentence by sentence
    -> translation and TTS overlap the ongoing VLM stream
    -> THINKING (after STT, before first TTS sentence): cached ~2 s "Э-э-э..." filler on TTS_SINK, stopped at first TTS/barge-in
    -> barge-in: stop filler/paplay, discard queued TTS, done{"interrupted": true} with partial ru/en, no new tokens
    -> mic is never paused (AEC removes echo; VAD stays alive during THINKING/SPEAKING)
```

**Presence / host path (A2/A2.5, `ENABLE_PRESENCE=1`):**
```
Camera (IMX219 CSI BGR latest frame, 640x360, 3 fps capture) -> PresenceLoop poll (2.5 s)
    -> UltraFace RFB-320 detect -> pick_best (trigger >=8% width, score >=0.5, central+large)
       -> greeting allowed at >=8%; face match/enroll only at >=15% width (small faces greet as unknown, no row)
    -> face sustained >=3 s and pipeline not busy (one trigger; no repeat while present)
       -> w600k_mbf face embedding -> find_person_by_face (cosine >=0.42)
          new -> persons row (first_seen, encounter_count=1)
          known -> increment_encounter
       -> build_prompt(person_id): speaker context / name / look_description / name hint / facts
       -> new person: one of 3 GREETING_VARIANTS; return: RETURN_VISIT_HINT (look + name)
       -> VLM greeting on current frame -> (direct_ru: Russian prompt/persona, no translation; sandwich: CT2 en->ru) -> Piper TTS (mic never paused; presence blocked while turn state != IDLE)
       -> async DescriptionWorker: VLM "Describe the person ... <=15 words" -> persons.look_description
       -> mark_name_asked
       -> silent >= SILENT_TIMEOUT_SECS (12 s) -> one FOLLOW_UP_TEMPLATE (previous question <=10 words)
    -> face absent >=5 s -> reset triggered + clear all RuntimeState follow-up fields

Utterance while a person is active (process_utterance):
    STT duration >=1.5 s -> WeSpeaker ResNet34 voice embedding (lazy load) -> persons.voice_embedding (once)
    -> prompt includes person context + up to 3 facts; VLM + streaming translation/TTS as above
    -> event logged with speaker_id = str(person_id)
    -> regex name extraction ("my name is ...", "I'm X", "This is X", "X here", "call me ...", "меня зовут ..."), VLM fallback if a name attempt is detected -> persons.name
    -> context trigger ("this is", "we are in", "welcome to", ...) -> gated VLM fact extraction -> facts table
```

English mode (`ASSISTANT_LANG=en`) runs the original path: English STT (base.en) -> VLM -> UI, no translation, no TTS.

**Excluded:** Reachy robot control/motors, motorized face tracking, kiosk consent UI, continuous voice verification, multi-person simultaneous tracking, automatic purge of unnamed records, wake-word detection. (Kokoro TTS remains in `app/tts.py` but is not used — no Russian voice in Kokoro v1.0.)

---

## 2. VLM Server — qwen35-4b.service (default) / qwen35-2b.service / qwen3vl-2b.service / cosmos-llama.service (revert) (port 8090)

### VLM switch: Qwen3-VL-2B + direct Russian (Dec 25 2026)

- **Evaluation (same daylight frame, full golova stack running):** Qwen3-VL-2B-Instruct Q4_K_M (1.11 GB) + mmproj-Qwen3VL-2B-Instruct-Q8_0 (0.45 GB) left **1542-2052 MB free** (Cosmos: 811-1257 MB), used 241-320 prompt tokens (Cosmos 548-584), 481 tok/s prompt / 36 tok/s decode, streaming TTFT 0.81-1.51 s (Cosmos ~2.3 s), no think tags (`chat template, thinking = 0`), natural Russian; occasional awkward phrasing. Scene descriptions matched the frame better than Cosmos in the A/B (Cosmos hallucinated a studio/camera on one frame; Qwen2B missed the person in another — both imperfect, Qwen2B overall more consistent).
- **Qwen3-VL-4B rejected:** Q4_K_M rejected by this llama.cpp build (`tensor 'blk.35.ffn_gate.weight' data is not within the file bounds`, sha256 verified) and would leave ~370 MB free; Q3_K_M + mmproj-Q8_0 fits at 788 MB idle / 652 MB after inference (800 MiB gate, no headroom), ~13.5 tok/s decode.
- **Direct Russian mode (`VLM_DIRECT_RU=1`, launcher default):** `process_utterance` uses STT `task="transcribe"` (`language="ru"`), sends the Russian transcript to the VLM with compact `HOST_PERSONA_RU` + `HOST_FEW_SHOT_RU` via `few_shot` (`VLM_FEW_SHOT=0` disables), splits the Russian VLM stream into sentences with `StreamingRuPipeline(translate_fn=identity)` and sends `token`/TTS directly (no CT2). `done` carries `ru` and `en: ""`; `transcript` has no `translated` flag. Memory is recall-gated: `_detect_recall_mode()` → `recall`, else `encounter_count>=2` → `returning`, else `fresh`; `fresh`/`returning` prompts carry only persona + minimal speaker line. Presence uses `GREETING_VARIANTS_RU` / `FOLLOW_UP_TEMPLATE_RU` / `RETURN_VISIT_HINT_RU`, passes `few_shot` and `mode="returning"`, and skips the translator; context-fact triggers also accept Russian (`мы в …`, `это галерея …`); name regex already had «меня зовут». Startup log: `[vlm] mode=direct_ru model=Qwen3VL-2B-Instruct-Q4_K_M.gguf` (sandwich: `[vlm] mode=sandwich_ru model=Cosmos-Reason2-2B-Q4_K_M.gguf`).
- **Service:** `deploy/qwen3vl-2b.service` runs `llama-server -m ~/models/Qwen3-VL-2B-GGUF/Qwen3VL-2B-Instruct-Q4_K_M.gguf --mmproj ~/models/Qwen3-VL-2B-GGUF/mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf --host 0.0.0.0 --port 8090 -ngl 999 -c 4096 -np 1 --jinja --cache-ram 0 --no-cache-prompt --no-cache-idle-slots` (default image tokens; `--image-min-tokens 1024` raises ptok to ~1173 and TTFT to ~2.9 s for grounding-heavy use). `golova-audio.service` `After=` includes both VLM units and waits for `:8090/health`.
- **Revert / switch:** `bash scripts/switch_vlm.sh cosmos` → disables the qwen units, enables/starts `cosmos-llama`, writes `/etc/systemd/system/golova-audio.service.d/vlm.conf` (`VLM_DIRECT_RU=0`, `VLM_REPEAT_PENALTY=1.05`), restarts `golova-audio`, waits for `:8092`; `bash scripts/switch_vlm.sh qwen` restores Qwen3-VL-2B (`VLM_DIRECT_RU=1`, repeat_penalty 1.05); `bash scripts/switch_vlm.sh qwen35` switches to Qwen3.5-2B (`VLM_DIRECT_RU=1`, repeat_penalty 1.0). All directions verified live; default stays Qwen3-VL-2B (see Qwen3.5 A/B below). Cosmos unit unchanged.
- **Tests:** `scripts/test_streaming.py` +`test_process_utterance_direct_ru` (asserts few_shot passed); `scripts/test_presence.py` +`test_direct_ru_presence`, `+test_direct_ru_follow_up_uses_russian_template` (asserts few_shot + minimal speaker line), RU prompt guard (<= PERSONA_MAX_TOKENS*4 = 560 chars, <= 140 tokens, no RU location words), + `test_face_width_010_enrolls` (0.09 gate; 29 tests).

### Qwen3.5-2B A/B (Dec 26 2026 — daylight 4:3 rerun ADOPTED as default)

- **Model / build:** downloaded `Qwen3.5-2B-Q4_K_M.gguf` (1,339,752,288 B) + `mmproj-Qwen3.5-2B-Q8_0.gguf` (364,664,288 B) from `Xylolabs/Qwen3.5-2B-GGUF` into `~/models/Qwen3.5-2B-GGUF/`. Qwen3.5 uses Gated DeltaNet (`qwen35`); upstream llama.cpp needs >= `b12343`, but the installed Jetson build `b2-60fb491` (turboquant fork, sm_87) already loads/runs `qwen35` (verified with Qwen3.5-9B and the 2B model) — no rebuild was needed. The unit is `deploy/qwen35-2b.service` with `--image-min-tokens 384 --reasoning off --chat-template-kwargs '{"enable_thinking":false}' --cache-ram 0 --no-cache-prompt --no-cache-idle-slots`. `--reasoning off` is required: `enable_thinking:false` alone is deprecated on this build and logged `chat template, thinking = 1`; with `--reasoning off` the log shows `chat template, thinking = 0` and all answers had content with zero reasoning runs.
- **Method:** 8 frames — saved old `~/frame.jpg` (red flag/yellow star, shirt, AC, shelf with tools) + 7 fresh live 640×360 frames (original 16-frame files were gone from disk) — × 2 Russian prompts (`Что ты видишь на кадре? …`, `Опиши человека и что он делает: одежду, предметы и фон …`) = 16 requests/model. Same `HOST_PERSONA_RU` + `HOST_FEW_SHOT_RU` messages, `temperature=0`, `max_tokens=96`, `--image-min-tokens 512` for both; `repeat_penalty` 1.05 (Qwen3-VL-2B) vs 1.0 (Qwen3.5-2B); `--reasoning off` for Qwen3.5. Text probes at temperature 0.7 (not images): `Как меня зовут?` ×3 with `Собеседник: Александр.`, `Кто такой конь?`, `Как дела?`, unclear phrase. Script/raw: `/tmp/bench_vlm_ab.py`, `~/ab_qwen3vl.json`, `~/ab_qwen35.json`, `~/ab_run.log`, frames `~/models/ab_frames_v2/`.

  | Metric (median unless noted) | Qwen3-VL-2B | Qwen3.5-2B |
  |---|---:|---:|
  | TTFT | 1.43 s | 1.63 s |
  | Total wall | 3.14 s | 2.49 s |
  | Prompt tokens | 911 | 855 |
  | Completion tokens | 51 | 27 |
  | Decode tok/s | 32.3 | 31.3 |
  | min MemAvailable during run | 3524 MB | 3660 MB |
  | max llama-server RSS | 3300 MB | 3278 MB |
  | Load time | 4 s | 6 s |
  | First-person slips in 16 frame answers / empty / reasoning runs | 0 / 0 / 0 | 0 / 0 / 0 |
  | `Как меня зовут?` probe (3 runs) | 0/3 Александр (3/3 Иван), 0 slips | 1/3 Александр, 1/3 Иван, 1 slip |
  | `Кто такой конь?` / `Как дела?` / unclear probes | 0 slips; cast partly | 3 / 0 / 2 first-person slips; cast partly |

- **Quality notes:** Qwen3-VL-2B gave richer, more accurate scene descriptions (old frame: man in a dark room, flag with a star, shelf with tools/scissors; consistent person-at-table answers on dark frames). Qwen3.5-2B was terser (17–38 completion tokens vs 28–74), answered the old frame with shirt/flag but missed shelf/tools, and on dark frames fell back to a generic `стол/телефон` answer; both models copied the few-shot `стол … кофе остыл` line on some dark frames. Name probe: Qwen3.5-2B got «Александр» more often (1/3 + 1 slip vs 0/3 Иван for Qwen3-VL) but slipped into first person more in probes; Qwen3-VL-2B had 0 first-person slips in all probes. Decode speed was ~31 tok/s for both (public Qwen3.5 48.9 tok/s was NOT reached on this build/quant). Memory headroom was ~136 MB better for Qwen3.5.
- **First run (dark/cropped 16:9 frames, superseded):** Qwen3-VL-2B was kept because dark frames favored its detailed descriptions; the camera preset later changed to 4:3 640×480, so the A/B below is the valid comparison.
- **Daylight 4:3 rerun (Dec 26 2026, adopted as default):** 8 fresh live frames at `1232p30_4x3_640x480` (640×480 daylight: man at desk in dark graphic T-shirt, red flag/yellow star, shelf, AC, fridge) × 2 Russian prompts = 16 requests/model, same persona + few-shot, temperature 0, max_tokens 96, `--image-min-tokens 512`, repeat_penalty 1.05 (Qwen3-VL) vs 1.0 (Qwen3.5); raw `~/ab4_qwen3vl.json`, `~/ab4_qwen35.json`, `~/ab4_run.log`, frames `~/models/ab_frames_4x3/`.

  | Metric (daylight 4:3 frames, median unless noted) | Qwen3-VL-2B | Qwen3.5-2B |
  |---|---:|---:|
  | TTFT | 1.46 s | 1.66 s |
  | Total wall | 3.46 s | 3.10 s |
  | Prompt tokens | 924 | 868 |
  | Completion tokens | 65 | 45 |
  | Decode tok/s | 32.2 | 31.0 |
  | min MemAvailable during run | 3379 MB | 3782 MB |
  | max llama-server RSS | 3307 MB | 3273 MB |
  | First-person slips in 16 frame answers / empty / reasoning runs | 0 / 0 / 0 | 0 / 0 / 0 |
  | `Как меня зовут?` probe (3 runs, speaker Александр) | 1/3 Александр, 2/3 Иван, 1 slip | 1/3 Александр, 2/3 Иван, 0 slips |
  | `Кто такой конь?` / `Как дела?` / unclear probes | horse wrong, unclear off-topic, 2 slips | exact cast + mood, unclear asks «на русском?» , 0 slips |

  Scene answers: Qwen3-VL-2B is more detailed (fridge, flag, laptop, keyboard, papers) but sometimes calls the man «женщину» (5/8 frames); Qwen3.5-2B is concise but accurate on every frame (sitting at desk, dark T-shirt, phone in hand, laptop, red flag, chair) and has zero first-person slips in probes. **Decision: switched live default to Qwen3.5-2B** (`switch_vlm.sh qwen35` verified; `VLM_REPEAT_PENALTY=1.0`, `thinking = 0`); rollback is `bash scripts/switch_vlm.sh qwen` (`VLM_REPEAT_PENALTY=1.05`). The name-probe «Иван» leak above was prompt shape, not model capacity: after removing «Иван» from `HOST_FEW_SHOT_RU` (now «Голова помнит: ты уже приходил. Голова осуждает, что так долго не было.») and adding `Имя собеседника — в строке «Собеседник». Не выдумывай другое.` to `HOST_PERSONA_RU`, direct probe «Как меня зовут?» ×3 with speaker Александр gave **3/3 Александр, 0 Иван**. `--image-min-tokens 384` A/B on the same 8 frames: TTFT 1.33 s (vs 1.66 at 512), total 2.54 s (vs 3.10), prompt 734 tok, completion 37, decode 31.0, min avail 3801 MB, max RSS 3274 MB; scene accuracy stayed accurate — `deploy/qwen35-2b.service` now uses 384. Face gate at 640×480: live face ratio 0.095–0.101; self-cosine across consecutive live frames was **0.83–0.90** (well above 0.42), so `MATCH_MIN_FACE_WIDTH_RATIO` was lowered from 0.15 to **0.09** (greeting gate 0.08 unchanged); after restart live presence matched existing person **#24 met=3 with no new row**. Existing old face rows from prior sessions may not match the current angle; merge if desired.


- **Decision / revert (historical A/B):** Qwen3.5-2B was the default from Dec 26 2026 until Dec 29 2026; it remains available via `scripts/switch_vlm.sh qwen35` (`VLM_REPEAT_PENALTY=1.0`). Current live default is Qwen3.5-4B (section below).

### Qwen3.5-4B Q4_K_M live default (Dec 29 2026)

- **Model / source:** from `unsloth/Qwen3.5-4B-GGUF` into `~/models/Qwen3.5-4B-GGUF/`: `Qwen3.5-4B-Q4_K_M.gguf` (2,740,937,888 B, sha256 prefix `00fe7986ff5f6b463e62`) + `mmproj-Qwen3.5-4B-Q8_0.gguf` (366,894,560 B from `ggml-org/Qwen3.5-4B-GGUF`; equivalent `Qwen3.5-4B.mmproj-q8_0.gguf` in `prithivMLmods/Qwen3.5-4B-MTP-GGUF`). Replaces `mmproj-F16.gguf` (672,423,616 B), freeing ~310 MB; keeps the F16 file on disk for rollback.
- **Unit `deploy/qwen35-4b.service`:** `llama-server -m .../Qwen3.5-4B-Q4_K_M.gguf --mmproj .../mmproj-Qwen3.5-4B-Q8_0.gguf --host 0.0.0.0 --port 8090 -t 4 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -c 4096 -np 1 --jinja --image-min-tokens 384 --reasoning off --chat-template-kwargs '{"enable_thinking":false}' --cache-ram 0 --no-cache-prompt --no-cache-idle-slots`. `-ngl 99` offloads all 32 repeating layers + output layer 33 to GPU; `-fa on` enables Flash Attention; `-ctk q8_0 -ctv q8_0` quantizes KV cache; `-t 4` leaves 2 of 6 Orin cores free. Log confirms `n_threads = 4`, mmproj worst-case 598 MiB (was 889 MiB), `chat template, thinking = 0`, empty `reasoning_content`. llama.cpp warns Qwen-VL grounding wants `--image-min-tokens 1024` (kept 384).
- **Profiles/switch:** new profile `qwen35-4b` in `app/control.py`, `app/runtime_settings.py` (aliases `qwen35-4b`, `qwen3.5-4b`, `qwen3.5-4b-q4`), `deploy/golova-control` and `scripts/switch_vlm.sh` (`qwen35-4b|qwen3.5-4b|qwen3.5-4b-q4`). `GET /api/vlm/profiles` now lists qwen/qwen35/qwen35-4b/cosmos. Old `qwen35` (2B), `qwen` (Qwen3-VL-2B) and `cosmos` remain selectable for rollback.
- **Live state:** `qwen35-4b.service` active, VLM/chat HTTP 200, runtime `vlm_profile=qwen35-4b`, Golova log `[vlm] mode=direct_ru model=Qwen3.5-4B-Q4_K_M.gguf`; llama-server RSS ~3.99 GB, MemAvailable ~785 MB after restart / ~575 MB after text+image tests (was ~217–433 MB), no OOM.
- **Measured speed (all layers GPU, single slot):** decode **15.2–15.3 tok/s** (unchanged); text 43 completion tokens in 3.14 s total; 640×480 4:3 frame (446 prompt / 21 completion tokens) **3.31–3.40 s** total, prompt eval **230.5 tok/s** (was 222.7); ~4× faster than `-ngl 4` (3.7–3.9 tok/s). KV cache is small: 8/32 layers use full softmax attention, 24 use Gated DeltaNet linear attention (~4× less KV cache). Official 21.6 tok/s uses MTP + NVFP4/Q4 optimized runtime; this unsloth GGUF has no MTP/nextn tensors and Orin SM87 lacks NVFP4. MTP GGUFs exist (`prithivMLmods/Qwen3.5-4B-MTP-GGUF` Q4_K_M 2.78 GB + mmproj-q8_0; `--spec-type draft-mtp --spec-draft-n-max 6`) but unsloth notes `--mmproj` is not yet supported with MTP; vision+MTP untested.

### LFM3-VL-2B Q4_K_M + mmproj Q8_0 (Dec 30 2026)

- **Model / source:** `LiquidAI/LFM3-VL-2B-GGUF` -> `~/models/LFM3-VL-2B-GGUF/`: `LFM3-VL-2B-Q4_K_M.gguf` (1,099,627,808 B, sha256 starts `56dac2e192ff0d9ab850`) + `mmproj-LFM3-VL-2B-Q8_0.gguf` (203,031,872 B, sha256 starts `c5c5b58d544a18da9191`).
- **Runtime / build:** old turboquant b2-60fb491 fails with `unknown model architecture: 'lfm3'` and mmproj CLIP load error; installed upstream prebuilt llama.cpp **b13805** (commit 7bbd21307, ubuntu-cuda-13.5-arm64 + bundled cudart/cublas) in `/opt/jetson-gemma4-assistant/bin-lfm3/`. Unit `deploy/lfm3-vl-2b.service` uses that binary with `-m .../LFM3-VL-2B-Q4_K_M.gguf --mmproj .../mmproj-LFM3-VL-2B-Q8_0.gguf --host 0.0.0.0 --port 8090 -t 4 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -c 8192 -np 1 --jinja --no-reasoning-preserve --reasoning off --chat-template-kwargs '{"enable_thinking":false}' (prompt cache enabled)`. Qwen units stay on bin-turboquant.
- **Architecture / memory:** 24-layer LFM3 backbone = 13 gated short convolutions + 5 sliding-window attention + 6 global attention; per model card 128K context needs ~1.6 GB KV at 16-bit; Golova runs 8192 ctx + q8_0 KV (tiny). Measured llama-server RSS ~2.63 GB, MemAvailable ~2.17–2.37 GB (Qwen3.5-4B: RSS ~3.99 GB / ~300–785 MB).
- **Profile / live:** profile `lfm3` (aliases lfm3/lfm3-vl/lfm3-vl-2b/lfm3-vl-2b-q4) in control/runtime/helper/`switch_vlm.sh`; switch sets `VLM_DIRECT_RU=1`, `VLM_REPEAT_PENALTY=1.1` (model card: temperature 0.1, top_k 50, top_p 1.0, min_p 0, repeat_penalty 1.1). Live switch verified: `lfm3-vl-2b` active, VLM/chat 200, runtime `vlm_profile=lfm3`, profile API lists lfm3 active; reasoning empty (no `<think>`).
- **Speed / quality:** text 45 tokens in 1.20 s (decode ~44 tok/s); 640×480 frame (359 prompt tokens) 17 tokens in ~1.05–1.20 s (prompt eval ~554–780 tok/s). Caveat: Russian scene answer called the man «женщина» at temp 0 and recommended sampling; text answer confused Jetson Orin Nano with Intel. Model card warns not recommended for multi-turn/complex reasoning. Rollback: `bash scripts/switch_vlm.sh qwen35-4b` (or qwen35/qwen/cosmos).

### tinyasr Russian STT backend (Dec 30 2026)

- Integrated `https://github.com/dkaraush/tinyasr` (Rust INT4 Zipformer, Apache-2.0) as default STT for direct Russian. Built `libtinyasr.so` from source (Rust 1.97.1 via rustup; Cargo.toml crate-type rlib/staticlib/cdylib; `cargo build --release --features c-api`, ~36 s) and installed library + headers in `/opt/tinyasr/`. Models downloaded from repo `models/` into `~/models/tinyasr/`: `en-ru-uk.tzf` (37 MB unpacked; languages en/ru/uk), `silero_vad.onnx` (2.2 MB), `tinypar.tpar` (791 KB punctuation/paragraphs).
- New `app/tinyasr.py`: ctypes wrapper for C API v10 (`tinyasr_load_file`, `tinyasr_set_threads`, `tinyasr_set_para_file`, `tinyasr_file_new/push/finish/next/free`); input mono float32 16 kHz [-1,1], whole-utterance `tinyasr_file_*` pass, returns `{text, language, duration, elapsed}`. `app/stt.py` adds `STT_BACKEND` (auto = tinyasr for `ru*`, faster-whisper otherwise; explicit `tinyasr` / `faster-whisper`) with warning + faster-whisper fallback if tinyasr library/model/language fails; `task="translate"` is rejected on tinyasr (Cosmos sandwich uses Whisper via launcher default). `STT.get_info()` reports backend tinyasr, model en-ru-uk.tzf, device cpu, compute_type int4; `run_web_vision_chat_audio.py` info label/config now show `tinyasr en-ru-uk.tzf / cpu / int4` and add `stt_backend`.
- Launcher `scripts/start_minimal_audio.sh` defaults for `ASSISTANT_LANG=ru` + `VLM_DIRECT_RU=1`: `STT_BACKEND=tinyasr`, `TINYASR_LIB=/opt/tinyasr/libtinyasr.so`, `TINYASR_MODEL_DIR=$HOME/models/tinyasr`, `TINYASR_MODEL_FILE=en-ru-uk.tzf`, `TINYASR_VAD_FILE=silero_vad.onnx`, `TINYASR_PARA_FILE=tinypar.tpar`, `TINYASR_BEAM=4`, `TINYASR_THREADS=4`. English and `VLM_DIRECT_RU=0` default to `STT_BACKEND=faster-whisper`. Rollback Russian STT to Whisper: `STT_BACKEND=faster-whisper` (e.g. in the golova-audio systemd drop-in); `TINYASR_BEAM=1` = faster greedy pass, 4 = higher-accuracy second pass.
- Tests: new `scripts/test_tinyasr.py` 3/3 (backend resolution/env; missing-library TinyASRUnavailable; live boot WAV `assets/boot_golova.wav` -> «Голова включается.» in ~0.10 s plus STT-wrapper numeric array/translate-error checks); `scripts/test_stt_config.py` still passes.
- Live verification (Dec 30 2026): restarted golova-audio; log `[stt] tinyasr v10 loaded: model=en-ru-uk.tzf vad=silero_vad.onnx langs=en,ru,uk beam=4 threads=4`, warmup 0.0 s, Config `stt=tinyasr/en-ru-uk.tzf/cpu/int4`; no `stt_cuda_worker` process; MemAvailable ~2.77 GB (CUDA Whisper worker's ~1.5 GB freed). Live Russian mic turns: «Расскажи что-нибудь о черепахах.» stt_time **0.11 s**; «Хорошо, ты очень качественно распознаёшь речь.» **0.15 s**; «Три корабля лавировали, лавировали, да не вылавировали.» **0.15 s** (Whisper was ~1.5 s). User confirmed live: working fine and much better than Whisper. Very short/noisy overlapping segment still yielded empty/one mishear as before; overall STT time ~0.06–0.16 s.

### Conversation history + tools — prompt pack schema v2 (Dec 30 2026)

**Architecture:** `Mic -> VAD -> tinyasr -> user message (transcript + current frame image_url) -> [stable system_prompt + tool schemas] + ConversationHistory -> LFM3-VL-2B (llama.cpp b13805) -> bounded tool loop -> StreamingRuPipeline -> WS tokens + Piper TTS`. The system prompt + tool schemas are byte-stable across turns so llama.cpp reuses the prompt/KV prefix; LFM3 runs `-c 8192` with prompt cache enabled (no `--cache-ram 0 --no-cache-prompt --no-cache-idle-slots`); only history and dynamic tool results follow the prefix.

- **Tools (`app/tools.py`, allowlist):** `get_time` (HH:MM), `get_date` (YYYY-MM-DD, weekday), `get_system_stats` (`/proc/meminfo` MemAvailable MB, max thermal-zone temperature, `/proc/uptime`), `recall_memory` (search SQLite facts/people/events/day summaries). `TOOLS` holds OpenAI-style schemas; `execute_tool(name, arguments, memory=...)` is a strict whitelist dispatcher that returns verbatim error text on unknown tools/bad arguments. `infer_forced_tool()` maps obvious Russian/English intents (time/date/free memory/recall) to the allow-listed tool; the main chat executes that obvious tool before the model call so LFM3-VL (which under-calls tools when an image is attached) answers from the real result, while spontaneous model tool_calls still go through the loop. `parse_lfm3_tool_call()` implements the XML fallback `<tool_call><function=name><parameter=k>v</parameter></function></tool_call>`.
- **Conversation (`app/conversation.py`):** `ConversationHistory` stores user/assistant/tool messages (without the system prompt), trims oldest complete turns by `CONVERSATION_MAX_TURNS` (6) / `CONVERSATION_MAX_TOKENS` (1500; image ~300 tokens), and retains only the latest image in history. Normal voice turns attach the current frame to the user message; short follow-ups (`А подробнее?` etc.) use the last image in history without attaching a new frame, and obvious tool questions omit the frame so answers stay concise.
- **Tool loop (`app/tools.py::run_tool_loop` + `app/llm.py::generate_stream_messages`):** streams OpenAI `tool_calls` deltas (LFM3 b13805 returns parsed tool_calls and accepts `role: tool`; legacy `generate_stream(prompt, ...)` remains for presence/summaries/v1 packs). Cap `TOOL_LOOP_MAX=3`; tool results are appended as `role: tool` messages; preamble text before a tool call is discarded (not spoken/kept); repeated identical call → nudge and forced final answer without tools; final answer streams to `StreamingRuPipeline`/WS/TTS; history commits only after a completed turn. Tests cover OpenAI calls, XML fallback, loop cap and repeated-call nudge.
- **Prompt pack v2 (`prompts/golova.json`):** `{schema_version:2,name,language,description,system_prompt,tools:[names],few_shot:[],memory_summary:{system,user_template},name_extraction,facts_extraction}`. The system prompt is a short neutral English tool-oriented instruction (reply in Russian, never invent facts/numbers, always call the listed tools; 433 chars / 108 tokens) that explicitly lists all 4 tool names; no persona, speaker, memory labels or mandatory few-shot. Old third-person Голова character pack kept as `prompts/golova_character.json` (schema v1, 8 few-shot messages); `golova_plain.json` / `golova_en.json` remain v1. `app/prompts.py` validates v2 (unknown/duplicate tool, tool not listed in system_prompt, missing keys, invalid regex → warning + built-in minimal v2 pack) and still loads v1. Pack switcher lists/switches both versions.
- **Memory:** `SummaryWorker` and SQLite DB are unchanged; `memory.build_prompt()` remains for legacy v1/presence prompt helpers, but the v2 chat flow stops injecting today/yesterday summaries, facts and person blobs into every prompt — memory is fetched on demand via `recall_memory`. Event logging, face/voice enrollment, name learning and fact extraction hooks still run after each turn.
- **Env:** `TOOLS_ENABLED=1` (0 disables tools), `TOOL_LOOP_MAX=3`, `CONVERSATION_MAX_TURNS=6`, `CONVERSATION_MAX_TOKENS=1500`, `VLM_TEMPERATURE`, `VLM_TOP_K`, `VLM_TOP_P`, `VLM_MIN_P`, `VLM_REPEAT_PENALTY`. `scripts/switch_vlm.sh` writes sampling drop-ins per profile: `lfm3` 0.1 / 50 / 1.0 / 0.0 / repeat 1.1 (model-card sampling), other profiles 0.7 / top_k off / 1.0 / 0.0. LFM3 unit now uses `-t 4 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -c 8192 -np 1 --jinja --no-reasoning-preserve --reasoning off --chat-template-kwargs '{"enable_thinking":false}'`.
- **Tests:** new `test_tools.py` 5/5 (schemas, time/date/system stats, recall_memory DB search, errors/XML parser, forced-tool hints), `test_conversation.py` 7/7 (add/trim turns/token budget/image retention/tool messages), `test_tool_loop.py` 4/4 (OpenAI tool_calls → result → final, XML fallback, loop cap, repeated-call nudge); `test_prompts.py` rewritten for v2 validation + v1 backward compat; existing suites updated and passing.
- **Live verification (Dec 30 2026):** service restart logs `[prompts] loaded pack=golova schema=v2 ... system_tokens=108 tools=4` and `[conv] ready max_turns=6 max_tokens=1500 prompt_schema=v2 tools=['get_time','get_date','get_system_stats','recall_memory']`. Real LFM3 + camera frame turns: «Что ты видишь?» answered from the image; «Который сейчас час?» → `[tools] get_time({}) -> '02:14'` → «Сейчас 2:14 утра.»; «Сколько свободной памяти?» → `get_system_stats` returned `memory_free_mb=2490; cpu_temp_c=60.2; uptime=12h12m` → «Свободная память составляет 2490 МБ.»; «А подробнее?» → «Память свободна, температура процессора 60.2°C ... 12 часов 12 минут» from history; «Что ты видишь сейчас?» answered from the frame; recall test returned fact «Пользователя зовут Александр...» → «Александр...». History after 5 turns: ~404 tokens (budget 1500), only latest image retained.

### Model files
- `/home/enochroot/models/Cosmos-Reason2-2B-GGUF/Cosmos-Reason2-2B-Q4_K_M.gguf`
- `/home/enochroot/models/Cosmos-Reason2-2B-GGUF/mmproj-Cosmos-Reason2-2B-F16.gguf`

### llama-server launch command (working)
```
/opt/jetson-gemma4-assistant/bin-turboquant/llama-server \
  -m /home/enochroot/models/Cosmos-Reason2-2B-GGUF/Cosmos-Reason2-2B-Q4_K_M.gguf \
  --mmproj /home/enochroot/models/Cosmos-Reason2-2B-GGUF/mmproj-Cosmos-Reason2-2B-F16.gguf \
  --host 0.0.0.0 --port 8090 \
  -ngl 999 -c 4096 -np 1 \
  --jinja \
  --image-min-tokens 512 \
  --cache-ram 0 --no-cache-prompt --no-cache-idle-slots
```

### CRITICAL: Do NOT use `-ctk turbo3 -ctv turbo3`

These turboquant-specific flags **broke generation**, causing repetition loops and garbage output ("I am a I am a...", "2 2 2 2..."). Serving **without** them produces coherent responses.

### systemd unit — `/etc/systemd/system/cosmos-llama.service`

The `ExecStart` line must **not** contain `-ctk turbo3 -ctv turbo3` and **should** contain `--image-min-tokens 512` (validated Dec 24 2026; 1024 before that). Env `LD_LIBRARY_PATH=/opt/jetson-gemma4-assistant/bin-turboquant:/usr/local/cuda-13.2/targets/sbsa-linux/lib`.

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

**Context window:** 4096 tokens (`-c 4096`; reduced from 8192 on Dec 24 2026 to leave headroom for CUDA Whisper). KV cache disabled (`--cache-ram 0`).

The running server must be the systemd-managed process. An older manually started `llama-server` holding port 8090 makes the unit restart-loop with `couldn't bind HTTP server socket` — stop the unit, kill the old PID, then start the unit and verify `curl :8090/props` shows `n_ctx 4096`.

### VLM performance tuning — `-ngl` sweep (Dec 24 2026)

Question: on Orin's unified memory, does partial CPU offload beat full GPU offload? Tested with a real camera frame (640x480 JPEG captured via WS), `--mmproj`, `--image-min-tokens 1024` (the setting at the time; now 512), `-c 4096 -np 1 --jinja --tools all --cache-ram 0 --no-cache-prompt --no-cache-idle-slots`, fixed 3 prompts × 2 runs, `max_tokens=96`, `temperature=0`, fresh model load per config, with the chat service and systemd Cosmos stopped during the sweep.

| `-ngl` | Layers on GPU | TTFT median | Total median | Decode tok/s | RSS | Load |
|---|---|---|---|---|---|---|
| **999** | **all 28** | **2.51 s** | **2.98 s** | **36.6** | 3.68 GB | 5.2 s (cold) |
| 24 | 24/28 | 3.18 s | 4.11 s | 25.8 | 3.66 GB | 3.71 s |
| 20 | 20/28 | 3.63 s | 4.45 s | 22.2 | 3.68 GB | 3.71 s |
| 16 | 16/28 | 4.06 s | 5.49 s | 21.9 | 3.66 GB | 3.71 s |
| 12 | 12/28 | 4.55 s | 6.24 s | 19.4 | 3.66 GB | 3.74 s |
| 0 | none | 5.63 s | 7.26 s | 15.4 | 3.63 GB | 3.75 s |

**Conclusion:** keep `-ngl 999` (full offload). Partial offload monotonically worsens both TTFT and decode tok/s on this qwen3vl 2B Q4_K_M workload; unified-memory bandwidth contention dominates. Load time for the first config (~5.2 s) includes a cold page cache; later loads were ~3.7 s.

**llama.cpp build / MMVQ `small_k`:** the installed binary is `llama-server` b2-60fb491 (built 2026-08-01 14:43 from `~/Developer/llama-cpp-turboquant` @ `60fb491`, `CMAKE_CUDA_ARCHITECTURES=87`, 183 `sm_87` kernel entries in `libggml-cuda.so`). Its source already contains the MMVQ `small_k` optimization in `ggml/src/ggml-cuda/mmvq.cu` (merged in `8a891f4`), so no rebuild/upgrade was needed. Upgrading upstream would require rebasing this turboquant fork's KV-cache changes for no MMVQ gain. Measured decode baseline with image: **~36.6 tok/s**.

### Image token tuning — `--image-min-tokens` sweep (Dec 24 2026)

**Method:** 8 real camera frames captured from the live WS stream (640×480 JPEG q70; scene: shirtless man eating from a green bowl with chopsticks, red flag with yellow star, air conditioner, shelving unit with scissors/items), 2 fixed prompts × 8 frames = **16 requests per config**, `temperature=0`, `max_tokens=96`, fresh llama-server load per config with the unit's other flags (`-ngl 999 -c 4096 -np 1 --jinja --tools all --cache-ram 0 --no-cache-prompt --no-cache-idle-slots`), chat service and systemd Cosmos stopped during the sweep, restored afterwards.

| `--image-min-tokens` | Prompt tokens median | Prompt ms median | TTFT median | Total median | Decode tok/s | RSS | Load | vs 1024 baseline |
|---|---|---|---|---|---|---|---|---|
| 1024 (baseline) | 1085 | 2363.5 | **2.459 s** | **4.288 s** | 35.68 | 3698 MB | 5.74 s (cold) | — |
| 768 | 817 (−24.7%) | 1661.7 | **1.746 s** | **3.494 s** | 36.23 | 3658 MB | 3.71 s | TTFT −0.713 s (−29%), total −0.794 s (−19%) |
| **512 (chosen)** | **589 (−45.7%)** | **1179.8** | **1.252 s** | **2.893 s** | 36.90 | 3591 MB | 3.70 s | TTFT **−1.207 s (−49%)**, total **−1.395 s (−33%)** |

**Quality check (all 16 answers per config compared vs 1024 baseline):**

| Metric | 1024 | 768 | 512 |
|---|---|---|---|
| "shirtless" mentioned | 16/16 | 16/16 | 16/16 |
| red flag with yellow star | 12/16 | 11/16 | 10/16 |
| air conditioner | 13/16 | 11/16 | 11/16 |
| shelving unit/shelf | 14/16 | 14/16 | 16/16 |
| scissors mentioned | 2/16 | 4/16 | 2/16 |
| self-contradictory clothing ("wearing a dark shirt/top" while shirtless) | 0 | **2** | **0** |
| "Vietnamese flag" naming (red flag w/ yellow star) | 0 | 1 | 2 |
| average answer words | 54.4 | 54.0 | 50.5 |
| word-level LCS ratio vs 1024 | — | 0.573 | 0.528 |
| word Jaccard vs 1024 | — | 0.531 | 0.474 |

No systematic regression at 512: all main objects are still recognized, answers remain detailed (34–76 words), and the two 768 answers that contradicted "shirtless" disappear. Minor variance at 512: two answers call the flag "Vietnamese" (visually a red flag with a yellow star), and one frame's posture/background object alternates between sitting/chair and standing/bed. 512 was chosen for the largest latency drop with comparable quality; revert by changing `--image-min-tokens` back to 1024 in the unit.

**Applied live:** `/etc/systemd/system/cosmos-llama.service` and repo `deploy/cosmos-llama.service` now use `--image-min-tokens 512`; `systemctl daemon-reload && restart` → active, `:8090/health` 200. Direct post-restart check on `frame_00.jpg`: HTTP 200, `prompt_tokens=585` (512 image + ~73 text), 58 completion tokens, wall 3.16 s non-stream (cold image-encoder warm-up). Chat `:8092` 200, **~2.03 GiB available** (2026 MiB, up from ~1.8 GiB), Swap 0B, OOM 0. Raw results: `~/imgtok_results/imgtok_1024.json`, `imgtok_768.json`, `imgtok_512.json`, log `~/imgtok_sweep.log`.

---

## 3. Minimal Web Vision Chat — `run_web_vision_chat_minimal.py` (port 8091)

- Live camera feed from IMX219 CSI (640×360 widescreen, JPEG q70) at 10 unique frames/s as `frame` WS messages (10 fps broadcast)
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
- Mic capture via `MicRecorder` on the I2S2 INMP441: `MIC_SOURCE=i2s_aec_source` with the launcher-loaded WebRTC `module-echo-cancel` (default `AEC_ENABLED=1`); `AEC_ENABLED=0` reverts to the raw `alsa_input.platform-sound.analog-stereo` source. The launcher always unloads stale AEC modules and loads a fresh one, fixes the PipeWire quantum (480 = 10 ms) and routes TTS/filler to `echo-cancel-sink`.
- Silero VAD (`vad_loop`) runs on its own thread and segments utterances; **the mic is never paused during STT/VLM/TTS** — speech during THINKING/SPEAKING triggers barge-in; dedicated processing loop handles completed segments
- faster-whisper STT: `STT_DEVICE=cuda` default (`float16` in resident worker subprocess) or `STT_DEVICE=cpu` (`int8`), `beam_size=1`, `language=ru`, `task="transcribe"` in direct-Russian default (`VLM_DIRECT_RU=1`; `task="translate"` in the Cosmos + CT2 sandwich revert), `no_speech_threshold=0.6` (`STT_NO_SPEECH_THRESHOLD`; raised from 0.1 because 0.1 dropped quiet valid short speech as no-speech)
- Filler filter: any question kept; otherwise >=2 meaningful words in ru mode (>=3 in en mode), both Russian/English filler lists
- Per utterance: capture latest camera frame -> default Qwen3-VL-2B answers directly in Russian (`VLM_DIRECT_RU=1`, no CT2; revert Cosmos + CT2 with `scripts/switch_vlm.sh cosmos`); VLM chat completions send `repeat_penalty=1.05` (`VLM_REPEAT_PENALTY`; 0 disables) to stop Qwen3-VL-2B sentence repetition loops without penalising repeated names; direct-RU / presence calls also pass `few_shot=HOST_FEW_SHOT_RU` (`VLM_FEW_SHOT=0` disables); answer consumed as a stream
- Russian mode (streaming, always on in ru mode): complete English sentences are detected on the VLM stream and translated immediately in order by a background translator worker; each translated sentence is broadcast as a `token` and queued to a sequential TTS worker while the VLM keeps generating. Any trailing fragment is translated at stream end.
  - `{"type":"transcript","text":"<EN translated>","translated":true,"stt_time":..,"duration":..}`
  - one `{"type":"token","text":"<RU sentence>"}` per complete translated sentence (subsequent chunks carry a leading space; UI concatenates them)
  - `{"type":"done","ttft":..,"vlm_time":..,"tokens":..,"stt_time":..,"translate_time":..,"first_ru_time":..,"en":"<EN answer>","ru":"<RU answer>"}`; barge-in adds `"interrupted": true` with partial `en`/`ru` (tokens already sent stay in the UI; no new tokens follow)
- TTS (when `ENABLE_TTS=1`): the streaming TTS worker calls `PiperTTS.speak(sentence)` per translated sentence; Piper synthesizes it in the worker, writes a temp WAV (22.05 kHz) and plays via `paplay --device=TTS_SINK`, starting while the VLM is still generating. `wait_tts()` drains playback; `PiperTTS.stop_playback()` kills the active `paplay` on barge-in.
- Errors never crash the loop: translation failure -> English passthrough (merged into the stream); VLM failure -> `done` with `error`; Piper worker crash -> respawned on next sentence, text-only continues if it cannot; pipeline threads are always shut down in a `finally` block

### Camera (IMX219 CSI / GStreamer, Dec 24 2026)

The audio chat now captures from the CSI **IMX219** by default (`app/camera.py`, `CAMERA_SOURCE=auto` tries CSI then USB/V4L2):
- **Boot/overlay:** IMX219 is wired to **physical CAM1** and uses the `IMX219-C` overlay (`/boot/tegra234-p3767-camera-p3768-imx219-C.dtbo`) in `/boot/extlinux/extlinux.conf` (`DEFAULT JetsonIO`, `FDT /boot/dtb/kernel_tegra234-p3768-0000+p3767-0005-nv-super.dtb`, `OVERLAYS /boot/tegra234-hdr40-i2s2-4pin.dtbo,/boot/tegra234-p3767-camera-p3768-imx219-C.dtbo`; the 40-pin I2S2 overlay is prepared for mic/DAC, see I2S subsection). CAM0/IMX219-A probed at `9-0010` but failed with `-121` (no I2C ACK; bus 9/10 empty) — hardware/cable/adapter issue, not DTB. Boot chain: stock L4TLauncher ExtLinuxBoot arg-buffer bug is fixed in a patched copy `/boot/efi/EFI/BOOT/L4TLauncher_fixed.efi` (entry `Boot0009* L4TLauncherFixed`, `BootOrder: 0009,000A,...`; Ubuntu/GRUB `000A` fallback). Patch details/reapply after UEFI updates are in `docs/jetson-rebuild-notes.md` §3.1b. GRUB `devicetree` is unsupported on Orin UEFI 39.2.1 (invalid FDT header magic, EFI stub generates empty DTB) and `A_kernel-dtb`/`B_kernel-dtb` writes had no effect under GRUB (restored from backups); L4TLauncher is the supported path.
- **Pipeline:** `nvarguscamerasrc sensor-id=0 ! video/x-raw(memory:NVMM), width=1920, height=1080, framerate=30/1 ! nvvidconv ! video/x-raw, format=BGRx, width=640, height=360 ! appsink drop=true max-buffers=1`. Argus exposes the single sensor as `sensor-id=0` even on physical CAM1. `nvvidconv` scales on VIC to 640×360 BGRx (no CPU `videoconvert`); Python copies/slices BGR once per capture with `np.ascontiguousarray(frame[:, :, :3])`. Mode 2 is 1920×1080@30; mode 4 is 1280×720@60. BGRx channel order verified on a live WS frame: red flag/yellow star are red/yellow (no swap). VLM TTFT parity with `--image-min-tokens 512` (same live frame prompt): 640×360 = 1.18–1.21 s / 552 prompt tokens vs 640×480 = 1.21 s / 565 prompt tokens; both answered "Red" for the flag. Presence detected faces on live 640×360 frames (width ratio 0.13–0.14, greeting-only gate) and the greeting VLM described the red Vietnam flag/yellow star correctly.
- **IMX219 color cast fix (Dec 26 2026):** the 4:3 feed had a strong pink/magenta cast and a right-side magenta haze toward the window. Installed NVIDIA/Seeed `camera_overrides.isp` (89,584 B) at `/var/nvidia/nvcam/settings/camera_overrides.isp` (root:root 664; no prior override existed), restarted `nvargus-daemon` + `golova-audio`. Live stats before → after: frame mean BGR 109.7/105.6/124.8 → 98.7/102.2/104.3; R−G left/center/right 19.1/9.2/29.0 → −6.5/7.3/5.2. Script: `bash scripts/install_camera_overrides.sh --restart` (backs up any existing override; URL `https://files.seeedstudio.com/Driver/Camera_overrides.tar.gz`, Waveshare mirror `https://files.waveshare.com/wiki/common/Camera_overrides.tar.gz`). Revert by deleting the override (or restoring a `.bak`) and restarting nvargus-daemon. Residual slight gradient toward a bright window can remain if the module is NoIR (no IR-cut filter); test with a TV remote IR LED — a visible blob means IR is reaching the sensor and a hardware IR-cut filter/replacement is the real fix.
- **I2S crackle fix (Dec 26 2026):** periodic crackles independent of output volume were a PipeWire/ALSA clock mismatch, not DTS/pinmux: ALSA opened the APE I2S sink at `api.alsa.period-size=512` while `module-echo-cancel`/`clock.force-quantum=480` ran a 480-sample graph, so `journalctl --user -u pipewire` logged `spa.alsa: front:1p: follower avail:194 delay:194 target:480 thr:480, resync` about every 2 s (2 resyncs per 5 s; 0 at 512/1024/960, non-zero at 480/240/0). Fix: WirePlumber drop-in `deploy/wireplumber/51-golova-i2s.lua` → `~/.config/wireplumber/main.lua.d/51-golova-i2s.lua` pins `api.alsa.period-size=480` and `api.alsa.period-num=8` for `alsa_output/alsa_input.platform-sound.analog-stereo`; `scripts/setup_i2s_audio.sh` installs it automatically and restarts WirePlumber when changed or when the sink period is not 480 (restart only at service start, before the fresh AEC module is loaded). After restart: `pactl list sinks` shows `api.alsa.period-size = "480"`, `resync` count in 15 s = 0, and live TTS playback was clean to the user. Keep `AEC_QUANTUM=480` and ALSA period-size 480 aligned; if the drop-in is removed, cracks return (raising quantum to 512 avoids ALSA resync but breaks echo-cancel audio quality).
- **Face gate decision at 640×480 4:3:** live face ratio at normal desk distance is 0.095–0.101; `MIN_FACE_WIDTH_RATIO=0.08` (greet) and `MATCH_MIN_FACE_WIDTH_RATIO=0.09` (match/enroll) effectively mean greet ≥8%, enroll ≥9%; the former 0.08–0.15 gap was a 640×360-era calibration. Accepted as-is because self-cosine at 0.10 was 0.83–0.90 and live presence matched person #24 met=3 without a new row. If a real distant-greet gap is wanted later, lower `MIN_FACE_WIDTH_RATIO` to 0.06 rather than raising the enroll gate. Stale unnamed face rows from earlier sessions (#20–#25) can be cleaned with `--clear-face ID` or `--purge --unnamed --yes` (not run automatically).
- **Output/aspect (historical 16:9):** full 16:9 lens view, captured at 1920×1080@30 and scaled to **640×360** (no crop/stretch; `fit_frame` center-crops only if input aspect differs). `get_frame()` returns BGR NumPy `(360,640,3)`; `capture_fps=10` (was 3); JPEG q70 encode 2.77 ms/frame (640×360, ~2.8% of a core at 10 fps); presence/face thresholds remain ratio-based (face detection worked on 640×360, width ratio 0.13 logged). Historical note: an early 4:3 1640×1232 → 640×480 experiment was rejected then because it cropped the wide view; on Dec 26 2026 the user requested it back as the **recommended default** full-FOV preset, and the Web UI camera preset control now switches between 4:3 640×480 and 16:9 640×360 modes live (camera open log: `[camera] preset=1232p30_4x3_640x480 capture=1640x1232@30 -> 640x480`).
- **Python/OpenCV:** `apt install python3-opencv v4l-utils`; system OpenCV 4.6 reports `GStreamer: YES (1.24.1)`. Ubuntu cv2 was built for NumPy 1.x, so pip cv2 5.1.0 was moved to `~/.local/lib/python3.12/site-packages/cv2.pip-5.1.0.bak` and user-site NumPy 2.5.5 to `numpy.pip-2.5.5.bak`; system NumPy 1.26.4 is active. Other user-site packages still import and all unit tests pass.
- **Mic fallback:** with the USB webcam gone there is no USB Audio card; `run_web_vision_chat_audio.py::resolve_mic_input()` uses `MIC_HINT` env or `USB Audio`, then falls back to the APE/PipeWire capture source (`Mic input: hw:1,0 (platform-sound)`, `PA source: platform-sound`). With the I2S2 route applied this source now captures the INMP441 left channel (see I2S mic / DAC below).
- **Verified:** `ls /dev/video0` + `v4l2-ctl --list-devices` show `vi-output, imx219 9-0010`; `v4l2-ctl --set-fmt-video=width=1280,height=720,pixelformat=RG10 --stream-mmap --stream-count=30 -d /dev/video0` streams ~21.19 fps; isolated CPU benchmark: 1280×720@60 + CPU `videoconvert` = 56.9% main + 40.7% nvargus vs 1920×1080@30 → 640×360 BGRx = 17.3% main + 18.7% nvargus (~2.7× less combined); live service log `[camera] opened CSI GStreamer sensor-id=0 capture=1920x1080@30 output=640x360`; live CPU delta ~33% main + ~19% nvargus; WS 26 frame messages / 26 unique in 2.55 s (~10 fps distinct); browser UI shows 640×360 live frames with zero current console errors; `scripts/test_camera.py` **5/5** (pipeline string, CSI BGRx capture+slice, aspect fit, forced USB, auto fallback). The first live preview was saved to `/tmp/imx219_preview2.jpg` after AE/AWB settle; user approved orientation/colors (lens focus to be adjusted manually).

### I2S mic / DAC (40-pin header, prepared Dec 24 2026)

- **Pinmux:** custom overlay `/boot/tegra234-hdr40-i2s2-4pin.dtbo` (source `scripts/i2s2_4pin.dts`) sets header pins 12 (`soc_gpio41_ph7`, BCLK), 35 (`soc_gpio44_pi2`, LRCLK), 40 (`soc_gpio42_pi0`, DIN) and **38** (`soc_gpio43_pi1`, I2S2_SDIN) to function `i2s2`. **Output pins 12/35/40 use `tristate=0` (driver enabled); input pin 38 needs `tristate=1` (output driver high-Z) + `enable-input=1`.** We initially copied `tristate=0` from the output pins, which enabled the pad output driver and silently blocked SDIN capture even though clocks, loopback and continuity were fine. Fixed to match the stock Respeaker 4-mic overlay; pinconf shows `tristate=1, enable-input=1`; compiled overlay hash matches `/boot/tegra234-hdr40-i2s2-4pin.dtbo`. Verified in `/sys/kernel/debug/pinctrl/2430000.pinmux/pinmux-pins`: pins 50/51/52/53 function `i2s2`; CAM1 still binds. Backup `/root/extlinux.conf.pre-i2s.bak`.
- **Wiring:** MAX98357A **mono** DAC (BCLK 12, LRCLK 35, DIN 40) + INMP441 mono mic (VDD pin 1 → 3.3 V, GND pin 6 → GND, SCK pin 12, WS pin 35, SD pin 38, **L/R strapped to GND = left channel**; L/R→3.3 V would select right, which we do not use; floating L/R produced silence/startup transients). Measured capture: `ch0` has signal, `ch1` is exactly zero. I2S transport stays 2-channel slots (BCLK/LRCLK framing); MAX98357A outputs mono (left/right/mix per SD_MODE), Piper mono TTS is upmixed by paplay/PipeWire, and the speaker selector relabels the APE platform-sound sink to "I2S2 DAC" when the I2S2 pinmux overlay is active.
- **Capture path (rewritten Dec 25 2026):** `MIC_BACKEND=alsa` (default) captures via `arecord -D hw:1,0 -f S32_LE -r 48000 -c 2` -- native params, because plughw accepts any requested format/rate and then silently streams native S32/48k anyway. The reader downmixes `(L+R)/2` (-6 dB, the old parecord semantics), applies a 65-tap Hamming band-pass FIR (300-3700 Hz: removes fan/HVAC rumble that sat at distant-speech level and starved any noise-tracking VAD gate) and decimates 3:1 to 16 kHz mono 512-sample chunks. `MIC_BACKEND=pipewire` keeps the old parecord route -- its streams intermittently degrade to trickle/burst delivery (node RUNNING, ~1 chunk/s instead of 31), the root cause of the recurring VAD-idle deafness.
- **Mono/gain path:** with `ch1=0` the effective left-channel gain is `MIC_GAIN * 0.5` after the (L+R)/2 downmix (measured mono/ch0 scale 0.499, correlation 0.996). Default `MIC_GAIN=30.0` gives ~15× on the left channel; raw INMP441 speech (~0.0002-0.0003 rms) becomes ~0.006-0.012 rms at normal distance. **Clipping-check procedure:** run with `AUDIO_DEBUG=1 AUDIO_DEBUG_DUMP_ALL=1`, speak loudly for ~3 s at ~20 cm, inspect the post-gain WAV: `np.abs(wave).max()` must be < 0.95 (target < 0.9) with zero clipped samples; if it clips, back off to `MIC_GAIN=15` and re-measure; never exceed 35 without re-measuring. Earlier 10× debug WAVs had peaks ~0.006-0.011 and zero clipped samples; `apply_mic_gain` uses a tanh soft limiter.
- **Controls (actual names on JetPack 7.2.2 APE card):** `I2S2 Mux=ADMAIF1`, `ADMAIF1 Mux=I2S2`, `I2S2 Sample Rate=48000`, `I2S2 Sample Bits=32`, `I2S2 Sample Channels=2`, `I2S2 codec frame mode=i2s`, `I2S2 codec master mode=cbs-cfs`. Older names (`I2S2 Playback/Capture Audio Bit Format`, `Client Bit Format`, `Client Channels`) are not present on this kernel; the driver sets Sample Bits=32 / Channels=2 when a stream opens. During active playback regmap `2901100.i2s` showed CTRL 0x20=0x03117700 and 0x00=1 / 0x34=0x20; capture enabled 0x00=0 / 0x0c=2.
- **Script:** `scripts/setup_i2s_audio.sh` applies the amixer route and prefers the existing PipeWire APE nodes `alsa_input.platform-sound.analog-stereo` / `alsa_output.platform-sound.analog-stereo` (bound to `hw:APE,0`, routed to I2S2); only if `platform-sound` is absent does it load `module-alsa-source device=hw:APE,0 source_name=i2s_mic` / `module-alsa-sink device=hw:APE,0 sink_name=i2s_out`. Live test: `module-alsa-sink i2s_out` loads (was unloaded after test) but `module-alsa-source i2s_mic` fails while platform-sound input is RUNNING, so using the existing nodes avoids duplicates/conflicts. Launcher `I2S_AUDIO=1` runs it at start (default 1); `resolve_mic_input()` precedence: `MIC_SOURCE` env (launcher AEC route) → `i2s_mic` → USB Audio → `platform-sound` → default source. Speaker selector payload now shows `I2S2 DAC` for the APE sink when the I2S2 overlay is active.
- **Current status (connected & verified):** `speaker-test -D hw:APE,0 -c 2 -r 48000 -F S32_LE -t sine -f 1000 -l 1` rc 0 and a 1 kHz `paplay` tone audible on `I2S2 DAC`; INMP441 left-channel capture works (`ch1` zero). Launcher auto-runs setup by default (`I2S_AUDIO=1`). **Live voice turns verified** with pin 38 `tristate=1` and `MIC_GAIN=10.0` (now default 30.0): "Hello, how are you?" → STT → VLM/RU → TTS on `I2S2 DAC`, and "This room is in the 7th floor." → answer; earlier "Hello, what's up?" was a Whisper hallucination on noise.
- **I2S crackle fix / volume default (Dec 26 2026):** periodic crackles independent of output volume were a PipeWire/ALSA clock mismatch: ALSA opened the APE I2S sink at `api.alsa.period-size=512` while echo-cancel ran `clock.force-quantum=480`, producing `spa.alsa: front:1p: follower ... resync` every ~2 s. WirePlumber drop-in `deploy/wireplumber/51-golova-i2s.lua` (installed to `~/.config/wireplumber/main.lua.d/` by `scripts/setup_i2s_audio.sh`) pins `api.alsa.period-size=480` / `api.alsa.period-num=8`; after WirePlumber+golova-audio restart the sink showed period-size=480, 0 resyncs in 15 s, and live playback was clean. Startup sink volume default raised 50% → **90%** (`I2S_SINK_VOLUME` in launcher; UI slider initial value 90) after clean high-volume playback. Ruslan voice `ru_RU-ruslan-medium` installed (63.2 MB + config) and listed in the UI; default voice stays `ru_RU-dmitri-medium`.
- **AEC / echo check (default `AEC_ENABLED=1`):** the launcher detects `alsa_input.platform-sound.analog-stereo` / `alsa_output.platform-sound.analog-stereo` via `pactl`, unloads stale i2s AEC modules and loads a **fresh** `module-echo-cancel source_name=i2s_aec_source source_master=<i2s source> sink_master=<i2s sink> aec_method=webrtc aec_args="analog_gain_control=0 digital_gain_control=0 noise_suppression=0" rate=48000 channels=1` every service start, and exports `MIC_SOURCE=i2s_aec_source` + `TTS_SINK=echo-cancel-sink`. TTS/filler play INTO `echo-cancel-sink` (the module virtual sink) so the module uses that stream as its reference, cancels ~40 dB and forwards to its `sink_master` (physical `alsa_output.platform-sound.analog-stereo`); playing straight to the physical sink while the module is loaded bypasses AEC and self-echoes. The launcher fixes `clock.force-quantum=480` (`AEC_QUANTUM`, 0 disables): 480 (10 ms) measured clean via a 440 Hz monitor capture through `echo-cancel-sink` (2nd harmonic -137 dB, 0 phase jumps), while forcing 512 gave 2nd harmonic -9 dB and 133 phase jumps, and 1024 gave -10 dB (the module internal path runs at 480 and glitches against 512/1024 graph quanta). Direct physical-sink playback was clean at all tested quanta. `AEC_ENABLED=0` unloads the module, exports the raw I2S source and plays TTS on the physical sink (clean path but self-echoes its own voice on this speaker/mic). If `pactl`/module load fails, the launcher writes native PipeWire fallback `~/.config/pipewire/pipewire.conf.d/99-golova-aec.conf` and captures raw for the current session (not persisted system-wide). **Hoarseness root cause was playback level, not the module:** 440 Hz acoustic 2nd harmonic measured -15.8 dB at 90% sink volume, -20.7 dB at 70%, -25.8 dB at 50%, -20.2 dB at 30% (speaker/MAX98357A nonlinearity); launcher sets `I2S_SINK_VOLUME` default **90%** since Dec 26 2026 (raised from 50% after the ALSA period-size=480 crackle fix; live playback at high volume is clean; UI slider still live). **Overlapped voices:** presence greeting/follow-up and chat shared `PiperTTS` and could run two `paplay` streams concurrently (not cancelled by user speech); `PiperTTS.speak()` is serialized with `_speak_lock` and `PresenceLoop.interrupt()` sets a per-speech cancel event + `stop_playback()` on VAD `speech_start`, so speech cancels greeting/follow-up and answers never overlap. Live verified: TTS-only playback on the AEC source is near noise floor and does not trigger VAD/barge-in; speech over TTS survives and triggers VAD; synthetic playback echo check logged 0 VAD/barge-in triggers. The mic is never paused (`vad_loop` no longer pauses at `speech_end`; presence no longer pauses around greetings/follow-ups); I2S2 internal loopback is off (`CTRL 0xa0=0x407`, bit 8=0). Startup log: `[aec] loaded fresh module-echo-cancel id=... source=i2s_aec_source ...`, `[aec] route: MIC_SOURCE=i2s_aec_source (capture) + TTS_SINK=echo-cancel-sink ...`, `[aec] PipeWire clock.force-quantum=480 ...`, `[audio] MIC_GAIN=30.0 AEC_ENABLED=1 MIC_SOURCE=i2s_aec_source TTS_SINK=echo-cancel-sink ENABLE_THINKING_FILLER=1 THINKING_FILLER_VOLUME=0.40 BARGE_IN_ENABLED=1`.
- **VAD/presence with I2S mic:** 32 ms chunks (512 samples, Silero), 480 ms silence split, 0.001 RMS floor and 12 s silence follow-up unchanged; `test_presence` passes (greeting, follow-up, `vad_speaking` skip, conversation hold); live presence greeting with the new mic logged `[presence] greeting person=#15 ... total=20.22s` and normal live voice turns continue after TTS.
- **Voice enrollment redo:** embeddings for persons #1–#4 were enrolled with the USB mic and are stale for the INMP441. DB backed up to `~/golova-memory.db.pre-voice-clear.bak`; cleared all non-null embeddings with `python3 -m app.memory --clear-voice 1 2 3 4` (CLI writes `.pre-clear-voice.bak`; SQL equivalent in `--clear-voice` help). Face-identified persons with `voice_embedding IS NULL` re-enroll automatically on the next ≥1.5 s utterance; re-check `VOICE_MATCH_THRESHOLD=0.55` (USB-mic tuned) after re-enrollment on I2S. Live I2S re-enrollment verified: `[mem] voice enrolled for person #15` (1024-byte embedding after a ≥1.5 s utterance; #15 was the fresh IMX219-era row later merged into #1; no auto-merge).
- **Face embedding redo after camera swap:** face embeddings are camera-dependent (sensor, FOV/aspect, resolution, color/noise), just as voice embeddings are mic-dependent. Rows #1–#10 were C525-era; live same-person cosine #1 (stored C525 embedding) vs fresh IMX219 #15 measured **0.3468**, below `FACE_MATCH_THRESHOLD=0.42` (current default lowered from 0.5 after C525 same-person matches 0.485/0.448), so the same face created a new row #15. Backed up DB (`~/golova-memory.db.pre-clear-face.bak`), added `--clear-face` (writes `<db>.pre-clear-face.bak`), cleared face embeddings on pre-swap rows #1, #2, #3, #4, #7, #8, #9, #10 (#11–#15 were IMX219-era), then merged fresh #15 into #1 (`--merge-person 1 15 --yes`; pre-merge backup `~/golova-memory.db.pre-face-merge.bak` and CLI `.pre-merge.bak`): #1 keeps name "Alexander" and gets #15's IMX219 face embedding + I2S voice embedding in NULL fields; #15's events repoint to #1 and #15 is deleted. NULL-face rows cannot be face-matched, so fresh duplicates must be merged manually; rows #2–#4/#7–#10 are now face-less. Re-check `FACE_MATCH_THRESHOLD=0.42` on fresh IMX219 embeddings (C525-calibrated).

### Web UI revamp (Dec 24 2026)

**Scope:** `static/index.html`, `app/web.py`, `run_web_vision_chat_audio.py` (audio chat UI on port 8092 only; pipeline/presence/memory/STT/recognition untouched; WS message types unchanged, `info` extended).

- **Header rebrand:** logo/title is plain **Golova**; removed `headerPlatform`, `platformBadge` and all "Reachy Mini Vision Chat (audio)" text. Header keeps connection status + client count.
- **Face Tracking removed:** deleted the face panel (`faceCropCanvas`, `trackDot/trackLabel/trackStats`, `axisX/axisY`) and the camera `faceOverlay` canvas with all JS handlers/CSS; left column is camera + System Resources only.
- **Pipeline stage chips removed:** deleted `.pipe-stages` / `[data-stage]` and JS toggling `.stage.active`; mute button + `#pipeStatus` remain in `.pipe-row`.
- **System Resources (real data):** new `GET /stats` (polled every 2 s) backed by `app.web.SystemStats`:
  `cpu_pct` from `/proc/stat` two-sample delta (background thread samples every 1 s, cached), `ram_used_mb = round((MemTotal - MemAvailable)/1024)` + `ram_total_mb` from `/proc/meminfo`, `gpu_pct` from `/sys/devices/platform/gpu.0/load` (0..1000 scale; `null` if absent → UI shows `--`), `platform` short from `/proc/device-tree/model` (e.g. `Jetson Orin Nano`) with `platform_full` in `title`, plus `vad` state and `stage` (live STT/pipeline stage). RAM shown as `used / total` GiB. Dec 26 2026 additions: `cpu_temp_c`, `power_w` (VDD_IN from INA3221), `power_mode` / `power_modes` / `power_limit_w` (MAXN_SUPER; supported 15W / 25W / MAXN_SUPER) rendered as CPU temp and Power bars.
- **System panel trimmed/populated:** removed Motors/Head/Tracking rows and later the `Status` row; live rows are `STT` (`faster-whisper <model> / <device> / <compute>`), `VLM` (GGUF name), `TTS` (`Piper <voice>` or `off`), `VAD` (`Silero VAD idle|speaking`). Backend `broadcaster.set_info_provider()` sends a fresh `info` on every WS connect containing `models`, `system`, `platform` and `config`. The top Controls status pill now shows live pipeline/STT stages (`listening / recording / transcribing / thinking / speaking / muted`) via the status watcher + `/stats stage`.
- **Speaker selector:** `run_web_vision_chat_audio.py` wraps `mic.speaker_state()` with `_pactl_sink_descriptions()` (`pactl list sinks` → human-readable `Description`) and guarantees at least one entry: real sink(s), else `Stub output (null sink)` if `TTS_SINK` is null/stub, else `Default output` from `pactl get-default-sink`; the selector is enabled with the selected device name and uses existing WS `set_speaker` / `set_speaker_volume`; `#speakerStatus` is blank when healthy. `set_speaker` calls `SpeakerSelector.select()` → `pactl set-default-sink <sink>` at runtime; when `TTS_SINK` is unset (default) `paplay` follows the PulseAudio default sink so playback moves immediately without restart. If `TTS_SINK` is pinned in the environment, `PiperTTS` passes `--device=<TTS_SINK>` and that overrides the default — restart without `TTS_SINK` or with the new value to change the pinned route.
- **Speaker label fix (Dec 26 2026):** changing volume/selecting a speaker flashed the label to "Jetson Audio" because the WebSocket handlers called `SpeakerSelector` directly and bypassed the `I2S2 DAC` relabeling in `_speaker_state_for_ui()`; `_select_speaker_for_ui()` / `_set_speaker_volume_for_ui()` now apply `_apply_ui_speaker_labels()` to every returned state. Live WS test: label stayed `I2S2 DAC` after `set_speaker_volume`.
- **Verification:** live service restarted (chat :8092 200 in 9 s, Cosmos :8090 200, 1671 MiB available, Swap 0B, OOM 0). `GET /stats` → `{"cpu_pct":0.0,"gpu_pct":0.0,"ram_used_mb":5826,"ram_total_mb":7485,"platform":"Jetson Orin Nano","platform_full":"NVIDIA Jetson Orin Nano Engineering Reference Developer Kit Super","vad":"idle"}`. WS connect returned `info` with `models.{stt,vlm,tts,vad}` = `faster-whisper small / cuda / float16`, `Cosmos-Reason2-2B-Q4_K_M.gguf`, `Piper ru_RU-dmitri-medium`, `Silero VAD idle`, and `speaker_state` with `Built-in Audio Analog Stereo` selected (volume 40). Chromium live page: title/header `Golova`, no Face Tracking/pipeline-stage/face-overlay elements, no Reachy/Vision Chat text, zero console errors (inline favicon; live resource values updating), platform shown full-width. GPU metric verified live: idle `gpu_pct=0.0` / sysfs load 0; during a real Cosmos request (256 tokens, 7.1 s) `/stats` returned up to `99.9` and sysfs `999` (0..1000 scale), matching `tegrastats GR3D_FREQ` samples peaking at `99%` (45/46 samples nonzero), so the value is live, not a silent zero. Presence greeting timing split: a 47-token RU greeting showing `VLM 21.7s` was actually `_generate_and_speak` total = VLM + translation + blocking TTS playback (long 3-sentence answer); `done` now reports `vlm_time` (VLM only), `translate_time`, `tts_time`, `total_time` and logs the breakdown. Speaker switching verified against a temporary null sink via WS `set_speaker` (default sink switches live and returns to the real sink; `TTS_SINK` pin caveat documented above). Tests unchanged and passing: `test_presence` 25/25, `test_memory` 19/19, `test_recognition` 5/5, `test_streaming` 4/4, `test_stt_config` PASS, `smoke_test` 6/6.

### Streaming sentence translation + TTS (P1, Dec 24 2026)

**Implementation:** `app/streaming.py` — `SentenceStream` splits VLM output on sentence-final punctuation followed by whitespace (or newline), keeping trailing punctuation/decimal points safe across chunks; `StreamingRuPipeline` runs one ordered translator thread and one sequential TTS thread. `process_utterance()` feeds VLM content into `feed()`, calls `finish_translation()` at stream end, sends `done`/logs memory, then `wait_tts()` before returning; `shutdown()` in `finally` joins both workers on any error. The old code translated the completed answer and only then started TTS.

**Benchmark (real Cosmos :8090, real camera frame, real CPU CT2 en->ru, real Piper worker + `paplay` to a temporary PulseAudio null sink; 3 prompts asking for 2-4 sentences, chat service stopped during run, restored afterwards):**

| Run (answer sentences) | VLM total | Translate total | First RU token | First audio | Serial first-text est. | Serial first-audio est. | Serial total est. | Streaming total | Saved (first text / first audio / total) |
|---|---|---|---|---|---|---|---|---|---|
| 3 sentences | 3.97 s | 1.37 s | 3.458 s | 4.210 s | 5.34 s | 6.092 s | 17.886 s | 16.005 s | **1.882 s / 1.882 s / 1.881 s** |
| 2 sentences | 3.88 s | 0.74 s | 3.684 s | 4.100 s | 4.62 s | 5.036 s | 13.695 s | 12.759 s | **0.936 s / 0.936 s / 0.936 s** |
| 4 sentences | 5.07 s | 1.43 s | 3.782 s | 4.304 s | 6.50 s | 7.023 s | 24.112 s | 21.394 s | **2.718 s / 2.718 s / 2.718 s** |
| **median** | **3.97 s** | **1.37 s** | **3.684 s** | **4.210 s** | **5.34 s** | **6.092 s** | **17.886 s** | **16.005 s** | **1.882 s / 1.882 s / 1.881 s** |

Serial estimates use the same run's measured VLM time + measured translation total + measured Piper synth/playback time (the old pipeline's order). Single-sentence answers see ~0 gain (nothing to overlap; mixed first set confirmed one 3-sentence answer saved 2.232 s and two single-sentence answers saved ~0). VLM TTFT was 2.55-2.77 s; first translated sentence arrived at 3.46-3.78 s and first audio at 4.10-4.30 s, in the 4-sentence run before the VLM even finished (5.07 s). No new env flag/dependency; revert with `ASSISTANT_LANG=en` or git revert. Results: `~/p1_stream_results_multi.json`, log `~/p1_stream_bench.log`.

**Unit tests:** `python3 scripts/test_streaming.py` — 4/4 PASS (chunk boundaries/decimals/newlines, TTS starts while stream open, ordered tokens/TTS, translator error fallback + shutdown idempotence, `process_utterance` integration).

**Expected latency with `--image-min-tokens 512` (see §2):** VLM TTFT drops from ~2.46 s to ~1.25 s median, so first translated sentence / first audio should arrive ~1.2 s earlier than the numbers below (which were measured at 1024 image tokens).

**UI rendering check (Dec 24 2026):** the live `static/index.html` was loaded in the OpenCode browser with a temporary WebSocket shim delivering `transcript` + three sentence `token` messages (`Первое предложение.`, ` Второе предложение.`, ` Третье предложение.`) + `done`. The assistant bubble rendered the full concatenated three-sentence answer in order (`TTFT 2.5s · VLM 4.1s · 12 tok`), with no console errors. The UI's `onToken` already appends (`textContent += msg.text`), so per-sentence tokens need no frontend change (this differs from raw per-fragment VLM tokens, which were never sent).

### AEC, thinking filler, barge-in (Dec 24 2026)

**Audio pipeline (installed):**
```
I2S2 mics: 2x INMP441 (mic1 L/R->GND left, mic2 L/R->3.3V right) shared BCLK/WS/SD
  -> stereo PipeWire AEC/raw (channels=2) or ALSA S32_LE 2ch 48k (fallback)
  -> app/mic_array.py stereo_to_mono (MIC_DOWNMIX=avg default; left/right/loud/delay_sum)
  -> 16k mono 512-sample chunks -> VAD MIC_VAD_GAIN / STT gain MIC_GAIN (tanh) -> adaptive-noise-floor Silero VAD
  -> (AEC_ENABLED=1 default: fresh module-echo-cancel i2s_aec_source, webrtc; TTS/filler on echo-cancel-sink;
     AEC_ENABLED=0 opts out: raw I2S source + physical sink, no module in path)
  -> Silero VAD thread (never paused; runs in parallel with turn processing)
       speech_start -> state machine: IDLE -> LISTENING_UTTERANCE (pipeline_busy set)
       speech_start during THINKING/SPEAKING (BARGE_IN_ENABLED=1)
         -> barge_in_event -> TurnControl.cancel() -> filler.stop() + PiperTTS.stop_playback()
         -> StreamingRuPipeline.cancel() (discard queued sentences, no tokens after cancel)
         -> done{interrupted:true, partial ru/en} -> LISTENING_UTTERANCE (buffer preserved)
  -> STT -> THINKING (ThinkingFiller loops ~2 s "Э-э-э..." WAV on TTS_SINK at vol 0.4)
  -> VLM stream -> sentence -> CT2 en->ru -> WS token -> TTS (first sentence stops filler -> SPEAKING)
  -> paplay --device=TTS_SINK -> done -> IDLE
```

**Second INMP441 stereo array (Dec 28 2026):** the I2S2 mic path supports two INMP441 mics on the shared BCLK/WS/SD bus. Mic 1 keeps L/R→GND (left slot/ch0); mic 2 must tie **L/R→3.3V (header pin 1)** for the right slot/ch1. Both mics share VDD 3.3 V (pin 1), GND (pin 6), SCK (pin 12), WS (pin 35), SD (pin 38); keep a single 10 kΩ pull-down on the shared SD line (Orin Nano pin 38 passes through a TXB0108 level translator that wants external pull resistance ≥ 50 kΩ — do not stack multiple 100 kΩ breakouts; both modules must be genuine tri-state INMP441, not MS3625 clones, which garble shared SD). Capture: `MicRecorder` runs `parecord --channels=2` on the AEC/raw stereo source, converts each 32 ms stereo chunk with `app/mic_array.py::stereo_to_mono()`, and queues the same mono 16 kHz 512-sample chunks as before; VAD/STT/AEC/barge-in/LED logic is unchanged. Downmix modes (`MIC_DOWNMIX`): `avg` default = (L+R)>>1; `left`/`right` exact channel; `loud` selects the channel with higher smoothed RMS using 3 dB hysteresis (`ChannelSelector`); `delay_sum` = (L + delayed R)>>1 with `MIC_DELAY_SAMPLES` (16 kHz samples; 0 = broadside average; stateful right-channel delay line). No gain is applied inside `stereo_to_mono`; `MIC_GAIN` stays at the STT-buffer stage and fixed `MIC_VAD_GAIN=30` at the VAD stage. AEC: launcher loads `module-echo-cancel ... rate=48000 channels=${AEC_CHANNELS:-2}` (fallback native PipeWire config uses the same `AEC_CHANNELS`; `PulseAudioAEC.start()` reads it too), so `i2s_aec_source` is 2ch float32le. Env defaults in `scripts/start_minimal_audio.sh`: `MIC_CHANNELS=2`, `MIC_DOWNMIX=avg`, `MIC_DELAY_SAMPLES=0`, `AEC_CHANNELS=2`; legacy rollback `MIC_CHANNELS=1 AEC_CHANNELS=1` (`parecord --channels=1`, no software conversion, 1ch AEC). `AEC_ENABLED=0` with stereo capture uses the raw 2ch source (or ALSA direct) without echo cancellation — fallback only (self-echo risk). ALSA fallback (`MIC_BACKEND=alsa`, e.g. AEC off) captures S32_LE 2ch 48k and applies the same downmix modes (delay ×3 for 48 kHz) before the 300–3700 Hz band-pass and 3:1 decimation; `MIC_CHANNELS=1` keeps the legacy (L+R)/2 mean. **Gain note:** old single-mic `parecord --channels=1` saw PipeWire's (L+0)/2 = 0.5× left mic; two coherent mics with `avg` give (L+R)/2 ≈ 1× = **2× (+6 dB)** more amplitude. Recalibrate `MIC_GAIN` to about half once mic 2 is active (live runtime `mic_gain` 25.0 → ~12.5; launcher env default 30.0 → ~15.0) and re-check `MIC_VAD_GAIN` (lower toward ~15 only if VAD self-triggers during TTS), measuring raw/post-gain RMS and keeping utterance peaks < 0.95 (tanh limiter must not saturate). **Live status (Dec 28 2026):** code/tests deployed, service restarted with `i2s_aec_source` 2ch float32le at 32 chunks/s and no drops/orphans; raw stereo capture currently has ch0 rms ~0.00022–0.00029 and **ch1 exactly 0.0** (zero_frac=1.000), so mic 2 is not driving the right slot yet (check its L/R→3.3 V, VDD/GND and shared SCK/WS/SD). With ch1=0 the current `avg` amplitude equals the old 0.5× path, so **MIC_GAIN was intentionally left unchanged (25.0 live) pending hardware stereo verification and speech RMS measurement**; live mode-switch checks passed for legacy rollback (`MIC_CHANNELS=1 AEC_CHANNELS=1` → `i2s_aec_source` 1ch, 62 chunks/s steady) and AEC-off stereo raw (`AEC_ENABLED=0 MIC_BACKEND=pipewire MIC_CHANNELS=2` → no echo-cancel module, raw 2ch source, 32 chunks/s); stereo channel-separation checks (`arecord -D plughw:APE,0 -f S32_LE -r 48000 -c 2` covering mic 1 → ch0 and mic 2 → ch1; `parecord --channels=2`) and gain/VAD calibration remain after rewiring.

- **State machine:** `PipelineState`/`PipelineStateMachine` in `app/pipeline.py` — `IDLE`, `LISTENING_UTTERANCE`, `STT`, `THINKING`, `SPEAKING`; transitions guarded under an RLock; `pipeline_busy` is set in every non-IDLE state (including `LISTENING_UTTERANCE`), so presence greetings/follow-ups are blocked for the whole turn and during barge-in listening. VAD runs on a dedicated `vad-worker` thread, turn processing on the main loop; `barge_in_event` clears at every new `speech_start`/utterance (not sticky).
- **Thinking filler:** `app/thinking_filler.py` — `ensure_thinking_filler()` synthesizes the filler once at startup with the current `PIPER_VOICE`, writes `~/golova/cache/thinking_filler.wav` + `.json` metadata (voice/volume/text/sample_rate/duration), regenerates if missing or voice/volume/text changed, loops the whole vowel-cycle take («Ааа… Ооо… Ууу… Ыыы» ×2, ~30 s) with a pitch-aligned seam crossfade and no envelope flattening (the natural vowel movement is the point; single-word texts use the flattened-nucleus pipeline), scales amplitude by `THINKING_FILLER_VOLUME` (default 0.4, clamped 0.35–0.45). `ThinkingFiller` loops `paplay --device=TTS_SINK <wav>` in a daemon thread; started after STT before the VLM call, stopped before the first TTS sentence, on barge-in, VLM error, and shutdown. No overlap with real TTS.
- **Barge-in:** `TurnControl` holds cancel event + filler/pipeline/TTS handles and tracked stream worker; `PiperTTS.stop_playback()` terminates the active `paplay` and bumps a playback generation so queued sentences in `speak()` don't start; `StreamingRuPipeline.cancel()` sets the stop flag, drains sentence/TTS queues and stops playback, and the translator checks the flag before broadcasting each token (no new tokens after barge-in). `process_utterance()` sends exactly one `done` with `"interrupted": true` and partial `en`/`ru` (tokens already rendered stay in the UI) and returns; VAD utterance data for the interrupting speech is preserved and processed next. VLM streaming runs in a cancellable worker so a blocked `generate_stream()` cannot wedge the next utterance.
- **Mic never paused:** `vad_loop` no longer calls `mic.pause()` at speech_end, `process_utterance()` no longer resumes, and presence greeting/follow-up paths no longer pause/resume the mic; `MicRecorder.pause()/resume()` remain for startup/shutdown/legacy callers only.
- **Mute mic wiring:** UI button sends `{type:"ptt", active: !pttActive}`; server `ptt` updates `broadcaster.ptt_active` and broadcasts `ptt_state`; `vad_loop(is_muted=lambda: not broadcaster.ptt_active)` discards audio chunks and any in-progress speech segment and resets Silero while muted (no STT/filler/barge-in); default unmuted. Verified live.
- **Env defaults (launcher `:- `):** `MIC_GAIN=30.0`, `AEC_ENABLED=1`, `MIC_SOURCE=i2s_aec_source`, `TTS_SINK=echo-cancel-sink`, `I2S_SINK_VOLUME=50` (physical I2S sink; 50% clean, UI slider live), `AEC_QUANTUM=480` (PipeWire force-quantum with AEC active; 512/1024 distort echo-cancel playback), `ENABLE_THINKING_FILLER=1`, `THINKING_FILLER_VOLUME=0.4`, `BARGE_IN_ENABLED=1`. Startup log: `[aec] loaded fresh module-echo-cancel id=...` / `[aec] route: MIC_SOURCE=i2s_aec_source (capture) + TTS_SINK=echo-cancel-sink ...` / `[aec] PipeWire clock.force-quantum=480 ...` / `[audio] MIC_GAIN=30.0 AEC_ENABLED=1 MIC_SOURCE=i2s_aec_source TTS_SINK=echo-cancel-sink ENABLE_THINKING_FILLER=1 THINKING_FILLER_VOLUME=0.40 BARGE_IN_ENABLED=1` (also `[audio-env]` line).
- **WS schema (`app/web.py`):** message types unchanged; `done` gains optional `"interrupted": true` (omitted on normal completion) with partial `en`/`ru`; tokens already sent stay rendered, no new tokens follow barge-in; Mute mic reuses existing `ptt`/`ptt_state` messages.
- **STT robustness:** quiet utterances are normalized to a 0.25 peak before Whisper (greedy beam=1 returned empty on clean-but-quiet audio, the failed segments measured ~-36 dBFS); `no_speech_threshold` is raised from 0.1 to 0.6 (`STT_NO_SPEECH_THRESHOLD` default 0.6 in `app/stt.py` and `app/stt_cuda_worker.py`; 0.1 discarded quiet valid short speech as no-speech); undecodable segments broadcast `«(не расслышал)»` instead of silent drops. **VLM repetition guard:** `repeat_penalty=1.05` (`VLM_REPEAT_PENALTY`, 0 disables) in `app/llm.py` chat completions stops Qwen3-VL-2B sentence repetition loops without penalising repeated names (1.15 corrupted «Александр» → «Альберт»).
- **Mic watchdog:** `mic_health` heartbeat every 5 s; auto-restart of capture on no-data (5 s) / all-silent buffers / trickle rate (<15 chunks/s for 3 consecutive seconds; a busy CPU can briefly dip delivery), 8 s grace for fresh streams, drop-state self-heal, VAD-worker auto-restart.
- **Tests:** `scripts/test_audio_features.py` (state machine + busy; filler cache/regenerate/volume/loop/sink; streaming cancel discards queue & stops playback; barge-in during THINKING and mid-sentence SPEAKING, non-sticky `barge_in_event`, next utterance completes), `scripts/test_presence.py` (presence blocked in all non-IDLE states; mic pauses/resumes == 0), existing suites.

### A2 — Presence trigger + auto-enrollment + face/voice recognition (curious host, Dec 24 2026)

**Scope shipped (A2a):** ONNX face detector/embedder + speaker embedder (no torch), `PresenceLoop` with sustained-look + leave/reset policy, auto-enrollment (`persons` row, async look description, voice embedding on ≥1.5 s utterance), name learning (regex → VLM fallback), known/unknown speaker prompt branches, curious talking-head persona, `--persons` / `--purge --unnamed` CLI, model downloader, tests and docs. All behavior is env-gated and independently revertible.

**Models (gitignored, `scripts/download_models.py`, stored under `~/golova/models/`):**

| Model | Local path | Size | SHA256 | Input / output |
|---|---|---|---|---|
| UltraFace RFB-320 detector (HF `Arm/ultraface-rfb-320-onnx-raspberry`) | `models/face/version-RFB-320.onnx` | 1,121,822 B | `360f8c2d…75cd4a` | [1,3,240,320] float (RGB x-127/128) → SSD heads 4420 priors |
| InsightFace MobileFaceNet (from `buffalo_sc.zip`, deepinsight/insightface) | `models/face/w600k_mbf.onnx` | 13,616,099 B | `9cc6e4a7…19eb4f` | [N,3,112,112] RGB /127.5−1 → 512-d embedding |
| WeSpeaker ResNet34 (HF `Wespeaker/wespeaker-voxceleb-resnet34`) | `models/voice/wespeaker_resnet34.onnx` | 26,534,127 B | `9fea6516…fe056a1` | `feats` [B,T,80] → 256-d embedding |

`onnxruntime==1.32.0` + NumPy only (already installed; no new pip dependency). WeSpeaker's ONNX graph takes 80-bin Kaldi fbank features, **not raw audio**: `recognition.compute_fbank()` is a pure NumPy port of torchaudio's `kaldi.fbank` as called by WeSpeaker's `Speaker.compute_features` (hamming window 25 ms / 10 ms, 16-bit PCM scale ×32768, preemphasis 0.97, DC removal, power spectrum, 80 mel bins 20–8000 Hz, per-utterance CMN). `VoiceEmbedder` is lazy-loaded on the first ≥1.5 s utterance of an identified person; `FaceRecognizer` (detector+embedder) loads at service startup.

**Recognition (`app/recognition.py`):**
- `FaceRecognizer.detect(frame_bgr) -> list[Face]` returns `Face(bbox=(x,y,w,h), score, embedding)`; NMS IoU 0.3, score threshold 0.5. `pick_best(faces, frame_shape)` filters score ≥0.5 and bbox width ≥ `MIN_FACE_WIDTH_RATIO` (0.08, trigger gate). `_trigger` additionally requires bbox width / frame width ≥ `MATCH_MIN_FACE_WIDTH_RATIO` (0.09 since the 4:3 640×480 live check; was 0.15 on 640×360) before face match/enrollment; smaller faces get a greeting (unknown/variant) without creating a person or enrolling low-quality embeddings and ranks `0.6*centrality + 0.4*normalized_area` (area reaches 1 at 25% of frame; ties prefer larger). `pick_best` is a pure geometry helper, unit-tested with fake faces.
- `VoiceEmbedder.embed(audio_f32, sample_rate) -> 256-d` (resamples to 16 kHz mono if needed; lazy `load()`).
- `cosine_similarity(a,b)`; constants `FACE_MATCH_THRESHOLD=0.42`, `VOICE_MATCH_THRESHOLD=0.55` (env-overridable; face threshold lowered 0.5 → 0.45 → 0.42 after real live same-person matches scored 0.485 (duplicate #5) and 0.448 (duplicate #6); low-confidence matches below 0.5 log for false-positive review; voice lowered from 0.6 after real return utterances scored 0.575–0.668 while different speakers score ~−0.05). Face embeddings are camera-dependent: after the C525→IMX219 swap the same person scored 0.3468 against the C525 embedding (#1 vs fresh #15), so clear/re-enroll rather than lowering the threshold.
- Measured on live frames (real user, 640×480 q70): detector found the face at score 1.0; 512-d cosine between frames 0.95–0.97 (same person), synthetic solid-vs-noise 0.22. Real speech (WeSpeaker test wavs): same speaker 0.697 / 0.822, different speakers −0.05 (threshold 0.6 separates cleanly). Note: the speech-trained voice model maps two pure sine tones to cosine ~0.75; the unit test therefore uses a chirp vs a tone (~0.22) for the distinct-signal check.

**Presence (`app/presence.py`):**
- `RuntimeState` (`lock`, `current_person_id`, `conversation_active`), shared by `PresenceLoop` and `process_utterance`.
- `PresenceLoop` (daemon thread): polls camera raw frame (`Camera.get_frame()` / `latest_raw()`) every `PRESENCE_POLL_SECS` (2.5 s). Face present: records `face_present_since`; triggers once when sustained ≥ `PRESENCE_SUSTAINED_SECS` (3.0 s) and `pipeline_busy` is clear. Face absent ≥ `PRESENCE_ABSENT_RESET_SECS` (5.0 s): resets `triggered`, clears `face_present_since` and `current_person_id`. No cooldown timer and no repeat trigger while the face stays present.
- `_trigger(face, frame, now)`: sets `pipeline_busy` and pauses the mic; matches/creates person (new → `create_person(first_seen)`, known → `increment_encounter`); when creating a new row it also checks `nearest_person_by_face()` and if the best existing cosine is 0.35–0.42 logs `[presence] possible duplicate face: new #id cosine=… with #old (below 0.45 threshold; review with --persons)` — review-only, no auto-merge; sets `RuntimeState.current_person_id`; builds the person-aware system prompt; picks a greeting user prompt — for a new person, one of 3 `GREETING_VARIANTS` (look-focused / space-focused / self-curious) via `random.choice`, for a return visit `RETURN_VISIT_HINT` formatted with the stored look description and name ("You remember them as {look}, named {name}. Pick up naturally. If you still don't know where you are, you may ask."); asks VLM for a short greeting on the current frame (`max_tokens=64`); translates en→ru via `tr_en2ru_safe` in ru mode; speaks via Piper while mic is paused; logs `[presence] greeting person=#id new=… name=… met=Nx en=…`; starts async `DescriptionWorker` if no look description yet (one-shot VLM call "Describe the person in this frame in ≤15 words. Output only the description.", `max_tokens=32`, `temperature=0.2`, non-blocking); increments `name_asked` for unnamed persons; clears `pipeline_busy` and resumes the mic in `finally`. Mirrors the greeting to the Web UI chat log via `token` + `done` (done includes `presence="greeting", person_id, speaker, en, ru, vlm_time, translate_time, tts_time, total_time, tokens`); works text-only with no speakers. Follow-ups broadcast the same way with `presence="follow-up"`. `vlm_time` measures only `_query_vlm` generation; `translate_time` is en→ru translation; `tts_time` is blocking Piper synthesis + `paplay` playback; `total_time` is the sum + overhead. The presence log line also records `vlm=… trans=… tts=… total=…` for diagnosing slow greetings.
- `DescriptionWorker` stores ≤15 words via `update_person_look_description`, trimming trailing connectors/prepositions (e.g. "…wearing a red flag with a" → "…wearing a red flag").
- `learn_person_name()`: regex patterns covering `my name is / my name / i'm called / i am called / call me / me`, `i'm X / i am X`, `this is X`, `X here` (name capture requires uppercase; plus Russian `меня зовут / моё имя`), stopword filter; if no regex match but transcript has a name attempt (`name/called/call me/имя/зовут` or a capitalized word after I'm/I am/This is), text-only VLM fallback (`max_tokens=16`, `temperature=0`, reply just the name or `none`, one or two capitalized words, rejects `no idea at all` etc.). Called after event logging in `process_utterance`.

**Wiring (`run_web_vision_chat_audio.py`):** `ENABLE_PRESENCE` default on; models from `GOLOVA_MODELS_DIR` (default `~/golova/models`) with `FACE_DETECTOR_MODEL` / `FACE_EMBEDDER_MODEL` / `VOICE_EMBEDDER_MODEL` overrides. If face models fail to load, logs `[presence] disabled: …` and continues VAD-only (bot never crashes). Missing voice model disables voice enrollment only. `pipeline_busy` is shared by the presence loop, `process_utterance`, and `SummaryWorker`; the VAD loop skips a segment if a presence greeting owns the pipeline. `process_utterance()` accepts `runtime_state`, `voice_embedder`, `pipeline_busy`, `voice_enroll_min_duration`, reads `runtime_state.current_person_id`, enrolls voice once if `voice_embedding IS NULL`, passes `person_id` to `build_prompt()`, logs `speaker_id=str(person_id)`, and learns names. `Camera.get_frame()` was added as an alias of `latest_raw()`. Launcher exports all A2 env vars and `PYTHONUNBUFFERED=1` (presence/greeting lines flush immediately to the log).

**Memory / prompt changes (`app/memory.py`):**
- New `persons` schema: `id INTEGER PRIMARY KEY AUTOINCREMENT, name, look_description, face_embedding BLOB, voice_embedding BLOB, first_seen NOT NULL, last_seen, encounter_count DEFAULT 1, name_asked DEFAULT 0` + `idx_persons_last_seen`; legacy unused `persons(id TEXT, name, last_seen, notes)` is dropped/recreated on init. `schema_meta(key,value)` records `face_embedding_dim`/`voice_embedding_dim`. Embeddings are raw `float32.tobytes()` via `_serialize_embedding` / `_deserialize_embedding(blob, dim)`.
- API: `create_person(face_embedding, first_seen)`, `get_person(id)`, `nearest_person_by_face(emb) -> (id|None, score)`, `find_person_by_face(emb, threshold=0.42)`, `find_person_by_voice(emb, threshold=0.55)`, `update_person_look_description`, `update_person_voice_embedding`, `update_person_name`, `increment_encounter(id, now)`, `mark_name_asked(id)`, `list_persons(unnamed_only=False)`, `purge_unnamed() -> int` (deletes NULL-name persons and events whose `speaker_id = str(id)`; facts untouched).
- `build_prompt(persona, now=…, speaker=…, person_id=…, mode="fresh") -> str` — memory is recall-only:
  - `mode="fresh"` / `mode="returning"`: persona + minimal speaker line only (`Собеседник: незнакомец.` / `Собеседник: {name}.` / `Собеседник: встречались раньше.`; legacy explicit `speaker=…` → `Собеседник: {speaker}.`). No summary, events, facts or look_description.
  - `mode="recall"`: full memory context — today/yesterday summaries, top-3 earlier events, facts, and full `_speaker_parts()` branches: unknown `Speaking with someone you have not met before.`; known unnamed `Speaking with someone you have met before (met Nx). You remember them as: {desc}.` + name hint `You have not learned their name yet — ask casually.` when `name_asked < 2`; known named `Speaking with {name} (met Nx). You remember them as: {desc}.`
  - Caller mode selection: `_detect_recall_mode(transcript_en, transcript_ru)` keywords (`помнишь`, `что было`, `что я говорил`, `вчера`, `кто я`, `remember`, `what did we talk`, `yesterday`) → `recall`; else `person_id` with `encounter_count>=2` → `returning`; else `fresh`.
- Persona (`HOST_PERSONA`, bound from `prompts/golova_en.json` at import in `app/presence.py`, **320 chars / 80 estimated tokens**, exactly at the ≤80 clamp): *"You are a curious talking head. Keep comments friendly and appropriate — avoid remarks about bodies or appearance. Notice concrete details and comment lightly. Ask short questions about them or what you see. If unsure where or why, ask casually. 1-2 short English sentences, no markdown. Pick up naturally if met before."* The appropriateness clause was added after the 30-min soak produced an awkward "shirtless in this room" follow-up; the earlier "clothing" hint was removed from the detail instruction (it over-specified appearance). Prompt strings contain no location-specific wording; a guard test enforces none of `exhibition / gallery / museum / visitor` appear in persona, greeting variants, follow-up template, return hint, or extraction prompts, and checks the persona contains "friendly and appropriate" / "bodies or appearance" and not "clothing" (facts from conversation may contain anything the person said).
- Russian **Голова** persona `HOST_PERSONA_RU` lives in `app/memory.py` (imported into `app/presence.py`): 440 chars / 110 estimated tokens (≤ `PERSONA_MAX_TOKENS=140`) — compact, example-driven weary talking head; answers in 1–2 Russian sentences, notices one concrete detail, third-person only («голова думает», never «я»), asks to repeat if unclear, no long invented stories, plus the name-source rule `Имя собеседника — в строке «Собеседник». Не выдумывай другое.`; no location words and no cast prose (the barnyard cast конь/амбар lives only in the few-shot examples). `HOST_FEW_SHOT_RU` is a 4-exchange user/assistant message list (cast in «Кто такой конь?»; the memory example is name-free: «Голова помнит: ты уже приходил. Голова осуждает, что так долго не было.») passed via `few_shot` on direct-RU turns and presence greeting/follow-up; `VLM_FEW_SHOT=0` disables examples for A/B. With the name-free example + persona rule, direct «Как меня зовут?» probes (speaker Александр) gave 3/3 Александр. Old style-hint pools, `_pick_style_hint`, `STYLE_HINT_MAX_TOKENS` and the trailing reminder line are removed.
- Budget constants: `PERSONA_MAX_TOKENS=140`, `SPEAKER_MAX_TOKENS=40`, `NAME_HINT_MAX_TOKENS=15`, `FACTS_MAX_TOKENS=25`, `MAX_PROMPT_TOKENS=440`. Measured worst-case recall prompt (all fields saturated + 3 long facts): **unknown 402, known unnamed 409, known unnamed + facts 434, named + facts 416** tokens; per-mode with Russian Голова persona: fresh 115, returning 115, recall 228 (all ≤440; few-shot messages are separate from the system prompt; soft warning >130 tokens / 520 chars, hard clamp 560 chars / 140 tokens).
- CLI: `python3 -m app.memory --persons [--unnamed] [--events 0]`; `--purge --unnamed --yes` deletes only unnamed persons + their events (requires `--yes`; without it prints `Pass --yes to delete unnamed persons and their events.` and returns 1); `--purge --yes` still purges everything; `--merge-person KEEP DROP --yes` merges duplicate DROP into KEEP (fills only NULL fields on KEEP, preserves existing KEEP fields, repoints events from DROP to KEEP, deletes DROP; writes `<db>.pre-merge.bak` first; requires `--yes`).

**Tests (all offline unless noted):**

| Command | Result |
|---|---|
| `python3 scripts/test_recognition.py` | **5/5 PASS** — detector blank frame returns []; embedder same=1.0000 diff=0.2247; voice embedder same=1.0000 diff=0.2166; pick_best filters small/low-score and picks central large; cosine sanity |
| `python3 scripts/test_presence.py` | **25/25 PASS** — sustained 3 s triggers once; present <3 s no trigger; absent >5 s resets and re-triggers; busy skip then trigger; matched face increments encounter; new face creates row with first_seen; near-face (cos ~0.4) duplicate logged; current_person_id set/cleared; ru greeting translation; threaded run triggers once; 12 repeated new-person triggers spawn 12 async descriptions with all workers exiting (no thread leak); A2.5 follow-up: silent ≥12 s fires once, MAX=1 stops further, MAX=0 never follows, utterance before timeout delays, utterance after follow-up resets budget, face-absent clears follow-up state, busy skips then fires, follow-up prompt includes previous greeting; new-person greeting prompt is one of 3 GREETING_VARIANTS, return visit uses RETURN_VISIT_HINT (look + name, no variant); face cosine 0.485 matches existing person at default 0.45; mic `speech_active` blocks greeting/follow-up while VAD reports an in-progress phrase; 10.9%-width face greets without match/enroll and matches after stepping closer; conversation hold blocks new greeting within 20 s of a turn; greeting/follow-up broadcast token+done to UI (EN and RU); guard test confirms no banned location words in persona/variants/template/hints/extraction prompts; name regex (my name/I'm X/I am X/This is X/X here/me X/Russian) + VLM fallback rejects non-names |
| `python3 scripts/test_memory.py` | **19/19 PASS** — persons schema/CRUD/find/purge_unnamed, embedding round-trip, prompt branches/budget (342/349/374/356), process_utterance voice enrollment/name/VLM fallback/speaker_id/busy clean-up, facts schema/add/get/near-duplicate(0.8)/ordering/limit/purge_facts (and purge_unnamed keeps facts), prompt facts injection + FACTS_ENABLED=0 byte-identical revert, process_utterance gated fact extraction with source_event_id, fallback when VLM says none + trigger gate skips VLM, is_meaningful filter accepts single meaningful words ("Britain") and rejects fillers/punctuation, merge_person fills only NULL fields (name from drop if keep unnamed, keep name preserved when both named), moves events, deletes drop, mic gain soft limiter boosts quiet speech ~3x without hard clipping |
| `python3 scripts/test_streaming.py` / `test_stt_config.py` | 4/4 PASS / PASS (unchanged) |
| `STT_DEVICE=cuda python3 scripts/smoke_test.py` | **6/6 PASS** — includes `a2_presence_assets` (face detector blank, voice embedder loads, persons columns, launcher ENABLE_PRESENCE default 1) |
| `GOLOVA_MODELS_DIR=/tmp/a2_dl_test python3 scripts/download_models.py` | downloads UltraFace (1,121,822 B), extracts w600k_mbf (13,616,099 B), downloads WeSpeaker (26,534,127 B); SHA256 matches the live models; idempotent skip on live dir |

**Real integration (temp DB, service stopped, Cosmos :8090 live, CUDA Whisper, real Piper synth, real VLM):** Russian audio "Меня зовут Иван. Что ты видишь на камере?" → Whisper translate "My name is Ivan. …" → VLM → RU answer; E2E 4.5 s; person row got voice embedding (256,) and name **Ivan**; event logged with `speaker_id=1`; prompt included the known-unnamed speaker line ("Speaking with someone you have met before") + name hint; real `DescriptionWorker` produced "A man with short, light-colored hair and a beard, looking directly at the camera with" in 1.89 s; return-visit `PresenceLoop._trigger` greeting system prompt contained `Speaking with Ivan (met 2x). You remember them as: …`, spoke Russian via recording TTS, paused/resumed mic once; reopen persisted. `A2_INTEGRATION_OK`.

**A2.5 silent-person re-engagement, greeting rotation + facts memory (Dec 24 2026):** A2's presence trigger was one-shot; the host now rotates greeting focus, asks one short follow-up if nobody answers, and remembers where/why context told to it.

- **Greeting variants / return hint:** `GREETING_VARIANTS` has 3 user prompts (look-focused / space-focused / self-curious); `random.choice` picks one per new-person trigger. A matched return visit uses `RETURN_VISIT_HINT = "You remember them as {look}{name_part}. Pick up naturally. If you still don't know where you are, you may ask."` (look lowercased, `name_part=", named {name}"` if known; fallback "someone you have met before" when no description). Variants go in the VLM user prompt; the system persona stays constant. Follow-up template: `"The person hasn't replied to your previous question ({prev}). Ask a different light question — about them, or something specific you see in the frame. Don't repeat the previous question."` with `prev=_short(last_greeting_en, 10)` (adds `…` when longer than 10 words).

- **State (on `RuntimeState`, under `lock`):** `greeting_finished_at`, `last_utterance_at`, `follow_up_count`, `last_greeting_en`. `PresenceLoop` gets optional `silent_timeout_secs`, `max_follow_ups`, and `clock` (defaults `SILENT_TIMEOUT_SECS=12.0`, `MAX_FOLLOW_UPS=1`, `time.monotonic`).
- **Lifecycle:** greeting/description/name_asked finish → after greeting TTS stops and mic resumes, `greeting_finished_at = clock()` and `last_greeting_en = <greeting EN>`. Each poll (`PRESENCE_POLL_SECS`, 2.5 s) while `triggered` and face is present: if not `pipeline_busy` and `now - max(greeting_finished_at, last_utterance_at or 0) >= SILENT_TIMEOUT_SECS` and `follow_up_count < MAX_FOLLOW_UPS`, fire **one** follow-up. `MAX_FOLLOW_UPS=1` → greeting → 12 s silence → follow-up 1 → stop until the visitor speaks or leaves; `MAX_FOLLOW_UPS=2` gives a second window after another 12 s (not default: risks pestering).
- **Follow-up prompt:** reuses `_generate_and_speak()` (VLM -> optional `tr_en2ru_safe` -> Piper TTS; mic never paused; user `speech_start` interrupts it via `PresenceLoop.interrupt()`) and the same person-aware system prompt; user prompt `FOLLOW_UP_TEMPLATE.format(prev=_short(last_greeting_en, 10))`: *"The person hasn't replied to your previous question ('{prev}'). Ask a different light question — about them, or something specific you see in the frame. Don't repeat the previous question."* Shortening the previous question/answer to ~10 words keeps the prompt bounded while preventing repetition. After it fires: `follow_up_count += 1`, `greeting_finished_at = clock()`, `last_greeting_en = <follow-up EN>` (so a second window avoids repeating the follow-up too). No new models, threads, or pipeline components.
- **Resets:** `process_utterance()` completion (in its `finally`) sets `runtime_state.last_utterance_at = time.monotonic()` and `follow_up_count = 0` — a person who replies before 12 s gets no follow-up at 12 s; after a follow-up, a reply resets the budget for a fresh silent window. Face absent ≥ `PRESENCE_ABSENT_RESET_SECS` (5 s) clears `current_person_id`, `greeting_finished_at`, `last_utterance_at`, `follow_up_count=0`, `last_greeting_en=None`, `triggered=False`. If `pipeline_busy` is set during the silent window (utterance or summary), the follow-up is skipped and fires on the next poll after busy clears. `MAX_FOLLOW_UPS=0` disables follow-ups entirely.
- **Env:** `SILENT_TIMEOUT_SECS` (12.0), `MAX_FOLLOW_UPS` (1; 0 disables), `FACTS_ENABLED` (1; see facts below), exported by `scripts/start_minimal_audio.sh`. Why 12 s: ~2–3 s TTS + time for a person to register the host and decide to answer; 8 s risks cutting off a hesitant speaker, 20 s lets the moment pass.
- **Match-confidence + split size gate (hardening):** face matches with cosine 0.45–0.50 log `[presence] low-confidence face match person=#id cosine=… (threshold 0.45; review)`; matches are not acted on differently, just observable for false-positive review. `MIN_FACE_WIDTH_RATIO`=0.08 is the trigger/greeting gate (`pick_best`); `MATCH_MIN_FACE_WIDTH_RATIO`=0.09 is the match/enroll gate inside `_trigger`: faces 8–9% width still get a greeting as unknown (variant prompt, no person row/voice enrollment), and visits at ≥9% match/enroll. Lowered from 0.15 after 4:3 640×480 daylight frames showed live face ratio 0.095–0.101 and self-cosine 0.83–0.90 between consecutive frames; live restart matched person #24 met=3 without a new row. This keeps greetings available at ~1.5 m while preventing low-quality distant embeddings from creating duplicate rows. `MicRecorder.pause_if_quiet()` atomically checks `speech_active` under the same lock `vad_loop` uses to mark speech, then pauses; presence trigger/follow-up pre-check and re-check, logging `[presence] skipped: vad_speaking … (pre-check|re-check)` under `AUDIO_DEBUG=1`.
- **VAD chunk alignment (before → after, Dec 24 2026):** old code used `VADConfig()` default `chunk_ms=30` while `MicRecorder(chunk_ms=32)` / Silero feed **512 samples = 32 ms** chunks. Actual runtime values before: silence_chunks=int(500/30)=16 chunks → **512 ms**; lookback_chunks=int(250/30)=8 chunks → **256 ms**; max_chunks=int(15000/30)=500 chunks → **16.0 s**; `dur_s = chunks*30ms` underestimated durations by **6.25%** (live log showed VAD `dur=1.20s` vs STT `dur=1.28s` for 40 chunks). After `VADConfig(chunk_ms=32)`: silence 15 chunks → 480 ms, lookback 7 chunks → 224 ms, max 468 chunks → 14.98 s, duration exact 32 ms/chunk. (Silero input stays 512 samples regardless; only chunk-count arithmetic changed.)
- **Tests:** `test_presence.py` now 25/25 PASS — follow-up timing/reset/MAX=1/MAX=0/busy-skip cases, previous-question injection, 3-variant new-person greeting, return-visit hint, banned-word guard across persona/variants/templates/extraction prompts, repeated new-person thread-leak check; `test_memory.py` checks utterance reset + facts; see rows below.
- **Real-VLM checks:** `A25_INTEGRATION_OK` (earlier bundle: greeting → +12.1 s → one follow-up, RU TTS, mic pause/resume ×2, no second follow-up) and `A25B_INTEGRATION_OK` (new bundle: real STT/VLM extracted fact "This is in the art gallery" with source_event_id, next prompt included the fact line; new-person greeting prompt was one of the 3 variants; follow-up prompt contained the shortened previous greeting; return visit used `You remember them as <look>, named Alexander...` with the fact in the system prompt).
- **Memory impact:** no new models/threads; fact extraction is one small text-only VLM call on gated utterances after the response is already sent.

**Facts memory (context told to the host):**
- Schema: `facts(id INTEGER PRIMARY KEY AUTOINCREMENT, text TEXT NOT NULL, source_event_id INTEGER, first_seen REAL NOT NULL, last_confirmed REAL)` + `idx_facts_first_seen`; `CREATE TABLE IF NOT EXISTS` migration in init.
- API: `add_fact(text, source_event_id)` dedupes by normalized text (case-fold, punctuation stripped, whitespace collapsed) with token overlap (intersection / smaller token set) **≥0.8** → updates `last_confirmed` on the existing row (keeps original `source_event_id`) instead of inserting; empty text returns 0. `get_facts(limit=3)` returns most recently confirmed first; `list_facts()` includes metadata; `purge_facts() -> int`; `purge_unnamed()` never touches facts; `purge()` (all) also clears facts; `stats()["facts"]`.
- Extraction hook: after logging the event and learning a name, `learn_context_fact()` checks `FACTS_ENABLED` and `_CONTEXT_TRIGGER` on the English transcript (`this is / you're in / you are in / welcome to / it's a / it's the / this place / we're in / we are in / here is / here's`). Only then does it call the small VLM prompt `"Person: …\n\nDid the person state where they are or what this place is? Reply with that fact as one short sentence, or 'none'."` (`max_tokens=32`, temp 0, text-only). **Why the deterministic fallback exists:** the real Cosmos VLM occasionally answers `none` for clear statements like "This is a gallery" / "This is an art gallery" (observed in direct tests and A25B integration), so VLM extraction is best-effort and the safety net is a narrow deterministic fallback that keeps clear place statements matching `this is / we are in / welcome to / here is …` with a place word (e.g. "This is a gallery"), rejecting vague ones like "It's a nice day". No call on non-trigger utterances. Cost ~2.5 s TTFT only on phrases containing a trigger, after the response is sent; the fact is visible on the next prompt build (next turn or return visit).
- Prompt injection: after the speaker lines, up to 3 facts → `"Things you've been told about yourself: " + " ".join(facts)`, clamped to `FACTS_MAX_TOKENS=25`. With `FACTS_ENABLED=0` both extraction and injection are disabled and the prompt is byte-identical to the no-facts prompt (tested).
- CLI: `python3 -m app.memory --facts`, `--facts-add "this is an art space"` (manual seed; near-duplicates confirm existing row), `--facts-purge --yes`; `--merge-person KEEP DROP --yes` (auto-backup `<db>.pre-merge.bak`, fill-only-NULL, moves events, deletes DROP); `--purge --yes` clears everything including facts; `--purge --unnamed --yes` leaves facts alone.

**Voice-only return-visit validation (Dec 24 2026):** with person #1 (Alexander) already enrolled from a live utterance, a 60 s concurrent mic tap (`parecord` on the raw USB source while the service ran) captured the real user's return speech; no face data was used for the embedding comparison. `VoiceEmbedder` embeddings vs the stored `persons.voice_embedding` (256-d):

| Captured speech | Cosine vs stored Alexander | Matches at 0.55 | Matches at 0.60 |
|---|---|---|---|
| 2.0 s utterance (45.4–47.4 s) | **0.6683** | yes (#1) | yes (#1) |
| 1.8 s live utterance "Hello, what's my name?" (56.8–58.6 s; live service logged it as event 46) | **0.5751** | yes (#1) | **no** |
| 1.2 s sub-segment | 0.5980 | yes | no (0.598 < 0.60) |
| 0.6 s sub-segment | 0.4642 | no | no |

Different speakers (WeSpeaker test wavs) scored −0.05; synthetic chirp vs tone 0.22. The 0.6 default would have missed a real 1.8 s return utterance, so **default lowered to 0.55** (`VOICE_MATCH_THRESHOLD=0.55`, also the default in `find_person_by_voice` and the launcher); `test_memory.py` now asserts a 0.57 cosine matches at default 0.55 but not at explicit 0.60. Note: voice matching is a direct `find_person_by_voice` validation — the live pipeline still identifies by face and only enrolls voice (continuous voice-only identification remains out of scope per the A2 plan).

**During-STT memory (live, Dec 24 2026):** the same 60 s mic-tap window sampled `/proc/meminfo` every 0.1 s (607 samples) while the live service was running with presence + face/voice models loaded and the CUDA STT worker resident. Live service processed "Hello, what's my name?" during the tap (event 46). Measured `MemAvailable`: whole capture minimum **1463.6 MiB**; speech window minimum 1463.6 MiB; after speech end + 3 s (VAD tail + CUDA STT + VLM start) minimum **1474.2 MiB**; pre-speech ~1481 MiB. During-STT available is therefore **~1.44 GiB (1474 MiB)**, comfortably above the 800 MiB gate. Idle soak samples over the same period were 1481–1497 MiB (available fluctuates ~1.45–1.60 GiB with live VLM/TTS/CT2 use). Soak results: see §4 below / `~/soak_a2.log`.

**30-minute A2 presence soak (Dec 24 2026):** unattended `~/soak_a2.sh` sampled the live service every 30 s for 1800 s (57 samples; log `~/soak_a2.log`, 17,149 B) and restarted the chat service at elapsed 615 s / 1226 s / 1682 s (three return-visit/trigger cycles; all `chat_http=200` after 8 s).

| Metric | Min | Avg | Max | First → Last | Notes |
|---|---|---|---|---|---|
| Available memory (MiB) | **1084** | 1407.7 | 1558 | 1485 → 1458 | all 57 samples > 800 MiB gate, even during live use |
| Main process RSS (MB) | 308 | 320.5 | 361 | 311 → 312 | includes ONNX face/voice sessions; no upward trend/leak |
| CUDA STT worker RSS (MB) | 1554 | 1558.1 | 1562 | 1556 → 1556 | stable |
| Piper worker RSS (MB) | 192 | 264.1 | 347 | 253 → 240 | load-dependent |
| llama-server RSS (MB) | 3452 | 3456.0 | 3462 | 3462 → 3459 | stable |
| Main threads | 41 | 42.4 | 48 | 41 → 41 | transient +7 max, returns to baseline (no thread leak) |
| Main fds | 26 | 26.7 | 29 | 26 → 26 | stable |
| Persons / Events | — | — | — | 1 → 3 / 45 → 69 | live use enrolled #2 (Golov) and #3 (unnamed), both with voice embeddings |
| Presence greetings | — | — | — | 1 → 12 | real trigger/return cycles during soak |

Health/errors: `chat_http=200` and `cosmos_http=200` in **all 57 samples**; `log_errors=0` and `oom=0` in all samples (dmesg OOM count 0); no `[presence] loop error`, description error, VLM error, traceback, or duplicate-face warning in the log. The three scheduled restarts loaded the latest code (final process started 05:12:24 on commit `5f02f63`). Live A2.5 re-engagement fired during the soak after the final restart: `[presence] greeting person=#1 ... met=11` then, after the silent window, `[presence] follow-up person=#1 en="Hm, so you're shirtless in this room—any discomfort or just a style choice?…"`; the user replied ("Let's start with the matrix.") which was logged as event 70 with `speaker_id=1` and answered with the Alexander context. No memory/thread/fd growth over 30 min; A2 gates hold at ≥800 MiB, OOM 0, HTTP 200.

**Live trigger-and-return cycle (real service, real camera, real user):**
1. First service start with `ENABLE_PRESENCE=1` (04:34): face detected on the live frame → person #1 created, `name_asked=1`; user spoke live "Hello, my name is Alexander" → event 41 logged with `speaker_id=1`, live name learned as **Alexander**, 256-d voice embedding enrolled; async description stored (trailing connector trimmed to "A man with a shaved head and a mustache, wearing a red flag"). Greeting VLM calls are visible in `journalctl -u cosmos-llama` (~1.9 s each at 512 image tokens).
2. Service restart/return visit (04:36): presence logged `[presence] greeting person=#1 new=False name=Alexander met=2 en="Hello, I see you've stopped in front of me. I notice a red flag with a yellow star…"`; shown system prompt included `Speaking with Alexander (met 2x)` + stored look description; `encounter_count=2`. (Afterward the live user said "Good evening, I'm Dispatcher" → event 42 with `speaker_id=1`, name stayed Alexander because "I'm X" is not in the regex phrase list; VLM fallback only runs for "name/call/имя" attempts — a possible future regex extension.)
3. Live DB after: `--persons` → `#1 name=Alexander encounters=2 face=yes voice=yes look='A man with a shaved head and a mustache,'`; events 41–42 have `speaker_id=1`. Backup of pre-A2 DB: `~/golova-memory.db.pre-a2.bak` (53,248 B).
4. Memory with presence + loaded voice embedder (all resident): available **1608 MiB** (~1.57 GiB), Swap 0B, OOM 0. RSS: llama-server 3452 MB, main chat 313 MB, CUDA STT worker 1567 MB, Piper 246 MB. A 30-min idle soak was not run (live usage started immediately); prior CUDA-STT soak measured 1394–1605 MiB available during live use, and presence adds ~80–100 MB to the main process. All gates (≥800 MiB, OOM 0) hold.

**Revert:** `ENABLE_PRESENCE=0` (or `env ENABLE_PRESENCE=0 bash ~/start_minimal_audio.sh`) returns to VAD-only with no ONNX models loaded; `git revert` removes the feature. Thresholds `FACE_MATCH_THRESHOLD` / `VOICE_MATCH_THRESHOLD` and the persona line are one-line env/tuning knobs.

### Launcher: repo `~/golova/scripts/start_minimal_audio.sh` (wrapper `~/start_minimal_audio.sh` execs it)
```bash
#!/bin/bash
# Golova audio Vision Chat launcher (Russian sandwich + Piper TTS by default).
# Env overrides: ASSISTANT_LANG=en (revert to English), STT_MODEL=base, ENABLE_TTS=0,
#   STT_DEVICE=cpu (revert to CPU Whisper), MEMORY_DB=0, MEMORY_DB=/path.db, ...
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
export VLM_DIRECT_RU="${VLM_DIRECT_RU:-1}"
export CT2_EN_RU_DIR="${CT2_EN_RU_DIR:-$HOME/models/ct2/opus-mt-en-ru}"
export MEMORY_DB="${MEMORY_DB:-$HOME/golova-memory.db}"
export MEMORY_SUMMARY_INTERVAL_SECS="${MEMORY_SUMMARY_INTERVAL_SECS:-3600}"
export STT_DEVICE="${STT_DEVICE:-cuda}"
export STT_COMPUTE="${STT_COMPUTE:-auto}"
# A2: face presence trigger + auto-enrollment (ONNX models in ~/golova/models).
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
export ENABLE_PRESENCE="${ENABLE_PRESENCE:-1}"
export PRESENCE_SUSTAINED_SECS="${PRESENCE_SUSTAINED_SECS:-3.0}"
export PRESENCE_ABSENT_RESET_SECS="${PRESENCE_ABSENT_RESET_SECS:-5.0}"
export PRESENCE_POLL_SECS="${PRESENCE_POLL_SECS:-2.5}"
export SILENT_TIMEOUT_SECS="${SILENT_TIMEOUT_SECS:-12.0}"
export MAX_FOLLOW_UPS="${MAX_FOLLOW_UPS:-1}"
export FACTS_ENABLED="${FACTS_ENABLED:-1}"
export FACE_MATCH_THRESHOLD="${FACE_MATCH_THRESHOLD:-0.42}"
export VOICE_MATCH_THRESHOLD="${VOICE_MATCH_THRESHOLD:-0.55}"
export VOICE_ENROLL_MIN_DURATION="${VOICE_ENROLL_MIN_DURATION:-1.5}"
export MIC_GAIN="${MIC_GAIN:-30.0}"
export MIC_CHANNELS="${MIC_CHANNELS:-2}"
export MIC_DOWNMIX="${MIC_DOWNMIX:-avg}"
export MIC_DELAY_SAMPLES="${MIC_DELAY_SAMPLES:-0}"
export AEC_CHANNELS="${AEC_CHANNELS:-2}"
export AEC_ENABLED="${AEC_ENABLED:-1}"
export I2S_SINK_VOLUME="${I2S_SINK_VOLUME:-50}"
export AEC_QUANTUM="${AEC_QUANTUM:-480}"
export ENABLE_THINKING_FILLER="${ENABLE_THINKING_FILLER:-1}"
export THINKING_FILLER_VOLUME="${THINKING_FILLER_VOLUME:-0.4}"
export BARGE_IN_ENABLED="${BARGE_IN_ENABLED:-1}"
# I2S setup -> detect platform-sound source/sink via pactl, unload stale + load FRESH module-echo-cancel
# ~/.config/pipewire/pipewire.conf.d/99-golova-aec.conf; TTS_SINK=echo-cancel-sink (module feeds physical sink_master).
# Exports MIC_SOURCE=i2s_aec_source (AEC on) or raw I2S source (AEC off / fallback); sets quantum 480 + sink volume 50%.
exec python3 run_web_vision_chat_audio.py --port 8092 "$@"
```

### Start / restart

The chat runs as the `golova-audio.service` systemd unit (installed Dec 25 2026; auto-starts at boot after the user PipeWire session and Cosmos :8090 are up; Restart=on-failure):
```bash
sudo systemctl status|start|stop|restart golova-audio
sudo systemctl stop golova-audio      # pkill alone no longer keeps it down (auto-restart in 10 s)
tail -20 ~/run_web_vision_chat_audio.log; journalctl -u golova-audio
```
One-time install: `sudo cp ~/golova/deploy/golova-audio.service /etc/systemd/system/ && sudo systemctl daemon-reload && sudo systemctl enable golova-audio && sudo loginctl enable-linger enochroot`. Env overrides via `/etc/systemd/system/golova-audio.service.d/override.conf` (`[Service]` + `Environment=AUDIO_DEBUG=1` etc.).

Legacy manual/dev start (stop the unit first):
```bash
setsid nohup bash ~/start_minimal_audio.sh >> ~/run_web_vision_chat_audio.log 2>&1 < /dev/null &
# startup takes ~8-12 s (STT load + translate warmup + Piper load)
curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:8092/   # -> 200
```

### Environment variables (config surface)
| Variable | Default | Meaning |
|---|---|---|
| `ASSISTANT_LANG` | `en` in script, launcher sets `ru` | `ru` enables Russian mode + ru-STT + TTS defaults |
| `VLM_DIRECT_RU` | `1` (launcher) | `1` = direct Russian (STT transcribe, VLM asked/answered in Russian, no CT2; Qwen3-VL-2B default); `0` = Cosmos + CT2 en->ru sandwich (pair with `scripts/switch_vlm.sh cosmos`) |
| `VLM_REPEAT_PENALTY` | `1.0` in launcher; switch drop-in sets `1.05` for qwen/qwen3vl/cosmos, `1.0` for qwen35/qwen35-4b, `1.1` for lfm3 | llama.cpp `repeat_penalty` for VLM chat completions (`app/llm.py` default 1.05); 1.05 stops Qwen3-VL-2B repetition loops without penalising repeated names (1.15 corrupted «Александр» → «Альберт»); Qwen3.5 GDN uses 1.0; 0 disables |
| @@TOOLS_ENABLED@@ | 1 | @@0@@ disables model tools/tool loop |
| @@TOOL_LOOP_MAX@@ | 3 | tool rounds before forced final answer |
| @@CONVERSATION_MAX_TURNS@@ / @@CONVERSATION_MAX_TOKENS@@ | 6 / 1500 | chat history trim budget; system+tools prefix stays stable |
| @@VLM_TEMPERATURE@@ / @@VLM_TOP_K@@ / @@VLM_TOP_P@@ / @@VLM_MIN_P@@ | lfm3 drop-in 0.1/50/1.0/0.0 | sampling overrides applied to OpenAI requests |
| `VLM_FEW_SHOT` | `1` | passes `HOST_FEW_SHOT_RU` as `few_shot` chat messages on direct-RU / presence greeting/follow-up calls; `0` disables examples for A/B |
| `STT_MODEL` | `small` (ru) / `base.en` (en) | faster-whisper model id (multilingual required for ru / translate) |
| `STT_LANG` | `ru` (ru) / `en` (en) | Whisper source language |
| `STT_DEVICE` | launcher sets `cuda` | `cuda` = resident CUDA Whisper worker, `cpu` = in-process CPU path (revert) |
| `STT_BACKEND` | tinyasr (ru direct) / faster-whisper (en, translate) | `auto` picks tinyasr for ru, faster-whisper otherwise; tinyasr failure falls back to faster-whisper |
| `TINYASR_LIB` / `TINYASR_MODEL_DIR` / `TINYASR_MODEL_FILE` / `TINYASR_VAD_FILE` / `TINYASR_PARA_FILE` | /opt/tinyasr/libtinyasr.so / ~/models/tinyasr / en-ru-uk.tzf / silero_vad.onnx / tinypar.tpar | tinyasr library + model/VAD/paragraph paths |
| `TINYASR_BEAM` / `TINYASR_THREADS` | 4 / 4 | tinyasr second-pass beam width (1 faster greedy) / threads |
| `STT_COMPUTE` | `auto` → `float16` on cuda / `int8` on cpu | CTranslate2 compute type |
| `STT_COMPUTE_TYPE` | unset | legacy alias used only if `STT_COMPUTE` is unset/`auto` |
| `STT_CUDA_SITE` | `~/golova-cuda/ct2` | isolated CUDA CTranslate2 directory used by the worker |
| `STT_NO_SPEECH_THRESHOLD` | `0.6` | faster-whisper no-speech cutoff (raised 0.1 -> 0.6; 0.1 discarded quiet valid short speech as no-speech) in `app/stt.py` and `app/stt_cuda_worker.py`; 0.1 reverts |
| `CT2_EN_RU_DIR` | `~/models/ct2/opus-mt-en-ru` | en->ru CT2 model directory |
| `CT2_INTRA_THREADS` | `2` | CTranslate2 CPU threads for translator |
| `ENABLE_TTS` | `0` (launcher: `1` in ru) | enable Piper TTS playback |
| `PIPER_VOICE` | `ru_RU-dmitri-medium` | voice name in `voices/` without `.onnx` |
| `TTS_SINK` | `echo-cancel-sink` (launcher, AEC active) / `alsa_output.platform-sound.analog-stereo` (AEC off) | `paplay --device=<sink>` target; with AEC active `echo-cancel-sink` is the module virtual sink that feeds physical `sink_master`; pinned at startup overrides UI speaker selector |
| `MEMORY_DB` | `~/golova-memory.db` (set by launcher) | SQLite memory path; `0`/`off` disables memory entirely (revertible) |
| `MEMORY_SUMMARY_INTERVAL_SECS` | `3600` | rolling day-summary job interval (seconds) |
| `ENABLE_PRESENCE` | `1` | start A2 `PresenceLoop`; `0` reverts to VAD-only (no ONNX models loaded) |
| `PRESENCE_SUSTAINED_SECS` | `3.0` | sustained face duration before greeting |
| `PRESENCE_ABSENT_RESET_SECS` | `5.0` | face-absent duration before reset / next visitor |
| `PRESENCE_POLL_SECS` | `2.5` | presence camera poll cadence |
| `SILENT_TIMEOUT_SECS` | `12.0` | silence (from last system speech or user utterance) before re-engagement follow-up |
| `MAX_FOLLOW_UPS` | `1` | follow-up attempts per presence (0 disables; 1 = one retry, then stop until they speak or leave) |
| `PRESENCE_CONVERSATION_HOLD_SECS` | `20.0` | no new unsolicited greeting within this many seconds after any host/user turn (survives face-absent resets; logged as `presence skipped: conversation_hold` under AUDIO_DEBUG) |
| `FACTS_ENABLED` | `1` | extract/store context facts from triggered statements and inject up to 3 into prompts; `0` disables extraction + injection (clean revert) |
| `FACE_MATCH_THRESHOLD` | `0.42` | cosine similarity for matching a face embedding (lowered 0.5 → 0.45 → 0.42 after live C525 same-person matches 0.485 and 0.448); camera-dependent — after C525→IMX219 swap same-person scored 0.3468, so re-enroll with `--clear-face` + merge instead of lowering |
| `MIN_FACE_WIDTH_RATIO` | `0.08` | minimum face bbox width / frame width for `pick_best` (presence trigger/greeting gate) |
| `MATCH_MIN_FACE_WIDTH_RATIO` | `0.09` | minimum face width / frame width before face match/enrollment (4:3 640×480 live ratio 0.095–0.101; smaller faces greet as unknown, no new row) |
| `VOICE_MATCH_THRESHOLD` | `0.55` | cosine similarity for matching a voice embedding (real return utterances 0.575–0.668; different speakers ~−0.05) |
| `VOICE_ENROLL_MIN_DURATION` | `1.5` | minimum utterance duration for voice enrollment (seconds) |
| `GOLOVA_MODELS_DIR` | `~/golova/models` | root directory for A2 ONNX models |
| `FACE_DETECTOR_MODEL`, `FACE_EMBEDDER_MODEL`, `VOICE_EMBEDDER_MODEL` | `models/face/…`, `models/voice/…` | optional per-model path overrides |
| `PYTHONUNBUFFERED` | `1` (launcher) | unbuffered stdout so presence logs flush immediately |
| `AUDIO_DEBUG` | unset (off) | `1` logs boundary diagnostics `[audio] …`: VAD speech_start/end/reject, STT duration/text/empty, filter decisions, barge-in; mic pause/resume no longer occurs per turn |
| `AEC_ENABLED` | `1` (launcher) | `1` = launcher unloads stale i2s AEC modules and loads a **fresh** WebRTC `module-echo-cancel` every service start (`i2s_aec_source`; exact args; native PipeWire fallback config), exports `MIC_SOURCE=i2s_aec_source` and `TTS_SINK=echo-cancel-sink`; default. `0` = unload module, raw I2S source + physical sink (self-echo) |
| `I2S_SINK_VOLUME` | `50` | physical I2S sink volume set by launcher at startup; 50% avoids the MAX98357A/speaker high-level nonlinearity (2nd harmonic -26 dB at 50% vs -16 dB at 90%); UI slider still changes it live |
| `AEC_QUANTUM` | `480` | PipeWire `clock.force-quantum` samples applied by launcher when AEC active; 480 (10 ms) keeps echo-cancel playback clean (440 Hz monitor: 2nd harmonic -137 dB at 480 vs -9 dB at 512 and -10 dB at 1024); `0` disables |
| `I2S_KEEPALIVE` | `1` | keeps the I2S sink permanently RUNNING via a silent `paplay --raw /dev/zero` stream: playback suspend/resume transitions intermittently orphaned the long-lived capture stream (mic/VAD silently idle until the next graph event or restart; live Dec 25 2026), and `MicRecorder` now also has a 5 s stall watchdog that restarts `parecord` automatically (`[audio] mic stall` under `AUDIO_DEBUG=1`); `0` disables the keep-alive |
| `MIC_BACKEND` | `alsa` | `alsa` = native hw S32 capture + software band-pass decimation (default; plughw lies about format/rate, PipeWire streams trickle); `pipewire` = legacy parecord route (forced when `AEC_ENABLED=1`) |
| `MIC_SOURCE` | derived by launcher | (pipewire backend only) highest-precedence capture source for `resolve_mic_input()`; empty/unset falls through to `i2s_mic` → USB Audio → `platform-sound` |
| `ENABLE_THINKING_FILLER` | `1` | pre-synthesize/cache the ~30 s vowel-cycle filler "Ааа… Ооо… Ууу… Ыыы" ×2 (`~/golova/cache/thinking_filler.wav`, looped whole; regenerated if missing or voice/text changed) and loop via `paplay` on `TTS_SINK` during THINKING; `0` disables |
| `THINKING_FILLER_VOLUME` | `0.4` | filler amplitude scale clamped to 0.35–0.45 |
| `BARGE_IN_ENABLED` | `1` | speech during THINKING/SPEAKING cancels filler/TTS/streaming, sends `done{"interrupted": true}` with partial text and listens for the new utterance; `0` disables VAD barge-in |
| `MIC_GAIN` | `30.0` (launcher) | software capture pre-gain with tanh soft limiter; INMP441 raw speech ~0.0002-0.0003 rms needs ~30× (measured peaks ≤0.03 at 20× → ≤0.045 at 30×); PipeWire `--channels=1` downmix is (L+R)/2 (-6 dB) and ch1=0, so effective left gain is ~10×; normal-distance RMS ~0.004-0.006; clipping check at 20: loud ~3 s speech at ~20 cm must give `np.abs(wave).max() < 0.95` (target < 0.9), else back off to 15; do not exceed 25 without re-measuring; USB webcam mic can use 3.0; constant gain cancels in WeSpeaker fbank CMN |
| `I2S_AUDIO` | `1` | runs `scripts/setup_i2s_audio.sh` at launcher start (APE/I2S2 route + active source/sink); `0` disables automatic setup |
| `MIC_HINT` | unset | optional ALSA/PipeWire capture hint used by `resolve_mic_input()` after `MIC_SOURCE`; default order `MIC_SOURCE` -> `i2s_mic` -> USB Audio -> APE/platform-sound -> default PipeWire source |
| `MIC_PA_HINT` | unset | optional PipeWire source hint paired with `MIC_HINT` when ALSA and PipeWire names differ |
| `CAMERA_SOURCE` | `auto` | `auto` = CSI GStreamer then USB/V4L2; `csi`/`gst`/`imx219` forces CSI; `usb`/`v4l2` reverts to USB webcam |
| `CAMERA_SENSOR_ID` | `0` | Argus sensor index (0 for the single IMX219 even on physical CAM1 with IMX219-C overlay; 1 only with multi-camera/dual overlay enumeration) |
| `CAMERA_CAPTURE_WIDTH` / `CAMERA_CAPTURE_HEIGHT` | `1920` / `1080` | CSI capture size (mode 2 @30 fps, 16:9 full lens view; VIC scales to 640×360 BGRx) |
| `CAMERA_SENSOR_FPS` | `30` | CSI capture framerate (1920×1080 mode is 30 fps; 1280×720 mode is 60 fps) |
| `CAMERA_SENSOR_MODE` | unset | optional `nvarguscamerasrc sensor_mode=` override |
| `CAMERA_PIPELINE` | unset | optional full GStreamer pipeline override (must end in `appsink drop=true max-buffers=1`) |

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
| `summaries` | rolling daily summaries: `ts_start` (local midnight), `ts_end`, `scope='day'`, `text` (Russian, ≤50 words, generated directly), `text_ru` (empty for new rows; legacy EN→RU translation) |
| `persons` | A2 visitors: `id` (INTEGER AUTOINCREMENT), `name`, `look_description`, `face_embedding` (512-d float32 BLOB), `voice_embedding` (256-d float32 BLOB), `first_seen`, `last_seen`, `encounter_count`, `name_asked`; index `idx_persons_last_seen`. Legacy unused `persons(id TEXT, name, last_seen, notes)` is dropped/recreated on init. `schema_meta` records embedding dims. |
| `schema_meta` | key/value metadata (e.g. `face_embedding_dim=512`, `voice_embedding_dim=256`) |
| `facts` | context facts told to the host: `id`, `text`, `source_event_id`, `first_seen`, `last_confirmed`; index `idx_facts_first_seen`; dedupe token overlap ≥0.8 refreshes `last_confirmed` |

How it works:
- **Logging:** `process_utterance()` writes one event after the answer is sent (EN transcript + EN/RU answers).
- **Hourly summary:** a background `SummaryWorker` thread runs every `MEMORY_SUMMARY_INTERVAL_SECS` (default 3600 s), waits while an utterance is being processed, sends the previous summary + new events (Russian fields preferred, text only, no image) to the VLM with `max_tokens=120`, `temperature=0.2`; the Russian prompt asks for a Russian summary (≤50 words), which is saved directly into `text` with no CT2 translation (`text_ru` left empty for new rows). No new events -> no VLM call.
- **Prompt injection (recall-gated):** in `fresh`/`returning` mode the system prompt is only persona (≤120 tok) + minimal speaker line (`Собеседник: …`, ≤40 tok) — no summary, events, facts or look_description. `recall` mode injects persona + today's summary (≤95 tok) + yesterday's summary (≤45 tok) + top-3 earlier events before today (≤75 tok) + full speaker context (≤40 tok) + optional name hint (≤15 tok) + facts line (≤25 tok). Speaker branches in recall: unknown ("Speaking with someone you have not met before."), known unnamed ("Speaking with someone you have met before (met Nx)." + look description + name hint if `name_asked < 2`), named ("Speaking with {name} (met Nx)." + look description). Facts line: "Things you've been told about yourself: …" from the 3 most recently confirmed facts when FACTS_ENABLED=1. Raw history is never replayed. `build_prompt()` clamps to ≤**440 tokens** (4 chars/token estimate) and logs `[mem] prompt over budget` instead of asserting; measured worst-case recall: unknown 382, known unnamed 389, known unnamed + facts 414, named + facts 396; per-mode Russian: fresh 115, returning 115, recall 228. **440 is a ceiling/guard:** re-measure before adding any prompt line. The service logs the first 200 chars of the injected memory context.
- **CLI:** `python3 -m app.memory --stats --events 5`, `--persons [--unnamed]`, `--clear-voice ID ...` (clears voice embedding(s) so they re-enroll on the current mic; auto-backup `<db>.pre-clear-voice.bak`), `--clear-face ID ...` (clears face embedding(s) so the person can re-enroll fresh on the current camera; auto-backup `<db>.pre-clear-face.bak`), `--facts`, `--facts-add "this is an art space"`, `--facts-purge --yes` (auto-backup `<db>.pre-purge.bak`), `--merge-person KEEP DROP --yes` (auto-backup `<db>.pre-merge.bak`; fills only NULL fields on KEEP; preserves existing KEEP fields; repoints events; deletes DROP; requires `--yes`), `--summarize` (one manual summary run via VLM), `--purge --yes` (auto-backup `<db>.pre-purge.bak`; delete all memory incl. facts), `--purge --unnamed --yes` (auto-backup `<db>.pre-purge.bak`; delete only NULL-name persons and their events; requires `--yes`; facts untouched).
- **WAL checkpoint:** `MemoryStore` sets explicit `PRAGMA wal_autocheckpoint=1000` and `PRAGMA journal_size_limit=4194304`; `checkpoint()` runs `PRAGMA wal_checkpoint(TRUNCATE)` and is called on service startup (`open_memory_from_env`), on `close()`, and after each hourly summary tick in `SummaryWorker`. Measured: live WAL 222,512 bytes before restart → 0 bytes after startup checkpoint (DB 40 KB); `test_wal_checkpoint` confirms 210,152 → 0 bytes with all 20 events preserved after reopen.
- **Disable / revert:** `MEMORY_DB=0` (or `off`) skips opening the DB; the prompt stays byte-identical to the pre-memory persona.

### A1 verification (Dec 24 2026)

| Check | Result |
|---|---|
| `python3 scripts/test_memory.py` (offline: persistence, summarize/merge, prompt budget, worker busy-skip, `process_utterance` logging with/without memory, env switch; later additions: `wal_checkpoint` + A2 persons schema/CRUD/purge/prompt branches/voice enrollment/name + facts schema/dedupe/purge/prompt injection/gated extraction/fallback + is_meaningful filter + merge_person + mic gain + Option A persona/few-shot/recall-gated prompt/repeat penalty/thinking-leak guard) | 8/8 PASS at A1 (now 36/36) |
| `python3 scripts/smoke_test.py` (adds `memory_sqlite` check) | 5/5 PASS |
| Integration via real Cosmos VLM + live camera frame (temp DB) | answer 3.68 s logged with EN transcript + EN/RU answers; summary generated in 0.81 s (now generated directly in Russian, no CT2 translation); next-day prompt contained `Yesterday: …` + earlier moments |
| Service restart with memory (cold start HTTP 200 ~10 s) | startup log `[mem] db=/home/enochroot/golova-memory.db events=0 summaries=0 persons=0`, `summary job every 3600s`; 2.0 GiB available, Swap 0B, OOM 0 |

Note: synthetic TTS playback through the speakers cannot serve as a live mic test while WebRTC AEC is enabled — the echo canceller cancels speaker output in `i2s_aec_source` by design (raw mic also barely couples to the speaker). Live `/ws` voice checks still need a real voice; `process_utterance` was validated directly against the real VLM/camera. With AEC enabled, TTS-only playback on the AEC source stays near the noise floor and does not trigger VAD, while speech over TTS survives and triggers VAD (verified live).

### Low-risk tail items (Dec 24 2026)

- **SQLite WAL checkpointing** — see Memory System above: `PRAGMA wal_autocheckpoint=1000` is active and explicit, `journal_size_limit=4 MB`, and `PRAGMA wal_checkpoint(TRUNCATE)` runs on service startup, `close()`, and every hourly summary tick. Verified live WAL 222,512 B → 0 B after restart; test added (`scripts/test_memory.py` now 19 cases after A2/A2.5/audio hardening).
- **Camera JPEG quality q80 → q70** — both `run_web_vision_chat_audio.py` and `run_web_vision_chat_minimal.py` now open `Camera(..., jpeg_quality=70)`. Measured on live WS frames: avg JPEG 36,992 → **27,344 bytes** (−26.1%, median 36,883 → 27,406; 22 frames each), reducing WS/host decode bandwidth and JPEG encode CPU with no visible change to VLM inputs. Revert: set `jpeg_quality=80` in the two `Camera(...)` calls.
- **Service restart with both changes:** HTTP 200 after 9 s, `Config: lang=ru ru_mode=True stt=small/cuda/float16 ... tts=True memory=True`, chat/Cosmos 200, available ~1.69 GiB, Swap 0B, OOM 0.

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
| Live pipeline: STT -> UI first token / first audio | first sentence ~3.5-3.8 s after VLM start (overlaps VLM); total audio still includes VLM + speech playback; single-sentence answers start TTS right after VLM (see §4 streaming benchmark) |

### Dependencies installed on the Jetson
```bash
apt-get install -y zram-tools pulseaudio-utils
apt-get install -y libcudnn9-cuda-13       # 9.20.0.46-1 from repo.download.nvidia.com/jetson/common r39.2 main
pip install --break-system-packages faster-whisper sentencepiece piper-tts
# earlier: onnxruntime opencv-python-headless fastapi "uvicorn[standard]" websockets wsproto
```
No torch/transformers were installed (CT2 model is a pre-converted HF repo; conversion on the Jetson avoided).

CTranslate2 layout (important — do not mix these up):
- **Main Python env:** `ctranslate2==4.9.4` (CPU, from `requirements.txt`) for `app/translate.py` and `STT_DEVICE=cpu`.
- **Isolated CUDA wheel:** `ctranslate2 4.8.1+reachy.jp72.cu132.sm87` extracted to `~/golova-cuda/ct2` (not site-packages; this wheel has **no CPU backend**). Used only by `app/stt_cuda_worker.py` via `PYTHONPATH`.
- `/etc/ld.so.conf.d/cuda-13-2.conf` → `/usr/local/cuda-13.2/targets/sbsa-linux/lib` (provides `libcudart.so.13`, `libcublas.so.13`).
- CPU package backup before CUDA experiments: `~/backups/ctranslate2-4.9.4-cpu.tgz`.
- Reproduce the CUDA setup: `bash scripts/setup_cuda_stt.sh` (verify with `bash scripts/setup_cuda_stt.sh --check`).

### Phase B0+B — CUDA Whisper (validated Dec 24 2026)

**Reality on this device:** JetPack 7.2 = L4T 39.2, **CUDA 13.2**, Orin sm_87 (the plan assumed CUDA 12.6). The working CUDA-enabled CTranslate2 wheel is republished by NVIDIA-AI-IOT from the legacy repo release `native-jp72-cu132-py312-sm87-r1`:

- Wheel: `ctranslate2-4.8.1+reachy.jp72.cu132.sm87-cp312-cp312-linux_aarch64.whl` (17,999,182 bytes, SHA256 `cd553ca1932127d16e4c2d2e38599b2e70a2a4ee8b7d06b1ec0eb37a1d38185a`, cached in `~/wheels/`)
- URL: `https://github.com/NVIDIA-AI-IOT/reachy-mini-jetson-assistant/releases/download/native-jp72-cu132-py312-sm87-r1/ctranslate2-4.8.1%2Breachy.jp72.cu132.sm87-cp312-cp312-linux_aarch64.whl`
- Runtime: `apt-get install libcudnn9-cuda-13` → 9.20.0.46-1 from `repo.download.nvidia.com/jetson/common r39.2 main`; `/etc/ld.so.conf.d/cuda-13-2.conf` → `/usr/local/cuda-13.2/targets/sbsa-linux/lib` (then `sudo ldconfig`) supplies `libcudart.so.13`, `libcublas.so.13`.

**Critical discovery:** this CUDA wheel is built **without the CPU backend** (`get_supported_compute_types("cpu") == {"float32"}`; `no SGEMM backend on CPU`). Installing it into site-packages broke the en→ru CT2 translator (`ValueError: Requested int8 compute type ...`) and CPU STT fallback. Fix — keep both runtimes isolated:

- **Main site-packages:** CPU `ctranslate2==4.9.4` (backup `~/backups/ctranslate2-4.9.4-cpu.tgz`) serves `app/translate.py` and `STT_DEVICE=cpu`.
- **`~/golova-cuda/ct2`:** extracted CUDA wheel (never installed); `app/stt.py` spawns a resident worker `app/stt_cuda_worker.py` with `PYTHONPATH=~/golova-cuda/ct2`. JSON-lines protocol: `init` → `transcribe` (audio as float32 base64) → `shutdown`. Logs go to stderr; stdout is protocol-only.
- `STT_DEVICE=cuda` (launcher default after validation) → CUDA worker; if the site is missing, init fails, or cuDNN/CUDA is unavailable, `STT.load()` falls back to in-process CPU int8. `STT_DEVICE=cpu` bypasses the worker entirely (revert without package changes).
- `STT_COMPUTE=auto` → `float16` on cuda, `int8` on cpu; legacy `STT_COMPUTE_TYPE` is honored only when `STT_COMPUTE` is unset/auto.
- Reproduce/check: `bash scripts/setup_cuda_stt.sh` / `--check`.

**Validation results (no swap, zram disabled):**

| Check | Result |
|---|---|
| `scripts/test_stt_config.py` | PASS (defaults cpu/int8, cuda→float16, explicit args, legacy alias, bogus device → cpu warning) |
| Direct CUDA benchmark (Piper 3.27 s RU utterance, `small/float16`, task=translate) | load 2.32 s, warmup 1.10 s + translate 0.45 s, 5 runs **0.524–0.549 s, median 0.528 s**; transcript "Have a great day today, tell me what you see on camera."; ~1.40 GiB available during; 0 OOM |
| Worker CUDA benchmark (3.37 s RU utterance) | load 2.33 s (worker pid), warmup 0.92/0.46 s, 5 runs **0.543–0.572 s, median 0.555 s**; transcript "Today is a wonderful day. Tell me what you see on the camera."; translator en→ru worked concurrently; ~1.28 GiB available; 0 OOM |
| `scripts/smoke_test.py` | `STT_DEVICE=cpu`: 5/5 PASS (stt small/cpu/int8 7.13 s incl. load); `STT_DEVICE=cuda`: 5/5 PASS (stt small/cuda/float16 5.06 s incl. load) |
| Real E2E (CUDA worker → camera → Cosmos → CPU CT2 → memory, temp DB) | total **5.92 s** (STT **0.51 s**, VLM 4.15 s, translate 1.25 s); Russian Cyrillic answer, EN != RU, event logged; ~1.14 GiB available during; 0 OOM |
| Service restart (`STT_DEVICE=cuda`, managed Cosmos `-c 4096`) | HTTP 200 after 8 s; `Config: lang=ru ru_mode=True stt=small/cuda/float16 stt_lang=ru tts=True memory=True`; worker + Piper + parecord running; WS frames and `info` config reported |
| Stability run (soak stopped early at user request after 11 × 30 s samples ≈ 5.5 min; WS checks at samples 1 and 11) | chat=200 and cosmos=200 in all 11 samples; WS frames OK both checks; available **1394–1605 MiB** (avg 1475); worker RSS 1524–1539 MB; 0 OOM. Live use during the run: **17 real utterances** logged in `~/golova-memory.db` (Russian speech → CUDA STT → VLM → Russian answers) with no pipeline errors. A full 30-min soak was not run. |

**Memory note:** with the old unmanaged 8192-context `llama-server` (RSS 4.09 GB) plus the CUDA worker (RSS 1.54 GB), available memory was only 839–858 MiB — too close to the 800 MiB gate. The service unit was switched to `-c 4096` and the old manual process replaced by the systemd unit (RSS ~3.7 GB), restoring ~1.5–1.9 GiB available.

**Reverting CUDA Whisper:** start with `STT_DEVICE=cpu` (e.g. `setsid nohup env STT_DEVICE=cpu bash ~/start_minimal_audio.sh ...`) or set the launcher default back to `cpu`. Nothing in site-packages needs to change. To remove the CUDA support files: delete `~/golova-cuda/ct2` (and optionally `libcudnn9-cuda-13` / `/etc/ld.so.conf.d/cuda-13-2.conf`).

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
With A2 presence (face models loaded + lazy WeSpeaker voice embedder loaded), all resident:
Mem: 7.3Gi total, ~5.7-6.0Gi used, ~1.4-1.6Gi available (30-min soak: min 1084 / avg 1408 / max 1558 MiB; idle 1608 MiB)
Swap: 0B (zram disabled)
```
Process RSS (A2 live): `llama-server` 3452 MB (`-ngl 999 -c 4096 --image-min-tokens 512`), CUDA STT worker `stt_cuda_worker.py` 1567 MB, Piper worker 246 MB, audio chat main process 313 MB (now includes UltraFace + InsightFace ONNX sessions + lazily loaded WeSpeaker ResNet34; ~80-100 MB more than pre-A2), CPU CT2 translator loads lazily (~0.3-0.4 GB on first translation). Earlier pre-A2 idle with CUDA worker + Cosmos was ~1.5-1.9 GiB available.

**Memory gates after each phase:** available >= 800 MiB, `curl :8090/health` = 200, no real OOM-killer entries in `dmesg` (the boot line about `systemd-oomd.socket` being skipped is not an OOM event). All passed.

**If pressure appears:** keep `STT_DEVICE=cpu` (frees ~1.5 GB but STT ~3.5 s), `STT_MODEL=base`, or `ENABLE_TTS=0`. Cosmos is already at `-c 4096`; do not go below without testing image tokens.

---

## 6. Key Files on the Jetson

| File | Purpose |
|------|---------|
| `~/golova/` | **Project git repo** (self-contained, remote `https://github.com/schrab/golova.git`) |
| `~/golova/run_web_vision_chat_minimal.py` | Vision-only Web Vision Chat (8091) |
| `~/golova/run_web_vision_chat_audio.py` | Audio Web Vision Chat with Russian sandwich + TTS (8092) |
| `~/golova/app/` | Needed app modules (`audio`, `camera`, `config`, `llm`, `pipeline`, `stt`, `web`, `translate`, `piper_tts_client`, `piper_worker`) |
| `~/golova/app/translate.py` | Inline CT2 en->ru translator (`tr_en2ru`, `tr_en2ru_safe`) — used only by the dormant sandwich path (`VLM_DIRECT_RU=0`); the Russian summarizer no longer calls it |
| `~/golova/app/streaming.py` | Incremental sentence splitter + streaming translator/TTS pipeline (`SentenceStream`, `StreamingRuPipeline`) |
| `~/golova/static/index.html` | Golova Web UI (header branding, camera + resources, mute/speaker controls, system panel, chat; no face-tracking panel/overlay or pipeline-stage chips) |
| `~/golova/app/web.py` | FastAPI `/` + `/stats` + `/ws` server, `Broadcaster`, `SystemStats` (CPU/RAM/GPU/platform), info/speaker/VAD getters |
| `~/golova/app/camera.py` | Camera: CSI IMX219 via `nvarguscamerasrc`/GStreamer (`CAMERA_SOURCE=auto|csi|usb`), 640×360 aspect-preserving widescreen output, background 3 fps ring buffer, JPEG q70 |
| `~/golova/scripts/test_camera.py` | Offline Camera CSI/GStreamer pipeline, downscale, aspect-fit and USB fallback tests (5 cases) |
| `~/golova/scripts/setup_i2s_audio.sh` | 40-pin I2S2 amixer route + optional `i2s_mic`/`i2s_out` PulseAudio/PipeWire nodes (fallback to platform-sound) |
| `~/golova/app/recognition.py` | ONNX face detector/embedder + WeSpeaker voice embedder + pure NumPy Kaldi fbank (`FaceRecognizer`, `VoiceEmbedder`, `compute_fbank`) |
| `~/golova/app/presence.py` | `PresenceLoop`, `RuntimeState`, `DescriptionWorker`, name regex/VLM extraction |
| `~/golova/scripts/test_recognition.py` | Offline A2 ONNX recognition tests (5 cases) |
| `~/golova/scripts/test_presence.py` | Offline A2 presence/enrollment/variants/follow-up/facts/name tests with mocked camera/VLM (25 cases) |
| `~/golova/models/face/version-RFB-320.onnx` | UltraFace RFB-320 face detector (1.1 MB, gitignored) |
| `~/golova/models/face/w600k_mbf.onnx` | InsightFace MobileFaceNet embedder (13.6 MB, 512-d, gitignored) |
| `~/golova/models/voice/wespeaker_resnet34.onnx` | WeSpeaker ResNet34 voice embedder (26.5 MB, 256-d, gitignored) |
| `~/golova-memory.db.pre-a2.bak` | SQLite backup taken before the A2 persons-schema migration (53,248 B) |
| `~/golova/app/stt.py` | STT class (device/compute from env, CUDA worker client, CPU fallback, per-call `task=`/`language=`) |
| `~/golova/app/stt_cuda_worker.py` | Resident CUDA Whisper worker (JSON-lines protocol, isolated CUDA CT2) |
| `~/golova/scripts/test_stt_config.py` | Offline `STT_DEVICE`/`STT_COMPUTE` resolution tests |
| `~/golova/scripts/test_streaming.py` | Offline tests for sentence streaming, translation/TTS overlap, shutdown and `process_utterance` integration |
| `~/golova/scripts/setup_cuda_stt.sh` | cuDNN + ldconfig + isolated CUDA CT2 wheel setup (`--check` verifies) |
| `~/golova-cuda/ct2/` | Isolated CUDA CTranslate2 `4.8.1+reachy.jp72.cu132.sm87` wheel extraction |
| `~/wheels/ctranslate2-4.8.1+reachy.jp72.cu132.sm87-cp312-cp312-linux_aarch64.whl` | Downloaded CUDA CT2 wheel (SHA256 `cd553ca1932127d16e4c2d2e38599b2e70a2a4ee8b7d06b1ec0eb37a1d38185a`) |
| `~/backups/ctranslate2-4.9.4-cpu.tgz` | Backup of the CPU CTranslate2 package |
| `/etc/ld.so.conf.d/cuda-13-2.conf` | CUDA 13.2 library path for ldconfig |
| `~/golova/app/memory.py` | SQLite memory store + `SummaryWorker` + bounded prompt builder (CLI) |
| `~/golova/scripts/test_memory.py` | Offline memory/persons/facts/filter/merge/mic-gain tests (19 cases, temp DBs, no models/mic/camera) |
| `~/golova-memory.db` | Live SQLite memory DB (WAL; events, summaries, persons, facts, schema_meta; `MEMORY_DB` overrides) |
| `~/golova/app/piper_worker.py` | Piper TTS JSON-lines subprocess worker |
| `~/golova/app/piper_tts_client.py` | `PiperTTS` client + sentence splitting + `paplay` + respawn |
| `~/golova/scripts/start_minimal_audio.sh`, `start_minimal_ws.sh` | Repo launchers (Russian defaults, env-overridable) |
| `~/golova/scripts/download_models.py` | Fetch CT2 en->ru model + Piper voice + A2 face/voice ONNX models (not committed) |
| `~/golova/scripts/smoke_test.py` | Component smoke test (translator, Piper, STT, VLM health, SQLite memory, A2 assets) |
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

### STT config / CUDA worker checks
```bash
cd ~/golova
python3 scripts/test_stt_config.py
STT_DEVICE=cpu  python3 scripts/smoke_test.py
STT_DEVICE=cuda python3 scripts/smoke_test.py
bash scripts/setup_cuda_stt.sh --check
```

### Translator only
```bash
cd ~/golova
python3 -c "from app.translate import tr_en2ru; print(tr_en2ru('The person is wearing a black top. Two sentences here. What is on the camera?'))"
```

### Streaming translation + TTS checks (P1)
```bash
cd ~/golova
python3 scripts/test_streaming.py          # 4/4 PASS, no models/mic/camera
cat ~/p1_stream_results_multi.json        # real VLM/CT2/Piper benchmark from Dec 24 2026
```
In the live log, multiline answers show `[stream] first RU sentence at <n>s, translation total <n>s`; UI receives one `token` per translated sentence and audible speech starts before the VLM completes.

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
Connect to `ws://<jetson-ip>:8092/ws`: live `frame` messages stream; ask in Russian -> receive `transcript` (English, `translated:true`), `token` (Russian), `done` with `en`/`ru`/`stt_time`/`translate_time`/`vlm_time`, and audible Russian speech from speakers. On connect the first messages are `info` (models + `system` + `config`), `ptt_state`, `speaker_state`.

### Camera check (IMX219 CSI)
```bash
ls -l /dev/video0 && v4l2-ctl --list-devices
v4l2-ctl --set-fmt-video=width=1280,height=720,pixelformat=RG10 --stream-mmap --stream-count=30 -d /dev/video0
python3 scripts/test_camera.py                 # 5/5 offline
grep "\[camera\] opened" ~/run_web_vision_chat_audio.log | tail -1   # opened CSI GStreamer sensor-id=0 capture=1920x1080@30 output=640x360
python3 -c "import cv2; print([l for l in cv2.getBuildInformation().splitlines() if 'GStreamer' in l])"  # YES (1.24.1)
```
Expect ~21 fps on the V4L2 stream test and 640×360 live frames in the UI.

### UI / stats check
```bash
curl -s http://127.0.0.1:8092/stats            # live cpu_pct / gpu_pct / ram_used_mb / ram_total_mb / platform / platform_full / vad
curl -s http://127.0.0.1:8092/ | grep -oE "Golova|Reachy|Jetson|Vision Chat" | sort | uniq -c   # only Golova in HTML
```
Open `http://<jetson-ip>:8092/`: header `Golova` + Connected, System Resources updates within 2 s, System panel shows
STT/VLM/TTS/VAD/Status, speaker dropdown enabled with the real sink description (or `Stub output`/`Default output`), no console errors.

### A2 presence / recognition checks
```bash
cd ~/golova
python3 scripts/test_recognition.py     # 5/5 offline ONNX face/voice tests
python3 scripts/test_presence.py        # 25/25 offline presence/variants/follow-up/facts/name tests
python3 scripts/test_memory.py          # 19/19 offline memory/persons/facts/filter/merge/mic-gain tests
GOLOVA_MODELS_DIR=/tmp/a2_models python3 scripts/download_models.py   # fetch A2 ONNX models (idempotent)
python3 -m app.memory --persons --events 0        # list persons (id, name, encounters, face/voice, look)
python3 -m app.memory --persons --unnamed --events 0
python3 -m app.memory --facts --events 0            # stored context facts
python3 -m app.memory --facts-add "this is an art space" --events 0
python3 -m app.memory --facts-purge --yes --events 0
python3 -m app.memory --purge --unnamed --yes     # manual prune only: unnamed persons + their events (facts kept)
ENABLE_PRESENCE=0 bash ~/start_minimal_audio.sh   # VAD-only revert (no ONNX models loaded)
FACTS_ENABLED=0 bash ~/start_minimal_audio.sh     # facts extraction + prompt injection off
MAX_FOLLOW_UPS=0 bash ~/start_minimal_audio.sh    # silent follow-up off
```
Live checks: stand in front of the camera ~3 s → one host greeting using a random variant (VLM + RU translation + Piper), person row created, look description written async; stay silent ≥12 s → one follow-up with the previous question shortened; leave >5 s and return → return greeting uses stored name/description (`RETURN_VISIT_HINT`); say "My name is …" → `persons.name` updated; say "This is a …" → context fact stored and shown on the next prompt; `[presence]`, `[mem] learned name` and `[mem] context fact saved` lines appear immediately in `~/run_web_vision_chat_audio.log` (`PYTHONUNBUFFERED=1`). Real integration and live results are documented in §4 (A2/A2.5 sections).

### Memory checks
```bash
cd ~/golova
python3 scripts/test_memory.py          # 19/19 offline tests
python3 -m app.memory --stats --events 5 # counts + recent events
python3 -m app.memory --persons --events 0 # A2 visitors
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
| OOM pressure | No swap/zram currently (disabled on request); ~1.57 GiB available headroom with A2 presence loaded (1608 MiB). Mitigate with `ENABLE_PRESENCE=0`, `-c 4096`, `STT_MODEL=base`, `ENABLE_TTS=0`, or re-enable zram as above |
| A2 presence models missing / load error | `models/face/*.onnx` absent or ONNX Runtime failure | `[presence] disabled: …` logged, service continues VAD-only; run `python3 scripts/download_models.py` (missing voice model only disables voice enrollment) |
| A2 face never triggers / triggers too early | face too small/off-center, threshold or sustained timing | Tune `PRESENCE_SUSTAINED_SECS`, `FACE_MATCH_THRESHOLD`; `pick_best` requires bbox width ≥8% of frame and score ≥0.5 |
| A2 voice enrollment too strict/loose | speaker embedding domain / threshold | Tune `VOICE_MATCH_THRESHOLD` (0.55 default; same speaker 0.70–0.82 on test wavs, real return utterances 0.575–0.668, different speakers ~-0.05) and `VOICE_ENROLL_MIN_DURATION` (1.5 s) |
| WeSpeaker ONNX `feats` shape/type error | model expects `[B,T,80]` Kaldi fbank, not waveform | Use `recognition.compute_fbank()` / `VoiceEmbedder.embed()`; do not feed raw audio to the ONNX graph |
| Live presence lines missing from log | Python stdout block-buffered when redirected | Launcher exports `PYTHONUNBUFFERED=1`; presence `log` flushes each line |
| A2 look description looks cut mid-phrase | VLM exceeded 15 words | Stored max 15 words; trailing connectors (with/a/and…) are trimmed in `update_person_look_description`, e.g. "…wearing a red flag with a" → "…wearing a red flag" |
| A2 name missed for "I'm Dispatcher" / "This is X" / "X here" | old regex only knew my name is / I'm called / I am / call me | Added `I'm X` / `I am X` / `This is X` / `X here` / `my name X` / `me X` patterns + fallback trigger for capitalized word after I'm/I am/This is; tests cover each form and negatives (`I am hungry`, `This is a flag`) |
| A2.5 follow-up repeats the same question | VLM not told what it already asked | Follow-up prompt embeds `_short(last_greeting_en, 10)` in `FOLLOW_UP_TEMPLATE` and asks a different light question; `MAX_FOLLOW_UPS=1` limits to one retry (0 disables); tune `SILENT_TIMEOUT_SECS`/`MAX_FOLLOW_UPS` |
| Facts missed or prompt polluted by location words | Real Cosmos sometimes answers "none" for a clear "this is …" statement (e.g. "This is a gallery"); old persona/location wording | VLM extraction is best-effort; a deterministic fallback catches clear place statements with a place word (rejects vague "It's a nice day"); persona/variants/follow-up/extraction prompts guard-tested to contain no exhibition/gallery/museum/visitor wording; `FACTS_ENABLED=0` cleanly disables facts |
| First utterance after a response is lost | Live debug (`AUDIO_DEBUG=1`) showed capture continuous (`parecord` alive; pause/resume only toggles `listening`), source unmuted 100%, AEC/raw volume fine; the captured 1.20 s post-response utterance transcribed fine (`Britain`, 0.44 s STT) but was dropped by the ru filler filter requiring ≥2 meaningful words | Filter now accepts **≥1 meaningful non-filler word** in both languages (punctuation-only/fillers still dropped); dropped utterances log `[filter] dropped short/filler lang=… text=…` instead of disappearing silently; `test_is_meaningful_filter` added. Measure with `AUDIO_DEBUG=1` if it recurs |
| Quiet/distant speech not recognized / INMP441 silent | Old USB mic was quiet at distance; INMP441 was silent because pin 38 had `tristate=0` (output driver) and raw INMP441 speech is only ~0.0002-0.0003 rms | Pin 38 fixed to `tristate=1` + `enable-input=1` (compiled dtbo matches install); default `MIC_GAIN=30.0` tanh pre-gain in `MicRecorder._reader` (`apply_mic_gain`); effective left gain ~10× after PipeWire `--channels=1` downmix; normal-distance RMS ~0.004-0.006; clipping check at 20: loud ~3 s speech at ~20 cm must give `np.abs(wave).max() < 0.95` (target < 0.9), else back off to 15; do not exceed 25 without re-measuring; test `test_mic_gain_soft_limiter` |
| TTS echo triggers VAD/barge-in | With `AEC_ENABLED=1` (default) echo is cancelled (~40 dB) via `i2s_aec_source` + `TTS_SINK=echo-cancel-sink`; with `AEC_ENABLED=0` the raw mic catches its own voice (live observed self-echo) | Keep AEC enabled; verify `[aec]` startup log, fresh `module-echo-cancel`, `TTS_SINK=echo-cancel-sink`, quantum 480 and 50% sink volume; if it still triggers while AEC off, raise VAD RMS floor / barge-in gate or re-enable AEC |
| TTS sounds hoarse / distorted at high volume | MAX98357A/speaker nonlinearity at high output (measured 440 Hz 2nd harmonic -15.8 dB at 90%, -20.7 dB at 70%, -25.8 dB at 50%, -20.2 dB at 30%) | Launcher sets `I2S_SINK_VOLUME=50` default; lower the UI volume slider; this was not caused by the AEC module itself |
| Two voices overlap / distorted during greeting or follow-up | Presence TTS and chat TTS shared `PiperTTS` and could launch two `paplay` processes concurrently; user speech did not cancel presence speech | `PiperTTS.speak()` serialized with `_speak_lock`; `PresenceLoop.interrupt()` sets per-speech cancel event + `stop_playback()` on VAD `speech_start` |
| Distorted playback (AEC on; hoarse/glitchy TTS) | Reused stale `module-echo-cancel` across restarts, or forced PipeWire quantum 512/1024 makes echo-cancel playback glitch (440 Hz monitor: 2nd harmonic -9 dB and 133 phase jumps at 512 vs -137 dB and 0 at 480) | Launcher unloads stale i2s AEC modules and loads a fresh module; sets `AEC_QUANTUM=480` (10 ms) |
| Quiet valid speech dropped as no-speech; VLM repeats sentences / name corruption | `no_speech_threshold` 0.1 discarded quiet short speech; Qwen3-VL-2B entered repetition loops without penalty; repeat_penalty 1.15 penalised repeated names («Александр» → «Альберт») | `STT_NO_SPEECH_THRESHOLD=0.6` (default); `VLM_REPEAT_PENALTY=1.05` -> `repeat_penalty` (0 disables) |
| Mute mic button has no effect | UI ptt message was not wired to capture/VAD | Server updates `broadcaster.ptt_active`; `vad_loop(is_muted=lambda: not broadcaster.ptt_active)` discards chunks/segments and resets Silero; verified live |
| VLM runaway repetition ("I remember... I remember...") | No response token cap (LLM max_tokens was 512) and a confusing prompt/context | Chat LLM `max_tokens` lowered to **160** (~1–2 sentences); prevents 512-token loops and serial TTS blowups |
| Awkward appearance/body comments | Earlier persona asked to notice "clothing"; soak produced "shirtless in this room" follow-up | English persona now explicitly says "Keep comments friendly and appropriate — avoid remarks about bodies or appearance"; "clothing" removed; guard test asserts both; English persona still 320 chars / ≤80 tokens; Russian Голова persona has a guardrail line and no location words |
| Facts dedupe / purge behavior | near-duplicate token overlap vs events | `add_fact` normalizes text and token overlap ≥0.8 updates `last_confirmed` (original `source_event_id` kept); `--facts-purge --yes` clears facts; `--purge --unnamed --yes` leaves facts untouched |
| A2 voice match just misses on a real return utterance | 0.6 threshold too strict for shorter/far-field speech | Default lowered to 0.55; measured real return cosines 0.575–0.668, different speakers ~−0.05; tune with `VOICE_MATCH_THRESHOLD` |
| A2 duplicate persons from face false-negative / distance or camera swap | embedding below threshold creates a new row (live: same person scored 0.485 at distance; after C525→IMX219 swap the same person scored 0.3468 vs stored #1) | Current default `FACE_MATCH_THRESHOLD=0.42` (C525-calibrated); embeddings are camera-dependent — clear stale rows with `--clear-face` and merge fresh rows (`--merge-person KEEP DROP --yes`; no auto-merge); review log `[presence] possible duplicate face: new #id cosine=… with #old` and check `--persons` rows |
| INMP441 silent even though clocks/loopback/DAC work | custom overlay pin 38 had `tristate=0` (output driver active) instead of input high-Z | Set `tristate=1` + `enable-input=1` for pin 38 in `scripts/i2s2_4pin.dts` (matches stock Respeaker 4-mic overlay); output pins keep `tristate=0`; verify pinconf `tristate=1, enable-input=1` and live speech capture |
| Stale voice embeddings after swapping mics | persons #1–#4 had embeddings enrolled from the USB webcam mic; I2S INMP441 response/noise/distance differs | Back up DB then `python3 -m app.memory --clear-voice 1 2 3 4` (auto `.pre-clear-voice.bak`); face-identified person re-enrolls on next ≥1.5 s utterance; re-check `VOICE_MATCH_THRESHOLD=0.55` with I2S embeddings |
| Same person gets a new row after camera swap | Face embeddings are camera/sensor-dependent (FOV, aspect, pixel size, color, noise); C525-era embeddings don't match IMX219 faces (live same-person cosine 0.3468 < 0.42) | Back up DB; `python3 -m app.memory --clear-face ID ...` on pre-swap rows (auto `.pre-clear-face.bak`); merge fresh IMX219 row into known person (`--merge-person 1 15 --yes`; fills NULL face/voice, keeps name; backup `.pre-merge.bak`); re-check `FACE_MATCH_THRESHOLD=0.42` on fresh-camera embeddings |
| Presence interrupts a phrase mid-utterance | Presence loop could `mic.pause()` for a greeting/follow-up while VAD was active — now the mic is never paused; presence is blocked while the turn state machine is non-IDLE | `PipelineStateMachine` keeps `pipeline_busy` set in every non-IDLE state (incl. `LISTENING_UTTERANCE`); `_trigger`/`_send_follow_up` skip when busy or `vad_speaking`; presence greeting/follow-up no longer pause/resume the mic (tests assert pauses/resumes == 0); VAD `chunk_ms=32` matches MicRecorder/Silero 512-sample chunks |
| Bot appears to stop responding / greets again right after first response | Presence trigger was still False at startup; after the first utterance it saw a sustained face and fired a fresh greeting 30 ms after mic resume (live log met=27, mic paused 19.5 s) | `RuntimeState.last_interaction_at` updated by process_utterance completion and presence greeting/follow-up completion, NOT cleared by face-absent reset; new greetings blocked while `now - last_interaction_at < PRESENCE_CONVERSATION_HOLD_SECS` (20 s default); test_conversation_hold_blocks_new_greeting; `AUDIO_DEBUG=1` logs `presence skipped: conversation_hold …` |
| Presence "fires mid-utterance" after timing changes | `VADConfig()` default `chunk_ms=30` vs mic/Silero 32 ms (512 samples) — chunk-count constants off-calibration (silence 512 ms, lookback 256 ms, max 16.0 s, duration −6.25%) | Keep `VADConfig(chunk_ms=32)` aligned with `MicRecorder(chunk_ms=32)`; after change silence 15 chunks=480 ms, lookback 7 chunks=224 ms, max 468 chunks=14.98 s, duration exact |
| Stranger matched as a known person / low-confidence match | Lower face threshold 0.45–0.50 band | Watch `[presence] low-confidence face match person=#id cosine=… (threshold 0.45; review)`; if false positives appear, raise `FACE_MATCH_THRESHOLD` or rely on the 15% face-size gate / review log; no auto-merge |
| Duplicate person rows (e.g. #5 Alexander) | Same person matched below old 0.5 threshold at distance | Threshold 0.45 + `MIN_FACE_WIDTH_RATIO=0.15` reduce recurrence; manual `python3 -m app.memory --merge-person KEEP DROP --yes` (auto-backup `~/golova-memory.db.pre-merge.bak`), fill-only-NULL semantics |

---

## 8. Key Learnings / Troubleshooting

| Issue | Cause | Fix |
|-------|-------|-----|
| Clicks/crackles from speaker during boot | PipeWire/AEC graph transients while configuring I2S2 + fresh echo-cancel; MAX98357A hardware gain fixed: 100 kΩ GAIN→Vin = 3 dB fitted (floating silkscreen default 9 dB) | Launcher mutes sink before setup, presets 480-sample quantum before AEC, unmutes only after route settles; Python unmutes MAX98357A SD (header pin 16) after init and plays prerecorded `assets/boot_golova.wav` (ENABLE_BOOT_SOUND=0 for silent boot) |
| WS2812B ring dark though `/dev/spidev0.0` writes succeed | SPI1 header pins 19/21/23/24/26 not muxed to `spi1` (custom I2S2 overlay configured only pins 12/35/38/40; `devmem` regs 0x55/0x55/0x1055/0x59) | Add NVIDIA SPI1 pinmux entries to `scripts/i2s2_4pin.dts`, rebuild/install with `sudo bash scripts/setup_hdr40_overlay.sh`, reboot; camera + I2S2 overlays stay in extlinux |
| Jetson-IO `config-by-function.py` fails: "Multiple DTBs found for NVIDIA Jetson Orin Nano..." | two compatible kernel DTBs in `/boot/dtb` (e.g. base + `-imx219`) | Do not hand-edit extlinux or rename DTBs for SPIs: add required pinmux entries to the custom overlay source (`scripts/i2s2_4pin.dts`), compile with `dtc -@`, install the dtbo root:root 0644 (`scripts/setup_hdr40_overlay.sh`), leave extlinux.conf as-is, reboot; this is the documented fallback when Jetson-IO refuses to run |
| VLM repetition loops / garbage | `-ctk turbo3 -ctv turbo3` llama-server flags | Remove flags; use `--jinja --image-min-tokens 512` |
| CT2 en->ru output repeats itself | missing source EOS for MarianMT (`add_source_eos: false`) | Append `</s>` to source tokens, `beam_size=2` |
| `from piper_tts import ...` imports our own module | `app/piper_tts.py` shadowed the installed package when running from `app/` | Client module renamed to `app/piper_tts_client.py` |
| zram-tools service fails "setting compression algo to lz4" | kernel only has `lzo/lzo-rle/zstd` | Set `ALGO=lzo-rle` in `/etc/default/zramswap` and restart |
| `pkill -f "run_web_vision_chat_audio.py --port 8092"` kills ssh session | pattern matches the remote shell command itself | Use `pkill -f "[r]un_web_vision_chat_audio.py --port 8092"` |
| STT feels slow (4 s+) in ru mode | `STT_DEVICE=cpu` (or CUDA worker unavailable → fallback) | Use default `STT_DEVICE=cuda`; check `bash scripts/setup_cuda_stt.sh --check` and worker startup log |
| Translator fails: `ValueError: Requested int8 compute type, but the target device or backend do not support efficient int8 computation` or `RuntimeError: No SGEMM backend on CPU` | CUDA CTranslate2 wheel was installed into site-packages; that wheel has no CPU backend | Reinstall CPU `ctranslate2==4.9.4` into site-packages and keep the CUDA wheel isolated in `~/golova-cuda/ct2` (used only by the STT worker) |
| `cosmos-llama` restart loop: `couldn't bind HTTP server socket ... port: 8090` | an older manually started `llama-server` still owns port 8090 | `sudo systemctl stop cosmos-llama`, kill the old `llama-server` PID, `sudo systemctl start cosmos-llama`; confirm `/props` shows `n_ctx 4096` |
| `[stt] CUDA CTranslate2 site not found` / `CUDA worker init failed` | isolated wheel not extracted, bad cuDNN/ldconfig, or GPU unavailable | Run `bash scripts/setup_cuda_stt.sh`; service falls back to CPU int8 automatically |
| WebSocket rejected / wrong path | wrong path or missing WS deps | `ws://<host>:<port>/ws`; install `uvicorn[standard] websockets wsproto` |
| Token fragmentation (word salad UI) | one `token` per streamed VLM fragment | Keep sentence-boundary chunks: `StreamingRuPipeline` sends one `token` per complete translated sentence (not per word) in order, then one `done` |
| Camera "can't open by index" | another process holds `/dev/video0` or GStreamer pipeline fails | Stop the other vision-chat instance first; verify system `cv2` has GStreamer YES and use `nvarguscamerasrc ! ... ! nvvidconv ! video/x-raw, format=BGRx, width=640, height=360 ! appsink drop=true max-buffers=1` then slice BGR in Python (VIC rejects direct BGR; no CPU `videoconvert`); CAM0 probe `-121` with empty `i2cdetect` bus = no sensor ACK (module/adapter/cable) — current camera works on CAM1 with `IMX219-C`; do not use GRUB `devicetree` on Orin |
| Barge-in / speech during TTS or filler | Barge-in enabled (`BARGE_IN_ENABLED=1`) by design: VAD `speech_start` during THINKING/SPEAKING cancels filler/TTS/streaming, sends `done{"interrupted": true}` with partial text (tokens already shown stay in the UI), interrupts any presence greeting/follow-up, and listens for the new utterance; the mic is never paused | AEC is on by default (`AEC_ENABLED=1`) with `TTS_SINK=echo-cancel-sink` so TTS echo does not trigger VAD; if speech is missed over TTS, verify AEC module/quantum/volume, or set `BARGE_IN_ENABLED=0`; presence greeting/follow-up skipped while state != IDLE |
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
- **Committed:** sources, app modules, configs, UI, launchers, scripts (`download_models.py`, `smoke_test.py`, tests), docs, deploy unit template, voice `.onnx.json`. **Not committed** (see `.gitignore`): `voices/*.onnx` (63 MB), `models/` (A2 ONNX models, ~41 MB), Whisper/CT2 model caches under `~/models` and `~/.cache/huggingface`, `__pycache__`, logs, backups.
- **Soak evidence:** `~/soak_a2.log` (30-min A2 soak, 57 samples, 3 scheduled restarts, 0 errors/OOM, available 1084-1558 MiB).
- **Large models at runtime:**
  - `~/models/Cosmos-Reason2-2B-GGUF/` (VLM GGUF + mmproj) — not downloaded by the script; see `deploy/cosmos-llama.service`
  - `~/models/ct2/opus-mt-en-ru/` (82 MB) — `python3 scripts/download_models.py`
  - `~/golova/voices/ru_RU-dmitri-medium.onnx` (63 MB) — `python3 scripts/download_models.py`
  - `~/golova/models/face/version-RFB-320.onnx` (1.1 MB), `models/face/w600k_mbf.onnx` (13.6 MB), `models/voice/wespeaker_resnet34.onnx` (26.5 MB) — `python3 scripts/download_models.py`
- **Launchers:** repo scripts `~/golova/scripts/start_minimal_audio.sh` (8092) and `start_minimal_ws.sh` (8091); home wrappers `~/start_minimal_audio.sh` and `~/start_minimal_ws.sh` just `exec` them.
- **Old clone** `~/reachy-mini-jetson-assistant` is left untouched (upstream NVIDIA repo + backups `run_web_vision_chat_audio.py.bak`, `app/stt.py.bak`).
- **Reproduce from scratch:**
```bash
git clone git@github.com:schrab/golova.git ~/golova
cd ~/golova
python3 scripts/download_models.py
# place Cosmos-Reason2-2B GGUF + mmproj in ~/models/Cosmos-Reason2-2B-GGUF/
# install deps: pip install --break-system-packages -r requirements.txt
# optional CUDA Whisper (JetPack 7.2): bash scripts/setup_cuda_stt.sh
STT_DEVICE=cuda python3 scripts/smoke_test.py
setsid nohup bash ~/start_minimal_audio.sh >> ~/run_web_vision_chat_audio.log 2>&1 < /dev/null &
```
- **Verify running instance after the move:** process cwd is `/home/enochroot/golova`, Piper worker cmdline uses `/home/enochroot/golova/app/piper_worker.py --model-dir /home/enochroot/golova/voices`; cold start HTTP 200 in ~8–10 s; smoke test 6/6 PASS (incl. memory + A2 assets); live WebSocket run (Russian speech -> `transcript` -> `token` -> `done`) OK with ~2.0 GiB available and no OOM events (zram still disabled, Swap 0B).
- **Phase A1 (memory) shipped:** `app/memory.py`, `scripts/test_memory.py`, launcher `MEMORY_DB`/`MEMORY_SUMMARY_INTERVAL_SECS` exports, smoke test memory check, docs updated; memory DB `~/golova-memory.db` (WAL).
- **Phase A2 + A2.5 (presence trigger, auto-enrollment, face/voice recognition, follow-up, greeting variants, facts memory, persona rewrite, prompt cap 380) shipped:** `app/recognition.py`, `app/presence.py` (`HOST_PERSONA`, `GREETING_VARIANTS`, `RETURN_VISIT_HINT`, `FOLLOW_UP_TEMPLATE`, facts extraction), `app/memory.py` persons + facts API/schema/migration + speaker branches (≤380 tok, measured 342/349/374/356), `run_web_vision_chat_audio.py` wiring (`ENABLE_PRESENCE=1` default, `pipeline_busy` shared, voice enrollment, name learning, speaker_id), `app/camera.py` `get_frame()`, launcher exports, `scripts/download_models.py` A2 models, facts schema/API/CLI/extraction/injection (`FACTS_ENABLED=1`, prompt cap 380, worst-case 342/349/374/356), `SILENT_TIMEOUT_SECS`/`MAX_FOLLOW_UPS`/`FACTS_ENABLED` launcher exports, tests (`test_recognition.py` 5, `test_presence.py` 20, `test_memory.py` 16, `smoke_test.py` 6, `test_streaming.py` 4), README/docs. Real integration `A25B_INTEGRATION_OK`: real STT/VLM stored "This is in the art gallery" with source_event_id and injected it into the next prompt; new-person greeting used a GREETING_VARIANTS prompt; silent follow-up used the shortened previous question; return visit used RETURN_VISIT_HINT with look + name + fact. Live service restarted on the bundle (chat :8092 200, Cosmos :8090 200, ~1.7 GiB available, OOM 0). Revert individually with `ENABLE_PRESENCE=0`, `FACTS_ENABLED=0`, `MAX_FOLLOW_UPS=0`, or `git revert`.

## Status LED ring (WS2812B over SPI, Dec 26 2026)

**Hardware / wiring (Jetson 40-pin header):**

| Ring | Header | Notes |
|---|---|---|
| VDD 5 V | pin 2 or 4 | shared 5 V with MAX98357A; brightness capped in software (default 0.25) |
| GND | pin 6 | common ground |
| DIN | pin 19 (SPI1 MOSI) | direct 3.3 V in the current build — **no level shifter used**; user confirmed it works. A 74AHCT125 (3.3 V -> 5 V) and 330–470 Ω series resistor are optional/recommended if wiring gets longer or glitches appear |
| DOUT | leave open | chain more pixels via DOUT -> next DIN if needed |

- SPI is already enabled on this Jetson: `/dev/spidev0.0` exists, `python3-spidev` installed via `apt install python3-spidev` (system python), user `enochroot` is in `gpio` group. Camera + I2S2 overlays verified still present in `/boot/extlinux/extlinux.conf` (no extlinux edits made).
- Add a 330–470 Ω series resistor at DIN and a 470 µF bulk cap across 5 V/GND if not already fitted. **MAX98357A:** GAIN fixed by hardware (100 kΩ GAIN→Vin = 3 dB; floating default 9 dB per silkscreen); SD → header pin 16 (PY.04, gpiochip0 line 126) + 10 kΩ pull-down to GND (board internal ~1 MΩ pull-up); libgpiod drives SD LOW during init/shutdown and HIGH after ready (see MAX98357A SD mute below).

- **SPI1 pinmux fix (Dec 26 2026):** the ring initially stayed dark even though `spidev0.0` writes succeeded. Diagnosis: `spidev0.0` correctly resolved to `/sys/devices/platform/bus@0/3210000.spi/...` (header SPI1 = Linux spi0), but the active overlays were only `tegra234-hdr40-i2s2-4pin.dtbo` + `imx219-C.dtbo` — the custom I2S2 overlay configured pins 12/35/38/40 only. Pinmux registers `0x0243d040/0x0243d018/0x0243d028/0x0243d008` read `0x55/0x55/0x1055/0x59` (default GPIO/unused), and `/proc/device-tree/.../exp-header-pinmux` had no `hdr40-pin19/21/23/24/26` nodes. Jetson-IO’s `config-by-function.py` refused with “Multiple DTBs found” (two compatible DTBs in `/boot/dtb`), so the NVIDIA Orin pinmux entries were added directly to `scripts/i2s2_4pin.dts`: `hdr40-pin19 spi1_mosi_pz5`, `pin21 spi1_miso_pz4`, `pin23 spi1_sck_pz3`, `pin24 spi1_cs0_pz6`, `pin26 spi1_cs1_pz7` (function `spi1`, tristate=0, enable-input=1, mirroring `tegra234-p3767-0000+p3509-a02-hdr40.dtbo`). The overlay was recompiled and installed to `/boot/tegra234-hdr40-i2s2-4pin.dtbo` (old dtbo backed up as `.bak-20261226`); `extlinux.conf` was not changed (camera + I2S2 overlays preserved), and the Jetson was rebooted (user-approved). After reboot: registers read `0x444/0x444/0x1444/0x448`; exp-header-pinmux pins 19/21/23/24/26 report `function=spi1`; `spidev0.0` still maps to 3210000.spi; `golova-audio` logs `[leds] status ring ready` and holds `/dev/spidev0.0` open. DIN is wired direct 3.3 V without a level shifter per user; user confirmed the ring is now working. **Reproducible overlay build:** `sudo bash scripts/setup_hdr40_overlay.sh` compiles `scripts/i2s2_4pin.dts`, verifies SPI1 + I2S2 nodes, backs up/installs `/boot/tegra234-hdr40-i2s2-4pin.dtbo` (root:root 0644), and idempotently ensures the default extlinux entry OVERLAYS list includes it (preserving the separate IMX219-C overlay; only edits extlinux if the entry is missing). Run it after a reflash or on a new Jetson; reboot if the dtbo changed.
**Module `app/leds.py` (self-contained; spidev + stdlib only):**

- `Ws2812Spi(bus, dev, count, brightness=0.25, color_order="GRB", gamma=2.2)` — SPI at **2.4 MHz**; each WS2812B bit is 3 SPI bits (0 -> `0b100`, 1 -> `0b110`), 24 bits/LED = 9 SPI bytes/LED, colour order configurable (default GRB), brightness + gamma 2.2 per channel, one `writebytes2` per `show(frame)` of one preallocated bytearray (count×9 bytes + 20 zero-byte reset pulse = >50 µs low). Raises `LedsUnavailable` if `spidev` import or SPI open fails.
- `render(state, t, level, count)` — pure time-based animation function (testable); `LED_STATES = {OFF, IDLE, CAMERA_READ, HEARING, TRANSCRIBING, THINKING, SPEAKING, ERROR}`.
- `StatusLed` — daemon thread rendering at `LED_FPS` (default 50); lock-free atomic `set_state` / `set_audio_level` / `pulse_camera` / `flash_error`; level smoothing `0.7*old + 0.3*new` per tick; transient overlays override base state for their duration then revert; `spi.show` exceptions are logged once and disable output without killing the thread; `stop()` sets OFF and closes SPI.
- `led_state_for_pipeline_state(state)` maps PipelineState IDLE/LISTENING_UTTERANCE/STT/THINKING/SPEAKING -> IDLE/HEARING/TRANSCRIBING/THINKING/SPEAKING.

**Animations (pre-brightness/gamma colours):**

| State | Palette | Effect |
|---|---|---|
| OFF | (0,0,0) | all black |
| IDLE | warm yellowish-white amber (255,200,120) | per-pixel breathing with **independent frequency** `omega = 1.3 + 0.37*i` rad/s (periods ~4.8 s to ~1.6 s for 8 LEDs), 15%..100%; pixels no longer breathe in sync |
| BOOT | green (0,255,0) | fills the ring one LED per second (1 lit at t=0, all N lit after N-1 s; 8 s for 8 LEDs); `StatusLed.ready()` switches to IDLE when the service is ready (8 s auto-IDLE kept as fail-safe) |
| CAMERA_READ | white (255,255,255) | **strobe 100% white** while reading the camera: 10 Hz (50 ms on / 50 ms off) for the 0.25 s pulse overlay |
| SHUTDOWN | warm amber (255,200,120) | 2 s fade-out on SIGTERM/SIGINT/stop, then OFF + SPI close (ring never stays randomly lit on poweroff) |
| HEARING | green (0,255,80) | per-pixel brightness follows smoothed audio level, ±5% per-pixel breathing |
| TRANSCRIBING | amber (255,140,0) | comet: 1 bright pixel + 2-pixel tail (0.55^k), 1 rev / 1.2 s |
| THINKING | violet (140,60,255) | comet 1 rev / 0.9 s + ±20% breathing |
| SPEAKING | teal (0,200,200) | rotating cosine lobe gradient, 1 rev / 1.5 s |
| ERROR | red (255,0,0) | double-blink: 100 ms on / 100 ms off / 100 ms on / 700 ms off (1 s cycle) |

**Env vars** (defaults exported by `scripts/start_minimal_audio.sh` with `:-`):

| Var | Default | Meaning |
|---|---|---|
| `ENABLE_STATUS_LEDS` | `1` | master switch; `0` = no-op |
| `LED_SPI_BUS` | `0` | spidev bus |
| `LED_SPI_DEV` | `0` | spidev device (`/dev/spidev0.0`) |
| `LED_COUNT` | `8` | pixels on the ring |
| `LED_BRIGHTNESS` | `0.25` | 0..1 global brightness cap (5 V rail safety with MAX98357A) |
| `LED_FPS` | `50` | render rate |
| `LED_COLOR_ORDER` | `GRB` | WS2812B default colour order |
| `LED_GAMMA` | `2.2` | gamma for smooth fades |
| `LED_LEVEL_SCALE` | `40` | rms -> HEARING level multiplier |

**Power safety:** `LED_BRIGHTNESS` default **0.25** gives ~25% average full-white draw (~120 mA avg, ~200 mA peak for 8 LEDs); MAX98357A peaks ~1 A at loud volume, so the combined 5 V rail stays within budget. Do not exceed 0.35 in production without measuring the rail; amp gain is unchanged. If adding a second ring or exceeding 0.5 brightness, add a bulk 1000 µF cap and consider a separate 5 V supply for the ring.

- **Boot audio (Dec 26 2026):** clicks/crackles at boot came from PipeWire/AEC graph transients while the APE I2S2 route and fresh echo-cancel module were configured. The launcher mutes the physical `platform-sound` sink first, presets `clock.force-quantum=480` before `setup_i2s_audio.sh`/AEC module load, runs routing/volume/AEC setup while muted, then unmutes PA sinks only (hardware amp SD stays LOW). The prerecorded `assets/boot_golova.wav` ("Голова включается.", Piper `ru_RU-dmitri-medium`, 1.32 s, 58 KB) is now played by Python after `AmpMute.unmute()` + 200 ms settle — before Piper TTS loads and before VAD runs, so the jingle cannot self-barge-in. New env: `ENABLE_BOOT_SOUND` (default 1; 0 = silent), `BOOT_SOUND_FILE` (default `$PWD/assets/boot_golova.wav`), `BOOT_SOUND_VOLUME` (linear 0..65536, default 32768 = 50%). Regenerate with `python3 scripts/generate_boot_wav.py`; WAV tracked via `!assets/boot_golova.wav` in `.gitignore`. Boot log lines: `[audio] boot mute on ...`, `[aec] PipeWire clock.force-quantum=480 preset before I2S/AEC setup`, `[amp] SD GPIO low — amplifier muted`, `[leds] status ring ready (boot fill)`, `[amp] SD GPIO high — amplifier enabled`, `[boot] played .../assets/boot_golova.wav on echo-cancel-sink (volume 32768/65536)`, `[boot] ready`.
- **MAX98357A SD mute via GPIO16 (Dec 26 2026):** SD is wired to header **pin 16** with a 10 kΩ pull-down to GND (plus the board's ~1 MΩ internal pull-up). Verified mapping: header pin 16 = ball `spi3_cs1_py4` = **PY.04 = gpiochip0 line 126** (Jetson.GPIO `JETSON_ORIN_NANO` pin table + stock `hdr40-pin16` overlay + `gpioinfo`; not PA.06/line 6). The pad defaults to tristate/input/open-drain (`0x55`), so `scripts/i2s2_4pin.dts` now includes `hdr40-pin16 { nvidia,pins = "spi3_cs1_py4"; nvidia,pull=<1>; nvidia,tristate=<0>; nvidia,enable-input=<0>; nvidia,open-drain=<0>; }` (no `nvidia,function`: the mux bits stay SPI3, but the kernel's GPIO request clears the sfsel/GPIO-mode select bit 10, and open-drain=0 makes the pad push-pull; verified live register `0x243D020=0x04` while requested, `0x404` when released, `function=spi3`, `open-drain=0`, `tristate=0`). `scripts/setup_hdr40_overlay.sh` verifies `spi3_cs1_py4` too; installed dtbo 2402 bytes md5 `f68a1b43330b0e18564373f7b33cbbeb` (backup `.bak.20261226-223724`, extlinux unchanged). `app/amp_mute.py` (libgpiod via `python3-libgpiod` 1.6.3, also supports 2.x) drives SD LOW on construction/mute and HIGH on unmute (idempotent, `amp_mute_active` configurable); failures raise `AmpMuteUnavailable` and are logged once (amp stays muted via pull-down). Python owns the boot sound now: `main()` mutes SD first (`[amp] SD GPIO low — amplifier muted`), starts LED BOOT, initializes mic/STT/camera/VLM/TTS/presence/web, then `complete_startup_audio()` unmutes (`[amp] SD GPIO high — amplifier enabled`), waits `AMP_UNMUTE_SETTLE_MS=200`, plays `assets/boot_golova.wav` via `play_boot_wav()` (`paplay --device=TTS_SINK --volume=32768`, logs `[boot] played ...`), calls `leds.ready()` (BOOT → IDLE before the 8 s fallback) and logs `[boot] ready`. Launcher no longer plays the WAV (only unmutes PA sinks; hardware SD stays LOW until Python); env: `ENABLE_AMP_MUTE=1`, `AMP_SD_GPIOCHIP=gpiochip0`, `AMP_SD_LINE=126`, `AMP_SD_ACTIVE_HIGH=1`, `AMP_UNMUTE_SETTLE_MS=200`, plus existing `ENABLE_BOOT_SOUND` / `BOOT_SOUND_FILE` / `BOOT_SOUND_VOLUME`. `ENABLE_AMP_MUTE=0` stops driving SD, leaving the amp muted by the 10 kΩ pull-down (expected; it does not enable the amp). Shutdown `finally` calls `mute_amp()` first (SD LOW, no trailing sound), stops filler/TTS/presence, runs the 2 s LED SHUTDOWN fade + OFF/SPI close, then `amp_mute.close()`. Gain is fixed by hardware (no software control): the current board fits 100 kΩ from GAIN to Vin = 3 dB; a floating GAIN pin is the board silkscreen default 9 dB — confirm the fitted resistor if the output level changes. Live after reboot/rewire: padctl `0x243D020=0x04` while the service holds line 126 (open-drain=0, tristate=0, mux`function=spi3`, sfsel bit10 cleared by the GPIO request); debugfs `gpio-638 (PY.04 |golova_amp) out hi` while running; header pin 16 is wired to MAX98357A SD (an earlier miswire to GAIN explained the silent/0 V readings) and measures ~3.3 V when enabled; boot WAV/TTS are audible (mic RMS bump during boot WAV, user confirmed hearing sound). Stop logs `[shutdown] signal 15` → `[amp] SD GPIO low — amplifier muted` and releases the line; start logs show amp low → LED boot fill → amp high → boot WAV played → ready. Tests: `test_amp_mute.py` 8/8, `test_leds.py` 18/18 (added `ready()` BOOT→IDLE).

**Pipeline wiring (Commit 2, Dec 26 2026):**

- `run_web_vision_chat_audio.py` creates `StatusLed` when `ENABLE_STATUS_LEDS != 0` (bus/dev/count/brightness/fps/color_order/gamma from `LED_*` env), calls `start()` + `set_state("IDLE")` and logs `[leds] status ring ready`; missing spidev/device logs `[leds] disabled: ...` once and continues with `leds=None`. `PipelineStateMachine(on_change=...)` maps IDLE/LISTENING_UTTERANCE/STT/THINKING/SPEAKING -> IDLE/HEARING/TRANSCRIBING/THINKING/SPEAKING; barge-in transitions (THINKING/SPEAKING -> LISTENING_UTTERANCE) turn the ring green HEARING immediately.
- `vad_loop(..., leds=leds)` computes per-chunk RMS and, while the LED state is HEARING, stores `set_audio_level(min(1.0, rms * LED_LEVEL_SCALE))` (default scale 40; atomic float store, no lock, render thread smooths 0.7*old + 0.3*new).
- `process_utterance(..., leds=leds)` pulses cyan (`pulse_camera(0.25)`) on the VLM frame grab (`capture_one_frame`) and flashes red (`flash_error(1.0)`) on STT error/empty transcript and on the VLM done-error path. No pulse on routine UI frame broadcasts.
- `PresenceLoop(leds=leds)` pulses cyan before greeting/follow-up VLM calls; presence speech sets THINKING -> SPEAKING -> IDLE only while the turn FSM is IDLE (a user barge-in HEARING state is not overwritten).
- **Boot/shutdown LED animations:** the LED thread is initialized near the start of `main()` and set to BOOT; BOOT fills the ring green one LED per second (1 s interval); `leds.ready()` switches BOOT → IDLE amber at the ready point (same place as amp unmute + boot WAV), with the 8 s timer kept as a fail-safe. SIGTERM/SIGINT now raise `SystemExit` out of the main loop so the `finally` block runs `leds.show_shutdown_and_stop()` — a 2 s warm-amber fade before OFF + SPI close — preventing the ring from staying randomly lit on Jetson poweroff/restart. `ENABLE_STATUS_LEDS=0` never opens SPI (ring stays dark, no LED thread/log noise); output failures in `spi.show()` log once and disable output without killing the service.
- `scripts/test_leds.py` now 18/18 tests (adds PresenceLoop camera-pulse/THINKING-SPEAKING-IDLE wiring; state-machine hook incl. barge-in; audio-level clamp/smoothing; warm independent-frequency IDLE breathing; 100% white CAMERA_READ strobe; green BOOT fill + auto-IDLE + `ready()` switch; SHUTDOWN fade/close). `scripts/test_amp_mute.py` 8/8 (gpiod v1 fake: constructor muted, mute/unmute, inverted, idempotent, unavailable errors, startup order unmute→settle→boot WAV→leds.ready, shutdown mute order, boot WAV helper). Live hardware checks: `/dev/spidev0.0` opens at 2.4 MHz, `scripts/led_test.py --pattern rainbow --seconds 2` and `--state IDLE` exit 0; camera+I2S2 overlays intact; DIN direct 3.3 V without level shifter per user wiring.

**Standalone hardware test (`scripts/led_test.py`, no bot pipeline):**

```bash
python3 scripts/led_test.py --pattern rainbow     # static RGB across 8 pixels (encoder/colour-order check)
python3 scripts/led_test.py --pattern chase       # 1 bright pixel rotating
python3 scripts/led_test.py --state IDLE --seconds 5
python3 scripts/led_test.py --state THINKING --seconds 3
python3 scripts/led_test.py --brightness 0.5 --state SPEAKING
```

`scripts/test_leds.py` covers exact SPI bit encoding (0x00/0xFF/red GRB pixel), reset pulse, brightness/gamma clamp, every state's render shape/bounds, warm independent-frequency IDLE breathing, 100% white CAMERA_READ strobe, green BOOT fill/auto-IDLE/ready, SHUTDOWN fade/stop, HEARING level monotonicity, CAMERA_READ/ERROR transient overlays, missing-spidev fallback, PipelineStateMachine hook ordering (incl. barge-in), and audio-level clamping/smoothing.

## Web UI control plane (Dec 26 2026)

Runtime settings (atomic JSON, precedence **runtime file → environment → built-in defaults**, gitignored):
`~/golova/runtime_settings.json` — created on startup; keys `camera_preset`, `vlm_profile` (canonical `qwen` | `qwen35` | `cosmos`; aliases like `qwen3vl` normalize to `qwen`), `tts_voice`, `mic_gain`, `prompt_pack` (relative pack path like `prompts/golova.json`). Managed by `app/runtime_settings.py` (`RuntimeSettings.get/set/snapshot`, tmp + `os.replace` under a lock; invalid/missing values fall back, never crash). `GOLOVA_RUNTIME_SETTINGS` overrides the path (tests).
```json
{
  "camera_preset": "1232p30_4x3_640x480",
  "vlm_profile": "qwen35",
  "tts_voice": "ru_RU-dmitri-medium",
  "mic_gain": 20.0,
  "prompt_pack": "prompts/golova.json"
}
```

Allow-listed root helper (the web service runs as `enochroot`; no sudo password in the service and no arbitrary commands):
```bash
sudo install -o root -g root -m 755 deploy/golova-control /usr/local/bin/golova-control
sudo install -o root -g root -m 440 deploy/golova-control.sudoers /etc/sudoers.d/golova-control
sudo visudo -cf /etc/sudoers.d/golova-control
```
Verbs: `restart-bot` | `restart-vlm <qwen|qwen35|qwen35-4b|lfm3|cosmos>` | `reboot` | `shutdown`; unknown verbs/extra args exit 2 and are logged to `/var/log/golova-control.log`. `shutdown` schedules `systemctl poweroff` via `systemd-run --on-active=1` (sudoers allow-lists it alongside reboot). Actions are scheduled with `systemd-run` so they survive the `golova-audio` restart; `restart-vlm` runs `scripts/switch_vlm.sh`, waits for `:8090/health` + `:8092`, rolls back once to the previous profile if unhealthy. The web calls `sudo -n /usr/local/bin/golova-control ...` via `subprocess.Popen` (`start_new_session=True`); missing helper → `501 control helper not installed`. `GOLOVA_CONTROL_DRY_RUN=1` disables execution for tests.

**HTTP API (`app/web.py`; JSON, no WS schema changes):**

| Method | Path | Body | Success / notes |
|---|---|---|---|
| GET | `/api/control/state` | — | runtime settings, capabilities, active camera/VLM/voice, pipeline state |
| GET | `/api/camera/presets` | — | presets + `current` |
| POST | `/api/camera/apply` | `{"preset": "..."}` | 200; 400 unknown; 409 not IDLE; 500 reconfigure failed (old mode restored) |
| GET | `/api/vlm/profiles` | — | `{id,label,active,model_name}` for qwen/qwen35/qwen35-4b/lfm3/cosmos (active from systemd unit, not JSON) |
| POST | `/api/vlm/switch` | `{"profile": "qwen35"}` | 202 + detached helper; 400 unknown; 409 busy; 501/500 helper |
| GET | `/api/persona/packs` | — | valid prompt packs `{id,name,description,path,active}` + `active` |
| POST | `/api/persona/switch` | `{"pack": "golova_plain"}` | 202 + detached `restart-bot`; 400 unknown/path-like; 409 busy; 501 helper |
| POST | `/api/control/restart-bot` | `{}` | 202 detached `restart-bot` |
| POST | `/api/control/reboot` | `{"confirm":"REBOOT"}` exactly | 400 otherwise; 202 detached reboot |
| POST | `/api/control/shutdown` | `{"confirm":"SHUTDOWN"}` exactly | 400 otherwise; 202 detached shutdown (poweroff) |
| GET | `/api/audio/settings` | — | `mic_gain`, min 5.0, max 30.0, step 0.5, VAD info |
| POST | `/api/audio/mic-gain` | `{"gain": 22.5}` | 200; 400 non-numeric/out of range/NaN; no busy guard |
| GET | `/api/tts/voices` | — | scanned voices @@BT@{id,label,available,active}` + active |
| POST | `/api/tts/voice` | `{"voice": "ru_RU-denis-medium"}` | 200; 400 unknown/unavailable; 409 not IDLE; 500 worker failure (old voice restored) |

All POSTs under `/api/` require `X-Control-Token: <value>` when `GOLOVA_CONTROL_TOKEN` is set (default empty = disabled; mismatch → 403). UI stores it in `localStorage` (key `golova-control-token`) or prompts on 403. **Never expose port 8092 to the public internet** — the UI is LAN-only and has no login; the allow-listed helper is the primary defense.

## Prompt packs (prompt-as-data, Dec 26 2026)

Prompts/persona/few-shot/examples and templates live in JSON packs under `prompts/`
(schema documented in `prompts/README.md`):

- `prompts/golova.json` — default Голова persona (current Option A wording, 440 chars / 110 tokens, 8 few-shot messages = 4 pairs, current summary/speaker/memory templates, recall keywords, name/fact patterns).
- `prompts/golova_plain.json` — plain Russian assistant (no character) for A/B against the persona.
- `app/prompts.py` — strict loader (`PromptPack`, schema_v1 exact keys/types, template placeholder validation, regex compile+cache on the pack, mtime-keyed cache, `reload_prompt_pack()`, `list_prompt_packs()`). Precedence: `runtime_settings.json:prompt_pack` → `GOLOVA_PROMPT_PACK` env → `prompts/golova.json` → built-in minimal pack (empty persona, empty few-shot, English labels) on missing/invalid file (logs `[prompts] invalid pack: ...` / `[prompts] missing pack ...`; service never crashes).
- Backward compatibility: `app/memory.py` binds `HOST_PERSONA_RU`, `HOST_FEW_SHOT_RU`, `SUMMARY_SYSTEM_PROMPT` from the loaded pack at import; existing imports/tests unchanged. `app/presence.py` loads name/fact regex lists and VLM fallback prompts from the active pack (compiled patterns cached; English name patterns keep inline case flags, Russian/fact triggers are case-insensitive). Persona longer than `PERSONA_MAX_TOKENS*4=480` logs a warning but still loads (downstream clamps). Schema-less legacy presence greeting/follow-up/description strings remain code.
- Byte-identical migration guard: pre/post migration JSON dump of persona, few-shot, summary system/prompt, event format, recall flags, fresh/returning/recall prompts, speaker fallback, and name/fact VLM prompts matched exactly (sha256 03517e44ee215009); `python3 -c "from app.prompts import get_prompt_pack; p=get_prompt_pack(); print(p.name, len(p.persona), len(p.few_shot))"` → `golova 440 8` (the earlier 378/94 estimate predates the name-source rule added to the persona; current tuned wording was kept verbatim).
- Switching: `GET /api/persona/packs` lists valid packs; `POST /api/persona/switch` `{"pack":"golova_plain"}` validates the allow-listed pack name, rejects busy (409) and unknown/path-like names (400), writes `runtime_settings.json:prompt_pack` = `prompts/<pack>.json`, spawns detached `golova-control restart-bot` (voice service only, ~8-25 s; VLM untouched), returns 202. UI Controls has a **Persona** dropdown + Apply with a “Switching persona restarts the voice service.” confirm modal and the same restart overlay/polling as VLM switch. No hot reload in v1.
- Live acceptance: service log `[prompts] loaded pack=golova path=/home/enochroot/golova/prompts/golova.json persona_tokens=110 few_shot=4 pairs`; switched live `golova → golova_plain` (202, log loaded pack=golova_plain, `GET /api/persona/packs` active golova_plain, runtime prompt_pack `prompts/golova_plain.json`) and back to `golova` (active golova, runtime prompt_pack `prompts/golova.json`, bot chat 200). Tests: `test_prompts.py` 16/16, `test_control.py` 21/21, `test_memory.py` 36/36, `test_presence.py` 29/29. Bad regexes are caught at load time (minimal fallback, warning, no crash); `PERSONA_MAX_TOKENS` raised 120→140 with `MAX_PROMPT_TOKENS` 440 (worst-case 434/440) and soft warning above 130 tokens/520 chars; English persona lives in `prompts/golova_en.json`.

**Camera presets (IMX219, output width always 640):**

| Preset id | Sensor mode | Capture | FPS | Output | Notes |
|---|---:|---|---:|---|---|
| `1080p30_16x9_640x360` | 2 | 1920×1080 | 30 | 640×360 | previous default, 16:9 |
| `1232p30_4x3_640x480` | 3 | 1640×1232 | 30 | 640×480 | **new recommended default** — full 4:3 FOV |
| `720p30_16x9_640x360` | 4 | 1280×720 | 30 | 640×360 | lighter CSI load |
| `2464p21_4x3_640x480` | 0 | 3280×2464 | 21 | 640×480 | full sensor, slower |

`Camera.reconfigure(sensor_mode, capture_w, capture_h, sensor_fps, out_w, out_h)` acquires a lock, bumps a capture generation, stops/releases the old pipeline, clears ring/latest/jpeg, rebuilds the CSI GStreamer pipeline and waits up to 5 s for a first frame; on failure it restores old fields and reopens the old mode. No service restart; the frame-broadcast loop tolerates the transient unhealthy window (fixed: it used to exit when `health_check()` went false during reconfigure). Launcher defaults are now `CAMERA_SENSOR_MODE=3`, capture 1640×1232@30, output 640×480; presets are also selectable live. `scripts/test_control.py` mocks `cv2.VideoCapture` for success/failure restore.

**VLM switch:** `GET /api/vlm/profiles` lists qwen/qwen35/qwen35-4b/lfm3/cosmos; active detection runs `systemctl is-active` for `qwen3vl-2b` / `qwen35-2b` / `qwen35-4b` / `lfm3-vl-2b` / `cosmos-llama`. `POST /api/vlm/switch` rejects unknown profiles (400) and non-IDLE (409), updates `VLM_REPEAT_PENALTY` drop-in via `switch_vlm.sh` (qwen/qwen3vl/cosmos 1.05; qwen35/qwen35-4b 1.0; lfm3 1.1), and returns 202 after spawning the detached helper. UI shows “Switching model…” over a confirmation modal and polls `/` until it observes a down period then HTTP 200, then reloads. Live verified `qwen → qwen35 → qwen` via the API/helper (final default qwen3vl active again).

**Restart bot / Jetson / Shutdown:** `restart-bot` restarts only `golova-audio`; `reboot` requires exact `confirm:"REBOOT"`; `shutdown` requires exact `confirm:"SHUTDOWN"` (helper runs `systemctl poweroff` detached). All return 202 immediately. UI Controls shows three buttons — **Restart bot**, **Restart Jetson**, **Shutdown Jetson**; modals require typing `REBOOT` / `SHUTDOWN` for the destructive actions, then overlay “Restarting…” / “Jetson is rebooting…” polls every 2 s (90 s / 180 s timeout; reboot shows Reconnect when `/` returns) and shutdown shows a static “Jetson is shutting down…” overlay with Reload. Live restart-bot verified (chat back 200, VLM unaffected); reboot/shutdown handlers, helper, sudoers and UI are unit-tested only — neither was actually fired during deployment.

**Mic gain (5.0–30.0, step 0.5):** `apply_mic_gain(raw, gain)` accepts a number or a RuntimeSettings-like object; `MicRecorder` queues **raw** chunks and `vad_loop` normalizes VAD with a fixed `MIC_VAD_GAIN` (default 30×) while applying the live runtime gain only to the STT utterance buffer (per chunk, `speech_stt`). Changing the slider therefore cannot retune Silero/energy VAD or cause false barge-in; new gain applies to the next chunk. Range violations/NaN/strings → 400; UI slider updates label `×20.0` locally, debounces 300 ms, reverts on error and shows “High gain may cause echo/feedback.” above 25. Persists in runtime_settings.json; no capture restart.

**Piper voices:** `scripts/download_models.py` fetches `ru_RU-dmitri-medium` (v1.0.0 path), `ru_RU-denis-medium`, and `ru_RU-ruslan-medium` (`https://huggingface.co/rhasspy/piper-voices/resolve/main/ru/ru_RU/ruslan/medium/ru_RU-ruslan-medium.onnx` + `.onnx.json`, ~63.2 MB onnx); failures log and keep existing voices. `voices/ru_RU-denis-medium.onnx.json` and `voices/ru_RU-ruslan-medium.onnx.json` are committed like dmitri's, `.onnx` stays gitignored. `scan_voices()` lists every `*.onnx` with matching `.onnx.json` (missing config → `available:false`, UI disables it); labels Dmitri/Denis/Ruslan (medium, male). `PiperTTS.set_voice(voice)` validates files, stops old worker, starts the new worker, warms up with a tiny synthesis and restores the old voice on failure; no service restart. Active voice from RuntimeSettings, default remains `ru_RU-dmitri-medium` (Denis and Ruslan are selectable in the UI TTS voice dropdown). Live verified Dmitri → Denis → Dmitri; Ruslan installed in `voices/` and listed available in `GET /api/tts/voices` / UI. Thinking filler cache remains tied to the startup voice (unchanged).

**UI (compact layout Dec 26 2026):** the old right-column System block (STT/Status/VLM/TTS/VAD) moved into the left **System Resources** panel as a compact info grid; the right column now has the combined two-column **Controls** panel (audio left, settings/actions right) and **Conversation** taking the remaining height (min-height 180 px; chat is visible again on a 1920×965 screen). Controls rows no longer prefill duplicate current-value status lines — status shows only action/error feedback; selects/buttons are 26 px tall: Camera / VLM / Persona / TTS voice dropdowns with Apply (the per-row ctrl-status columns were removed so selects + Apply fill the column width; transient errors show in the Controls header hint), Restart bot / Restart Jetson / Shutdown Jetson buttons stretched across the column; the mic-gain slider sits next to the speaker Volume slider with a live `×N.N` label, warning above 25 and inline error; all controls disable while an action is in flight; 409 shows “Finish the current turn first” / “Wait for the current answer to finish.”; confirmation modal + polling overlay + 403 token prompt. The UI loads `/api/control/state`, `/api/camera/presets`, `/api/vlm/profiles`, `/api/persona/packs`, `/api/tts/voices`, `/api/audio/settings` and refreshes on `info` broadcasts.
- **Combined Controls + live status + telemetry (Dec 26 2026):** the separate audio panel and Controls panel are merged into one **Controls** panel with two side-by-side columns (left: Speaker / Volume / Mic gain; right: Camera / VLM / Persona / TTS voice / Restart bot / Restart Jetson / Shutdown Jetson), so selects no longer stretch across the whole right column and Conversation gets the freed height; stacks to one column at <=900 px. Controls header shows the live pipeline/STT status with the Mute mic button; the server pushes `{"type":"status","stage":...}` from a 0.1 s watcher over `PipelineStateMachine` + `mic.speech_active` (and includes `"stage"` in `/stats`): `listening` (green dot) → `recording` ("Hearing speech...", blue) → `transcribing` (Whisper STT, blue) → `thinking` → `speaking`; `ptt_state` false overrides to `muted`. Previously no `status` WS messages were sent at all, so the pill stayed "Listening..." green forever. Removed the redundant `Status / Listening` row under the Platform block (the top pill is now the single status indicator) and the "Voice: ..." text next to the TTS selector (the dropdown already shows the active voice; success clears the status field). Fixed the speaker selector flash to **Jetson Audio** after a volume change: `Broadcaster` volume/selection setters called `SpeakerSelector` directly and bypassed `_speaker_state_for_ui()` label enrichment; `_select_speaker_for_ui()` / `_set_speaker_volume_for_ui()` now apply `_apply_ui_speaker_labels()` so the label stays **I2S2 DAC** (live WS check after `set_speaker_volume`: `label=I2S2 DAC`).
- **System Resources telemetry:** added **CPU temp** and **Power** bars. `/stats` now also returns `cpu_temp_c` (from `/sys/class/thermal/thermal_zone*` `cpu-thermal`, e.g. 54.2 °C), `power_w` (VDD_IN from INA3221 hwmon4 `in1_input mV × curr1_input mA / 1e6`, e.g. 6.62 W, matching `tegrastats VDD_IN` ~6.5–7.1 W), `power_mode` / `power_mode_id` from `/var/lib/nvpmodel/status` + `/etc/nvpmodel.conf` (current **MAXN_SUPER**, id 2), `power_modes` supported on this Orin Nano (**15W, 25W, MAXN_SUPER**; no 7W/10W mode in this config), and `power_limit_w` (25 W for MAXN_SUPER / 25W, 15 W for 15W). Power bar scales watts / limit with green/amber/red thresholds (>=70% / >=90%); CPU temp bar scales 0–100 °C with green/amber/red at >=65 / >=80 °C; mode name shown under the Power bar with full supported-mode list in the tooltip. Also returns `stage` and `vad`.

**Tests:** new `test_control.py` — 21/21 PASS (camera presets/reconfigure mock/apply busy/persist; VLM allow-list/busy/mock helper command+env/rollback; persona API/auth/409/400/202 + UI persona controls; restart-bot/reboot/shutdown confirm; mic gain runtime/API validation/persist; voice scan/busy/mock worker failure rollback; download_models includes denis+ruslan; HTTP auth/403/501/409 with TestClient; UI controls present; telemetry keys + live stage status; helper rejects bad verbs). `test_prompts.py` 16/16 (default/plain/English load, missing/invalid/missing-key/extra-key fallback, invalid-regex fallback, over-budget soft-warning 130 vs hard clamp 140, few-shot shape/no proper names, template format, recall keywords, module persona binding incl. English HOST_PERSONA, pack switch persists/busy/unknown, mtime reload). Existing suites pass: `test_memory.py` 36/36, `test_streaming.py` 5/5, `test_presence.py` 29/29, `test_audio_features.py` 6/6, `test_recognition.py`, `test_stt_config.py`, `test_camera.py`, `smoke_test.py` 6/6.

**Live acceptance (Dec 26 2026):** live camera reopened at 4:3 1640×1232@30 → 640×480 (WS frame 640×480, 42 KB, full 4:3 FOV); camera apply 720p → frame 640×360, back to 1232p → frame 640×480, no service restart, persisted; mic gain 10 / 30 / restored (runtime file); TTS voice denis ↔ dmitri live; VLM switch via API qwen → qwen35 (log `model=Qwen3.5-2B-Q4_K_M.gguf`, `VLM_REPEAT_PENALTY=1.0`) → back to qwen (model Qwen3VL-2B, penalty 1.05); restart-bot API returned 202, chat back 200 ~14 s; helper `rm -rf /` rejected with rc 2. Runtime settings final live values: camera `1232p30_4x3_640x480`, tts `ru_RU-dmitri-medium`, mic_gain 26.5 (set via UI slider), vlm `qwen` (qwen3vl active).

## Universal prompt rules, tool brevity, presence gating + Qwen3.5-2B A/B (Dec 30 2026)

- **Universal system-prompt rules (`prompts/golova.json` v2, written once):** third-person self-reference («Голова видит», never «я/меня/мне/мой» about the bot); address user as «ты» never «вы»; user name as «тебя зовут X» / «твоё имя X» (own name is Голова); no question repetition or preamble («Вот данные:», «Итак», «Купим:»); tool results are raw facts — output only the value («11:54», «температура 55,7 градуса, свободная память 2480 мегабайт, аптайм 21 час 47 минут» (no degree/key symbols; sanitizer spells °C out for TTS)); location questions: `recall_memory` first, camera image second, «Голова не знает» only if neither has data. Prompt is 1213 chars / ~303 tokens; legacy `build_prompt` uses a wider clamp only for the full v2 system prompt. Cheap post-processing fallback in `app/streaming.py::sanitize_assistant_text` strips leading preamble patterns and rewrites only «Я не знаю»/«Я не помню» → «Голова не знает/не помнит» (applied to streamed sentences and the final answer/history).
- **Tool brevity:** `get_system_stats` now returns only compact key=value: `cpu_temp_c=55.7; mem_free_mb=2480; uptime=21h47m`. `get_time` stays HH:MM, `get_date` stays YYYY-MM-DD/weekday; `recall_memory` adds «Имя пользователя: X» line when a named person matches. `infer_forced_tool` gained location/name hints («где находится», «как меня зовут», «назови моё имя», ...).
- **Presence follow-up gating (`app/presence.py`):** follow-up only when pipeline/state is IDLE, no VAD speech, >= `PRESENCE_FOLLOWUP_IDLE_SECS=30` since last user utterance, >= `PRESENCE_FOLLOWUP_MIN_GAP_SECS=30` since last follow-up, presence signature changed (person ids + face count + 8x8 grayscale frame grid delta > `PRESENCE_FRAME_DELTA_THRESHOLD=0.02`), and after a text (non-vision) turn the face set also changed. New env: `PRESENCE_FOLLOWUP_ENABLED=1` (0 disables), idle/min-gap/threshold above. `RuntimeState` tracks last_turn_kind/last_followup_at/last_presence_signature/last_face_set (updated by run_web_vision_chat_audio on each turn and by presence on greeting/follow-up; cleared on face-absent reset). Same-day routine still silences during dialogue because idle+gap+signature must all pass.
- **Qwen3.5-2B A/B (same v2 prompt/history/tools, same 8-turn script, real camera frame):**

  | Check | LFM3-VL-2B (b13805) | Qwen3.5-2B (turboquant) |
  |---|---|---|
  | Tool calling | parsed tool_calls; forced pre-tool for image turns | native tool_calls verified directly («Который сейчас час?» → get_time; memory → get_system_stats); role:tool accepted |
  | Vision («Что ты видишь?») | 1.56 s, «...клавиатура и монитор...флаг» | 8.11 s with spurious date/time/stats/recall calls prepended, then detailed description (hair bun, desk, flag) |
  | Time | get_time → «Голова знает: сейчас 12:07.» (1.07 s) | get_time → «12:09» (1.74 s) |
  | Memory | get_system_stats → «Голова сообщает: свободная память составляет 2981 МБ.» (1.23 s) | get_system_stats → «3084 МБ» (1.82 s) |
  | Follow-up «А подробнее?» | all stats but «у вас» (вы violation) (1.94 s) | re-queried stats → «3021 МБ» only (4.81 s) |
  | Name | «Голова видит, что тебя зовут Александр.» / «Голова знает, что твое имя — Александр.» (after hint fix) | «Тебя зовут Александр.» / «Твоё имя Александр» |
  | Location | recall → «комната находится во Вьетнаме...» | recall → «Комната находится во Вьетнаме, это офисное помещение.» |
  | Temperature | «текущая температура процессора 60.9 °C.» (1.47 s) | «64.4°C» (1.50 s) |
  | Speed | decode ~43–44 tok/s; prompt eval ~554–780 tok/s; RSS ~2.63 GB | decode ~31–34 tok/s; prompt eval ~721–1074 tok/s (history cache); RSS ~3.32 GB, MemAvailable ~3.08 GB |
  | Grammar/brevity | rougher Russian, preambles («Голова сообщает:»), one «у вас» | cleaner Russian, value-only answers, correct «ты»/name ownership; caveat: spurious tools on first vision turn |

  **Decision:** switched live default to **qwen35 (Qwen3.5-2B)** — clearly better Russian grammar, brevity and identity with tools intact; slower decode accepted. Rollback: `bash scripts/switch_vlm.sh lfm3`. Qwen3.5-4B not used (too tight).
- **Tests:** `test_presence.py` gains gating tests (recent utterance blocks; unchanged signature blocks then frame change fires; min-gap + `PRESENCE_FOLLOWUP_ENABLED=0`; text-turn face-set gate) with legacy follow-up tests using permissive gate params; `test_prompts.py` asserts universal rules; `test_tools.py` asserts compact stats format + name/location hints; existing suites pass.


## Vision-turn tool fix (Dec 30 2026)

- Regression: Qwen3.5-2B vision turn took 8.11 s with spurious get_date/get_time/get_system_stats/recall_memory calls prepended. Root cause: tools are sent on every request with tool_choice="auto" and the system prompt says ALWAYS call tools.
- Fix: `app/tools.py::is_vision_intent()` (видишь/вижу/кадр/картинк/изображени/цвет/покажи/что это/...); in `process_utterance` forced_tool is computed first (obvious time/date/stats/memory still pre-execute deterministically), then pure vision turns pass `tools=None` so the model cannot spend rounds on spurious calls. System prompt gained: «Не вызывай инструменты для вопросов о том, что видно в камере — отвечай по изображению. Инструменты — только когда спрашивают про время, дату, состояние системы или память.»
- Tests: `test_tool_loop.py` adds is_vision_intent helper, vision turn passes no tools, vision+time fires forced get_time first, non-vision turn passes tools.
- Live re-test (Qwen3.5-2B, real frame): «Что ты видишь?» 2.85 s (was 8.11 s), no [tools] calls, answer from image; combined «Который час и что видишь?» still pre-executes get_time. Note: in a multi-turn sim the model sometimes repeats the scene description after a tool result (history anchoring) — watch in real use.
- Presence follow-up still uses legacy _query_vlm when the gate fires; gating keeps it rare (30 s idle + 30 s gap + changed signature). Live check pending: sit idle 30 s, then move significantly / new person enters; confirm observation is grounded. If disconnected commentary persists, route follow-up through history+tools later.


## WebUI chat timestamps (Dec 30 2026)

- `Broadcaster.send` stamps chat messages (`transcript`/`token`/`done`) with `ts` (epoch seconds) + `time` (local HH:MM:SS); other message types (frame/info/status) are unchanged and caller dicts are not mutated when a timestamp already exists. `static/index.html` renders the time in each bubble meta line: user bubbles show time + STT/duration, assistant bubbles store the first-token time (`dataset.time`) and show it first in the done meta (time · TTFT · VLM · tok). Presence greeting/follow-up token+done get timestamps automatically. Client falls back to msg.time → msg.ts → local clock.


## TTFT / vision regression fix (Dec 30 2026)

- Diagnosis: llama.cpp log showed constant ~869-token prompt eval (~1.36 s) on every short turn — prompt cache never hit. Causes: qwen35-2b unit still had `--cache-ram 0 --no-cache-prompt --no-cache-idle-slots`, and `tools` toggled on/off per turn (vision turns sent no tools), invalidating the rendered prefix.
- Fix: `deploy/qwen35-2b.service` cache-disable flags removed (prompt cache enabled); `process_utterance` now sends the same `tools` array on every turn (constant request shape); vision turns rely on the system-prompt rule. History caps tightened: `CONVERSATION_MAX_TURNS=4`, `CONVERSATION_MAX_TOKENS=700` (launcher + ConversationHistory defaults).
- Vision intent broadened (`app/tools.py::is_vision_intent`): показываю/показываешь, держу/держишь/держит, пальц*, прочти/прочитай/прочитать, текст, надпис*, на экране, видно, fingers. Forced-tool check still runs first. Debug logs per turn: `[vision] frame_attached=... bytes=... intent=...` and `[llm] rounds=.. tool_events=.. prompt_tokens=.. cache_n=.. prompt_n=..` (timings/prompt_tokens propagated from llama.cpp stream meta in `app/llm.py`).
- Sanitizer (`app/streaming.py::sanitize_assistant_text`): strips trailing «Голова не помнит/не знает.» after a complete sentence; strips leading «Голова видит/знает, что» only before fact markers (сейчас/сегодня/тебя зовут/температура/...); rewrites Я вижу/знаю/помню/... → Голова видит/знает/... and remaining standalone я → Голова; strips leading «Это верно.». System prompt gained: «Не добавляй в конец ответа „Голова не помнит“ или „Голова не знает“, если ты уже ответил.»
- History hygiene: degenerate answers (<8 chars or only «Голова не знает/не помнит.») are not committed to ConversationHistory (`[conv] skipped degenerate...`); committed assistant text is the sanitized answer.
- Presence follow-up now defaults OFF: `PRESENCE_FOLLOWUP_ENABLED=0` (presence.py + launcher) until main path is clean; gating itself unchanged.
- Live re-test (Qwen3.5-2B, same 8-turn script): vision first sentence 2.75 s (one spontaneous recall_memory round, cache_n=1304 prompt_n=25 on final round); time 0.67 s (cache_n=1273), memory 1.04 s, name/location ~1.0-1.5 s — cache hits confirmed in [llm] debug logs; answers clean of «Голова не помнит» tails and «Голова видит, что» prefixes; name answers «Тебя зовут Александр.» / «Твое имя Александр.»; temperature spelled «63,6 градусов» with no degree symbol. Known trade-off: «А подробнее?» returns only the memory value.


## Sanitizer removal / prompt-template fix (Dec 30 2026)

- Log audit showed «Голова видит» x170, «Голова не помнит» x29, «Голова не знает» x10, e.g. «Голова видит, голова видит, голова не помнит.». Root cause was the system prompt itself: quoted templates («Голова видит», «Голова не помнит», «Голова не знает») taught the model to copy them, presence greetings amplified the style, and history stored those answers for imitation. The regex sanitizer papered over symptoms with autoreplacement.
- Fix at the source: those quoted template phrases were removed from `prompts/golova.json` system_prompt (third-person/honesty/tail rules reworded without reusable templates; test asserts they are absent). `sanitize_assistant_text` was reduced to TTS-only degree-symbol conversion (градуса/градусов); all preamble/tail/lead/я-rewrites were removed — the model generates the text itself. Degenerate-answer history skip remains.


## First-person enforcement restored + recall fixes (Dec 30 2026)

- Removing all sanitizer rewrites went too far: Qwen3.5-2B returned to first person («Я не помню твоё имя», «Я вижу человека»). Restored **only** the я→Голова rewrite in `sanitize_assistant_text` (Я не знаю/не помню → Голова не знает/не помнит; Я вижу/знаю/помню/держу/показываю/смотрю/думаю → Голова видит/знает/...; remaining standalone я → Голова). Preamble/tail/lead stripping stays removed; degree-symbol conversion unchanged.
- `recall_memory` bug fixed: unnamed persons leaked their look description as «Имя пользователя: A man with a bun...». Now only named persons contribute, with a deduped «Имя пользователя: Александр» line.
- `infer_forced_tool` recall hints broadened: bare «меня зовут», «назови меня», «как зовут» (covers «Но ты только что сказал, что меня зовут Александр»). Name persistence verified live: `persons.name=Александр` stored for matched faces #46/#27/#29; when no face matches, the name statement is still in events and recall finds it.
- Greeting path confirmed: presence uses the same v2 system prompt (`loop.persona=HOST_PERSONA_RU` = pack.system_prompt); post-fix greeting was clean («В камере есть человек без рубашки...»), pre-fix greetings used the old template prompt.
- Live re-test: recall fires on «Ты помнишь моё имя?», «Как меня зовут?», correction turn — all return Александр; no first-person «я» in answers. Vision turn this run spontaneously called recall_memory once and answered poorly (model variance; prompt rule present).


## Meta-intent gate, honest disclosure, first-person cases, recall counts (Dec 30 2026)

- **Prompt rules:** no reasoning out loud; no tool-status leak phrases («В памяти нет данных» etc. are prohibited, worded without planting templates); honest disclosure for rules/prompt/settings/capabilities questions (quote/paraphrase the system prompt, no tools); self-model (program with camera/mic/memory, no hands/body/fingers, located where the camera looks; user shows things, bot describes camera view for «где ты находишься»); repeat-question and greeting rules; finger/small-text honesty («не видно чётко», no guessing counts, «проверь ещё раз» → visibility unchanged).
- **Meta gate:** `app/tools.py::is_meta_self_intent` (системный промпт/твои правила/инструкции/настройки/возможности/кто ты такой/...). Order in process_utterance: infer_forced_tool first, then meta → `tools=None` (answers from system prompt in context), vision → tools on (constant shape), else tools on. Memory-content questions («что в твоей памяти», «сколько персон») are explicitly NOT meta and keep tools.
- **Leak filter (narrow):** `sanitize_assistant_text` strips whole sentences containing Пользователь спросил/Это фактическая информация/не требующая поиска/В памяти нет данных/В памяти нет совпадений/в моей памяти отсутствует and logs `[sanitize] leaked reasoning/status`; rules/prompt answers pass untouched.
- **First-person case forms:** у меня→у Головы, меня→Голову, мне→Голове, мной→Головой, мой/моя/моё/мои→Головы, у него→у Головы (plus existing я→Голова verb/noun rewrites).
- **recall_memory branches:** сколько персон/людей/человек, какие персоны, список людей → «Известно N персон: <names>; с именем: M»; что в твоей памяти/обзор памяти → «Персон: N (с именем: M); фактов: K; событий: L»; сколько событий/фактов → counts from MemoryStore.stats().
- **Presence greetings:** RU/EN variants now start with an explicit short greeting + one detail + one question; unknown persons are still greeted.


## Presence session isolation + sanitizer coverage (Dec 30 2026)

- **Presence session:** on a new greeting, `PresenceLoop` clears `ConversationHistory` before generating, sanitizes the greeting/follow-up text, and appends the greeting as an assistant message (follow-ups append too). Presence output now goes through `sanitize_assistant_text` before TTS/WS.
- **History age expiry:** `CONVERSATION_MAX_AGE_SECS=600` — turns older than the window are dropped in trim() even under the 4-turn cap; internal `_ts` fields are stripped from snapshots sent to the model.
- **Sanitizer additions:** strip `<think>...</think>` blocks and stray think tags; collapse consecutively duplicated sentences; identity fallback `Голову/Голова зовут X -> Тебя зовут X`; feminine agreement for Голова (не знал→не знала, сказал→сказала, увидел→увидела, ...); formal вы→ты for common address verbs/words (вас→тебя, вам→тебе, ваш→твой, спрашиваете→спрашиваешь, ...); рядом с ним→рядом с тобой; leak filter expanded (В памяти нет информации, информация в памяти отсутствует).
- **Prompt:** identity/gender block (Голова is not a person, feminine verbs, user addressed only as ты/тебя/тобой/твой) and correction-reply rule (no tools for «да, верно»/«я не спрашивал» repairs).
- **Recall capacity:** «сколько персон ты можешь запомнить» → «Лимита нет; сейчас в памяти N персон (с именами M).» plus forced-tool hints; `get_date` returns Russian weekday (среда, ...).
- **Greeting prompts:** RU/EN variants now start with an explicit greeting, one detail, one simple situational question, «ты» address; unknown persons are greeted by name question («Как тебя зовут?»).


## Presence-path sanitization + identity/list fixes (Dec 30 2026)

- Presence greeting/follow-up output now goes through `sanitize_assistant_text` before TTS/WS/history; on a new greeting the chat history is reset and the greeting is appended as an assistant message (follow-ups append too). History also age-expires after `CONVERSATION_MAX_AGE_SECS=600`.
- Sanitizer additions: strip `<think>...</think>` blocks/tags, collapse consecutively duplicated sentences, identity fallback (`Голову/Голова зовут X -> Тебя зовут X`, except bot's own name), feminine verb agreement for Голова, formal вы→ты for common address forms, рядом с ним→рядом с тобой, в моей памяти→в памяти Головы, negated first-person verbs (я не описываю→Голова не описывает, ...). Leak filter expanded: В памяти нет информации, информация/в памяти отсутствует variants, в котором нет данных, после вызова инструмента.
- Return-visit greeting hints (RU+EN) now mandate greeting-first + «ты» address; greeting variants likewise.
- `recall_memory`: name-list questions («назови имена...», «каких персон», «имена, которые ты знаешь») use the count branch («Известно N персон: <names>; с именем: M») instead of repeating the count sentence; capacity questions («можешь запомнить») → «Лимита нет; сейчас в памяти N персон (с именами M).»


## Names list + face-duplicate threshold (Dec 30 2026)

- `recall_memory`: explicit name-list questions («назови имена...», «имена, которые ты знаешь», «каких персон») now return only the names: «Имена: Александр» (deduped), instead of repeating the count sentence. Count/capacity branches unchanged.
- Face duplicates: same-person cosines at desk distance measured 0.356–0.498, straddling the old 0.42 threshold and creating duplicate `persons` rows (43 rows for ~2 real people; three rows named Александр). `FACE_MATCH_THRESHOLD` default lowered 0.42 → 0.35 (recognition.py, run_web_vision_chat_audio.py, launcher) so 0.36–0.41 same-person matches reuse the existing row instead of enrolling a new one. Duplicate named rows #46/#27 merged into #29 via `--merge-person` (backup written by CLI).

- DB cleanup follow-up (Dec 30 2026, user-approved): merged duplicate named rows #46/#27 (and later #56) into #29 Александр (72 encounters), backed up DB (`~/golova-memory.db.pre-merge.bak`, `~/golova-memory.db.pre-purge-unnamed.bak`), purged 40 unnamed duplicate persons and their events. Live DB now has exactly 1 person row; recall answers: Имена: Александр; Известно 1 персон: Александр; с именем: 1; Лимита нет; сейчас в памяти 1 персон (с именами 1).

## Russian date format + prompt-example numbers removed (Dec 30 2026)

- `get_date` now returns Russian genitive format: «30 декабря 2026-го года, среда» (was ISO `2026-12-30, Wednesday`), so answers echo the spoken form.
- Removed concrete example numbers from the v2 system prompt («11:54», «55,7...2480...») — the model was copying them as hallucinated answers (time/stats questions answered with the example values). The brevity rule now describes formats without digits and explicitly forbids inventing/copying example numbers.
- Location self-questions («где я нахожусь», «где я», «я нахожусь») added to recall_memory forced hints; place facts stated by the user (`я нахожусь в...`) are learned via the existing facts-extraction hook and found by recall.


## Prompt-cache RAM bound after OOM (Dec 30 2026)

- Kernel OOM killed qwen35-2b llama-server (anon-rss 5.9 GB): after enabling prompt cache (removing `--cache-ram 0 --no-cache-prompt`), the cache grew to 2538 MiB / 28 prompts against the default 8192 MiB limit, on top of the ~3.3 GB model on an 8 GB unified-memory Jetson. systemd auto-restarted the service (`NRestarts=1`).
- Fix: `--cache-ram 512` (MiB) on both `deploy/qwen35-2b.service` and `deploy/lfm3-vl-2b.service` — prompt cache stays enabled for prefix reuse but bounded to ~5 recent prompts instead of growing toward 8 GB.


## New mic pair fingerprint (Dec 31 2026)

- Replaced INMP441 with two soldered new MEMS mics (markings 763 G64 / CU21 6A55; likely SPH0645/MSM261-family, left-justified timing, no internal DC-blocking HP filter). Raw hw:APE,0 S32_LE fingerprint vs INMP441 baseline (saved in ~/mic_fingerprints/ on the Jetson): INMP441 steady = near-zero DC, rms ~509k LSB, tz mode 0 then 9/10/11. New mic #1 solo = all-positive DC-dominated signal (mean +7.47M, rms 7.58M, min +184k), tz mode 12 (~20-bit effective, low8 always zero), AC rms ~1.27M. Frame modes tested: left-j/right-j move the signal to ch1 with same DC character; dsp-a click: ch0 mean +4.26M AC ~0.49M. Production i2s kept (speech recognition works; AEC/band-pass removes DC).
- Stereo pair (mic1 L/R=GND left, mic2 L/R=3.3V right, shared SCK/WS/SD, soldered): i2s captures ch0 mean +9.8M/tz12, ch1 mean -17.1M/tz8, low correlation; room/Jetson-fan noise near the mics accounts for much of the large AC in silence captures. left-j saturates near int32 limits on both channels — ruled out.
- Live config: `MIC_DOWNMIX=avg` via drop-in `zz-mic-downmix-avg.conf` (replaces earlier zz-mic-downmix-left.conf for the noisy clone pair). Verified by voice: «Как меня слышно?» and «Голова, проверка стереомикрофонов.» transcribed correctly (stt_time 0.06-0.14 s), mic_health 32 chunks/s drops=0.


## Stereo mic production baseline - post-HPF check (Dec 31 2026)

Supersedes the hardware identity in the earlier two-INMP441 stereo sections below; the stereo capture/downmix code paths are unchanged.

- **Hardware pair (soldered; do not unsolder for tests):** mic #1 (763 G64), L/R->GND = left ch0, trailing-zero mode 12 (~20-bit effective); mic #2 (CU21 6A55), L/R->3.3V = right ch1, trailing-zero mode 8 (~24-bit effective). Shared SCK pin 12 / WS pin 35 / SD pin 38, VDD pin 1, GND pin 6. I2S2 in `i2s` frame mode, `hw:APE,0` S32_LE 48 kHz stereo. Neither die has an internal DC-blocking high-pass filter (measured DC +9.1M..+9.8M left, -14.2M..-17.1M right). Raw WAVs and ratios are kept on the Jetson in `~/mic_fingerprints/` (`inmp441_left_20261231.wav`, `newmic1_left_20261231.wav`, `fp_stereo_i2s.wav`, `fp_stereo_leftj.wav`, `fp_stereo_silence.wav`, `posthpf_ratios.txt`).
- **Raw stereo:** right AC RMS 24.4M-26.9M vs left 6.4M-6.9M (~3.8x), spectral peaks at 0.4 Hz and 2.8-3.2 Hz (Jetson fan buffeting near the mics), L/R correlation 0.17-0.27. `left-j` stereo is ruled out (saturates near int32 limits).
- **Post-HPF check (offline, 2nd-order Butterworth 100 Hz, sosfiltfilt, skip first 0.5 s):** silence - left RMS 552512, right 1082492, R/L 1.959 (+5.84 dB); ambient - left 527026, right 1083505, R/L 2.056 (+6.26 dB). Speech band 300-3400 Hz on the filtered signal: ratios 1.933 / 1.960 (+5.7/+5.9 dB); 100-8000 Hz: 1.989 / 2.086. L/R correlation after HP: 0.620 (silence) / 0.645 (ambient) - the pair is well matched in-band. The ~6 dB ratio is an ambient/fan + placement measurement, not an equal-distance spoken calibration, so the implied ~0.5 right-gain-to-match-left is NOT applied as a speech gain.
- **Production decision:** `MIC_DOWNMIX=avg` via drop-in `zz-mic-downmix-avg.conf` (MIC_CHANNELS=2, AEC_CHANNELS=2). Mono fallback is `left`; **right-only is ruled out** by the stereo capture (DC -14M..-17M, dominant infrasonic AC) - no live right-only test is needed. No per-channel gain normalization is applied: the path is avg downmix + WebRTC AEC, not a phase-sensitive beamformer, so raw gains stay untouched.
- **Pipeline as-is:** PipeWire `libpipewire-module-echo-cancel` (WebRTC AEC) -> `app/mic_array.py` avg downmix -> Silero VAD (tinyasr) with the `chunk_rms` energy gate on the AEC-processed `vad_raw` in `app/pipeline.py`. There is no explicit high-pass filter in app code (no scipy/butter/highpass usage); the AEC tap upstream of VAD handles the DC/infrasonic content in practice - live `avg` test phrases transcribed correctly (STT ~0.06-0.14 s), mic_health 32 chunks/s, drops=0. Opposite DC polarity also partially cancels in avg (net ~-3M vs -15.6M for right alone).
- **Optional future safeguard (NOT implemented):** only if fan ramps ever trigger false `speech_start` events, add a causal/stateful 100 Hz 2nd-order Butterworth high-pass on `vad_raw` immediately before `chunk_rms` in `app/pipeline.py` (streaming filter state, not filtfilt). An equal-distance spoken calibration is likewise only needed if beamforming/differential noise cancellation is added later.
## WebUI text chat test input (Jan 1 2027)

- **UI:** a Send row under the Conversation panel (`static/index.html`, `chatTextForm`): type and press Enter or Send; a status line reports queued/error. Replies arrive over the existing WebSocket (`transcript`/`token`/`done`) exactly like voice turns.
- **API:** `POST /api/chat/text` with JSON `{"text": "..."}` -> `202 {ok:true, queued:true}`; `400` for empty text or >1000 chars; `409` when the queue is full; same `GOLOVA_CONTROL_TOKEN` check as the control API (`403`, and the UI prompts for the token). Runners that never call `configure_text_input` (e.g. the minimal runner) return `501`.
- **Behavior:** the text is queued FIFO (maxsize 4) and the main loop runs it through `process_utterance(text_input=...)` - the same camera/VLM/tools/history/TTS path as a transcribed utterance, skipping STT, VAD, mic gain and voice enrollment. The broadcast transcript carries `source:"text"` (UI meta shows text input). A text turn waits for any in-progress voice turn to finish; voice barge-in can still interrupt it, and the reply is spoken via TTS.
- **Verified live Jan 1 2027:** endpoint checks (400 empty/too-long, 202 queued, 409 busy) plus a live POST that went thinking -> speaking -> listening with a streamed + spoken reply (TTS done) and no STT call.
## Silero ONNX TTS backend - eugene default (Jan 2 2027)

Supersedes the Piper-default TTS statements in earlier sections. Piper remains available as fallback.

- **Why:** Piper Russian pronunciation was unsatisfying. A/B test (Jan 2 2027): same 5 phrases synthesized with Piper dmitri and Silero ONNX `aidar`/`eugene`, played through the speaker; samples kept in `~/silero-test/samples/` and `~/silero_samples/` (SMB share). Eugene was judged better and integrated.
- **Backend:** `app/silero_tts_client.py` - Silero v5_6_ru exported to ONNX via `silero-onnx-tts` 0.10.0 (CPU onnxruntime, no torch at inference), subclassing `PiperTTS` so sentence splitting, paplay playback to `echo-cancel-sink` and barge-in/stop generation handling are unchanged. Output is 48 kHz only; synthesis chunks text to <=120 chars (Silero ~140-symbol limit) and concatenates PCM. Default speaker `eugene` (male; also aidar/baya/kseniya/xenia).
- **Selection/fallback:** launcher RU branch exports `TTS_BACKEND=silero` and `SILERO_SPEAKER=eugene`. Startup tries Silero first; any load failure falls back to Piper with a log line. `TTS_BACKEND=piper` forces the old path. Persisted `tts_voice` in runtime_settings now holds a speaker name when Silero is active (currently `eugene`).
- **Install/model:** PyPI has no usable `silero-onnx-tts` wheel here, so it is installed from git pinned at `5449bae2b4afe742185ad39f9d817c3565f6232d` (see requirements.txt) plus soundfile/num2words; onnxruntime is the system 1.32.0. Model bundle (294 MB, verified by the library downloader) lives at `~/golova/models/silero_onnx/v5_6_ru`; overrides via `SILERO_ONNX_MODEL_DIR` / `SILERO_ONNX_VERSION`.
- **Runtime facts:** load ~4.8 s, ~503 MB RSS standalone; with Qwen running, ~1.7-1.9 GB RAM remains available. UI voice dropdown is backend-aware (control payload lists Silero speakers when the Silero backend is active; switching persists `tts_voice`). Thinking filler is regenerated with the active speaker voice (cache meta `voice=eugene`).
- **Verified live Jan 2 2027:** client test (load, long-sentence chunked synth, aidar switch, bogus-speaker rollback, eugene restore), service restart log `TTS: Silero ONNX v5_6_ru speaker=eugene ready`, voices API active=eugene, aidar->eugene switch round-trip, and a live text turn (speaking -> listening, tts done).
- **Rollback:** set `TTS_BACKEND=piper` (launcher env / systemd drop-in) and restart `golova-audio`; the original Piper voices/models are untouched. Test artifacts remain in `~/silero-test/` (repo clone, pylib, samples, unused v5_6_ru.pt).
## Chat tokens before TTS playback (Jan 2 2027)

- **Silero synthesis moved to a subprocess** (`app/silero_worker.py`, JSON-lines PCM protocol like the Piper worker; `app/silero_tts_client.py` spawns/controls it). In-process ONNX synthesis (~1.1 s/sentence of Python/ORT work in the main process) stalled the translator thread that broadcasts chat tokens, so WebUI bubbles appeared only during/after playback. Main-process RSS during synthesis dropped from ~503 MB to ~29 MB.
- **Broadcaster queue is frame-aware** (`app/web.py`): on a full client queue the oldest queued *frame* is evicted first, and an incoming frame is dropped rather than evicting chat/status messages - camera frames can no longer push out transcript/token/done messages.
- **Frontend safety net** (`static/index.html`): `onDone` now renders `msg.ru`/`msg.en` into a bubble if no token bubble exists (dropped-token fallback) instead of silently showing nothing.
- **Presence greeting/follow-up** (`app/presence.py`): the token is posted right before playback starts in `_generate_and_speak`; `_broadcast_presence` then sends only `done` (no duplicate token), and a barge-in interrupted playback sends an interrupted `done` to finalize the bubble.
- **Verified Jan 2 2027:** chat text turn - tokens at 4.58/5.34/5.64 s after connect (POST at 1.08 s) vs done at 17.28 s; presence greeting - token at 6.97 s vs done at 14.77 s (tts=7.81 s). Bot text now posts as soon as each sentence is generated, before its TTS playback.
## Boot greeting re-rendered with Silero Eugene (Jan 2 2027)

- `assets/boot_golova.wav` (`Golova vklyuchaetsya.` startup phrase) was regenerated with Silero ONNX speaker `eugene` via `scripts/generate_boot_wav.py --backend silero --speaker eugene` (the script keeps `piper` as its default backend). Output format unchanged: 22050 Hz mono 16-bit (resampled from 48 kHz), 1.33 s, peak 25983. The previous Piper-Dmitri rendering is backed up on the Jetson at `~/boot_golova_piper_dmitri.wav.bak` (outside the repo).
- Presence greeting/follow-up now logs the live TTS speaker/provider at speak time (`[presence] tts speaker=... provider=...`) so the greeting voice can be verified from the log; presence and chat share the same TTS object/speaker.
- Verified by service restart: `[boot] played .../assets/boot_golova.wav` with the new Eugene rendering audible at startup.
## Chimera singing - sing_song tool (Jan 2 2027)

- **What it is:** ask Golova to sing (voice or typed WebUI text) and it announces the song, renders it with Chimera in the background, plays it to the TTS sink, then stops - the announcement is the only assistant message, no text after the song. Implemented as a *terminal* tool: `run_tool_loop` stops on `terminal: True` (no second LLM round); history stores user + assistant announcement with `tool_calls=[sing_song]` + compact tool JSON (no trailing assistant message).
- **Chimera build (Jetson aarch64):** `scripts/setup_chimera.sh` (idempotent) - rustup stable (apt rustc 1.75 is too old for edition 2024), clone `jamesondh/chimera-vocal-synth` to `~/chimera`, `cargo build --release -p chimera-cli -j 2` with thin-LTO/codegen-units=16 overrides, installs `/usr/local/bin/chimera`. Do **not** use the chimera.audio install.sh (plugin, macOS/x86_64) and do not apt-install rustc. Dictionaries are built into the binary; renders are CPU-only 48 kHz mono WAVs via `render notes`.
- **Templates:** `config/song_templates.json` - sad (male, Am, 76 bpm, 16 syllables), happy (female, Gm, 108 bpm, 16, original Russian text), weird (child, Ebm, 168 bpm, 14, scat). Fallback lyrics are pre-stressed with combining acute U+0301 (and ё is always stressed); `app/songs.py` validates schema, disjoint keywords, chord coverage and vowel==sounding-note counts at load. Custom lyrics from the model are cleaned, capped (<=140 chars / <=24 vowels, else fallback), and notes are generated over the template chord progression; a Chimera syllable/note mismatch is parsed and the notes are refitted once.
- **Flow:** forced sing intent (`is_sing_intent` before vision) or model tool call -> render starts in a background thread while the announcement (`Сейчас Голова исполнит ... песню...`, third person) is spoken through the normal TTS path to `TTS_SINK` -> song plays via `paplay` registered in `TurnControl` (cancel kills playback + render subprocess, temp dir always deleted). Render failure before the announcement degrades to the single apology `Голова не смогла спеть.`; failure after it speaks the apology next.
- **VAD during song:** `vad_loop` pauses Silero while `song_playing` (no self-trigger, no speech_active). Optional RMS barge-in monitor (`SONG_BARGE_IN=1`, AEC only) keeps a pre-roll ring and latches barge-in at `SONG_BARGE_RMS_THRESHOLD` sustained `SONG_BARGE_MS`; it ships **off** (`0`) until calibrated - watch `song barge monitor rms=...` debug logs during a song with the user silent and set the threshold 5-10x that floor. With AEC disabled the monitor must stay off.
- **Env:** `ENABLE_CHIMERA=1` (0 removes the tool), `CHIMERA_BIN=/usr/local/bin/chimera`, `CHIMERA_TIMEOUT_SECS=60`, `SONG_TEMPLATES_PATH=config/song_templates.json`, `SONG_BARGE_IN=0`, `SONG_BARGE_RMS_THRESHOLD=0.02`, `SONG_BARGE_MS=350` (launcher defaults in `scripts/start_minimal_audio.sh`).
- **Tests:** `scripts/test_songs.py` (templates/vowels/select/generate/announcement/terminal loop/mismatch/forced intent) plus live checks: Chimera syllable counts match templates (16/16/14), all three templates render (sad 14.1 s, happy 10.1 s, weird 6.1 s, 48 kHz mono).
- **Verified live Jan 2 2027:** WebUI text turns «спой песенку» and «Спой грустную песню про родину» - announcement spoken, song played to completion ([sing] playback done), terminal history committed (user + assistant tool_call + tool + announcement = 4 messages), no post-song assistant text, stage back to listening. One generic attempt was cancelled by a spurious VAD barge-in at THINKING start (empty 0.74 s segment); retry succeeded - pre-existing barge-in sensitivity, not sing-specific.
## Song pitch -12 semitones and maximum volume (Jan 2 2027)

- **Pitch:** all templates transposed down 12 semitones in `config/song_templates.json` (`chord_tones` and `notes_fallback`; key/chord names unchanged - pure octave shift) so the singing sits closer to Silero Eugene's speaking timbre. Ranges now: sad 45-55, happy 51-62, weird 49-58. All three still render cleanly (rc 0) and were auditioned through the speaker.
- **Volume:** every Chimera render is peak-normalized to **0.99 full-scale** in `app/songs.py` (gain capped at x8) right after rendering, and song playback uses `paplay --volume=65535` - the previously quiet child-voice template (peak 0.261) now also hits full scale.
- **Verified Jan 2 2027:** standalone render peak 32439/32767 = 0.99 FS; live `спой странную песенку` turn at maximum volume (announcement + song, [sing] playback done, terminal history committed, stage listening).
## Song generation/singing status - LED ring + WebUI (Jan 2 2027)

- Presentation-layer stages (pipeline state machine unchanged, busy/barge-in semantics preserved): a `song_generating` event (set/cleared by render-thread callbacks in `app/songs.py` `start_render`/`prepare_sing_terminal`) shows WebUI stage `generating` (`Generating song...`) and LED `GENERATING` (pink-magenta reverse comet); the existing `song_playing` event shows stage `singing` (`Singing...`) and LED `SINGING` (saturated orange equalizer bounce). Priority in `_current_stage`: singing > generating > pipeline state; the status broadcast loop drives the LED overrides and restores the pipeline-state LED on exit, and `_on_state_change` respects active overrides.
- Verified live Jan 2 2027: happy sing stage sequence listening -> thinking -> generating -> singing -> listening (playback done, happy 10.1 s); `scripts/test_leds.py` and `scripts/test_songs.py` pass.
## Song pitch aligned (all male), early boot greeting, LED boot/idle (Jan 2 2027)

- **Pitch:** Chimera's female/child voices shifted the perceived pitch up (measured happy F0 median 220 Hz vs sad 133 Hz at the same -12 transposition, because its melody also sat higher). All templates now use voice `male` and tessitura aligned to the sad register (happy an extra -8, weird an extra -4 semitones beyond the uniform -12; median MIDI 48/49/49.5, measured F0 medians 133/138/147 Hz). All render cleanly; the weird template's peak also recovered (0.75 with male vs 0.261 with child).
- **Boot greeting early:** `play_early_boot_greeting` runs right after AmpMute creation at process start - unmute SD, settle, play `Голова включается` - **before** the LED ring is created/animated and before model loading. `complete_startup_audio` skips the replay on success (retries at the ready point only on failure). Verified log order: SD high (early) -> boot played -> LED ring ready.
- **LED BOOT fill loops** until `leds.ready()` (no auto-IDLE pause mid-load; the animation thread runs independently of loading).
- **IDLE is now dim red**: `C_IDLE=(255,0,0)` breathing at 20-30% brightness (was warm amber up to 100%).
## TTS volume tools and 100% = full output (Jan 2 2027)

- **Tools:** `get_tts_volume` / `set_tts_volume` (`app/tools.py`) read/set the physical output sink volume via `pactl` - the same sink the WebUI slider controls (never the virtual AEC sink). `set_tts_volume` clamps 0-100 where **100 = full-scale output**; the forced path parses free-form requests (`на 100 процентов`, `максимум`=100, `половина`=50, relative громче/тише = +/-10). After a volume tool runs, the current speaker state is re-broadcast so the WebUI slider stays in sync. Both tool names are listed in the prompt pack's system prompt (the pack validator requires explicit listing).
- **100% means 100%:** TTS playback (`PiperTTS.play_file`, inherited by Silero) now pins `paplay --volume=65536` and song playback likewise, so a remembered per-stream volume can never attenuate speech below the sink level; the WebUI slider / sink volume then scales TTS and Chimera together (intentional exceptions: thinking filler at 40% stream, boot WAV at 50% stream).
- **Verified live Jan 2 2027:** text turns `какая сейчас громкость` (90%), `установи громкость на 100 процентов` (sink confirmed 100%), restored to 90%. `scripts/test_volume_tools.py` (mocked pactl) and `scripts/test_tools.py` pass.
## Simple volume replies (Jan 2 2027)

- Volume tool results are now exactly `громкость N` (no % sign or extra words - nothing for TTS to spell), and forced volume turns speak that result **directly** without an LLM paraphrase round (`direct_answer` in `process_utterance`; the term history commit still stores user + tool_call + tool + assistant). The prompt pack also instructs the exact `громкость N` format for model-called volume tools.
- Verified live via WebSocket: `какая сейчас громкость` -> token `громкость 90`, `установи громкость на 60 процентов` -> `громкость 60` (sink confirmed 60%), restored to the previous level with the same exact-format reply.
## Click-free early boot greeting at full volume (Jan 2 2027)

- **Click fix:** the early boot greeting caused a loud pop (amp unmute / cold PipeWire graph start). `play_early_boot_greeting` now primes the sink with 0.8 s of silence **while the amp is still muted** (clocks/graph start silently), then unmutes SD and settles >=300 ms before`Голова включается`. Log order on restart: `audio sink primed` -> `SD GPIO high (early)` -> `boot played` -> `early greeting played` -> `status ring ready`.
- **Volume:** boot playback stream volume raised from 32768 (50%) to **65536 (100%)** - the launcher default `BOOT_SOUND_VOLUME` and the code default - so the greeting/output matches live TTS at the same sink level. `scripts/generate_boot_wav.py` now also peak-normalizes the generated asset to 0.99 FS; the current `assets/boot_golova.wav` was regenerated that way (peak 32439/32767, 22050 Hz mono). Previous renders are backed up outside the repo: `~/boot_golova_eugene_v1.wav.bak` (unnormalized Eugene) and `~/boot_golova_piper_dmitri.wav.bak` (original Piper).
## Compact Russian prompt + relaxed first person (Jan 2 2027)

- `prompts/golova.json` system prompt replaced: mixed EN/RU ~4143 chars -> compact Russian-only 2553 chars (~638 est. tokens), each rule stated once (identity/self-model, mostly-third-person with occasional natural я, ты-addressing, name ownership, gender, no reasoning/tool-status leaks, value-only tool answers, camera/location cascade, small-detail/repeat honesty, greeting, honest rules disclosure). Tool names are listed bare in the prompt (pack validator requires explicit listing); sing/volume calling instructions live in the `sing_song`/`get_tts_volume`/`set_tts_volume` tool descriptions in `app/tools.py`.
- `sanitize_assistant_text` no longer rewrites first person to third person (я/меня/мне/мой and verb forms pass through unchanged). Kept: `<think>` stripping, reasoning-leak sentence filter, degree-symbol spelling, identity inversion `Голову зовут X -> Тебя зовут X`, gender-verb fix, вы->ты, sentence dedupe.
- Live tuning after first checks: name disambiguation rule added (`как меня зовут` is the interlocutor's name via recall_memory; never answer «у меня нет имени» about oneself) and greeting rule strengthened (start with a greeting word, one frame detail, no room inventory, no uncertain name). Verified: `как меня зовут` -> «Тебя зовут Александр.», `привет` -> «Привет. Я вижу тебя.», volume still exact `громкость N`. Tests updated: `test_streaming` first-person cases now assert unchanged text; `test_prompts` needles/tools/reload fixtures updated.
## Prompt review fixes: sing trigger, greeting, name phrasing (Jan 2 2027)

- `sing_song` added to the system-prompt trigger clause (`память, громкость или просьба спеть`) - previously it was only in the bare tool-name list and its tool description, a likely miss for a 2B model on non-forced phrasings.
- Greeting rule loosened from `one frame detail` to `describe what you see - briefly, without listing the whole room` (still: greeting word first, no uncertain name). Verified live: `привет` -> «Привет! Я вижу тебя, сидящего без рубашки за столом, рядом с ноутбуком.»
- The quoted negative example was removed: instead of `never answer «у меня нет имени»` the rule now says `Себя называй только Голова; на вопрос «как тебя зовут» отвечай «Голова»`. Verified: `как меня зовут` -> «Тебя зовут Александр.»; volume replies unchanged (`громкость N`); a weird sing still plays end-to-end after the prompt change.
## Multi-verse songs + composed lyrics (Jan 2 2027)

- **Templates schema v2** (`config/song_templates.json`): each mood has a `verses` array of 3 original Russian verses (pre-stressed with U+0301, ~14-16 syllables/verse) plus `verse_rest=[0,2]` inserted between verses at render time. No scat, no forced «Голова» mention (zero occurrences), moods: sad = night/road/home, happy = sun/day/joy, weird = dream/cat/moon/clouds - all real words. Loader validates exactly 3 verses for v2 (v1 files still load as a single verse). Chimera syllable counts verified per verse (sad 16/15/14, happy 16/15/15, weird 14/15/14) and a full 3-verse sad render measured 41.8 s audio / 25.5 s render wall time.
- **`sing_song` verses parameter:** `verses` 1-3 (default 1, also detected from the request text: `из трёх куплетов`/`длинную песню` -> 3). Template mode concatenates verses with rests (final note 2 beats); the announcement reflects length (`песню из двух/трёх куплетов`, plus `Это займёт немного времени` for 3 verses, since render+announcement gap can be ~20 s). Custom `lyrics` always render as a single verse regardless of `verses`.
- **Compose mode:** the tool description no longer forbids writing text - if the user asks to compose, the model passes its own short Russian `lyrics` (2-4 lines, about the theme, no Голова unless asked). The system prompt adds: `Если просят сочинить песню — передай свои строки в lyrics, а не пустой запрос.`
- **Timeouts:** `CHIMERA_TIMEOUT_SECS` launcher default raised 60 -> 90; without the env var the per-song timeout computes as 30 + 25 x verses.
- **Verified live Jan 2 2027:** `спой песню из трёх куплетов` -> announcement «...из трёх куплетов... Это займёт немного времени», happy 3-verse playback 30.1 s; `сочини песню про кота` -> model-supplied lyrics (single verse, about a cat, no Голова), playback 6.8 s. `scripts/test_songs.py` covers v2 schema, no-scat/no-Голова lyrics, verse concat, announcements by length, custom-lyrics single-verse, verse detection, timeouts and the updated tool description.
## Song lyrics printed to chat (Jan 2 2027)

- When song playback starts, the runner broadcasts a `song_lyrics` WebSocket message (mood, display lyrics with stress marks stripped, duration); the WebUI renders it as an italic lyrics block inside the assistant bubble immediately - before/during the song, not after `done`. If that message is missed, `onDone` renders the same block from the done payload's `song.lyrics` (deduplicated).
- Verified live Jan 2 2027: weird sing - announcement token at 4.48 s, `song_lyrics` at 8.69 s (verse 1 text, no stress marks), `done` with song metadata at 14.82 s.
## Compose debug, greeting race/name fixes (Jan 2 2027)

- **Compose diagnostics:** `_compose_lyrics` now logs `[compose] llm_raw=... chars/vowels` and parsed block counts; Chimera renders log `[chimera] rc=...` and wav/duration, so compose failures are visible in the service log instead of silent.
- **Greeting name safety:** presence greeting variants for unknown people now say `Имя не называй совсем: ты его не знаешь. Никогда не говори о себе «Меня зовут …».`; return-visit hint drops the stored look description (third-person source) and names the person once only if the name is in the prompt. The chat greeting rule likewise only names when the name was passed in the message or already spoken in the conversation, and never invents names.
- **Sanitizer identity safety nets:** `Меня зовут <Name>` (Name != Голова) -> `Голова`, and `Голова + first-person verb` (вижу/знаю/...) -> third-person verb form. General first person remains allowed.
- **Greeting/sing race:** presence re-checks pipeline-busy and FSM state immediately before speaking (a user turn started during greeting VLM generation now aborts the greeting before any token is posted), and `last_utterance_at` is stamped at turn start, not only at turn end.
- **Verified live Jan 2 2027:** compose path succeeds end-to-end ([compose] llm_raw logged, [chimera] rc=0): «сочини песню про кота» produced model lyrics about a cat (weird and happy attempts, 8.4s/17.1s renders) with announcements «...про кота.»; greeting race recheck and unknown-name stripping are in the presence speak path (greeting aborted if a user turn started during generation).
## Self-echo during TTS: 48 kHz PipeWire capture + echo filter (Jan 2 2027)

- **Root cause:** PipeWire capture ran `parecord --rate=16000 --channels=2` against the 48 kHz echo-cancel source; measured live, 16 kHz stereo leaked TTS echo into `i2s_aec_source` (rms 0.007, peak 0.11, roughly 25 dB cancellation) while 48 kHz stereo / 16 kHz mono stayed clean (~4e-5). The leak triggered barge-in and STT transcribed the bot's own lines as user speech («Сейчас Канова.» / «С ноутбуком...»).
- **Fix:** `MicRecorder` now captures the PipeWire AEC source at its native **48 kHz** (`--rate=48000`, `MIC_PW_CAPTURE_16K=1` reverts) and runs the same 65-tap 300-3700 Hz FIR band-pass + 3:1 decimation used by the ALSA path, emitting 512-sample 16 kHz mono chunks. Measured live residual after fix: rms 5e-05 - echo no longer reaches VAD (text turn with full TTS playback produced zero speech_start/barge-in events).
- **Safety net:** self-echo transcript filter - bot-spoken text (`token`/`done` broadcasts) is recorded with timestamps; a transcript arriving within 25 s that matches recent spoken text (exact substring, or word-coverage with softer fuzzy threshold while the bot spoke in the last 4 s) is dropped with `[echo] dropped self-echo transcript=...` instead of becoming a user turn.
