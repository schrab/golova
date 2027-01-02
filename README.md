# Golova — Web Vision Chat on NVIDIA Jetson (EN + RU)

Minimal, self-contained web vision chat for an NVIDIA Jetson Orin Nano with an IMX219 CSI camera (USB webcam fallback):
live camera feed in the browser, Silero VAD, tinyasr Russian STT (INT4 Zipformer CPU, ~0.1 s/turn; faster-whisper CUDA/CPU fallback),
Qwen3.5-4B VLM served by `llama-server` (live default since Dec 29 2026: Q4_K_M + mmproj Q8_0, `-t 4 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 --reasoning off`; answers Russian directly — `VLM_DIRECT_RU=1`; Qwen3.5-2B, Qwen3-VL-2B and memory-light LFM3-VL-2B remain switchable profiles),
with Piper Russian TTS. In Russian mode complete VLM sentences are sent to the UI/Piper as they stream,
overlapping TTS with VLM generation. The previous stack — Cosmos-Reason2-2B + the Russian "translation sandwich"
(Whisper translate ru→en → VLM → CTranslate2 opus-mt-en-ru) — remains available as a one-command revert
(`scripts/switch_vlm.sh cosmos`, `VLM_DIRECT_RU=0`).

A2 adds a presence loop: ONNX face detection/embedding and speaker embedding enroll people automatically,
greet a sustained face in a curious host voice, learn their name, remember a short look description and
context facts told to them, and recognize them on return visits.

The Web UI (`static/index.html`) is branded **Golova**: left column = camera + live System Resources (CPU/GPU/RAM/CPU temp/Power bars + compact STT/VLM/TTS/VAD info grid), right column = combined two-column Controls panel (audio + camera/VLM/TTS/actions, live STT status + Mute mic in its header) + Conversation (chat visible on 1920×965).

No Reachy robot control/motors, no wake word.

> Based on [NVIDIA-AI-IOT/reachy-mini-jetson-assistant](https://github.com/NVIDIA-AI-IOT/reachy-mini-jetson-assistant)
> (Apache-2.0). See `LICENSE`, `NOTICE`, `THIRD-PARTY-NOTICES.md`.

## Architecture

| Component | File | Port |
|---|---|---|
| VLM server (default: Qwen3.5-4B Q4_K_M + mmproj Q8_0, llama.cpp, direct Russian; `-t 4 -ngl 99 -fa on -ctk q8_0 -ctv q8_0`) | `deploy/qwen35-4b.service` | 8090 |
| VLM server (lightweight/fast profile, live active during verification: LFM3-VL-2B Q4_K_M + mmproj Q8_0, llama.cpp b13805, direct Russian) | `deploy/lfm3-vl-2b.service` | 8090 |
| VLM server (switch alternative, installed/disabled: Qwen3.5-2B Q4_K_M + mmproj Q8_0, direct Russian) | `deploy/qwen35-2b.service` | 8090 |
| VLM server (switch alternative, installed/disabled: Qwen3-VL-2B Q4_K_M + mmproj Q8_0, direct Russian) | `deploy/qwen3vl-2b.service` | 8090 |
| VLM server (revert: Cosmos-Reason2-2B + CT2 sandwich) | `deploy/cosmos-llama.service` | 8090 |
| Minimal vision-only web chat | `run_web_vision_chat_minimal.py` | 8091 |
| Audio web chat (Russian sandwich + Piper TTS + A2 presence) | `run_web_vision_chat_audio.py` | 8092 |
| A2 presence/auto-enrollment (ONNX CPU) | `app/presence.py`, `app/recognition.py` | — |

```
I2S2 mic (INMP441, left ch) -> arecord hw (native S32_LE 2ch 48k) -> (L+R)/2 + 65-tap band-pass FIR (300-3700 Hz) + 3:1 decimation -> 16k mono -> gain (MIC_GAIN=30, tanh) -> Silero VAD (adaptive noise floor, never paused; webrtc AEC route default AEC_ENABLED=1, AEC_ENABLED=0 opts out to raw I2S)
Silero VAD -> tinyasr en-ru-uk (INT4 Zipformer CPU; direct_ru language=ru task=transcribe; stt_time ~0.1 s) / faster-whisper fallback (CUDA fp16 worker, CPU fallback; task=translate in sandwich mode) -> RU transcript (UI/log)
VAD speech_start during THINKING/SPEAKING -> barge-in: stop filler/paplay, cancel streaming/TTS, done{interrupted:true}, next utterance
Camera (IMX219 CSI via nvarguscamerasrc/GStreamer) + RU transcript -> Qwen3-VL-2B (:8090) -> RU answer (streamed, direct_ru; VLM_DIRECT_RU=1)
  THINKING (after STT, before first TTS sentence) -> cached vowel-cycle filler "Ааа… Ооо… Ууу… Ыыы" via paplay on TTS_SINK (looped, volume 0.4)
complete RU sentence -> WS token + Piper TTS queue (direct_ru: no translation stage)
  (sandwich revert: task=translate -> Cosmos -> EN answer -> CT2 opus-mt-en-ru -> RU sentence)
Piper TTS worker (ru_RU-dmitri-medium) -> paplay --device=TTS_SINK (echo-cancel-sink while AEC active; physical I2S sink when AEC_ENABLED=0; starts while VLM still generating)

Presence path (A2, ENABLE_PRESENCE=1):
Camera frame -> UltraFace RFB-320 -> pick_best -> sustained face 3s -> face embedding (w600k_mbf):
  new face -> persons row + async look description (VLM <=15 words)
  known face -> encounter_count++ + look_description/name in prompt
-> curious host greeting (rotating variant; VLM + Piper TTS — Russian prompts in direct_ru mode, CT2 en->ru in sandwich mode; mic never paused, presence blocked while turn state != IDLE)
-> utterance >=1.5s -> WeSpeaker ResNet34 voice embedding stored (lazy model load)
-> post-response name extraction (regex + VLM fallback) -> persons.name
-> face absent >5s -> ready for the next person (leave/reset only, no repeat while present)
-> silent >=12s while still present -> one follow-up (previous question shortened in prompt) -> stop
-> context statement ("this is ...", "we are in ...") -> small VLM fact extraction -> facts table -> next prompt
```

English mode (`ASSISTANT_LANG=en`) skips translation and TTS and uses `base.en` STT.

## Repository layout

```
golova/
├── run_web_vision_chat_audio.py    # audio chat: VAD + STT + translation sandwich + TTS (port 8092)
├── run_web_vision_chat_minimal.py  # vision-only chat (port 8091)
├── app/
│   ├── audio.py, camera.py, config.py, llm.py, pipeline.py, web.py
│   ├── stt.py                      # STT backend selector: tinyasr (ru) / faster-whisper (CUDA worker/CPU), env STT_BACKEND
│   ├── tinyasr.py                  # ctypes wrapper for /opt/tinyasr/libtinyasr.so (INT4 Zipformer, VAD, tinypar)
│   ├── stt_cuda_worker.py          # resident CUDA Whisper subprocess (isolated CUDA CTranslate2 wheel)
│   ├── translate.py                # CT2 en->ru MarianMT translator (lazy-loaded; dormant sandwich path only)
│   ├── streaming.py                # incremental sentence splitter + streaming translation/TTS pipeline
│   ├── recognition.py              # ONNX UltraFace + InsightFace w600k_mbf + WeSpeaker ResNet34 + NumPy fbank
│   ├── presence.py                 # presence loop, RuntimeState, DescriptionWorker, name extraction
│   ├── piper_tts_client.py         # Piper worker client + sentence splitting + paplay
│   ├── piper_worker.py             # Piper subprocess worker (JSON lines)
│   └── memory.py                   # SQLite memory (events, daily summaries, persons) + prompt builder + summary worker
├── static/index.html               # web UI
├── config/*.yaml                   # VAD and app settings
├── scripts/
│   ├── start_minimal_audio.sh      # launcher (Russian defaults, env-overridable)
│   ├── setup_i2s_audio.sh          # optional 40-pin I2S2 mic/DAC route + i2s_mic/i2s_out PulseAudio nodes
│   ├── i2s2_4pin.dts               # source for custom 4-pin I2S2 DT overlay (header pins 12/35/38/40)
│   ├── start_minimal_ws.sh         # launcher for vision-only chat
│   ├── download_models.py          # download CT2 en->ru, Piper voice, A2 face/voice ONNX models
│   ├── setup_cuda_stt.sh           # isolated CUDA CTranslate2 + cuDNN setup / --check
│   ├── smoke_test.py               # smoke test (translator, Piper, STT, VLM health, memory, A2 assets)
│   ├── test_stt_config.py          # STT_DEVICE/STT_COMPUTE resolution tests
│   ├── test_tinyasr.py             # tinyasr backend selection/load/transcribe tests (boot WAV -> «Голова включается.»)
│   ├── test_streaming.py           # offline streaming translation/TTS pipeline tests
│   ├── test_recognition.py         # offline ONNX face/voice tests (5 cases)
│   ├── test_camera.py              # offline Camera CSI/GStreamer + aspect tests (5 cases)
│   ├── test_presence.py            # offline presence/variants/follow-up/facts/name tests (28 cases)
│   └── test_memory.py              # offline memory tests (36 cases, temp DBs)
├── deploy/qwen35-4b.service        # systemd unit for llama-server :8090 (live VLM: Qwen3.5-4B, -t 4 -ngl 99 -fa on -ctk q8_0 -ctv q8_0)
├── deploy/lfm3-vl-2b.service       # systemd unit for llama-server :8090 (LFM3-VL-2B, upstream b13805, -t 4 -ngl 99)
├── deploy/qwen35-2b.service        # systemd unit for the Qwen3.5-2B switch alternative (disabled by default)
├── deploy/qwen3vl-2b.service       # systemd unit for llama-server :8090 (Qwen3-VL-2B switch alternative)
├── deploy/cosmos-llama.service     # systemd unit for llama-server :8090 (revert: Cosmos-Reason2-2B)
├── models/face/, models/voice/     # A2 ONNX models (gitignored, fetched by download_models.py)
├── docs/                           # project documentation (start with Web-Vision-Chat-Documentation.md)
├── voices/*.onnx.json              # Piper voice configs (large .onnx ignored, fetched by download_models.py)
├── requirements.txt
└── .gitignore
```

Models and large binaries are **not** committed (see `.gitignore`):
- VLM GGUF/mmproj: `~/models/Qwen3-VL-2B-GGUF/` (Qwen3VL-2B-Instruct-Q4_K_M.gguf 1.11 GB + mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf 0.45 GB; default)
- VLM GGUF/mmproj (revert): `~/models/Cosmos-Reason2-2B-GGUF/` (1.28 GB + 0.82 GB)
- CT2 en->ru: `~/models/ct2/opus-mt-en-ru/` (82 MB, fetched by `scripts/download_models.py`)
- Piper voices: `voices/ru_RU-dmitri-medium.onnx` (63 MB), `voices/ru_RU-denis-medium.onnx` (63.3 MB), and `voices/ru_RU-ruslan-medium.onnx` (63.2 MB) (+ `.onnx.json` configs), fetched by `scripts/download_models.py`
- Whisper `small`: auto-downloaded by faster-whisper to `~/.cache/huggingface/` on first use
- A2 ONNX models in `<repo>/models/` (gitignored, `scripts/download_models.py`):
  - `models/face/version-RFB-320.onnx` (UltraFace RFB-320 detector, 1.1 MB)
  - `models/face/w600k_mbf.onnx` (InsightFace MobileFaceNet embedder, 13.6 MB, 512-d)
  - `models/voice/wespeaker_resnet34.onnx` (WeSpeaker ResNet34 speaker embedder, 26.5 MB, 256-d)
- CUDA CTranslate2 wheel (JetPack 7.2 / CUDA 13.2 / sm_87): extracted to `~/golova-cuda/ct2` by
  `scripts/setup_cuda_stt.sh`, never installed into site-packages (main environment keeps CPU CT2 4.9.4)

## Camera (IMX219 CSI / GStreamer)

The audio chat uses CSI capture by default (`app/camera.py`, `CAMERA_SOURCE=auto` tries CSI before
USB/V4L2). **Default since Dec 26 2026 is the recommended 4:3 preset** `1232p30_4x3_640x480` (sensor mode 3, 1640×1232@30 → 640×480) selectable live in the Web UI Controls panel; the older 16:9 default (mode 2, 1920×1080@30 → 640×360) and other presets are listed below. Historical 16:9 capture pipeline:

```
nvarguscamerasrc sensor-id=0 ! video/x-raw(memory:NVMM), width=1920, height=1080, framerate=30/1 !
nvvidconv ! video/x-raw, format=BGRx, width=640, height=360 !
appsink drop=true max-buffers=1
```

- `nvarguscamerasrc` mode 2 (1920×1080@30) gives the full 16:9 sensor view; `nvvidconv` scales on VIC to
  **640×360 BGRx** (no crop/stretch), and `Camera` copies/slices BGR once per capture
  (`np.ascontiguousarray(frame[:, :, :3])`) before storing, so consumers never read a moving BGRx buffer.
  `get_frame()` still returns BGR `numpy` frames `(360,640,3)`; `capture_fps=10` (was 3) so the 10 fps WS
  frame stream delivers distinct frames (verified 26/26 unique in 2.55 s). `fit_frame` center-crops only if an
  input aspect differs.
- Current hardware is on **physical CAM1** with the `IMX219-C` overlay (`/boot/tegra234-p3767-camera-p3768-imx219-C.dtbo`);
  CAM0 produced no I2C ACK (probe `-121`). Because a single sensor is enumerated, Argus uses **`sensor-id=0`**.
- `nvvidconv` outputs `BGRx` directly at 640×360 (no CPU `videoconvert`). Isolated benchmark: old
  1280×720@60 + `videoconvert` = **56.9%** main + **40.7%** nvargus; 1080p30 → 640×360 BGRx = **17.3%** main +
  **18.7%** nvargus (~2.7× less combined CPU). Live service ~33% main + ~19% nvargus at 10 fps; JPEG q70 encode
  is 2.77 ms/frame (~2.8% of a core at 10 fps). BGRx channel order was verified on a live WS frame (red flag
  and yellow star are red/yellow, no swap); `nvvidconv` lists BGR/RGBx in caps but BGRx + slice is used because
  VIC rejects direct BGR in the tested pipeline.
- Boot chain: patched L4TLauncher is default (`Boot0009* L4TLauncherFixed`, `BootOrder: 0009,000A,...`;
  Ubuntu/GRUB `000A` is fallback). `/boot/extlinux/extlinux.conf` has `DEFAULT JetsonIO`, `FDT` base DTB, and
  `OVERLAYS /boot/tegra234-p3767-camera-p3768-imx219-C.dtbo`; details/reapply steps are in
  `docs/jetson-rebuild-notes.md` §3.1b. Do **not** use GRUB `devicetree` (known Orin UEFI limitation) and note
  that `A_kernel-dtb`/`B_kernel-dtb` only apply through L4TLauncher.
- Python env: system `python3-opencv` 4.6 (`GStreamer: YES (1.24.1)`) + system NumPy 1.26.4 are active;
  pip `cv2` 5.1.0 is moved aside as `~/.local/lib/python3.12/site-packages/cv2.pip-5.1.0.bak` and user-site
  NumPy 2.5.5 as `numpy.pip-2.5.5.bak` (system cv2 was built against NumPy 1.x).
- Verified: `v4l2-ctl --set-fmt-video=width=1280,height=720,pixelformat=RG10 --stream-mmap --stream-count=30 -d /dev/video0`
  streams ~21 fps; live service logs `[camera] opened CSI GStreamer sensor-id=0 capture=1920x1080@30 output=640x360`;
  WS frames are 640×360 JPEG q70 (distinct at 10 fps); presence face detection works on 640×360 (face width
  ratio 0.13–0.14 logged, greeting-only path); VLM TTFT parity with `--image-min-tokens 512`: 640×360 1.18–1.21 s
  / 552 prompt tokens vs 640×480 1.21 s / 565 tokens (both answered "Red" for the red flag); offline
  `scripts/test_camera.py` 5/5.
- Revert to old USB webcam: `CAMERA_SOURCE=usb bash ~/start_minimal_audio.sh` (or set `CAMERA_SOURCE=usb` in the launcher env).
- **IMX219 color cast fix (Dec 26 2026):** the 4:3 feed had a strong pink/magenta cast and a right-side magenta haze toward the window. Installed NVIDIA/Seeed `camera_overrides.isp` (89,584 B) at `/var/nvidia/nvcam/settings/camera_overrides.isp` (root:root 664; no prior override existed), restarted `nvargus-daemon` + `golova-audio`. Live stats before → after: frame mean BGR 109.7/105.6/124.8 → 98.7/102.2/104.3; R−G left/center/right 19.1/9.2/29.0 → −6.5/7.3/5.2. Script: `bash scripts/install_camera_overrides.sh --restart` (backs up any existing override; URL `https://files.seeedstudio.com/Driver/Camera_overrides.tar.gz`, Waveshare mirror `https://files.waveshare.com/wiki/common/Camera_overrides.tar.gz`). Revert by deleting the override (or restoring a `.bak`) and restarting nvargus-daemon. Residual slight gradient toward a bright window can remain if the module is NoIR (no IR-cut filter); test with a TV remote IR LED — a visible blob means IR is reaching the sensor and a hardware IR-cut filter/replacement is the real fix.
- **I2S crackle fix (Dec 26 2026):** periodic crackles independent of output volume were a PipeWire/ALSA clock mismatch, not DTS/pinmux: ALSA opened the APE I2S sink at `api.alsa.period-size=512` while `module-echo-cancel`/`clock.force-quantum=480` ran a 480-sample graph, so `journalctl --user -u pipewire` logged `spa.alsa: front:1p: follower avail:194 delay:194 target:480 thr:480, resync` about every 2 s (2 resyncs per 5 s; 0 at 512/1024/960, non-zero at 480/240/0). Fix: WirePlumber drop-in `deploy/wireplumber/51-golova-i2s.lua` → `~/.config/wireplumber/main.lua.d/51-golova-i2s.lua` pins `api.alsa.period-size=480` and `api.alsa.period-num=8` for `alsa_output/alsa_input.platform-sound.analog-stereo`; `scripts/setup_i2s_audio.sh` installs it automatically and restarts WirePlumber when changed or when the sink period is not 480 (restart only at service start, before the fresh AEC module is loaded). After restart: `pactl list sinks` shows `api.alsa.period-size = "480"`, `resync` count in 15 s = 0, and live TTS playback was clean to the user. Keep `AEC_QUANTUM=480` and ALSA period-size 480 aligned; if the drop-in is removed, cracks return (raising quantum to 512 avoids ALSA resync but breaks echo-cancel audio quality).
- **Face gate decision at 640×480 4:3:** live face ratio at normal desk distance is 0.095–0.101; `MIN_FACE_WIDTH_RATIO=0.08` (greet) and `MATCH_MIN_FACE_WIDTH_RATIO=0.09` (match/enroll) effectively mean greet ≥8%, enroll ≥9%; the former 0.08–0.15 gap was a 640×360-era calibration. Accepted as-is because self-cosine at 0.10 was 0.83–0.90 and live presence matched person #24 met=3 without a new row. If a real distant-greet gap is wanted later, lower `MIN_FACE_WIDTH_RATIO` to 0.06 rather than raising the enroll gate. Stale unnamed face rows from earlier sessions (#20–#25) can be cleaned with `--clear-face ID` or `--purge --unnamed --yes` (not run automatically).

## I2S mic / DAC (40-pin header, prepared Dec 24 2026)

Hardware (connected and verified): MAX98357A **mono** I2S DAC + INMP441 mono mic, both I2S2 slaves sharing BCLK pin 12 / LRCLK pin 35; DAC DIN pin 40; mic SD pin 38. INMP441 wiring: VDD pin 1 → 3.3 V, GND pin 6 → GND, SCK pin 12, WS pin 35, SD pin 38, **L/R tied to GND selects the left channel** (L/R→3.3 V would select right; ours is left: `ch0` has signal, `ch1` is zero). **Root cause of the silent-mic issue was our custom overlay's pin 38 `nvidia,tristate = <0>` (output driver enabled) — fixed to `tristate = <1>` + `enable-input = <1>` (matching the stock Respeaker 4-mic overlay); output pins 12/35/40 keep `tristate=0`.** INMP441 output is quiet (~0.0002-0.0003 rms raw speech); default `MIC_GAIN=30.0` (10.0 -> 20.0 -> 30.0; 20x left normal-distance onsets marginal) gives normal-distance speech rms ~0.006-0.012 after gain. **Clipping-check procedure (MIC_GAIN=30):** with `AUDIO_DEBUG=1 AUDIO_DEBUG_DUMP_ALL=1`, speak loudly ~3 s at ~20 cm from the mic, then inspect the dumped post-gain WAV with `python3 -c "import wave,numpy as np; ..."` → `np.abs(wave).max()`: require max < 0.95 (target < 0.9) and zero clipped samples; if it clips, fall back to `MIC_GAIN=20` and re-measure. Do not exceed 35 without re-measuring. In the earlier 10× debug capture rms was ~0.002-0.003 and peaks ~0.006-0.011 (zero clipped). **Channel/gain path:** `MicRecorder` runs `parecord --channels=1` on the stereo `platform-sound` source; PipeWire downmixes `(L+R)/2` = -6 dB (measured mono/ch0 scale 0.499, corr 0.996), and with `ch1=0` the effective left-channel gain is `MIC_GAIN * 0.5` (~15× at 30.0). **AEC (default `AEC_ENABLED=1`):** the launcher detects the I2S PipeWire source/sink via `pactl`, unloads any stale `i2s_aec_source` module, and loads a **fresh** `module-echo-cancel source_name=i2s_aec_source source_master=<i2s source> sink_master=<i2s sink> aec_method=webrtc aec_args="analog_gain_control=0 digital_gain_control=0 noise_suppression=0" rate=48000 channels=1` on every service start (a reused module across restarts left playback distorted until unloaded/reloaded). It exports `MIC_SOURCE=i2s_aec_source` and `TTS_SINK=echo-cancel-sink` (the module virtual sink; TTS/filler play INTO it so the module uses that stream as its echo reference, cancels ~40 dB and forwards to `sink_master` = physical `alsa_output.platform-sound.analog-stereo`; playing straight to the physical sink while the module is loaded bypasses AEC and self-echoes). The launcher fixes the session PipeWire quantum to **480 samples** (10 ms; `AEC_QUANTUM` default 480; `0` disables): a 440 Hz monitor capture through `echo-cancel-sink` was clean at 480 (2nd harmonic -137 dB, 0 phase jumps) but severely distorted when forcing 512 (2nd harmonic -9 dB, 133 phase jumps) or 1024 (-10 dB) -- the module internal path runs at 480, so 512/1024 glitch against the graph quantum. Direct-to-physical-sink playback stays clean at any quantum. `AEC_ENABLED=0` unloads the i2s AEC module, captures raw I2S and plays TTS to the physical sink; that route catches its own TTS on this speaker/mic (self-echo), so AEC stays enabled by default. **Hoarseness root cause was playback level, not the module:** acoustic 440 Hz tone measurements at the mic showed 2nd harmonic -15.8 dB at 90% sink volume, -20.7 dB at 70%, -25.8 dB at 50% and -20.2 dB at 30% (speaker/MAX98357A nonlinearity at high output); the launcher sets the physical sink to `I2S_SINK_VOLUME` (default **90%** since Dec 26 2026 after the ALSA period-size=480 fix removed the periodic crackles; the earlier 50% default was chosen to avoid MAX98357A high-level nonlinearity, and the UI volume slider still changes it live). **Overlapped voices** were a separate real bug: presence greeting/follow-up TTS and chat TTS shared `PiperTTS` and could run two `paplay` streams at once (presence speech was also not cancelled when the user started talking); `PiperTTS.speak()` is now serialized with `_speak_lock` and `PresenceLoop.interrupt()` sets a per-speech cancel event + `stop_playback()` on VAD `speech_start`, so user speech cancels the greeting/follow-up and answers never overlap. If `pactl`/module load fails, the launcher writes the native PipeWire fallback `~/.config/pipewire/pipewire.conf.d/99-golova-aec.conf` and captures raw I2S in the current session (nothing persisted system-wide). `resolve_mic_input()` honors `MIC_SOURCE` first, then `i2s_mic`, USB Audio, and platform-sound. I2S2 internal loopback is off. I2S transport uses 2-channel slots (BCLK/LRCLK) while the MAX98357A outputs mono; Piper TTS mono WAV is upmixed by paplay/PipeWire, and the UI speaker selector labels the APE sink as "I2S2 DAC" when the I2S2 overlay is active.
- **Second INMP441 (right channel) wiring:** add mic 2 on the same I2S2 bus: SCK pin 12, WS pin 35, SD pin 38 shared, VDD 3.3 V pin 1, GND pin 6, **L/R→3.3 V pin 1 (right slot)**; mic 1 stays L/R→GND (left slot). Genuine tri-state INMP441 only; single 10 kΩ SD pull-down (TXB0108 wants ≥ 50 kΩ external). See "Second INMP441 stereo array" below for env/downmix/AEC/gain details. **Current live capture still has ch1=0 (mic 2 not driving the right slot); MIC_GAIN left unchanged pending calibration.**
- `extlinux.conf` uses the custom 4-pin I2S2 pinmux overlay `tegra234-hdr40-i2s2-4pin.dtbo` alongside `tegra234-p3767-camera-p3768-imx219-C.dtbo` (backup `/root/extlinux.conf.pre-i2s.bak`). The stock Adafruit UDA1334A overlay only sets pins 12/35/40; the custom overlay adds pin 38 (`SOC_GPIO43_PI1`) with `enable-input=1` and **`tristate=1` (high-Z input)**; `tristate=0` put the SDIN pad in output mode and silently blocked capture. Verified pins 50/51/52/53 = function `i2s2`; pin 38 pinconf `tristate=1, enable-input=1`; camera still bound.
- On Orin Nano APE/I2S2, the actual mixer controls are `I2S2 Mux=ADMAIF1`, `ADMAIF1 Mux=I2S2`, `I2S2 Sample Rate=48000`, `I2S2 Sample Bits=32`, `I2S2 Sample Channels=2`, `I2S2 codec frame mode=i2s`, `I2S2 codec master mode=cbs-cfs` (the driver sets Sample Bits/Channels when a stream opens; the "Audio Bit Format"/"Client Bit Format" names from older guides do not exist on this kernel).
- Hardware is connected and working: pinmux active; `speaker-test -D hw:APE,0 -c 2 -r 48000 -F S32_LE` and `paplay` tone to the default sink are audible; direct `arecord` captured left-channel signal (`ch0 rms 0.0135 peak 0.154`, ch1 zero as expected with L/R→GND); PipeWire `platform-sound` `parecord` captured rms 322 / peak 2092 (pre-gain int16). Launcher runs setup automatically by default (`I2S_AUDIO=1`).
- Run `bash scripts/setup_i2s_audio.sh` after wiring (now automatic). It applies the amixer route and prefers the existing PipeWire APE nodes `alsa_input.platform-sound.analog-stereo` / `alsa_output.platform-sound.analog-stereo` (which are already bound to `hw:APE,0` and routed to I2S2); only if `platform-sound` is absent does it load `i2s_mic` (`module-alsa-source device=hw:APE,0`) / `i2s_out` (`module-alsa-sink device=hw:APE,0`). Set `I2S_AUDIO=1` to run it automatically on each launcher start (default `1`; set `0` to disable).
- `resolve_mic_input()` precedence: `MIC_SOURCE` env (AEC route from launcher; empty/unset falls through) → `i2s_mic` PipeWire source → `USB Audio` → APE/`platform-sound` → default source.
- **Live voice turns verified:** with pin 38 `tristate=1` and `MIC_GAIN=10.0` (now default 30.0), STT recognized "Hello, how are you?" → VLM/RU answer → TTS through `I2S2 DAC`, then "This room is in the 7th floor." → answer; earlier "Hello, what's up?" was a Whisper hallucination on noise. INMP441 capture is on left channel (`ch0`), right channel zero.
- **AEC / feedback check (default `AEC_ENABLED=1`):** `i2s_aec_source` capture with TTS/filler on `echo-cancel-sink`; TTS-only playback on the AEC source is near the noise floor and does not trigger VAD/barge-in, while speech over TTS survives and triggers VAD (live verified; synthetic playback echo check logged 0 VAD/barge-in triggers). `AEC_ENABLED=0` reverts to raw I2S + physical sink and catches its own voice (self-echo). The mic is **never paused** during TTS so AEC and barge-in work. I2S2 internal loopback is off, so echo is acoustic, not an APE crossbar leak. Startup log: `[aec] loaded fresh module-echo-cancel id=... source=i2s_aec_source source_master=alsa_input.platform-sound.analog-stereo sink_master=alsa_output.platform-sound.analog-stereo`, `[aec] route: MIC_SOURCE=i2s_aec_source (capture) + TTS_SINK=echo-cancel-sink (playback via module, ~40 dB echo cancel)`, `[aec] PipeWire clock.force-quantum=480 ...`, `[audio] MIC_GAIN=30.0 AEC_ENABLED=1 MIC_SOURCE=i2s_aec_source TTS_SINK=echo-cancel-sink ENABLE_THINKING_FILLER=1 THINKING_FILLER_VOLUME=0.40 BARGE_IN_ENABLED=1`.
- **VAD/presence with the I2S mic:** `MicRecorder` chunk is 32 ms (512 samples = Silero chunk); 480 ms silence splitting, 0.001 RMS floor, and the 12 s follow-up timer are unchanged. `AUDIO_DEBUG=1` showed `vad speech_start`/`speech_end` around real speech and `MicRecorder.speech_active` gating; `test_presence` covers greeting, follow-up, `vad_speaking` skip, and conversation hold.
- **Voice enrollment redo:** voice embeddings for persons #1–#4 were enrolled with the USB webcam mic and are stale for the INMP441. DB backed up to `~/golova-memory.db.pre-voice-clear.bak` and all non-null voice embeddings cleared with `python3 -m app.memory --clear-voice 1 2 3 4` (SQL equivalent `UPDATE persons SET voice_embedding=NULL WHERE id=...`). A face-identified person with `voice_embedding IS NULL` re-enrolls automatically on the next ≥1.5 s utterance (`VOICE_ENROLL_MIN_DURATION`). Re-check `VOICE_MATCH_THRESHOLD` (0.55, tuned on USB-mic embeddings) on I2S re-enrolled embeddings before relying on voice ID. Live I2S re-enrollment verified: `[mem] voice enrolled for person #15` after a ≥1.5 s live utterance (1024-byte embedding; #15 was the fresh IMX219-era row for Alexander and was later merged into #1 — see below; no auto-merge).
- **Face embedding redo after camera swap:** face embeddings are camera-dependent just like voice embeddings are mic-dependent — the C525→IMX219 swap changed sensor, FOV/aspect (4:3 640×480 → 16:9 640×360), face pixel size, color processing and noise. Existing rows #1–#10 were C525-era; live same-person cosine #1 (stored C525 embedding) vs #15 (fresh IMX219 row) measured **0.3468**, below `FACE_MATCH_THRESHOLD=0.42` (current default lowered from 0.5 after C525-era same-person matches scored 0.485/0.448), so the same face created a new row #15 instead of matching #1 — not a threshold bug. Backed up DB (`~/golova-memory.db.pre-clear-face.bak`), added `--clear-face` to `python3 -m app.memory` (auto-backup `<db>.pre-clear-face.bak`), cleared face embeddings on pre-swap rows #1, #2, #3, #4, #7, #8, #9, #10 (#11–#15 were already IMX219-era), then merged fresh #15 into #1 (`--merge-person 1 15 --yes`; pre-merge backup `~/golova-memory.db.pre-face-merge.bak`, CLI also writes `<db>.pre-merge.bak`): #1 keeps name "Alexander", receives #15's fresh IMX219 face embedding and I2S voice embedding in its NULL fields, gets #15's events repointed, and #15 is deleted. A person with `face_embedding IS NULL` cannot be matched by face, so a fresh duplicate row must be created and merged manually (no auto-merge); rows #2–#4/#7–#10 are now face-less and regain identity only by merging with a fresh row. Re-check `FACE_MATCH_THRESHOLD=0.42` on fresh IMX219 embeddings before relying on cross-camera scores.

## Requirements

- NVIDIA Jetson Orin Nano 8GB, JetPack 7.2, Python 3.12 (tested with `llama-server` from
  `/opt/jetson-gemma4-assistant/bin-turboquant/llama-server`, version `b2-60fb491`; this build already supports `qwen35` / Gated DeltaNet — upstream builds for Qwen3.5 need llama.cpp `b12343+`)
- Camera: **IMX219** on the 24-pin CSI connector (current hardware: physical CAM1 with `IMX219-C` overlay, 15-to-22-pin adapter), GStreamer/`nvarguscamerasrc`, system `python3-opencv` 4.6 with **GStreamer: YES** + `v4l-utils` (pip `cv2` lacks GStreamer). USB webcam remains as `CAMERA_SOURCE=usb` fallback.
- Mic input: stereo two-INMP441 array on I2S2 (left mic L/R→GND, right mic L/R→3.3 V); `AEC_ENABLED=1` forces the PipeWire `parecord --channels=2` route through `module-echo-cancel channels=2`, while pure-ALSA `hw` capture (`MIC_BACKEND=alsa`, default when AEC is off) also supports the same software downmix; USB webcam mic works via `resolve_mic_input()` when present. Tools: `paplay`, `parecord`, `pactl` from `pulseaudio-utils`.
- Python packages:

```bash
pip install --break-system-packages -r requirements.txt
# optional CUDA Whisper (needs sudo for libcudnn9-cuda-13 + ldconfig):
bash scripts/setup_cuda_stt.sh        # verify only: bash scripts/setup_cuda_stt.sh --check
```

- Models:

```bash
python3 scripts/download_models.py     # CT2 opus-mt-en-ru + Piper dmitri+denis+ruslan voices + A2 face/voice ONNX models
# Whisper model downloads automatically on first start.
# VLM GGUF + mmproj must be placed in ~/models/Cosmos-Reason2-2B-GGUF/ (see docs).
```

## Quick start

```bash
# VLM server (systemd, port 8090) — default Qwen3.5-4B (direct Russian, -t 4 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 --reasoning off); Cosmos is the revert option
sudo cp deploy/qwen35-4b.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now qwen35-4b
# switch between VLM stacks (also flips VLM_DIRECT_RU/VLM_REPEAT_PENALTY and restarts golova-audio):
#   bash scripts/switch_vlm.sh cosmos   # Cosmos-Reason2-2B + CT2 en->ru sandwich
#   bash scripts/switch_vlm.sh qwen     # Qwen3-VL-2B + direct Russian (alternative; repeat_penalty 1.05)
#   bash scripts/switch_vlm.sh lfm3    # LFM3-VL-2B + direct Russian (light/fast; repeat_penalty 1.1)
#   bash scripts/switch_vlm.sh qwen35-4b # Qwen3.5-4B + direct Russian (default; repeat_penalty 1.0)
#   bash scripts/switch_vlm.sh qwen35    # Qwen3.5-2B + direct Russian (alternative; repeat_penalty 1.0)

### Autostart at boot (systemd, installed Dec 25 2026)

```bash
# one-time install (already done on the Jetson):
sudo cp ~/golova/deploy/golova-audio.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable golova-audio
sudo loginctl enable-linger enochroot   # user PipeWire session at boot without login
sudo systemctl start golova-audio
```
- The unit waits for the user PipeWire session (`pactl`) and Cosmos VLM `:8090/health` before starting, and auto-restarts (Restart=on-failure, 10 s) if the chat exits (boot-order, camera/mic/VLM races).
- Manage with `sudo systemctl start|stop|restart|status golova-audio`; logs: `tail ~/run_web_vision_chat_audio.log` (unit stdout/err) and `journalctl -u golova-audio`.
- **Stopping with `pkill` no longer keeps it down** — Restart=on-failure brings it back in 10 s; use `sudo systemctl stop golova-audio` instead.
- Env overrides (e.g. `ASSISTANT_LANG=en`, `AUDIO_DEBUG=1`) go in a drop-in: `/etc/systemd/system/golova-audio.service.d/override.conf` with `[Service]` + `Environment=...`, then `sudo systemctl daemon-reload && sudo systemctl restart golova-audio`.

# Audio vision chat with Russian support (port 8092)

The chat auto-starts at boot via the `golova-audio.service` systemd unit (see below).
Manual/dev start: `setsid nohup bash scripts/start_minimal_audio.sh >> ~/run_web_vision_chat_audio.log 2>&1 < /dev/null &` (stop the unit first: `sudo systemctl stop golova-audio`)

# Vision-only chat (port 8091)
setsid nohup bash scripts/start_minimal_ws.sh > ~/run_web_vision_chat_minimal.log 2>&1 < /dev/null &

# Open http://<jetson-ip>:8092/ (WebSocket path: /ws)
```

On the Jetson the convenience wrappers `~/start_minimal_audio.sh` and `~/start_minimal_ws.sh`
exec the scripts in this repo.

Stop (with the systemd unit installed, Restart=on-failure would restart it 10 s later):

```bash
sudo systemctl stop golova-audio    # stays down until start/next boot
```
(legacy self-safe pkill without the unit: `pkill -f "[r]un_web_vision_chat_audio.py --port 8092"`; plain `pkill -f` can kill the ssh shell)

## Environment variables

| Variable | Default (launcher) | Meaning |
|---|---|---|
| `ASSISTANT_LANG` | `ru` | `ru` enables Russian mode + ru STT + TTS defaults; `en` reverts |
| `VLM_DIRECT_RU` | `1` | Russian mode language path: `1` = direct Russian (STT `task=transcribe`, VLM asked/answered in Russian, no CT2; needs a Russian-capable VLM, default Qwen3-VL-2B); `0` = Cosmos + CT2 en->ru sandwich (pair with `scripts/switch_vlm.sh cosmos`) |
| `VLM_REPEAT_PENALTY` | `1.0` (launcher); `1.05` via `switch_vlm.sh qwen/qwen3vl/cosmos`; `1.0` via `switch_vlm.sh qwen35/qwen35-4b`; `1.1` via `switch_vlm.sh lfm3` | llama.cpp `repeat_penalty` for VLM chat completions (`app/llm.py` default 1.05); 1.05 stops Qwen3-VL-2B repetition loops without penalising repeated names (1.15 corrupted «Александр» into «Альберт»); Qwen3.5 GDN uses 1.0 (off); 0 disables |
| @@TOOLS_ENABLED@@ | @@1@@ | @@0@@ disables model tool loop/allowlist (plain chat only) |
| @@TOOL_LOOP_MAX@@ | @@3@@ | max tool rounds before a forced final answer without tools |
| @@CONVERSATION_MAX_TURNS@@ / @@CONVERSATION_MAX_TOKENS@@ | @@6@@ / @@1500@@ | conversation history budget (prompt system+tools stay stable) |
| @@VLM_TEMPERATURE@@ / @@VLM_TOP_K@@ / @@VLM_TOP_P@@ / @@VLM_MIN_P@@ | profile drop-in (lfm3: 0.1/50/1.0/0.0) | optional sampling env applied to OpenAI requests |
| `VLM_FEW_SHOT` | `1` | `1` passes `HOST_FEW_SHOT_RU` (4 Голова example exchanges) as `few_shot` chat messages on direct-RU turns, presence greetings and follow-ups; `0` skips examples for A/B testing |
| `STT_MODEL` | `small` (ru) / `base.en` (en) | faster-whisper model id |
| `STT_LANG` | `ru` (ru) / `en` (en) | Whisper source language |
| `STT_DEVICE` | `cuda` (launcher; validated) | `cuda` = isolated CUDA Whisper worker, `cpu` = old CPU path |
| `STT_BACKEND` | `tinyasr` (ru direct) / `faster-whisper` (en, translate) | STT backend selector; `auto` picks tinyasr for ru and faster-whisper otherwise; fallback warning if tinyasr fails |
| `TINYASR_LIB` / `TINYASR_MODEL_DIR` / `TINYASR_MODEL_FILE` / `TINYASR_VAD_FILE` / `TINYASR_PARA_FILE` | `/opt/tinyasr/libtinyasr.so` / `~/models/tinyasr` / `en-ru-uk.tzf` / `silero_vad.onnx` / `tinypar.tpar` | tinyasr C library and model/VAD/paragraph paths |
| `TINYASR_BEAM` / `TINYASR_THREADS` | `4` / `4` | tinyasr file-pass beam width (1 = greedy faster) and thread count |
| `STT_COMPUTE` | `auto` (`float16` on cuda, `int8` on cpu) | CTranslate2 compute type |
| `STT_COMPUTE_TYPE` | unset | legacy alias used only when `STT_COMPUTE` is unset/`auto` |
| `STT_CUDA_SITE` | `~/golova-cuda/ct2` | isolated CUDA CTranslate2 directory |
| `STT_NO_SPEECH_THRESHOLD` | `0.6` | faster-whisper no-speech cutoff (raised from 0.1; 0.1 discarded quiet valid short speech as no-speech) in `app/stt.py` and `app/stt_cuda_worker.py`; set 0.1 to revert |
| `CT2_EN_RU_DIR` | `~/models/ct2/opus-mt-en-ru` | en->ru CT2 model directory |
| `CT2_INTRA_THREADS` | `2` | translator CPU threads |
| `ENABLE_TTS` | `1` (ru) / `0` (en) | enable Piper TTS playback |
| `PIPER_VOICE` | `ru_RU-dmitri-medium` | voice name in `voices/` without `.onnx` |
| `TTS_SINK` | `echo-cancel-sink` (launcher, AEC active) / `alsa_output.platform-sound.analog-stereo` (AEC off) | `paplay --device=<sink>` target; with AEC active the module virtual sink `echo-cancel-sink` feeds its `sink_master` (physical I2S sink); pinned at startup overrides the UI speaker selector |
| `MEMORY_DB` | `~/golova-memory.db` | SQLite memory path; `0`/`off` disables memory |
| `MEMORY_SUMMARY_INTERVAL_SECS` | `3600` | rolling day-summary interval (seconds) |
| `ENABLE_PRESENCE` | `1` | start A2 presence trigger + auto-enrollment; `0` reverts to VAD-only |
| `PRESENCE_SUSTAINED_SECS` | `3.0` | sustained face duration before greeting |
| `PRESENCE_ABSENT_RESET_SECS` | `5.0` | face-absent duration before reset / ready for the next person |
| `PRESENCE_POLL_SECS` | `2.5` | presence camera poll cadence |
| `SILENT_TIMEOUT_SECS` | `12.0` | silence (from last system speech or user utterance) before one re-engagement follow-up |
| `MAX_FOLLOW_UPS` | `1` | follow-up attempts per presence (0 disables; 1 = one retry, then silent until they speak or leave) |
| `PRESENCE_CONVERSATION_HOLD_SECS` | `20.0` | no new unsolicited presence greeting within this many seconds after any host/user turn (prevents re-greeting right after a response) |
| `FACTS_ENABLED` | `1` | extract/store context facts from triggered statements and inject up to 3 into prompts; `0` disables both |
| `AUDIO_DEBUG` | unset (off) | `1` logs boundary diagnostics (`[audio]` VAD start/end/reject, STT text/empty, filter, barge-in); mic pause/resume no longer occurs per turn |
| `AEC_ENABLED` | `1` | `1` = launcher unloads stale i2s AEC modules and loads a fresh WebRTC `module-echo-cancel` on every service start (`i2s_aec_source`, exact args above; fallback native PipeWire config), exports `MIC_SOURCE=i2s_aec_source` and `TTS_SINK=echo-cancel-sink`; default. `0` = unload module, raw I2S source + physical sink (self-echo) |
| `I2S_SINK_VOLUME` | `90` | physical I2S sink volume (%) set by launcher at startup; default raised 50→90 after the ALSA period-size=480 crackle fix (2nd harmonic measured -26 dB at 50% vs -16 dB at 90% at the mic, but live playback at high volume is clean now); UI volume slider still changes it live |
| `AEC_QUANTUM` | `480` | PipeWire `clock.force-quantum` (samples) set by launcher when AEC is active; 480 (10 ms) keeps echo-cancel playback clean (440 Hz monitor capture: 2nd harmonic -137 dB at 480 vs -9 dB at forced 512 and -10 dB at 1024); ALSA I2S period must match (WirePlumber drop-in `deploy/wireplumber/51-golova-i2s.lua` sets `api.alsa.period-size=480`, installed by `setup_i2s_audio.sh`); `0` disables the override |
| `I2S_KEEPALIVE` | `1` | keeps the I2S sink permanently RUNNING via a silent `paplay --raw /dev/zero` stream: playback suspend/resume transitions intermittently orphaned the long-lived capture stream (mic/VAD silently idle until the next graph event or restart; live Dec 25 2026), and `MicRecorder` now also has a 5 s stall watchdog that restarts `parecord` automatically (`[audio] mic stall` under `AUDIO_DEBUG=1`); `0` disables the keep-alive |
| `MIC_BACKEND` | `alsa` | `alsa` = pure-ALSA capture: native `hw:X,0` S32_LE 2ch 48k arecord + software (L+R)/2 + band-pass FIR (300-3700 Hz) + 3:1 decimation to 16k mono — plughw silently ignores requested format/rate and streams native, and PipeWire capture streams intermittently degraded to trickle/burst delivery (the root cause of the recurring VAD-idle deafness); `pipewire` = legacy parecord route (forced when `AEC_ENABLED=1`) |
| `MIC_SOURCE` | derived by launcher (`i2s_aec_source` with AEC on; raw I2S source with AEC off; only used by the `pipewire` backend) | highest-precedence capture source for `resolve_mic_input()`; leave unset to fall through to `i2s_mic` → USB Audio → `platform-sound` |
| `MIC_GAIN` | `30.0` | software mic pre-gain with tanh soft limiter; INMP441 raw speech ~0.0002-0.0003 rms needs ~30× (onsets were marginal at 20×; measured post-gain peaks ≤0.03 at 20× → ≤0.045 at 30×, far from the tanh limiter); PipeWire `--channels=1` downmix halves left-channel level so effective left gain is ~10×; normal-distance RMS target ~0.004-0.006; clipping check at 20: loud ~3 s speech at ~20 cm must give `np.abs(wave).max() < 0.95` (target < 0.9), else back off to 15; never exceed 35 without re-measuring; use 3.0 for USB webcam mic |
| `ENABLE_THINKING_FILLER` | `1` | pre-synthesize/cache the ~30 s vowel-cycle filler ("Ааа… Ооо… Ууу… Ыыы" ×2, looped whole) at `cache/thinking_filler.wav` (regenerated if missing or voice/text changed; THINKING_FILLER_TEXT overrides) and loop it on `TTS_SINK` during THINKING; `0` disables |
| `THINKING_FILLER_VOLUME` | `0.4` | filler amplitude scale, clamped to 0.35–0.45 |
| `BARGE_IN_ENABLED` | `1` | speech during THINKING/SPEAKING cancels filler/TTS/streaming, sends `done{interrupted:true}` with partial text, starts listening for the new utterance; `0` disables VAD barge-in (mic still never paused) |
| `I2S_AUDIO` | `1` | runs `scripts/setup_i2s_audio.sh` at launcher start (APE I2S2 route + active PipeWire source/sink); `0` disables automatic setup |
| `MIC_HINT` | unset (auto: i2s_mic → USB Audio → platform-sound) | optional ALSA/PipeWire capture name hint for `resolve_mic_input()` (e.g. `USB Audio`, `platform-sound`, or a future `i2s_mic` source) |
| `MIC_PA_HINT` | unset | optional PipeWire source hint paired with `MIC_HINT` when the ALSA name differs from the PipeWire source name |
| `CAMERA_SOURCE` | `auto` | `auto` tries CSI GStreamer then USB/V4L2; `csi`/`gst`/`imx219` forces CSI; `usb`/`v4l2` reverts to USB webcam |
| `CAMERA_SENSOR_ID` | `0` | Argus camera index (`0` for the single IMX219 exposed by IMX219-A/C overlay, even when wired to physical CAM1) |
| `CAMERA_SENSOR_MODE` | `3` | `nvarguscamerasrc sensor_mode=` (3 = 1640×1232@30 recommended; runtime preset `1232p30_4x3_640x480` overrides) |
| `CAMERA_CAPTURE_WIDTH` / `CAMERA_CAPTURE_HEIGHT` | `1640` / `1232` | CSI sensor capture size (mode 3 4:3 @30 fps; VIC scales to 640×480) |
| `CAMERA_SENSOR_FPS` | `30` | CSI capture framerate |
| `CAMERA_OUTPUT_WIDTH` / `CAMERA_OUTPUT_HEIGHT` | `640` / `480` | VIC output size for the recommended 4:3 preset (all presets keep output width 640) |
| `CAMERA_PIPELINE` | unset | optional full GStreamer pipeline override (must end in `appsink drop=true max-buffers=1`) |
| `FACE_MATCH_THRESHOLD` | `0.42` | cosine threshold for matching a face embedding (lowered from 0.5 → 0.45 → 0.42 after real C525 same-person matches scored 0.485 and 0.448); embeddings are camera-dependent — after the C525→IMX219 swap the same person scored 0.3468, so re-enroll via `--clear-face` + merge instead of lowering the threshold |
| `MIN_FACE_WIDTH_RATIO` | `0.08` | minimum face bbox width / frame width for a presence trigger/greeting |
| `MATCH_MIN_FACE_WIDTH_RATIO` | `0.09` | minimum face width / frame width before attempting face match/enrollment on 640×480 4:3 (live ratio 0.095–0.101, self-cosine 0.83–0.90; 0.15 was 640×360-era); smaller faces greet as unknown, no new row |
| `VOICE_MATCH_THRESHOLD` | `0.55` | cosine threshold for matching a voice embedding (real return utterances measured 0.575–0.668; different speakers ~−0.05) |
| `VOICE_ENROLL_MIN_DURATION` | `1.5` | minimum utterance seconds for voice enrollment |
| `GOLOVA_MODELS_DIR` | `<repo>/models` | root for A2 ONNX models |
| `FACE_DETECTOR_MODEL`, `FACE_EMBEDDER_MODEL`, `VOICE_EMBEDDER_MODEL` | under `models/` | optional per-model path overrides |
| `PYTHONUNBUFFERED` | `1` | launcher sets it so presence/greeting logs flush immediately |

Revert to English mode without editing files:

```bash
setsid nohup env ASSISTANT_LANG=en bash scripts/start_minimal_audio.sh >> ~/run_web_vision_chat_audio.log 2>&1 < /dev/null &
```

## Web UI (port 8092)

`static/index.html` — header shows **Golova** + connection status/client count. Layout: camera + System Resources
(left), combined two-column Controls panel with live status + Mute mic header, speaker selector/volume/mic gain + camera/VLM/TTS/action buttons, and Conversation (right).
- Removed from the DOM/JS/CSS: Face Tracking panel, camera face overlay, and the `Listen → STT → VLM → TTS`
  pipeline-stage chips. Mute mic and the pipeline status text remain.
- **Mute mic wiring:** the button sends `{type:"ptt", active: !pttActive}`; server `ptt` updates `broadcaster.ptt_active` and replies `ptt_state`. `vad_loop(is_muted=lambda: not broadcaster.ptt_active)` discards captured chunks and any in-progress speech segment and resets Silero while muted, so no STT/filler/barge-in runs; default unmuted, verified live.
- System Resources polls `GET /stats` every 2 s: `{"cpu_pct", "gpu_pct", "ram_used_mb", "ram_total_mb",
  "cpu_temp_c", "power_w", "power_mode", "power_modes", "power_limit_w", "platform", "platform_full", "vad", "stage"}`. CPU = `/proc/stat` two-sample delta (1 s background sampler);
  RAM used = `MemTotal − MemAvailable` from `/proc/meminfo`; GPU = `/sys/devices/platform/gpu.0/load`
  (0..1000 → %, `null` when unavailable → UI `--`; verified live: 0% at idle, 99.9% during a VLM
  request matching `tegrastats GR3D_FREQ 99%`); platform = `/proc/device-tree/model` short name
  (e.g. `Jetson Orin Nano`, full string in `title`).
- Info grid rows (under Platform): `STT` (`tinyasr <model> / cpu / int4 (or faster-whisper <model> / <device> / <compute>)`), `VLM`, `TTS`
 (`Piper <voice>` or `off`), `VAD` (`Silero VAD <idle|speaking>`). The old `Status` row was removed; the top Controls status pill now shows live pipeline/STT stages pushed by the server (`listening / recording (Hearing speech...) / transcribing / thinking / speaking / muted`).
- Speaker selector shows real PulseAudio sink descriptions (`pactl list sinks` → `Description`), or always one
  fallback entry (`Stub output (null sink)` / `Default output`) so it is never empty; selection uses the
  existing WS `set_speaker` command, which runs `pactl set-default-sink` live. With `TTS_SINK` unset
  (default) Piper's `paplay` follows the default sink, so switching takes effect immediately without a
  restart; if `TTS_SINK` is pinned at startup, `paplay --device=<TTS_SINK>` overrides the default — restart
  without `TTS_SINK` or with the new value to change the pinned route.

## WebSocket messages (port 8092)

- `frame` — camera JPEG base64 stream (10 fps)
- `transcript` — `{"text": "...", "translated": true, "stt_time": ..., "duration": ...}` (English in ru mode)
- `token` — in Russian mode, one message per complete translated sentence, streamed in order (chunks after the first start with a space; the UI concatenates them)
- `done` — `{"ttft": ..., "vlm_time": ..., "tokens": ..., "stt_time": ..., "translate_time": ..., "first_ru_time": ..., "en": "...", "ru": "..."}` (in ru mode); on barge-in adds `"interrupted": true` with partial `en`/`ru`. Tokens already rendered stay in the UI; no new tokens are sent after barge-in
- presence greeting/follow-up turns are also broadcast as `token` + `done` (done carries `"presence": "greeting"|"follow-up", "person_id", "speaker", "en", "ru", "vlm_time", "translate_time", "tts_time", "total_time"`; `vlm_time` is the VLM call only, `tts_time` is blocking Piper/paplay playback) so they appear in the chat log even with no speakers attached
- `info` — models/config at startup/on connect: `models.{stt,vlm,tts,vad}`, `system.{stt,vlm,tts,vad,status,platform}`, `platform` (short), and `config` (includes `aec_enabled`, `mic_gain`, `stt_device`/`stt_compute_type`, `memory`, `presence`, `presence_models`); `ptt_state`, `speaker_state` — existing UI messages (`speaker_state` carries human-readable sink labels and always at least one entry)

## Testing

```bash
python3 scripts/test_stt_config.py           # STT_DEVICE/STT_COMPUTE resolution (offline)
python3 scripts/test_camera.py               # Camera CSI/GStreamer pipeline, aspect fit, fallback (5 cases)
python3 scripts/test_streaming.py            # streaming translation/TTS pipeline (offline)
python3 scripts/test_recognition.py          # ONNX face detector/embedder + voice embedder (5 cases)
python3 scripts/test_presence.py             # presence / variants / follow-up / facts / names (25 cases)
python3 scripts/test_memory.py               # 36 offline memory/persons/facts/persona/few-shot/recall-gating/mic-gain tests
python3 scripts/test_control.py              # 21 control-plane/UI/camera-preset/VLM/persona/TTS/mic-gain/telemetry/API tests
python3 scripts/test_prompts.py              # 15 prompt-pack loader/fallback/schema/switch/reload tests
STT_DEVICE=cpu  python3 scripts/smoke_test.py
STT_DEVICE=cuda python3 scripts/smoke_test.py
```

Smoke tests translator, Piper synth, Whisper translate, VLM health, SQLite memory and A2 presence assets
(face/voice models, persons/facts tables, launcher ENABLE_PRESENCE + FACTS_ENABLED defaults); no mic/camera needed.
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
- Default VLM is Qwen3-VL-2B (`qwen3vl-2b.service`, `-c 4096`, ~1.5-2.0 GiB available with the full stack); Cosmos (`cosmos-llama.service`, `-c 4096`) remains as the one-command revert (`scripts/switch_vlm.sh cosmos`).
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
pipeline waits for playback. The mic is never paused: VAD runs on its own thread so barge-in can interrupt filler/TTS.

- Real benchmark (Cosmos :8090, real camera frame, CPU CT2, real Piper + `paplay` to a null sink; 3 prompts
  with 2-4 sentence answers): median savings vs the serialized pipeline were **1.88 s** for first UI text,
  **1.88 s** for first audio, and **1.88 s** for total time (range 0.94-2.72 s). Single-sentence answers
  see ~0 gain; in the 4-sentence run first audio started before the VLM finished.
- Always on in ru mode; no new dependency or env flag. Revert with `ASSISTANT_LANG=en` or git revert.
- Offline tests: `python3 scripts/test_streaming.py` (4/4 PASS). The existing UI already appends tokens
  (`textContent += msg.text`); rendered `static/index.html` with three sentence tokens and it showed the full
  concatenated answer in one bubble (no frontend change needed). Numbers and derivation are in
  `docs/Web-Vision-Chat-Documentation.md` §4.

## tinyasr Russian STT backend (Dec 30 2026)

- Integrated `https://github.com/dkaraush/tinyasr` (Rust INT4 Zipformer, Apache-2.0) as default STT for direct Russian. Built `libtinyasr.so` from source (Rust 1.97.1 via rustup; Cargo.toml crate-type rlib/staticlib/cdylib; `cargo build --release --features c-api`, ~36 s) and installed library + headers in `/opt/tinyasr/`. Models downloaded from repo `models/` into `~/models/tinyasr/`: `en-ru-uk.tzf` (37 MB unpacked; languages en/ru/uk), `silero_vad.onnx` (2.2 MB), `tinypar.tpar` (791 KB punctuation/paragraphs).
- New `app/tinyasr.py`: ctypes wrapper for C API v10 (`tinyasr_load_file`, `tinyasr_set_threads`, `tinyasr_set_para_file`, `tinyasr_file_new/push/finish/next/free`); input mono float32 16 kHz [-1,1], whole-utterance `tinyasr_file_*` pass, returns `{text, language, duration, elapsed}`. `app/stt.py` adds `STT_BACKEND` (auto = tinyasr for `ru*`, faster-whisper otherwise; explicit `tinyasr` / `faster-whisper`) with warning + faster-whisper fallback if tinyasr library/model/language fails; `task="translate"` is rejected on tinyasr (Cosmos sandwich uses Whisper via launcher default). `STT.get_info()` reports backend tinyasr, model en-ru-uk.tzf, device cpu, compute_type int4; `run_web_vision_chat_audio.py` info label/config now show `tinyasr en-ru-uk.tzf / cpu / int4` and add `stt_backend`.
- Launcher `scripts/start_minimal_audio.sh` defaults for `ASSISTANT_LANG=ru` + `VLM_DIRECT_RU=1`: `STT_BACKEND=tinyasr`, `TINYASR_LIB=/opt/tinyasr/libtinyasr.so`, `TINYASR_MODEL_DIR=$HOME/models/tinyasr`, `TINYASR_MODEL_FILE=en-ru-uk.tzf`, `TINYASR_VAD_FILE=silero_vad.onnx`, `TINYASR_PARA_FILE=tinypar.tpar`, `TINYASR_BEAM=4`, `TINYASR_THREADS=4`. English and `VLM_DIRECT_RU=0` default to `STT_BACKEND=faster-whisper`. Rollback Russian STT to Whisper: `STT_BACKEND=faster-whisper` (e.g. in the golova-audio systemd drop-in); `TINYASR_BEAM=1` = faster greedy pass, 4 = higher-accuracy second pass.
- Tests: new `scripts/test_tinyasr.py` 3/3 (backend resolution/env; missing-library TinyASRUnavailable; live boot WAV `assets/boot_golova.wav` -> «Голова включается.» in ~0.10 s plus STT-wrapper numeric array/translate-error checks); `scripts/test_stt_config.py` still passes.
- Live verification (Dec 30 2026): restarted golova-audio; log `[stt] tinyasr v10 loaded: model=en-ru-uk.tzf vad=silero_vad.onnx langs=en,ru,uk beam=4 threads=4`, warmup 0.0 s, Config `stt=tinyasr/en-ru-uk.tzf/cpu/int4`; no `stt_cuda_worker` process; MemAvailable ~2.77 GB (CUDA Whisper worker's ~1.5 GB freed). Live Russian mic turns: «Расскажи что-нибудь о черепахах.» stt_time **0.11 s**; «Хорошо, ты очень качественно распознаёшь речь.» **0.15 s**; «Три корабля лавировали, лавировали, да не вылавировали.» **0.15 s** (Whisper was ~1.5 s). User confirmed live: working fine and much better than Whisper. Very short/noisy overlapping segment still yielded empty/one mishear as before; overall STT time ~0.06–0.16 s.

## Audio pipeline: AEC, thinking filler, barge-in (Dec 24 2026)

```
I2S2 mics: 2x INMP441 (mic1 L/R->GND left, mic2 L/R->3.3V right) shared BCLK/WS/SD
  -> AEC (default channels=2) / raw stereo in PipeWire -> parecord --channels=2
  -> app/mic_array.py stereo_to_mono (MIC_DOWNMIX=avg default; left/right/loud/delay_sum)
  -> 16k mono 512-sample chunks -> VAD MIC_VAD_GAIN / STT gain MIC_GAIN (tanh)
  (legacy/ALSA fallback MIC_BACKEND=alsa: arecord S32_LE 2ch 48k -> downmix -> 65-tap band-pass FIR 300-3700 Hz -> 3:1 decimation)
  -> (AEC_ENABLED=1 default: fresh module-echo-cancel i2s_aec_source, webrtc; TTS/filler on echo-cancel-sink;
     AEC_ENABLED=0 opts out: raw I2S source + physical sink, no module in path)
  -> Silero VAD thread (always listening; never paused during TTS)
       speech_start during THINKING/SPEAKING -> barge_in_event -> TurnControl.cancel()
         -> filler.stop() + PiperTTS.stop_playback() (kills paplay) + StreamingRuPipeline.cancel()
         -> discard queued sentences, no new tokens -> done{interrupted:true, partial en/ru}
         -> state LISTENING_UTTERANCE (VAD utterance buffer preserved for the new speech)
       speech_start -> LISTENING_UTTERANCE -> speech_end segment -> processing loop
  -> STT -> THINKING (ThinkingFiller loops cache/thinking_filler.wav on TTS_SINK, vol 0.4)
  -> VLM stream -> sentence -> CT2 en->ru -> WS token -> TTS worker (first sentence stops filler -> SPEAKING)
  -> Piper TTS -> paplay --device=TTS_SINK -> done -> IDLE
```

**Second INMP441 stereo array (Dec 28 2026):** the I2S2 mic path supports two INMP441 mics on the shared BCLK/WS/SD bus. Mic 1 keeps L/R→GND (left slot/ch0); mic 2 must tie **L/R→3.3V (header pin 1)** for the right slot/ch1. Both mics share VDD 3.3 V (pin 1), GND (pin 6), SCK (pin 12), WS (pin 35), SD (pin 38); keep a single 10 kΩ pull-down on the shared SD line (Orin Nano pin 38 passes through a TXB0108 level translator that wants external pull resistance ≥ 50 kΩ — do not stack multiple 100 kΩ breakouts; both modules must be genuine tri-state INMP441, not MS3625 clones, which garble shared SD). Capture: `MicRecorder` runs `parecord --channels=2` on the AEC/raw stereo source, converts each 32 ms stereo chunk with `app/mic_array.py::stereo_to_mono()`, and queues the same mono 16 kHz 512-sample chunks as before; VAD/STT/AEC/barge-in/LED logic is unchanged. Downmix modes (`MIC_DOWNMIX`): `avg` default = (L+R)>>1; `left`/`right` exact channel; `loud` selects the channel with higher smoothed RMS using 3 dB hysteresis (`ChannelSelector`); `delay_sum` = (L + delayed R)>>1 with `MIC_DELAY_SAMPLES` (16 kHz samples; 0 = broadside average; stateful right-channel delay line). No gain is applied inside `stereo_to_mono`; `MIC_GAIN` stays at the STT-buffer stage and fixed `MIC_VAD_GAIN=30` at the VAD stage. AEC: launcher loads `module-echo-cancel ... rate=48000 channels=${AEC_CHANNELS:-2}` (fallback native PipeWire config uses the same `AEC_CHANNELS`; `PulseAudioAEC.start()` reads it too), so `i2s_aec_source` is 2ch float32le. Env defaults in `scripts/start_minimal_audio.sh`: `MIC_CHANNELS=2`, `MIC_DOWNMIX=avg`, `MIC_DELAY_SAMPLES=0`, `AEC_CHANNELS=2`; legacy rollback `MIC_CHANNELS=1 AEC_CHANNELS=1` (`parecord --channels=1`, no software conversion, 1ch AEC). `AEC_ENABLED=0` with stereo capture uses the raw 2ch source (or ALSA direct) without echo cancellation — fallback only (self-echo risk). ALSA fallback (`MIC_BACKEND=alsa`, e.g. AEC off) captures S32_LE 2ch 48k and applies the same downmix modes (delay ×3 for 48 kHz) before the 300–3700 Hz band-pass and 3:1 decimation; `MIC_CHANNELS=1` keeps the legacy (L+R)/2 mean. **Gain note:** old single-mic `parecord --channels=1` saw PipeWire's (L+0)/2 = 0.5× left mic; two coherent mics with `avg` give (L+R)/2 ≈ 1× = **2× (+6 dB)** more amplitude. Recalibrate `MIC_GAIN` to about half once mic 2 is active (live runtime `mic_gain` 25.0 → ~12.5; launcher env default 30.0 → ~15.0) and re-check `MIC_VAD_GAIN` (lower toward ~15 only if VAD self-triggers during TTS), measuring raw/post-gain RMS and keeping utterance peaks < 0.95 (tanh limiter must not saturate). **Live status (Dec 28 2026):** code/tests deployed, service restarted with `i2s_aec_source` 2ch float32le at 32 chunks/s and no drops/orphans; raw stereo capture currently has ch0 rms ~0.00022–0.00029 and **ch1 exactly 0.0** (zero_frac=1.000), so mic 2 is not driving the right slot yet (check its L/R→3.3 V, VDD/GND and shared SCK/WS/SD). With ch1=0 the current `avg` amplitude equals the old 0.5× path, so **MIC_GAIN was intentionally left unchanged (25.0 live) pending hardware stereo verification and speech RMS measurement**; live mode-switch checks passed for legacy rollback (`MIC_CHANNELS=1 AEC_CHANNELS=1` → `i2s_aec_source` 1ch, 62 chunks/s steady) and AEC-off stereo raw (`AEC_ENABLED=0 MIC_BACKEND=pipewire MIC_CHANNELS=2` → no echo-cancel module, raw 2ch source, 32 chunks/s); stereo channel-separation checks (`arecord -D plughw:APE,0 -f S32_LE -r 48000 -c 2` covering mic 1 → ch0 and mic 2 → ch1; `parecord --channels=2`) and gain/VAD calibration remain after rewiring.

- **State machine** (`PipelineState` in `app/pipeline.py`, locked): `IDLE`, `LISTENING_UTTERANCE`, `STT`,
  `THINKING`, `SPEAKING`. `pipeline_busy` is set in every non-IDLE state (including `LISTENING_UTTERANCE`),
  so presence (greeting/follow-up) is blocked throughout a turn and during barge-in listening. VAD runs on a
  dedicated thread and processing on the main loop thread; `barge_in_event` is cleared at every new
  `speech_start`/utterance and is not sticky. `BARGE_IN_ENABLED=1` default; `0` keeps the turn
  uninterrupted (mic still never paused).
- **Thinking filler** (`app/thinking_filler.py`): synthesized once at startup with the current
  `PIPER_VOICE` into `~/golova/cache/thinking_filler.wav` (+ `.json` metadata; regenerated when the voice,
  volume, or text changes or the WAV is missing), ~30 s of solid low mumble («Ааа… Ооо… Ууу… Ыыы» ×2 vowel-cycle phrase, looped as a whole take with a pitch-aligned seam crossfade -- no flattening, the natural vowel movement is the character; single-word texts use the flattened-nucleus pipeline instead), scaled by `THINKING_FILLER_VOLUME`
  (0.4, clamped 0.35–0.45), looped via `paplay --device=TTS_SINK`. Started after STT before the VLM call,
  stopped before the first TTS sentence and on barge-in/VLM error/shutdown; the ~0.1 s paplay
  loop-restart gap practically never occurs inside a THINKING window.
- **STT robustness:** this mic delivers normal-distance speech at very low absolute levels; quiet utterances are normalized to a 0.25 peak before Whisper (its greedy beam=1 decode returned empty on quiet-but-clean audio), `no_speech_threshold` is raised from 0.1 to 0.6 (`STT_NO_SPEECH_THRESHOLD` default 0.6 in `app/stt.py` and `app/stt_cuda_worker.py`; 0.1 discarded valid quiet short speech as no-speech), and segments Whisper cannot decode broadcast `(не расслышал)` in the UI instead of being silently dropped.
- **VLM repetition guard:** chat completions send `repeat_penalty=1.05` (`VLM_REPEAT_PENALTY`, 0 disables) in `app/llm.py`; stops Qwen3-VL-2B sentence repetition loops without penalising repeated names (1.15 caused «Александр» → «Альберт» when the name appeared in speaker line + memory).
- **Mic watchdog:** a `mic_health` heartbeat logs listening/queue/drop state every 5 s; the capture watchdog auto-restarts arecord/parecord on no-data (5 s), all-silent buffers, or trickle rate (<15 chunks/s for 3 consecutive seconds, expect ~31; a busy CPU can briefly dip delivery), with an 8 s grace for fresh streams; a VAD-level exception restarts the VAD loop instead of killing the service.
- **Barge-in semantics:** VAD `speech_start` during THINKING/SPEAKING sets `barge_in_event`, stops filler,
  kills the active `paplay` via `PiperTTS.stop_playback()`, discards queued TTS sentences and aborts the
  streaming translator; a single `done` with `"interrupted": true` and partial `ru`/`en` is sent. Tokens
  already printed stay in the UI; no tokens are sent after barge-in. The interrupting speech itself is
  captured as the next utterance and answered normally. `ENABLE_THINKING_FILLER`/`BARGE_IN_ENABLED` revert
  the features independently.
- **Mic is never paused during TTS** (`MicRecorder.pause()/resume()` are retained only for startup/shutdown
  and legacy callers; `vad_loop` no longer pauses at speech_end and presence no longer pauses around
  greetings/follow-ups). **Never-overlap:** `PiperTTS.speak()` is serialized (`_speak_lock`) and presence greeting/follow-up speech is interrupted on VAD `speech_start` (`PresenceLoop.interrupt()` sets a per-speech cancel event + `stop_playback()`), so TTS streams never overlap. If TTS echo triggers barge-in, verify AEC is active, `TTS_SINK=echo-cancel-sink` and a fresh `module-echo-cancel` is loaded (`[aec]` / `[audio]` startup lines + `pactl list short modules | grep echo`); check `I2S_SINK_VOLUME` (default 90%) and `AEC_QUANTUM` (480), then re-check `MIC_GAIN` headroom.
- **Tests:** `python3 scripts/test_audio_features.py` (state machine, filler cache/volume/loop, streaming
  cancel, barge-in during THINKING/SPEAKING, non-sticky flag, presence blocked in all non-IDLE states in
  `scripts/test_presence.py`), plus existing `test_streaming.py`/`test_presence.py`.

## VLM choice: Qwen3-VL-2B (default, direct Russian) vs Cosmos (revert)

Measured Dec 25 2026 on the Jetson with the full golova stack running (same daylight frame, same prompts):

| | Cosmos-Reason2-2B Q4_K_M (+CT2 sandwich) | Qwen3-VL-2B-Instruct Q4_K_M + mmproj-Q8_0 (direct RU) |
|---|---:|---:|
| Free RAM (full stack) | 811-1257 MB | **1542-2052 MB** |
| Prompt tokens | 548-584 | 241-320 |
| Prompt eval / decode | 585 tok/s / 34 tok/s | 481 tok/s / 36 tok/s |
| Streaming TTFT / total (ru) | ~2.3 s / 3.3 s | **0.81-1.51 s / 1.8-3.8 s** |
| Russian | via CT2 (natural; translation errors possible) | direct, natural; occasional awkward phrasing |
| Think tags | n/a | none (`chat template, thinking = 0`) |

- **Qwen3-VL-4B was evaluated and rejected**: Q4_K_M (2.5 GB) is rejected by this llama.cpp build ("tensor not within file bounds", file sha256 verified) and would leave ~370 MB free; Q3_K_M + mmproj-Q8_0 fits at 788 MB idle / 652 MB after inference (at the 800 MiB gate, no headroom) and ran ~13.5 tok/s decode — half of Cosmos. Qwen3-VL-2B is lighter than Cosmos and faster.
- **Model files:** `~/models/Qwen3-VL-2B-GGUF/Qwen3VL-2B-Instruct-Q4_K_M.gguf` (1.11 GB) + `mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf` (0.45 GB), from `Qwen/Qwen3-VL-2B-Instruct-GGUF`. Unit: `deploy/qwen3vl-2b.service` (llama-server `-c 4096 -ngl 999 -np 1 --jinja --cache-ram 0 --no-cache-prompt --no-cache-idle-slots`; no `--image-min-tokens`: default image tokens gave the fastest TTFT; add `--image-min-tokens 1024` for grounding-heavy use at +~2 s TTFT).
- **Qwen3.5-2B A/B — first run (Dec 26 2026, dark/cropped 16:9 frames; SUPERSEDED by the daylight 4:3 rerun below):** downloaded `Qwen3.5-2B-Q4_K_M.gguf` (1.34 GB) + `mmproj-Qwen3.5-2B-Q8_0.gguf` (0.36 GB) from `Xylolabs/Qwen3.5-2B-GGUF` to `~/models/Qwen3.5-2B-GGUF/`. The installed `llama-server` `b2-60fb491` already supports `qwen35` (Gated DeltaNet; upstream fresh builds need `b12343+`), so no rebuild; unit `deploy/qwen35-2b.service` uses `--image-min-tokens 512 --reasoning off --chat-template-kwargs '{"enable_thinking":false}' --cache-ram 0 --no-cache-prompt --no-cache-idle-slots` (`--reasoning off` is required: `enable_thinking:false` alone is deprecated and logged `thinking = 1`; with it `thinking = 0` and no reasoning leaks). A/B: 8 frames (saved old `~/frame.jpg` red-flag/shirt/AC/shelf scene + 7 fresh live 640×360 frames; original 16-frame files absent) × 2 Russian prompts = 16 requests/model, temperature 0, max_tokens 96, same persona/few-shot, repeat_penalty 1.05 vs 1.0.

  | Metric (median unless noted) | Qwen3-VL-2B | Qwen3.5-2B |
  |---|---:|---:|
  | TTFT | 1.43 s | 1.63 s |
  | Total wall | 3.14 s | 2.49 s |
  | Prompt tokens | 911 | 855 |
  | Completion tokens | 51 | 27 |
  | Decode tok/s | 32.3 | 31.3 |
  | min MemAvailable | 3524 MB | 3660 MB |
  | max llama-server RSS | 3300 MB | 3278 MB |
  | First-person slips (16 frames) / empty / reasoning runs | 0 / 0 / 0 | 0 / 0 / 0 |
  | `Как меня зовут?` (3 runs with speaker Александр) | 0/3 Александр (3/3 Иван), 0 slips | 1/3 Александр, 1/3 Иван; 1 slip |
  | `Кто такой конь?` / `Как дела?` / unclear probes | 0 first-person slips | 3 / 0 / 2 first-person slips |

  First-run verdict was "stay on Qwen3-VL" because the frames were dark/cropped; superseded by the daylight 4:3 rerun below.
- **Qwen3.5-2B A/B — daylight 4:3 rerun (Dec 26 2026, adopted as default):** 8 fresh live frames at the recommended `1232p30_4x3_640x480` preset (640×480, man at desk in dark graphic T-shirt, red flag/yellow star, shelf/AC/fridge, daylight) × 2 Russian prompts = 16 requests/model, same persona + few-shot, `temperature=0`, `max_tokens=96`, `--image-min-tokens 512`, repeat_penalty 1.05 (Qwen3-VL) vs 1.0 (Qwen3.5); raw `~/ab4_qwen3vl.json` / `~/ab4_qwen35.json` / `~/ab4_run.log`, frames `~/models/ab_frames_4x3/`.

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


- `app/llm.py` logs `[llm] thinking leaked: reasoning_content=... chars, content empty` if a template ignores thinking-off (tested, 36/36 in `test_memory.py`).

- **Direct Russian mode (`VLM_DIRECT_RU=1`):** STT `task=transcribe` (language ru) → Russian transcript → VLM with the compact **Голова** persona (`HOST_PERSONA_RU` in `app/memory.py`: third-person self-reference «голова думает», weary talking head, 1–2 Russian sentences) plus `HOST_FEW_SHOT_RU` (4 example exchanges passed as `few_shot` chat messages; `VLM_FEW_SHOT=0` disables for A/B) → Russian answer split into sentences by `StreamingRuPipeline` with an identity translate_fn → WS tokens + Piper TTS; `done` has `ru` and `en: ""`. Memory is recall-gated: `mode=recall` on keywords (`помнишь`, `что было`, `что я говорил`, `вчера`, `кто я`, `remember`, `what did we talk`, `yesterday`), `returning` when `encounter_count>=2`, else `fresh`; `fresh`/`returning` inject only persona + minimal speaker line (no summary/events/facts/look_description), while `recall` injects full memory. Russian context-fact triggers (`мы в …`, `это галерея …`) added. Name regex already supported «меня зовут».
- **Qwen3.5-4B Q4_K_M live default (Dec 29 2026):** downloaded from `unsloth/Qwen3.5-4B-GGUF`: `~/models/Qwen3.5-4B-GGUF/Qwen3.5-4B-Q4_K_M.gguf` (2,740,937,888 B); vision projector swapped from `mmproj-F16.gguf` (672,423,616 B) to `mmproj-Qwen3.5-4B-Q8_0.gguf` (366,894,560 B from `ggml-org/Qwen3.5-4B-GGUF`; `prithivMLmods/Qwen3.5-4B-MTP-GGUF` has the equivalent `Qwen3.5-4B.mmproj-q8_0.gguf`), freeing ~310 MB. New unit `deploy/qwen35-4b.service`: `llama-server -m .../Qwen3.5-4B-Q4_K_M.gguf --mmproj .../mmproj-Qwen3.5-4B-Q8_0.gguf --host 0.0.0.0 --port 8090 -t 4 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -c 4096 -np 1 --jinja --image-min-tokens 384 --reasoning off --chat-template-kwargs '{"enable_thinking":false}' --cache-ram 0 --no-cache-prompt --no-cache-idle-slots`. `-ngl 99` offloads all 32 repeating layers + output layer 33 to GPU; `-fa on` (Flash Attention) + `-ctk q8_0 -ctv q8_0` cut scratch/KV memory; `-t 4` leaves 2 of 6 Orin cores free (all LLM/mmproj work is GPU). Log: `n_threads = 4`, mmproj worst-case memory 598 MiB (was 889 MiB), `chat template, thinking = 0`, empty `reasoning_content`. Live: service active, VLM/chat HTTP 200, runtime `vlm_profile=qwen35-4b`; llama-server RSS ~3.99 GB, MemAvailable ~785 MB after restart / ~575 MB after text+image tests (was ~217–433 MB idle/test), no OOM. Measured: decode 15.2–15.3 tok/s (unchanged speed), image 446-prompt prefill 230.5 tok/s (vs 222.7), 640×480 frame total 3.31–3.40 s; text 43 tokens in 3.14 s. On Orin unified memory, CPU layers save no RAM and only slow decode; KV cache is small because 8/32 layers use full softmax attention and 24 use Gated DeltaNet fixed-size state (~4× less KV). Official 21.6 tok/s uses MTP + NVFP4/Q4 optimized runtime; this unsloth GGUF has no MTP/nextn tensors and Orin SM87 lacks NVFP4. MTP GGUFs exist (e.g. `prithivMLmods/Qwen3.5-4B-MTP-GGUF` Q4_K_M 2.78 GB + mmproj-q8_0; `--spec-type draft-mtp --spec-draft-n-max 6`), but unsloth's Qwen3.5 MTP guide notes `--mmproj` is not yet supported with MTP; vision+MTP remains untested. Rollback: `switch_vlm.sh qwen35` (2B), `qwen`, `cosmos`.

- **LFM3-VL-2B Q4_K_M (Dec 30 2026, lightweight/fast profile):** downloaded from `LiquidAI/LFM3-VL-2B-GGUF`: `~/models/LFM3-VL-2B-GGUF/LFM3-VL-2B-Q4_K_M.gguf` (1,099,627,808 B, sha256 starts `56dac2e192ff0d9ab850`) + `mmproj-LFM3-VL-2B-Q8_0.gguf` (203,031,872 B, sha256 starts `c5c5b58d544a18da9191`). The old turboquant b2-60fb491 build lacks LFM3 (`unknown model architecture: 'lfm3'`, mmproj CLIP load fails), so unit `deploy/lfm3-vl-2b.service` runs upstream prebuilt llama.cpp **b13805** (commit 7bbd21307; ubuntu-cuda-13.5-arm64 + bundled cudart/cublas) from `/opt/jetson-gemma4-assistant/bin-lfm3/`. Flags: `llama-server ... -t 4 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -c 8192 -np 1 --jinja --no-reasoning-preserve --reasoning off --chat-template-kwargs '{"enable_thinking":false}' (prompt cache enabled)`. Architecture: 24-layer LFM3 backbone = 13 gated short convolutions + 5 sliding-window attention + 6 global attention; per model card 128K context needs only ~1.6 GB KV at 16-bit (Golova's 8192 ctx + q8_0 KV is far smaller). Added VLM profile `lfm3` (aliases lfm3/lfm3-vl/lfm3-vl-2b/lfm3-vl-2b-q4; `VLM_REPEAT_PENALTY=1.1` per model card) to control/runtime/helper/`switch_vlm.sh`. Live switch verified: `lfm3-vl-2b` active, VLM/chat 200, runtime `vlm_profile=lfm3`, profile API lists lfm3 active; llama-server RSS ~2.63 GB, MemAvailable ~2.17–2.37 GB (vs Qwen3.5-4B RSS ~3.99 GB / ~300–785 MB); text 45 tokens in 1.20 s (decode ~44 tok/s); 640×480 frame (359 prompt tokens) 17 tokens in ~1.05–1.20 s (prompt eval ~554–780 tok/s). Quality caveat: Russian scene answer misidentified the man as «женщина» (temp 0 and recommended temp 0.1), and text answer confused Jetson Orin Nano with Intel; model card itself warns not recommended for multi-turn/complex reasoning. Rollback: `bash scripts/switch_vlm.sh qwen35-4b` (or qwen35/qwen/cosmos); Qwen units stay on bin-turboquant.
- **Repeat-loop guard (`VLM_REPEAT_PENALTY`=1.05 for Qwen3-VL):** passed as `repeat_penalty` on VLM chat completions in `app/llm.py` (0 disables); stops Qwen3-VL-2B sentence repetition loops without penalising repeated names. Qwen3.5-2B uses 1.0 via the switch drop-in.
- **Switch/revert:** `bash scripts/switch_vlm.sh cosmos` switches to Cosmos + CT2 sandwich (`VLM_DIRECT_RU=0`, repeat_penalty 1.05); `bash scripts/switch_vlm.sh qwen35-4b` is the current live default (Qwen3.5-4B, `VLM_DIRECT_RU=1`, repeat_penalty 1.0); `bash scripts/switch_vlm.sh qwen35` switches to Qwen3.5-2B (repeat_penalty 1.0); `bash scripts/switch_vlm.sh qwen` switches to Qwen3-VL-2B (repeat_penalty 1.05).
- **Tests:** `scripts/test_streaming.py` (adds `test_process_utterance_direct_ru`), `scripts/test_presence.py` (adds `test_direct_ru_presence`, `test_direct_ru_follow_up_uses_russian_template`, RU prompt guards).

## Presence trigger + auto-enrollment (A2 — curious host)

`app/recognition.py` runs three ONNX CPU models (no torch): UltraFace RFB-320 detector, InsightFace
`w600k_mbf` face embedder (512-d), WeSpeaker ResNet34 speaker embedder (256-d). WeSpeaker consumes 80-bin
Kaldi fbank features; `compute_fbank()` is a pure NumPy port of torchaudio's Kaldi frontend (hamming 25ms/10ms,
16-bit PCM scale, per-utterance CMN). `VoiceEmbedder` is lazy-loaded on first enrollment.

`app/presence.py` runs a `PresenceLoop` thread (env-gated, default on):

- Poll every 2.5 s, pick the largest/most-central face (trigger gate min width **8%** of frame via `MIN_FACE_WIDTH_RATIO`, score ≥0.5). A face at 8–9% width still gets a greeting (unknown, variant prompt) but **match/enrollment is skipped until bbox width ≥9%** (`MATCH_MIN_FACE_WIDTH_RATIO`=0.09, lowered from the 640×360-era 0.15 after daylight 4:3 live frames showed face ratio 0.095–0.101 and self-cosine 0.83–0.90) — preserves distant greetings without enrolling low-quality embeddings; logs `face too small for match/enroll …; greeting only`. Live after restart: `greeting person=#24 met=3`, no new row.
- Sustained face ≥3 s (and pipeline not busy) triggers exactly one greeting; a face that stays in view does
  not re-trigger. Face absent ≥5 s resets the loop and clears `RuntimeState.current_person_id`.
- **Greeting variants:** each new person gets one of 3 user-prompt variants (look-focused / space-focused /
  self-curious); a recognized return visit uses `RETURN_VISIT_HINT` ("You remember them as {look}, named
  {name}. Pick up naturally...") instead of a variant. The system persona stays constant.
- **Silent-person re-engagement (A2.5):** if the person stays in view and nobody speaks for
  `SILENT_TIMEOUT_SECS` (12 s) after the system finished speaking (or after their last utterance), the loop
  asks **one** short follow-up (`MAX_FOLLOW_UPS=1`, 0 disables). `FOLLOW_UP_TEMPLATE` embeds the previous
  question shortened to ~10 words (`_short`) so the VLM doesn't repeat it. A completed utterance resets
  `follow_up_count` and updates `last_utterance_at`; face-absent reset clears all follow-up state. No new
  models or threads; reuses the greeting VLM/translate/TTS path (mic never paused; presence blocked while
  the turn state machine is not IDLE).
- **Facts memory:** a statement whose English transcript matches the context trigger (`this is / you're in /
  welcome to / it's a / this place / we're in / here's ...`) fires one gated text-only VLM extraction after
  the response (same post-response hook as name learning; no call otherwise). If the VLM says none, a narrow
  deterministic fallback keeps clear place statements ("This is a gallery"). Facts go into SQLite `facts`
  (dedupe: normalized token overlap >=0.8 updates `last_confirmed`, no duplicate row) and up to 3 most
  recently confirmed facts are appended to the next prompt as `Things you've been told about yourself: ...`
  (<=25 tokens). Set `FACTS_ENABLED=0` to disable extraction and injection.
- `_trigger`: match face by cosine (threshold 0.42) or create a `persons` row; increment encounter count;
  build the person-aware system prompt; greet with the VLM (real frame, manageable tokens), translate to RU
  and speak via Piper while the mic stays open (no pause; AEC removes echo); optionally start async
  `DescriptionWorker` for a ≤15-word look description (non-blocking); mark `name_asked`.
- Utterances (`process_utterance`): if a face person is active and STT duration ≥1.5 s, enroll the 256-d
  voice embedding once; log events with `speaker_id = str(person_id)`; after the answer try name extraction
  (regex: `my name is / my name / I'm called / I'm X / I am X / This is X / X here / call me / me X / меня зовут …`;
  then tiny VLM fallback when a name attempt or capitalized word after I'm/I am/This is is detected).
  Name/id/description persist across restarts.
- Face-match confidence: matches with cosine <0.5 log `[presence] low-confidence face match person=#id cosine=… (threshold 0.45; review)`; when a new face row is created, a nearest-existing match with cosine ≥0.35 is logged
  as `[presence] possible duplicate face: new #id cosine=… with #old (below 0.45 threshold; review with --persons)`
  (review-only, no auto-merge).
- Voice-only match: `find_person_by_voice` default threshold is now **0.55**. Real return utterances from the
  enrolled user scored **0.668** (2.0 s) and **0.575** (1.8 s) against the stored embedding; the 0.6 default
  would have missed the 1.8 s utterance (different speakers ~−0.05). Measured live during-STT available
  memory: **~1.44 GiB (1474 MiB)** while the CUDA worker ran, above the 800 MiB gate.
- English persona `HOST_PERSONA` (bound from `prompts/golova_en.json` in `app/presence.py`) is a curious talking head (≤80 tokens / 320 chars; no location-specific wording) that explicitly says
  "Keep comments friendly and appropriate — avoid remarks about bodies or appearance" and no longer mentions
  "clothing" (the 30-min soak produced an awkward "shirtless in this room" follow-up). Guard test enforces the
  clause and the banned-word list.
- Russian **Голова** persona `HOST_PERSONA_RU` (in `app/memory.py`, 440 chars / 110 estimated tokens ≤ `PERSONA_MAX_TOKENS=140`): compact, example-driven "weary talking head" — 1–2 Russian sentences, notices one concrete detail, third-person self-reference only («голова думает», never «я»), asks to repeat if unclear, no long invented stories, plus `Имя собеседника — в строке «Собеседник». Не выдумывай другое.`; no location words and no barnyard cast in the persona prose. Character comes from `HOST_FEW_SHOT_RU` (4 name-free chat example exchanges passed as `few_shot`; the cast конь/амбар lives in the "Кто такой конь?" example; the memory example no longer contains «Иван» — name probe 3/3 Александр after removing it; `VLM_FEW_SHOT=0` disables examples for A/B). `build_prompt()` modes: `fresh`/`returning` = persona + minimal speaker line only (`Собеседник: незнакомец.` / `Собеседник: {name}.` / `Собеседник: встречались раньше.`), no summary/events/facts/look_description; `recall` = full memory context with `_speaker_parts()` (unknown/known/name hint/look), today+yesterday summaries, earlier events and facts. Presence greeting/follow-up use `mode="returning"`. No style-hint pools or trailing reminder are injected. Budget is **≤440 tokens** (worst-case recall measured 434 with persona at the 140-token cap; fresh/returning 115; typical recall 228).
- CLI: `python3 -m app.memory --persons [--unnamed]`, `--purge --unnamed --yes` deletes only NULL-name
  persons and events whose `speaker_id` references them (does not touch facts); `--facts`, `--facts-add "..."`,
  `--facts-purge --yes`, `--purge --yes` (all memory incl. facts), `--merge-person KEEP DROP --yes` (fills only NULL fields on KEEP, moves events to KEEP, deletes DROP, writes KEEP/PRE-MERGE backup `<db>.pre-merge.bak` first); `--clear-voice ID ...` clears voice embedding(s) so they re-enroll on the current mic (writes `<db>.pre-clear-voice.bak` first); `--clear-face ID ...` clears face embedding(s) so the person can be re-enrolled fresh on the current camera (writes `<db>.pre-clear-face.bak` first). Face-size gate: `pick_best` requires bbox width ≥ `MIN_FACE_WIDTH_RATIO` 0.08 (trigger/greeting), matcher requires ≥ `MATCH_MIN_FACE_WIDTH_RATIO` 0.09; low-confidence matches (<0.5) log for review; presence/follow-up skip while `MicRecorder.speech_active` is set (`[presence] skipped: vad_speaking …` under `AUDIO_DEBUG=1`).
- Revert: `ENABLE_PRESENCE=0` (VAD-only; no ONNX models loaded) or `git revert`.
- 30-min soak (Dec 24 2026): 57 samples, 3 scheduled restarts (all chat/cosmos HTTP 200), available 1084-1558 MiB, main RSS 308-361 MB, threads 41-48 (last 41), fds 26-29 (last 26), 0 log errors/OOM; live users produced 12 greetings, 2 new persons, 24 new events, and one real A2.5 follow-up (greeting -> 12 s silence -> follow-up -> user replied). Log: `~/soak_a2.log`.
- Live validation (Dec 24 2026): face detected on real camera frames (score 1.0, cross-frame face cosine
  0.95-0.97; real speech same-speaker voice cosine 0.70/0.82 vs ~-0.05 for different speakers). Live service
  triggered on a real person, created person #1 + look description; the user's live utterance
  "Hello, my name is Alexander" was logged with `speaker_id=1`, learned name **Alexander** and enrolled the
  256-d voice embedding; after restart a return visit logged
  `greeting person=#1 new=False name=Alexander met=2` using the stored description. Idle available memory
  with presence + loaded voice embedder: **~1.57 GiB** (1608 MiB), Swap 0B, OOM 0. Full 30-min idle soak was
  not run.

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

## Memory (Phase A1/A2)

`app/memory.py` keeps a SQLite WAL database at `~/golova-memory.db` with `events` (one row per answered
utterance, optional `speaker_id`), `summaries` (rolling daily summary in Russian, regenerated hourly by
the VLM with `max_tokens=120`, `temperature=0.2`; written directly in Russian with no CT2 translation), and `persons` (A2: name, look_description,
face_embedding, voice_embedding, first_seen, last_seen, encounter_count, name_asked; legacy unused
persons table is dropped/recreated on init), plus `facts` (id, text, source_event_id, first_seen,
last_confirmed). Each question gets a bounded system prompt (≤420 tokens): in `fresh`/`returning` mode only persona + minimal speaker line (`Собеседник: …`); full memory (today's/yesterday's
summary + up to 3 earlier events + full speaker context + up to 3 facts ≤25 tokens, when FACTS_ENABLED=1) is injected only in `recall` mode; raw
history is never replayed. WAL is bounded with `wal_autocheckpoint=1000`, `journal_size_limit=4 MB`, and
`PRAGMA wal_checkpoint(TRUNCATE)` on startup, `close()`, and each hourly summary tick (live WAL 222 KB → 0 B
after restart). Set `MEMORY_DB=0` to disable.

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

## Conversation history + tools — prompt pack schema v2 (Dec 30 2026)

**Architecture:** `Mic -> VAD -> tinyasr -> user message (transcript + current frame image_url) -> [stable system_prompt + tool schemas] + ConversationHistory -> LFM3-VL-2B (llama.cpp b13805) -> bounded tool loop -> StreamingRuPipeline -> WS tokens + Piper TTS`. The system prompt + tool schemas are byte-stable across turns so llama.cpp reuses the prompt/KV prefix; LFM3 runs `-c 8192` with prompt cache enabled (no `--cache-ram 0 --no-cache-prompt --no-cache-idle-slots`); only history and dynamic tool results follow the prefix.

- **Tools (`app/tools.py`, allowlist):** `get_time` (HH:MM), `get_date` (YYYY-MM-DD, weekday), `get_system_stats` (`/proc/meminfo` MemAvailable MB, max thermal-zone temperature, `/proc/uptime`), `recall_memory` (search SQLite facts/people/events/day summaries). `TOOLS` holds OpenAI-style schemas; `execute_tool(name, arguments, memory=...)` is a strict whitelist dispatcher that returns verbatim error text on unknown tools/bad arguments. `infer_forced_tool()` maps obvious Russian/English intents (time/date/free memory/recall) to the allow-listed tool; the main chat executes that obvious tool before the model call so LFM3-VL (which under-calls tools when an image is attached) answers from the real result, while spontaneous model tool_calls still go through the loop. `parse_lfm3_tool_call()` implements the XML fallback `<tool_call><function=name><parameter=k>v</parameter></function></tool_call>`.
- **Conversation (`app/conversation.py`):** `ConversationHistory` stores user/assistant/tool messages (without the system prompt), trims oldest complete turns by `CONVERSATION_MAX_TURNS` (6) / `CONVERSATION_MAX_TOKENS` (1500; image ~300 tokens), and retains only the latest image in history. Normal voice turns attach the current frame to the user message; short follow-ups (`А подробнее?` etc.) use the last image in history without attaching a new frame, and obvious tool questions omit the frame so answers stay concise.
- **Tool loop (`app/tools.py::run_tool_loop` + `app/llm.py::generate_stream_messages`):** streams OpenAI `tool_calls` deltas (LFM3 b13805 returns parsed tool_calls and accepts `role: tool`; legacy `generate_stream(prompt, ...)` remains for presence/summaries/v1 packs). Cap `TOOL_LOOP_MAX=3`; tool results are appended as `role: tool` messages; preamble text before a tool call is discarded (not spoken/kept); repeated identical call → nudge and forced final answer without tools; final answer streams to `StreamingRuPipeline`/WS/TTS; history commits only after a completed turn. Tests cover OpenAI calls, XML fallback, loop cap and repeated-call nudge.
- **Prompt pack v2 (`prompts/golova.json`):** `{schema_version:2,name,language,description,system_prompt,tools:[names],few_shot:[],memory_summary:{system,user_template},name_extraction,facts_extraction}`. The system prompt is a short neutral English tool-oriented instruction (reply in Russian, never invent facts/numbers, always call the listed tools; 433 chars / 108 tokens) that explicitly lists all 4 tool names; no persona, speaker, memory labels or mandatory few-shot. Old third-person Голова character pack kept as `prompts/golova_character.json` (schema v1, 8 few-shot messages); `golova_plain.json` / `golova_en.json` remain v1. `app/prompts.py` validates v2 (unknown/duplicate tool, tool not listed in system_prompt, missing keys, invalid regex → warning + built-in minimal v2 pack) and still loads v1. Pack switcher lists/switches both versions.
- **Memory:** `SummaryWorker` and SQLite DB are unchanged; `memory.build_prompt()` remains for legacy v1/presence prompt helpers, but the v2 chat flow stops injecting today/yesterday summaries, facts and person blobs into every prompt — memory is fetched on demand via `recall_memory`. Event logging, face/voice enrollment, name learning and fact extraction hooks still run after each turn.
- **Env:** `TOOLS_ENABLED=1` (0 disables tools), `TOOL_LOOP_MAX=3`, `CONVERSATION_MAX_TURNS=6`, `CONVERSATION_MAX_TOKENS=1500`, `VLM_TEMPERATURE`, `VLM_TOP_K`, `VLM_TOP_P`, `VLM_MIN_P`, `VLM_REPEAT_PENALTY`. `scripts/switch_vlm.sh` writes sampling drop-ins per profile: `lfm3` 0.1 / 50 / 1.0 / 0.0 / repeat 1.1 (model-card sampling), other profiles 0.7 / top_k off / 1.0 / 0.0. LFM3 unit now uses `-t 4 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -c 8192 -np 1 --jinja --no-reasoning-preserve --reasoning off --chat-template-kwargs '{"enable_thinking":false}'`.
- **Tests:** new `test_tools.py` 5/5 (schemas, time/date/system stats, recall_memory DB search, errors/XML parser, forced-tool hints), `test_conversation.py` 7/7 (add/trim turns/token budget/image retention/tool messages), `test_tool_loop.py` 4/4 (OpenAI tool_calls → result → final, XML fallback, loop cap, repeated-call nudge); `test_prompts.py` rewritten for v2 validation + v1 backward compat; existing suites updated and passing.
- **Live verification (Dec 30 2026):** service restart logs `[prompts] loaded pack=golova schema=v2 ... system_tokens=108 tools=4` and `[conv] ready max_turns=6 max_tokens=1500 prompt_schema=v2 tools=['get_time','get_date','get_system_stats','recall_memory']`. Real LFM3 + camera frame turns: «Что ты видишь?» answered from the image; «Который сейчас час?» → `[tools] get_time({}) -> '02:14'` → «Сейчас 2:14 утра.»; «Сколько свободной памяти?» → `get_system_stats` returned `memory_free_mb=2490; cpu_temp_c=60.2; uptime=12h12m` → «Свободная память составляет 2490 МБ.»; «А подробнее?» → «Память свободна, температура процессора 60.2°C ... 12 часов 12 минут» from history; «Что ты видишь сейчас?» answered from the frame; recall test returned fact «Пользователя зовут Александр...» → «Александр...». History after 5 turns: ~404 tokens (budget 1500), only latest image retained.

## Prompt packs (prompt-as-data, Dec 26 2026)

Prompts/persona/few-shot/examples and templates live in JSON packs under `prompts/`
(schema documented in `prompts/README.md`):

- `prompts/golova.json` — default Голова persona (current Option A wording, 440 chars / 110 tokens, 8 few-shot messages = 4 pairs, current summary/speaker/memory templates, recall keywords, name/fact patterns).
- `prompts/golova_plain.json` — plain Russian assistant (no character) for A/B against the persona.
- `prompts/golova_en.json` — English talking-head persona for `ASSISTANT_LANG=en` / `VLM_DIRECT_RU=0` (bound to `HOST_PERSONA` in `app/presence.py`; no literal English persona left in code).
- `app/prompts.py` — strict loader (`PromptPack`, schema_v1 exact keys/types, template placeholder validation, regex compile+cache on the pack, mtime-keyed cache, `reload_prompt_pack()`, `list_prompt_packs()`). Precedence: `runtime_settings.json:prompt_pack` → `GOLOVA_PROMPT_PACK` env → `prompts/golova.json` → built-in minimal pack (empty persona, empty few-shot, English labels) on missing/invalid file (logs `[prompts] invalid pack: ...` / `[prompts] missing pack ...`; service never crashes).
- Backward compatibility: `app/memory.py` binds `HOST_PERSONA_RU`, `HOST_FEW_SHOT_RU`, `SUMMARY_SYSTEM_PROMPT` from the loaded pack at import; existing imports/tests unchanged. `app/presence.py` loads name/fact regex lists and VLM fallback prompts from the active pack (compiled patterns cached; English name patterns keep inline case flags, Russian/fact triggers are case-insensitive). `PERSONA_MAX_TOKENS` raised 120→**140** (hard clamp 560 chars) while `MAX_PROMPT_TOKENS` stays **440** (worst-case recall 434/440, fresh/returning 115). The loader warns above the soft threshold `PERSONA_WARN_TOKENS=130` tokens / 520 chars (10-token grace before the hard clamp) but still loads. Bad regexes in name/fact pattern lists are caught by validation at load time → `[prompts] invalid pack: ...` + minimal fallback (never an exception on the first extraction call); covered by `test_pack_invalid_regex_falls_back`. Schema-less legacy presence greeting/follow-up/description strings remain code.
- Byte-identical migration guard: pre/post migration JSON dump of persona, few-shot, summary system/prompt, event format, recall flags, fresh/returning/recall prompts, speaker fallback, and name/fact VLM prompts matched exactly (sha256 03517e44ee215009); `python3 -c "from app.prompts import get_prompt_pack; p=get_prompt_pack(); print(p.name, len(p.persona), len(p.few_shot))"` → `golova 440 8` (the earlier 378/94 estimate predates the name-source rule added to the persona; current tuned wording was kept verbatim).
- Switching: `GET /api/persona/packs` lists valid packs; `POST /api/persona/switch` `{"pack":"golova_plain"}` validates the allow-listed pack name, rejects busy (409) and unknown/path-like names (400), writes `runtime_settings.json:prompt_pack` = `prompts/<pack>.json`, spawns detached `golova-control restart-bot` (voice service only, ~8-25 s; VLM untouched), returns 202. UI Controls has a **Persona** dropdown + Apply with a “Switching persona restarts the voice service.” confirm modal and the same restart overlay/polling as VLM switch. No hot reload in v1.
- Live acceptance: service log `[prompts] loaded pack=golova path=/home/enochroot/golova/prompts/golova.json persona_tokens=110 few_shot=4 pairs`; switched live `golova → golova_plain` (202, log loaded pack=golova_plain, `GET /api/persona/packs` active golova_plain, runtime prompt_pack `prompts/golova_plain.json`) and back to `golova` (active golova, runtime prompt_pack `prompts/golova.json`, bot chat 200). Tests: `test_prompts.py` 16/16, `test_control.py` 21/21, `test_memory.py` 36/36, `test_presence.py` 29/29. Post-change restart log still `[prompts] loaded pack=golova ... persona_tokens=110 few_shot=4 pairs` (plus golova_en loaded for the English fallback), byte-identical prompt snapshot `sha 03517e44ee215009`.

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

**UI (compact layout Dec 26 2026):** the old right-column System block (STT/Status/VLM/TTS/VAD) moved into the left **System Resources** panel as a compact info grid; the right column now has the combined two-column **Controls** panel (audio left, settings/actions right) and **Conversation** taking the remaining height (min-height 180 px; chat is visible again on a 1920×965 screen). Controls rows no longer prefill duplicate current-value status lines — status shows only action/error feedback; selects/buttons are 26 px tall: Camera / VLM / TTS voice dropdowns with Apply (the per-row ctrl-status columns were removed so selects + Apply fill the column width; transient errors show in the Controls header hint), Restart bot / Restart Jetson / Shutdown Jetson buttons stretched across the column; the mic-gain slider sits next to the speaker Volume slider with a live `×N.N` label, warning above 25 and inline error; all controls disable while an action is in flight; 409 shows “Finish the current turn first” / “Wait for the current answer to finish.”; confirmation modal + polling overlay + 403 token prompt. The UI loads `/api/control/state`, `/api/camera/presets`, `/api/vlm/profiles`, `/api/tts/voices`, `/api/audio/settings` and refreshes on `info` broadcasts.
- **Combined Controls + live status + telemetry (Dec 26 2026):** the separate audio panel and Controls panel are merged into one **Controls** panel with two side-by-side columns (left: Speaker / Volume / Mic gain; right: Camera / VLM / TTS voice / Restart bot / Restart Jetson / Shutdown Jetson), so selects no longer stretch across the whole right column and Conversation gets the freed height; stacks to one column at <=900 px. Controls header shows the live pipeline/STT status with the Mute mic button; the server pushes `{"type":"status","stage":...}` from a 0.1 s watcher over `PipelineStateMachine` + `mic.speech_active` (and includes `"stage"` in `/stats`): `listening` (green dot) → `recording` ("Hearing speech...", blue) → `transcribing` (Whisper STT, blue) → `thinking` → `speaking`; `ptt_state` false overrides to `muted`. Previously no `status` WS messages were sent at all, so the pill stayed "Listening..." green forever. Removed the redundant `Status / Listening` row under the Platform block (the top pill is now the single status indicator) and the "Voice: ..." text next to the TTS selector (the dropdown already shows the active voice; success clears the status field). Fixed the speaker selector flash to **Jetson Audio** after a volume change: `Broadcaster` volume/selection setters called `SpeakerSelector` directly and bypassed `_speaker_state_for_ui()` label enrichment; `_select_speaker_for_ui()` / `_set_speaker_volume_for_ui()` now apply `_apply_ui_speaker_labels()` so the label stays **I2S2 DAC** (live WS check after `set_speaker_volume`: `label=I2S2 DAC`).
- **System Resources telemetry:** added **CPU temp** and **Power** bars. `/stats` now also returns `cpu_temp_c` (from `/sys/class/thermal/thermal_zone*` `cpu-thermal`, e.g. 54.2 °C), `power_w` (VDD_IN from INA3221 hwmon4 `in1_input mV × curr1_input mA / 1e6`, e.g. 6.62 W, matching `tegrastats VDD_IN` ~6.5–7.1 W), `power_mode` / `power_mode_id` from `/var/lib/nvpmodel/status` + `/etc/nvpmodel.conf` (current **MAXN_SUPER**, id 2), `power_modes` supported on this Orin Nano (**15W, 25W, MAXN_SUPER**; no 7W/10W mode in this config), and `power_limit_w` (25 W for MAXN_SUPER / 25W, 15 W for 15W). Power bar scales watts / limit with green/amber/red thresholds (>=70% / >=90%); CPU temp bar scales 0–100 °C with green/amber/red at >=65 / >=80 °C; mode name shown under the Power bar with full supported-mode list in the tooltip. Also returns `stage` and `vad`.

**Tests:** new `test_control.py` — 21/21 PASS (camera presets/reconfigure mock/apply busy/persist; VLM allow-list/busy/mock helper command+env/rollback; persona API/auth/409/400/202 + UI persona controls; restart-bot/reboot/shutdown confirm; mic gain runtime/API validation/persist; voice scan/busy/mock worker failure rollback; download_models includes denis+ruslan; HTTP auth/403/501/409 with TestClient; UI controls present; telemetry keys + live stage status; helper rejects bad verbs). `test_prompts.py` 16/16 (default/plain/English load, missing/invalid/missing-key/extra-key fallback, invalid-regex fallback, over-budget soft-warning 130 vs hard clamp 140, few-shot shape/no proper names, template format, recall keywords, module persona binding incl. English HOST_PERSONA, pack switch persists/busy/unknown, mtime reload). Existing suites pass: `test_memory.py` 36/36, `test_streaming.py` 5/5, `test_presence.py` 29/29, `test_audio_features.py` 6/6, `test_recognition.py`, `test_stt_config.py`, `test_camera.py`, `smoke_test.py` 6/6.

**Live acceptance (Dec 26 2026):** live camera reopened at 4:3 1640×1232@30 → 640×480 (WS frame 640×480, 42 KB, full 4:3 FOV); camera apply 720p → frame 640×360, back to 1232p → frame 640×480, no service restart, persisted; mic gain 10 / 30 / restored (runtime file); TTS voice denis ↔ dmitri live; VLM switch via API qwen → qwen35 (log `model=Qwen3.5-2B-Q4_K_M.gguf`, `VLM_REPEAT_PENALTY=1.0`) → back to qwen (model Qwen3VL-2B, penalty 1.05); restart-bot API returned 202, chat back 200 ~14 s; helper `rm -rf /` rejected with rc 2. Runtime settings final live values: camera `1232p30_4x3_640x480`, tts `ru_RU-dmitri-medium`, mic_gain 26.5 (set via UI slider), vlm `qwen` (qwen3vl active).

## Notes

- zram is currently **disabled** on the Jetson (Swap 0B); steady-state available memory with CUDA
  Whisper + Cosmos `-c 4096` is ~1.5-1.8 GiB (with A2 presence/voice models loaded: 30-min soak min 1084 /
  avg 1408 / max 1558 MiB, idle 1608 MiB; 0 OOM). Avoid loading extra models concurrently; see troubleshooting in the docs.
- Re-enable zram instructions are in `docs/Web-Vision-Chat-Documentation.md` §5.
- Camera frames are JPEG q70 (was q80; measured live WS average 36,992 → 27,344 bytes, −26%) in both audio and minimal chats.
- Cosmos VLM runs `-ngl 999 -c 4096 --image-min-tokens 512` (~2.0 GiB available with CUDA Whisper worker + TTS loaded).
- Log rotation: weekly `truncate -s 0` via `/etc/cron.d/jetson-vision-chat` (outside the repo).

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
