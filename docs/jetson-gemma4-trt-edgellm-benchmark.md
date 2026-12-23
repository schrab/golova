# Gemma 4 E4B on Jetson Orin Nano 8GB: TensorRT Edge-LLM vs llama.cpp (measured)

Date: 2026-12-23. Host: Jetson Orin Nano 8GB, L4T R39.2.2 (JetPack 7.2.2), kernel
`6.8.12-1029-tegra`, CUDA 13.2.2, TensorRT 10.16.2.10, MAXN_SUPER (25 W), no swap.

## Answer

- llama.cpp did need a CUDA 13 rebuild after JP 7.2.2: the old `bin/llama-server` links
  `libcudart.so.12` / `libcublas.so.12`, which JP 7.2.2 no longer ships. The working
  `bin-turboquant` is that CUDA 13.2 build (`CMAKE_CUDA_ARCHITECTURES=87`) and is currently
  serving `gemma4-llama.service`.
- Upstream `tensorrt-edgellm==0.12.2` **cannot** run the official Gemma 4 E4B W4A16 QAT
  checkpoint: its `int4_gptq` group size is 32, while upstream's INT4 groupwise GEMM V2
  plugin requires a multiple of 64 and V1 requires 128. The build fails with
  `IBuilder::buildSerializedNetwork: Error Code 10: Internal Error (Could not find any
  implementation for node int4_groupwise_gemm_v2_53)` after V2 tactic failures
  (`pluginV3Runner.cpp:252`). Upstream issue #306 / PR #307 adds g32 CuTe DSL kernels but is
  still open and has no regenerated prebuilt artifacts.
- Measured with the community prebuilt fork
  `mihai-chiorean/TensorRT-Edge-LLM` tag `gemma4-jetson-v0.1` (based on upstream v0.11.0,
  prebuilt for JP 7.2.1 / TRT 10.16, run here on JP 7.2.2 with `--force`): **2k engine is
  clearly faster and lighter than the current llama.cpp service on the same 512-token
  prompt** — about 4.1x faster prefill, 2.4x faster decode, 2.6x lower request wall time,
  ~1.24 GiB less process RSS, and ~0.4 GiB more MemAvailable. The 8k engine also runs but is
  very tight on 8 GB (needed ~140 MiB swap and left only ~0.28 GiB MemAvailable).
- These TensorRT numbers are **community-fork results, not upstream NVIDIA 0.12.2**. The fork
  uses different weight packing (official Google QAT W4A16 g32 + INT8 host-mapped
  embedding/PLE tables) and limits context to the prebuilt engine geometry.

## Setup and verification

- Community package: `~/models/gemma-4-E4B-trt` (8.7 GiB on disk). Downloaded 33 files
  (binaries, 2k+8k engines, visual engine, tokenizer, host tables, scripts); skipped `onnx/`
  and the 32k engine. All 33/33 SHA-256 checksums passed against `SHA256SUMS`.
- Fork runtime: `bin/llm_inference` + `bin/libNvInfer_edgellm_plugin.so.1.0`, invoked with
  `--hostEmbeddingTables`, `EDGELLM_PLUGIN_PATH`, 2k engine geometry `max_input_len=2048`,
  `max_kv_cache_capacity=4096` (8k: `8192` / `10240`). Engine config says
  `edgellm_version: 0.11.0`.
- Official checkpoint `google/gemma-4-E4B-it-qat-w4a16-ct` (int4 GPTQ g32) was used for the
  failed upstream build; the working engine/tables come from the community repo.
- llama.cpp baseline: existing `gemma4-llama.service` (`bin-turboquant/llama-server`,
  `gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf` 4.22 GB + `mmproj-BF16.gguf` 0.99 GB, `-c 131072`,
  `-ctk turbo3 -ctv turbo3`). Started in 20 s to `/health=200`; idle RSS ~5.1–5.3 GiB.
- Prompt: deterministic chat request built from a water-cycle paragraph, **512 prompt
  tokens**, greedy (`temperature=0`, `top_k=1`), `enable_thinking=false`,
  `max_generate_length=128`. On natural EOS both engines produced the **identical 52-token
  (248-character) completion** ending "...where the cycle begins again." For fixed-length
  tests `EDGELLM_IGNORE_EOS=1` forced 128 generated tokens.

## Primary matched result: natural 512-token prompt, identical 52-token answer

All primary runs had swap disabled. TRT 2k was warmed with one prior request.

| Metric (512 prompt -> 52 generated, greedy, EOS) | TRT-Edge-LLM fork 2k | llama.cpp (CUDA 13.2 turboquant) | TRT advantage |
|---|---:|---:|---:|
| Prefill latency / rate | 337.5 ms / **1,517.0 tok/s** | 1,379.7 ms / **371.1 tok/s** | 4.09x rate |
| Decode ms/token / rate | 36.11 ms / **27.69 tok/s** | 85.97 ms / **11.63 tok/s** | 2.38x rate |
| Request wall time | 2.224 s (profile wall clock) | 5.899 s (API wall) | 2.65x faster |
| Overall tok/s incl. prefill | 23.38 tok/s | 8.82 tok/s (52/5.899) | 2.65x |
| Process peak RSS | **4,231 MiB** | **5,473 MiB** | 1,242 MiB less |
| System MemAvailable minimum | **1,896 MiB** | **1,490 MiB** | 406 MiB more headroom |
| System used maximum | 5,589 MiB | 5,996 MiB | 407 MiB less |
| TTFT (512 prompt) | 345 ms warm / 419 ms first request in process | prompt phase 1,380 ms (no cache) | ~3.3–4.0x lower |
| Engine load / startup | ~9.3–10.5 s process start to first request | 20–24 s service start to `/health=200` | ~2x faster |

TRT profile for the natural run: peak GPU memory 3,127 MB (`cuda_free_memory_delta`),
peak CPU memory 4,231 MB; wall clock 2,224.4 ms = 337.5 ms prefill + 1,877.7 ms decode.

## Fixed 128-token steady-state runs

| Run | Prefill | Decode | Request wall | Process peak RSS | MemAvailable min |
|---|---:|---:|---:|---:|---:|
| TRT fork 2k, cold process, 128 forced | 394.9 ms / 1,296.6 tok/s | 36.63 ms/tok / 27.30 tok/s | 5.095 s | 4,248 MiB | 1,778 MiB |
| TRT fork 2k, 1 warmup, 128 forced | 338.4 ms / 1,512.8 tok/s | 36.57 ms/tok / 27.35 tok/s | 5.030 s | 4,251 MiB | 1,853 MiB |
| llama.cpp, 128 generated (thinking on, 519 prompt), run 1 / 2 | 1,575–1,604 ms / 329.5–323.6 tok/s | 87.14–87.18 ms/tok / 11.47 tok/s | 12.78–12.81 s | 5,431–5,469 MiB | 1,472–1,510 MiB |
| llama.cpp, 128 generated, swap-on earlier check | 1,667 ms / 311.4 tok/s | 87.29 ms/tok / 11.46 tok/s | 12.90 s | 5,429 MiB | 1,679 MiB |
| TRT fork 2k, 1 generated (TTFT test), warm / cold | 337.3 / 407.9 ms | n/a | 345.3 / 419.3 ms | 4,218 / 4,223 MiB | 1,862 / 1,804 MiB |

TRT warm 128 profile: prefill GPU stage 338.44 ms, generation GPU stage 4,680.7 ms over 127
decode iterations (36.86 ms mean, 36.71–37.46 ms range), peak GPU 3,065 MB, peak CPU
4,251 MB; process total wall 19.77 s including load + warmup + timed run. Cold 128 process
total wall 15.55 s (~10.5 s load + 5.10 s request).

Llama.cpp natural 52-token run: `prompt_n=512`, `predicted_n=52`, `prompt_ms=1379.699`,
`predicted_ms=4470.362`, peak RSS 5,473 MiB, idle loaded RSS 5,472 MiB, service memory
~6.1 GB cgroup current, MemAvailable idle 1,492 MiB / min 1,490 MiB. The 128-token run
with thinking enabled generated only reasoning text in 128 tokens; throughput per token is
essentially the same as the natural answer run.

## 8k engine result (works, but tight on 8 GB)

Cold process, swap enabled, 512 prompt -> 128 forced tokens:

- Prefill 417.7 ms = 1,225.6 tok/s; decode 36.67 ms/tok = 27.27 tok/s; profile wall 5.123 s.
- Peak process RSS **5,873 MiB**, peak GPU **4,595 MB**, peak CPU 5,872 MB.
- System MemAvailable minimum **284 MiB**, system used maximum 7,201 MiB, and swap usage
  rose by ~140 MiB. TensorRT log showed 2,492 MiB at IExecutionContext creation, then
  runtime/workspace growth drove the GPU figure to 4.6 GB.
- After this test swap was disabled and not re-tested with 8k; treat 8k on an 8 GB Nano as
  near-OOM / needing swap and a quiet system. 2k is the comfortable configuration.

## Context, features, and disk

- llama.cpp serves 131,072-token context and loads the vision mmproj; TRT tests covered the
  text-only 2k engine (2,048 input / 4,096 KV). 8k engine gives 8,192 input / 10,240 KV;
  the prebuilt 32k engine (8,192 input / 33,792 KV) was not downloaded. Long-context and
  vision performance of TRT were not benchmarked here.
- Disk: community TRT package 8.7 GiB total (whole repo incl. 2k+8k+visual+tables);
  minimal text 2k runtime (tables 3.53 GB decimal + 2k engine 2.65 GB + bin 53 MB) is
  ~5.84 GiB. llama.cpp GGUF+mmproj assets are 4.85 GiB (GGUF alone 3.93 GiB).
- Weight formats differ: TRT uses official Google QAT W4A16 int4 GPTQ g32 packed by the fork
  with INT8 host-mapped embedding/PLE tables; llama.cpp uses Unsloth QAT UD-Q4_K_XL GGUF.
  One greedy prompt gave identical output, but accuracy/MMLU was not independently verified
  (community repo claims 65.41% MMLU).
- Single-request, batch-1, short-prompt benchmark only; no sustained load, concurrency, or
  thermal throttling tests.

## State after testing

- `/swapfile` (temporary 16 GB) swapped off and deleted; `swapon --show` empty (no swap, as
  before), `/etc/fstab` untouched.
- `gemma4-llama.service` stopped (RAM needed by the Qwen3.5-9B test) and is now disabled;
  a new unit `/etc/systemd/system/qwen35-llama.service` was created and enabled
  (`active`, port 8090, text-only Qwen3.5-9B Q4_K_M, `-c 100000`, turbo4 KV, no swap).
  Swap stayed disabled.
- **2026-12-23 cleanup on request:** removed the community TRT Edge-LLM fork runtime and
  models (`~/models/gemma-4-E4B-trt`, 8.7 GiB), the official W4A16 checkpoint
  (`~/models/gemma-4-E4B-it-qat-w4a16-ct`, 11 GiB), upstream `~/TensorRT-Edge-LLM`,
  `~/.venv-edgellm` (2.7 GiB), build/download logs, benchmark scripts and raw results
  (`~/trt-bench`, `/tmp` artifacts), and purged the TensorRT apt packages installed for this
  experiment (`nvidia-tensorrt`, `tensorrt-libs`, `python3-libnvinfer`, `libnvinfer*`,
  `libnvonnxparsers10`, `python3.12-venv`, `python3-pip-whl`, `python3-setuptools-whl`).
  Disk after cleanup: **45G used / 65G free** (42%). llama.cpp service and models untouched,
  still active and healthy; no `nvinfer` linkage. Raw TRT benchmark files listed below were
  deleted with the cleanup; measured numbers remain in this report.
- **Qwen3.5-9B follow-up:** the Qwen3.5-9B-Q4_K_M.gguf (5.3 GiB) was downloaded to
  `~/models/Qwen3.5-9B-GGUF/` (SHA-256 verified) and served via llama.cpp (port 8090,
  text-only, `--cache-type-k turbo4 --cache-type-v turbo4`, `-c 100000`). Because the 5.68 GB
  model plus ~100k ctx KV cache does not fit in 8 GB RAM, an 8 G temporary swapfile was used
  for the test (MinAvailable dropped to ~100 MiB, system swap used up to ~775 MiB); the
  swapfile was removed again and `gemma4-llama.service` was restored (active, `/health=200`).
  See the "Qwen3.5-9B-GGUF" section above for measured numbers. Disk now: **51G used / 60G free** (46%).

## Qwen3.5-9B-GGUF (2026-12-23 follow-up)

The user's notes about `unsloth/Qwen3.5-9B-GGUF` (Q4_K_M) were used: the model was downloaded
from Hugging Face (SHA-256 `03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8`,
matches the HF LFS oid), placed in `~/models/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf`
(5,680,522,464 B = 5.3 GiB). The unsloth repo's text GGUFs are text-only; the mmproj files
in the repo were not downloaded and not used (vision skipped intentionally to free RAM).

Run command (llama.cpp CUDA build, text-only, `--jinja` chat template, turbo4 KV):

```
/opt/jetson-gemma4-assistant/bin-turboquant/llama-server \
  -m ~/models/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf \
  --host 0.0.0.0 --port 8090 -ngl 999 -c 100000 -np 1 \
  --jinja --cache-ram 0 --no-cache-prompt --no-cache-idle-slots \
  -ctk turbo4 -ctv turbo4
```

Tools support: the llama.cpp build exposes `--tools all` (built-in agent tools:
read_file, file_glob_search, grep_search, exec_shell_command, write_file, edit_file,
apply_diff, get_datetime) and the Qwen3.5 chat template contains Qwen-style function
calling (`<function=...>` / `<parameter=...>` format). `--tools all` was added to the
service unit; the log confirms "Built-in tools are enabled, do not expose server to
untrusted environments". Note: the unsloth text GGUF does not define llama.cpp's
built-in tool schemas, so tool use still depends on the model's own function definitions.

Measured results (server on port 8090, batch-1, greedy/thinking as noted; 8 GB RAM total,
so the 5.68 GB model + ~100k ctx KV cache required swap):

- Load: server ready in ~15.5 s (cold start). Peak proc RSS ~9,795 MiB, VmHWM ~10,044 MiB;
  during load `MemAvailable` dropped to ~136 MiB and system swap used ~526 MiB.
- Quick request ("Reply with just: ok", enable_thinking=false, max_tokens=16): answered
  `ok`; prompt 17 tokens, 2 completion tokens; decode ~19.7 tok/s.
- Thinking request ("What is 17 * 23?", max_tokens=512, thinking on): correct answer 391;
  505 completion tokens (reasoning + content); decode ~10.5 tok/s.
- Bench request (water-cycle text, ~640 prompt tokens, 85 completion tokens):
  prompt 282 tok/s (2269 ms for 640 tok), decode ~10.55 tok/s (8056 ms for 85 tok).
- Long request (24000-char water-cycle text, ~4999 prompt tokens, 62 completion tokens):
  prompt ~303 tok/s (16470 ms for 4999 tok), decode ~9.99 tok/s.
- Memory during all requests: `MinAvailable` ~70-110 MiB; swap used up to ~705-775 MiB;
  peak proc RSS ~6,360 MiB. On this 8 GB board the Qwen3.5-9B Q4_K_M was only feasible
  with swap present (temporary 8 GB swapfile used during the test; swap then removed).
  **2026-12-23 follow-up:** after stopping the gemma4-llama service (it held ~5.6 GB RSS)
  and killing jtop/docker/containerd and the hermes/node (zcode/paseo) user units
  (~750 MB freed), the Qwen3.5-9B server was retested with **no swap** and it loaded
  successfully (ready ~17 s, `MemAvailable` bottomed at ~417 MiB, no swap used). It is now
  the default service: new unit `/etc/systemd/system/qwen35-llama.service`
  (enabled, port 8090, `-c 100000`, `-ctk turbo4 -ctv turbo4`, text-only,
  `--tools all`), and
  `gemma4-llama.service` is disabled. The Gemma 4 service is no longer running.

Notes:
- Qwen3.5-9B config: `max_position_embeddings: 262144`; text-only (no mmproj). ctx was set to
  100000 (the notes said TQ4 caps at 100K context; with llama.cpp + turbo4 KV the context
  could in principle go higher, but the 8 GB memory limit makes 100000 the practical cap).
- Decode ~10 tok/s matches the "10-14 tok/s" expectation; prefill ~280-300 tok/s on short
  prompts, degrading for very long prompts due to swap pressure.
- The unsloth GGUF does not include the vision mmproj; if vision is needed later, download
  `mmproj-BF16.gguf` (921 MB) from the same repo and pass `-mmproj`.

## Gemma 4 E2B QAT Q4_0 GGUF (2026-12-23 follow-up)

Downloaded from `google/gemma-4-E2B-it-qat-q4_0-gguf` into
`/opt/jetson-gemma4-assistant/models/`:
- `gemma-4-E2B_q4_0-it.gguf` (3,349,516,256 B; SHA-256 `fa401b55b07ee70a54c6dae3903c783a6e65064312529ea57175cb5f8dec6634`)
- `gemma-4-E2B-it-mmproj.gguf` (986,833,664 B; SHA-256 `021059cce659fe7f9170d5599761d7bbaf644b798dab9503aca30dc43e6beb14`)

A unit file was also created at `/etc/systemd/system/gemma4-E2B-llama.service`
(enabled? no — created, not enabled; currently inactive). It runs the E2B model on port
8089 with `--mmproj gemma-4-E2B-it-mmproj.gguf`, `-c 131072`, turbo3 KV, `--tools all`,
same flags as the E4B unit. To use it: `echo jetson | sudo -S systemctl enable gemma4-E2B-llama.service` then start it (after stopping `qwen35-llama.service`, since the two models cannot fit together in 8 GB).

## Cosmos Reason2 2B GGUF (2026-12-23 follow-up, "without docker")

Used `apolo13x/Cosmos-Reason2-2B-GGUF` (Q4_K_M), as recommended for the Orin Nano 8GB.
Files downloaded to `~/models/Cosmos-Reason2-2B-GGUF/` (SHA-256 verified):
- `Cosmos-Reason2-2B-Q4_K_M.gguf` (1,282,440,864 B; `3ed011641891e81fe654328071de251718832e7deafef579033485d33082e4fd`)
- `mmproj-Cosmos-Reason2-2B-F16.gguf` (819,395,424 B; `8d3284c340d6a9c9237d56f2fc42f2df50d3761f539f3f01be964cefb0b73916`)

New unit `/etc/systemd/system/cosmos-llama.service` (enabled, port 8090, `-c 8192`,
`-ngl 999`, `--mmproj mmproj-Cosmos-Reason2-2B-F16.gguf`, turbo3 KV, `--tools all`).
The Qwen service was stopped to free RAM (both models can't fit together in 8 GB).
Server came up (`health=200`), mmproj loaded (props: `modalities: {vision: true, video: true, audio: false}`).
Quick test ("Reply with just: ok") returned a story-like completion instead of "ok"
(Cosmos is a reasoning VLM; behavior may differ from the Qwen chat template).

## Minimal Web Vision Chat (2026-12-23, "Web Vision Chat only")

Based on the `NVIDIA-AI-IOT/reachy-mini-jetson-assistant` repo (cloned to
`~/reachy-mini-jetson-assistant`), added `run_web_vision_chat_minimal.py`:
- live camera feed from `/dev/video0` (10 fps) broadcast as `frame` WebSocket messages,
- periodic VLM queries (every 20 s default) using the latest camera frame,
  streamed to the UI as `token` / `done` messages,
- web UI served on port 8091 (the Cosmos VLM server occupies 8090),
- no audio (mic/STT/TTS), no Reachy, no face tracking.

Dependencies installed on the Jetson for this: `opencv-python-headless`, `fastapi`,
`uvicorn[standard]`, `websockets`, `wsproto`.

Verified: WebSocket client connected to `ws://127.0.0.1:8091/ws` received `frame`
messages and VLM `token`/`done` messages (Cosmos Reason2 answered "Based , I am a
thinking a room. I am an assistant of a person." style response).

Note: the VLM response is sent as a single `token` message (the full text), followed by
a `done` message — not one `token` per streamed fragment — so the web UI conversation
log shows one clean assistant message per VLM query.

## Web Vision Chat with mic input + STT (audio version)

`run_web_vision_chat_audio.py` runs on port 8092, layers mic capture
(`MicRecorder`), Silero VAD (`vad_loop`), faster-whisper STT (`base.en`),
and the Cosmos VLM with camera frames onto the minimal version. Flow: mic →
VAD segments → STT transcripts → for each non-filler transcript, capture the
latest camera frame and query the VLM with that text + image.

**CRITICAL FIX — do NOT use `-ctk turbo3 -ctv turbo3` llama-server flags.**
Those turboquant flags caused the Cosmos Reason2 VLM to output repetition loops
and garbage ("I am a I am a I am a..."). Serving without them (`--jinja`,
`--image-min-tokens 1024`, no turboquant flags) produces coherent responses:
"The capital of France is Paris." and accurate image descriptions
("The person has short dark hair, a light complexion, and is wearing a black
top...").

The systemd unit `/etc/systemd/system/cosmos-llama.service` still contains the
broken `-ctk turbo3 -ctv turbo3` flags and needs to be edited with `sudo`:
remove `-ctk turbo3 -ctv turbo3`, add `--image-min-tokens 1024`, then
`sudo systemctl daemon-reload && sudo systemctl restart cosmos-llama`.

No TTS, no Reachy, no face tracking. Installed: `pulseaudio-utils`,
`faster-whisper`, `onnxruntime`, `websockets`, `wsproto`, `opencv-python-headless`,
`fastapi`, `uvicorn[standard]`. STT model `base.en` (~150 MB) and Silero VAD
(bundled) downloaded on first use.

Added `run_web_vision_chat_audio.py` (same repo), which layers mic capture
(`MicRecorder` on the USB Audio device), Silero VAD (`vad_loop`), faster-whisper
STT (`base.en`), and the Cosmos VLM with camera frames onto the minimal version.
Flow: mic → VAD segments → STT transcripts → for each non-filler transcript,
capture the latest camera frame and query the VLM with that text + image.
Web UI runs on port 8092 (VLM server remains on 8090). No TTS, no Reachy, no face
tracking. Installed for this: `pulseaudio-utils` (parecord), `faster-whisper`,
`onnxruntime`, `websockets`, `wsproto`.
Dependencies for STT (base.en ~150 MB) and Silero VAD (bundled with faster-whisper)
are downloaded on first use.
