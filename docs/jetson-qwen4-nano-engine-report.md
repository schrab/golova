# Qwen4-35B-A3B / Nano-Engine on Jetson Orin Nano 8GB — trial report (2026-12-22)

**Bottom line:** the package installs and the engine works (serves an OpenAI-compatible
API on the LAN, and passes a 4K needle-in-a-haystack test with exact recall), but on this
Orin Nano 8GB it is **far too slow for interactive use** as measured. The 4K request took
5.4 minutes for a 12-token answer, and the 62K request did not finish in ~31 minutes and
was stopped. The model was unloaded (server stopped). All files were kept; no GGUF was
deleted.

---

## 1. Source package (USB stick)

- USB drive: `/dev/sda1`, exFAT, label `256GB`, 233 GiB total, 224 GiB used / 9.1 GiB free,
  mounted at `/mnt/usb256` with `uid=1000,gid=1000,umask=022` (mount does not survive
  reboot; remount after each boot).
- Package on stick: `/mnt/usb256/qwen4-offline/` (29 GB), prepared on Omarchy Linux.
  - `gguf/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf` — 19,360,743,520 B (18.03 GiB)
    SHA-256 `8f74f0d5a9dda914c5dc2046249002d529cdbb84155559514921779d68b61810`
  - `gguf/Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf` — 11,520,258,240 B (10.73 GiB)
    SHA-256 `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4`
  - Unmodified Unsloth `Qwen4-35B-A3B-GGUF` `UD-Q3_K_XL` shards (28.76 GiB total).
  - `Nano-Engine/` — C11 + CUDA (`sm_87`) engine source, zero runtime dependencies.
  - `install-on-jetson.sh`, `fetch.sh`, `SHA256SUMS`, `README-OFFLINE.md`, `logs/status.txt`.
- SHA-256 of both shards verified **OK on the Jetson** (twice; the original install log
  `~/qwen4-install.log` and the earlier verify run both show `OK`).

## 2. Pre-install system prep

- Power mode was `15W` (mode 0). Switched to **MAXN_SUPER** (mode 2) with
  `sudo nvpmodel -m 2 --force`; this build requires a reboot, which `--force` performed.
- `sudo jetson_clocks` applied (CPU max 1,728,000 kHz).
- System already on `multi-user.target` (headless); no swap active.
- Free space before install: **72 GiB** (need: ~50 GiB: 28.8 GiB shards + ~18 GiB packed).
- A reboot cleared the `/mnt/usb256` mount; the stick was remounted before installing.

## 3. Installer bugs found and fixed

Both bugs are in the package's `install-on-jetson.sh`. The file on the stick was **not
modified**; a patched copy was made at `~/qwen4-offline-fixed/install-on-jetson.sh`
(with `gguf` symlinked to the stick and a copy of `Nano-Engine`), and run from there.

1. **`df` option clash** —
   `avail_of() { df -PB1 --output=avail "$1" | tail -1 | tr -d ' '; }`
   On GNU coreutils 9.4 (Ubuntu 24.04) `-P` and `--output` are mutually exclusive:
   `df: options -P and --output are mutually exclusive`. `avail` came back empty and the
   space check aborted.
   Fix: `df -B1 --output=avail "$1" | tail -1 | tr -d ' '` (prints 77,059,002,368 B free).
2. **`local` unbound variable under `set -u`** —
   `copy_gguf()` had
   `local name="$1" expected="$2" src="$GGUF_SRC/$name" dst="$GGUF_DST/$name"`
   On bash 5.2.21 the later assignments in the same `local` statement do not see `name`
   yet → `name: unbound variable` and abort before copying.
   Fix: four separate `local` lines.

Workflow mistake on my side: `--verify` (SHA-256 over 28.7 GiB on the slow-ish USB) was
re-run on retries 2 and 3 — the 28.8 GB was read from USB three times for hashing before
the copy. **No GGUF was copied on failed attempts** (both aborted before the copy step).
The successful run skipped `--verify` and copied the shards exactly once.

## 4. Install results (`INSTALL_EXIT=0`)

- Shards copied once → `~/Downloads/` (sizes verified; destination has both GGUFs).
- Build `make -C ~/Nano-Engine all` succeeded with gcc + `/usr/local/cuda/bin/nvcc -arch=sm_87`:
  `qwen4_packer` (71K), `test_loader` (71K), `test_phase2` (4.2M), `qwen4_cli` (4.4M).
- `qwen4_packer` output in `~/models/qwen4/`:
  - `qwen4_fixed.bin` — **2.6 GiB** (main 2,597.11 MiB + MTP 32.24 MiB + tokenizer 8.53 MiB),
    written in 30.95 s (89.1 MB/s)
  - `qwen4_experts.bin` — **15.453 GiB** (displays as 16G): 41 layers × 256 experts,
    123 expert/map tensors (v1 uniform); fixed tensors: 788 (761 main + 27 MTP).
    Written in 252.08 s (65.8 MB/s). Layer strides L00 1456 KiB → L30 1664 KiB → L40 1728 KiB;
    main ≤ 1664 KiB, MTP ≤ 1728 KiB.
  - Total packing: **283.08 s**
  - Shard 2 indexed **in place, 0 B duplicated**: `per_layer_token_embd.weight`
    (IQ4_NL, dims [128, 160003584], data_off=192, 10,986.57 MiB)
    → **`~/Downloads/...00002-of-00002.gguf` must stay where it is** (its absolute path is
    embedded in `qwen4_fixed.bin`; the engine streams PLE weights from it).
    Shard 1 can be deleted to free ~18 GiB — **not deleted** (user instruction: keep GGUFs).
- Disk after install: **85 GiB used / 25 GiB free (78%)** (was 38 GiB used / 72 GiB free).

## 5. Server: launch and LAN exposure

- `qwen4_cli` defaults to `--host 0.0.0.0` (`main.c`: `http_host = "0.0.0.0"`;
  `http_server.c` binds `INADDR_ANY`), default port 8080. No config change needed.
- No firewall active: `iptables` INPUT policy ACCEPT (ufw not active). Port 8080 was free.
- Launch (detached so it survives SSH disconnect; log to `~/qwen4-server.log`):
  ```
  cd ~/Nano-Engine
  setsid ./qwen4_cli --serve --host 0.0.0.0 --port 8080 --ctx 65536 --kv q8 \
    --batch 1024 --mtp 1 --exp-min-ratio 0.25 > ~/qwen4-server.log 2>&1 < /dev/null &
  ```
- URL: **http://192.168.8.233:8080/v1** (Jetson LAN IP, DHCP — may change).
  Endpoints: `GET /health`, `GET /v1/models`, `POST /v1/chat/completions` (OpenAI-compatible,
  SSE streaming + tools).
- Verified from the Windows host (192.168.8.218): `/health` → 200
  `{"status":"ok","model":"qwen4-35b-a3b","ctx":65536,"cur_pos":0,"kv":"q8"}`;
  `/v1/models` → 200 (`qwen4-35b-a3b`, context_window 65536).

Startup stats (server log, ctx=65536, q8, batch=1024):

| Item | Value |
|---|---|
| Main fixed slab load | 2,324.30 MiB in 3.18 s (765.8 MB/s), O_DIRECT zero-copy |
| MTP blk.40 fixed slab | 32.24 MiB |
| Experts stream | 15.45 GiB, NVMe O_DIRECT, backend pinned-6CPU (128 KiB stripes) |
| PLE stream | 10.73 GiB in-place (Shard 2) |
| Expert RAM cache (auto) | 2,065 MiB (fixed_est 3,555 MiB, stream_embd=ON) |
| Cache geometry | 1,373 slots (824×1456 KiB + 549×1664 KiB) = 2,063.8 MiB = 13.4% of experts + MTP 32×1728 KiB (54 MiB) |
| token_embd | zero-RAM streaming (IQ4_NL, 1152 B/row, 2048-row mini-cache 2.2 MiB; freed 272.8 MiB) |
| KV cache | 748.0 MiB (ctx 65536, q8 INT8) |
| DeltaNet + PLE | 126.2 MiB |
| Tokenizer | 248,320 tokens, 247,587 merges |
| RAM while serving | 6.9 GiB used / ~425–440 MiB available (of 7.3 GiB) |
| RAM after unload | 2.3 GiB used / 5.0 GiB available |

## 6. Test results (through the HTTP API)

Test script: `~/nano-test/longctx_test.py` (on Jetson). It builds N filler lines
("Record 000001: …" 24 words from a 26-word list), hides
`IMPORTANT NOTE: The access code for vault 7 is TANGERINE-4821-OSPREY.` at 50% depth,
then asks at the end: "What is the access code for vault 7? Reply with only the code."
Token rate measured on the real tokenizer: **49.125 tokens/line**.

| Test | Prompt tokens | Completion | Total time | Prefill | Decode | Outcome |
|---|---|---|---|---|---|---|
| Smoke ("Reply with just: ok") | 28 | 1 (`ok`) | 4.64 s | 7.4 tok/s | 1.6 tok/s | OK (first request after load) |
| Calibration (40 lines) | 1,989 | 8 (cap) | 50.07 s | 44.8 tok/s | 1.4 tok/s | Reply `TANGERINE-4821` (truncated at 8 tokens; needle present) |
| **4K needle** (81 lines, 13,703 chars) | **3,950** | 12 | **323.9 s** | **18.1 tok/s** (~218 s) | **0.1 tok/s** (~120 s) | **NEEDLE FOUND** — reply `TANGERINE-4821-OSPREY` (exact) |
| 62K needle (1,262 lines, 211,385 chars) | target 62,000 | — | **stopped after ~31 min** | not completed | — | Aborted (user); no result |

Notes:

- The 4K run was the first POST after a server restart and includes cold-start overhead
  (the server log shows the request itself: `prompt=3950 (hit=0, eval=3950 @ 18.1 tok/s) |
  gen=12 @ 0.1 tok/s | 323.83s`). A second request on a warmed server (the 2K calibration)
  prefilled at 44.8 tok/s.
- Single-threaded server: `accept() → handle_client() → close()`; `/health` does not
  answer while a request is being processed. One transient ~30 s unresponsiveness was
  observed right after the first completion; it recovered on its own; not investigated.
- 62K run: while it ran, `read_bytes` of the `qwen4_cli` process advanced
  **+1.50 GB in 4 s ≈ 375 MB/s**, with 6 NVMe worker threads busy (load avg ~6.1) and
  GR3D sampled at 0% at instants — prefill at this length is **NVMe-expert-streaming bound**.
  The server only logs a request when it completes, so there is no live progress readout
  (no reliable real-time ETA).
- README benchmark claims (not reproduced here, for reference): steady-state decode
  9–15 tok/s at 32K/64K; 6,232-token needle recall prefill 94.5 tok/s / decode 9.46 tok/s;
  total system RAM ~6.0–6.05 GiB at 64K.

## 7. Conclusion

1. **Functional: yes.** The offline install works end-to-end (both installer bugs fixed
   locally), the engine loads within 8 GB, serves on the LAN, and retrieves a needle at
   50% depth in a ~4K-token prompt exactly (`TANGERINE-4821-OSPREY`).
2. **Usable interactively on Orin Nano 8GB: no — too slow as measured.** A 4K-token
   request took **5.4 minutes** for a 12-token answer; the 62K request did not finish
   in **~31 minutes** and was killed. Prefill is limited by NVMe expert streaming
   (~375 MB/s observed) and the server processes one request at a time.
3. **Root constraints:** the expert set (15.45 GiB) far exceeds RAM; only ~2.0 GiB is
   cached (13.4%) on an 8 GB board, so ~every 1024-token batch re-reads nearly all
   experts per layer (~13.4 GiB NVMe per batch after cache), which is why 62K tokens
   explodes. Warmed 2K prefill reached 44.8 tok/s, but decode observed was 0.1–1.6 tok/s
   in these cold-first-request tests — far from the README's 9–15 tok/s claims, which were
   not approached here.
4. **Decision taken:** stop → **model unloaded** (server process killed; port 8080 free;
   RAM back to 2.3 GiB used / 5.0 GiB available). No GGUF deleted; both shards remain in
   `~/Downloads` and on the stick. No `expert-profile.bin` was written on SIGTERM.
5. **If revisited on this board:** retest steady-state speeds after a warm-up request
   before judging; keep prompts ≤ ~2K tokens for one-shot use; or use a smaller model
   (Jetson AI Lab: *"Orin Super Nano supports only the 2B model when running with vLLM"*
   for Cosmos Reason; vLLM 2B path is the supported one for 8 GB). Deleting Shard 1
   (`~/Downloads/...00001-of-00002.gguf`, ~18 GiB) recovers space if it is not needed —
   **keep Shard 2**.

## 8. Current state (end of session)

- `qwen4_cli`: **not running**; port 8080 free; model unloaded.
- Power mode: MAXN_SUPER (25W), jetson_clocks applied; `multi-user.target` (headless).
- Disk `/`: **85 GiB used / 25 GiB free (78%)**.
- RAM: 2.3 GiB used / 5.0 GiB available.

Files on the Jetson (`/home/enochroot/`):

| Path | Size | Notes |
|---|---|---|
| `Nano-Engine/` | 14 MB | built repo: `qwen4_cli`, `qwen4_packer`, `test_loader`, `test_phase2`, `kernels.o`, README |
| `models/qwen4/qwen4_fixed.bin` | 2.6 GiB | packed fixed weights (embeds Shard 2 path) |
| `models/qwen4/qwen4_experts.bin` | 16 GiB | 4 KiB-aligned MoE experts for O_DIRECT streaming |
| `Downloads/Qwen4-...-00001-of-00002.gguf` | 19 GiB | copy of Shard 1 (deletable, kept) |
| `Downloads/Qwen4-...-00002-of-00002.gguf` | 11 GiB | **Shard 2 — keep in place** (PLE streaming) |
| `qwen4-offline-fixed/` | 1.2 MB | patched installer copy + symlink to stick gguf + repo copy |
| `nano-test/longctx_test.py` | 2.4 KB | needle test script (args: `big <target_tokens> <tokens_per_line>`) |
| `nano-test/4k.log`, `big.log` | | 4K result and aborted 62K log |
| `qwen4-install.log` | 10 KB | full `bash -x` installer trace (successful run) |
| `qwen4-server.log` | 1.7 KB | server startup + request logs |
| `jetson-qwen4-nano-engine-report.md` | this file | |

On the USB stick (`/mnt/usb256/qwen4-offline/`): original package untouched (29 GB) plus
a copy of this report; both GGUFs still present.

Restart server (when wanted):

```bash
cd ~/Nano-Engine
setsid ./qwen4_cli --serve --host 0.0.0.0 --port 8080 --ctx 65536 --kv q8 \
  --batch 1024 --mtp 1 --exp-min-ratio 0.25 > ~/qwen4-server.log 2>&1 < /dev/null &
```

Stop / unload: `pkill -x qwen4_cli`.

Quick test: `python3 -u ~/nano-test/longctx_test.py big 4000 49.125`
(or `calib` for the 40-line calibration).
