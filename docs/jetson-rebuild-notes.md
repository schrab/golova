# Jetson Orin Nano 8GB Super — Rebuild on official JetPack 7.2.x (L4T r39.2.x)

Last updated: 2026-12-21 (Asia/Ho_Chi_Minh)

## 1. Goal and final state

Goal: fully official NVIDIA JetPack 7.2.x on the Orin Nano 8GB Super (module p3767-0005,
carrier p3768-0000, "jetson-orin-nano-devkit-super"):

1. Install from the official JetPack 7.2.1 (L4T r39.2.1) ISO to NVMe.
2. `sudo apt update && sudo apt dist-upgrade` to r39.2.2.
3. Restore user data from the 256 GB exFAT backup.

State after this work:

| Item | Value |
|---|---|
| Rootfs | /dev/nvme0n1p1, ext4, UUID `c19b8212-8c37-45f5-a581-bfcb266b44e1`, PARTUUID `03728467-323f-4282-b759-66bfdccca9b5` |
| ESP | /dev/nvme0n1p10, FAT32, UUID `5286-E71D`, 64 MB (too small for fwupd capsule — see §4.3) |
| Kernel (39.2.2) | `6.8.12-1029-tegra` |
| OS | Ubuntu 24.04.5 LTS |
| /etc/nv_tegra_release | R39 REVISION 2.2 (GCID 48648412) |
| QSPI/UEFI firmware | 39.02.01 (ESRT 0x270201) — 39.02.02 capsule does not bump it, see §3.3 |
| nvidia-l4t-bootloader / -bsp | 39.2.2, `ii` (fully configured) |
| Boot chain | UEFI → `\EFI\BOOT\BOOTAA64.EFI` (GRUB) → `/boot/grub/grub.cfg` → `/boot/Image` + `/boot/initrd` |
| L4TLauncher | backed up as `\EFI\BOOT\Backup_BOOTAA64.efi` |
| User | `enochroot` / `jetson` (uid 1000, sudo/adm/dialout/video/render/...) |
| Hostname | `jetson` |
| Timezone | `Asia/Ho_Chi_Minh` (+07) |
| Network | `enP8p1s0` DHCP → 192.168.8.233 (internet OK) |
| UEFI vars | `RootfsStatusSlotA=0` (Normal), `L4TDefaultBootMode=1` (ExtLinux) |
| Bootloader slots | current 39.2.1, slot A active, both normal (`nvbootctrl dump-slots-info`) |

## 2. Install sequence that was used (official path)

1. Rufus 4.15 → 8 GB JetFlash, GPT / UEFI (non-CSM), DD image mode, official r39.2.1 ISO.
   ISO sha256 `f31cf35023cd072707dfc46ef23ed71318449516333055fe3bb9455a615395d0`.
2. Board booted from stick; QSPI capsule accepted (`Y`), firmware 39.02.00 → 39.02.01
   (ESRT `0x270201`, banner `39.2.1-gcid-46758480`).
3. GRUB `Install Jetson ISO r39.2.1` → `Install on NVMe`; preseeded autoinstall 13/13.
4. First boot then failed (see §3). The installer had produced a correct rootfs but
   non-bootable extlinux configuration.

## 3. Problems found and fixes

### 3.1 L4TLauncher cannot boot extlinux (firmware bug)

Symptom (serial):
```
L4TLauncher: Attempting GRUB Boot
L4TLauncher: Attempting Direct Boot
ExtLinuxBoot: Failed to get platform addition arguments
L4TLauncher: Unable to boot via extlinux: Device Error
L4TLauncher: Attempting Kernel Boot        # boot.img, root=/dev/mmcblk0p1 -> recovery loop
```

Root cause (from NVIDIA edk2-nvidia sources, tag uefi-202608.0 / main):
- `Silicon/NVIDIA/Application/L4TLauncher/L4TLauncher.c`: `ExtLinuxBoot()` allocates
  `ArgSize = StrSize(BootArgs) + MAX_CBOOTARG_SIZE` where `MAX_CBOOTARG_SIZE = 256 bytes`
  (= 128 UTF-16 chars of headroom), then calls
  `gNVIDIAPlatformKernelArgsProtocolGuid->Append(NewArgs, ArgSize)`.
- `Silicon/NVIDIA/Drivers/TegraPlatformBootManager/TegraPlatformBootManagerDxe.c`:
  `PlatformAppendKernelArgs()` → `UpdateKernelCommandLine()` appends every provider's
  argument (`bl_prof_dataptr=… bl_prof_ro_ptr=…`, display/PCIe args, …) and returns
  `EFI_DEVICE_ERROR` if `StrSize(NewArgs) > Size`.
- On this board the appended platform args are ~139 chars (e.g.
  `bl_prof_dataptr=2031616@0x267210000 bl_prof_ro_ptr=65536@0x267200000 …`), i.e. more
  than the fixed 128-char headroom. Shortening `APPEND` in extlinux.conf cannot help,
  because the headroom is independent of the APPEND length.
- The documented UEFI variables (`RootfsStatusSlotA=0`, `L4TDefaultBootMode=1`) were
  applied as specified in the r39.2.1 Developer Guide ("Set the System to Normal Boot
  from the Recovery Kernel Boot") — the extlinux failure remained, confirming the bug is
  not a stale-variable issue.

Fix used: NVIDIA's documented **GRUB support** alternative (Developer Guide, UEFI
Adaptation → "Grub support"):

```bash
sudo mv /boot/efi/EFI/BOOT/BOOTAA64.efi /boot/efi/EFI/BOOT/Backup_BOOTAA64.efi
sudo apt-get update
sudo apt-get install -y grub-efi-arm64-bin
sudo grub-install --bootloader-id=Ubuntu --efi-directory=/boot/efi --target=arm64-efi
# /etc/grub.d/40_custom:
#   menuentry 'Jetson Linux' {
#     search --no-floppy --fs-uuid --set=root c19b8212-8c37-45f5-a581-bfcb266b44e1
#     linux /boot/Image root=PARTUUID=03728467-323f-4282-b759-66bfdccca9b5 rw rootwait \
#       rootfstype=ext4 console=ttyTCU0,115200 mminit_loglevel=4 efi=runtime
#     initrd /boot/initrd
#   }
sudo sed -i 's/^GRUB_TIMEOUT_STYLE=/#GRUB_TIMEOUT_STYLE=/' /etc/default/grub
sudo sed -i 's/^GRUB_TIMEOUT=.*/GRUB_TIMEOUT=10/' /etc/default/grub
echo 'GRUB_TERMINAL=console' | sudo tee -a /etc/default/grub
sudo mv /etc/grub.d/30_uefi-firmware /etc/grub.d/42_uefi-firmware
sudo grub-mkconfig -o /boot/grub/grub.cfg
```

Result: `BootOrder: 000A (Ubuntu/GRUB) …`; boots standalone with the stick removed.

### 3.1b L4TLauncher patched to restore extlinux `FDT` + `OVERLAYS` (Dec 24 2026)

Context: enabling the IMX219 on CAM0 needed `tegra234-p3767-camera-p3768-imx219-A.dtbo`. Under GRUB, **`devicetree` does not work on Orin** (NVIDIA unsupported: EFI stub rejects the UEFI config-table FDT with magic `0xFFFFFFFF`, "Invalid header detected on UEFI supplied FDT, ignoring … Generating empty DTB"; forum "Devicetree entry does not boot properly in grub"). GRUB also ignores extlinux `OVERLAYS`, and writing the merged DTB to `A_kernel-dtb`/`B_kernel-dtb` had no effect because those partitions are consumed by L4TLauncher, not GRUB. Adding `devicetree` to the GRUB menu made the board unbootable; recovered over UART (COM6 115200) at the `grub>` command line by booting without `devicetree`, then restored `/root/40_custom.pre-imx219.bak` and `/root/grub.cfg.pre-imx219.bak`. `A_kernel-dtb`/`B_kernel-dtb` were restored from `/root/A_kernel-dtb.pre-imx219.bin`, `/root/B_kernel-dtb.pre-imx219.bin` (ESP copies `/boot/efi/*.pre-imx219.bin`); current partitions hash-match the backups.

Fix: patch a copy of stock L4TLauncher (`/boot/efi/EFI/BOOT/Backup_BOOTAA64.efi`, 114,688 bytes, sha256 `a848c03d3990b9d79c17e0d125e2f5eb149e85c1045388b37161baf05a603c7e`) to enlarge the ExtLinuxBoot kernel-args headroom:
- UEFI firmware **39.2.1-gcid-46758480** (L4T r39.2.2, QSPI ESRT 39.02.01) — the patch is **version-specific**.
- File offset / VMA in `.text` **0xf400**: instruction word `0x91040013` (`add x19, x0, #0x100`, bytes `13 00 04 91`) → `0x91100013` (`add x19, x0, #0x400`, bytes `13 00 10 91`).
- Why: `ExtLinuxBoot()` sets `ArgSize = StrSize(BootArgs) + 0x100` (256 B = 128 UTF-16 chars); `PlatformAppendKernelArgs()` appends ~139 chars of platform args and returns `EFI_DEVICE_ERROR`; `0x400` = 1024 B (512 chars) headroom. Verified with `objdump -d --start-address=0xf3f4 --stop-address=0xf410`.
- Patched copy: `/boot/efi/EFI/BOOT/L4TLauncher_fixed.efi`, sha256 `90d0b5aeca040573716ad1c3ba5cfd53f95c1c27d61ef7532161a6cef69e285b`. Stock original intact at `/boot/efi/EFI/BOOT/Backup_BOOTAA64.efi` and `/root/Backup_BOOTAA64.efi.orig`.
- UEFI boot entry: `Boot0009* L4TLauncherFixed` (`HD(10)/File(\EFI\BOOT\L4TLauncher_fixed.efi)`); `BootOrder: 0009,000A,0008,...` (patched L4TLauncher default, Ubuntu/GRUB `000A` fallback). Verified boot (`BootCurrent: 0009`): EFI stub `Using DTB from configuration table`, patched launcher applied the extlinux entry (initially `Camera IMX219-A (CAM0)`, now `Camera IMX219-C (CAM1)`).

`/boot/extlinux/extlinux.conf` (backup `/root/extlinux.conf.pre-camera.bak`): `DEFAULT JetsonIO`, `FDT /boot/dtb/kernel_tegra234-p3768-0000+p3767-0005-nv-super.dtb`, `OVERLAYS /boot/tegra234-hdr40-i2s2-4pin.dtbo,/boot/tegra234-p3767-camera-p3768-imx219-C.dtbo` (physical CAM1 camera + prepared 40-pin I2S2 pinmux). `tegra234-hdr40-i2s2-4pin.dtbo` is a custom overlay (source `~/golova/scripts/i2s2_4pin.dts`; compiled `dtc -@ -I dts -O dtb -o /boot/tegra234-hdr40-i2s2-4pin.dtbo`; backup `/root/extlinux.conf.pre-i2s.bak`) that reproduces the stock Adafruit UDA1334A pins 12/35/40 (`soc_gpio41_ph7`, `soc_gpio44_pi2`, `soc_gpio42_pi0`, output pins with `tristate=0`) and adds pin 38 (`soc_gpio43_pi1`, I2S2_SDIN) for the INMP441 mic with **`tristate=1` (output driver high-Z) + `enable-input=1`** (output pins need tristate=0; tristate=0 on input pin 38 drove the pad and silently blocked capture; stock Respeaker 4-mic overlay uses tristate=1 for input); verified pins 50/51/52/53 function `i2s2`; recompiled dtbo hash matches installed `/boot/tegra234-hdr40-i2s2-4pin.dtbo`. APE I2S2 controls/routing are applied by `~/golova/scripts/setup_i2s_audio.sh` (now auto-run by launcher, `I2S_AUDIO=1`). Hardware wired and verified: speaker-test/paplay tone audible; INMP441 wiring VDD pin1=3.3V, GND pin6=GND, SCK pin12, WS pin35, SD pin38, L/R tied to GND selects left channel (`ch0` signal, `ch1` zero; L/R->3.3V would select right; floating L/R gave silence/transients). Raw INMP441 speech ~0.0002-0.0003 rms; default `MIC_GAIN=30.0` (tanh limiter; 10.0 -> 20.0 -> 30.0; measured peaks ≤0.03 at 20×); `parecord --channels=1` downmixes stereo platform-sound `(L+R)/2` (-6 dB; measured mono/ch0 scale 0.499, corr 0.996), so effective left gain ~15×; normal-distance speech rms ~0.006-0.012 (20× left onsets marginal). Clipping-check procedure: `AUDIO_DEBUG=1 AUDIO_DEBUG_DUMP_ALL=1`, loudly speak ~3 s at ~20 cm, inspect post-gain WAV for `np.abs(wave).max() < 0.95` (target < 0.9) and zero clipped samples; back off to `MIC_GAIN=20` if clipped; never exceed 35 without re-measuring (earlier 10× debug WAVs rms ~0.002-0.003, peak ~0.006-0.011, zero clipped). AEC is ON by default (`AEC_ENABLED=1`): the launcher detects I2S PipeWire `alsa_input.platform-sound.analog-stereo` / `alsa_output.platform-sound.analog-stereo` via `pactl`, unloads stale i2s AEC modules and loads a **fresh** `module-echo-cancel source_name=i2s_aec_source source_master=<src> sink_master=<sink> aec_method=webrtc aec_args="analog_gain_control=0 digital_gain_control=0 noise_suppression=0" rate=48000 channels=1` on every service start (reusing a loaded module across restarts was followed by distorted playback until reloaded), exports `MIC_SOURCE=i2s_aec_source` and `TTS_SINK=echo-cancel-sink` (TTS/filler play INTO the module virtual sink; the module cancels ~40 dB and forwards to physical `sink_master`). Launcher fixes `clock.force-quantum=480` (`AEC_QUANTUM` default 480; 0 disables): 480 (10 ms) keeps echo-cancel playback clean (440 Hz monitor capture through `echo-cancel-sink`: 2nd harmonic -137 dB, 0 phase jumps), while forcing 512 distorted it badly (2nd harmonic -9 dB, 133 phase jumps) and 1024 also (-10 dB); the module internal path runs at 480 and glitches against 512/1024 graph quanta. Direct physical-sink playback was clean. `AEC_ENABLED=0` unloads the module, exports raw I2S source and plays TTS on the physical sink (no echo cancel -> catches its own voice, live observed). If pactl/module load fails, fallback native PipeWire config is written to `~/.config/pipewire/pipewire.conf.d/99-golova-aec.conf` and its path logged (none persisted system-wide); raw capture is used for the current session. **Hoarseness root cause was playback level, not AEC:** 440 Hz acoustic tone measurements at the mic showed 2nd harmonic -15.8 dB at 90% sink volume, -20.7 dB at 70%, -25.8 dB at 50%, -20.2 dB at 30% (speaker/MAX98357A nonlinearity); launcher sets physical sink volume to `I2S_SINK_VOLUME` default **50%** (UI slider still changes it live). **Overlapped voices fix:** presence greeting/follow-up and chat shared `PiperTTS` and could play two `paplay` streams concurrently; `PiperTTS.speak()` is serialized (`_speak_lock`) and `PresenceLoop.interrupt()` cancels presence speech on VAD `speech_start` (per-speech cancel event + `stop_playback()`). **Mute mic button** wired: UI `ptt` -> `broadcaster.ptt_active` -> `vad_loop(is_muted=...)` discards audio/in-progress segment and resets Silero while muted (no STT/filler/barge-in); verified live. **STT/VLM fixes:** `no_speech_threshold` 0.1 -> 0.6 (`STT_NO_SPEECH_THRESHOLD`) because 0.1 dropped quiet valid short speech; quiet utterances normalized to 0.25 peak; undecodable -> `«(не расслышал)»`; `repeat_penalty=1.15` (`VLM_REPEAT_PENALTY`, 0 disables) stops Qwen3-VL-2B sentence repetition loops. `resolve_mic_input()` precedence: `MIC_SOURCE` -> `i2s_mic` -> USB Audio -> `platform-sound` -> default. Autostart: `golova-audio.service` systemd unit (deploy/golova-audio.service in the repo; waits for the user PipeWire session + VLM :8090; Restart=on-failure/10s, enabled, linger on; manage with systemctl, stdout appended to ~/run_web_vision_chat_audio.log). Startup log lines: `[aec] loaded fresh module-echo-cancel id=... source=i2s_aec_source ...`, `[aec] route: MIC_SOURCE=i2s_aec_source (capture) + TTS_SINK=echo-cancel-sink ...`, `[aec] PipeWire clock.force-quantum=480 ...`, `[audio] MIC_GAIN=30.0 AEC_ENABLED=1 MIC_SOURCE=i2s_aec_source TTS_SINK=echo-cancel-sink ENABLE_THINKING_FILLER=1 THINKING_FILLER_VOLUME=0.40 BARGE_IN_ENABLED=1`. Live verified: TTS-only playback on `i2s_aec_source` is near noise floor and triggers no VAD; speech over TTS survives; synthetic echo check logged 0 VAD/barge-in triggers; with AEC off self-echo was caught. VLM default: Qwen3-VL-2B-Instruct Q4_K_M + mmproj Q8_0 direct Russian (`VLM_DIRECT_RU=1`); revert to Cosmos + CT2 with `bash scripts/switch_vlm.sh cosmos` and back with `bash scripts/switch_vlm.sh qwen` (both verified live; systemd unit `qwen3vl-2b.service`). I2S2 internal loopback off (CTRL 0xa0=0x407 bit8=0); acoustic echo, not crossbar. Live STT/VLM/TTS verified "Hello, how are you?" and "This room is in the 7th floor." (earlier "Hello, what's up?" was a Whisper hallucination on noise). Stale USB-mic voice embeddings for persons #1–#4 backed up (`~/golova-memory.db.pre-voice-clear.bak`) and cleared via `python3 -m app.memory --clear-voice 1 2 3 4` so they re-enroll on I2S on the next ≥1.5 s utterance; re-check `VOICE_MATCH_THRESHOLD=0.55` after re-enrollment (live I2S re-enrollment verified: `[mem] voice enrolled for person #15`, 1024 bytes; #15 was merged into #1 after clearing stale face embeddings). Face embeddings are also camera-dependent: rows #1–#10 were C525-era and live same-person cosine #1 (C525) vs fresh IMX219 #15 was 0.3468, below `FACE_MATCH_THRESHOLD=0.42`, so IMX219 created new rows. Backed up (`~/golova-memory.db.pre-clear-face.bak`), added `--clear-face`, cleared face embeddings on pre-swap rows #1,#2,#3,#4,#7,#8,#9,#10, merged #15 into #1 (`--merge-person 1 15 --yes`; pre-merge backup `~/golova-memory.db.pre-face-merge.bak`): #1 keeps name Alexander and receives #15's IMX219 face embedding + I2S voice embedding; #11–#14 remain fresh IMX219 rows. Re-check `FACE_MATCH_THRESHOLD=0.42` on fresh IMX219 embeddings. MIC gain headroom checked at 30 (peaks measured <=0.045 at 30x; back off to 20 only if peak >= 0.95, never exceed 35 without re-measuring). Audio turn pipeline: state machine `IDLE -> LISTENING_UTTERANCE -> STT -> THINKING -> SPEAKING` with `pipeline_busy` set in every non-IDLE state (presence blocked); VAD runs on its own thread and the mic is never paused during TTS (presence no longer pauses around greetings/follow-ups). Thinking filler: one long ~30 s continuous sustained vowel Ээээ… at `~/golova/cache/thinking_filler.wav` (steadiest ~1 s of the take loop-extended with a pitch-aligned crossfade; voice/volume/text keyed, algo-v2 cache, volume 0.4) looped via `paplay --device=TTS_SINK` between STT and first TTS (the ~0.1 s paplay restart gap practically never occurs in a THINKING window) (stops at first TTS/barge-in/error/shutdown). Barge-in (`BARGE_IN_ENABLED=1`): VAD speech_start during THINKING/SPEAKING stops filler, kills active `paplay` (`PiperTTS.stop_playback()`), discards queued TTS sentences, aborts streaming, broadcasts done with `interrupted: true` and partial ru/en (existing UI tokens stay), and transitions to LISTENING_UTTERANCE using the preserved VAD buffer; `barge_in_event` is cleared each new utterance. Mic capture was fully rewritten (Dec 25 2026): pure-ALSA hw capture (native S32_LE 2ch 48k — plughw silently lies about format/rate; PipeWire capture streams degraded to trickle/burst delivery, the root cause of the recurring 'VAD idle' deafness), with (L+R)/2 + 65-tap band-pass FIR (300-3700 Hz) + 3:1 decimation to 16k mono in the reader; VAD uses an adaptive noise floor with hysteresis (1.25x envelope start gate capped at 0.0045, base-floor continuation — fixes false triggers, noise-glued mega-segments and mid-sentence splits); quiet utterances are normalized before Whisper and «(не расслышал)» feedback replaces silent drops; a mic watchdog (mic_health heartbeat, stall/trickle/drop self-heal, 8s grace) guards capture, and `golova-audio.service` (systemd, linger enabled) auto-starts the chat at boot. VLM switched (Dec 25 2026) to Qwen3-VL-2B-Instruct Q4_K_M + mmproj-Q8_0 (`~/models/Qwen3-VL-2B-GGUF/`, 1.11+0.45 GB) via `qwen3vl-2b.service` on :8090 with direct Russian mode (`VLM_DIRECT_RU=1`: STT transcribe ru -> Russian persona/prompts -> Russian answer, no CT2); measured 1542-2052 MB free with the full stack, TTFT 0.81-1.51 s, no think tags; Qwen3-VL-4B rejected (Q4 layout rejected by this llama.cpp build; Q3 at 788 MB free / 13.5 tok/s). Cosmos + CT2 sandwich remains as one-command revert: `bash ~/golova/scripts/switch_vlm.sh cosmos` (and `... qwen` to switch back), which flips the `golova-audio.service.d/vlm.conf` drop-in (`VLM_DIRECT_RU=0/1`) and restarts the chat; both directions verified live. Mic capture has a 5 s stall watchdog (restarts parecord when the PipeWire stream is orphaned  --  seen live Dec 25 2026: VAD idle after playback suspend/resume transitions until the next graph event) and the launcher keeps the I2S sink permanently RUNNING with a silent `paplay --raw /dev/zero` stream (`I2S_KEEPALIVE=1`) so those transitions do not occur; filler is the vowel-cycle phrase «Ааа… Ооо… Ууу… Ыыы» ×2, looped whole to ~30 s with a pitch-aligned seam crossfade, no flattening (algo-8 cache; chosen live). IMX219-A on CAM0 was tried first: the DT had `/bus@0/cam_i2cmux/i2c@0/rbpcv2_imx219_a@10` and `imx219 9-0010` probed but failed `-121` EREMOTEIO (no I2C ACK; `i2cdetect` buses 9/10 empty) — sensor/cable/adapter issue, not DTB. Camera was replugged to CAM1 and the IMX219-C overlay applied: bus 9 is i2c-mux `chan_id 1` and shows `UU` at `0x10`, `/dev/video0` exists, `v4l2-ctl --list-devices` shows `vi-output, imx219 9-0010`, and `v4l2-ctl --set-fmt-video=width=1280,height=720,pixelformat=RG10 --stream-mmap --stream-count=30 -d /dev/video0` streamed 30 frames at ~21.19 fps. Argus enumerates the single sensor as `sensor-id=0`; the GStreamer pipeline uses 1920x1080@30 (mode 2) with `nvvidconv ! video/x-raw, format=BGRx, width=640, height=360 ! appsink` (VIC scales, no CPU videoconvert; Python slices BGR once per capture) and Camera outputs 640x360 widescreen at 10 fps (full 16:9 view, no crop/stretch by default). Isolated CPU: 1280x720@60+videoconvert 56.9% main + 40.7% nvargus vs 1920x1080@30->640x360 BGRx 17.3% + 18.7%; live ~33% main + ~19% nvargus at 10 fps (26/26 unique WS frames in 2.55 s). BGRx->BGR color order verified on a live WS frame (red flag/yellow star correct). System `python3-opencv` 4.6 with `GStreamer: YES (1.24.1)` + system NumPy 1.26.4 are active; pip `cv2` 5.1.0 and user-site NumPy 2.5.5 are backed up as `cv2.pip-5.1.0.bak` / `numpy.pip-2.5.5.bak`.

**Reapply after any UEFI/bootloader update or reflash** (which restores stock `BOOTAA64.efi`/`Backup_BOOTAA64.efi` and may remove the boot entry): rebuild `L4TLauncher_fixed.efi` from the new stock `Backup_BOOTAA64.efi` — locate `add x19, x0, #0x100` near the `ExtLinuxBoot` debug strings / `Failed to get platform addition arguments` string with `objdump -d` (for the same 39.2.1 firmware reuse offset `0xf400`, bytes `13 00 04 91` → `13 00 10 91`), verify with `objdump -d --start-address=0xf3f4 --stop-address=0xf410`, copy to `/boot/efi/EFI/BOOT/L4TLauncher_fixed.efi`, and recreate the boot entry with `efibootmgr -c -d /dev/nvme0n1 -p 10 -L "L4TLauncherFixed" -l '\EFI\BOOT\L4TLauncher_fixed.efi'`.

### 3.2 Installer wrote the wrong ESP UUID into /etc/fstab

`/etc/fstab` had `UUID=5D7A-96F0 /boot/efi vfat defaults 0 1` — the **USB stick's** ESP
(or the ESP visible during install), not the NVMe ESP (`5286-E71D`). Effect: GRUB files
could land on the stick, and /boot/efi disappeared without the stick.

Fix:
```bash
sudo sed -i 's/UUID=5D7A-96F0/UUID=5286-E71D/' /etc/fstab
sudo umount /boot/efi && sudo mount /boot/efi    # now /dev/nvme0n1p10
```

Also discovered: `/boot/efi` FAT was dirty ("Volume was not properly unmounted"),
harmless but worth an `fsck.vfat` at some point.

### 3.3 ESP is only 64 MB — too small for the fwupd QSPI capsule

`apt dist-upgrade` to 39.2.2 fails at `nvidia-l4t-bootloader` (and leaves
`nvidia-l4t-bsp` unconfigured):
```
INFO. Enable fwupd no-esp-backup quirk for bf0d4599-20d4-414e-b2c5-3595b1cda402.
ERROR. fwupdtool install-blob failed.
```
`fwupdtool install-blob` says:
```
/boot/efi does not have sufficient space, required 62.9 MB, need additional 2.6 MB
```
The board capsule itself is only 12 MB (`/opt/ota_package/t23x/TEGRA_BL_3767_nanoe8gb_super.Cap`,
11,924,066 bytes), but fwupd decompresses to ~62.9 MB before writing to the ESP. The
installer creates a 64 MB ESP (63 MB usable, 5.5 MB used by GRUB) — short by ~1 MB.

Workaround in progress (no repartition): use the installer stick's 512 MB ESP, which the
firmware's `PreIsoInstaller` already used for the 39.02.00 → 39.02.01 capsule. Copy the
39.2.2 capsule over the stick's copy, boot the stick once (`BootNext`), let PreIsoInstaller
apply it, then finish `dpkg --configure -a`.

Long-term fix: repartition to an ESP of at least 512 MB (e.g. take the space currently used
by `recovery_alt`/`recovery-dtb_alt`/`esp_alt`, partitions 11–13, with rootfs redundancy
level 0), then reinstall GRUB and keep both bootloaders updated.

Outcome on 2026-12-21: the 39.2.2 capsule was staged through the stick's large ESP and the
installer's PreIsoInstaller path (bumping the stick's `EFI/version` to `0x270202` +
recomputed `EFI/ISO_ID`), accepted at the "NVIDIA QSPI Firmware Update Required" prompt,
and flashed — the bootloader slot switched A→B, but the UEFI banner and ESRT stayed
`39.2.1`/`0x270201`, and PreIsoInstaller hit its "Capsule staged 5 times but version not
bumped" guard. The capsule does contain `0x270202` stamps, so the firmware update itself
does not take on this board/ESP combination. To finish the package upgrade, the documented
skip marker was used:

```bash
sudo mkdir -p /opt/nvidia/l4t-packages
sudo touch /opt/nvidia/l4t-packages/.nv-l4t-disable-boot-fw-update-in-preinstall
sudo dpkg --configure -a
```

Both `nvidia-l4t-bootloader` and `nvidia-l4t-bsp` then configured cleanly at 39.2.2, with
the QSPI firmware remaining at 39.02.01. Revisit the firmware update only after enlarging
the ESP, or by booting a genuine 39.2.2 ISO (not available at the time), and always keep the
GRUB boot files and a recovery stick.

Stick artifacts: the original `EFI/version` and `EFI/ISO_ID` were backed up to
`/root/stick-version.bak` and `/root/stick-ISO_ID.bak` on the Jetson. Restore them before
booting the stick again, otherwise PreIsoInstaller will retry the capsule and halt on the
boot-loop guard.

### 3.4 nv-oobe only listens on the USB device-mode port

`nv-oobe.service` runs `/etc/systemd/nv-oobe.sh`, which reads the OOBE UART from
`/etc/nv-oem-config.conf`:
```
nv-oem-config-uart-port=ttyGS0
```
With no host attached to the Jetson USB device port, the OOBE waits forever on
`/dev/ttyGS0` (systemd shows `Job nv-oobe.service/start running (… / no limit)`), and the
normal serial console never reaches a login prompt.

Fix (used to complete the official OOBE on the STLink UART):
```bash
sudo sed -i 's/^nv-oem-config-uart-port=.*/nv-oem-config-uart-port=ttyTCU0/' /etc/nv-oem-config.conf
sudo reboot
```
OOBE then ran on `ttyTCU0`: license → language → locale (US) → timezone → UTC question →
full name `enochroot` → username `enochroot` → password `jetson` (weak password accepted)
→ network interface → hostname `jetson` → install/cloud-init.

Caveats: the OOBE chose a US timezone; it was corrected to `Asia/Ho_Chi_Minh` afterwards
(`sudo timedatectl set-timezone Asia/Ho_Chi_Minh`).

### 3.5 modprobe tpm_ftpm hangs in OP-TEE (boot/shutdown delay)

`modprobe --ignore-install tpm_ftpm` goes to `D` state:
```
optee_notif_wait+0x198/0x1b0
optee_rpc_cmd …
```
This blocks `nv-tee-supplicant.service`, delaying boot and shutdown by minutes
(systemd job timeouts 1m33s → 3m03s → …).

Mitigation applied:
```bash
echo 'blacklist tpm_ftpm' | sudo tee /etc/modprobe.d/blacklist-tpm-ftpm.conf
sudo systemctl mask nv-ftpm-device-provision.service
```
(Verify after the capsule update/reboot; if the hang persists, also check
`nv-ftpm-device-provision` in `/etc/systemd/system/multi-user.target.wants`.)

Also seen (benign, OOBE leftovers): `dnsmasq.service`, `isc-dhcp-server.service`,
`isc-dhcp-server6.service` failed. They only matter if `l4tbr0`/USB device-mode DHCP is
wanted.

## 4. Current boot configuration (for recovery)

- Serial console: `ttyTCU0`, 115200 8N1 (STLink VCP). **Important:** the STLink VCP only
  delivers data with DTR/RTS **low**; with them high the port is silent.
- GRUB menu (10 s timeout) on `ttyTCU0`; entry `Jetson Linux` boots
  `root=PARTUUID=03728467-…`.
- If GRUB is broken: boot the r39.2.1 stick, press `c`, then:
  ```
  set root=(hd1,gpt1)
  linux /boot/Image root=PARTUUID=03728467-323f-4282-b759-66bfdccca9b5 rw rootwait rootfstype=ext4 console=ttyTCU0,115200 mminit_loglevel=4 efi=runtime
  initrd /boot/initrd
  boot
  ```
- Recovery initrd shell (only with L4TLauncher active, i.e. `Backup_BOOTAA64.efi` restored):
  `Press [ENTER] to start bash in 30 seconds…` → `bash-5.1#`; mount rootfs:
  `mount /dev/nvme0n1p1 /x` (NVMe modules are loaded by that initrd).
- UEFI variables: GUID `781e084c-a330-417c-b678-38e696380cb9`; efivarfs write format is
  4-byte attributes `07 00 00 00` + value.

## 5. Remaining work

1. Restore data from the 256 GB exFAT drive (drive must be attached; keep models excluded):
   ```bash
   sudo mkdir -p /mnt/usb256
   sudo mount /dev/sdX1 /mnt/usb256        # exFAT; check `lsblk`
   cd /mnt/usb256/jetson-backup-20261221
   sudo tar -xpf home.tar       -C /
   sudo tar -xpf opt-gemma.tar  -C /
   sudo tar -xpf usr-local.tar  -C /
   sudo tar -xpf var-state.tar  -C /
   # system.tar only for selected /etc + /root files, review before extracting
   ```
2. Reinstall models/debs/snaps listed in `metadata.txt`, then append
   `jetson-upgrade-notes-append.md` notes to this document.
3. Optional hardening: enlarge ESP (§3.3), fsck the ESP, review the failed OOBE DHCP
   services, decide whether to keep GDM/graphical target on a headless box, and restore the
   stick's `EFI/version`/`EFI/ISO_ID` backups before ever booting it again.

The QSPI firmware stays at 39.02.01 by design of the skip marker; rootfs/kernel/userspace
are fully 39.2.2.

## 6. Backups

On the 256 GB exFAT drive (`/mnt/usb256/jetson-backup-20261221/`):

| File | Content |
|---|---|
| `home.tar` | `/home` (20.1 GB) |
| `opt-gemma.tar` | `/opt/jetson-gemma4-assistant`, models excluded (816 MB) |
| `usr-local.tar` | `/usr/local` (5.2 GB) |
| `system.tar` | `/etc`, `/root` and selected system files (210 MB) |
| `var-state.tar` | `/var` state (266 KB) |
| `esp.tar` | old ESP contents (64 MB) |
| `SHA256SUMS`, `metadata.txt`, `README.txt` | integrity + inventory |

Model weights and caches were intentionally excluded from the backup.

## 7. Data restore (completed 2026-12-21)

The 256 GB exFAT drive was mounted read-only at `/mnt/usb256` and restored with
`tar -xpf` directly to `/`, in this order:

| Archive | Restored | Notes |
|---|---|---|
| `home.tar` | `/home/enochroot` | 19 GB; ownership already `enochroot:enochroot` (uid/gid 1000) |
| `opt-gemma.tar` | `/opt/jetson-gemma4-assistant` | 779 MB, models excluded by design |
| `usr-local.tar` | `/usr/local` | 4.9 GB incl. CUDA 13.2 toolchain |
| `var-state.tar` | `/var/lib/tailscale` | Tailscale state only; tailscale package not yet installed |
| `system.tar` | `/root` only | merged; old `/etc` deliberately NOT extracted |

`system.tar` was **not** extracted over `/etc`: it contains the installer-bugged fstab
(`UUID=5D7A-96F0`), the old GRUB defaults, old `nv-oem-config.conf` (`ttyGS0`), host keys and
timezone. After restore the critical files were re-verified unchanged:

```text
/etc/fstab                          UUID=5286-E71D /boot/efi (NVMe ESP)
/etc/nv-oem-config.conf             nv-oem-config-uart-port=ttyTCU0
timedatectl                         Asia/Ho_Chi_Minh (+07)
/boot/grub/grub.cfg                 Jetson Linux entry present
nvidia-l4t-bootloader / -bsp        ii, 39.2.2
```

Post-restore fixes:

- `home.tar` replaced `~/.ssh/authorized_keys` with an old key set; the fresh key was
  re-appended from `/root/pre-restore/authorized_keys` and verified with
  `ssh -o IdentitiesOnly=yes`.
- `/etc/alternatives/cuda` was dangling on the fresh image; recreated:
  `sudo ln -sfn /usr/local/cuda-13 /etc/alternatives/cuda`
  (`/usr/local/cuda-13` → `/etc/alternatives/cuda-13` → `/usr/local/cuda-13.2`).
  `nvcc` now reports V13.2.86.
- Restored user systemd units (will start on graphical login):
  `hermes-gateway.service`, `paseo.service`, `sync-wiki.service`/`.timer`,
  `com.zhipu.zcode.server.<id>.service`; `~/.hermes/hermes-agent/.hermes/bin/hermes` exists.
- The backup drive was unmounted after restore (`umount /mnt/usb256`).
- OpenCode was not installed on the fresh rootfs. Reinstalled the version found in the
  restored logs (1.18.32, `curl -fsSL https://opencode.ai/install | bash -s -- --version 1.18.32`),
  symlinked for all shells:
  `sudo ln -sfn /home/enochroot/.opencode/bin/opencode /usr/local/bin/opencode`.
  Restored data: `~/.config/opencode` (opencode.jsonc, node_modules),
  `~/.local/share/opencode/opencode.db` (47 MB sessions DB), `auth.json`, `storage/`,
  `snapshot/`, `repos/`, `~/.cache/opencode`. A pre-upgrade copy of the DB was kept as
  `~/.local/share/opencode/opencode.db.pre-20261221` (plus the pre-existing `opencode.db.bak`).


Still missing by design: model weights (excluded from `opt-gemma.tar`), the `tailscale`
package (state only was saved), and any packages that were only present in the old rootfs
(see `metadata.txt` for the recorded list).

## 8. Qwen4-35B-A3B / Nano-Engine trial (2026-12-22)

Full report: `jetson-qwen4-nano-engine-report.md` (on the Jetson; copy in the stick's
`qwen4-offline/` folder). Condensed:

- Offline package `qwen4-offline/` (29 GB) on the 256 GB stick → unmounted during reboot,
  remounted at `/mnt/usb256`; both GGUF SHA-256 OK.
- Installer bugs fixed in a copy (`~/qwen4-offline-fixed/`, stick untouched):
  1. `avail_of(): df -PB1 --output=avail` → coreutils 9.4 rejects `-P` with `--output`;
     fixed to `df -B1 --output=avail`.
  2. `copy_gguf(): local name="$1" expected="$2" src="$GGUF_SRC/$name" dst="$GGUF_DST/$name"`
     → bash 5.2 under `set -u`: `name: unbound variable`; split into separate `local` lines.
- Prep: `nvpmodel -m 2 --force` → reboot into MAXN_SUPER, `jetson_clocks`; already
  `multi-user.target`, no swap.
- Install OK: `~/Nano-Engine` built; `~/models/qwen4/qwen4_fixed.bin` 2.6 GiB (30.95 s) +
  `qwen4_experts.bin` 15.453 GiB (41 layers × 256 experts, 252.08 s) — total 283.08 s.
  Both GGUFs copied to `~/Downloads` (kept; Shard 2 must stay for PLE streaming).
  Disk: 85 GiB used / 25 GiB free.
- Server: `qwen4_cli --serve --host 0.0.0.0 --port 8080 --ctx 65536 --kv q8 --batch 1024
  --mtp 1 --exp-min-ratio 0.25` → `http://192.168.8.233:8080/v1` (no firewall).
  While loaded: 6.9 GiB RAM used; expert cache 2,065 MiB (13.4% of experts), KV 748 MiB.
- Tests via LAN API (needle = code hidden at 50% depth):
  - 2K calibration: prompt 1,989 tok, 50.07 s (44.8 tok/s prefill, 1.4 tok/s gen).
  - 4K: prompt 3,950 tok, **323.9 s** total (18.1 tok/s prefill, 0.1 tok/s gen — first
    request after restart) → exact reply `TANGERINE-4821-OSPREY`.
  - 62K: stopped after ~31 min unfinished; NVMe reads observed ~375 MB/s (I/O-bound).
- **Conclusion: functional but too slow for interactive use on Orin Nano 8GB.** Model
  unloaded 2026-12-22 (server stopped, port 8080 free, RAM 2.3 GiB used / 5.0 GiB
  available). No GGUF deleted. Restart command and file list are in the report.

## 9. Gemma 4 E4B QAT restored (2026-12-23)

- `opt-gemma.tar` restored `/opt/jetson-gemma4-assistant/` binaries only; its `models/`
  directory was excluded from the backup. Re-downloaded from HF
  `unsloth/gemma-4-E4B-it-qat-GGUF` into `/opt/jetson-gemma4-assistant/models/`:
  - `gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf` — 4,215,695,776 B; SHA-256
    `df0fd4ee07072c607c29a0a1cb4f98918426cca12f45a2776bdd6ee6d09a4de3` OK
  - `mmproj-BF16.gguf` — 991,552,320 B; SHA-256
    `7c9bafa27f82d658eda805c1d82ef62bb0368e1ff75f64f77de58ad318beaaf9` OK
  - Disk after download: 90 GiB used / 20 GiB free.
- Service `/etc/systemd/system/gemma4-llama.service` (enabled, active):
  `bin-turboquant/llama-server -m .../gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf
  --mmproj .../mmproj-BF16.gguf --host 0.0.0.0 --port 8089 -ngl auto -c 131072 -np 1
  --jinja --tools all --cache-ram 0 --no-cache-prompt --no-cache-idle-slots
  -ctk turbo3 -ctv turbo3`, env
  `LD_LIBRARY_PATH=/opt/jetson-gemma4-assistant/bin-turboquant:/usr/local/cuda-13.2/targets/sbsa-linux/lib`
  (JetPack 7.2 does not have CUDA runtime in ldconfig; the old baseline `bin/llama-server`
  CUDA 12 build won't start without `libcudart.so.12`).
- API `http://192.168.8.233:8089/v1`; `/health` ok; `/v1/models` lists
  `gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf` (capabilities completion + multimodal, n_ctx 131072).
  Startup ~24 s incl. warmup; journal shows `loaded multimodal model ... mmproj-BF16.gguf`.
- Tests: LAN text "Reply with just: ok" → `ok`, 24.8 tok/s gen; vision test (PNG red
  circle) → `Red` (123 thinking tokens, 12.1 s). Loaded RAM: 6.0 GiB used / 1.3 GiB
  available (RSS 5.2 GiB). No warnings/errors. Qwen4 remains unloaded (port 8080 free).
- **Qwen4 GGUFs removed 2026-12-23** from `~/Downloads/` (both shards, ~28.8 GiB);
  packed `~/models/qwen4/` (19 GiB) removed the same day; root disk now 43 GiB used /
  67 GiB free. Stick `/mnt/usb256/qwen4-offline/` (29 GiB incl. both GGUFs) also removed
  2026-12-23 (stick now 196G used / 38G free). Only small leftovers kept: `~/Nano-Engine`,
  `~/qwen4-offline-fixed`, `~/nano-test`, logs, and `jetson-backup-20261221/` on the stick.

## 10. Connecting from the Windows host (schra)

Quick reference (full copy: `C:\Users\schra\jetson\CONNECTION.md`):

- `ssh jetson` — host alias in `C:\Users\schra\.ssh\config`
  (`Host 192.168.8.233 jetson`, `User enochroot`, `IdentityFile C:/Users/schra/.ssh/jetson`,
  `IdentitiesOnly yes`).
- Jetson: `192.168.8.233` (DHCP, `enP8p1s0`, MAC `3c:6d:66:1e:a7:b7`), port 22, hostname
  `jetson`, user `enochroot`, password `jetson`; key ED25519 fingerprint
  `SHA256:jDj+xdSuZ0R3qabuuGFAHmD8cc2p+2rF77vsKUOgMCo`.
- Windows host LAN IP `192.168.8.218`. known_hosts updated 2026-12-21 for the new rootfs
  (backup `known_hosts.bak-20261221`); reset with `ssh-keygen -R 192.168.8.233` if needed.
- `scp file jetson:~/` works; `ssh -o BatchMode=yes jetson '<cmd>'` for scripts.
- From PowerShell use `curl.exe` (not `curl`) for `http://192.168.8.233:8089/...`.
- Gemma 4 E4B QAT API `http://192.168.8.233:8089/v1` (systemd `gemma4-llama.service`,
  enabled); SSH 22 open, no firewall. Port 8080 unused (Qwen4 removed).
- 256 GB stick unmounted; remount:
  `ssh jetson 'echo jetson | sudo -S mount -t exfat -o uid=1000,gid=1000,umask=022 /dev/sda1 /mnt/usb256'`.

## Qwen3.5-2B VLM A/B (Dec 26 2026)

- Qwen3.5 uses Gated DeltaNet (llama.cpp `qwen35` arch; upstream fresh builds need >= b12343). The Jetson build `/opt/jetson-gemma4-assistant/bin-turboquant/llama-server` `b2-60fb491` (sm_87 turboquant fork) already runs `qwen35` (verified with Qwen3.5-9B text and the 2B model) — no rebuild was needed.
- Downloaded `Xylolabs/Qwen3.5-2B-GGUF`: `~/models/Qwen3.5-2B-GGUF/Qwen3.5-2B-Q4_K_M.gguf` (1,339,752,288 B) + `mmproj-Qwen3.5-2B-Q8_0.gguf` (364,664,288 B). Old Qwen3-VL-2B files untouched.
- New unit `deploy/qwen35-2b.service`: `llama-server -m .../Qwen3.5-2B-Q4_K_M.gguf --mmproj .../mmproj-Qwen3.5-2B-Q8_0.gguf --host 0.0.0.0 --port 8090 -ngl 999 -c 4096 -np 1 --jinja --image-min-tokens 512 --reasoning off --chat-template-kwargs '{"enable_thinking":false}' --cache-ram 0 --no-cache-prompt --no-cache-idle-slots`. `--reasoning off` is required on this build (`enable_thinking:false` alone is deprecated and logged `chat template, thinking = 1`; with `--reasoning off` it logs `thinking = 0`, content non-empty, zero reasoning_content). `app/llm.py` logs `[llm] thinking leaked: reasoning_content=... chars, content empty` if a template still leaks.
- `scripts/switch_vlm.sh` now supports `qwen35` (Qwen3.5-2B, VLM_DIRECT_RU=1, VLM_REPEAT_PENALTY=1.0), `qwen` (Qwen3-VL-2B, repeat_penalty 1.05) and `cosmos` (repeat_penalty 1.05); launcher default `VLM_REPEAT_PENALTY=1.0` (switch drop-in restores 1.05 for qwen/qwen3vl/cosmos).
- A/B (8 frames: saved old `~/frame.jpg` red-flag/shirt/AC/shelf scene + 7 fresh live 640x360 frames; original 16-frame files absent; 2 Russian prompts = 16 requests/model; temp 0, max_tokens 96, image-min-tokens 512, persona + few-shot):
  - Qwen3-VL-2B: TTFT 1.43 s median, total 3.14 s, prompt 911 tok, completion 51 tok, decode 32.3 tok/s, min MemAvailable 3524 MB, max RSS 3300 MB, 0 first-person slips, richer scene descriptions (flag/star, shelf/tools/scissors).
  - Qwen3.5-2B: TTFT 1.63 s, total 2.49 s, prompt 855 tok, completion 27 tok, decode 31.3 tok/s (not the public 48.9), min MemAvailable 3660 MB, max RSS 3278 MB, terser answers, missed shelf/tools, dark frames drifted to generic стол/телефон; name probe 1/3 Александр + 1 first-person slip, probes total 5 first-person slips vs 0 for Qwen3-VL.
- Verdict: not adopted as default; `qwen3vl-2b.service` remains active, `qwen35-2b.service` installed/disabled; `bash scripts/switch_vlm.sh qwen35` / `qwen` round-trip verified live. Raw results: `~/ab_qwen3vl.json`, `~/ab_qwen35.json`, `~/ab_run.log`, `/tmp/bench_vlm_ab.py`.

## Web UI control plane, camera presets, runtime mic gain, Denis voice (Dec 26 2026)

- Runtime settings: `~/golova/runtime_settings.json` (atomic write, precedence runtime file → env → defaults; `app/runtime_settings.py`, gitignored, created on startup; `GOLOVA_RUNTIME_SETTINGS` path override for tests). Keys: camera_preset, vlm_profile (qwen/qwen35/cosmos), tts_voice, mic_gain.
- Helper: `deploy/golova-control` → `/usr/local/bin/golova-control` (root:root 755); sudoers `deploy/golova-control.sudoers` → `/etc/sudoers.d/golova-control` (root:root 440, `visudo -cf` OK). Allow-list: `restart-bot`, `restart-vlm <qwen|qwen35|cosmos>`, `reboot`; detached via `systemd-run`; log `/var/log/golova-control.log`; unknown verbs/extra args rejected (rc 2). `restart-vlm` runs `scripts/switch_vlm.sh` then health-checks and rolls back once on failure. `GOLOVA_CONTROL_DRY_RUN=1` disables helper execution for tests.
- New HTTP API in `app/web.py`: `/api/control/state`, `/api/camera/presets`, `/api/camera/apply`, `/api/vlm/profiles`, `/api/vlm/switch` (202), `/api/control/restart-bot` (202), `/api/control/reboot` (202, body confirm `REBOOT`), `/api/audio/settings`, `/api/audio/mic-gain`, `/api/tts/voices`, `/api/tts/voice`. Codes 400/403 (token)/409 (busy)/501 (helper missing)/500. Optional `GOLOVA_CONTROL_TOKEN` → `X-Control-Token` required on POST /api/. LAN-only, never expose 8092 publicly.
- Camera presets in `app/camera.py`: `1080p30_16x9_640x360` (mode 2), `1232p30_4x3_640x480` (mode 3, recommended default), `720p30_16x9_640x360` (mode 4), `2464p21_4x3_640x480` (mode 0); output width always 640. `Camera.reconfigure()` hot-switches with 5 s first-frame timeout and restores old mode on failure; capture generation guards stale threads; `frame_broadcast` no longer exits when `health_check()` is transiently false during reconfigure (fixed after live test showed frozen WS frames). Launcher camera defaults now `CAMERA_SENSOR_MODE=3`, 1640×1232@30 → 640×480.
- Mic gain: runtime 5.0–30.0 step 0.5 (applied to STT utterance buffer only); VAD uses fixed `MIC_VAD_GAIN` 30× normalization so slider changes cannot retune Silero/energy thresholds; `MicRecorder` queues raw chunks; `vad_loop` builds `speech_stt` with current runtime gain. UI slider next to speaker volume, 300 ms debounce, revert on error, warning >25.
- Piper voices: `scripts/download_models.py` fetches dmitri + denis (`rhasspy/piper-voices/resolve/main/ru/ru_RU/denis/medium/ru_RU-denis-medium.onnx` + .json, 63.2 MB); `voices/ru_RU-denis-medium.onnx.json` committed; `PiperTTS.set_voice()` restarts worker with warmup and rolls back to old voice on failure (no service restart).
- UI: right column Controls panel (Camera/VLM/TTS dropdowns + Apply/status, Restart bot/Jetson buttons), confirmation modals (REBOOT typed for reboot), restart overlay polling (waits until server observed down then 200; 90 s/180 s timeout; reconnect button for reboot), busy/409 messages, optional token prompt/localStorage, disabled controls while in flight.
- Tests: `scripts/test_control.py` 19/19; `test_memory.py` 36/36, `test_streaming.py` 5/5, `test_presence.py` 28/28, `test_audio_features.py` 6/6, recognition/stt_config/camera/smoke pass.
- Live acceptance Dec 26 2026: live WS frame 640×480 (~42 KB) at recommended 4:3 preset; camera apply 720p → 640×360 then back to 1232p → 640×480 with no service restart; mic gain 10/30/restore; TTS voice denis ↔ dmitri live; API VLM switch qwen → qwen35 (log model=Qwen3.5-2B-Q4_K_M.gguf, VLM_REPEAT_PENALTY=1.0) → qwen (Qwen3VL-2B, 1.05); restart-bot API 202 and chat back 200; helper bad verb rejected rc 2. Reboot endpoint validated by tests but not actually rebooted live.

## Update (Dec 26 2026): daylight 4:3 A/B -> Qwen3.5-2B default; compact UI

- Fresh A/B on 8 live daylight frames at the recommended @@BT@@1232p30_4x3_640x480@@BT@@ preset (640×480) × 2 Russian prompts = 16 requests/model, same persona+few-shot, image-min-tokens 512, temp 0, max_tokens 96: Qwen3-VL-2B TTFT 1.46s/total 3.46s/65 tok/32.2 tok/s/min-avail 3379MB; Qwen3.5-2B TTFT 1.66s/total 3.10s/45 tok/31.0 tok/s/min-avail 3782MB; frame answers first-person slips 0 both; name probe 1/3 Александр (2/3 Иван) both, probe slips Qwen3-VL 2 vs Qwen3.5 0; Qwen3.5 gives exact horse/mood examples and a clarifying question for unclear speech. Qwen3-VL more detailed but calls the man «женщину» on several frames. Switched live default to Qwen3.5-2B via @@BT@@switch_vlm.sh qwen35@@BT@@ (active @@BT@@qwen35-2b@@BT@@, @@BT@@VLM_REPEAT_PENALTY=1.0@@BT@@); rollback @@BT@@switch_vlm.sh qwen@@BT@@. Raw @@BT@@~/ab4_qwen3vl.json@@BT@@ / @@BT@@~/ab4_qwen35.json@@BT@@ / @@BT@@~/ab4_run.log@@BT@@, frames @@BT@@~/models/ab_frames_4x3/@@BT@@.
- Face detection at 640×480 live: @@BT@@[presence] face too small for match/enroll: width=0.10 (<0.15); greeting only@@BT@@ — greeting fires, wide-FOV distance keeps the face below the match gate; no thresholds changed and no duplicate person rows created.
- UI compact layout: System block removed; STT/Status/VLM/TTS/VAD moved into left System Resources panel as a compact grid; Controls panel rows single-line 26px with inline status (no duplicate prefill statuses); Conversation regains ~570px at 1920×965 (was pushed below the fold).

## Update (Dec 26 2026): name leak fixed, 384 image tokens, 4:3 face gate

- Name leak: removed «Иван» from HOST_FEW_SHOT_RU (now «Голова помнит: ты уже приходил. Голова осуждает, что так долго не было.») and added @@BT@@Имя собеседника — в строке «Собеседник». Не выдумывай другое.@@BT@@ to HOST_PERSONA_RU; PERSONA_MAX_TOKENS 100→120, MAX_PROMPT_TOKENS 420→440; measured worst-case recall 414/440, fresh/returning 115. Direct probe «Как меня зовут?» ×3 (speaker Александр) → 3/3 Александр, 0 Иван.
- Qwen3.5-2B image tokens: 512 vs 384 A/B on the same daylight 4:3 frames: TTFT 1.66→1.33 s, total 3.10→2.54 s, prompt 868→734, completion 45→37, decode 31.0→31.0, min avail 3782→3801 MB, max RSS 3273→3274 MB; scene accuracy stayed good → deploy/qwen35-2b.service now uses @@BT@@--image-min-tokens 384@@BT@@.
- Face gate at 640×480 4:3: live face ratio 0.095–0.101; consecutive live frames self-cosine 0.83–0.90 (well above 0.42); MATCH_MIN_FACE_WIDTH_RATIO lowered 0.15→0.09 (MIN_FACE_WIDTH_RATIO 0.08 unchanged); after service restart live presence matched existing person #24 met=3, no new row. Existing old rows #20–#25 may not match the current angle; merge if desired.
- Tests: test_memory 36/36, test_presence 29/29 (new face-width 0.09 enroll test), test_control 19/19.

## Camera color fix (Dec 26 2026)

- Installed Seeed/NVIDIA camera_overrides.isp at /var/nvidia/nvcam/settings/camera_overrides.isp (root:root 664, 89584 bytes; downloaded https://files.seeedstudio.com/Driver/Camera_overrides.tar.gz); no prior override existed. Restarted nvargus-daemon + golova-audio.
- Live frame stats before → after: mean BGR 109.7/105.6/124.8 → 98.7/102.2/104.3; R-G left/center/right 19.1/9.2/29.0 → -6.5/7.3/5.2; user confirmed colors fine. Reinstall/revert via scripts/install_camera_overrides.sh [--restart] (backs up existing .bak). Residual window-side gradient may be NoIR IR flare; TV-remote test suggested if it persists.
- Face gate: accepted greet >=0.08 / enroll >=0.09 at 4:3 normal distance (0.095-0.101); wide gap rejected because live self-cosine 0.83-0.90 and live match #24 met=3. Stale unnamed face rows #20-#25 can be cleared with --clear-face/--purge --unnamed --yes (not auto).

## I2S crackle fix (Dec 26 2026)

- Symptom: periodic crackles in TTS playback independent of output volume. Root cause: PipeWire/ALSA period mismatch on APE I2S2 (ADMAIF1) — ALSA opened the sink at period-size=512 while echo-cancel ran clock.force-quantum=480; pipewire logged 'spa.alsa: front:1p: follower avail:194 delay:194 target:480 thr:480, resync' about every 2 s. Quantum sweep (resyncs in 5 s): 480=2, 240=2, 0=2, 512=0, 1024=0, 960=0.
- Fix: WirePlumber drop-in deploy/wireplumber/51-golova-i2s.lua -> ~/.config/wireplumber/main.lua.d/51-golova-i2s.lua sets api.alsa.period-size=480, api.alsa.period-num=8 for alsa_output/alsa_input.platform-sound.analog-stereo. scripts/setup_i2s_audio.sh installs it and restarts WirePlumber at service start when changed; golova-audio restarted via fresh echo-cancel module. Verified: period-size=480, resync count 0 in 15 s, user confirmed live playback clean.
- Startup sink volume default raised 50% -> 90% (I2S_SINK_VOLUME=90 in scripts/start_minimal_audio.sh, UI slider initial value 90); user confirmed high-volume playback clean after the period-size fix.
- Do not switch AEC_QUANTUM to 512 to match default ALSA period: 512 distorts echo-cancel playback (2nd harmonic -9 dB, 133 phase jumps vs clean at 480).

## Ruslan voice + shutdown button (Dec 26 2026)

- Installed Piper ru_RU-ruslan-medium (voices/ru_RU-ruslan-medium.onnx 63,221,984 bytes + .onnx.json from https://huggingface.co/rhasspy/piper-voices/resolve/main/ru/ru_RU/ruslan/medium/); added VOICE_LABELS entry "Ruslan (medium, male)", download_models.py entry, committed .onnx.json; selectable in Controls TTS voice dropdown; default remains ru_RU-dmitri-medium.
- Added Shutdown Jetson button next to Restart bot / Restart Jetson: helper verb shutdown (systemd-run --on-active=1 systemctl poweroff), sudoers allow-list entry, ControlPlane.shutdown requiring confirm "SHUTDOWN", POST /api/control/shutdown (202), UI modal requires typing SHUTDOWN and shows a static shutting-down overlay. Unit-tested; not fired live (same as reboot).

## UI cleanup + live status + resource telemetry (Dec 26 2026)

- Combined the audio block and Controls into one two-column Controls panel (audio left: Speaker/Volume/Mic gain; settings right: Camera/VLM/TTS/action buttons); header holds live status pill + Mute mic. Removed Status/Listening row under Platform and "Voice: ..." text next to TTS selector. Compact rows/selects; stacks to 1 col <=900px.
- Live status: added server status watcher pushing WS {"type":"status","stage":...} (listening/recording/transcribing/thinking/speaking; ptt_state false -> muted) computed from PipelineStateMachine + mic.speech_active; /stats includes stage; UI updates pipelineStage from status WS and /stats. Previously no status WS was sent, so pill stayed green "Listening...".
- Speaker label bug: volume/select setters bypassed _speaker_state_for_ui label enrichment; wrapped with _apply_ui_speaker_labels; live WS set_speaker_volume kept label I2S2 DAC.
- Telemetry: /stats adds cpu_temp_c (cpu-thermal 54.2C), power_w (INA3221 VDD_IN = in1 mV * curr1 mA / 1e6 = ~6.62 W), power_mode MAXN_SUPER (id 2), power_modes [15W, 25W, MAXN_SUPER] (no 7W on this Orin Nano config), power_limit_w 25.0; UI adds CPU temp bar and Power W bar with mode sublabel/tooltip.
- Tests: test_control 20/20; /stats live verified.

## Controls status columns removed (Dec 26 2026)

- Removed the ctrl-status divs from Camera, VLM and TTS rows (camera/VLM success text no longer printed); rows are now 3 columns (label, select 1fr, Apply) and action buttons flex to fill the column; transient errors show in the Controls header hint for 5 s. Kept the top live Status pill.

## Prompt packs (Dec 26 2026)

- Added prompts/golova.json (exact current persona 440 chars/110 tok, 8 few-shot messages, summary/speaker/memory templates, recall keywords, name/fact regexes) and prompts/golova_plain.json (plain Russian assistant for A/B) + prompts/README.md schema.
- app/prompts.py: PromptPack loader with exact-key schema_v1 validation, template placeholder checks, regex compile+cache per pack, mtime-keyed get_prompt_pack()/reload_prompt_pack(), list_prompt_packs(); precedence runtime_settings:prompt_pack -> GOLOVA_PROMPT_PACK -> prompts/golova.json -> built-in minimal pack on missing/invalid (warning logged, service stays up). Persona > 480 chars warns but loads.
- app/memory.py binds HOST_PERSONA_RU/HOST_FEW_SHOT_RU/SUMMARY_SYSTEM_PROMPT from pack at import (existing imports/tests unchanged); build_prompt/format_events_for_summary/build_summary_prompt/_detect_recall_mode/_fmt_* use active pack. app/presence.py loads name/fact regex lists + VLM fallback prompts from pack (compiled cached). Schema-less greeting/follow-up/description strings remain code.
- Byte-identical migration verified against /tmp/prompt_before.json: equal_json True sha 03517e44ee215009 (persona, few-shot, summary prompts, event format, recall flags, fresh/returning/recall prompts, speaker fallback, extraction prompts). get_prompt_pack: golova 440 8 (378/94 in old acceptance note predates name rule).
- Control plane: GET /api/persona/packs, POST /api/persona/switch {"pack": ...}; validates allow-listed pack, 409 busy, 400 unknown/path-like, writes runtime_settings.json:prompt_pack=prompts/<pack>.json, spawns detached golova-control restart-bot (voice service only, not VLM), 202. runtime_settings gains prompt_pack key. UI Controls adds Persona dropdown + Apply with confirm modal/restart overlay.
- Live verified: log [prompts] loaded pack=golova ...; switched golova -> golova_plain (202, active golova_plain, runtime prompt_pack prompts/golova_plain.json) and back to golova (active golova, runtime prompt_pack prompts/golova.json); chat/vlm 200. Tests: test_prompts 15/15, test_control 21/21, test_memory 36/36, test_presence 29/29.

## Prompt pack hardening checks (Dec 26 2026)

- Regex validation fails safe: broken patterns_ru / trigger_patterns_en in a pack are rejected in _validate_and_build at load time -> [prompts] invalid pack warning + built-in minimal fallback; new test_pack_invalid_regex_falls_back covers both; no crash on first extraction call.
- English HOST_PERSONA externalized: prompts/golova_en.json (language en, persona 320 chars/80 tokens, schema_v1) is loaded by app/presence.py at import to bind HOST_PERSONA; no literal English persona remains in app/presence.py. Present in /api/persona/packs as golova_en. English mode path (ASSISTANT_LANG=en / VLM_DIRECT_RU=0 sandwich) still uses HOST_PERSONA; all existing English tests pass.
- PERSONA_MAX_TOKENS raised 120 -> 140 (hard clamp 560 chars) in app/memory.py and app/prompts.py; MAX_PROMPT_TOKENS stays 440; worst-case recall measured 434 (unknown=402, known_unnamed=409, known_facts=434, named_facts=416), fresh/returning 115, recall 228 -> still <=440. Loader soft-warning threshold PERSONA_WARN_TOKENS=130 tokens (520 chars): 130 tokens no warning, 131+ warns but loads, >140 warns + downstream clamp; covered in test_pack_persona_over_budget_warns.
- Post-restart live check: log [prompts] loaded pack=golova ... persona_tokens=110 few_shot=4 pairs + golova_en; byte-identical prompt snapshot equal_json True sha 03517e44ee215009; API packs golova/golova_en/golova_plain. Tests: test_prompts 16/16, test_control 21/21, test_memory 36/36, test_presence 29/29.

## Status LED ring driver (Dec 26 2026)

- Hardware check: /dev/spidev0.0 exists; spidev installed via apt python3-spidev; enochroot in gpio group; camera + I2S2 overlays intact in extlinux.conf. User wiring: DIN pin 19 direct 3.3 V (no level shifter); VDD 5V pin2/4, GND pin6.
- app/leds.py: Ws2812Spi at 2.4 MHz (0->100, 1->110, 3 SPI bits/WS bit, GRB, gamma+brightness, 9 bytes/pixel + 20-byte reset, one writebytes2 per frame), render(state,t,level,count) for OFF/IDLE/CAMERA_READ/HEARING/TRANSCRIBING/THINKING/SPEAKING/ERROR, StatusLed daemon @50 fps with atomic setters, level smoothing, camera/error overlays, safe fallback LedsUnavailable.
- scripts/led_test.py standalone patterns rainbow/chase + --state; scripts/test_leds.py 12 offline tests; launcher exports ENABLE_STATUS_LEDS/LED_* env defaults.

## Status LED ring pipeline wiring (Dec 26 2026)

- run_web_vision_chat_audio.py: StatusLed init from ENABLE_STATUS_LEDS/LED_* env (default on), start + IDLE, [leds] status ring ready; LedsUnavailable -> [leds] disabled + leds=None; state_machine on_change maps PipelineState -> LED states (barge-in -> HEARING); vad_loop(leds=...) sends audio level while HEARING scaled by LED_LEVEL_SCALE=40; process_utterance pulses camera on VLM frame grab and flashes error on STT error/empty + VLM done error; PresenceLoop pulse on greeting/follow-up + THINKING->SPEAKING->IDLE while FSM IDLE; shutdown OFF + stop.
- Hardware: /dev/spidev0.0 open at 2.4MHz verified; scripts/led_test.py rainbow and IDLE ran rc 0; spidev installed; direct 3.3V DIN (no level shifter) per user. Tests: test_leds 13/13; other suites to re-run after restart.

## WS2812B dark ring root cause + SPI1 pinmux fix (Dec 26 2026)

- Diagnosis: spidev0.0 -> 3210000.spi correct, but active overlay list only tegra234-hdr40-i2s2-4pin.dtbo (I2S2 pins 12/35/38/40) + imx219 camera; exp-header-pinmux had no pins 19/21/23/24/26. devmem registers 0x0243d040/0x0243d018/0x0243d028/0x0243d008 = 0x55/0x55/0x1055/0x59 (not spi1). Jetson-IO tool failed with "Multiple DTBs found" due two compatible DTBs in /boot/dtb.
- Fix: added NVIDIA SPI1 pinmux hdr40-pin19/21/23/24/26 (spi1_mosi_pz5/spi1_miso_pz4/spi1_sck_pz3/spi1_cs0_pz6/spi1_cs1_pz7, function spi1, tristate 0, enable-input 1) to scripts/i2s2_4pin.dts; recompiled dtbo 2272 bytes md5 63accaf6063af63c3b17a1f4e792b0dc; backed up old dtbo as /boot/tegra234-hdr40-i2s2-4pin.dtbo.bak-20261226; installed /boot/tegra234-hdr40-i2s2-4pin.dtbo; extlinux.conf unchanged (backup extlinux.conf.bak-20261226 also made); rebooted with user approval.
- After reboot: devmem 0x444/0x444/0x1444/0x448; exp-header-pinmux pin19/21/23/24/26 function=spi1; spidev0.0 still 3210000.spi; camera/I2S2 overlays intact; golova-audio active, qwen35 active, [leds] status ring ready, /dev/spidev0.0 fd open. User confirmed LED ring now working; direct 3.3V DIN no level shifter.

## LED animation tweaks + reproducible overlay build (Dec 26 2026)

- IDLE animation changed from synchronized blue breathing to warm yellowish-white amber (255,200,120) with independent per-pixel breathing frequency omega = 1.3 + 0.37*i rad/s (period ~4.8 s..1.6 s for 8 LEDs), 15..100%, gamma/brightness unchanged.
- CAMERA_READ changed from cyan fade to 100% white strobe 10 Hz (50 ms on / 50 ms off) for the 0.25 s camera-access pulse (VLM frame grabs + presence greeting/follow-up). test_leds now 15/15 (added warm independent IDLE + white strobe tests).
- Added scripts/setup_hdr40_overlay.sh: compiles scripts/i2s2_4pin.dts with dtc -@, verifies SPI1 (spi1_mosi_pz5) + I2S2 (soc_gpio43_pi1), backs up/installs /boot/tegra234-hdr40-i2s2-4pin.dtbo root:root 0644, idempotently ensures default extlinux entry OVERLAYS includes it (preserves camera overlay; only edits extlinux if entry missing). Run with sudo after reflash/new Jetson; reinstall/rebuild documented in README/Web docs.
- Documented Jetson-IO "Multiple DTBs found" workaround in Web docs troubleshooting table + rebuild notes: use custom overlay source + dtc + install dtbo, leave extlinux as-is.

## Boot silence + prerecorded boot WAV + boot/shutdown LED animations (Dec 26 2026)

- Boot clicks/crackles: launcher now mutes the physical platform-sound sink at the very start, presets PipeWire clock.force-quantum=480 before setup_i2s_audio.sh / echo-cancel module load, performs routing/volume/AEC setup while muted, then unmutes raw + echo-cancel sinks and plays a prerecorded boot WAV synchronously before exec python3 (VAD/Piper TTS not loaded yet). MAX98357A gain is fixed by hardware (current board: 100 kΩ GAIN->Vin = 3 dB; floating silkscreen default 9 dB), not software; BOOT_SOUND_VOLUME default 32768/65536 (50%) keeps the jingle gentle. New env ENABLE_BOOT_SOUND=1, BOOT_SOUND_FILE=$PWD/assets/boot_golova.wav, BOOT_SOUND_VOLUME=32768. Boot sound: assets/boot_golova.wav ("Голова включается.", Piper ru_RU-dmitri-medium, 1.32 s, 58,412 bytes) generated by scripts/generate_boot_wav.py; .gitignore exception !assets/boot_golova.wav.
- LED boot animation: BOOT state (added to LED_STATES) fills the 8-pixel ring green one LED per second (1 lit at t=0, all lit at 7 s, auto-transitions to IDLE after 8 s). StatusLed is now initialized near the start of main() (before STT/TTS load) so the fill runs during init; leds.ready() later switches BOOT -> IDLE at the service-ready point, with the 8 s auto-IDLE timer as fail-safe.
- LED shutdown animation: SIGTERM/SIGINT handler raises SystemExit out of the main loop (even during process_utterance); finally calls leds.show_shutdown_and_stop() -> 2 s warm-amber fade (SHUTDOWN state) -> OFF + SPI close, so the ring no longer stays randomly lit on poweroff. log [shutdown] signal ... received.
- Tests: test_leds.py 17/17 (added BOOT fill/auto-IDLE and SHUTDOWN fade tests).

## MAX98357A SD mute via GPIO16 + boot WAV moved to Python (Dec 26 2026)

- Verified header pin 16 mapping: PY.04 = gpiochip0 line 126 (Jetson.GPIO JETSON_ORIN_NANO pin table: board pin 16 -> line 126; stock hdr40-pin16 overlay = spi3_cs1_py4; gpioinfo line 126 PY.04; NOT PA.06/line 6). Installed python3-libgpiod 1.6.3 (gpiod v1 API; AmpMute also supports v2 API).
- Pinmux: pad defaults tristate/input/open-drain (0x55), so libgpiod output hi alone could not drive SD. Added hdr40-pin16 node (spi3_cs1_py4, pull=1, tristate=0, enable-input=0, no nvidia,function) to scripts/i2s2_4pin.dts. First reboot still read ~1.6 V on SD (open-drain signature: high-Z + pull-down); root cause was the pad default open-drain=1, so added nvidia,open-drain=<0> for push-pull. Final overlay recompiled/installed as /boot/tegra234-hdr40-i2s2-4pin.dtbo 2402 bytes md5 f68a1b43330b0e18564373f7b33cbbeb (backup .bak.20261226-223724; extlinux unchanged); setup_hdr40_overlay.sh verifies spi3_cs1_py4 + open-drain=0. After user-approved reboot padctl 0x243D020=0x04 (pull=1, tristate=0, enable-input=0, open-drain=0); mux function reads spi3, but the kernel clears the sfsel/GPIO-mode bit 10 when GPIO line 126 is requested (0x04 while requested, 0x404 when released), so the GPIO block drives the pad push-pull. Earlier 0 V readings were also a wiring mix-up: header pin 16 was connected to MAX98357A GAIN instead of SD; reworked pin 16 -> SD. With service holding line 126 out hi, SD is ~3.3 V and the amp is enabled.
- app/amp_mute.py: AmpMute (libgpiod) drives SD LOW on construction/mute, HIGH on unmute, active_high configurable, idempotent, close releases; failure raises AmpMuteUnavailable logged once. Launcher exports ENABLE_AMP_MUTE=1, AMP_SD_GPIOCHIP=gpiochip0, AMP_SD_LINE=126, AMP_SD_ACTIVE_HIGH=1, AMP_UNMUTE_SETTLE_MS=200; still mutes/unmutes PA sinks only, no shell boot WAV.
- run_web_vision_chat_audio.py: main() mutes amp first ([amp] SD GPIO low — amplifier muted), initializes LED BOOT; complete_startup_audio() at ready point unmutes ([amp] SD GPIO high — amplifier enabled), sleeps 200ms, plays assets/boot_golova.wav via paplay to TTS_SINK (play_boot_wav; [boot] played ...), calls leds.ready() (BOOT -> IDLE; 8s fallback kept), logs [boot] ready. finally calls mute_amp() first, stops filler/TTS/presence, 2s LED shutdown fade + OFF/SPI close, then amp_mute.close(). ENABLE_AMP_MUTE=0 leaves amp muted via pulldown (expected).
- Live verification: [audio] boot mute -> [aec] quantum preset -> [amp] SD GPIO low -> [leds] status ring ready (boot fill) -> camera opened -> [amp] SD GPIO high -> [boot] played ... -> [boot] ready; debugfs gpio-638 (PY.04 | golova_amp) out hi; padctl 0x243D020=0x04; chat/vlm 200. Stop log: [shutdown] signal 15 -> [amp] SD GPIO low — amplifier muted, line released. User confirmed audible boot WAV/TTS after rewiring pin 16 to SD; mic RMS during paplay shows a bump (~0.0001 vs 5.5e-5 floor). Tests: test_amp_mute 8/8, test_leds 18/18.

## Second INMP441 stereo mic array (Dec 28 2026)

- Goal: second INMP441 on shared I2S2 bus (BCLK pin 12, WS pin 35, SD pin 38 shared; mic 2 VDD pin 1 3.3 V, GND pin 6, L/R->3.3 V pin 1 = right slot/ch1; mic 1 stays L/R->GND = left/ch0). Keep single 10 kOhm pull-down on SD (Orin pin 38 TXB0108 wants >=50 kOhm external); use genuine tri-state INMP441 (MS3625 clones garble shared SD).
- New app/mic_array.py: stereo_to_mono(raw, mode="avg", delay_samples=0, selector_state=None) for avg ((L+R)>>1), left, right, loud (ChannelSelector: EMA alpha=0.1 per-channel RMS, 3 dB hysteresis, choice state), delay_sum (stateful right-channel DelaySumState ring buffer, 0 == avg); no MIC_GAIN/MIC_VAD_GAIN inside.
- app/pipeline.py MicRecorder: MIC_CHANNELS default 2 -> chunk_bytes = chunk_samples*capture_channels*2 (512*4=2048B stereo; mono chunk out 1024B), parecord --channels=2, _reader converts stereo->mono before queue/watchdog/VAD; MIC_CHANNELS=1 legacy -> chunk_bytes=1024, --channels=1, no conversion. Downmix state persistent per MicRecorder (ChannelSelector / DelaySumState). ALSA fallback (MIC_BACKEND=alsa, AEC off): still reads 48k S32_LE stereo at chunk_samples*24 bytes, applies stereo_to_mono for MIC_CHANNELS=2 (delay_samples*3 at 48k) before FIR/decimation; MIC_CHANNELS=1 keeps legacy float (L+R)/2 mean. PulseAudioAEC.start reads AEC_CHANNELS default 2 and passes channels=N, logs [aec] module-echo-cancel channels=N.
- scripts/start_minimal_audio.sh: exports MIC_CHANNELS=2, MIC_DOWNMIX=avg, MIC_DELAY_SAMPLES=0, AEC_CHANNELS=2; module-echo-cancel uses channels=${AEC_CHANNELS}; fallback native PipeWire config audio.channels=${AEC_CHANNELS}; logs [aec] module-echo-cancel channels=... and [audio-env] includes new vars. Launcher env MIC_GAIN left at 30.0 (live runtime mic_gain 25.0) because mic 2 right channel is not active yet; see gain note.
- run_web_vision_chat_audio.py [audio] startup line now logs MIC_CHANNELS/MIC_DOWNMIX/MIC_DELAY_SAMPLES/AEC_CHANNELS.
- Tests: new scripts/test_mic_array.py 13/13 (avg left/right/equal/clips, left/right passthrough, loud + hysteresis, delay_sum zero/delay/state carry, MicRecorder stereo chunk_bytes/--channels=2/audio_q mono, legacy mono chunk_bytes/--channels=1/no conversion, PulseAudioAEC channels=2/1 env, ALSA downmix helper). Full existing suite passes on Jetson (amp 8/8, leds 18/18, control, prompts, memory, presence, streaming, audio_features, camera, recognition, stt_config).
- Live deploy/test: service restarted with defaults; pactl shows module-echo-cancel channels=2, i2s_aec_source float32le 2ch 48000Hz, echo-cancel-sink 2ch; mic chunk rate 32/s, drops/orphans 0; chat=200, vlm=200; free -m available ~2.3 GiB. Raw stereo parecord (raw + AEC source) currently shows ch0 rms ~0.00022-0.00029, ch1 exactly 0.0 (zero_frac=1.000) -> second mic not driving right slot yet (wiring/power/L-R strapping check pending). With ch1=0, avg gives L/2 = old single-mic --channels=1 downmix amplitude, so MIC_GAIN was deliberately not halved yet; legacy rollback (MIC_CHANNELS=1 AEC_CHANNELS=1: i2s_aec_source 1ch, 62 chunks/s steady) and AEC-off stereo raw (AEC_ENABLED=0 MIC_BACKEND=pipewire MIC_CHANNELS=2: no echo-cancel module, raw 2ch source, 32 chunks/s) were live-verified; stereo channel separation (cover mic1/ch0, mic2/ch1), live voice/barge-in, and gain/VAD recalibration (expect 2x raw with two active mics; target ~half MIC_GAIN ~12.5 live / ~15 default, check peaks <0.95) remain after mic 2 is wired.

## Qwen3.5-4B Q4_K_M live default (Dec 29 2026)

- Requested switch to Qwen3.5-4B Q4_K_M from unsloth/Qwen3.5-4B-GGUF initially with -t 6 -ngl 4, then -ngl 99, then -t 4 -fa on -ctk q8_0 -ctv q8_0. Downloaded ~/models/Qwen3.5-4B-GGUF/Qwen3.5-4B-Q4_K_M.gguf (2,740,937,888 B, sha256 starts 00fe7986ff5f6b463e62) and mmproj-F16.gguf (672,423,616 B) into ~/models/Qwen3.5-4B-GGUF/.
- Added deploy/qwen35-4b.service: llama-server -m .../Qwen3.5-4B-Q4_K_M.gguf --mmproj .../mmproj-Qwen3.5-4B-Q8_0.gguf --host 0.0.0.0 --port 8090 -t 4 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -c 4096 -np 1 --jinja --image-min-tokens 384 --reasoning off --chat-template-kwargs '{"enable_thinking":false}' --cache-ram 0 --no-cache-prompt --no-cache-idle-slots. Final mmproj is Q8_0 (366,894,560 B from ggml-org/Qwen3.5-4B-GGUF; equivalent in prithivMLmods/Qwen3.5-4B-MTP-GGUF), replacing F16 (672,423,616 B) and freeing ~310 MB. Log: n_threads = 4, mmproj worst-case 598 MiB (was 889 MiB), chat template thinking = 0, content non-empty, empty reasoning_content. llama.cpp warns Qwen-VL grounding wants --image-min-tokens 1024; kept 384.
- Added VLM profile qwen35-4b in app/control.py, app/runtime_settings.py (aliases qwen35-4b/qwen3.5-4b/qwen3.5-4b-q4, VLM_PROFILE_IDS qwen/qwen35/qwen35-4b/cosmos), deploy/golova-control (allowed restart-vlm profile + prev detection) and scripts/switch_vlm.sh; kept qwen35 (2B), qwen (Qwen3-VL-2B), cosmos as rollback targets. Updated scripts/test_control.py expected profile IDs; test_control passes on Jetson.
- Live switched: bash scripts/switch_vlm.sh qwen35-4b -> qwen35-4b active, qwen35-2b/qwen3vl-2b/cosmos-llama inactive/disabled, qwen35-4b enabled; VLM 200, chat 200; runtime_settings.json vlm_profile=qwen35-4b; log [vlm] mode=direct_ru model=Qwen3.5-4B-Q4_K_M.gguf; llama-server RSS ~3,910,804 KB, MemAvailable ~2460 MB.
- Initial -ngl 4 baseline: text 14.95 s (~3.9 tok/s), image 19.37 s (~3.7 tok/s) — CPU-bound; superseded by full GPU offload below. Rollback: bash scripts/switch_vlm.sh qwen35 (2B) or qwen / cosmos.

- Follow-up Dec 29 2026: -ngl 4 was CPU-bound (only 4 of 32 layers on GPU, ~3.8 tok/s). Switched deploy/qwen35-4b.service to -t 6 -ngl 99 (all 32 repeating layers + output layer 33 on GPU); Orin unified memory means CPU offload saves no RAM, only slows memory reads. Measured live decode 15.2-15.7 tok/s, 4:3 frame 3.3-3.4 s total (~4x faster); llama-server RSS ~4.23 GB, MemAvailable ~217–433 MB (tight, no swap). Only 8/32 layers have full softmax attention KV cache; 24 are GDN linear-attention fixed state (~4x less KV cache). Official 21.6 tok/s is MTP + NVFP4/Q4 optimized runtime; this GGUF has no MTP/nextn tensors (32 blocks, 426 tensors) and Orin SM87 lacks NVFP4, so llama.cpp cannot use draft-mtp; ~15-16 tok/s is the realistic llama.cpp ceiling for this file.
- Final optimization Dec 29 2026: swapped mmproj to Qwen3.5-4B-Q8_0 (free ~310 MB), added -fa on and -ctk q8_0 -ctv q8_0, lowered -t 6 -> -t 4 (leaves 2 cores free). Live: VLM/chat 200, no OOM; llama-server RSS ~3.99 GB, MemAvailable ~785 MB idle / ~575 MB after text+image tests (vs ~217-433 MB); decode 15.2-15.3 tok/s unchanged; image prefill 230.5 tok/s vs 222.7, frame total 3.31-3.40 s; text 43 tokens in 3.14 s. MTP not enabled: this GGUF has no MTP tensors; MTP GGUFs exist (prithivMLmods/Qwen3.5-4B-MTP-GGUF Q4_K_M 2.78 GB + mmproj-q8_0; --spec-type draft-mtp --spec-draft-n-max 6) but unsloth guide notes --mmproj is not yet supported with MTP; vision+MTP untested.

## LFM3-VL-2B Q4_K_M + mmproj Q8_0 (Dec 30 2026)

- Downloaded LiquidAI/LFM3-VL-2B-GGUF into ~/models/LFM3-VL-2B-GGUF/: LFM3-VL-2B-Q4_K_M.gguf (1,099,627,808 B, sha256 starts 56dac2e192ff0d9ab850) + mmproj-LFM3-VL-2B-Q8_0.gguf (203,031,872 B, sha256 starts c5c5b58d544a18da9191).
- Old /opt/jetson-gemma4-assistant/bin-turboquant llama-server (version 2/60fb491) cannot load LFM3: unknown model architecture 'lfm3' + Failed to load CLIP model from mmproj. Installed upstream prebuilt llama.cpp b13805 (commit 7bbd21307, llama-b13805-bin-ubuntu-cuda-13.5-arm64 + cudart bundle) into /opt/jetson-gemma4-assistant/bin-lfm3/; it loads/runs LFM3-VL-2B with CUDA sm87. Qwen units remain on bin-turboquant.
- New unit deploy/lfm3-vl-2b.service: bin-lfm3/llama-server -m .../LFM3-VL-2B-Q4_K_M.gguf --mmproj .../mmproj-LFM3-VL-2B-Q8_0.gguf --host 0.0.0.0 --port 8090 -t 4 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -c 4096 -np 1 --jinja --no-reasoning-preserve --reasoning off --chat-template-kwargs '{"enable_thinking":false}' --cache-ram 0 --no-cache-prompt --no-cache-idle-slots. Log: n_threads = 4, mmproj loaded, model loaded/listening; reasoning empty. (enable_thinking via chat-template-kwargs deprecation warning still prints; content direct.)
- Architecture: 24-layer LFM3 backbone = 13 gated short convolutions + 5 sliding-window attention + 6 global attention; only global layers build growing KV; model card: 128K ctx needs ~1.6 GB KV at 16-bit; Golova uses 8192 ctx + q8_0 KV. Measured llama-server RSS ~2.63 GB, MemAvailable ~2.17-2.37 GB.
- Profile lfm3 added to app/control.py, app/runtime_settings.py (aliases lfm3/lfm3-vl/lfm3-vl-2b/lfm3-vl-2b-q4; VLM_PROFILE_IDS add lfm3), deploy/golova-control (allowed restart-vlm + prev detection), scripts/switch_vlm.sh (repeat_penalty 1.1, direct Russian); test_control updated to expect profile ids qwen/qwen35/qwen35-4b/lfm3/cosmos and passes.
- Live switched with switch_vlm.sh lfm3: lfm3-vl-2b active/enabled, qwen35-4b disabled/inactive, VLM/chat 200, runtime_settings vlm_profile=lfm3, golova log [vlm] mode=direct_ru model=.../LFM3-VL-2B-Q4_K_M.gguf; drop-in VLM_DIRECT_RU=1 VLM_REPEAT_PENALTY=1.1.
- Measured: text 45 tokens in 1.20 s (~44 tok/s decode); image frame_00.jpg 640x480 (359 prompt tokens) 17 tokens in 1.05-1.20 s total, prompt eval ~554-780 tok/s, decode ~43-44 tok/s. Quality caveat: Russian image answer misidentified man as «женщина» (temp 0 and recommended temp 0.1/top_k50/top_p1/repeat_penalty1.1); text answer confused Jetson Orin Nano with Intel. Model card says not recommended for multi-turn/complex reasoning. Rollback: bash scripts/switch_vlm.sh qwen35-4b (or qwen35/qwen/cosmos).

## tinyasr Russian STT backend (Dec 30 2026)

- Built https://github.com/dkaraush/tinyasr (Rust INT4 Zipformer, Apache-2.0, C API v10) from source: rustup Rust 1.97.1; sparse clone ~/Developer/tinyasr; Cargo.toml crate-type added cdylib; cargo build --release --features c-api (~36 s); installed /opt/tinyasr/libtinyasr.so + include headers + LICENSE.
- Models from repo models/ into ~/models/tinyasr/: en-ru-uk.tzf (37 MB, en/ru/uk), silero_vad.onnx (2.2 MB), tinypar.tpar (791 KB). Boot WAV test transcribes «Голова включается.» in ~0.10 s.
- app/tinyasr.py ctypes wrapper (tinyasr_file_new/push/finish/next, para, threads); app/stt.py STT_BACKEND (auto -> tinyasr for ru*, faster-whisper otherwise; fallback on failure; translate rejected on tinyasr); get_info/labels report tinyasr en-ru-uk.tzf / cpu / int4; run_web config includes stt_backend. Launcher defaults STT_BACKEND=tinyasr + TINYASR_* envs for ru + VLM_DIRECT_RU=1; English/Cosmos default faster-whisper.
- Tests: scripts/test_tinyasr.py 3/3; scripts/test_stt_config.py pass.
- Live: [stt] tinyasr v10 loaded model=en-ru-uk.tzf langs=en,ru,uk beam=4 threads=4; warmup 0.0 s; no stt_cuda_worker process; MemAvailable ~2.77 GB; live mic transcripts: «Расскажи что-нибудь о черепахах.» 0.11 s, «Хорошо, ты очень качественно распознаёшь речь.» 0.15 s, «Три корабля лавировали, лавировали, да не вылавировали.» 0.15 s; user confirmed working fine and much better than Whisper. Rollback: STT_BACKEND=faster-whisper.

## Conversation history + tools — prompt pack schema v2 (Dec 30 2026)

- Prompt v2: prompts/golova.json rewritten neutral tool-oriented schema_version 2 (short English system_prompt listing get_time/get_date/get_system_stats/recall_memory; tools; few_shot []; memory_summary; name/facts extraction). Old v1 pack preserved as prompts/golova_character.json; golova_plain/golova_en stay v1 readable. app/prompts.py supports v1+v2 with strict validation; invalid v2 falls back to minimal v2. Default v2 system_prompt is 433 chars / 108 tokens.
- app/tools.py: TOOLS schemas + execute_tool whitelist dispatcher; get_time, get_date, get_system_stats (/proc/meminfo/thermal/uptime), recall_memory (SQLite facts/persons/events/day summaries); parse_lfm3_tool_call XML fallback; infer_forced_tool obvious-intent hints; run_tool_loop bounded (max 3 rounds, tool results role=tool verbatim, preamble discarded, repeated-call nudge, final answer without tools after cap).
- app/conversation.py: ConversationHistory (max_turns 6, max_tokens 1500 env; oldest-turn trim; only latest image retained; tool messages supported). run_web_vision_chat_audio: for v2 packs + LLM.generate_stream_messages uses stable system_prompt+tools prefix, history messages, current frame attached to normal user turns, follow-ups keep last image in history, obvious tool questions pre-execute allowed tool then model composes final answer; final content streams through StreamingRuPipeline/TTS/WS; history committed after completed turn. Legacy v1/fake LLM path preserved. app/llm.py adds generate_stream_messages + streaming tool_calls parsing + VLM_TOP_K/TOP_P/MIN_P env; legacy generate_stream kept for presence/summaries/tests.
- Memory: main v2 chat no longer injects summary/facts/person blobs each turn; recall_memory tool retrieves on demand; SummaryWorker/DB/log_event/name/fact extraction unchanged.
- LFM3 unit: -c 8192, prompt cache enabled (removed --cache-ram 0 --no-cache-prompt --no-cache-idle-slots), sampling via switch_vlm.sh drop-in VLM_TEMPERATURE=0.1 VLM_TOP_K=50 VLM_TOP_P=1.0 VLM_MIN_P=0.0 VLM_REPEAT_PENALTY=1.1. Launcher exports TOOLS_ENABLED=1, TOOL_LOOP_MAX=3, CONVERSATION_MAX_TURNS=6, CONVERSATION_MAX_TOKENS=1500.
- Tests: new test_tools.py 5/5, test_conversation.py 7/7, test_tool_loop.py 4/4; test_prompts.py rewritten for v2/v1; test_memory/test_presence updated for neutral v2 prompt; all suites pass.
- Live verification: service restart [prompts] v2 tools=4, [conv] ready max_turns=6 max_tokens=1500 prompt_schema=v2 tools=[...]. Real LFM3 + camera frame simulation: vision answer from frame; «Который сейчас час?» -> [tools] get_time({}) -> '02:14' -> «Сейчас 2:14 утра.»; «Сколько свободной памяти?» -> get_system_stats -> memory_free_mb=2490; cpu_temp_c=60.2; uptime=12h12m -> «Свободная память составляет 2490 МБ.»; «А подробнее?» -> details from history; «Что ты видишь сейчас?» -> image answer; recall_memory returned seeded fact/event for «Ты помнишь, как меня зовут?». History after 5 turns ~404 tokens, one image retained. LFM3 occasionally misgenders the person in the frame (model limitation).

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
