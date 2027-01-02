#!/bin/bash
# Golova audio Vision Chat launcher (Russian sandwich + Piper TTS by default).
# Env overrides: ASSISTANT_LANG=en (revert to English), STT_MODEL=base, ENABLE_TTS=0,
#   MEMORY_DB=0 (disable memory), MEMORY_DB=/path.db, MEMORY_SUMMARY_INTERVAL_SECS=3600, ...
cd "$(dirname "$0")/.." || exit 1
export ASSISTANT_LANG="${ASSISTANT_LANG:-ru}"
if [ "$ASSISTANT_LANG" = "ru" ]; then
  export STT_MODEL="${STT_MODEL:-small}"
  export STT_LANG="${STT_LANG:-ru}"
  export ENABLE_TTS="${ENABLE_TTS:-1}"
  export PIPER_VOICE="${PIPER_VOICE:-ru_RU-dmitri-medium}"
  export TTS_BACKEND="${TTS_BACKEND:-silero}"
  export SILERO_SPEAKER="${SILERO_SPEAKER:-eugene}"
else
  export STT_MODEL="${STT_MODEL:-base.en}"
  export STT_LANG="${STT_LANG:-en}"
  export ENABLE_TTS="${ENABLE_TTS:-0}"
fi
# VLM language mode (ru): direct_ru=1 (default) — the multilingual VLM (Qwen3-VL-2B) is
# asked in Russian and answers Russian directly (STT transcribe, no CT2 en->ru stage).
# VLM_DIRECT_RU=0 = classic Cosmos + CT2 en->ru sandwich (pair with
# scripts/switch_vlm.sh cosmos).
export VLM_DIRECT_RU="${VLM_DIRECT_RU:-1}"
# Chimera singing (sing_song tool; build via scripts/setup_chimera.sh):
export ENABLE_CHIMERA="${ENABLE_CHIMERA:-1}"
export CHIMERA_BIN="${CHIMERA_BIN:-/usr/local/bin/chimera}"
export CHIMERA_TIMEOUT_SECS="${CHIMERA_TIMEOUT_SECS:-90}"
export SONG_TEMPLATES_PATH="${SONG_TEMPLATES_PATH:-config/song_templates.json}"
# Song barge-in monitor stays OFF until calibrated on the AEC source (see docs);
# baseline is pause-VAD during the song + TurnControl/UI cancel kills playback.
export SONG_BARGE_IN="${SONG_BARGE_IN:-0}"
export SONG_BARGE_RMS_THRESHOLD="${SONG_BARGE_RMS_THRESHOLD:-0.02}"
export SONG_BARGE_MS="${SONG_BARGE_MS:-350}"
# Qwen3.5 GDN is sensitive to repeat_penalty: 1.0 (off) for the Qwen3.5 test;
# scripts/switch_vlm.sh sets 1.05 via the systemd drop-in for qwen/qwen3vl/cosmos.
export VLM_REPEAT_PENALTY="${VLM_REPEAT_PENALTY:-1.0}"
# Chat/tool-loop history (schema v2 prompt pack; system prompt + tool schemas stay byte-stable).
export TOOLS_ENABLED="${TOOLS_ENABLED:-1}"
export TOOL_LOOP_MAX="${TOOL_LOOP_MAX:-3}"
export CONVERSATION_MAX_TURNS="${CONVERSATION_MAX_TURNS:-4}"
export CONVERSATION_MAX_TOKENS="${CONVERSATION_MAX_TOKENS:-700}"
export CONVERSATION_MAX_AGE_SECS="${CONVERSATION_MAX_AGE_SECS:-600}"
export CT2_EN_RU_DIR="${CT2_EN_RU_DIR:-$HOME/models/ct2/opus-mt-en-ru}"
export MEMORY_DB="${MEMORY_DB:-$HOME/golova-memory.db}"
export MEMORY_SUMMARY_INTERVAL_SECS="${MEMORY_SUMMARY_INTERVAL_SECS:-3600}"
# STT backend: tinyasr (Rust INT4 Zipformer, ~37 MB ru/en/uk model, CPU, C API) for direct
# Russian; faster-whisper for English and Cosmos EN->RU translate. STT_BACKEND=faster-whisper
# reverts Russian STT to Whisper (CUDA worker); STT_DEVICE=cpu reverts Whisper to CPU.
if [ "$ASSISTANT_LANG" = "ru" ] && [ "$VLM_DIRECT_RU" = "1" ]; then
  export STT_BACKEND="${STT_BACKEND:-tinyasr}"
else
  export STT_BACKEND="${STT_BACKEND:-faster-whisper}"
fi
export TINYASR_LIB="${TINYASR_LIB:-/opt/tinyasr/libtinyasr.so}"
export TINYASR_MODEL_DIR="${TINYASR_MODEL_DIR:-$HOME/models/tinyasr}"
export TINYASR_MODEL_FILE="${TINYASR_MODEL_FILE:-en-ru-uk.tzf}"
export TINYASR_VAD_FILE="${TINYASR_VAD_FILE:-silero_vad.onnx}"
export TINYASR_PARA_FILE="${TINYASR_PARA_FILE:-tinypar.tpar}"
export TINYASR_BEAM="${TINYASR_BEAM:-4}"
export TINYASR_THREADS="${TINYASR_THREADS:-4}"
export STT_DEVICE="${STT_DEVICE:-cuda}"
export STT_COMPUTE="${STT_COMPUTE:-auto}"
# Echo cancellation (module-echo-cancel, webrtc) ON by default: MIC_SOURCE=i2s_aec_source and
# TTS_SINK=echo-cancel-sink (TTS/filler are played INTO the module's virtual sink so the module
# has the echo reference and cancels ~40 dB of speaker echo -> no self-barge-in while speaking).
# The earlier hoarseness was NOT AEC: the I2S2 MAX98357A/speaker chain distorts at high output
# (2nd harmonic ~-16 dB at 90% sink volume vs ~-26 dB at 50%); live ear test after the ALSA
# period-size=480 fix found playback clean at high volume, so default is now 90% below. AEC_ENABLED=0 reverts to raw I2S source + physical sink (no echo cancellation; the bot
# then hears its own TTS and can barge in on itself).
export AEC_ENABLED="${AEC_ENABLED:-1}"
# Software mic gain (soft-limited). Stereo two-INMP441 capture (MIC_CHANNELS=2,
# MIC_DOWNMIX=avg): two coherent mics averaged give ~2x (+6 dB) the old
# single-mic --channels=1 PipeWire downmix (L+0)/2, so MIC_GAIN should be
# recalibrated ~half after live RMS measurement; MIC_DOWNMIX=loud picks the
# louder channel with 3 dB hysteresis, delay_sum (MIC_DELAY_SAMPLES) averages
# with a right-channel delay (0 = broadside). tanh limiter protects loud sound.
# USB webcam fallback can override MIC_GAIN=3.0.
export MIC_GAIN="${MIC_GAIN:-30.0}"
# Second INMP441 (right channel L/R->3.3V) on the shared I2S2 bus. Rollback to
# legacy single-mic behavior: MIC_CHANNELS=1 AEC_CHANNELS=1 (or git revert).
export MIC_CHANNELS="${MIC_CHANNELS:-2}"
export MIC_DOWNMIX="${MIC_DOWNMIX:-avg}"
export MIC_DELAY_SAMPLES="${MIC_DELAY_SAMPLES:-0}"
export AEC_CHANNELS="${AEC_CHANNELS:-2}"
# Capture backend: alsa (arecord -D plughw:APE) is the default -- PipeWire's
# parecord stream intermittently degraded to trickle/burst delivery (~2 s of
# audio per 5-10 s, live Dec 25 2026) leaving VAD deaf while all watchdog
# checks passed. MIC_BACKEND=pipewire restores the parecord route. AEC_ENABLED=1
# always forces MIC_BACKEND=pipewire (AEC lives in the PipeWire graph).
export MIC_BACKEND="${MIC_BACKEND:-alsa}"
# Thinking filler: low-volume cached "Э-э-э..." mumble played while the VLM thinks.
export ENABLE_THINKING_FILLER="${ENABLE_THINKING_FILLER:-1}"
export THINKING_FILLER_VOLUME="${THINKING_FILLER_VOLUME:-0.4}"
# Barge-in: speech during THINKING/SPEAKING interrupts filler/TTS and starts a new turn.
export BARGE_IN_ENABLED="${BARGE_IN_ENABLED:-1}"
# Camera: CSI IMX219 via nvarguscamerasrc/GStreamer by default; CAMERA_SOURCE=usb reverts to the V4L2 webcam.
# Current hardware uses the IMX219-C overlay (physical CAM1); Argus exposes that single sensor as sensor-id=0.
# 1920x1080@30 (mode 2) -> VIC scales to 640x360 BGRx; Camera captures at 10 fps.
export CAMERA_SOURCE="${CAMERA_SOURCE:-auto}"
export CAMERA_SENSOR_ID="${CAMERA_SENSOR_ID:-0}"
# Recommended IMX219 mode 3: 4:3 1640x1232@30 -> 640x480 (UI can switch runtime presets)
export CAMERA_SENSOR_MODE="${CAMERA_SENSOR_MODE:-3}"
export CAMERA_CAPTURE_WIDTH="${CAMERA_CAPTURE_WIDTH:-1640}"
export CAMERA_CAPTURE_HEIGHT="${CAMERA_CAPTURE_HEIGHT:-1232}"
export CAMERA_SENSOR_FPS="${CAMERA_SENSOR_FPS:-30}"
export CAMERA_OUTPUT_WIDTH="${CAMERA_OUTPUT_WIDTH:-640}"
export CAMERA_OUTPUT_HEIGHT="${CAMERA_OUTPUT_HEIGHT:-480}"
# Optional IMX219 tuning: CAMERA_SENSOR_MODE=4 forces nvarguscamerasrc sensor_mode; CAMERA_PIPELINE overrides the full pipeline.
# A2: face presence trigger + auto-enrollment (ONNX models in ~/golova/models).
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
export ENABLE_PRESENCE="${ENABLE_PRESENCE:-1}"
export PRESENCE_SUSTAINED_SECS="${PRESENCE_SUSTAINED_SECS:-3.0}"
export PRESENCE_ABSENT_RESET_SECS="${PRESENCE_ABSENT_RESET_SECS:-5.0}"
export PRESENCE_POLL_SECS="${PRESENCE_POLL_SECS:-2.5}"
export SILENT_TIMEOUT_SECS="${SILENT_TIMEOUT_SECS:-12.0}"
export MAX_FOLLOW_UPS="${MAX_FOLLOW_UPS:-1}"
export PRESENCE_CONVERSATION_HOLD_SECS="${PRESENCE_CONVERSATION_HOLD_SECS:-20.0}"
export PRESENCE_FOLLOWUP_ENABLED="${PRESENCE_FOLLOWUP_ENABLED:-0}"
export PRESENCE_FOLLOWUP_IDLE_SECS="${PRESENCE_FOLLOWUP_IDLE_SECS:-30}"
export PRESENCE_FOLLOWUP_MIN_GAP_SECS="${PRESENCE_FOLLOWUP_MIN_GAP_SECS:-30}"
export PRESENCE_FRAME_DELTA_THRESHOLD="${PRESENCE_FRAME_DELTA_THRESHOLD:-0.02}"
export FACTS_ENABLED="${FACTS_ENABLED:-1}"
# WS2812B status LED ring over SPI (Jetson 40-pin SPI1 MOSI pin 19; DIN direct 3.3 V works
# for this short-wire setup; 74AHCT125 level shift is optional/recommended for reliability).
# ENABLE_STATUS_LEDS=0 = no-op; LED_BRIGHTNESS default 0.25 caps 5 V rail draw with MAX98357A.
export ENABLE_STATUS_LEDS="${ENABLE_STATUS_LEDS:-1}"
export LED_SPI_BUS="${LED_SPI_BUS:-0}"
export LED_SPI_DEV="${LED_SPI_DEV:-0}"
export LED_COUNT="${LED_COUNT:-8}"
export LED_BRIGHTNESS="${LED_BRIGHTNESS:-0.25}"
export LED_FPS="${LED_FPS:-50}"
export LED_COLOR_ORDER="${LED_COLOR_ORDER:-GRB}"
export LED_GAMMA="${LED_GAMMA:-2.2}"
export LED_LEVEL_SCALE="${LED_LEVEL_SCALE:-40}"
# MAX98357A SD hardware mute via libgpiod (header pin 16 = PY.04 = gpiochip0 line 126
# on this Orin Nano; verified via Jetson.GPIO pin data + stock hdr40 overlay + gpioinfo;
# SD has a 10 kOhm pull-down to GND so the amp is muted until Python drives it HIGH).
export ENABLE_AMP_MUTE="${ENABLE_AMP_MUTE:-1}"
export AMP_SD_GPIOCHIP="${AMP_SD_GPIOCHIP:-gpiochip0}"
export AMP_SD_LINE="${AMP_SD_LINE:-126}"
export AMP_SD_ACTIVE_HIGH="${AMP_SD_ACTIVE_HIGH:-1}"
export AMP_UNMUTE_SETTLE_MS="${AMP_UNMUTE_SETTLE_MS:-200}"
# Boot sound: prerecorded WAV played by Python after AmpMute.unmute() + settle (TTS not loaded yet).
# BOOT_SOUND_VOLUME is linear 0..65536 (32768 = 50%, gentle; MAX98357A GAIN is fixed by
# hardware: 100 kOhm to Vin selects 3 dB; floating defaults to 9 dB).
export ENABLE_BOOT_SOUND="${ENABLE_BOOT_SOUND:-1}"
export BOOT_SOUND_FILE="${BOOT_SOUND_FILE:-$PWD/assets/boot_golova.wav}"
export BOOT_SOUND_VOLUME="${BOOT_SOUND_VOLUME:-65536}"  # 100% stream == live TTS level
export FACE_MATCH_THRESHOLD="${FACE_MATCH_THRESHOLD:-0.35}"
export VOICE_MATCH_THRESHOLD="${VOICE_MATCH_THRESHOLD:-0.55}"
export VOICE_ENROLL_MIN_DURATION="${VOICE_ENROLL_MIN_DURATION:-1.5}"
# ── Boot quiet: mute physical sink + preset 480-sample graph BEFORE APE/I2S/AEC setup ──
# Clicks/crackles at boot came from PipeWire/echo-cancel graph transients while the
# APE I2S2 route and fresh AEC module were being configured. Keep the sink digitally
# muted until everything is settled, then unmute once and play the prerecorded boot WAV.
BOOT_SINK=""
BOOT_MUTED=0
if command -v pactl >/dev/null 2>&1; then
  BOOT_SINK="$(pactl list short sinks 2>/dev/null | awk -F'\t' '$2 ~ /^alsa_output\.platform-sound/ {print $2; exit}')"
  if [ -n "$BOOT_SINK" ] && pactl set-sink-mute "$BOOT_SINK" 1 >/dev/null 2>&1; then
    BOOT_MUTED=1
    echo "[audio] boot mute on $BOOT_SINK"
  fi
fi
AEC_QUANTUM="${AEC_QUANTUM:-480}"
if [ "${AEC_ENABLED}" = "1" ] && [ -n "$AEC_QUANTUM" ] && [ "$AEC_QUANTUM" != "0" ] && command -v pw-metadata >/dev/null 2>&1; then
  if pw-metadata -n settings 0 clock.force-quantum "$AEC_QUANTUM" >/dev/null 2>&1; then
    echo "[aec] PipeWire clock.force-quantum=$AEC_QUANTUM preset before I2S/AEC setup"
  else
    echo "[aec] warning: could not set PipeWire clock.force-quantum=$AEC_QUANTUM"
  fi
fi

# I2S2 audio (MAX98357A mono DAC / INMP441 mic): setup_i2s_audio.sh applies the APE route at start.
# I2S_AUDIO=0 disables automatic setup; i2s_mic is preferred automatically when present.
export I2S_AUDIO="${I2S_AUDIO:-1}"
if [ "${I2S_AUDIO}" = "1" ]; then
  bash scripts/setup_i2s_audio.sh || echo "[i2s] setup failed; continuing with fallback audio"
fi

# ── Echo cancellation (i2s_aec_source) + MIC_SOURCE / TTS_SINK ─────────────
AEC_SOURCE="i2s_aec_source"
AEC_FALLBACK_CONF="${XDG_CONFIG_HOME:-$HOME/.config}/pipewire/pipewire.conf.d/99-golova-aec.conf"

pa_sources() { pactl list short sources 2>/dev/null | awk -F'\t' '{print $2}'; }
pa_sinks()   { pactl list short sinks   2>/dev/null | awk -F'\t' '{print $2}'; }

detect_raw_source() {
  local src
  src=$(pa_sources | grep -E '^alsa_input\.platform-sound' | head -n1)
  [ -z "$src" ] && src=$(pa_sources | grep -E '^i2s_mic$' | head -n1)
  [ -z "$src" ] && src=$(pactl get-default-source 2>/dev/null | head -n1)
  case "$src" in i2s_aec_source|*echo-cancel*) src="" ;; esac
  echo "$src"
}
detect_raw_sink() {
  local sink
  sink=$(pa_sinks | grep -E '^alsa_output\.platform-sound' | head -n1)
  [ -z "$sink" ] && sink=$(pa_sinks | grep -E '^i2s_out$' | head -n1)
  [ -z "$sink" ] && sink=$(pactl get-default-sink 2>/dev/null | head -n1)
  case "$sink" in *echo-cancel*) sink="" ;; esac
  echo "$sink"
}

write_pw_aec_fallback() {
  local src="$1" sink="$2" target_src target_sink
  target_src="$src"; target_sink="$sink"
  [ -z "$target_src" ] && target_src="$(pa_sources | grep -v echo-cancel | grep -v i2s_aec_source | head -n1)"
  [ -z "$target_sink" ] && target_sink="$(pa_sinks | grep -v echo-cancel | head -n1)"
  mkdir -p "$(dirname "$AEC_FALLBACK_CONF")" 2>/dev/null || return 1
  cat >"$AEC_FALLBACK_CONF" <<EOF
# Golova fallback echo-cancel (written because pactl module-echo-cancel failed).
# Native PipeWire: libpipewire-module-echo-cancel wrapping the I2S mic/sink.
context.modules = [
  { name = libpipewire-module-echo-cancel
    args = {
      library.name = aec/libspa-aec-webrtc
      aec.args = "analog_gain_control=0 digital_gain_control=0 noise_suppression=0"
      capture.props = {
        node.name = "${AEC_SOURCE}"
        node.target = "${target_src}"
        audio.rate = 48000
        audio.channels = ${AEC_CHANNELS}
      }
      playback.props = {
        node.name = "i2s_aec_sink"
        node.target = "${target_sink}"
        audio.rate = 48000
        audio.channels = ${AEC_CHANNELS}
      }
    }
  }
]
EOF
  echo "[aec] fallback native PipeWire config written: $AEC_FALLBACK_CONF (channels=${AEC_CHANNELS})"
  echo "[aec] fallback_config=$AEC_FALLBACK_CONF"
}

AEC_ACTIVE=0
RAW_SOURCE=""
RAW_SINK=""
if command -v pactl >/dev/null 2>&1; then
  RAW_SOURCE="$(detect_raw_source)"
  RAW_SINK="$(detect_raw_sink)"
fi

if [ "${AEC_ENABLED}" = "1" ]; then
  # AEC lives in the PipeWire graph: force the PW capture route while it is on.
  export MIC_BACKEND="pipewire"
  if ! command -v pactl >/dev/null 2>&1; then
    echo "[aec] pactl unavailable; using native PipeWire fallback"
    write_pw_aec_fallback "$RAW_SOURCE" "$RAW_SINK"
  elif [ -z "$RAW_SOURCE" ] || [ -z "$RAW_SINK" ]; then
    echo "[aec] no I2S/PipeWire source or sink detected; using native PipeWire fallback"
    write_pw_aec_fallback "$RAW_SOURCE" "$RAW_SINK"
  else
    # TTS/filler must play INTO the module's virtual sink (echo-cancel-sink):
    # the module uses that as its echo reference, cancels ~40 dB and forwards
    # the audio to the physical sink_master. Playing straight to the physical
    # sink while the module is loaded bypasses the AEC reference (self-echo).
    # Always unload + reload a FRESH module on service start. Reusing a matching
    # module across service restarts (old capture/TTS streams detached, new ones
    # reconnecting) was followed by distorted playback until the module was
    # unloaded and reloaded. The short pause lets the sink go idle before the
    # fresh module takes it. (The old "module itself distorts/or high volume"
    # hoarseness was separately traced to 90% sink volume driving the MAX98357A/
    # speaker nonlinear: 2nd harmonic -16 dB at 90% vs -26 dB at 50%; after the
    # ALSA period-size=480 fix the user confirmed playback at high volume is clean,
    # so the startup default is now 90%.)
    ec_ids="$(pactl list short modules 2>/dev/null | awk -F'\t' '$2 == "module-echo-cancel" && $0 ~ /source_name=i2s_aec_source/ {print $1}')"
    if [ -n "$ec_ids" ]; then
      for mid in $ec_ids; do
        pactl unload-module "$mid" >/dev/null 2>&1 || true
      done
      sleep 0.8
    fi
    echo "[aec] module-echo-cancel channels=${AEC_CHANNELS} (MIC_CHANNELS=${MIC_CHANNELS}, MIC_DOWNMIX=${MIC_DOWNMIX})"
    mod_id="$(pactl load-module module-echo-cancel \
      source_name="${AEC_SOURCE}" \
      source_master="${RAW_SOURCE}" \
      sink_master="${RAW_SINK}" \
      aec_method=webrtc \
      aec_args="analog_gain_control=0 digital_gain_control=0 noise_suppression=0" \
      rate=48000 channels="${AEC_CHANNELS}" 2>/dev/null || true)"
    if [ -n "$mod_id" ] && pa_sources | grep -qx "$AEC_SOURCE"; then
      AEC_ACTIVE=1
      echo "[aec] loaded fresh module-echo-cancel id=$mod_id channels=${AEC_CHANNELS} source=$AEC_SOURCE source_master=$RAW_SOURCE sink_master=$RAW_SINK"
    else
      echo "[aec] pactl module-echo-cancel load failed; using native PipeWire fallback"
      write_pw_aec_fallback "$RAW_SOURCE" "$RAW_SINK"
    fi
  fi
fi

if [ "${AEC_ENABLED}" = "1" ] && [ "$AEC_ACTIVE" = "1" ]; then
  export MIC_SOURCE="${AEC_SOURCE}"
  AEC_SINK="$(pa_sinks | grep -m1 '^echo-cancel-sink$' || true)"
  export TTS_SINK="${AEC_SINK:-$RAW_SINK}"
  echo "[aec] route: MIC_SOURCE=$MIC_SOURCE (capture) + TTS_SINK=$TTS_SINK (playback via module, ~40 dB echo cancel)"
  # clock.force-quantum=$AEC_QUANTUM was already preset at the top of the launcher
  # before I2S/AEC setup (480 = 10 ms; 512/1024 glitch echo-cancel playback; the
  # WirePlumber drop-in pins ALSA api.alsa.period-size=480 to match).
elif [ "${AEC_ENABLED}" = "1" ]; then
  # AEC fallback config is on disk for the next PipeWire start; capture stays on raw I2S now.
  export MIC_SOURCE="${RAW_SOURCE:-${MIC_SOURCE:-}}"
  export TTS_SINK="${RAW_SINK:-${TTS_SINK:-}}"
  echo "[aec] AEC not active in current PipeWire session; MIC_SOURCE=${MIC_SOURCE:-<auto>} (fallback saved, not persisted at system level)"
else
  # AEC_ENABLED=0: export the resolved raw I2S source and unload our AEC module if present.
  if command -v pactl >/dev/null 2>&1; then
    for mid in $(pactl list short modules 2>/dev/null | awk -F'\t' '$2 == "module-echo-cancel" && $0 ~ /source_name=i2s_aec_source/ {print $1}'); do
      pactl unload-module "$mid" >/dev/null 2>&1 || true
    done
  fi
  export MIC_SOURCE="${RAW_SOURCE:-${MIC_SOURCE:-}}"
  export TTS_SINK="${TTS_SINK:-${RAW_SINK:-}}"
fi
# Default playback level: the I2S2 MAX98357A/speaker chain distorts at high output
# (mic-measured 2nd harmonic ~-16 dB at 90% volume vs ~-26 dB at 50% -> slightly hoarse
# TTS). Default is 90% (clean after the ALSA period-size=480 fix); the UI slider still
# changes it live, I2S_SINK_VOLUME overrides.
if [ -n "${RAW_SINK:-}" ] && command -v pactl >/dev/null 2>&1; then
  pactl set-sink-volume "${RAW_SINK}" "${I2S_SINK_VOLUME:-90}%" >/dev/null 2>&1 || true
fi

# ── I2S sink keep-alive (prevents capture-stream stalls) ──────────────────
# Live Dec 25 2026: with nothing holding the I2S sink open, every playback
# start/stop suspends/resumes the shared I2S2 graph, and the long-lived capture
# stream was intermittently orphaned (node RUNNING but no buffers -> "VAD idle"
# until the next graph event or restart). AEC-on sessions never stalled because
# the module holds the sink open. When AEC is off, a permanent digital-silence
# stream keeps the sink RUNNING (speaker stays silent).
if [ "${AEC_ACTIVE:-0}" != "1" ] && [ "${I2S_KEEPALIVE:-1}" = "1" ] && [ -n "${RAW_SINK:-}" ]; then
  if paplay --help 2>&1 | grep -q -- --raw; then
    pkill -f "paplay --raw" 2>/dev/null || true
    setsid nohup paplay --raw --format=s16le --rate=48000 --channels=2 \
      --device="${RAW_SINK}" /dev/zero >/dev/null 2>&1 &
    echo "[i2s] sink keep-alive: paplay --raw /dev/zero -> ${RAW_SINK} (I2S_KEEPALIVE=0 disables)"
  else
    echo "[i2s] paplay lacks --raw; sink keep-alive skipped (mic watchdog still active)"
  fi
fi

if [ -n "${TTS_SINK:-}" ] && [ -n "${RAW_SINK:-}" ] && [ "${TTS_SINK}" != "${RAW_SINK}" ] \
   && [ "${TTS_SINK}" != "echo-cancel-sink" ]; then
  echo "[aec] WARNING: TTS_SINK=${TTS_SINK} is neither echo-cancel-sink nor the I2S sink_master=${RAW_SINK}"
fi
echo "[audio-env] MIC_GAIN=${MIC_GAIN} MIC_CHANNELS=${MIC_CHANNELS} MIC_DOWNMIX=${MIC_DOWNMIX} MIC_DELAY_SAMPLES=${MIC_DELAY_SAMPLES} AEC_ENABLED=${AEC_ENABLED} AEC_CHANNELS=${AEC_CHANNELS} MIC_BACKEND=${MIC_BACKEND} MIC_SOURCE=${MIC_SOURCE:-<auto>} TTS_SINK=${TTS_SINK:-<default>} ENABLE_THINKING_FILLER=${ENABLE_THINKING_FILLER} THINKING_FILLER_VOLUME=${THINKING_FILLER_VOLUME} BARGE_IN_ENABLED=${BARGE_IN_ENABLED}"

# ── Unmute PA sinks only (software gate); hardware amp SD stays LOW ────────
# Everything above ran digitally muted, so routing/quantum/AEC setup is silent.
# Python starts with AmpMute SD LOW, unmutes after the full audio stack/boot WAV
# sequence (complete_startup_audio) and plays the prerecorded boot WAV from there.
sleep 0.25
if command -v pactl >/dev/null 2>&1; then
  if [ -n "${BOOT_SINK:-}" ]; then
    pactl set-sink-mute "$BOOT_SINK" 0 >/dev/null 2>&1 || true
  fi
  EC_SINK="$(pactl list short sinks 2>/dev/null | awk -F'\t' '$2 == "echo-cancel-sink" {print $2; exit}')"
  if [ -n "$EC_SINK" ]; then
    pactl set-sink-mute "$EC_SINK" 0 >/dev/null 2>&1 || true
  fi
  echo "[audio] PA sinks unmuted (hardware amp SD remains LOW until Python unmute)"
fi

exec python3 run_web_vision_chat_audio.py --port 8092 "$@"
