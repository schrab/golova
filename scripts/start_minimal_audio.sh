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
else
  export STT_MODEL="${STT_MODEL:-base.en}"
  export STT_LANG="${STT_LANG:-en}"
  export ENABLE_TTS="${ENABLE_TTS:-0}"
fi
export CT2_EN_RU_DIR="${CT2_EN_RU_DIR:-$HOME/models/ct2/opus-mt-en-ru}"
export MEMORY_DB="${MEMORY_DB:-$HOME/golova-memory.db}"
export MEMORY_SUMMARY_INTERVAL_SECS="${MEMORY_SUMMARY_INTERVAL_SECS:-3600}"
# CUDA Whisper worker is the default; STT_DEVICE=cpu reverts to the CPU path.
export STT_DEVICE="${STT_DEVICE:-cuda}"
export STT_COMPUTE="${STT_COMPUTE:-auto}"
# A2: raw C525 mic is default (software pause already mutes during TTS; AEC over-suppressed quiet/far speech). AEC_ENABLED=1 reverts.
export AEC_ENABLED="${AEC_ENABLED:-0}"
# Software mic gain (soft-limited). INMP441 I2S mic needs `10x (raw speech rms `0.0002-0.0003);
# tanh limiter protects loud sound. USB webcam fallback can override MIC_GAIN=3.0.
export MIC_GAIN="${MIC_GAIN:-10.0}"
# Camera: CSI IMX219 via nvarguscamerasrc/GStreamer by default; CAMERA_SOURCE=usb reverts to the V4L2 webcam.
# Current hardware uses the IMX219-C overlay (physical CAM1); Argus exposes that single sensor as sensor-id=0.
# 1920x1080@30 (mode 2) -> VIC scales to 640x360 BGRx; Camera captures at 10 fps.
export CAMERA_SOURCE="${CAMERA_SOURCE:-auto}"
export CAMERA_SENSOR_ID="${CAMERA_SENSOR_ID:-0}"
export CAMERA_CAPTURE_WIDTH="${CAMERA_CAPTURE_WIDTH:-1920}"
export CAMERA_CAPTURE_HEIGHT="${CAMERA_CAPTURE_HEIGHT:-1080}"
export CAMERA_SENSOR_FPS="${CAMERA_SENSOR_FPS:-30}"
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
export FACTS_ENABLED="${FACTS_ENABLED:-1}"
export FACE_MATCH_THRESHOLD="${FACE_MATCH_THRESHOLD:-0.42}"
export VOICE_MATCH_THRESHOLD="${VOICE_MATCH_THRESHOLD:-0.55}"
export VOICE_ENROLL_MIN_DURATION="${VOICE_ENROLL_MIN_DURATION:-1.5}"
# I2S2 audio (MAX98357A mono DAC / INMP441 mic): setup_i2s_audio.sh applies the APE route at start.
# I2S_AUDIO=0 disables automatic setup; i2s_mic is preferred automatically when present.
export I2S_AUDIO="${I2S_AUDIO:-1}"
if [ "${I2S_AUDIO}" = "1" ]; then
  bash scripts/setup_i2s_audio.sh || echo "[i2s] setup failed; continuing with fallback audio"
fi
exec python3 run_web_vision_chat_audio.py --port 8092 "$@"
