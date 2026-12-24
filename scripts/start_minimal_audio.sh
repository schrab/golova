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
# Software mic gain (soft-limited); hardware Mic capture is already maxed at 100%/+30 dB.
export MIC_GAIN="${MIC_GAIN:-3.0}"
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
exec python3 run_web_vision_chat_audio.py --port 8092 "$@"
