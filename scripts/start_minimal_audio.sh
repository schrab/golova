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
exec python3 run_web_vision_chat_audio.py --port 8092 "$@"
