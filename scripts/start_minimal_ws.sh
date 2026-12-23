#!/bin/bash
# Golova vision-only Vision Chat launcher (port 8091).
cd "$(dirname "$0")/.." || exit 1
exec python3 run_web_vision_chat_minimal.py --port 8091 "$@"
