#!/bin/bash
# Switch the live VLM + golova pipeline language mode.
#   lfm3   -> LFM3-VL-2B on :8090, direct Russian (VLM_DIRECT_RU=1, repeat_penalty 1.1)
#   qwen35-4b -> Qwen3.5-4B on :8090, direct Russian (VLM_DIRECT_RU=1, repeat_penalty 1.0)
#   qwen35 -> Qwen3.5-2B on :8090, direct Russian (VLM_DIRECT_RU=1, repeat_penalty 1.0)
#   qwen   -> Qwen3-VL-2B on :8090, direct Russian (VLM_DIRECT_RU=1, repeat_penalty 1.05)
#   cosmos -> Cosmos-Reason2-2B on :8090, EN->RU sandwich (VLM_DIRECT_RU=0, repeat_penalty 1.05)
# Writes the systemd drop-in for golova-audio and restarts it; the unit's
# ExecStartPre waits for :8090/health before starting the chat.
set -e
mode="${1:-}"
DROPIN_DIR=/etc/systemd/system/golova-audio.service.d
case "$mode" in
  lfm3|lfm3-vl|lfm3-vl-2b|liquid)
    sudo systemctl disable --now qwen35-4b qwen35-2b qwen3vl-2b cosmos-llama 2>/dev/null || true
    sudo systemctl enable --now lfm3-vl-2b
    direct=1
    repeat=1.1
    label='LFM3-VL-2B (direct Russian)'
    ;;
  qwen35-4b|qwen3.5-4b|qwen3.5-4b-q4)
    sudo systemctl disable --now lfm3-vl-2b qwen35-2b qwen3vl-2b cosmos-llama 2>/dev/null || true
    sudo systemctl enable --now qwen35-4b
    direct=1
    repeat=1.0
    label='Qwen3.5-4B (direct Russian)'
    ;;
  qwen35|qwen3.5|qwen3.5-2b)
    sudo systemctl disable --now lfm3-vl-2b qwen35-4b qwen3vl-2b cosmos-llama 2>/dev/null || true
    sudo systemctl enable --now qwen35-2b
    direct=1
    repeat=1.0
    label='Qwen3.5-2B (direct Russian)'
    ;;
  qwen|qwen3vl|qwen3-vl-2b)
    sudo systemctl disable --now lfm3-vl-2b qwen35-4b qwen35-2b cosmos-llama 2>/dev/null || true
    sudo systemctl enable --now qwen3vl-2b
    direct=1
    repeat=1.05
    label='Qwen3-VL-2B (direct Russian)'
    ;;
  cosmos)
    sudo systemctl disable --now lfm3-vl-2b qwen35-4b qwen35-2b qwen3vl-2b 2>/dev/null || true
    sudo systemctl enable --now cosmos-llama
    direct=0
    repeat=1.05
    label='Cosmos-Reason2-2B (EN->RU sandwich)'
    ;;
  *)
    echo "usage: $0 lfm3|qwen35-4b|qwen35|qwen|cosmos" >&2
    exit 2
    ;;
esac
sudo mkdir -p "$DROPIN_DIR"
printf '[Service]\nEnvironment=VLM_DIRECT_RU=%s\nEnvironment=VLM_REPEAT_PENALTY=%s\n' "$direct" "$repeat" | sudo tee "$DROPIN_DIR/vlm.conf" >/dev/null
sudo systemctl daemon-reload
sudo systemctl restart golova-audio
echo "VLM: $label (VLM_DIRECT_RU=$direct, VLM_REPEAT_PENALTY=$repeat)"
echo "waiting for :8092 ..."
for i in $(seq 1 45); do
  if curl -s -o /dev/null http://127.0.0.1:8092/; then echo "chat up (HTTP 200)"; exit 0; fi
  sleep 2
done
echo "chat not up after 90s; check ~/run_web_vision_chat_audio.log" >&2
exit 1
