#!/bin/bash
# Install the Seeed/Waveshare camera_overrides.isp for IMX219 pink/magenta color cast on Jetson.
# Usage: bash scripts/install_camera_overrides.sh [--restart]
set -euo pipefail
URL="${CAMERA_OVERRIDES_URL:-https://files.seeedstudio.com/Driver/Camera_overrides.tar.gz}"
DEST=/var/nvidia/nvcam/settings/camera_overrides.isp
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
echo "Downloading $URL"
curl -fsSL -A "Mozilla/5.0" -o "$TMP/camera_overrides.tar.gz" "$URL"
tar -xzf "$TMP/camera_overrides.tar.gz" -C "$TMP"
[ -f "$TMP/camera_overrides.isp" ] || { echo "camera_overrides.isp not found in archive" >&2; exit 1; }
sudo mkdir -p /var/nvidia/nvcam/settings
if [ -f "$DEST" ]; then
  BAK="$DEST.bak.$(date +%Y%m%d-%H%M%S)"
  sudo cp -a "$DEST" "$BAK"
  echo "Backed up existing override to $BAK"
fi
sudo install -o root -g root -m 664 "$TMP/camera_overrides.isp" "$DEST"
echo "Installed $DEST ($(stat -c%s "$DEST") bytes, root:root 664)"
if [ "${1:-}" = "--restart" ]; then
  echo "Restarting nvargus-daemon and golova-audio..."
  sudo systemctl stop golova-audio || true
  sudo systemctl restart nvargus-daemon || true
  sleep 2
  sudo systemctl start golova-audio
  sleep 20
  systemctl is-active golova-audio nvargus-daemon || true
  curl -s -o /dev/null -w "chat HTTP %{http_code}\n" http://127.0.0.1:8092/ || true
else
  echo "Restart the camera app/service to apply: sudo systemctl stop golova-audio; sudo systemctl restart nvargus-daemon; sudo systemctl start golova-audio"
fi
