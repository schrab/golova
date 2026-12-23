#!/bin/bash
# Prepare isolated CUDA CTranslate2 for faster-whisper on Jetson Orin
# (JetPack 7.2, CUDA 13.2, sm_87).
#
# The CUDA-enabled CTranslate2 wheel (4.8.1+reachy.jp72.cu132.sm87) is built
# WITHOUT the CPU backend, so it must NOT be installed into site-packages:
# the app keeps CPU CTranslate2 4.9.4 there for the en->ru translator and the
# CPU STT fallback. Instead the wheel is extracted to ~/golova-cuda/ct2 and
# loaded only by the resident worker app/stt_cuda_worker.py when
# STT_DEVICE=cuda.
#
# Usage: bash scripts/setup_cuda_stt.sh [--check]
# Env:   CUDA_STT_DIR  isolated wheel dir (default ~/golova-cuda/ct2)
#        WHEEL_DIR     wheel download cache (default ~/wheels)
set -euo pipefail

WHEEL_NAME="ctranslate2-4.8.1+reachy.jp72.cu132.sm87-cp312-cp312-linux_aarch64.whl"
WHEEL_SHA256="cd553ca1932127d16e4c2d2e38599b2e70a2a4ee8b7d06b1ec0eb37a1d38185a"
WHEEL_URL="https://github.com/NVIDIA-AI-IOT/reachy-mini-jetson-assistant/releases/download/native-jp72-cu132-py312-sm87-r1/ctranslate2-4.8.1%2Breachy.jp72.cu132.sm87-cp312-cp312-linux_aarch64.whl"
CUDA_STT_DIR="${CUDA_STT_DIR:-$HOME/golova-cuda/ct2}"
WHEEL_DIR="${WHEEL_DIR:-$HOME/wheels}"
CHECK_ONLY=0
[ "${1:-}" = "--check" ] && CHECK_ONLY=1

check_isolated() {
  if [ ! -d "$CUDA_STT_DIR/ctranslate2" ]; then
    echo "FAIL: isolated CUDA CTranslate2 not found at $CUDA_STT_DIR/ctranslate2"
    return 1
  fi
  PYTHONPATH="$CUDA_STT_DIR" python3 - "$CUDA_STT_DIR" <<'PY'
import os, sys
import ctranslate2
site = sys.argv[1]
print("isolated ct2:", ctranslate2.__version__, "from", os.path.dirname(ctranslate2.__file__))
assert os.path.dirname(ctranslate2.__file__).startswith(site), "wrong ctranslate2 loaded"
n = ctranslate2.get_cuda_device_count()
print("cuda devices:", n, "cuda types:", sorted(ctranslate2.get_supported_compute_types("cuda")))
assert n >= 1, "no CUDA device visible"
PY
  python3 - <<'PY'
import ctranslate2
print("main ct2:", ctranslate2.__version__, "cpu types:", sorted(ctranslate2.get_supported_compute_types("cpu")))
assert ctranslate2.get_cuda_device_count() == 0, "main site-packages must stay CPU-only CT2"
PY
}

if [ "$CHECK_ONLY" = "1" ]; then
  echo "=== ldconfig ==="
  ldconfig -p | grep -E "libcudnn.so.9|libcudart.so.13|libcublas.so.13" || true
  check_isolated
  echo "OK"
  exit 0
fi

echo "=== cuDNN 9 (CUDA 13) runtime ==="
if dpkg -s libcudnn9-cuda-13 >/dev/null 2>&1; then
  echo "libcudnn9-cuda-13 already installed: $(dpkg-query -W -f='${Version}' libcudnn9-cuda-13)"
else
  sudo apt-get update
  sudo apt-get install -y libcudnn9-cuda-13
fi

echo "=== CUDA 13.2 library path for the dynamic loader ==="
CUDA_LIB="/usr/local/cuda-13.2/targets/sbsa-linux/lib"
if [ ! -f /etc/ld.so.conf.d/cuda-13-2.conf ]; then
  echo "$CUDA_LIB" | sudo tee /etc/ld.so.conf.d/cuda-13-2.conf >/dev/null
fi
if ! ldconfig -p | grep -q "libcudart.so.13"; then
  sudo ldconfig
fi
ldconfig -p | grep -E "libcudnn.so.9|libcudart.so.13|libcublas.so.13" | head -3

echo "=== CUDA CTranslate2 wheel (kept out of site-packages) ==="
mkdir -p "$WHEEL_DIR"
WHEEL_PATH="$WHEEL_DIR/$WHEEL_NAME"
if [ ! -f "$WHEEL_PATH" ]; then
  curl -fL --retry 3 -o "$WHEEL_PATH" "$WHEEL_URL"
fi
echo "$WHEEL_SHA256  $WHEEL_PATH" | sha256sum -c -

rm -rf "$CUDA_STT_DIR"
mkdir -p "$CUDA_STT_DIR"
python3 - "$WHEEL_PATH" "$CUDA_STT_DIR" <<'PY'
import sys, zipfile
whl, dest = sys.argv[1], sys.argv[2]
with zipfile.ZipFile(whl) as z:
    z.extractall(dest)
    print("extracted", len(z.namelist()), "entries to", dest)
PY

echo "=== verify ==="
check_isolated
echo "OK: CUDA Whisper ready; use STT_DEVICE=cuda (STT_DEVICE=cpu reverts without package changes)"
