#!/bin/bash
# Rebuild and install the Jetson 40-pin custom overlay:
#   scripts/i2s2_4pin.dts -> /boot/tegra234-hdr40-i2s2-4pin.dtbo
# Covers I2S2 pins 12/35/38/40 (MAX98357A + INMP441) and SPI1 pins 19/21/23/24/26
# (WS2812B status ring MOSI/MISO/SCK/CS0/CS1). The IMX219 camera overlay is separate
# and stays referenced in extlinux.conf.
# Usage: sudo bash scripts/setup_hdr40_overlay.sh
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
DTS="$REPO/scripts/i2s2_4pin.dts"
DEST=/boot/tegra234-hdr40-i2s2-4pin.dtbo
EXTLINUX=/boot/extlinux/extlinux.conf
OVERLAY_PATH="$DEST"

if [ ! -f "$DTS" ]; then
  echo "[hdr40] missing overlay source: $DTS" >&2
  exit 1
fi
if ! command -v dtc >/dev/null 2>&1; then
  echo "[hdr40] dtc not found (sudo apt install device-tree-compiler)" >&2
  exit 1
fi
if ! command -v python3 >/dev/null 2>&1; then
  echo "[hdr40] python3 not found" >&2
  exit 1
fi

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
dtc -@ -I dts -O dtb -o "$TMP/overlay.dtbo" "$DTS"
DECOMP="$(dtc -I dtb -O dts "$TMP/overlay.dtbo" 2>/dev/null || true)"
if ! printf '%s' "$DECOMP" | grep -q 'spi1_mosi_pz5'; then
  echo "[hdr40] compiled overlay is missing SPI1 pinmux (spi1_mosi_pz5)" >&2
  exit 1
fi
if ! printf '%s' "$DECOMP" | grep -q 'soc_gpio43_pi1'; then
  echo "[hdr40] compiled overlay is missing I2S2 pinmux (soc_gpio43_pi1)" >&2
  exit 1
fi
if ! printf '%s' "$DECOMP" | grep -q 'spi3_cs1_py4'; then
  echo "[hdr40] compiled overlay is missing MAX98357A SD GPIO config (spi3_cs1_py4)" >&2
  exit 1
fi

CHANGED=0
if [ -f "$DEST" ] && cmp -s "$TMP/overlay.dtbo" "$DEST"; then
  echo "[hdr40] $DEST already up to date ($(stat -c%s "$DEST") bytes)"
else
  CHANGED=1
  if [ -f "$DEST" ]; then
    BAK="$DEST.bak.$(date +%Y%m%d-%H%M%S)"
    sudo cp -a "$DEST" "$BAK"
    echo "[hdr40] backed up existing dtbo -> $BAK"
  fi
  sudo install -o root -g root -m 644 "$TMP/overlay.dtbo" "$DEST"
  echo "[hdr40] installed $DEST ($(stat -c%s "$DEST") bytes, root:root 644, md5 $(md5sum "$DEST" | awk '{print $1}'))"
fi

# Ensure the OVERLAYS line in the default extlinux entry includes our overlay.
# Existing overlays (e.g. the separate IMX219 camera overlay) are preserved; no other
# extlinux edits are made. Live system already lists this overlay -> no-op.
sudo python3 - "$EXTLINUX" "$OVERLAY_PATH" <<'PY'
import shutil
import sys
import time
from pathlib import Path

conf = Path(sys.argv[1])
overlay = sys.argv[2]
if not conf.is_file():
    raise SystemExit(f"[hdr40] extlinux config not found: {conf}")
lines = conf.read_text(encoding="utf-8").splitlines(keepends=True)

default_label = None
for line in lines:
    s = line.strip()
    if s.startswith("DEFAULT "):
        default_label = s.split(None, 1)[1].strip()
        break
if not default_label:
    default_label = "JetsonIO"

start = None
for i, line in enumerate(lines):
    s = line.strip()
    if s.startswith("LABEL ") and s.split(None, 1)[1].strip() == default_label:
        start = i
        break
if start is None:
    raise SystemExit(f"[hdr40] LABEL {default_label} not found in {conf}; add OVERLAYS {overlay} manually")
end = len(lines)
for j in range(start + 1, len(lines)):
    if lines[j].strip().startswith("LABEL "):
        end = j
        break

changed = False
for j in range(start + 1, end):
    s = lines[j].strip()
    if s.startswith("OVERLAYS "):
        if overlay in s:
            print(f"[hdr40] extlinux OVERLAYS already includes {overlay}")
        else:
            body = lines[j].rstrip("\r\n")
            eol = "\r\n" if lines[j].endswith("\r\n") else "\n"
            lines[j] = body + "," + overlay + eol
            changed = True
        break
else:
    insert_at = None
    indent = "\t"
    for j in range(start + 1, end):
        if lines[j].strip().startswith("FDT "):
            insert_at = j + 1
            indent = lines[j][: len(lines[j]) - len(lines[j].lstrip())]
            break
    if insert_at is None:
        for j in range(start + 1, end):
            if lines[j].strip().startswith("LINUX "):
                insert_at = j + 1
                indent = lines[j][: len(lines[j]) - len(lines[j].lstrip())]
                break
    if insert_at is None:
        insert_at = end
    lines.insert(insert_at, f"{indent}OVERLAYS {overlay}\n")
    changed = True

if changed:
    backup = conf.with_name(conf.name + ".bak-" + time.strftime("%Y%m%d-%H%M%S"))
    shutil.copy2(conf, backup)
    conf.write_text("".join(lines), encoding="utf-8")
    print(f"[hdr40] updated {conf} (backup {backup}); OVERLAYS includes {overlay}")
PY

if [ "$CHANGED" = "1" ]; then
  echo "[hdr40] dtbo changed; reboot required to apply pinmux"
else
  echo "[hdr40] overlay unchanged; no reboot needed"
fi
