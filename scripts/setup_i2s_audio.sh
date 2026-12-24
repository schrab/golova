#!/bin/bash
# Route the Jetson Orin Nano 40-pin I2S2 bus (MAX98357A/INMP441 or UDA1334A) to APE ADMAIF1
# and expose PipeWire/PulseAudio nodes i2s_mic and i2s_out (falls back cleanly if card is busy).
# Requires the 4-pin I2S2 DT overlay: header pins 12/35/38/40 -> function i2s2.
set -e
CARD="${I2S_CARD:-APE}"
SR="${I2S_SAMPLE_RATE:-48000}"

if ! aplay -l 2>/dev/null | grep -q "card .*: ${CARD} "; then
  echo "[i2s] ALSA card ${CARD} not found; check pinmux/extlinux overlay and reboot" >&2
  exit 1
fi

set_ctl() {
  local name="$1" value="$2"
  amixer -c "${CARD}" cset name="${name}" "${value}" >/dev/null 2>&1
}

for pair in \
  "I2S2 Mux|ADMAIF1" \
  "ADMAIF1 Mux|I2S2" \
  "I2S2 Sample Rate|${SR}" \
  "I2S2 Sample Bits|32" \
  "I2S2 Sample Channels|2" \
  "I2S2 codec frame mode|i2s" \
  "I2S2 codec master mode|cbs-cfs" \
  "I2S2 Playback Audio Bit Format|32" \
  "I2S2 Capture Audio Bit Format|32" \
  "I2S2 Client Bit Format|32" \
  "I2S2 Client Channels|2"; do
  name="${pair%%|*}"; value="${pair#*|}"
  set_ctl "${name}" "${value}" || echo "[i2s] skipped/failed control: ${name}=${value}"
done

has_source() { pactl list short sources 2>/dev/null | awk -F'\t' '{print $2}' | grep -qx "$1"; }
has_sink() { pactl list short sinks 2>/dev/null | awk -F'\t' '{print $2}' | grep -qx "$1"; }

if ! has_source i2s_mic; then
  mod=$(pactl load-module module-alsa-source device="hw:${CARD},0" source_name=i2s_mic 2>/dev/null || true)
  if [ -n "${mod}" ]; then echo "[i2s] loaded source i2s_mic (module ${mod})"; else echo "[i2s] module-alsa-source failed (card busy?); using existing platform-sound source"; fi
fi
if ! has_sink i2s_out; then
  mod=$(pactl load-module module-alsa-sink device="hw:${CARD},0" sink_name=i2s_out 2>/dev/null || true)
  if [ -n "${mod}" ]; then echo "[i2s] loaded sink i2s_out (module ${mod})"; else echo "[i2s] module-alsa-sink failed (card busy?); using existing platform-sound sink"; fi
fi
if has_source i2s_mic; then pactl set-default-source i2s_mic; echo "[i2s] default source: i2s_mic"; fi
if has_sink i2s_out; then pactl set-default-sink i2s_out; echo "[i2s] default sink: i2s_out"; fi
echo "[i2s] active source: $(pactl get-default-source 2>/dev/null || echo unknown)"
echo "[i2s] active sink:   $(pactl get-default-sink 2>/dev/null || echo unknown)"
