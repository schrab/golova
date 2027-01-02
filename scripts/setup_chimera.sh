#!/bin/bash
# Idempotent Chimera CLI setup for Jetson (aarch64): rustup + cargo build of chimera-cli.
# Do NOT use the chimera.audio install.sh here (plugin, macOS/x86_64 only).
set -e
cd "$(dirname "$0")/.." || exit 1
BIN="${CHIMERA_BIN:-/usr/local/bin/chimera}"
if [ -x "$BIN" ] && "$BIN" --help >/dev/null 2>&1; then
  echo "chimera already installed at $BIN"
  "$BIN" --help | head -5
  exit 0
fi
export PATH="$HOME/.cargo/bin:$PATH"
if ! command -v cargo >/dev/null 2>&1; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable
fi
[ -f "$HOME/.cargo/env" ] && . "$HOME/.cargo/env"
echo "rustc: $(rustc --version)"
echo "cargo: $(cargo --version)"
if [ ! -d "$HOME/chimera/.git" ]; then
  git clone --depth 1 https://github.com/jamesondh/chimera-vocal-synth.git "$HOME/chimera"
fi
cd "$HOME/chimera"
export CARGO_PROFILE_RELEASE_LTO="${CARGO_PROFILE_RELEASE_LTO:-thin}"
export CARGO_PROFILE_RELEASE_CODEGEN_UNITS="${CARGO_PROFILE_RELEASE_CODEGEN_UNITS:-16}"
cargo build --release -p chimera-cli -j "${CARGO_BUILD_JOBS:-2}" --locked || cargo build --release -p chimera-cli -j "${CARGO_BUILD_JOBS:-2}"
sudo install -m 0755 target/release/chimera "$BIN"
"$BIN" --help | head -10
cat > /tmp/test_melody.json <<'JSON'
{"bpm": 120, "lyrics": "Приве́т, Го́лова поёт", "notes": [[60,1],[62,1],[64,1],[65,1],[67,1],[69,1],[67,2]]}
JSON
"$BIN" syllables "Приве́т, Го́лова поёт" || true
"$BIN" render notes /tmp/test_melody.json /tmp/test_song male
test -f /tmp/test_song.wav
python3 -c "import wave; w=wave.open('/tmp/test_song.wav'); print(w.getparams()); assert w.getframerate()==48000 and w.getnchannels()==1 and w.getsampwidth()==2"
echo "chimera OK: $BIN"
