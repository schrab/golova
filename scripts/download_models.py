#!/usr/bin/env python3
"""Download the models needed for golova's Russian support.

Downloads:
- CTranslate2 opus-mt-en-ru int8 -> ~/models/ct2/opus-mt-en-ru (or $CT2_EN_RU_DIR)
- Piper voice (default ru_RU-dmitri-medium) -> <repo>/voices/<voice>.onnx(.json)

Whisper models are downloaded automatically by faster-whisper on first use.
The Cosmos-Reason2-2B GGUF VLM files are NOT downloaded here; see
docs/Web-Vision-Chat-Documentation.md for the expected paths:
  ~/models/Cosmos-Reason2-2B-GGUF/Cosmos-Reason2-2B-Q4_K_M.gguf
  ~/models/Cosmos-Reason2-2B-GGUF/mmproj-Cosmos-Reason2-2B-F16.gguf
"""

import os
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CT2_REPO = "sankity/opus-mt-en-ru-ct2-int8"
CT2_DIR = Path(os.path.expanduser(os.environ.get("CT2_EN_RU_DIR", "~/models/ct2/opus-mt-en-ru")))
VOICE = os.environ.get("PIPER_VOICE", "ru_RU-dmitri-medium")
PIPER_BASE = "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0"


def download_ct2():
    if (CT2_DIR / "model.bin").exists():
        print(f"CT2 model already present: {CT2_DIR}")
        return
    from huggingface_hub import snapshot_download
    CT2_DIR.mkdir(parents=True, exist_ok=True)
    snapshot_download(CT2_REPO, local_dir=str(CT2_DIR))
    print(f"Downloaded CT2 en->ru model ({CT2_REPO}) to {CT2_DIR}")


def download_voice():
    voices_dir = REPO / "voices"
    voices_dir.mkdir(exist_ok=True)
    locale, name, quality = VOICE.split("-", 2)
    lang = locale.split("_")[0]
    base = f"{PIPER_BASE}/{lang}/{locale}/{name}/{quality}/{VOICE}"
    for ext in (".onnx", ".onnx.json"):
        dst = voices_dir / f"{VOICE}{ext}"
        if dst.exists() and dst.stat().st_size > 0:
            print(f"Voice file already present: {dst}")
            continue
        print(f"Downloading {base}{ext}")
        urllib.request.urlretrieve(base + ext, dst)
        print(f"  saved {dst} ({dst.stat().st_size} bytes)")


if __name__ == "__main__":
    download_ct2()
    download_voice()
