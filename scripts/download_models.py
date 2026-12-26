#!/usr/bin/env python3
"""Download the models needed for golova's Russian support and A2 presence.

Downloads:
- CTranslate2 opus-mt-en-ru int8 -> ~/models/ct2/opus-mt-en-ru (or $CT2_EN_RU_DIR)
- Piper voices (ru_RU-dmitri-medium default, ru_RU-denis-medium, ru_RU-ruslan-medium) -> <repo>/voices/<voice>.onnx(.json)
- A2 face models -> <repo>/models/face/:
    version-RFB-320.onnx  (UltraFace RFB-320 face detector, HF Arm/ultraface-rfb-320-onnx-raspberry)
    w600k_mbf.onnx        (InsightFace MobileFaceNet embedder, from deepinsight/insightface buffalo_sc.zip)
- A2 voice model -> <repo>/models/voice/:
    wespeaker_resnet34.onnx (WeSpeaker ResNet34 speaker embedder, HF WeSpeaker/wespeaker-voxceleb-resnet34)

Whisper models are downloaded automatically by faster-whisper on first use.
The Cosmos-Reason2-2B GGUF VLM files are NOT downloaded here; see
docs/Web-Vision-Chat-Documentation.md for the expected paths:
  ~/models/Cosmos-Reason2-2B-GGUF/Cosmos-Reason2-2B-Q4_K_M.gguf
  ~/models/Cosmos-Reason2-2B-GGUF/mmproj-Cosmos-Reason2-2B-F16.gguf
"""

import os
import tempfile
import urllib.request
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MODELS_DIR = Path(os.path.expanduser(os.environ.get("GOLOVA_MODELS_DIR", str(REPO / "models"))))
CT2_REPO = "sankity/opus-mt-en-ru-ct2-int8"
CT2_DIR = Path(os.path.expanduser(os.environ.get("CT2_EN_RU_DIR", "~/models/ct2/opus-mt-en-ru")))
VOICE = os.environ.get("PIPER_VOICE", "ru_RU-dmitri-medium")
PIPER_BASE = "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0"
PIPER_MAIN = "https://huggingface.co/rhasspy/piper-voices/resolve/main"
PIPER_VOICES = ["ru_RU-dmitri-medium", "ru_RU-denis-medium", "ru_RU-ruslan-medium"]
PIPER_VOICE_URLS = {
    "ru_RU-dmitri-medium": PIPER_BASE + "/ru/ru_RU/dmitri/medium/ru_RU-dmitri-medium",
    "ru_RU-denis-medium": PIPER_MAIN + "/ru/ru_RU/denis/medium/ru_RU-denis-medium",
    "ru_RU-ruslan-medium": PIPER_MAIN + "/ru/ru_RU/ruslan/medium/ru_RU-ruslan-medium",
}

ULTRAFACE_URL = (
    "https://huggingface.co/Arm/ultraface-rfb-320-onnx-raspberry/resolve/main/"
    "ultraface-rfb-320_raspberry_onnx_original.onnx"
)
INSIGHTFACE_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_sc.zip"
INSIGHTFACE_MEMBER = "w600k_mbf.onnx"
WESPEAKER_URL = (
    "https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34/resolve/main/"
    "voxceleb_resnet34.onnx"
)


def _download(url: str, dst: Path, label: str) -> None:
    if dst.exists() and dst.stat().st_size > 0:
        print(f"{label} already present: {dst}")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {label}: {url}")
    tmp = dst.with_suffix(dst.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dst)
    print(f"  saved {dst} ({dst.stat().st_size} bytes)")


def download_ct2():
    if (CT2_DIR / "model.bin").exists():
        print(f"CT2 model already present: {CT2_DIR}")
        return
    from huggingface_hub import snapshot_download
    CT2_DIR.mkdir(parents=True, exist_ok=True)
    snapshot_download(CT2_REPO, local_dir=str(CT2_DIR))
    print(f"Downloaded CT2 en->ru model ({CT2_REPO}) to {CT2_DIR}")


def download_voice(voice=None, voices_dir=None, fetch=None):
    """Fetch configured Piper voices (dmitri + denis + ruslan by default).

    Missing/failed downloads are logged and skipped so an existing voice keeps
    working; .onnx stays gitignored while .onnx.json is committed like dmitri's.
    """
    target_dir = Path(voices_dir) if voices_dir is not None else (REPO / "voices")
    target_dir.mkdir(parents=True, exist_ok=True)
    voices = [voice] if voice else list(PIPER_VOICES)
    env_voice = (os.environ.get("PIPER_VOICE", "") or "").strip()
    if not voice and env_voice and env_voice not in voices:
        voices.append(env_voice)
    do_fetch = fetch or urllib.request.urlretrieve
    ok = True
    for vid in voices:
        base = PIPER_VOICE_URLS.get(vid)
        if not base:
            try:
                locale, name, quality = vid.split("-", 2)
                lang = locale.split("_")[0]
                base = f"{PIPER_BASE}/{lang}/{locale}/{name}/{quality}/{vid}"
            except ValueError:
                print(f"Voice {vid!r}: invalid voice id; skipping", flush=True)
                ok = False
                continue
        for ext in (".onnx", ".onnx.json"):
            dst = target_dir / f"{vid}{ext}"
            if dst.exists() and dst.stat().st_size > 0:
                print(f"Voice file already present: {dst}")
                continue
            url = base + ext
            print(f"Downloading {url}", flush=True)
            try:
                do_fetch(url, dst)
                if not dst.exists() or dst.stat().st_size <= 0:
                    raise RuntimeError("empty downloaded file")
                print(f"  saved {dst} ({dst.stat().st_size} bytes)", flush=True)
            except Exception as exc:
                print(f"Voice download failed for {vid}{ext}: {exc}; keeping existing voices", flush=True)
                ok = False
    return ok


def download_face_models():
    face_dir = MODELS_DIR / "face"
    _download(ULTRAFACE_URL, face_dir / "version-RFB-320.onnx", "UltraFace RFB-320 detector")
    embedder = face_dir / "w600k_mbf.onnx"
    if embedder.exists() and embedder.stat().st_size > 0:
        print(f"InsightFace w600k_mbf embedder already present: {embedder}")
        return
    face_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="golova_buffalo_") as tmp:
        zip_path = Path(tmp) / "buffalo_sc.zip"
        print(f"Downloading InsightFace buffalo_sc pack: {INSIGHTFACE_URL}")
        urllib.request.urlretrieve(INSIGHTFACE_URL, zip_path)
        with zipfile.ZipFile(zip_path) as zf:
            with zf.open(INSIGHTFACE_MEMBER) as src, open(embedder, "wb") as dst:
                dst.write(src.read())
    print(f"  extracted {embedder} ({embedder.stat().st_size} bytes)")


def download_voice_embedder():
    dst = MODELS_DIR / "voice" / "wespeaker_resnet34.onnx"
    _download(WESPEAKER_URL, dst, "WeSpeaker ResNet34 voice embedder")


def download_a2_models():
    download_face_models()
    download_voice_embedder()


if __name__ == "__main__":
    download_ct2()
    download_voice()
    download_a2_models()
