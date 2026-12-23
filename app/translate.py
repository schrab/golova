# SPDX-FileCopyrightText: Copyright (c) 2023-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""English -> Russian translation via CTranslate2 MarianMT (opus-mt-en-ru).

In-process, lazy-loaded, single direction. Used by the audio chat's
"translation sandwich" to turn the English VLM answer into Russian.

Notes:
- Community CT2 conversion (sankity/opus-mt-en-ru-ct2-int8) ships source.spm
  and target.spm; source uses source.spm, target uses target.spm.
- The model config has add_source_eos=false, so we append "</s>" to the
  source tokens manually. Without it decoding degenerates into repetition.
- Model directory can be overridden with CT2_EN_RU_DIR.
"""

import os
import re
import threading
from pathlib import Path

DEFAULT_MODEL_DIR = "~/models/ct2/opus-mt-en-ru"

_LOCK = threading.Lock()
_TRANSLATOR = None
_SOURCE_SPM = None
_TARGET_SPM = None

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?…])[\s\n]+")


def _model_dir() -> Path:
    return Path(os.path.expanduser(os.getenv("CT2_EN_RU_DIR", DEFAULT_MODEL_DIR)))


def _ensure_loaded():
    global _TRANSLATOR, _SOURCE_SPM, _TARGET_SPM
    if _TRANSLATOR is not None:
        return
    with _LOCK:
        if _TRANSLATOR is not None:
            return
        import ctranslate2
        import sentencepiece

        d = _model_dir()
        if not (d / "model.bin").exists():
            raise FileNotFoundError(f"CT2 en->ru model not found in {d}")
        intra = int(os.getenv("CT2_INTRA_THREADS", "2"))
        tr = ctranslate2.Translator(
            str(d), device="cpu", compute_type="int8", intra_threads=intra
        )
        src = sentencepiece.SentencePieceProcessor(model_file=str(d / "source.spm"))
        tgt = sentencepiece.SentencePieceProcessor(model_file=str(d / "target.spm"))
        _TRANSLATOR, _SOURCE_SPM, _TARGET_SPM = tr, src, tgt


def _split_sentences(text: str):
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(text) if p.strip()]
    return parts or [text.strip()]


def tr_en2ru(text: str) -> str:
    """Translate English text to Russian. Raises on load/decoding error."""
    text = (text or "").strip()
    if not text:
        return ""
    _ensure_loaded()
    sentences = _split_sentences(text[:2000])
    results = []
    with _LOCK:
        for sentence in sentences:
            tokens = _SOURCE_SPM.encode(sentence, out_type=str) + ["</s>"]
            max_len = max(48, min(384, len(tokens) * 3 + 16))
            out = _TRANSLATOR.translate_batch(
                [tokens], beam_size=2, max_decoding_length=max_len
            )[0].hypotheses[0]
            results.append(_TARGET_SPM.decode(out).strip())
    return " ".join(r for r in results if r)


def tr_en2ru_safe(text: str) -> str:
    """Translate EN->RU, degrading to the original text on any failure."""
    try:
        translated = tr_en2ru(text)
        return translated or text
    except Exception as e:
        print(f"[trans] en2ru failed: {e}; passing through raw text")
        return text
