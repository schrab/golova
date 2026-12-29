# SPDX-FileCopyrightText: Copyright (c) 2023-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""tinyasr backend for Russian STT (Rust INT4 Zipformer via C API / ctypes).

Wraps /opt/tinyasr/libtinyasr.so built from https://github.com/dkaraush/tinyasr
(feature c-api).  Default model is en-ru-uk.tzf (Ru/En/Uk, ~37 MB unpacked) with
silero_vad.onnx and optional tinypar.tpar paragraph/punctuation model.
Audio: mono float32 at 16 kHz in [-1, 1]; whole-utterance file API
(tinyasr_file_new/push/finish/next), matching Golova's VAD utterance segments.
"""

from __future__ import annotations

import ctypes
import json
import os
import threading
import time
import wave
from ctypes import (
    POINTER,
    c_char_p,
    c_float,
    c_int,
    c_size_t,
    c_uint32,
    c_void_p,
    create_string_buffer,
)
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np

DEFAULT_LIB = "/opt/tinyasr/libtinyasr.so"
DEFAULT_MODEL_DIR = "~/models/tinyasr"
DEFAULT_MODEL_FILE = "en-ru-uk.tzf"
DEFAULT_VAD_FILE = "silero_vad.onnx"
DEFAULT_PARA_FILE = "tinypar.tpar"


class TinyASRUnavailable(RuntimeError):
    """Library or model files missing/corrupt, or ABI setup failed."""


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        return int(str(raw).strip())
    except ValueError:
        return default


def _resolve_path(value: str, base_dir: Path) -> str:
    p = os.path.expanduser(value.strip())
    if not os.path.isabs(p):
        p = str(base_dir / p)
    return os.path.abspath(p)


def _resample_linear(audio: np.ndarray, src_rate: int, dst_rate: int = 16000) -> np.ndarray:
    if src_rate == dst_rate or audio.size == 0:
        return audio.astype(np.float32, copy=False)
    n_out = max(1, int(round(audio.size * dst_rate / float(src_rate))))
    x_src = np.arange(audio.size, dtype=np.float64) / float(src_rate)
    x_dst = np.arange(n_out, dtype=np.float64) / float(dst_rate)
    return np.interp(x_dst, x_src, audio.astype(np.float64)).astype(np.float32)


def _read_wav(path: str) -> tuple[np.ndarray, int]:
    with wave.open(path, "rb") as wf:
        channels = wf.getnchannels()
        width = wf.getsampwidth()
        rate = wf.getframerate()
        n = wf.getnframes()
        raw = wf.readframes(n)
    if width == 2:
        a = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 4:
        a = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    elif width == 1:
        a = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise TinyASRUnavailable(f"unsupported WAV sample width: {width}")
    if channels > 1:
        a = a.reshape(-1, channels).mean(axis=1)
    return a.astype(np.float32), rate


class TinyASR:
    """ctypes wrapper around the tinyasr C API (libtinyasr.so)."""

    def __init__(
        self,
        lib_path: Optional[str] = None,
        model_dir: Optional[str] = None,
        model_file: Optional[str] = None,
        vad_file: Optional[str] = None,
        para_file: Optional[str] = None,
        language: str = "ru",
        beam: Optional[int] = None,
        threads: Optional[int] = None,
    ):
        self.lib_path = os.path.abspath(os.path.expanduser(
            lib_path or os.getenv("TINYASR_LIB", DEFAULT_LIB)
        ))
        raw_dir = model_dir or os.getenv("TINYASR_MODEL_DIR", DEFAULT_MODEL_DIR)
        self.model_dir = Path(os.path.abspath(os.path.expanduser(raw_dir)))
        self.model_file = os.path.basename(
            model_file or os.getenv("TINYASR_MODEL_FILE", DEFAULT_MODEL_FILE)
        )
        self.vad_file = os.path.basename(
            vad_file or os.getenv("TINYASR_VAD_FILE", DEFAULT_VAD_FILE)
        )
        raw_para = os.getenv("TINYASR_PARA_FILE", DEFAULT_PARA_FILE) if para_file is None else para_file
        self.para_file = os.path.basename(raw_para.strip()) if raw_para and str(raw_para).strip() else ""
        self.asr_path = _resolve_path(self.model_file, self.model_dir)
        self.vad_path = _resolve_path(self.vad_file, self.model_dir)
        self.para_path = _resolve_path(self.para_file, self.model_dir) if self.para_file else ""
        self.language = (language or os.getenv("TINYASR_LANG", "ru") or "ru").strip()
        self.beam = int(beam if beam is not None else _env_int("TINYASR_BEAM", 4))
        if self.beam <= 0:
            self.beam = 4
        self.threads = int(threads if threads is not None else _env_int("TINYASR_THREADS", 4))
        self._lock = threading.RLock()
        self._models: Optional[int] = None
        self._err = create_string_buffer(1024)
        self._lib = None
        self.version = 0
        self.languages: list[str] = []

        if not os.path.isfile(self.lib_path):
            raise TinyASRUnavailable(f"tinyasr library not found: {self.lib_path}")
        for label, p in (("model", self.asr_path), ("vad", self.vad_path)):
            if not os.path.isfile(p):
                raise TinyASRUnavailable(f"tinyasr {label} file not found: {p}")

        try:
            lib = ctypes.CDLL(self.lib_path)
        except Exception as exc:
            raise TinyASRUnavailable(f"cannot load {self.lib_path}: {exc}") from exc
        lib.tinyasr_version.restype = c_uint32
        lib.tinyasr_load_file.argtypes = [c_char_p, c_char_p, c_char_p, c_size_t]
        lib.tinyasr_load_file.restype = c_void_p
        lib.tinyasr_set_para_file.argtypes = [c_void_p, c_char_p, c_char_p, c_size_t]
        lib.tinyasr_set_para_file.restype = c_int
        lib.tinyasr_set_threads.argtypes = [c_void_p, c_uint32]
        lib.tinyasr_free.argtypes = [c_void_p]
        lib.tinyasr_lang_count.argtypes = [c_void_p]
        lib.tinyasr_lang_count.restype = c_uint32
        lib.tinyasr_lang.argtypes = [c_void_p, c_uint32]
        lib.tinyasr_lang.restype = c_char_p
        lib.tinyasr_file_new.argtypes = [c_void_p, c_char_p, c_uint32, c_char_p, c_size_t]
        lib.tinyasr_file_new.restype = c_void_p
        lib.tinyasr_file_push.argtypes = [c_void_p, POINTER(c_float), c_size_t]
        lib.tinyasr_file_finish.argtypes = [c_void_p]
        lib.tinyasr_file_next.argtypes = [c_void_p]
        lib.tinyasr_file_next.restype = c_char_p
        lib.tinyasr_file_free.argtypes = [c_void_p]
        self._lib = lib

        try:
            self.version = int(lib.tinyasr_version())
            models = lib.tinyasr_load_file(
                self.asr_path.encode("utf-8"),
                self.vad_path.encode("utf-8"),
                self._err,
                len(self._err),
            )
            if not models:
                raise TinyASRUnavailable(
                    f"tinyasr_load_file failed: {self._err.value.decode(errors='replace')}"
                )
            self._models = int(models)
            if self.threads > 0:
                lib.tinyasr_set_threads(c_void_p(self._models), self.threads)
            n_lang = int(lib.tinyasr_lang_count(c_void_p(self._models)))
            self.languages = [
                (lib.tinyasr_lang(c_void_p(self._models), i) or b"").decode("utf-8", "replace")
                for i in range(n_lang)
            ]
            if self.language.lower() not in {x.lower() for x in self.languages}:
                raise TinyASRUnavailable(
                    f"language {self.language!r} not in model languages {self.languages}"
                )
            if self.para_path and os.path.isfile(self.para_path):
                ok = lib.tinyasr_set_para_file(
                    c_void_p(self._models),
                    self.para_path.encode("utf-8"),
                    self._err,
                    len(self._err),
                )
                if not ok:
                    print(
                        f"[tinyasr] paragraph model failed to load ({self._err.value.decode(errors='replace')}); continuing without it",
                        flush=True,
                    )
            elif self.para_path:
                print(f"[tinyasr] paragraph model missing: {self.para_path}; continuing without it", flush=True)
        except Exception:
            if self._models and self._lib is not None:
                try:
                    self._lib.tinyasr_free(c_void_p(self._models))
                except Exception:
                    pass
            self._models = None
            raise

    def _prepare_audio(
        self, audio: Union[np.ndarray, str, os.PathLike], sample_rate: int
    ) -> tuple[np.ndarray, float]:
        if isinstance(audio, (str, os.PathLike)):
            arr, sr = _read_wav(os.path.expanduser(str(audio)))
        else:
            arr = np.asarray(audio)
            if arr.ndim > 1:
                arr = arr.mean(axis=1)
            arr = arr.reshape(-1).astype(np.float32)
            if arr.size and float(np.nanmax(np.abs(arr))) > 1.5:
                arr = arr / 32768.0
            sr = int(sample_rate or 16000)
        arr = np.nan_to_num(arr.astype(np.float32, copy=False), nan=0.0, posinf=1.0, neginf=-1.0)
        arr = _resample_linear(arr, sr, 16000)
        arr = np.clip(arr, -1.0, 1.0).astype(np.float32, copy=False)
        return np.ascontiguousarray(arr, dtype=np.float32), float(arr.size) / 16000.0

    def transcribe(
        self,
        audio: Union[np.ndarray, str, os.PathLike],
        sample_rate: int = 16000,
        language: Optional[str] = None,
        beam: Optional[int] = None,
    ) -> dict[str, Any]:
        if not self._models or self._lib is None:
            raise TinyASRUnavailable("tinyasr models are not loaded")
        lang = (language or self.language).strip() or self.language
        if lang.lower() not in {x.lower() for x in self.languages}:
            return {"text": "", "error": f"language {lang!r} not supported (have {self.languages})"}
        pcm, duration = self._prepare_audio(audio, sample_rate)
        if pcm.size == 0:
            return {"text": "", "language": lang, "duration": 0.0}
        b = int(beam if beam is not None else self.beam)
        if b <= 0:
            b = 4
        with self._lock:
            f = self._lib.tinyasr_file_new(
                c_void_p(self._models),
                lang.encode("utf-8"),
                c_uint32(b),
                self._err,
                len(self._err),
            )
            if not f:
                return {
                    "text": "",
                    "error": f"tinyasr_file_new failed: {self._err.value.decode(errors='replace')}",
                }
            t0 = time.perf_counter()
            try:
                self._lib.tinyasr_file_push(
                    c_void_p(f), pcm.ctypes.data_as(POINTER(c_float)), c_size_t(pcm.size)
                )
                self._lib.tinyasr_file_finish(c_void_p(f))
                texts: list[str] = []
                while True:
                    raw = self._lib.tinyasr_file_next(c_void_p(f))
                    if not raw:
                        break
                    try:
                        parts = json.loads(raw.decode("utf-8"))
                    except Exception:
                        continue
                    for part in parts or []:
                        if isinstance(part, dict):
                            t = str(part.get("text") or "").strip()
                            if t:
                                texts.append(t)
                elapsed = time.perf_counter() - t0
            except Exception as exc:
                return {"text": "", "error": f"tinyasr transcribe failed: {exc}"}
            finally:
                self._lib.tinyasr_file_free(c_void_p(f))
        return {
            "text": " ".join(texts).strip(),
            "language": lang,
            "duration": duration,
            "elapsed": elapsed,
        }

    def info(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "model": os.path.basename(self.asr_path),
            "model_path": self.asr_path,
            "vad": os.path.basename(self.vad_path),
            "para": os.path.basename(self.para_path) if self.para_path else None,
            "languages": list(self.languages),
            "beam": self.beam,
            "threads": self.threads,
        }

    def close(self) -> None:
        with self._lock:
            models, self._models = self._models, None
            if models and self._lib is not None:
                try:
                    self._lib.tinyasr_free(c_void_p(models))
                except Exception:
                    pass

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
