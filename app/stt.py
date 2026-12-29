# SPDX-FileCopyrightText: Copyright (c) 2023-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""STT — faster-whisper wrapper (CPU int8 default, optional CUDA float16).

Environment:
  STT_BACKEND    auto (default: tinyasr for ru, faster-whisper otherwise) | tinyasr | faster-whisper
  STT_DEVICE     cpu (default) | cuda
  STT_COMPUTE    auto (default: int8 on cpu, float16 on cuda) | int8 | float16 | ...
  STT_CUDA_SITE  isolated CUDA CTranslate2 site dir (default ~/golova-cuda/ct2)
  TINYASR_LIB / TINYASR_MODEL_DIR / TINYASR_MODEL_FILE / TINYASR_VAD_FILE /
  TINYASR_PARA_FILE / TINYASR_BEAM / TINYASR_THREADS  tinyasr backend settings.
  tinyasr (Rust INT4 Zipformer C API via app/tinyasr.py) is used for direct
  Russian transcription; faster-whisper remains the fallback and is used for
  English and translation task="translate" (Cosmos sandwich).

Why a CUDA worker process: the CUDA-enabled CTranslate2 wheel for JetPack 7.2
(4.8.1+reachy.jp72.cu132.sm87) is built without the CPU backend, while the
main app keeps CPU CTranslate2 4.9.4 for the en->ru translator and CPU STT
fallback. For STT_DEVICE=cuda we therefore start a persistent worker
(app/stt_cuda_worker.py) with PYTHONPATH pointing at the isolated CUDA wheel.
Default stays CPU so a CUDA problem never breaks the voice pipeline.
"""

import base64
import json
import os
import select
import subprocess
import sys
import threading
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, Union
import numpy as np

DEFAULT_CUDA_SITE = "~/golova-cuda/ct2"
WORKER_SCRIPT = Path(__file__).with_name("stt_cuda_worker.py")


def resolve_stt_config(
    device: Optional[str] = None,
    compute_type: Optional[str] = None,
) -> Tuple[str, str]:
    """Resolve (device, compute_type) from arguments or STT_* environment."""
    dev = (device if device is not None else os.environ.get("STT_DEVICE", "cpu"))
    dev = (dev or "cpu").strip().lower()
    if dev not in ("cpu", "cuda"):
        print(f"[stt] unknown STT_DEVICE={dev!r}; using cpu")
        dev = "cpu"

    raw_comp = compute_type
    if raw_comp is None:
        env_comp = (os.environ.get("STT_COMPUTE") or "").strip().lower()
        legacy_comp = (os.environ.get("STT_COMPUTE_TYPE") or "").strip().lower()
        if env_comp and env_comp != "auto":
            raw_comp = env_comp
        elif legacy_comp:
            raw_comp = legacy_comp
        else:
            raw_comp = "auto"
    comp = (raw_comp or "auto").strip().lower()
    if comp == "auto":
        comp = "float16" if dev == "cuda" else "int8"
    return dev, comp


class STT:
    @staticmethod
    def resolve_backend(language: str, raw: Optional[str] = None) -> str:
        val = (raw if raw is not None else os.getenv("STT_BACKEND", "")).strip().lower()
        if val in ("", "auto"):
            return "tinyasr" if str(language or "").strip().lower().startswith("ru") else "faster-whisper"
        if val in ("tinyasr", "tiny-asr", "tiny_asr"):
            return "tinyasr"
        if val in ("faster-whisper", "whisper", "faster_whisper"):
            return "faster-whisper"
        print(f"[stt] unknown STT_BACKEND={val!r}; using faster-whisper")
        return "faster-whisper"

    def __init__(
        self,
        model: str = "base.en",
        device: Optional[str] = None,
        compute_type: Optional[str] = None,
        language: str = "en",
        beam_size: int = 1,
    ):
        self.model_name = model
        self.device, self.compute_type = resolve_stt_config(device, compute_type)
        self.language = language
        self.beam_size = beam_size
        self.backend = self.resolve_backend(language)
        self._tinyasr = None
        self._model = None
        self._worker: Optional[subprocess.Popen] = None
        self._worker_info: Dict[str, Any] = {}
        self._worker_lock = threading.Lock()

    # ── CUDA worker process (isolated CUDA CTranslate2 wheel) ──
    def _cuda_site(self) -> str:
        raw = os.getenv("STT_CUDA_SITE") or DEFAULT_CUDA_SITE
        return os.path.abspath(os.path.expanduser(raw))

    @staticmethod
    def _readline_timeout(stream, timeout: float) -> str:
        try:
            ready, _, _ = select.select([stream], [], [], timeout)
            if not ready:
                return ""
            return stream.readline()
        except Exception:
            return stream.readline()

    def _load_worker(self) -> bool:
        site = self._cuda_site()
        if not os.path.isdir(os.path.join(site, "ctranslate2")):
            print(f"[stt] CUDA CTranslate2 site not found at {site}")
            return False
        if not WORKER_SCRIPT.is_file():
            print(f"[stt] CUDA worker script missing: {WORKER_SCRIPT}")
            return False
        env = os.environ.copy()
        old_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = site + (os.pathsep + old_pp if old_pp else "")
        try:
            proc = subprocess.Popen(
                [sys.executable, str(WORKER_SCRIPT)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=None, text=True, bufsize=1, env=env,
            )
        except Exception as e:
            print(f"[stt] CUDA worker spawn failed: {e}")
            return False
        try:
            proc.stdin.write(json.dumps({
                "cmd": "init",
                "model": self.model_name,
                "device": "cuda",
                "compute_type": self.compute_type,
            }) + "\n")
            proc.stdin.flush()
            line = self._readline_timeout(proc.stdout, 180.0)
            if not line:
                raise RuntimeError("worker closed pipe during init")
            data = json.loads(line)
            if not data.get("ok"):
                raise RuntimeError(data.get("error") or "worker init failed")
        except Exception as e:
            print(f"[stt] CUDA worker init failed: {e}")
            try:
                proc.kill()
            except Exception:
                pass
            return False
        self._worker = proc
        self._worker_info = data
        self.device = "cuda"
        self.compute_type = data.get("compute_type", self.compute_type)
        return True

    def _kill_worker(self) -> None:
        proc, self._worker = self._worker, None
        self._worker_info = {}
        if proc is None:
            return
        try:
            if proc.poll() is None:
                try:
                    proc.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
                    proc.stdin.flush()
                    proc.wait(timeout=3)
                except Exception:
                    proc.kill()
                    proc.wait(timeout=3)
        except Exception:
            pass
        for stream in (proc.stdin, proc.stdout):
            try:
                stream.close()
            except Exception:
                pass

    def _load_local_cpu(self) -> bool:
        try:
            from faster_whisper import WhisperModel
            print("Falling back to CPU int8...")
            self._model = WhisperModel(self.model_name, device="cpu", compute_type="int8")
            self.device = "cpu"
            self.compute_type = "int8"
            return True
        except Exception as e:
            print(f"CPU fallback failed: {e}")
            return False

    def load(self) -> bool:
        if self.backend == "tinyasr":
            try:
                from app.tinyasr import TinyASR
                tasr = TinyASR(language=self.language)
                self._tinyasr = tasr
                self.device = "cpu"
                self.compute_type = "int4"
                print(
                    f"[stt] tinyasr v{tasr.version} loaded: model={os.path.basename(tasr.asr_path)} "
                    f"vad={os.path.basename(tasr.vad_path)} langs={','.join(tasr.languages)} "
                    f"beam={tasr.beam} threads={tasr.threads}",
                    flush=True,
                )
                return True
            except Exception as e:
                print(f"[stt] tinyasr unavailable ({e}); falling back to faster-whisper", flush=True)
                self.backend = "faster-whisper"
                self._tinyasr = None
        if self.device == "cuda":
            if self._load_worker():
                return True
            print("[stt] CUDA unavailable; falling back to CPU int8")
            return self._load_local_cpu()
        try:
            from faster_whisper import WhisperModel
            self._model = WhisperModel(
                self.model_name, device="cpu", compute_type=self.compute_type
            )
            return True
        except Exception as e:
            print(f"faster-whisper load error ({self.device}/{self.compute_type}): {e}")
            if self.compute_type != "int8":
                return self._load_local_cpu()
            return False

    def _transcribe_worker(
        self,
        audio: Union[np.ndarray, str],
        task: Optional[str] = None,
        language: Optional[str] = None,
    ) -> Dict[str, Any]:
        with self._worker_lock:
            proc = self._worker
            if proc is None or proc.poll() is not None:
                print("[stt] CUDA worker not running; restarting...")
                self._kill_worker()
                if not (self.device == "cuda" and self._load_worker()):
                    return {"text": "", "error": "CUDA worker not running"}
                proc = self._worker
            req: Dict[str, Any] = {
                "cmd": "transcribe",
                "language": language or self.language,
                "beam_size": self.beam_size,
            }
            if task:
                req["task"] = task
            if isinstance(audio, np.ndarray):
                arr = audio
                if arr.ndim > 1:
                    arr = arr.mean(axis=1)
                arr = arr.flatten().astype(np.float32)
                if arr.size and np.abs(arr).max() > 1.5:
                    arr = arr / 32768.0
                req["audio_f32_b64"] = base64.b64encode(arr.tobytes()).decode("ascii")
            else:
                req["audio_path"] = os.path.abspath(os.path.expanduser(str(audio)))
            try:
                proc.stdin.write(json.dumps(req) + "\n")
                proc.stdin.flush()
                line = self._readline_timeout(proc.stdout, 120.0)
                if not line:
                    raise RuntimeError("worker closed pipe")
                data = json.loads(line)
            except Exception as e:
                self._kill_worker()
                return {"text": "", "error": f"CUDA worker error: {e}"}
            if not data.get("ok"):
                return {"text": "", "error": data.get("error") or "CUDA worker transcription failed"}
            return {
                "text": data.get("text", ""),
                "language": data.get("language", ""),
                "duration": data.get("duration", 0.0),
            }

    def transcribe(
        self,
        audio: Union[np.ndarray, str],
        sample_rate: int = 16000,
        task: Optional[str] = None,
        language: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Transcribe audio. For multilingual models, task="translate" outputs English."""
        if self.backend == "tinyasr" and self._tinyasr is not None:
            if (task or "").strip().lower() == "translate":
                return {
                    "text": "",
                    "error": "tinyasr backend only transcribes; use STT_BACKEND=faster-whisper for task=translate",
                }
            try:
                res = self._tinyasr.transcribe(
                    audio, sample_rate=sample_rate, language=language or self.language
                )
                return res
            except Exception as e:
                return {"text": "", "error": f"tinyasr error: {e}"}
        if self._worker is not None:
            return self._transcribe_worker(audio, task=task, language=language)
        if self._model is None:
            return {"text": "", "error": "Model not loaded"}
        try:
            if isinstance(audio, np.ndarray):
                if audio.ndim > 1:
                    audio = audio.mean(axis=1)
                audio = audio.flatten().astype(np.float32)
                if audio.size and np.abs(audio).max() > 1.5:
                    audio = audio / 32768.0

            kwargs = dict(
                language=language or self.language,
                beam_size=self.beam_size,
                no_speech_threshold=float(os.getenv('STT_NO_SPEECH_THRESHOLD', '0.6')), log_prob_threshold=-1.0,
            )
            if task:
                kwargs["task"] = task
            segments, info = self._model.transcribe(audio, **kwargs)
            text = " ".join(s.text for s in segments).strip()
            return {"text": text, "language": info.language, "duration": info.duration}
        except Exception as e:
            return {"text": "", "error": str(e)}

    def get_info(self) -> Dict[str, Any]:
        if self.backend == "tinyasr" and self._tinyasr is not None:
            info: Dict[str, Any] = dict(self._tinyasr.info())
            info.update({
                "backend": "tinyasr",
                "device": self.device,
                "compute_type": self.compute_type,
                "worker_pid": None,
            })
            return info
        info = {
            "backend": "faster-whisper",
            "model": self.model_name,
            "device": self.device,
            "compute_type": self.compute_type,
            "worker_pid": self._worker.pid if self._worker else None,
        }
        info.update(self._worker_info)
        return info

    def health_check(self) -> bool:
        if self.backend == "tinyasr" and self._tinyasr is not None:
            return self._tinyasr._models is not None
        return self._model is not None or (self._worker is not None and self._worker.poll() is None)

    def unload(self):
        if self._tinyasr is not None:
            try:
                self._tinyasr.close()
            except Exception:
                pass
            self._tinyasr = None
        self._kill_worker()
        if self._model:
            del self._model
            self._model = None
