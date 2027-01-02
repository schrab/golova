# SPDX-FileCopyrightText: Copyright (c) 2023-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Song templates and Chimera rendering for the sing_song tool."""

from __future__ import annotations

import json
import os
import random
import shutil
import string
import subprocess
import threading
import time
import wave

import numpy as np
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CHIMERA_BIN = "/usr/local/bin/chimera"
_VOWELS = set("аеёиоуыэюяaeiou")
_THEME_STOPWORDS = {
    "спой", "спеть", "спойте", "напой", "напойте", "исполни", "исполнить",
    "песенку", "песенка", "песню", "песня", "песни", "песен", "поем", "пой",
    "пожалуйста", "давай", "ну", "голова", "грустную", "грустная", "грустный",
    "веселую", "веселая", "веселый", "странную", "странная", "странный",
    "про", "о", "об", "для", "мне", "нам", "себе", "только", "немножко", "чуть-чуть",
}


@dataclass(frozen=True)
class SongTemplate:
    id: str
    label: str
    mood: str
    bpm: float
    voice: str
    key: str
    chord_progression: tuple
    chord_tones: dict
    notes_fallback: tuple
    lyrics_fallback: str
    keywords: tuple
    description: str = ""
    label_accusative: str = ""


def count_ru_vowels(text: str) -> int:
    """Count RU/Latin vowels; combining acute (U+0301) and punctuation are ignored."""
    return sum(1 for ch in (text or "").lower() if ch in _VOWELS)


def default_templates_path() -> Path:
    env = (os.getenv("SONG_TEMPLATES_PATH", "") or "").strip()
    if env:
        p = Path(env).expanduser()
        return p if p.is_absolute() else REPO_ROOT / p
    return REPO_ROOT / "config" / "song_templates.json"


def load_song_templates(path=None) -> list:
    p = Path(path) if path else default_templates_path()
    data = json.loads(p.read_text(encoding="utf-8"))
    if data.get("schema_version") != 1:
        raise ValueError(f"{p}: schema_version must be 1")
    raw_templates = data.get("templates") or []
    if not raw_templates:
        raise ValueError(f"{p}: no templates")
    templates = []
    seen_ids = set()
    seen_keywords = set()
    for raw in raw_templates:
        tpl = SongTemplate(
            id=str(raw["id"]), label=str(raw.get("label") or raw["id"]),
            mood=str(raw["mood"]), bpm=float(raw["bpm"]), voice=str(raw.get("voice") or "male"),
            key=str(raw.get("key") or ""),
            chord_progression=tuple(str(c) for c in raw.get("chord_progression") or ()),
            chord_tones={str(k): tuple(int(x) for x in v) for k, v in (raw.get("chord_tones") or {}).items()},
            notes_fallback=tuple((int(n[0]), float(n[1])) for n in raw.get("notes_fallback") or ()),
            lyrics_fallback=str(raw.get("lyrics_fallback") or ""),
            keywords=tuple(str(k) for k in raw.get("keywords") or ()),
            description=str(raw.get("description") or ""),
            label_accusative=str(raw.get("label_accusative") or raw.get("label") or raw["id"]),
        )
        if tpl.id in seen_ids:
            raise ValueError(f"duplicate template id: {tpl.id}")
        seen_ids.add(tpl.id)
        if tpl.mood not in ("sad", "happy", "weird"):
            raise ValueError(f"template {tpl.id}: bad mood {tpl.mood!r}")
        for chord in tpl.chord_progression:
            if chord not in tpl.chord_tones:
                raise ValueError(f"template {tpl.id}: chord {chord!r} missing from chord_tones")
        sounding = sum(1 for midi, _dur in tpl.notes_fallback if midi > 0)
        vowels = count_ru_vowels(tpl.lyrics_fallback)
        if vowels != sounding:
            raise ValueError(f"template {tpl.id}: lyrics_fallback has {vowels} vowels but {sounding} sounding notes")
        for kw in tpl.keywords:
            key = kw.lower().replace("ё", "е")
            if key in seen_keywords:
                raise ValueError(f"keyword repeated across templates: {kw!r}")
            seen_keywords.add(key)
        templates.append(tpl)
    return templates


def select_template(request: str, mood: Optional[str], templates) -> SongTemplate:
    if mood:
        m = str(mood).strip().lower()
        for tpl in templates:
            if m in (tpl.mood, tpl.id):
                return tpl
    req = (request or "").lower().replace("ё", "е")
    for tpl in templates:
        for kw in tpl.keywords:
            if kw.lower().replace("ё", "е") in req:
                return tpl
    return random.choice(list(templates))


def clean_lyrics(text: str) -> str:
    table = {ord(c): None for c in "*_`#>"}
    cleaned = (text or "").translate(table)
    return " ".join(cleaned.split()).strip().strip("«»\"'")


def generate_notes(lyrics: str, tpl: SongTemplate) -> list:
    n = count_ru_vowels(lyrics)
    if n <= 0:
        return []
    progression = list(tpl.chord_progression) or [next(iter(tpl.chord_tones), "C")]
    notes: list = []
    prev = None
    seq = [0]
    for i in range(n):
        chord = progression[(i // 4) % len(progression)]
        tones = sorted(tpl.chord_tones.get(chord) or (60,))
        if i % 4 == 0:
            base = min(range(len(tones)), key=lambda j: abs(tones[j] - (prev if prev is not None else tones[0])))
            if len(tones) == 1:
                seq = [0, 0, 0, 0]
            elif len(tones) == 2:
                seq = [base, 1 - base, base, 1 - base]
            else:
                seq = [base, min(base + 1, len(tones) - 1), min(base + 2, len(tones) - 1), min(base + 1, len(tones) - 1)]
        midi = int(tones[seq[i % 4]])
        notes.append([midi, 2.0 if i == n - 1 else 1.0])
        prev = midi
    return notes


def extract_theme(transcript: str) -> str:
    punct = string.punctuation + "«»—–…"
    table = {ord(c): " " for c in punct}
    cleaned = (transcript or "").translate(table).lower().replace("ё", "е")
    words = [w for w in cleaned.split() if w not in _THEME_STOPWORDS]
    return " ".join(words[:4]).strip()


def chimera_bin() -> str:
    return (os.getenv("CHIMERA_BIN", "") or "").strip() or DEFAULT_CHIMERA_BIN


def _normalize_wav_peak(path, target_peak: float = 0.99, max_gain: float = 8.0) -> float:
    """Scale a mono int16 WAV so its peak hits target_peak (full-scale), capped gain. Returns applied gain."""
    with wave.open(str(path), "rb") as wf:
        params = wf.getparams()
        frames = wf.readframes(wf.getnframes())
    audio = np.frombuffer(frames, dtype=np.int16).astype(np.float64)
    if audio.size == 0:
        return 1.0
    peak = float(np.max(np.abs(audio)))
    if peak <= 0:
        return 1.0
    gain = min((target_peak * 32767.0) / peak, max_gain)
    if gain != 1.0:
        clamped = np.clip(np.round(audio * gain), -32768, 32767).astype(np.int16)
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(params.nchannels)
            wf.setsampwidth(params.sampwidth)
            wf.setframerate(params.framerate)
            wf.writeframes(clamped.tobytes())
    return float(gain)


def wav_duration(path) -> float:
    with wave.open(str(path), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate() or 48000
    return frames / float(rate)


def _fit_notes(notes, count: int) -> list:
    fitted = [[int(m), float(d)] for m, d in (notes or [])]
    fitted = [n for n in fitted] or [[60, 1.0]]
    for n in fitted:
        n[1] = 1.0
    if count <= 0:
        return fitted[:1]
    while len(fitted) < count:
        fitted.append([fitted[len(fitted) % len(fitted)][0], 1.0])
    fitted = fitted[:count]
    fitted[-1][1] = 2.0
    return fitted


def _parse_mismatch(text: str):
    toks = (text or "").split()
    for i, tok in enumerate(toks):
        if tok == "syllables" and i > 0:
            try:
                syll = int(toks[i - 1].strip(":,"))
            except ValueError:
                continue
            for j in range(i + 1, min(i + 5, len(toks))):
                if toks[j] == "notes":
                    try:
                        return syll, int(toks[j - 1].strip(":,"))
                    except ValueError:
                        return None
            return None
    return None


def start_render(lyrics: str, notes, *, bpm: float, voice: str, timeout: float = 60.0, on_start=None, on_finish=None) -> dict:
    base = Path("/tmp/golova_sing")
    base.mkdir(parents=True, exist_ok=True)
    out_dir = base / f"sing_{time.time_ns()}"
    out_dir.mkdir(parents=True, exist_ok=True)
    melody_path = out_dir / "melody.json"
    stem_path = out_dir / "song"
    holder: dict[str, Any] = {
        "out_dir": str(out_dir), "melody_path": str(melody_path),
        "wav_path": None, "duration_secs": 0.0, "error": None,
        "proc": None, "thread": None,
    }

    def _run_once(cur_notes):
        melody_path.write_text(json.dumps({"bpm": bpm, "lyrics": lyrics, "notes": cur_notes}, ensure_ascii=False), encoding="utf-8")
        proc = subprocess.Popen(
            [chimera_bin(), "render", "notes", str(melody_path), str(stem_path), voice],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        holder["proc"] = proc
        out, err = proc.communicate(timeout=timeout)
        return proc.returncode, (out or "") + (err or "")

    def _run():
        if on_start is not None:
            try:
                on_start()
            except Exception:
                pass
        try:
            cur_notes = [[int(m), float(d)] for m, d in notes]
            rc, output = _run_once(cur_notes)
            if rc != 0:
                parsed = _parse_mismatch(output)
                if parsed and parsed[0] != parsed[1]:
                    cur_notes = _fit_notes(cur_notes, parsed[0])
                    rc, output = _run_once(cur_notes)
            if rc != 0:
                holder["error"] = (output or "chimera render failed").strip()[-500:]
                return
            wav = out_dir / "song.wav"
            if not wav.is_file():
                holder["error"] = (output or "chimera produced no song.wav").strip()[-500:]
                return
            _normalize_wav_peak(wav)  # maximum volume: full-scale peak
            holder["wav_path"] = str(wav)
            holder["duration_secs"] = wav_duration(wav)
        except subprocess.TimeoutExpired:
            proc = holder.get("proc")
            if proc is not None:
                try:
                    proc.kill()
                except Exception:
                    pass
            holder["error"] = f"chimera render timed out after {timeout}s"
        except Exception as exc:
            holder["error"] = str(exc)
        finally:
            if on_finish is not None:
                try:
                    on_finish()
                except Exception:
                    pass

    thread = threading.Thread(target=_run, daemon=True, name="chimera-render")
    holder["thread"] = thread
    thread.start()
    return holder


def render_chimera(lyrics: str, notes, *, bpm: float, voice: str, timeout: float = 60.0):
    holder = start_render(lyrics, notes, bpm=bpm, voice=voice, timeout=timeout)
    holder["thread"].join(timeout=timeout + 5)
    if holder.get("error"):
        raise RuntimeError(holder["error"])
    if not holder.get("wav_path"):
        raise RuntimeError("chimera render produced no wav")
    return Path(holder["wav_path"]), float(holder["duration_secs"])


def cleanup_render(holder) -> None:
    try:
        out_dir = holder.get("out_dir") if isinstance(holder, dict) else holder
        if out_dir:
            shutil.rmtree(out_dir, ignore_errors=True)
    except Exception:
        pass


def prepare_sing_terminal(args: dict, transcript: str = "", on_render_start=None, on_render_done=None) -> dict:
    """Select template/lyrics, start the Chimera render in background, return terminal dict."""
    args = args if isinstance(args, dict) else {}
    templates = load_song_templates()
    mood_arg = str(args.get("mood") or "").strip().lower()
    if mood_arg not in ("sad", "happy", "weird"):
        mood_arg = None
    tpl = select_template(transcript or str(args.get("theme") or ""), mood_arg, templates)
    lyrics = ""
    notes: list = []
    raw_lyrics = str(args.get("lyrics") or "").strip()
    if raw_lyrics:
        cleaned = clean_lyrics(raw_lyrics)
        if cleaned and len(cleaned) <= 140 and 0 < count_ru_vowels(cleaned) <= 24:
            lyrics = cleaned
            notes = generate_notes(lyrics, tpl)
    if not lyrics:
        lyrics = tpl.lyrics_fallback
        notes = [[int(m), float(d)] for m, d in tpl.notes_fallback]
    theme = str(args.get("theme") or "").strip() or extract_theme(transcript)
    _label_acc = tpl.label_accusative or tpl.label
    announcement = f"Сейчас Голова исполнит {_label_acc} песню про {theme}." if theme else f"Сейчас Голова исполнит {_label_acc} песню."
    try:
        timeout = float(os.getenv("CHIMERA_TIMEOUT_SECS", "60"))
    except (TypeError, ValueError):
        timeout = 60.0
    try:
        holder = start_render(lyrics, notes, bpm=tpl.bpm, voice=tpl.voice, timeout=timeout, on_start=on_render_start, on_finish=on_render_done)
        thread = holder.get("thread")
    except Exception as exc:
        holder = {"error": str(exc), "thread": None, "proc": None, "out_dir": None}
        thread = None
    return {
        "terminal": True,
        "announcement": announcement,
        "mood": tpl.mood,
        "template_id": tpl.id,
        "lyrics": lyrics,
        "theme": theme,
        "render_holder": holder,
        "render_thread": thread,
        "render_error": holder.get("error"),
        "history_text": json.dumps({"ok": True, "sang": True, "mood": tpl.mood, "lyrics": lyrics, "duration_secs": 0}, ensure_ascii=False),
    }
