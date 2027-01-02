#!/usr/bin/env python3
"""Tests for Chimera song templates, melody generation and terminal tool loop."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.songs import (  # noqa: E402
    _fit_notes, _normalize_wav_peak, _parse_mismatch, count_ru_vowels, generate_notes,
    load_song_templates, prepare_sing_terminal, select_template, cleanup_render,
)
from app.tools import infer_forced_tool, is_meta_self_intent, is_sing_intent, run_tool_loop  # noqa: E402

A = chr(0x301)


def test_templates_load():
    templates = load_song_templates()
    assert len(templates) == 3, templates
    assert {t.mood for t in templates} == {"sad", "happy", "weird"}
    kws = [k for t in templates for k in t.keywords]
    assert len(kws) == len(set(kws)), kws
    for t in templates:
        for chord in t.chord_progression:
            assert chord in t.chord_tones, (t.id, chord)
        sounding = sum(1 for m, _d in t.notes_fallback if m > 0)
        assert sounding == count_ru_vowels(t.lyrics_fallback), (t.id, sounding)
    print("ok test_templates_load")


def test_vowel_count():
    assert count_ru_vowels("Вы" + A + "йду") == 2
    assert count_ru_vowels("конём") == 2
    assert count_ru_vowels("Тра-ля-ля" + A) == 3
    assert count_ru_vowels("голова" + A) == 3
    print("ok test_vowel_count")


def test_select_template():
    templates = load_song_templates()
    assert select_template("что-нибудь", "happy", templates).mood == "happy"
    assert select_template("спой грустную песню", None, templates).mood == "sad"
    assert select_template("спой весёлую", None, templates).mood == "happy"
    assert select_template("x", None, templates) in templates
    print("ok test_select_template")


def test_generate_notes():
    templates = load_song_templates()
    sad = [t for t in templates if t.mood == "sad"][0]
    notes = generate_notes("мама мыла раму чисто", sad)
    assert len(notes) == 8, notes
    tones = {m for v in sad.chord_tones.values() for m in v}
    assert all(m in tones for m, _d in notes), notes
    assert notes[-1][1] == 2.0 and all(d == 1.0 for _m, d in notes[:-1]), notes
    print("ok test_generate_notes")


def test_announcement():
    term = prepare_sing_terminal({}, transcript="спой песню про кота")
    ann = term["announcement"]
    assert "Голова" in ann, ann
    assert " я " not in (" " + ann.lower() + " "), ann
    assert "песню" in ann, ann
    cleanup_render(term.get("render_holder"))
    print("ok test_announcement:", ann)


def test_terminal_tool():
    calls = {"stream": 0}
    def fake_stream(messages, tools):
        calls["stream"] += 1
        yield "", {"tool_calls": [{"id": "c1", "type": "function", "function": {"name": "sing_song", "arguments": "{}"}}]}
    def fake_exec(name, args):
        assert name == "sing_song"
        return {"terminal": True, "announcement": "Сейчас Голова исполнит песню.", "history_text": "{}", "mood": "sad", "lyrics": "x"}
    messages = [{"role": "user", "content": "спой песенку"}]
    final_text, meta, records = run_tool_loop(fake_stream, messages, [{"type": "function", "function": {"name": "sing_song"}}], fake_exec)
    assert calls["stream"] == 1, calls
    assert final_text == "", final_text
    assert meta.get("terminal_tool", {}).get("announcement"), meta
    assert messages[-1]["role"] == "tool", messages
    assert records and records[0]["name"] == "sing_song", records
    print("ok test_terminal_tool")


def test_render_mismatch_helpers():
    assert _parse_mismatch("error: 12 syllables for 8 notes") == (12, 8)
    fitted = _fit_notes([[60, 1.0], [62, 1.0]], 4)
    assert len(fitted) == 4 and fitted[-1][1] == 2.0, fitted
    fitted2 = _fit_notes([[60, 1.0], [62, 1.0], [64, 1.0]], 2)
    assert len(fitted2) == 2 and fitted2[-1][1] == 2.0, fitted2
    print("ok test_render_mismatch_helpers")


def test_normalize_peak():
    import tempfile, wave as _wave
    import numpy as np

    path = str(Path(tempfile.mkdtemp()) / "tone.wav")
    data = (np.sin(np.linspace(0, 6, 4800)) * 0.25 * 32767).astype("<i2")
    with _wave.open(path, "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(48000); wf.writeframes(data.tobytes())
    gain = _normalize_wav_peak(path)
    assert gain > 3.0, gain
    with _wave.open(path, "rb") as wf:
        out = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2")
    assert len(out) == 4800, len(out)
    assert abs(int(np.max(np.abs(out.astype(np.int32)))) - round(0.99 * 32767)) <= 2, np.max(np.abs(out))
    print("ok test_normalize_peak")


def test_forced_sing_intent():
    assert is_sing_intent("спой песенку")
    assert is_sing_intent("спой про то, что видишь")
    assert infer_forced_tool("спой песенку") == "sing_song"
    assert is_meta_self_intent("что ты умеешь")
    assert not is_sing_intent("какое сегодня число")
    print("ok test_forced_sing_intent")


if __name__ == "__main__":
    test_templates_load()
    test_vowel_count()
    test_select_template()
    test_generate_notes()
    test_announcement()
    test_terminal_tool()
    test_render_mismatch_helpers()
    test_forced_sing_intent()
    test_normalize_peak()
    print("ALL_SONG_TESTS_OK")
