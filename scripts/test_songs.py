#!/usr/bin/env python3
"""Tests for Chimera song templates (v2 verses), melody generation and terminal tool loop."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.songs import (  # noqa: E402
    _detect_verses,
    _fit_notes,
    _normalize_wav_peak,
    _parse_mismatch,
    _render_timeout,
    build_template_song,
    cleanup_render,
    count_ru_vowels,
    generate_notes,
    load_song_templates,
    prepare_sing_terminal,
    select_template,
)
from app.tools import TOOLS, infer_forced_tool, is_meta_self_intent, is_sing_intent, run_tool_loop  # noqa: E402

A = chr(0x301)


def _words(text):
    cleaned = text.replace(",", " ").replace(".", " ").replace("!", " ")
    return [w for w in cleaned.split() if any(c.isalpha() for c in w)]


def test_templates_load():
    templates = load_song_templates()
    assert len(templates) == 3, templates
    assert {t.mood for t in templates} == {"sad", "happy", "weird"}
    kws = [k for t in templates for k in t.keywords]
    assert len(kws) == len(set(kws)), kws
    for t in templates:
        for chord in t.chord_progression:
            assert chord in t.chord_tones, (t.id, chord)
        assert len(t.verses) == 3, (t.id, len(t.verses))
        assert int(t.verse_rest[0]) == 0 and float(t.verse_rest[1]) > 0, t.verse_rest
        for vi, verse in enumerate(t.verses):
            sounding = sum(1 for m, _d in verse.notes if m > 0)
            assert sounding == count_ru_vowels(verse.lyrics), (t.id, vi, sounding, verse.lyrics)
        assert t.lyrics_fallback == t.verses[0].lyrics
        assert t.notes_fallback == t.verses[0].notes
    print("ok test_templates_load")


def test_lyrics_not_silly():
    for t in load_song_templates():
        full = " ".join(v.lyrics for v in t.verses).lower()
        assert "тра-ля" not in full and "ля-ля" not in full, (t.id, full[:120])
        for v in t.verses:
            assert len(_words(v.lyrics)) >= 6, (t.id, v.lyrics)
    print("ok test_lyrics_not_silly")


def test_golova_not_mandatory():
    for t in load_song_templates():
        full = " ".join(v.lyrics for v in t.verses).lower()
        assert full.count("голова") <= 1, (t.id, full[:160])
    print("ok test_golova_not_mandatory")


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


def test_verses_concat():
    sad = [t for t in load_song_templates() if t.mood == "sad"][0]
    lyrics1, notes1, used1 = build_template_song(sad, 1)
    assert used1 == 1 and lyrics1 == sad.verses[0].lyrics
    assert len(notes1) == len(sad.verses[0].notes)
    lyrics2, notes2, used2 = build_template_song(sad, 2)
    assert used2 == 2 and "\n\n" in lyrics2
    rests2 = [i for i, n in enumerate(notes2) if n[0] == 0]
    assert rests2 == [len(sad.verses[0].notes)], rests2
    assert notes2[-1][1] == 2.0
    _lyrics3, notes3, used3 = build_template_song(sad, 3)
    assert used3 == 3
    assert len([n for n in notes3 if n[0] == 0]) == 2
    assert notes3[-1][1] == 2.0
    print("ok test_verses_concat")


def test_announcement_by_verses():
    cases = [(1, "грустную песню", None), (2, "из двух куплетов", "куплетов"), (3, "из трёх куплетов", "куплетов")]
    for verses, needle, absent in cases:
        term = prepare_sing_terminal({"mood": "sad", "verses": verses}, transcript="")
        ann = term["announcement"]
        assert needle in ann, (verses, ann)
        if verses == 1:
            assert "куплетов" not in ann, ann
        assert term["verses"] == verses, term
        assert "Голова" in ann and (" я " not in (" " + ann.lower() + " ")), ann
        cleanup_render(term.get("render_holder"))
    print("ok test_announcement_by_verses")


def test_custom_lyrics_single_verse():
    custom = "Мой кот сидит на крыше дома"
    term = prepare_sing_terminal({"lyrics": custom, "verses": 3, "mood": "happy"}, transcript="сочини песню про кота")
    assert term["lyrics"] == custom, term
    assert term["verses"] == 1, term
    assert "куплетов" not in term["announcement"], term["announcement"]
    cleanup_render(term.get("render_holder"))
    print("ok test_custom_lyrics_single_verse")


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


def test_forced_sing_intent():
    assert is_sing_intent("спой песенку")
    assert is_sing_intent("спой про то, что видишь")
    assert infer_forced_tool("спой песенку") == "sing_song"
    assert is_meta_self_intent("что ты умеешь")
    assert not is_sing_intent("какое сегодня число")
    assert _detect_verses("спой песню из трёх куплетов") == 3
    assert _detect_verses("спой песню из двух куплетов") == 2
    assert _detect_verses("спой длинную песню") == 3
    assert _detect_verses("спой песенку") == 1
    print("ok test_forced_sing_intent")


def test_render_longer_timeout():
    assert _render_timeout(3, env_val=None) == 105.0
    assert _render_timeout(1, env_val=None) == 55.0
    assert _render_timeout(3, env_val="90") == 90.0
    print("ok test_render_longer_timeout")


def test_tool_description_updated():
    sing = [t for t in TOOLS if t["function"]["name"] == "sing_song"][0]["function"]
    desc = sing["description"]
    assert "сочинить" in desc, desc
    assert "не сочиняй длинный текст" not in desc, desc
    props = sing["parameters"]["properties"]
    assert props["verses"]["minimum"] == 1 and props["verses"]["maximum"] == 3, props
    print("ok test_tool_description_updated")


def test_normalize_peak():
    import tempfile
    import wave as _wave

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


if __name__ == "__main__":
    test_templates_load()
    test_lyrics_not_silly()
    test_golova_not_mandatory()
    test_vowel_count()
    test_select_template()
    test_generate_notes()
    test_verses_concat()
    test_announcement_by_verses()
    test_custom_lyrics_single_verse()
    test_terminal_tool()
    test_render_mismatch_helpers()
    test_forced_sing_intent()
    test_render_longer_timeout()
    test_tool_description_updated()
    test_normalize_peak()
    print("ALL_SONG_TESTS_OK")
