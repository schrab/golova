#!/usr/bin/env python3
"""Offline tests for streaming EN->RU translation + TTS pipeline (no models)."""

import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from app.streaming import SentenceStream, StreamingRuPipeline, sanitize_assistant_text  # noqa: E402


class FakeBroadcaster:
    def __init__(self):
        self.messages = []
        self._lock = threading.Lock()

    def send(self, msg):
        with self._lock:
            self.messages.append(dict(msg))

    def tokens(self):
        with self._lock:
            return [m["text"] for m in self.messages if m.get("type") == "token"]


class FakeTTS:
    def __init__(self, started=None):
        self.spoken = []
        self._lock = threading.Lock()
        self._started = started

    def speak(self, text):
        with self._lock:
            self.spoken.append(text)
        if self._started is not None:
            self._started.set()
        time.sleep(0.02)


def test_sentence_stream():
    s = SentenceStream()
    assert s.feed("Hel") == []
    assert s.feed("lo. Wor") == ["Hello."]
    assert s.feed("ld? Ok") == ["World?"]
    assert s.flush() == ["Ok"]
    assert s.flush() == []

    # Decimal points are not sentence boundaries; newlines are.
    s = SentenceStream()
    assert s.feed("Pi is 3.") == []
    assert s.feed("14 today. Next") == ["Pi is 3.14 today."]
    assert s.feed("\nLast line") == ["Next"]
    assert s.flush() == ["Last line"]


def test_pipeline_overlap_and_order():
    broadcaster = FakeBroadcaster()
    tts_started = threading.Event()
    tts = FakeTTS(started=tts_started)
    calls = []

    def translate(sentence):
        calls.append(sentence)
        return {
            "First sentence.": "Первое предложение.",
            "Second sentence?": "Второе предложение?",
        }[sentence]

    started = time.perf_counter()
    pipe = StreamingRuPipeline(
        broadcaster=broadcaster,
        translate_fn=translate,
        tts=tts,
        vlm_started=started,
    )
    try:
        pipe.feed("First sentence. ")
        # Translation and TTS must begin while the VLM stream is still open.
        assert tts_started.wait(2.0), "TTS did not start before stream finished"
        pipe.feed("Second sentence?")
        answer, translate_time, first_ru_time = pipe.finish_translation()
        pipe.wait_tts()
    finally:
        pipe.shutdown()

    assert calls == ["First sentence.", "Second sentence?"], calls
    assert answer == "Первое предложение. Второе предложение?", answer
    assert broadcaster.tokens() == [
        "Первое предложение.",
        " Второе предложение?",
    ], broadcaster.tokens()
    assert tts.spoken == [
        "Первое предложение.",
        "Второе предложение?",
    ], tts.spoken
    assert translate_time >= 0.0
    assert first_ru_time is not None and first_ru_time >= 0.0


def test_translate_fallback_and_shutdown():
    broadcaster = FakeBroadcaster()

    def broken_translate(sentence):
        raise RuntimeError("translator unavailable")

    pipe = StreamingRuPipeline(
        broadcaster=broadcaster,
        translate_fn=broken_translate,
        tts=None,
    )
    try:
        pipe.feed("Fallback works.")
        answer, _, _ = pipe.finish_translation()
    finally:
        pipe.shutdown()
    assert answer == "Fallback works.", answer
    assert broadcaster.tokens() == ["Fallback works."], broadcaster.tokens()

    # shutdown() without finish_translation() must still terminate workers.
    pipe2 = StreamingRuPipeline(
        broadcaster=FakeBroadcaster(),
        translate_fn=lambda s: s,
        tts=None,
    )
    pipe2.feed("Partial")
    pipe2.shutdown()
    assert not pipe2._translator_thread.is_alive()
    pipe2.shutdown()  # idempotent


def test_sanitize_assistant_text():
    # TTS-only cleanup: degree symbol -> spelled градуса/градусов.
    # No wording rewrites: the model generates the text itself.
    assert sanitize_assistant_text("55,7°C") == "55,7 градуса"
    assert sanitize_assistant_text("Температура 60.9°C.") == "Температура 60.9 градуса."
    assert sanitize_assistant_text("60°C") == "60 градусов"
    assert sanitize_assistant_text("1°C") == "1 градус"
    assert "Цельсия" not in sanitize_assistant_text("60°C")
    assert "°" not in sanitize_assistant_text("60°C и 21℃")
    assert sanitize_assistant_text("  Обычный ответ.  ") == "Обычный ответ."
    # Only first-person enforcement is rewritten (no preamble/tail stripping):
    assert sanitize_assistant_text("Сейчас 12:35. Голова не помнит.") == "Сейчас 12:35. Голова не помнит."
    assert sanitize_assistant_text("Я вижу стол") == "Я вижу стол"
    assert sanitize_assistant_text("я нахожусь здесь, я описываю кадр") == "я нахожусь здесь, я описываю кадр"
    assert sanitize_assistant_text("я не могу показать") == "я не могу показать"
    assert sanitize_assistant_text("я понимаю тебя") == "я понимаю тебя"
    assert sanitize_assistant_text("я не имею памяти") == "я не имею памяти"
    assert sanitize_assistant_text("я не описываю свои мысли") == "я не описываю свои мысли"
    assert sanitize_assistant_text("В моей памяти сейчас 43 персон.") == "В моей памяти сейчас 43 персон."
    assert sanitize_assistant_text("Меня зовут Голова") == "Меня зовут Голова"
    assert "нет данных" not in sanitize_assistant_text("После вызова инструмента, в котором нет данных, опишу кадр.")
    assert sanitize_assistant_text("Я не знаю, как тебя зовут.") == "Я не знаю, как тебя зовут."
    assert sanitize_assistant_text("Я не помню твоё имя") == "Я не помню твоё имя"
    assert sanitize_assistant_text("Я помню, что тебя зовут Александр") == "Я помню, что тебя зовут Александр"
    assert sanitize_assistant_text("Вот данные: 12:09") == "Вот данные: 12:09"
    # Think-tag leaks stripped; duplicated sentences collapsed.
    assert sanitize_assistant_text("Ответ.</think> Ещё.") == "Ответ. Ещё."
    assert sanitize_assistant_text("<think>рассуждение</think>Ответ.") == "Ответ."
    assert sanitize_assistant_text("Голова видит стол. Голова видит стол.") == "Голова видит стол."
    # Identity inversion + gender fallbacks.
    assert sanitize_assistant_text("Голову зовут Александр.") == "Тебя зовут Александр."
    assert sanitize_assistant_text("Голова зовут Александр.") == "Тебя зовут Александр."
    assert sanitize_assistant_text("Голова не знал") == "Голова не знала"
    assert sanitize_assistant_text("Ты зовут Александр.") == "Тебя зовут Александр."
    assert sanitize_assistant_text("Ты зовут Голова") == "Ты зовут Голова"
    assert sanitize_assistant_text("Меня зовут Виталий.") == "Голова."
    assert sanitize_assistant_text("Голова вижу стол") == "Голова видит стол"
    assert sanitize_assistant_text("Голова знаю это") == "Голова знает это"
    # Formal вы -> ты (common address forms).
    assert sanitize_assistant_text("Вы как дела?") == "ты как дела?"
    assert sanitize_assistant_text("вы спрашиваете") == "ты спрашиваешь"
    # Expanded leak phrases stripped as whole sentences; honest rules untouched.
    assert sanitize_assistant_text("В памяти нет информации о правилах. Вот правила: третье лицо.") == "Вот правила: третье лицо."
    assert sanitize_assistant_text("информация в памяти отсутствует. Ок.") == "Ок."
    assert sanitize_assistant_text("Мои правила: обращаться на ты.") == "Мои правила: обращаться на ты."
    # First-person case forms (P1):
    assert sanitize_assistant_text("у меня системный промпт") == "у меня системный промпт"
    assert sanitize_assistant_text("У меня есть вопрос") == "У меня есть вопрос"
    assert sanitize_assistant_text("сколько у него персонажей") == "сколько у него персонажей"
    assert sanitize_assistant_text("меня зовут Александр") == "Голова"  # targeted self-name-claim fallback
    assert sanitize_assistant_text("мой ответ") == "мой ответ"
    # Leak filter: status/reasoning sentences stripped, honest answers untouched.
    assert sanitize_assistant_text("В памяти нет данных о промпте. Вот правила: третье лицо.") == "Вот правила: третье лицо."
    assert sanitize_assistant_text("Пользователь спросил про время. Сейчас 12:00.") == "Сейчас 12:00."
    assert sanitize_assistant_text("Мои правила: обращаться на ты.") == "Мои правила: обращаться на ты."


def test_process_utterance_streaming_ru():
    import numpy as np
    import run_web_vision_chat_audio as chat

    class FakeSTT:
        def transcribe(self, audio, sample_rate=16000, task=None):
            return {"text": "What is on the table?", "duration": 1.2}

    class FakeCam:
        def read_live(self):
            return None

    class FakeLLM:
        system_prompt = "You are Golova."

        def generate_stream(self, question, system_prompt=None, images_b64=None):
            yield ("There is a red cup. ", {})
            time.sleep(0.01)
            yield ("It sits on the table.", {})

    translations = {
        "There is a red cup.": "Там красная чашка.",
        "It sits on the table.": "Она стоит на столе.",
    }
    original = chat.tr_en2ru_safe
    chat.tr_en2ru_safe = lambda s: translations[s]
    broadcaster = FakeBroadcaster()
    tts = FakeTTS()
    try:
        answer = chat.process_utterance(
            np.zeros(1600, dtype=np.float32),
            stt=FakeSTT(),
            llm=FakeLLM(),
            cam=FakeCam(),
            broadcaster=broadcaster,
            ru_mode=True,
            tts=tts,
            memory=None,
        )
    finally:
        chat.tr_en2ru_safe = original

    assert answer == "Там красная чашка. Она стоит на столе.", answer
    assert broadcaster.tokens() == [
        "Там красная чашка.",
        " Она стоит на столе.",
    ], broadcaster.tokens()
    done = [m for m in broadcaster.messages if m.get("type") == "done"][-1]
    assert done["en"] == "There is a red cup. It sits on the table.", done
    assert done["ru"] == answer, done
    assert done["first_ru_time"] is not None, done
    assert tts.spoken == [
        "Там красная чашка.",
        "Она стоит на столе.",
    ], tts.spoken


def test_process_utterance_direct_ru():
    import numpy as np
    import run_web_vision_chat_audio as chat

    class FakeSTT:
        def __init__(self):
            self.calls = []

        def transcribe(self, audio, sample_rate=16000, task=None, language=None):
            self.calls.append({"task": task, "language": language})
            return {"text": "Привет, что ты видишь?", "duration": 1.2}

    class FakeCam:
        def read_live(self):
            return None

    class FakeLLM:
        system_prompt = "Ты — любопытная говорящая голова."

        def __init__(self):
            self.few_shot = None

        def generate_stream(self, question, system_prompt=None, images_b64=None, few_shot=None):
            self.few_shot = few_shot
            yield ("На камере виден стол. ", {})
            time.sleep(0.01)
            yield ("На нём стоит чашка.", {})

    stt = FakeSTT()
    broadcaster = FakeBroadcaster()
    tts = FakeTTS()
    fake_llm = FakeLLM()
    answer = chat.process_utterance(
        np.zeros(1600, dtype=np.float32),
        stt=stt, llm=fake_llm, cam=FakeCam(), broadcaster=broadcaster,
        ru_mode=True, direct_ru=True, tts=tts, memory=None,
    )
    from app.memory import HOST_FEW_SHOT_RU
    assert fake_llm.few_shot == HOST_FEW_SHOT_RU, fake_llm.few_shot
    assert stt.calls == [{"task": "transcribe", "language": "ru"}], stt.calls
    transcript = [m for m in broadcaster.messages if m.get("type") == "transcript"]
    assert len(transcript) == 1
    assert transcript[0]["text"] == "Привет, что ты видишь?"
    assert "translated" not in transcript[0], transcript[0]
    assert answer == "На камере виден стол. На нём стоит чашка.", answer
    assert broadcaster.tokens() == ["На камере виден стол.", " На нём стоит чашка."], broadcaster.tokens()
    done = [m for m in broadcaster.messages if m.get("type") == "done"][-1]
    assert done["ru"] == answer, done
    assert done["en"] == "", done
    assert done["first_ru_time"] is not None, done
    assert tts.spoken == ["На камере виден стол.", "На нём стоит чашка."], tts.spoken


def main():
    tests = [
        test_sanitize_assistant_text,
        test_sentence_stream,
        test_pipeline_overlap_and_order,
        test_translate_fallback_and_shutdown,
        test_process_utterance_streaming_ru,
        test_process_utterance_direct_ru,
    ]
    for fn in tests:
        t0 = time.perf_counter()
        fn()
        print(f"PASS {fn.__name__} ({time.perf_counter() - t0:.2f}s)", flush=True)


if __name__ == "__main__":
    main()
