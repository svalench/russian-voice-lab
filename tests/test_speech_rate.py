from contextlib import nullcontext
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from voice_lab.engine import run_turn
from voice_lab.session import Session
from voice_lab.silero import SileroVoice
from voice_lab.speech_rate import speech_rate_command, speech_rate_status


@pytest.mark.parametrize("text,current,expected", [
    ("Говори медленнее, пожалуйста.", "normal", "slow"),
    ("Можешь говорить чуть быстрее?", "slow", "normal"),
    ("Говори быстрее", "normal", "fast"),
    ("Говори быстрее", "fast", "fast"),
    ("Переключись на медленный темп", "fast", "slow"),
    ("Включи нормальный режим", "slow", "normal"),
    ("Давай говори медленно", "normal", "slow"),
    ("Говори в обычном темпе", "fast", "normal"),
    ("Ты можешь еще быстрее говорить.", "normal", "fast"),
    ("И можешь еще быстрее говорить.", "fast", "fast"),
    ("Самый медленный режим.", "fast", "slow"),
    ("еще медленнее включить.", "normal", "slow"),
    ("Регулируется включим медленный темп.", "normal", "slow"),
    ("Почему ты говоришь быстро?", "normal", None),
    ("Не говори быстро", "normal", None),
    ("Расскажи быстрее про откатные ворота", "normal", None),
    ("Нормально.", "fast", None),
])
def test_explicit_voice_commands_and_ordinary_questions(text, current, expected):
    assert speech_rate_command(text, current) == expected


def test_current_tempo_question_is_not_a_command_to_change_it():
    assert speech_rate_status("А сейчас медленно говоришь.")
    assert speech_rate_status("Какая сейчас скорость речи?")
    assert speech_rate_command("А сейчас медленно говоришь.", "fast") is None
    assert not speech_rate_status("Почему ты говоришь быстро?")


def test_native_ssml_tempo_keeps_brand_stress_and_escapes_text():
    calls = []
    class Audio:
        def detach(self): return self
        def cpu(self): return self
        def numpy(self): return np.zeros(480, dtype=np.float32)
    voice = SileroVoice.__new__(SileroVoice)
    voice.voices = ["Ксения"]
    voice.torch = SimpleNamespace(inference_mode=nullcontext)
    voice.model = SimpleNamespace(apply_tts=lambda **kwargs: calls.append(kwargs) or Audio())
    voice.synthesize("АЛЮТЕХ <test> &", "Ксения", speech_rate="slow")
    assert calls[0]["ssml_text"] == '<speak><prosody rate="slow">алют+ех &lt;test&gt; &amp;</prosody></speak>'
    assert calls[0]["put_accent"] is True


def test_voice_command_changes_tempo_before_audio_without_model_call():
    events, rates = [], []
    class Engine:
        tts_backend = "silero"
        def transcribe(self, audio, cancel): return "Переключись на быстрый темп"
        def respond(self, *args, **kwargs): raise AssertionError("Tempo command called LLM")
        def speak(self, text, voice, cancel, speech_rate="normal"):
            rates.append(speech_rate)
            yield np.zeros(1600, dtype=np.float32), 16000
        def clear_cache(self): pass
    run_turn(Engine(), np.zeros(16000), [], "", "Ксения", Event(), events.append)
    assert rates == ["fast"]
    assert next(e for e in events if e["type"] == "speech_rate")["value"] == "fast"
    assert next(e for e in events if e["type"] == "metrics")["response_origin"] == "speech_control"
    assert [e["type"] for e in events].index("speech_rate") < [e["type"] for e in events].index("audio")


@pytest.mark.asyncio
async def test_tempo_belongs_to_session_and_control_does_not_interrupt_turn():
    sent = []
    class Socket:
        async def send_json(self, event): sent.append(event)
    engine = SimpleNamespace(tts_backend="silero", voices=["Ксения"])
    first, second = Session(Socket(), engine, None), Session(Socket(), engine, None)
    await first.handle({"type":"set_speech_rate", "value":"slow"})
    assert first.speech_rate == "slow" and second.speech_rate == "normal"
    assert first.turn_id == 0 and not first.cancel.is_set()
    assert sent[-1]["value"] == "slow"
