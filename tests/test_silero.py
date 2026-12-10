from threading import Event

import numpy as np
import pytest

from voice_lab.engine import Cancelled, MLXEngine
from voice_lab.silero import SileroVoice, prepare_silero_text


@pytest.mark.parametrize("name", ["АЛЮТЕХ", "Алютех", "алюТЕх", "ALUTECH", "alutech", "AlUtEcH"])
def test_brand_stress_is_applied_only_to_whole_word_for_speech(name):
    original = f"Здравствуйте! Это компания {name}."
    assert prepare_silero_text(original) == "Здравствуйте! Это компания алют+ех."
    assert original.endswith(name + ".")


def test_brand_rule_preserves_other_words_and_existing_stress():
    text = "+алюминий АЛЮТЕХОВСКИЙ superALUTECH ALUTECHpro алют+ех"
    assert prepare_silero_text(text) == text
    from voice_lab.lfm import normalize_speech
    assert normalize_speech("Это ALUTECH.") == "Это Алютех."
    assert "+" not in normalize_speech("Это ALUTECH.")


def test_silero_receives_explicit_brand_stress_with_automatic_accents_enabled():
    from contextlib import nullcontext
    from types import SimpleNamespace
    calls = []

    class Audio:
        def detach(self): return self
        def cpu(self): return self
        def numpy(self): return np.zeros(480, dtype=np.float32)

    synth = SileroVoice.__new__(SileroVoice)
    synth.voices = ["Ксения"]
    synth.torch = SimpleNamespace(inference_mode=nullcontext)
    synth.model = SimpleNamespace(apply_tts=lambda **kwargs: calls.append(kwargs) or Audio())
    synth.synthesize("Здравствуйте! Это компания ALUTECH.", "Ксения")
    assert calls[0]["text"] == "Здравствуйте! Это компания алют+ех."
    assert calls[0]["put_accent"] is True and calls[0]["put_yo"] is True


def test_silero_chunks_preserve_waveform_sample_rate_and_cancel():
    samples = np.linspace(-0.5, 0.5, 40000, dtype=np.float32)

    class Synthesizer:
        sample_rate = 48000

        def synthesize(self, text, voice):
            assert text == "Добрый день! Как ваши дела?"
            assert voice == "Ксения"
            return samples

    engine = MLXEngine(tts_backend="silero")
    engine.tts = Synthesizer()
    cancel = Event()
    chunks = list(engine.speak("Добрый день! Как ваши дела?", "Ксения", cancel))
    assert all(rate == 48000 and len(audio) <= 15360 for audio, rate in chunks)
    np.testing.assert_array_equal(np.concatenate([x[0] for x in chunks]), samples)
    stream = engine.speak("Добрый день! Как ваши дела?", "Ксения", cancel)
    next(stream)
    cancel.set()
    with pytest.raises(Cancelled):
        next(stream)


def test_missing_or_damaged_silero_fails_without_downloading(tmp_path, monkeypatch):
    monkeypatch.setattr("voice_lab.silero.model_path", lambda _: tmp_path)
    with pytest.raises(RuntimeError, match="Нет русского голоса"):
        SileroVoice()
    from voice_lab.config import SILERO_FILE
    (tmp_path / SILERO_FILE).write_bytes(b"damaged")
    (tmp_path / ".ready").write_text("incorrect digest")
    with pytest.raises(RuntimeError, match="Повреждён файл"):
        SileroVoice()
