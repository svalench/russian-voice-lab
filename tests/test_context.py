import pytest

from voice_lab.config import RESPONSE_STYLES
from voice_lab.engine import MLXEngine, phrase_boundary


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        self.template_options = kwargs
        return "|".join(m["content"] for m in messages)

    def encode(self, text):
        return list(text)


def test_context_reclaims_space_once_and_keeps_prefix_for_following_turns():
    engine = MLXEngine(context_tokens=4096)
    engine.tokenizer = Tokenizer()
    history = [{"role": "user" if i % 2 == 0 else "assistant", "content": str(i) + "x" * 180} for i in range(24)]
    prompt = engine.messages(history, "", "Вопрос", "brief")
    assert 2048 < len(prompt) <= 3328
    floor = engine.history_drop
    assert floor > 0
    history.extend([{"role": "user", "content": "Вопрос"}, {"role": "assistant", "content": "Ответ"}])
    prompt = engine.messages(history, "", "Следующий", "brief")
    assert len(prompt) <= 3840
    assert engine.history_drop == floor
    engine.messages([], "", "Новый разговор", "brief")
    assert engine.history_drop == 0
    assert engine.tokenizer.template_options["enable_thinking"] is False


def test_4b_keeps_history_beyond_old_context_limit(monkeypatch):
    monkeypatch.delenv("VOICE_LAB_CONTEXT", raising=False)
    engine = MLXEngine(llm_profile="4b")
    engine.tokenizer = Tokenizer()
    history = [{"role": "user" if i % 2 == 0 else "assistant", "content": str(i) + "x" * 180} for i in range(24)]
    prompt = engine.messages(history, "", "Продолжим")
    assert 4096 < len(prompt) < 8192 - 768
    assert engine.history_drop == 0
    assert engine.context_usage == {
        "limit_tokens": 8192, "prompt_tokens": len(prompt),
        "response_reserve_tokens": 768, "omitted_messages": 0,
    }


@pytest.mark.parametrize("style", ["brief", "detailed"])
def test_response_style_instructions_and_budget(style):
    engine = MLXEngine(context_tokens=4096)
    engine.tokenizer = Tokenizer()
    prompt = engine.messages([], "Моя инструкция", "Вопрос", style)
    assert RESPONSE_STYLES[style]["instruction"] in prompt
    assert "Моя инструкция" in prompt
    assert engine.context_usage["response_reserve_tokens"] == RESPONSE_STYLES[style]["max_tokens"]
    with pytest.raises(RuntimeError, match="Слишком длинная реплика"):
        engine.messages([], "", "x" * 4096, style)


def test_context_override_is_bounded(monkeypatch):
    monkeypatch.setenv("VOICE_LAB_CONTEXT", "12288")
    assert MLXEngine(llm_profile="4b").context_tokens == 12288
    monkeypatch.setenv("VOICE_LAB_CONTEXT", "999999")
    with pytest.raises(ValueError, match="VOICE_LAB_CONTEXT"):
        MLXEngine()


def test_phrase_split_keeps_decimal_numbers_and_sentence_intonation():
    assert phrase_boundary("Число 3.") == 0
    assert phrase_boundary("Число 3.14. ") == len("Число 3.14. ")
    text = "Минск — столица Беларуси, современный город с историей"
    assert phrase_boundary(text, first=True) == 0
    assert phrase_boundary(text + ". ", first=True) == len(text + ". ")
    assert phrase_boundary(text, final=True) == len(text)
    long = "Это длинная фраза без конца " * 12
    assert 100 < phrase_boundary(long) <= 220
