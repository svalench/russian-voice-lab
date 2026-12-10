import asyncio
import json
from threading import Event, Thread
import time

import httpx
import numpy as np
import pytest

from voice_lab.engine import Cancelled, run_turn
from voice_lab.remote import ALUTECH_PROMPT, RemoteEngine, RemoteSettings, stream_chat


def test_remote_configuration_is_explicit_and_key_stays_private(monkeypatch):
    monkeypatch.delenv("VOICE_LAB_REMOTE_URL", raising=False)
    with pytest.raises(ValueError, match="полный"):
        RemoteSettings.from_env()
    with pytest.raises(ValueError):
        RemoteSettings("http://user:private@host/v1")
    settings = RemoteSettings("http://127.0.0.1:9999/v1", api_key="private-key")
    assert "private-key" not in repr(settings)
    engine = RemoteEngine(settings)
    assert engine.default_response_style == "brief"
    assert engine.recover_partial_history is False
    assert "private-key" not in json.dumps(engine.status)


def test_only_text_is_sent_and_latest_object_city_correction_is_preserved():
    engine = RemoteEngine(RemoteSettings("http://127.0.0.1:9999/v1"))
    messages = engine.messages([
        {"role": "user", "content": "Нужны гаражные ворота в Минске.", "_user_audio": b"private audio"},
        {"role": "assistant", "content": "Понял, гаражные ворота."},
    ], "", "Я сам в Минске, а ставить надо в Борисове.")
    assert messages[0]["content"].startswith(ALUTECH_PROMPT)
    assert messages[-1]["content"].endswith("в Борисове.")
    assert all(isinstance(m["content"], str) and set(m) == {"role", "content"} for m in messages)
    assert "_user_audio" not in json.dumps(messages)
    assert engine.context_usage["estimated"] is True


def test_model_id_comes_from_models_api_and_auth_error_does_not_echo_key(monkeypatch):
    original = httpx.Client
    requests = []

    def handle(request):
        requests.append(request)
        return httpx.Response(200, json={"data": [{"id": "actual-strata-model"}]})

    monkeypatch.setattr(httpx, "Client", lambda **kw: original(**kw, transport=httpx.MockTransport(handle)))
    engine = RemoteEngine(RemoteSettings("http://127.0.0.1:9999/v1", api_key="private-key"))
    engine.check_api()
    assert engine.remote_model == "actual-strata-model"
    assert requests[0].url.path == "/v1/models"
    assert requests[0].headers["Authorization"] == "Bearer private-key"
    monkeypatch.setattr(httpx, "Client", lambda **kw: original(**kw, transport=httpx.MockTransport(
        lambda request: httpx.Response(401, text="private-key echoed by broken server"))))
    with pytest.raises(RuntimeError) as error:
        engine.check_api()
    assert "401" in str(error.value) and "private-key" not in str(error.value)


def test_cancellation_interrupts_wait_for_first_headers(monkeypatch):
    entered, disconnected, cancel = Event(), Event(), Event()
    original = httpx.AsyncClient

    async def handle(request):
        entered.set()
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            disconnected.set()
            raise

    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: original(**kw, transport=httpx.MockTransport(handle)))
    errors = []

    def consume():
        try:
            list(stream_chat(RemoteSettings("http://127.0.0.1:9999/v1"), {}, cancel))
        except Cancelled:
            errors.append("cancelled")

    worker = Thread(target=consume)
    worker.start()
    assert entered.wait(2)
    start = time.monotonic()
    cancel.set()
    worker.join(1)
    assert not worker.is_alive() and disconnected.wait(1)
    assert time.monotonic() - start < 0.8
    assert errors == ["cancelled"]


def test_first_sentence_is_spoken_before_remote_tail_and_cancel_closes_stream(monkeypatch):
    original = httpx.AsyncClient
    closed = Event()
    bodies = []

    class Stream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b": keep-alive\n\n"
            for delta in [{"reasoning_content": "private reasoning"}, {"content": "Понял, гаражные ворота. "}]:
                yield ("data: " + json.dumps({"choices": [{"delta": delta}]}) + "\n\n").encode()
            await asyncio.sleep(10)
            yield b'data: {"choices":[{"delta":{"content":"stale tail"}}]}\n\n'

        async def aclose(self):
            closed.set()

    async def handle(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200, stream=Stream())

    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: original(**kw, transport=httpx.MockTransport(handle)))
    engine = RemoteEngine(RemoteSettings("http://127.0.0.1:9999/v1", model="fixture"))
    engine.transcribe = lambda audio, cancel: "Нужны гаражные ворота в Минске."
    engine.speak = lambda text, voice, cancel: iter([(np.zeros(3200, np.float32), 16000)])
    engine.clear_cache = lambda: None
    events, cancel = [], Event()

    def emit(event):
        events.append(event)
        if event["type"] == "audio":
            cancel.set()

    start = time.monotonic()
    run_turn(engine, np.zeros(3200), [], "", "Ксения", cancel, emit, response_style="brief")
    assert time.monotonic() - start < 2
    assert any(e["type"] == "audio" for e in events)
    assert closed.wait(1)
    assert not any("stale" in e.get("text", "") or "private reasoning" in e.get("text", "") for e in events)
    assert not any(e["type"] == "done" for e in events)
    assert bodies[0]["stream"] is True and bodies[0]["reasoning_effort"] == "none"


def test_alutech_stops_stream_after_two_sentences_without_waiting_for_tail(monkeypatch):
    closed = []
    def stream(*args):
        try:
            yield "Теплоизоляция выше. "
            yield "Город уже известен. Лишний вопрос "
            raise AssertionError("Unneeded tail consumed")
        finally:
            closed.append(True)
    monkeypatch.setattr("voice_lab.remote.stream_chat", stream)
    engine = RemoteEngine(RemoteSettings("http://127.0.0.1:9999/v1", model="fixture"))
    assert "".join(engine.respond([], "", "Какая серия теплее?", Event())).strip() == "Теплоизоляция выше. Город уже известен."
    assert closed == [True]


def test_keepalives_cannot_keep_a_silent_model_waiting_forever(monkeypatch):
    original = httpx.AsyncClient
    closed = Event()
    class Keepalives(httpx.AsyncByteStream):
        async def __aiter__(self):
            while True:
                yield b": keep-alive\n\n"
                await asyncio.sleep(.01)
        async def aclose(self):
            closed.set()
    async def handle(request):
        return httpx.Response(200, stream=Keepalives())
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: original(**kw, transport=httpx.MockTransport(handle)))
    start = time.monotonic()
    with pytest.raises(RuntimeError, match="история сохранена"):
        list(stream_chat(RemoteSettings("http://127.0.0.1:9999/v1"), {}, Event(), first_text_timeout=.1))
    assert time.monotonic() - start < 1 and closed.wait(1)
