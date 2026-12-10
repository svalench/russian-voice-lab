import json
from threading import Event

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from tests.test_conversation import collect, start_turn
from voice_lab.engine import Cancelled, run_turn
from voice_lab.lfm import LFMEngine, LFMPipelineEngine, normalize_speech, visible_response
from voice_lab.server import create_app


class DirectEngine:
    direct_audio = True
    backend = "lfm"
    voices = ["Ксения"]
    default_response_style = "brief"

    def __init__(self):
        self.status = {"state": "ready", "models": {"lfm": "ready", "tts": "ready"}, "error": None}
        self.calls = []

    def load(self):
        pass

    def transcribe(self, *args):
        raise AssertionError("Current user audio must never pass through transcription")

    def respond_audio(self, history, instruction, wav, cancel, response_style):
        self.calls.append((history, wav, response_style))
        yield "Добрый день."

    def speak(self, text, voice, cancel):
        yield np.zeros(3200, np.float32), 16000

    def clear_cache(self):
        pass


def test_direct_audio_websocket_preserves_audio_history_without_transcribing():
    engine = DirectEngine()
    with TestClient(create_app(engine)) as client:
        assert client.get("/api/status").json()["direct_audio"] is True
        with client.websocket_connect("/api/session") as ws:
            ws.receive_json()
            first = start_turn(ws)
            events, receipts = collect(ws)
            event = next(e for e in events if e["type"] == "transcript")
            assert event["input_mode"] == "audio"
            assert "без расшифровки" in event["text"]
            assert "_user_audio" not in event
            ws.send_json({"type": "playback", "turn_id": first, "chunks": receipts})
            start_turn(ws)
            collect(ws)
    assert engine.calls[0][1].startswith(b"RIFF")
    assert engine.calls[0][2] == "brief"
    assert engine.calls[1][0][0]["_user_audio"] == engine.calls[0][1]
    assert engine.calls[1][0][1]["content"] == "Добрый день."


def test_context_trimming_keeps_current_audio_and_drops_whole_old_turn():
    engine = LFMEngine()
    requests = []

    def handle(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, json={"input_tokens": 4090 if len(requests) == 1 else 1000})

    with httpx.Client(base_url="http://127.0.0.1:18765", transport=httpx.MockTransport(handle)) as client:
        messages = engine.messages(client, [
            {"role": "user", "content": "placeholder must not become model input", "_user_audio": b"old wav"},
            {"role": "assistant", "content": "Actually heard reply."},
        ], "", b"new wav", "brief", Event())
    assert "placeholder" not in json.dumps(requests)
    assert len(messages) == 2
    assert messages[-1]["content"][0]["type"] == "input_audio"
    assert engine.context_usage["omitted_messages"] == 2
    assert engine.context_usage["prompt_tokens"] == 1000


def test_cancel_closes_upstream_stream_without_delivering_stale_tokens():
    cancel = Event()

    class Stream(httpx.SyncByteStream):
        closed = False

        def __iter__(self):
            for text in ["Первый", "Устаревший"]:
                data = {"choices": [{"delta": {"content": text}}]}
                yield ("data: " + json.dumps(data) + "\n\n").encode()

        def close(self):
            self.closed = True

    upstream = Stream()
    transport = httpx.MockTransport(lambda request: httpx.Response(200, stream=upstream))
    with httpx.Client(base_url="http://127.0.0.1:18765", transport=transport) as client:
        stream = LFMEngine().stream(client, [], cancel, 64)
        assert next(stream) == "Первый"
        cancel.set()
        with pytest.raises(Cancelled):
            next(stream)
    assert upstream.closed


def test_pipeline_sends_audio_only_to_omni_and_recognized_text_only_to_text_lfm():
    engine = LFMPipelineEngine()
    requests = {"omni": [], "text": []}

    def transport(kind):
        def handle(request):
            body = json.loads(request.content)
            requests[kind].append(body)
            if request.url.path.endswith("input_tokens"):
                return httpx.Response(200, json={"input_tokens": 100})
            answer = "Как меня зовут?" if kind == "omni" else "Вас зовут Валентин."
            reasoning = {"choices": [{"delta": {"reasoning_content": "Internal trace must not be spoken"}}]}
            response = {"choices": [{"delta": {"content": answer}}]}
            return httpx.Response(200, content=("data: " + json.dumps(reasoning) + "\n\ndata: " + json.dumps(response) + "\n\ndata: [DONE]\n\n").encode())
        return httpx.MockTransport(handle)

    engine.client = lambda: httpx.Client(base_url=engine.base_url, transport=transport("omni"))
    engine.text_client = lambda: httpx.Client(base_url=engine.text_url, transport=transport("text"))

    class Voice:
        sample_rate = 16000

        def synthesize(self, text, voice):
            assert text == "Вас зовут Валентин."
            return np.zeros(3200, np.float32)

    engine.tts = Voice()
    events = []
    run_turn(engine, np.zeros(3200), [{"role": "user", "content": "Меня зовут Валентин."}],
             "", "Ксения", Event(), events.append, response_style="brief")
    assert events[-1]["type"] == "done"
    assert next(e for e in events if e["type"] == "transcript")["text"] == "Как меня зовут?"
    assert requests["omni"][0]["messages"][-1]["content"][0]["type"] == "input_audio"
    text_request = requests["text"][-1]
    assert text_request["messages"][-1]["content"] == "Как меня зовут?"
    assert "input_audio" not in json.dumps(text_request)
    assert "Валентин" in text_request["messages"][1]["content"]
    assert not any("Internal trace" in e.get("text", "") for e in events)


def test_latin_names_and_english_sentences_are_speakable_without_interrupting_output():
    text = normalize_speech("Я — LFM 3 от Liquid AI.")
    assert "эл эф эм три" in text and "Ликвид эй ай" in text
    assert normalize_speech("42") == "сорок два"
    assert normalize_speech("Hello.") == "эйч и эл эл оу."
    assert "Ликвид Фаундейшн модел" in normalize_speech("Liquid Foundation Model")


def test_english_spelling_is_bounded_and_streams_all_following_audio():
    calls = []

    class Voice:
        sample_rate = 16000

        def synthesize(self, text, voice):
            assert len(text) <= 240
            assert not any(ch.isascii() and ch.isalpha() for ch in text)
            calls.append(text)
            return np.ones(3200, np.float32)

    engine = LFMEngine()
    engine.tts = Voice()
    chunks = list(engine.speak("Я LFM от Liquid AI. " + "hello world " * 30 + "Продолжаю отвечать.", "Ксения", Event()))
    assert len(calls) > 1
    assert calls[-1].endswith("Продолжаю отвечать.")
    assert sum(len(audio) for audio, _ in chunks) == len(calls) * 3200


def test_thinking_never_reaches_transcript_or_speech_when_tags_split_across_tokens():
    chunks = ["</thi", "nk>", "<thi", "nk>internal text", "</th", "ink>", "Ответ."]
    assert "".join(visible_response(chunks)) == "Ответ."
    assert "".join(visible_response(["Ответ <think>unfinished trace"])) == "Ответ "
    assert "".join(visible_response(["3 < 5."])) == "3 < 5."
