"""Synthetic ALUTECH interruption check. Mock API is default; never places a call."""
import argparse
import asyncio
import json
from pathlib import Path
import socket
import sys
from threading import Thread
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import httpx
import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
import uvicorn
import websockets

from voice_lab.remote import RemoteEngine, RemoteSettings
from voice_lab.server import create_app


class LocalServer:
    def __init__(self, app):
        self.socket = socket.socket()
        self.socket.bind(("127.0.0.1", 0))
        self.socket.listen()
        self.port = self.socket.getsockname()[1]
        self.server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", log_level="error", ws="websockets"))
        self.thread = Thread(target=lambda: self.server.run(sockets=[self.socket]), daemon=True)

    def __enter__(self):
        self.thread.start()
        for _ in range(1800):
            if self.server.started:
                return self
            if not self.thread.is_alive():
                raise RuntimeError("Test server could not start")
            time.sleep(0.05)
        raise RuntimeError("Test server startup timeout")

    def __exit__(self, *args):
        self.server.should_exit = True
        self.thread.join(5)
        self.socket.close()


def mock_api(requests, disconnected):
    app = FastAPI()

    @app.get("/v1/models")
    async def models():
        return {"data": [{"id": "mock-qwen-strata"}]}

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        body = await request.json()
        assert all(isinstance(m["content"], str) and set(m) == {"role", "content"} for m in body["messages"])
        requests.append(body)
        correction = "борис" in body["messages"][-1]["content"].lower()
        answer = "Учёл поправку: гаражные ворота нужны для объекта в Борисове, Минская область. " if correction else "Понял: гаражные ворота нужны для объекта в Минске. "

        async def events():
            try:
                for text in [answer, "Данные для демонстрации уточнены."]:
                    yield "data: " + json.dumps({"choices": [{"delta": {"content": text}}]}, ensure_ascii=False) + "\n\n"
                    # Leave a tail pending so interruption has real upstream work to cancel.
                    await asyncio.sleep(3 if not correction else 0.03)
                yield "data: [DONE]\n\n"
            except asyncio.CancelledError:
                disconnected.append(time.monotonic())
                raise

        return StreamingResponse(events(), media_type="text/event-stream")

    return app


async def synthetic_call(port, initial, correction):
    events, chunks = [], []
    first_audio = None
    async with websockets.connect(f"ws://127.0.0.1:{port}/api/session", origin=f"http://127.0.0.1:{port}", max_queue=256) as ws:
        await ws.recv()
        await ws.send(json.dumps({"type": "configure", "mode": "conversation", "voice": "Ксения", "response_style": "brief"}))
        assert json.loads(await ws.recv())["type"] == "configured"

        async def send_input(audio, playback=None):
            await ws.send(json.dumps({"type": "speech_start", "playback": playback or {}}))
            for start in range(0, len(audio), 512):
                await ws.send(audio[start:start + 512].astype("<f4").tobytes())
            await ws.send(json.dumps({"type": "speech_end"}))

        await send_input(initial)
        while True:
            event = json.loads(await asyncio.wait_for(ws.recv(), 90))
            events.append(event)
            if event["type"] == "error":
                raise RuntimeError(event["message"])
            if event["type"] == "audio":
                raw = await ws.recv()
                assert isinstance(raw, bytes), "Audio metadata/PCM interleaving"
                first_audio = event
                playback = {"turn_id": event["turn_id"], "chunks": [[event["chunk_id"], len(raw) // 8]]}
                break
        # The live browser keeps streaming microphone silence during playback.
        for _ in range(12):
            await ws.send(np.zeros(512, dtype="<f4").tobytes())
        interrupt_at = time.monotonic()
        await send_input(correction, playback)
        target = first_audio["turn_id"] + 1
        cancel_ms = None
        while True:
            event = json.loads(await asyncio.wait_for(ws.recv(), 90))
            events.append(event)
            if event["type"] == "audio":
                raw = await ws.recv()
                assert isinstance(raw, bytes), "Audio metadata/PCM interleaving"
                if event["turn_id"] == target:
                    chunks.append((np.frombuffer(raw, dtype="<f4"), event["sample_rate"]))
                elif cancel_ms is not None:
                    raise AssertionError("Stale audio arrived after cancellation")
            if event["type"] == "cancelled" and event["turn_id"] == target:
                cancel_ms = round((time.monotonic() - interrupt_at) * 1000)
            if event.get("turn_id") == target and event["type"] in ("error", "done"):
                assert event["type"] == "done", event
                break
        await ws.send(json.dumps({"type": "stop"}))
        while True:
            stopped = json.loads(await asyncio.wait_for(ws.recv(), 5))
            if stopped["type"] == "audio":
                await ws.recv()
            if stopped["type"] == "cancelled":
                break
        return events, chunks, cancel_ms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real-api", action="store_true", help="Use only the explicitly configured external API")
    parser.add_argument("--real-speech", action="store_true", help="Load actual local Qwen ASR and Silero")
    parser.add_argument("--check-api", action="store_true", help="Only GET models at the configured API")
    parser.add_argument("--output", default=".cache/remote-demo")
    args = parser.parse_args()
    if args.check_api:
        engine = RemoteEngine()
        engine.check_api()
        print(json.dumps({"status": "reachable", "model": engine.remote_model}, ensure_ascii=False))
        return
    destination = ROOT / args.output
    destination.mkdir(parents=True, exist_ok=True)
    requests, disconnected = [], []
    api = None
    if args.real_api:
        settings = RemoteSettings.from_env()
    else:
        api = LocalServer(mock_api(requests, disconnected))
        api.__enter__()
        settings = RemoteSettings(f"http://127.0.0.1:{api.port}/v1", model="mock-qwen-strata")
    try:
        engine = RemoteEngine(settings)
        if not args.real_speech:
            transcripts = iter(["Нужны гаражные ворота в Минске.", "Я сам в Минске, а ставить надо в Борисове."])
            def load():
                engine.check_api()
                engine.voices = ["Ксения"]
                engine.status = {"state": "ready", "models": {k: "ready" for k in ("asr", "llm", "tts")}, "error": None}
            engine.load = load
            engine.transcribe = lambda audio, cancel: next(transcripts)
            def speak(text, voice, cancel):
                from voice_lab.engine import check_cancel
                for _ in range(6):
                    check_cancel(cancel)
                    yield np.zeros(3200, np.float32), 16000
            engine.speak = speak
            engine.clear_cache = lambda: None
        with LocalServer(create_app(engine)) as app:
            with httpx.Client(trust_env=False, timeout=2) as client:
                for _ in range(1800):
                    try:
                        status = client.get(f"http://127.0.0.1:{app.port}/api/status").json()
                    except httpx.HTTPError:
                        time.sleep(0.05)
                        continue
                    if status["state"] == "ready":
                        break
                    if status["state"] == "error":
                        raise RuntimeError(status["error"])
                    time.sleep(0.05)
                else:
                    raise RuntimeError("Local models did not become ready")
            if args.real_speech:
                from scipy.signal import resample_poly
                initial = resample_poly(engine.tts.synthesize("Нужны гаражные ворота в Минске.", "Ксения"), 1, 3).astype(np.float32)
                correction = resample_poly(engine.tts.synthesize("Я сам в Минске, а ставить надо в Борисове.", "Ксения"), 1, 3).astype(np.float32)
            else:
                initial = correction = np.zeros(16000, np.float32)
            events, audio, cancel_ms = asyncio.run(synthetic_call(app.port, initial, correction))
            user = [e["text"] for e in events if e["type"] == "transcript"]
            current_turn = max(e.get("turn_id", 0) for e in events)
            answer = "".join(e["text"] for e in events if e["type"] == "text_delta" and e["turn_id"] == current_turn)
            assert user and "борис" in user[-1].lower(), user
            assert "борис" in answer.lower(), answer
            assert audio
            report = {"remote_api": "actual configured API" if args.real_api else "loopback mock, not a language model",
                      "local_speech": "actual Qwen3-ASR + Silero, synthetic input" if args.real_speech else "fake ASR/TTS",
                      "input": "synthetic; no human microphone and no real phone call",
                      "recognized": user, "answer_after_interruption": answer,
                      "cancellation_ack_ms": cancel_ms, "upstream_disconnect_observed": bool(disconnected),
                      "metrics": [e for e in events if e["type"] == "metrics"],
                      "sent_text_requests": requests if not args.real_api else None,
                      "stale_audio_after_cancel": False}
            (destination / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
            if args.real_speech:
                import soundfile as sf
                sf.write(destination / "correction-reply.wav", np.concatenate([a for a, _ in audio]), audio[0][1])
            print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    finally:
        if api:
            api.__exit__()


if __name__ == "__main__":
    main()
