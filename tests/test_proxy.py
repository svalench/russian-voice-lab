import json

from fastapi import FastAPI, WebSocket
import httpx
import pytest
import websockets
from websockets.exceptions import ConnectionClosed

from scripts.remote_demo import LocalServer
from voice_lab.proxy import create_proxy


@pytest.mark.asyncio
async def test_loopback_alias_preserves_status_audio_frame_order_and_busy_close():
    upstream = FastAPI()
    busy = []

    @upstream.get("/api/status")
    async def status():
        return {"state": "ready", "same_models": True}

    @upstream.websocket("/api/session")
    async def session(ws: WebSocket):
        await ws.accept()
        if busy:
            await ws.send_json({"type": "error", "code": "session_busy"})
            await ws.close(code=1013)
            return
        await ws.send_json({"type": "audio", "turn_id": 1})
        await ws.send_bytes(b"float32 PCM frame")
        assert await ws.receive_text() == "cancel"
        assert await ws.receive_bytes() == b"synthetic input"
        await ws.send_json({"type": "cancelled", "turn_id": 2})
        await ws.close()

    with LocalServer(upstream) as target:
        with LocalServer(create_proxy(f"http://127.0.0.1:{target.port}")) as proxy:
            url = f"http://127.0.0.1:{proxy.port}"
            async with httpx.AsyncClient(trust_env=False) as client:
                assert (await client.get(url + "/api/status")).json() == {"state": "ready", "same_models": True}
                assert (await client.get(url, headers={"Host": "remote.example"})).status_code == 403
            async with websockets.connect(url.replace("http", "ws") + "/api/session", origin=url) as ws:
                assert json.loads(await ws.recv())["type"] == "audio"
                assert await ws.recv() == b"float32 PCM frame"
                await ws.send("cancel")
                await ws.send(b"synthetic input")
                assert json.loads(await ws.recv())["type"] == "cancelled"
            busy.append(True)
            async with websockets.connect(url.replace("http", "ws") + "/api/session", origin=url) as ws:
                assert json.loads(await ws.recv())["code"] == "session_busy"
                with pytest.raises(ConnectionClosed) as error:
                    await ws.recv()
                assert error.value.rcvd.code == 1013


def test_alias_cannot_forward_to_non_loopback_or_credential_url():
    for target in ("http://192.168.0.13:8080", "http://user:private@127.0.0.1:8766", "https://127.0.0.1"):
        with pytest.raises(ValueError):
            create_proxy(target)
