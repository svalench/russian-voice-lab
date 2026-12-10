"""Optional loopback alias for an already running Voice LAB; no model copies."""
import asyncio
from contextlib import suppress
from urllib.parse import urlparse

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import Response
import httpx
import websockets
from websockets.exceptions import ConnectionClosed


def create_proxy(upstream):
    parsed = urlparse(upstream)
    if parsed.scheme != "http" or parsed.hostname != "127.0.0.1" or parsed.username or parsed.password or parsed.query or parsed.fragment or parsed.path not in ("", "/"):
        raise ValueError("Proxy target must be an explicit loopback HTTP origin")
    upstream = upstream.rstrip("/")
    app = FastAPI()

    @app.api_route("/{path:path}", methods=["GET", "HEAD"])
    async def forward(request: Request, path: str):
        if request.headers.get("host", "").split(":")[0] not in ("127.0.0.1", "localhost", "testserver"):
            return Response(status_code=403)
        headers = {k: v for k, v in request.headers.items() if k.lower() in ("accept", "range", "if-none-match", "if-modified-since")}
        try:
            async with httpx.AsyncClient(trust_env=False, timeout=httpx.Timeout(30, connect=3), follow_redirects=False) as client:
                result = await client.request(request.method, upstream + "/" + path,
                                              params=request.query_params, headers=headers)
            excluded = {"connection", "transfer-encoding", "content-encoding", "content-length"}
            return Response(content=result.content, status_code=result.status_code,
                            headers={k: v for k, v in result.headers.items() if k.lower() not in excluded})
        except httpx.HTTPError:
            return Response("Обновлённый голосовой сервис временно недоступен", status_code=503)

    @app.websocket("/api/session")
    async def session(ws: WebSocket):
        origin = ws.headers.get("origin")
        if (ws.headers.get("host", "").split(":")[0] not in ("127.0.0.1", "localhost", "testserver")
                or (origin and urlparse(origin).hostname not in ("127.0.0.1", "localhost", "testserver"))):
            await ws.close(code=1008)
            return
        await ws.accept()
        tasks = []
        code = 1000
        try:
            async with websockets.connect(upstream.replace("http://", "ws://", 1) + "/api/session",
                                          origin=origin, max_size=131072, max_queue=24) as target:
                async def to_target():
                    while True:
                        event = await ws.receive()
                        if event["type"] == "websocket.disconnect":
                            return
                        await target.send(event["bytes"] if event.get("bytes") is not None else event["text"])

                async def to_browser():
                    async for data in target:
                        if isinstance(data, bytes):
                            await ws.send_bytes(data)
                        else:
                            await ws.send_text(data)
                    return target.close_code

                tasks = [asyncio.create_task(to_target()), asyncio.create_task(to_browser())]
                done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    result = task.result()
                    if isinstance(result, int):
                        code = result
        except ConnectionClosed as error:
            code = error.rcvd.code if error.rcvd else 1011
        except (WebSocketDisconnect, OSError):
            code = 1011
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            with suppress(RuntimeError, WebSocketDisconnect):
                await ws.close(code=code if code not in (1005, 1006, 1015) else 1011)

    return app
