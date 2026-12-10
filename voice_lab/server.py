import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, suppress
import os
import shutil

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import psutil

from .config import MODELS, ROOT, VOICES
from .engine import MLXEngine
from .session import Session


def create_app(engine=None):
    if engine is None:
        backend = os.environ.get("VOICE_LAB_BACKEND", "mlx")
        if backend in ("lfm", "lfm-text"):
            from .lfm import LFMEngine, LFMPipelineEngine
            engine = LFMPipelineEngine() if backend == "lfm-text" else LFMEngine()
        elif backend == "mlx":
            engine = MLXEngine()
        elif backend == "remote":
            from .remote import RemoteEngine
            engine = RemoteEngine()
        else:
            raise ValueError("VOICE_LAB_BACKEND: ожидается mlx, lfm, lfm-text или remote")
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx")

    @asynccontextmanager
    async def lifespan(app):
        task = asyncio.get_running_loop().run_in_executor(executor, engine.load)
        yield
        await task
        executor.shutdown(wait=True, cancel_futures=True)

    app = FastAPI(lifespan=lifespan)
    app.state.owner = None
    app.state.engine = engine

    @app.middleware("http")
    async def local_only(request, call_next):
        from fastapi.responses import JSONResponse
        host = request.headers.get("host", "").split(":")[0]
        if host not in ("localhost", "127.0.0.1", "testserver"):
            return JSONResponse({"detail": "Local connections only"}, status_code=403)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-cache"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    @app.get("/api/status")
    async def status():
        return {
            **engine.status, "model_ids": getattr(engine, "model_ids", MODELS), "voices": getattr(engine, "voices", VOICES),
            "tts_backend": getattr(engine, "tts_backend", "qwen"),
            "llm_profile": getattr(engine, "llm_profile", "4b"),
            "backend": getattr(engine, "backend", "mlx"),
            "direct_audio": getattr(engine, "direct_audio", False),
            "model_label": getattr(engine, "model_label", None),
            "backend_note": getattr(engine, "backend_note", None),
            "default_response_style": getattr(engine, "default_response_style", "detailed"),
            "recover_partial_history": getattr(engine, "recover_partial_history", True),
            "context_limit_tokens": getattr(engine, "context_tokens", 4096),
            "busy": bool(app.state.owner and app.state.owner.busy),
            "memory_mb": round(psutil.Process(os.getpid()).memory_info().rss / 1024**2),
            "available_memory_mb": round(psutil.virtual_memory().available / 1024**2),
            "disk_free_gb": round(shutil.disk_usage(ROOT).free / 1024**3, 1),
            "assets_ready": all((ROOT / "web/assets" / file).exists() for file in (
                "vad/bundle.min.js", "vad/vad.worklet.bundle.min.js", "vad/silero_vad_v5.onnx",
                "ort/ort.wasm.min.js", "ort/ort-wasm-simd-threaded.mjs", "ort/ort-wasm-simd-threaded.wasm",
            )),
        }

    @app.websocket("/api/session")
    async def session(ws: WebSocket):
        origin = ws.headers.get("origin")
        from urllib.parse import urlparse
        if origin and urlparse(origin).hostname not in ("localhost", "127.0.0.1", "testserver"):
            await ws.close(code=1008)
            return
        await ws.accept()
        previous = app.state.owner
        if previous is not None and previous.busy:
            await ws.send_json({"type": "error", "code": "session_busy", "message": "Разговор уже идёт в другой вкладке. Нажмите там «Остановить» и повторите здесь."})
            await ws.close(code=1013, reason="session_busy")
            return
        current = Session(ws, engine, executor)
        app.state.owner = current
        try:
            if previous is not None:
                # Idle previews/stopped microphones must not reserve the app forever.
                previous.closed = True
                previous.cancel.set()
                if previous.future:
                    previous.future.cancel()
                with suppress(RuntimeError, WebSocketDisconnect):
                    await previous.ws.close(code=1000, reason="idle_session_replaced")
            await current.run()
        except WebSocketDisconnect:
            pass
        finally:
            if app.state.owner is current:
                app.state.owner = None

    @app.get("/")
    async def index():
        return FileResponse(ROOT / "web/index.html")

    app.mount("/static", StaticFiles(directory=ROOT / "web"), name="static")
    return app


app = create_app()
