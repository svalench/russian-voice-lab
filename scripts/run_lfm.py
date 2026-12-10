"""Start both offline LFM and the voice app, stop both when the launcher exits."""
import importlib.util
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def main():
    import httpx
    for package in ("num2words", "torch", "soundfile"):
        if importlib.util.find_spec(package) is None:
            raise RuntimeError(f"Не найдена зависимость {package}. Установите scripts/requirements-lfm.txt и Silero.")
    runtime = ROOT / ".cache/lfm-runtime/b11960/llama-b11960/llama-server"
    weights = ROOT / ".models/lfm3-omni"
    pipeline = os.environ.get("VOICE_LAB_LFM_MODE", "direct") == "pipeline"
    text_weights = ROOT / ".models/lfm3-text/LFM3-1.7B-Q4_K_M.gguf"
    required = [runtime, weights / "LFM3-Omni-2B-Q4_K_M.gguf", weights / "mmproj-LFM3-Omni-2B-Q8_0.gguf"]
    if pipeline:
        required.append(text_weights)
    for path in required:
        if not path.is_file():
            raise RuntimeError(f"Не найден подготовленный файл: {path}")
    app_port = int(os.environ.get("VOICE_LAB_PORT", "8765"))
    lfm_port = int(os.environ.get("VOICE_LAB_LFM_PORT", "18765"))
    text_port = int(os.environ.get("VOICE_LAB_LFM_TEXT_PORT", "18766"))
    for port in ([app_port, lfm_port, text_port] if pipeline else [app_port, lfm_port]):
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                probe.bind(("127.0.0.1", port))
            except OSError as exc:
                raise RuntimeError(f"Порт {port} занят. Остановите предыдущий сервер приложения.") from exc
    context = os.environ.get("VOICE_LAB_CONTEXT", "4096")
    environment = dict(os.environ, VOICE_LAB_BACKEND="lfm-text" if pipeline else "lfm", VOICE_LAB_CONTEXT=context,
                       VOICE_LAB_LFM_URL=f"http://127.0.0.1:{lfm_port}",
                       VOICE_LAB_LFM_TEXT_URL=f"http://127.0.0.1:{text_port}",
                       HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    cache = ROOT / ".cache"
    cache.mkdir(exist_ok=True)
    children = []

    def terminate(signum, frame):
        raise KeyboardInterrupt

    def wait_ready(client, path, process, log, model_status=False):
        for _ in range(120):
            if process.poll() is not None:
                raise RuntimeError(f"Сервер завершился. Смотрите {log}")
            try:
                response = client.get(path)
                if response.status_code == 200:
                    data = response.json()
                    if not model_status or data.get("state") == "ready":
                        return
                    if data.get("state") == "error":
                        raise RuntimeError(data["error"])
            except httpx.HTTPError:
                pass
            time.sleep(0.5)
        raise RuntimeError(f"Сервер не готов. Смотрите {log}")

    signal.signal(signal.SIGTERM, terminate)
    try:
        with (cache / "lfm-live.log").open("w") as lfm_log, (cache / "lfm-app.log").open("w") as app_log, \
             (cache / "lfm-text.log").open("w") as text_log:
            print("Загружаю LFM3-Omni с прямым аудиовходом…", flush=True)
            lfm = subprocess.Popen([
                str(runtime), "-m", str(weights / "LFM3-Omni-2B-Q4_K_M.gguf"),
                "--mmproj", str(weights / "mmproj-LFM3-Omni-2B-Q8_0.gguf"),
                "--offline", "--host", "127.0.0.1", "--port", str(lfm_port),
                "--reasoning", "off", "--temp", "0", "-c", context,
                "-np", "1", "-ngl", "99", "-b", "256", "-ub", "128",
            ], cwd=ROOT, env=environment, stdout=lfm_log, stderr=subprocess.STDOUT)
            children.append(lfm)
            with httpx.Client(base_url=f"http://127.0.0.1:{lfm_port}", timeout=2, trust_env=False) as client:
                wait_ready(client, "/health", lfm, lfm_log.name)
            if pipeline:
                print("Загружаю отдельную текстовую LFM3 для генерации ответов…", flush=True)
                text = subprocess.Popen([
                    str(runtime), "-m", str(text_weights), "--offline", "--host", "127.0.0.1", "--port", str(text_port),
                    "--reasoning", "off", "--reasoning-budget", "0", "--reasoning-format", "deepseek",
                    "--temp", "0.1", "--top-k", "50", "--repeat-penalty", "1.1", "-c", context,
                    "-np", "1", "-ngl", "99", "-b", "256", "-ub", "128",
                ], cwd=ROOT, env=environment, stdout=text_log, stderr=subprocess.STDOUT)
                children.append(text)
                with httpx.Client(base_url=f"http://127.0.0.1:{text_port}", timeout=2, trust_env=False) as client:
                    wait_ready(client, "/health", text, text_log.name)
            print("Загружаю Silero и голосовой интерфейс…", flush=True)
            app = subprocess.Popen([
                sys.executable, "-m", "uvicorn", "voice_lab.server:app", "--host", "127.0.0.1",
                "--port", str(app_port), "--ws", "websockets", "--ws-max-size", "131072", "--no-access-log",
            ], cwd=ROOT, env=environment, stdout=app_log, stderr=subprocess.STDOUT)
            children.append(app)
            with httpx.Client(base_url=f"http://127.0.0.1:{app_port}", timeout=2, trust_env=False) as client:
                wait_ready(client, "/api/status", app, app_log.name, model_status=True)
            label = "Omni ASR → LFM3 Text → Silero" if pipeline else "LFM Omni → Silero"
            print(f"Готово: http://127.0.0.1:{app_port} — {label}. Остановка: Ctrl+C.", flush=True)
            while all(child.poll() is None for child in children):
                time.sleep(0.5)
            raise RuntimeError("Один из серверов завершился. Проверьте .cache/lfm-live.log и .cache/lfm-app.log")
    except KeyboardInterrupt:
        pass
    finally:
        for child in reversed(children):
            if child.poll() is None:
                child.terminate()
        for child in reversed(children):
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Не удалось запустить LFM: {exc}", file=sys.stderr)
        sys.exit(1)
