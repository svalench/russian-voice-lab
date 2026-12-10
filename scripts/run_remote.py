"""Server-only .env configuration and portable remote-LLM launcher."""
import argparse
import os
from pathlib import Path
import socket
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_settings(env_file=None):
    from dotenv import load_dotenv
    # Disable shell-style expansion: API keys may contain literal dollar signs.
    # Explicit environment variables take precedence over a local configuration.
    load_dotenv(env_file or ROOT / ".env", override=False, interpolate=False)
    from voice_lab.remote import RemoteSettings
    return RemoteSettings.from_env()


def list_models(settings):
    import httpx
    from voice_lab.remote import api_error
    try:
        with httpx.Client(headers=settings.headers(), trust_env=False, timeout=3) as client:
            response = client.get(settings.endpoint("models"))
            response.raise_for_status()
            ids = [row["id"] for row in response.json()["data"] if isinstance(row.get("id"), str)]
    except Exception as error:
        raise api_error(error) from None
    if not ids:
        raise ValueError("API вернул пустой список моделей")
    return ids


def main(argv=None):
    parser = argparse.ArgumentParser(description="Голосовая LAB: локальная речь и внешний LLM API")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--list-models", action="store_true", help="Показать ID моделей без загрузки ASR/TTS")
    action.add_argument("--check-api", action="store_true", help="Проверить адрес, доступ и выбор модели без ASR/TTS")
    parser.add_argument("--port", type=int, help="Локальный порт интерфейса (по умолчанию .env или 8765)")
    args = parser.parse_args(argv)
    try:
        settings = load_settings()
        if args.list_models:
            for model in list_models(settings):
                print(model)
            return 0
        from voice_lab.remote import RemoteEngine
        engine = RemoteEngine(settings)
        engine.check_api()
        if args.check_api:
            print(f"API доступен. Модель: {engine.remote_model}. ASR/TTS не загружались; генерация не проверялась.")
            return 0
        port = args.port if args.port is not None else int(os.environ.get("VOICE_LAB_PORT", "8765"))
        if not 1 <= port <= 65535:
            raise ValueError("VOICE_LAB_PORT: ожидается порт от 1 до 65535")
        # Fail before loading local models; never stop an existing service.
        with socket.socket() as probe:
            try:
                probe.bind(("127.0.0.1", port))
            except OSError:
                raise ValueError(f"Порт {port} занят. Выберите другой: ./scripts/run_remote.sh --port 8770") from None
        os.environ["VOICE_LAB_BACKEND"] = "remote"
        from voice_lab.server import create_app
        import uvicorn
        print(f"Откройте http://127.0.0.1:{port} и дождитесь готовности моделей.", flush=True)
        uvicorn.run(create_app(engine), host="127.0.0.1", port=port, ws="websockets",
                    ws_max_size=131072, access_log=False)
        return 0
    except (ValueError, RuntimeError) as error:
        print(f"Запуск остановлен: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
