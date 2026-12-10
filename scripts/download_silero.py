"""Fetch the official Russian Silero package during explicit preparation only."""
import hashlib
import json
from pathlib import Path
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.prepare import ensure_space
from voice_lab.config import SILERO_BYTES, SILERO_FILE, SILERO_SHA256, SILERO_URL, model_path


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    path = model_path("silero") / SILERO_FILE
    manifest_path = ROOT / ".models/manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    expected = SILERO_SHA256
    if path.exists() and path.stat().st_size == SILERO_BYTES and expected and digest(path) == expected:
        (path.parent / ".ready").write_text(expected + "\n")
        print("Русский Silero уже готов; загрузка не требуется.")
        return
    ensure_space(SILERO_BYTES + 32 * 1024**2)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".pt.partial")
    downloaded = 0
    with urllib.request.urlopen(SILERO_URL, timeout=60) as response, temporary.open("wb") as stream:
        while block := response.read(1024 * 1024):
            stream.write(block)
            downloaded += len(block)
            if downloaded > SILERO_BYTES:
                raise RuntimeError("Изменился размер модели Silero. Файл не активирован.")
            if downloaded % (10 * 1024 * 1024) == 0:
                print(f"Silero: {downloaded / 1e6:.0f} / {SILERO_BYTES / 1e6:.0f} МБ", flush=True)
    if downloaded != SILERO_BYTES:
        raise RuntimeError("Неполная загрузка Silero. Повторите подготовку.")
    checksum = digest(temporary)
    if expected and checksum != expected:
        raise RuntimeError("Контрольная сумма Silero изменилась. Файл не активирован.")
    temporary.replace(path)
    manifest["silero"] = {"url": SILERO_URL, "bytes": downloaded, "sha256": checksum}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    (path.parent / ".ready").write_text(checksum + "\n")
    print("Русский Silero готов. Запуск: VOICE_LAB_TTS=silero ./scripts/run.sh")


if __name__ == "__main__":
    main()
