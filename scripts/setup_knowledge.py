"""Download pinned encoder assets only; never uploads text or documents."""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import httpx
from voice_lab.knowledge import MODEL_DIR, MODEL_REPO, MODEL_REVISION

MODEL_DIR.mkdir(parents=True, exist_ok=True)
checksums = {}
with httpx.Client(follow_redirects=True, timeout=120) as client:
    for name in ("onnx/model_quantized.onnx", "tokenizer.json", "tokenizer_config.json", "config.json"):
        path = MODEL_DIR / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            temporary = path.with_suffix(path.suffix + ".partial")
            with client.stream("GET", f"https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_REVISION}/{name}") as response:
                response.raise_for_status()
                with temporary.open("wb") as stream:
                    for chunk in response.iter_bytes():
                        stream.write(chunk)
            temporary.replace(path)
        with path.open("rb") as stream:
            checksums[name] = hashlib.file_digest(stream, "sha256").hexdigest()
        print(f"Ready: {name}", flush=True)
(MODEL_DIR / "source.json").write_text(json.dumps({"repository": MODEL_REPO, "revision": MODEL_REVISION,
    "upstream": "intfloat/multilingual-e5-small", "sha256": checksums}, indent=2) + "\n")
