"""Audio-only Russian LFM experiment, with Silero output and no Qwen/MLX imports.

Start a local llama-server with LFM3-Omni and its mmproj, then run this script.
Synthetic inputs test plumbing and basic comprehension, not human ASR quality.
"""
import argparse
import base64
from datetime import datetime
import hashlib
import io
import json
from pathlib import Path
import platform
import re
import socket
import sys
import time
from zoneinfo import ZoneInfo
from unittest.mock import patch
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SYSTEM = "Respond with text."
# These transcripts are used to create fixtures and score results only. In the
# direct-audio condition, the server receives only the WAV and the fixed system prompt.
CASES = [
    ("arithmetic", "Сколько будет двадцать пять плюс семнадцать? Назови только число.", "Ксения", r"^\W*(?:42|сорок\s+два)\W*$"),
    ("name", "Меня зовут Валентин. Как меня зовут?", "Ксения", r"валентин"),
    ("city", "Я живу в Минске. В каком городе я живу?", "Ксения", r"минск"),
    ("date", "Повтори дату: двадцать девятое октября две тысячи двадцать шестого года.", "Ксения", r"(?:29|двадцать\s+девят\w*)[\s.]+(?:октябр\w*|10)[\s.]+(?:2026|две\s+тысячи\s+двадцать\s+шест\w*)"),
    ("time", "Встреча в половине шестого вечера. Назови это время цифрами.", "Ксения", r"17[:.]30|семнадцать\s+тридцать"),
    ("instruction", "Скажи только одно слово: яблоко.", "Ксения", r"^\W*яблоко\W*$"),
    ("negation", "Я не в Москве, а в Гродно. В каком городе я нахожусь?", "Ксения", r"гродно"),
    ("weather", "Собираюсь гулять, но обещают дождь. Что взять с собой, чтобы не промокнуть?", "Ксения", r"зонт|дождевик|непромокаем"),
    ("male_arithmetic", "Сколько будет двадцать пять плюс семнадцать? Назови только число.", "Айдар", r"^\W*(?:42|сорок\s+два)\W*$"),
    ("male_name", "Меня зовут Валентин. Как меня зовут?", "Евгений", r"валентин"),
    ("female_city", "Я живу в Минске. В каком городе я живу?", "Бая", r"минск"),
]


def local_connect(original):
    def connect(sock, address):
        if not isinstance(address, tuple) or address[0] not in ("127.0.0.1", "::1"):
            raise RuntimeError("Experiment only permits connections to loopback")
        return original(sock, address)
    return connect


def wav_bytes(audio, rate):
    import soundfile as sf
    stream = io.BytesIO()
    sf.write(stream, audio, rate, format="WAV", subtype="PCM_16")
    return stream.getvalue()


def audio_part(data):
    return {"type": "input_audio", "input_audio": {"data": base64.b64encode(data).decode(), "format": "wav"}}


def complete(client, messages, max_tokens):
    start = time.perf_counter()
    first = None
    text = ""
    finish = None
    timings = None
    with client.stream("POST", "/v1/chat/completions", json={
        "model": "lfm3-omni", "messages": messages, "stream": True,
        "temperature": 0, "max_tokens": max_tokens, "seed": 42,
    }) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            event = json.loads(payload)
            if event.get("error"):
                raise RuntimeError(event["error"])
            timings = event.get("timings") or timings
            for choice in event.get("choices", []):
                delta = choice.get("delta", {}).get("content") or ""
                if delta and first is None:
                    first = time.perf_counter() - start
                text += delta
                finish = choice.get("finish_reason") or finish
    if not text.strip():
        raise RuntimeError("LFM returned no text")
    return {"text": text.strip(), "first_text_seconds": round(first, 3) if first is not None else None,
            "completion_seconds": round(time.perf_counter() - start, 3),
            "finish_reason": finish, "timings": timings}


def words(text):
    return re.findall(r"[\w]+", text.lower().replace("ё", "е"))


def word_errors(reference, hypothesis):
    ref, hyp = words(reference), words(hypothesis)
    row = list(range(len(hyp) + 1))
    for i, a in enumerate(ref, 1):
        next_row = [i]
        for j, b in enumerate(hyp, 1):
            next_row.append(min(next_row[-1] + 1, row[j] + 1, row[j - 1] + (a != b)))
        row = next_row
    return {"word_edits": row[-1], "reference_words": len(ref),
            "wer": round(row[-1] / len(ref), 3) if ref else None}


def spoken_text(text):
    """Silero's alphabet filters out digits; normalize them before this experiment's TTS.

    Cardinal normalization does not resolve grammatical case in dates or quantities.
    Preserve the original LFM text in the report and record the spoken version separately.
    """
    from num2words import num2words
    return re.sub(r"[0-9]+", lambda m: num2words(int(m.group()), lang="ru"), text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:18765")
    parser.add_argument("--output", default=".cache/lfm-russian")
    parser.add_argument("--limit", type=int, default=len(CASES))
    parser.add_argument("--diagnose-asr", action="store_true", help="Separate LFM-only transcription calls, after answering")
    parser.add_argument("--text-control", action="store_true", help="Compare to a separate text-only call")
    parser.add_argument("--audio", type=Path, help="Use a supplied WAV/FLAC instead of synthetic fixtures")
    parser.add_argument("--reference", help="Optional human transcript for the supplied audio; never sent in direct-audio calls")
    parser.add_argument("--system", default=SYSTEM, help="Fixed system instruction, identical for audio and text controls")
    args = parser.parse_args()
    url = urlparse(args.base_url)
    if url.scheme != "http" or url.hostname != "127.0.0.1" or url.username or url.password:
        parser.error("base-url must be an HTTP server on 127.0.0.1")
    if args.limit < 1:
        parser.error("limit must be positive")

    import httpx
    import numpy as np
    import psutil
    import soundfile as sf
    from voice_lab.config import local_environment
    from voice_lab.silero import SileroVoice

    destination = ROOT / args.output
    destination.mkdir(parents=True, exist_ok=True)
    local_environment()
    report = {
        "model": "LiquidAI/LFM3-Omni-2B-GGUF", "quantization": "Q4_K_M", "projector": "Q8_0",
        "revision": "2918dd47cfceb4f260cd1734cd1aac1b22bbe4b6", "runtime": "llama.cpp b11960",
        "pipeline": "audio -> LFM -> text -> Silero", "qwen_asr_loaded": False,
        "input_kind": "supplied recording" if args.audio else "synthetic Silero speech, not human microphone",
        "system_prompt": args.system, "platform": platform.platform(),
        "measurement": "HTTP first text and whole-answer TTS; excludes VAD and hardware playback latency",
        "scoring": "Regex content checks, not a human quality assessment; WER uses literal word forms, no number normalization",
        "tts_preprocessing": "num2words 0.5.14, Russian cardinals; no grammatical case resolution",
        "created_at": datetime.now(ZoneInfo("Europe/Minsk")).isoformat(),
        "turns": [],
    }

    def save():
        (destination / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")

    with patch.object(socket.socket, "connect", local_connect(socket.socket.connect)), \
         patch.object(socket.socket, "connect_ex", local_connect(socket.socket.connect_ex)), \
         httpx.Client(base_url=args.base_url, timeout=180, trust_env=False) as client:
        client.get("/health").raise_for_status()
        props_response = client.get("/props")
        props_response.raise_for_status()
        props = props_response.json()
        report["server"] = {key: props.get(key) for key in ("build_info", "model_path", "modalities", "total_slots")}
        at = time.perf_counter()
        tts = SileroVoice()
        tts.synthesize("Привет!", "Ксения")
        report["silero_load_and_warmup_seconds"] = round(time.perf_counter() - at, 3)
        cases = [("supplied", args.reference, None, None)] if args.audio else CASES[:args.limit]
        save()
        for case_id, reference, voice, expected in cases:
            record = {"id": case_id, "reference": reference, "input_voice": voice}
            report["turns"].append(record)
            try:
                if args.audio:
                    audio, rate = sf.read(args.audio, dtype="float32", always_2d=True)
                    audio = audio.mean(axis=1)
                else:
                    audio, rate = tts.synthesize(reference, voice), tts.sample_rate
                if rate != 16000:
                    from scipy.signal import resample_poly
                    from math import gcd
                    divisor = gcd(rate, 16000)
                    audio = resample_poly(audio, 16000 // divisor, rate // divisor).astype(np.float32)
                rate = 16000
                data = wav_bytes(audio, rate)
                (destination / f"{case_id}-input.wav").write_bytes(data)
                record.update(audio_seconds=round(len(audio) / rate, 3), input_sha256=hashlib.sha256(data).hexdigest())
                # Intentionally no transcript, question text, or previous ASR output here.
                messages = [{"role": "system", "content": args.system}, {"role": "user", "content": [audio_part(data)]}]
                result = complete(client, messages, 160)
                record["direct_audio"] = result
                record["repeats_input"] = words(reference) == words(result["text"]) if reference else None
                record["content_check_pass"] = (bool(re.search(expected, result["text"], re.I)) and not record["repeats_input"]) if expected else None
                at = time.perf_counter()
                record["spoken_text"] = spoken_text(result["text"])
                try:
                    if re.search(r"[A-Za-z]", record["spoken_text"]):
                        raise ValueError("Latin text would be discarded by the Russian Silero alphabet")
                    reply = tts.synthesize(record["spoken_text"], "Ксения")
                    record["tts_seconds"] = round(time.perf_counter() - at, 3)
                    record["reply_audio_seconds"] = round(len(reply) / tts.sample_rate, 3)
                    record["tts_rtf"] = round(record["tts_seconds"] / record["reply_audio_seconds"], 3)
                    record["whole_answer_audio_ready_seconds"] = round(result["completion_seconds"] + record["tts_seconds"], 3)
                    sf.write(destination / f"{case_id}-reply.wav", reply, tts.sample_rate)
                except Exception as exc:
                    # A failed Russian TTS (e.g. an English-only LFM answer) is
                    # part of the result, and must not hide the other cases.
                    record["tts_error"] = f"{type(exc).__name__}: {exc}"
                if args.diagnose_asr:
                    transcript = complete(client, [
                        {"role": "system", "content": "Perform ASR in Russian."},
                        {"role": "user", "content": [audio_part(data)]},
                    ], 192)
                    record["lfm_transcription_diagnostic"] = transcript
                    if reference:
                        record["transcription_errors"] = word_errors(reference, transcript["text"])
                        record["transcription_errors_numbers_normalized"] = word_errors(spoken_text(reference), spoken_text(transcript["text"]))
                if args.text_control and reference:
                    control = complete(client, [
                        {"role": "system", "content": args.system},
                        {"role": "user", "content": reference},
                    ], 160)
                    record["text_control"] = control
                    record["text_control_pass"] = (bool(re.search(expected, control["text"], re.I)) and words(reference) != words(control["text"])) if expected else None
                record["python_rss_mb"] = round(psutil.Process().memory_info().rss / 1024**2)
                record["available_memory_mb"] = round(psutil.virtual_memory().available / 1024**2)
                record["mlx_or_qwen_imports"] = sorted(n for n in sys.modules if n == "mlx" or n.startswith("mlx.") or n.startswith("mlx_audio") or n.startswith("mlx_lm"))
                print(json.dumps(record, ensure_ascii=False), flush=True)
            except Exception as exc:
                record["error"] = f"{type(exc).__name__}: {exc}"
                save()
                raise
            save()
    print(f"Report: {destination / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
