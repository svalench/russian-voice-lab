"""Real text API + local speech benchmark. Credentials come only from environment."""
import argparse
import asyncio
import json
from pathlib import Path
import statistics
import sys
from threading import Event
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.signal import resample_poly
from voice_lab.engine import run_turn
from voice_lab.remote import ALUTECH_PROMPT, RemoteEngine
from voice_lab.server import create_app
from scripts.remote_demo import LocalServer, synthetic_call

CASES = [
    ("Нужны гаражные ворота в Минске.", []),
    ("Хочу заказать роллеты, объект в Бресте.", []),
    ("Нужна автоматика для ворот в Гродно.", []),
    ("На объект в Витебске нужны секционные ворота.", []),
    ("Нужны гаражные ворота.", []),
    ("Установка будет в Борисове Минской области.", [
        {"role": "user", "content": "Нужны гаражные ворота."},
        {"role": "assistant", "content": "В каком городе находится объект?"}]),
    ("Я сам в Минске, а ставить надо в Борисове.", [
        {"role": "user", "content": "Нужны гаражные ворота в Минске."},
        {"role": "assistant", "content": "Гаражные ворота для объекта в Минске, верно?"}]),
]


def summarize(rows):
    fields = ("asr_ms", "content_token_ms", "first_phrase_ms", "first_phrase_generation_ms",
              "first_tts_chunk_ms", "first_audio_ms", "tts_ms", "total_ms")
    return {field: {"median": round(statistics.median(values)), "min": min(values), "max": max(values)}
            for field in fields if (values := [r["timing"][field] for r in rows if field in r["timing"]])}


def measure(engine, audio, text, history, label, instruction=""):
    events, stamps = [], {}
    start = time.perf_counter()

    def emit(event):
        kind = event["type"]
        elapsed = round((time.perf_counter() - start) * 1000)
        if kind == "text_delta" and event.get("text", "").strip():
            stamps.setdefault("content_token", elapsed)
        if kind in ("transcript", "phrase", "audio"):
            stamps.setdefault(kind, elapsed)
        if kind != "audio":
            events.append(event)

    run_turn(engine, audio, history, instruction, "Ксения", Event(), emit, response_style="brief")
    if error := next((e for e in events if e["type"] == "error"), None):
        raise RuntimeError(error["message"])
    metrics = next(e for e in events if e["type"] == "metrics")
    timing = {k: metrics[k] for k in ("asr_ms", "first_audio_ms", "tts_ms", "total_ms")}
    timing.update(content_token_ms=stamps["content_token"] - stamps["transcript"],
                  first_phrase_ms=stamps["phrase"],
                  first_phrase_generation_ms=stamps["phrase"] - stamps["transcript"],
                  first_tts_chunk_ms=stamps["audio"] - stamps["phrase"])
    row = {"label": label, "input": text,
           "recognized": next(e["text"] for e in events if e["type"] == "transcript"),
           "answer": "".join(e["text"] for e in events if e["type"] == "text_delta"),
           "first_phrase": next(e["text"] for e in events if e["type"] == "phrase"), "timing": timing}
    print(json.dumps(row, ensure_ascii=False), flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=".cache/remote-live")
    parser.add_argument("--resume", action="store_true", help="Keep completed checks after an interrupted benchmark")
    args = parser.parse_args()
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=True)
    report_path = output / "report.json"
    report = json.loads(report_path.read_text()) if args.resume and report_path.exists() else {"remote_model": "qwen4-35b-a3b-ud-q3_k_xl", "real_api": True,
              "api_server": "PolyStrata (same user-confirmed server throughout; no engine comparison)",
              "speech": "real Qwen3-ASR and Silero; synthetic input; no microphone or phone calls",
              "timing_scope": "ready 16kHz utterance to server PCM; excludes utterance duration, VAD, playback device; first API call is not guaranteed a cold server model",
              "remote": [], "local": []}

    def save():
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")

    engine = RemoteEngine()
    began = time.perf_counter()
    engine.load()
    if engine.status["state"] != "ready":
        raise RuntimeError(engine.status["error"])
    report["load_seconds"] = round(time.perf_counter() - began, 2)
    save()
    print("Real API and local speech models ready", flush=True)
    inputs = []
    for i, (text, history) in enumerate(CASES):
        fixture = output / f"input-{i}.npy"
        if fixture.exists():
            audio = np.load(fixture)
        else:
            audio = resample_poly(engine.tts.synthesize(text, "Ксения"), 1, 3).astype(np.float32)
            np.save(fixture, audio)
        inputs.append(audio)
        if i < len(report["remote"]):
            continue
        try:
            row = measure(engine, audio, text, history, "first" if i == 0 else "warm")
        except Exception as error:
            report.setdefault("failed_attempts", []).append({"case": i, "error": type(error).__name__, "stage": "remote cycle"})
            save()
            raise
        report["remote"].append(row)
        report["remote_warm_summary"] = summarize(report["remote"][1:])
        save()

    # Full WebSocket session: actual upstream generation and PCM receipts, no audio device.
    engine.load = lambda: None
    if "interruption" not in report:
        with LocalServer(create_app(engine)) as server:
            events, audio, cancel_ms = asyncio.run(synthetic_call(server.port, inputs[0], inputs[-1]))
        transcripts = [e["text"] for e in events if e["type"] == "transcript"]
        current = max(e.get("turn_id", 0) for e in events)
        answer = "".join(e["text"] for e in events if e["type"] == "text_delta" and e["turn_id"] == current)
        assert cancel_ms is not None and audio
        report["interruption"] = {"transcripts": transcripts, "answer": answer,
            "cancel_ack_ms": cancel_ms, "no_stale_audio_after_ack": True,
            "correction_city_preserved": "борис" in transcripts[-1].lower() and "борис" in answer.lower(),
            "metrics": [e for e in events if e["type"] == "metrics"]}
    print(json.dumps({"interruption": report["interruption"]}, ensure_ascii=False), flush=True)
    save()

    # Same input PCM, ASR, Silero, phrase splitting; local default small LLM.
    # Reuse already loaded speech models, avoiding duplicate ASR/TTS allocations.
    from mlx_lm import load
    from voice_lab.config import model_path
    from voice_lab.engine import MLXEngine
    from voice_lab.lfm import LFMEngine
    local = MLXEngine(tts_backend="silero", llm_profile="small")
    local.mx, local.asr, local.tts, local.voices = engine.mx, engine.asr, engine.tts, engine.voices
    local.llm, local.tokenizer = load(str(model_path("llm", "small")))
    # Shared speech normalization avoids Latin/number differences in the comparison.
    local.speak = lambda text, voice, cancel: LFMEngine.speak(local, text, voice, cancel)
    report["local_model"] = local.model_ids["llm"]
    report["comparison_limit"] = "same PCM, speech models and ALUTECH instruction; local production sampling/token cap differ from remote; sequential run with changing load"
    for i, ((text, history), audio) in enumerate(zip(CASES, inputs)):
        if i < len(report["local"]):
            continue
        report["local"].append(measure(local, audio, text, history, "first" if i == 0 else "warm", ALUTECH_PROMPT))
        report["local_warm_summary"] = summarize(report["local"][1:])
        save()
    print(json.dumps({"remote_warm_summary": report["remote_warm_summary"],
                      "local_warm_summary": report["local_warm_summary"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
