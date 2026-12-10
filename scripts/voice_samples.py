"""Create synthetic offline listening samples and measure TTS only (no microphone)."""
import argparse
import json
from pathlib import Path
import socket
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from voice_lab.config import local_environment
from voice_lab.silero import SileroVoice


def blocked(*args, **kwargs):
    raise RuntimeError("Network blocked during offline voice check")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=".cache/voice-samples")
    args = parser.parse_args()
    import soundfile as sf

    destination = ROOT / args.output
    destination.mkdir(parents=True, exist_ok=True)
    local_environment()
    text = "Привет! Давай спокойно поговорим по-русски. Сегодня идёт дождь, а завтра мы встретимся в половине шестого. Как прошёл твой день?"
    report = {"text": text, "offline": True, "input": "fixed synthetic text, no microphone", "voices": []}
    with patch.object(socket.socket, "connect", blocked), patch.object(socket.socket, "connect_ex", blocked):
        at = time.perf_counter()
        voice = SileroVoice()
        report["load_seconds"] = round(time.perf_counter() - at, 3)
        # Warm up CPU kernels; this time is included separately in the report.
        at = time.perf_counter()
        voice.synthesize("Привет!", voice.voices[0])
        report["warmup_seconds"] = round(time.perf_counter() - at, 3)
        from voice_lab.config import SILERO_VOICES
        for name in voice.voices:
            at = time.perf_counter()
            audio = voice.synthesize(text, name)
            seconds = time.perf_counter() - at
            duration = len(audio) / voice.sample_rate
            filename = f"silero-{SILERO_VOICES[name]}.wav"
            sf.write(destination / filename, audio, voice.sample_rate)
            record = {"voice": name, "file": filename, "synthesis_seconds": round(seconds, 3),
                      "audio_seconds": round(duration, 3), "rtf": round(seconds / duration, 3)}
            report["voices"].append(record)
            print(json.dumps(record, ensure_ascii=False), flush=True)
    (destination / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
