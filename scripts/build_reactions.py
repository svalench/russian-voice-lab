"""Prepare local Silero listening clips; never records a microphone."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import soundfile as sf
from voice_lab.silero import SileroVoice


def main():
    voice = SileroVoice()
    destination = ROOT / "web/assets/reactions"
    destination.mkdir(parents=True, exist_ok=True)
    manifest = {"_search": {}, "_thinking": {}}
    for index, name in enumerate(voice.voices):
        files = []
        for kind, text in (("ugu", "Угу."), ("tak", "Так."), ("lookup", "Сейчас уточню."), ("mm", "М-м.")):
            filename = f"{index}-{kind}.wav"
            sf.write(destination / filename, voice.synthesize(text, name), voice.sample_rate)
            if kind in ("ugu", "tak"):
                files.append(filename)
        manifest[name] = files
        manifest["_search"][name] = [f"{index}-lookup.wav"]
        manifest["_thinking"][name] = [f"{index}-mm.wav", f"{index}-tak.wav"]
    temporary = destination / "manifest.tmp"
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(destination / "manifest.json")
    samples = ROOT / ".cache/voice-samples"
    samples.mkdir(parents=True, exist_ok=True)
    parts = []
    for filename in manifest["Ксения"]:
        audio, rate = sf.read(destination / filename, dtype="float32")
        parts.extend((audio, np.zeros(int(rate * .35), dtype=np.float32)))
    sf.write(samples / "reactions.wav", np.concatenate(parts), voice.sample_rate)
    sf.write(samples / "reaction-mm-check.wav", voice.synthesize("М-м.", "Ксения"), voice.sample_rate)
    sf.write(samples / "search-reaction.wav", voice.synthesize("Сейчас уточню.", "Ксения"), voice.sample_rate)
    print(f"Prepared reactions for {len(voice.voices)} voices; samples: {samples}")


if __name__ == "__main__":
    main()
