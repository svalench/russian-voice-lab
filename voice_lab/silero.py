"""Local Russian Silero package; no Hub calls or downloads at runtime."""
import hashlib
from html import escape
import re

from .config import SILERO_FILE, SILERO_SHA256, SILERO_VOICES, model_path


def prepare_silero_text(text):
    """Pronunciation markup stays inside the synthesizer, never in chat text."""
    return re.sub(r"\b(?:алютех|alutech)\b", "алют+ех", text, flags=re.IGNORECASE)


class SileroVoice:
    sample_rate = 48000

    def __init__(self):
        path = model_path("silero") / SILERO_FILE
        ready = path.parent / ".ready"
        if not path.exists() or not ready.exists():
            raise RuntimeError("Нет русского голоса Silero. Выполните ./scripts/setup.sh --natural-voice")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != SILERO_SHA256 or ready.read_text().strip() != SILERO_SHA256:
            raise RuntimeError("Повреждён файл Silero. Повторите ./scripts/setup.sh --natural-voice")
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("Нет PyTorch для Silero. Выполните ./scripts/setup.sh --natural-voice") from exc
        torch.set_num_threads(4)
        self.torch = torch
        self.model = torch.package.PackageImporter(str(path)).load_pickle("tts_models", "model")
        self.model.to(torch.device("cpu"))
        available = set(self.model.speakers)
        self.voices = [name for name, speaker in SILERO_VOICES.items() if speaker in available]
        if not self.voices:
            raise RuntimeError("В пакете Silero нет ожидаемых русских голосов")

    def synthesize(self, text, voice, speech_rate="normal"):
        if voice not in self.voices:
            raise ValueError("Неизвестный голос Silero")
        if speech_rate not in ("slow", "normal", "fast"):
            raise ValueError("Неизвестный темп речи")
        prepared = prepare_silero_text(text)
        content = {"text": prepared} if speech_rate == "normal" else {
            "ssml_text": f'<speak><prosody rate="{speech_rate}">{escape(prepared)}</prosody></speak>'}
        with self.torch.inference_mode():
            audio = self.model.apply_tts(
                **content, speaker=SILERO_VOICES[voice], sample_rate=self.sample_rate,
                put_accent=True, put_yo=True,
            )
        return audio.detach().cpu().numpy().astype("float32", copy=False)
