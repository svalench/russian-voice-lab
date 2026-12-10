from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]
LLM_MODELS = {
    "small": "mlx-community/Qwen3-1.7B-4bit",
    "4b": "mlx-community/Qwen3-4B-Instruct-2507-4bit",
}
MODELS = {
    "asr": "mlx-community/Qwen3-ASR-0.6B-4bit",
    "llm": LLM_MODELS["small"],
    "tts": "mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-4bit",
}
VOICES = ["Ryan", "Aiden", "Vivian", "Serena", "Uncle_Fu", "Dylan", "Eric", "Ono_Anna", "Sohee"]
PIPER_REPO = "rhasspy/piper-voices"
PIPER_PREFIX = "ru/ru_RU/irina/medium"
PIPER_FILE = "ru_RU-irina-medium.onnx"
SILERO_FILE = "v5_6_ru.pt"
SILERO_URL = f"https://models.silero.ai/models/tts/ru/{SILERO_FILE}"
SILERO_BYTES = 147664410
SILERO_SHA256 = "04cc9b1d08ce38bcaa9d02c488d80d3e6806d17f7eaa7c95982f36a3cbf50b2e"
SILERO_VOICES = {"Ксения": "xenia", "Бая": "baya", "Ксения 2": "kseniya", "Айдар": "aidar", "Евгений": "eugene"}
SYSTEM_PROMPT = (
    "Ты дружелюбный собеседник. Всегда отвечай на русском языке, естественно. "
    "Не используй Markdown, списки и эмодзи: "
    "твой ответ будет произнесён вслух. Не выдумывай факты."
)
RESPONSE_STYLES = {
    "brief": {"max_tokens": 256, "instruction": "Отвечай кратко, обычно одним-тремя предложениями."},
    "detailed": {
        "max_tokens": 768,
        "instruction": (
            "Давай содержательные, развёрнутые ответы: поясняй мысль и приводи полезный пример, "
            "обычно четырьмя-восемью предложениями. На простой вопрос можно ответить короче. "
            "Не задавай встречный вопрос вместо ответа. Если пользователь просит другую длину, учитывай это."
        ),
    },
}


def local_environment():
    os.environ["HF_HOME"] = str(ROOT / ".cache/huggingface")
    os.environ["TORCH_HOME"] = str(ROOT / ".cache/torch")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"


def select_llm(profile=None):
    profile = profile or os.environ.get("VOICE_LAB_LLM", "small")
    if profile not in LLM_MODELS:
        raise ValueError("VOICE_LAB_LLM: ожидается small или 4b")
    return profile


def model_key(name, llm_profile=None):
    if name == "llm" and select_llm(llm_profile) == "small":
        return "llm-small"
    return name


def model_path(name, llm_profile=None):
    return ROOT / ".models" / model_key(name, llm_profile)
