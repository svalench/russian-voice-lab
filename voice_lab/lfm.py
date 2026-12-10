"""Direct audio conversation through local llama.cpp, with Russian Silero output."""
import base64
import io
import json
import os
import re
from urllib.parse import urlparse

from .config import RESPONSE_STYLES, SILERO_FILE, SYSTEM_PROMPT, local_environment
from .engine import check_cancel

MODEL = "LiquidAI/LFM3-Omni-2B-GGUF"
TEXT_MODEL = "LiquidAI/LFM3-1.7B-GGUF"
SYSTEM = "Respond with text. Always answer in Russian. Follow the instructions in the user message."


def visible_response(chunks):
    """Do not expose thinking blocks or stray tags, even across token boundaries."""
    buffer = ""
    thinking = False
    tags = ("<think>", "</think>")
    for chunk in chunks:
        buffer += chunk
        while buffer:
            if thinking:
                end = buffer.find(tags[1])
                if end < 0:
                    buffer = buffer[-(len(tags[1]) - 1):]
                    break
                buffer = buffer[end + len(tags[1]):]
                thinking = False
                continue
            start = buffer.find("<")
            if start < 0:
                yield buffer
                buffer = ""
                break
            if start:
                yield buffer[:start]
                buffer = buffer[start:]
            if buffer.startswith(tags[0]):
                buffer = buffer[len(tags[0]):]
                thinking = True
            elif buffer.startswith(tags[1]):
                buffer = buffer[len(tags[1]):]
            elif any(tag.startswith(buffer) for tag in tags):
                break
            else:
                yield buffer[0]
                buffer = buffer[1:]
    if buffer and not thinking and not any(tag.startswith(buffer) for tag in tags):
        yield buffer


def encode_audio(audio):
    import soundfile as sf
    stream = io.BytesIO()
    sf.write(stream, audio, 16000, format="WAV", subtype="PCM_16")
    return stream.getvalue()


def audio_content(wav):
    return [{"type": "input_audio", "input_audio": {
        "data": base64.b64encode(wav).decode("ascii"), "format": "wav",
    }}]


def normalize_speech(text):
    from num2words import num2words
    # Keep the brand pronounceable before generic Latin letter spelling.
    # Silero adds its private stress markup later; history keeps the original text.
    text = re.sub(r"\bALUTECH\b", "Алютех", text, flags=re.IGNORECASE)
    text = re.sub(r"[0-9]+", lambda m: num2words(int(m.group()), lang="ru"), text)
    text = re.sub(r"[`*_#]", "", text).strip()
    # Preserve Russian answers containing a brand or abbreviation instead of
    # rejecting the entire phrase. Unknown Latin words are spelled letter by letter.
    brands = {"lfm": "эл эф эм", "liquid": "Ликвид", "ai": "эй ай", "liquidai": "Ликвид эй ай",
              "foundation": "Фаундейшн", "model": "модел",
              "python": "Пайтон", "qwen": "Квен", "chatgpt": "Чат джи пи ти"}
    names = dict(zip("abcdefghijklmnopqrstuvwxyz", [
        "эй", "би", "си", "ди", "и", "эф", "джи", "эйч", "ай", "джей", "кей", "эл", "эм",
        "эн", "оу", "пи", "кью", "ар", "эс", "ти", "ю", "ви", "дабл ю", "икс", "уай", "зед",
    ]))
    text = re.sub(r"[A-Za-z]+", lambda m: brands.get(m.group().lower()) or " ".join(names[ch] for ch in m.group().lower()), text)
    if not re.search("[А-Яа-яЁё]", text):
        raise ValueError("LFM не вернула русский текст для озвучки.")
    return text


class LFMEngine:
    backend = "lfm"
    direct_audio = True
    llm_profile = "lfm"
    model_label = "LFM3 Omni 2B · прямое аудио"
    tts_backend = "silero"
    default_response_style = "brief"
    recover_partial_history = False

    def __init__(self, base_url=None):
        self.base_url = base_url or os.environ.get("VOICE_LAB_LFM_URL", "http://127.0.0.1:18765")
        url = urlparse(self.base_url)
        if url.scheme != "http" or url.hostname != "127.0.0.1" or url.username or url.password:
            raise ValueError("VOICE_LAB_LFM_URL должен указывать на http://127.0.0.1")
        self.context_tokens = int(os.environ.get("VOICE_LAB_CONTEXT", "4096"))
        if not 2048 <= self.context_tokens <= 16384:
            raise ValueError("VOICE_LAB_CONTEXT: ожидается от 2048 до 16384 токенов")
        self.context_usage = None
        self.model_ids = {"audio": MODEL, "llm": MODEL, "tts": f"silero/{SILERO_FILE}"}
        self.status = {"state": "loading", "models": {"lfm": "waiting", "tts": "waiting"}, "error": None}

    def client(self):
        import httpx
        return httpx.Client(base_url=self.base_url, trust_env=False, timeout=90)

    def load(self):
        local_environment()
        try:
            self.status["models"]["lfm"] = "loading"
            with self.client() as client:
                client.get("/health").raise_for_status()
                response = client.get("/props")
                response.raise_for_status()
                props = response.json()
                if not props.get("modalities", {}).get("audio") or "LFM3-Omni-2B" not in props.get("model_path", ""):
                    raise RuntimeError("На локальном сервере не загружена LFM3-Omni с аудиомодулем")
            self.status["models"]["lfm"] = "ready"
            self.status["models"]["tts"] = "loading"
            from .silero import SileroVoice
            self.tts = SileroVoice()
            self.voices = self.tts.voices
            self.tts.synthesize("Привет!", self.voices[0])
            # Fail during preparation, rather than after the first numeric answer.
            normalize_speech("42")
            self.status["models"]["tts"] = "ready"
            self.status["state"] = "ready"
        except Exception as exc:
            self.status.update(state="error", error=f"Не удалось загрузить LFM/Silero: {exc}")

    def messages(self, client, history, instruction, wav, response_style, cancel):
        limit = RESPONSE_STYLES[response_style]["max_tokens"]
        length = "Keep the answer brief." if response_style == "brief" else "Give a detailed answer, usually four to eight sentences."
        system = SYSTEM + "\n" + length
        if instruction.strip():
            system += "\n" + instruction[:2000]
        messages = [{"role": "system", "content": system}]
        for previous in history:
            if "_user_audio" in previous:
                messages.append({"role": "user", "content": audio_content(previous["_user_audio"])})
            else:
                messages.append({"role": previous["role"], "content": previous["content"]})
        messages.append({"role": "user", "content": audio_content(wav)})
        return self.fit_context(client, messages, limit, cancel)

    def fit_context(self, client, messages, limit, cancel):
        omitted = 0
        while True:
            check_cancel(cancel)
            response = client.post("/v1/chat/completions/input_tokens", json={"messages": messages})
            response.raise_for_status()
            size = response.json()["input_tokens"]
            if size + limit <= self.context_tokens:
                self.context_usage = {"limit_tokens": self.context_tokens, "prompt_tokens": size,
                                      "response_reserve_tokens": limit, "omitted_messages": omitted}
                return messages
            if len(messages) <= 2:
                raise ValueError("Реплика слишком длинная для окна LFM. Скажите короче.")
            # Remove the oldest user turn and its (actually heard) assistant reply.
            del messages[1]
            omitted += 1
            if len(messages) > 2 and messages[1]["role"] == "assistant":
                del messages[1]
                omitted += 1

    def stream(self, client, messages, cancel, max_tokens, **sampling):
        check_cancel(cancel)
        with client.stream("POST", "/v1/chat/completions", json={
            "model": "lfm3-omni", "messages": messages, "stream": True,
            "temperature": 0, "seed": 42, "max_tokens": max_tokens,
            **sampling,
        }) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                check_cancel(cancel)
                if not line.startswith("data: "):
                    continue
                payload = line[6:]
                if payload == "[DONE]":
                    return
                event = json.loads(payload)
                if event.get("error"):
                    raise RuntimeError(str(event["error"]))
                for choice in event.get("choices", []):
                    text = choice.get("delta", {}).get("content") or ""
                    if text:
                        yield text

    def respond_audio(self, history, instruction, wav, cancel, response_style="brief"):
        with self.client() as client:
            messages = self.messages(client, history, instruction, wav, response_style, cancel)
            yield from self.stream(client, messages, cancel, RESPONSE_STYLES[response_style]["max_tokens"])

    def transcribe(self, audio, cancel):
        """Only reconstruct a partially played assistant phrase, using LFM itself."""
        with self.client() as client:
            return "".join(self.stream(client, [
                {"role": "system", "content": "Perform ASR in Russian."},
                {"role": "user", "content": audio_content(encode_audio(audio))},
            ], cancel, min(768, max(48, int(len(audio) / 16000 * 14) + 32)))).strip()

    def speak(self, text, voice, cancel, speech_rate="normal"):
        check_cancel(cancel)
        spoken = normalize_speech(text)
        while spoken:
            # Spelling Latin words can expand the text considerably. Keep the
            # resulting TTS calls bounded and cancellable between these pieces.
            end = len(spoken) if len(spoken) <= 240 else spoken.rfind(" ", 0, 240)
            if end <= 0:
                end = 240
            part, spoken = spoken[:end].strip(), spoken[end:].lstrip()
            check_cancel(cancel)
            samples = self.tts.synthesize(part, voice) if speech_rate == "normal" else self.tts.synthesize(part, voice, speech_rate=speech_rate)
            size = int(self.tts.sample_rate * 0.32)
            for offset in range(0, len(samples), size):
                check_cancel(cancel)
                yield samples[offset:offset + size], self.tts.sample_rate

    def clear_cache(self):
        # llama.cpp owns its bounded KV state; no MLX runtime is imported.
        pass


class LFMPipelineEngine(LFMEngine):
    """Omni transcribes; an independent text-only LFM generates the answer."""
    backend = "lfm-text"
    direct_audio = False
    llm_profile = "lfm3-text"
    model_label = "LFM3 1.7B · Omni ASR · Silero"
    backend_note = "Речь расшифровывает LFM3-Omni. Ответ по тексту формирует отдельная LFM3-1.7B, озвучивает Silero."

    def __init__(self, base_url=None, text_url=None):
        super().__init__(base_url)
        self.text_url = text_url or os.environ.get("VOICE_LAB_LFM_TEXT_URL", "http://127.0.0.1:18766")
        url = urlparse(self.text_url)
        if url.scheme != "http" or url.hostname != "127.0.0.1" or url.username or url.password:
            raise ValueError("VOICE_LAB_LFM_TEXT_URL должен указывать на http://127.0.0.1")
        self.model_ids = {"asr": MODEL, "llm": TEXT_MODEL, "tts": f"silero/{SILERO_FILE}"}

    def text_client(self):
        import httpx
        return httpx.Client(base_url=self.text_url, trust_env=False, timeout=90)

    def load(self):
        super().load()
        self.status["models"]["asr"] = self.status["models"].pop("lfm")
        self.status["models"]["llm"] = "waiting"
        if self.status["state"] != "ready":
            return
        self.status["state"] = "loading"
        self.status["models"]["llm"] = "loading"
        try:
            with self.text_client() as client:
                client.get("/health").raise_for_status()
                response = client.get("/props")
                response.raise_for_status()
                if "LFM3-1.7B-" not in response.json().get("model_path", ""):
                    raise RuntimeError("На текстовом сервере не загружена LFM3-1.7B")
            self.status["models"]["llm"] = "ready"
            self.status["state"] = "ready"
        except Exception as exc:
            self.status.update(state="error", error=f"Не удалось загрузить текстовую LFM3: {exc}")

    def respond(self, history, instruction, user, cancel, response_style="brief"):
        style = RESPONSE_STYLES[response_style]
        system = SYSTEM_PROMPT + "\n" + style["instruction"] + "\n" + instruction[:2000]
        messages = [{"role": "system", "content": system}]
        messages.extend({"role": previous["role"], "content": previous["content"]} for previous in history)
        messages.append({"role": "user", "content": user})
        with self.text_client() as client:
            messages = self.fit_context(client, messages, style["max_tokens"], cancel)
            stream = self.stream(
                client, messages, cancel, style["max_tokens"], model="lfm3-text",
                temperature=0.1, top_k=50, repeat_penalty=1.1,
                chat_template_kwargs={"enable_thinking": False}, reasoning_format="deepseek",
            )
            try:
                yield from visible_response(stream)
            finally:
                stream.close()
