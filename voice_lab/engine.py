"""All MLX operations live on the server's single inference thread."""
import re
import time
import os
from threading import Event

from .config import LLM_MODELS, MODELS, PIPER_FILE, PIPER_PREFIX, PIPER_REPO, RESPONSE_STYLES, SILERO_FILE, SYSTEM_PROMPT, VOICES, local_environment, model_path, select_llm


class Cancelled(Exception):
    pass


def check_cancel(cancel):
    if cancel.is_set():
        raise Cancelled()


def phrase_boundary(text, final=False, first=False):
    """Keep sentence intonation; split only unusually long sentences into clauses."""
    match = re.search(r"[.!?;:\n]\s", text)
    if match:
        return match.end()
    if len(text) >= 240:
        clauses = list(re.finditer(r",\s|\s[—–]\s", text[:220]))
        if clauses and clauses[-1].end() >= 80:
            return clauses[-1].end()
        cut = text.rfind(" ", 100, 220)
        if cut > 0:
            return cut + 1
    return len(text) if final else 0


class MLXEngine:
    def __init__(self, tts_backend=None, llm_profile=None, context_tokens=None):
        self.llm_profile = select_llm(llm_profile)
        self.context_tokens = int(context_tokens or os.environ.get("VOICE_LAB_CONTEXT", 8192 if self.llm_profile == "4b" else 4096))
        if not 2048 <= self.context_tokens <= 16384:
            raise ValueError("VOICE_LAB_CONTEXT: ожидается от 2048 до 16384 токенов")
        self.context_usage = None
        self.tts_backend = tts_backend or os.environ.get("VOICE_LAB_TTS", "silero")
        if self.tts_backend not in ("qwen", "piper", "silero"):
            raise ValueError("VOICE_LAB_TTS: ожидается silero, qwen или piper")
        self.model_ids = dict(MODELS)
        self.model_ids["llm"] = LLM_MODELS[self.llm_profile]
        if self.tts_backend == "piper":
            self.model_ids["tts"] = f"{PIPER_REPO}/{PIPER_PREFIX}/{PIPER_FILE}"
        elif self.tts_backend == "silero":
            self.model_ids["tts"] = f"silero/{SILERO_FILE}"
        self.cached_tokens = []
        self.prompt_cache = None
        self.history_drop = 0
        self.history_anchor = None
        self.status = {"state": "loading", "models": {k: "waiting" for k in MODELS}, "error": None}

    def load(self):
        local_environment()
        try:
            import mlx.core as mx
            from mlx_audio.stt.utils import load_model as load_asr
            from mlx_audio.tts.utils import load_model as load_tts
            from mlx_lm import load

            self.mx = mx
            for key, loader in (("asr", load_asr), ("llm", load), ("tts", load_tts)):
                self.status["models"][key] = "loading"
                if key == "tts" and self.tts_backend == "silero":
                    from .silero import SileroVoice
                    self.tts = SileroVoice()
                    self.tts.synthesize("Привет!", self.tts.voices[0])
                    self.status["models"][key] = "ready"
                    continue
                if key == "tts" and self.tts_backend == "piper":
                    import onnxruntime
                    onnxruntime.disable_telemetry_events()
                    from piper import PiperVoice
                    path = model_path("piper") / PIPER_PREFIX / PIPER_FILE
                    if not path.exists():
                        raise RuntimeError("Нет голоса Ирина. Выполните ./scripts/setup.sh --fast-voice")
                    self.tts = PiperVoice.load(path)
                    self.status["models"][key] = "ready"
                    continue
                path = model_path(key, self.llm_profile)
                if not (path / "config.json").exists() or not (path / ".ready").exists():
                    raise RuntimeError(f"Модель {key} не найдена. Выполните ./scripts/setup.sh")
                value = loader(str(path))
                if key == "llm":
                    self.llm, self.tokenizer = value
                else:
                    setattr(self, key, value)
                self.status["models"][key] = "ready"
            if self.asr._tokenizer is None or self.asr._feature_extractor is None:
                raise RuntimeError("Не загружен токенизатор распознавания")
            if self.tts_backend == "qwen":
                if self.tts.tokenizer is None or self.tts.speech_tokenizer is None:
                    raise RuntimeError("Не загружен речевой токенизатор TTS")
                available = {s.lower() for s in self.tts.supported_speakers}
                self.voices = [v for v in VOICES if v.lower() in available]
            elif self.tts_backend == "silero":
                self.voices = self.tts.voices
            else:
                self.voices = ["Ирина"]
            self.memory_stats()
            self.status["state"] = "ready"
        except Exception as exc:
            self.status.update(state="error", error=f"Не удалось загрузить модели: {exc}")

    def transcribe(self, audio, cancel):
        check_cancel(cancel)
        # Qwen3-ASR consumes mono audio at 16 kHz; no temporary recording on disk.
        # Decode the whole token sequence to preserve Cyrillic UTF-8 fragments,
        # and check cancellation between tokens instead of blocking on a turn.
        from mlx_lm.sample_utils import make_logits_processors
        tokens = []
        stream = self.asr.stream_generate(
            audio, language="Russian", max_tokens=min(768, max(64, int(len(audio) / 16000 * 14) + 32)),
            logits_processors=make_logits_processors(repetition_penalty=1.1, repetition_context_size=64),
        )
        try:
            for token, _ in stream:
                check_cancel(cancel)
                tokens.append(int(token))
                if len(tokens) >= 20 and len(set(tokens[-20:])) <= 3:
                    raise RuntimeError("Распознавание зациклилось. Повторите реплику чётче; проверьте микрофон и наушники.")
        finally:
            stream.close()
        check_cancel(cancel)
        return self.asr._tokenizer.decode(tokens, skip_special_tokens=True).strip()

    def messages(self, history, instruction, user, response_style="detailed"):
        style = RESPONSE_STYLES[response_style]
        budget = self.context_tokens - style["max_tokens"]
        # Reclaim a small block to preserve the reusable prefix over several turns.
        target = budget - min(1024, self.context_tokens // 8)
        anchor = (history[0]["content"] if history else None, instruction)
        if anchor != self.history_anchor or self.history_drop > len(history):
            self.history_drop = 0
            self.history_anchor = anchor
        messages = [{"role": "system", "content": SYSTEM_PROMPT + "\n" + style["instruction"] + "\n" + instruction[:2000]}]
        messages.extend(history[self.history_drop:])
        messages.append({"role": "user", "content": user})
        compact = False
        while True:
            prompt = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
            )
            size = len(self.tokenizer.encode(prompt))
            if size <= (target if compact else budget) or (compact and len(messages) <= 2 and size <= budget):
                self.context_usage = {
                    "limit_tokens": self.context_tokens, "prompt_tokens": size,
                    "response_reserve_tokens": style["max_tokens"],
                    "omitted_messages": self.history_drop,
                }
                return prompt
            compact = True
            if len(messages) <= 2:
                raise RuntimeError("Слишком длинная реплика. Скажите короче.")
            if len(messages) > 3 and messages[2]["role"] == "assistant":
                del messages[1:3]
                self.history_drop += 2
            else:
                del messages[1:2]
                self.history_drop += 1

    def respond(self, history, instruction, user, cancel, response_style="detailed"):
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler
        from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache

        prompt = self.messages(history, instruction, user, response_style)
        tokens = self.tokenizer.encode(prompt, add_special_tokens=False)
        common = 0
        for previous, current in zip(self.cached_tokens, tokens[:-1]):
            if previous != current:
                break
            common += 1
        if self.prompt_cache is None:
            self.prompt_cache = make_prompt_cache(self.llm)
        else:
            trim_prompt_cache(self.prompt_cache, self.prompt_cache[0].offset - common)
        self.cached_tokens = self.cached_tokens[:common]
        known = tokens.copy()
        check_cancel(cancel)
        stream = stream_generate(
            self.llm, self.tokenizer, prompt=tokens[common:], prompt_cache=self.prompt_cache,
            max_tokens=RESPONSE_STYLES[response_style]["max_tokens"],
            sampler=make_sampler(temp=0.65, top_p=0.9),
            prefill_step_size=128, prompt_progress_callback=lambda *_: check_cancel(cancel),
        )
        try:
            for response in stream:
                check_cancel(cancel)
                known.append(response.token)
                if response.text:
                    # Some models emit emoji despite the voice prompt; do not
                    # send them to a phonemizer or the neural speech model.
                    yield re.sub(r"[\U0001F000-\U0001FAFF\uFE0F\u200D]", "", response.text)
        finally:
            stream.close()
            # Streaming may precompute one token beyond the last delivered one.
            offset = self.prompt_cache[0].offset
            if offset > len(known):
                trim_prompt_cache(self.prompt_cache, offset - len(known))
            self.cached_tokens = known[:self.prompt_cache[0].offset]

    def speak(self, text, voice, cancel, speech_rate="normal"):
        check_cancel(cancel)
        if self.tts_backend == "silero":
            samples = self.tts.synthesize(text, voice) if speech_rate == "normal" else self.tts.synthesize(text, voice, speech_rate=speech_rate)
            size = int(self.tts.sample_rate * 0.32)
            for offset in range(0, len(samples), size):
                check_cancel(cancel)
                yield samples[offset:offset + size], self.tts.sample_rate
            return
        if self.tts_backend == "piper":
            for chunk in self.tts.synthesize(text):
                samples = chunk.audio_float_array
                size = int(chunk.sample_rate * 0.32)
                for offset in range(0, len(samples), size):
                    check_cancel(cancel)
                    yield samples[offset:offset + size], chunk.sample_rate
            return
        stream = self.tts.generate_custom_voice(
            text=text, speaker=voice, language="Russian", stream=True,
            streaming_interval=0.32, max_tokens=min(256, max(64, len(text) * 2)),
        )
        try:
            for result in stream:
                check_cancel(cancel)
                audio = result.audio
                self.mx.eval(audio)
                import numpy as np
                yield np.array(audio, dtype=np.float32).reshape(-1), result.sample_rate
        finally:
            stream.close()
            self.tts.speech_tokenizer.decoder.reset_streaming_state()

    def clear_cache(self):
        self.mx.clear_cache()
        self.memory_stats()

    def memory_stats(self):
        self.status["mlx_active_mb"] = round(self.mx.get_active_memory() / 1024**2)
        self.status["mlx_peak_mb"] = round(self.mx.get_peak_memory() / 1024**2)


def run_turn(engine, audio, history, instruction, voice, cancel, emit, preview=False, response_style="detailed", speech_rate="normal"):
    """Synchronous, cancellable producer. emit applies bounded backpressure."""
    import numpy as np

    metrics = {}
    started = time.perf_counter()
    local_control = False
    try:
        # Completed phrases have exact text. For an interrupted phrase recognize
        # only the audio confirmed played by the browser, never the unheard tail.
        history = [dict(message) for message in history]
        for message in history:
            if "_heard_audio" in message:
                heard_audio = message.pop("_heard_audio")
                round_id = message.pop("_round_id")
                recover = getattr(engine, "recover_partial_history", True)
                tail = ""
                if recover and len(heard_audio) >= 1600:
                    try:
                        tail = engine.transcribe(heard_audio, cancel)
                    except Cancelled:
                        raise
                    except Exception:
                        # A damaged partial assistant phrase must not prevent
                        # recognition of the user's new interruption.
                        metrics["history_recovery_failed"] = True
                message["content"] = (message["content"] + " " + tail).strip()
                emit({"type": "history_update", "round_id": round_id, "text": message["content"],
                      "partial_omitted": not recover})
        history = [m for m in history if m["content"]]
        if preview:
            user = "Привет! Я ваш собеседник. Давайте поговорим по-русски."
            phrases = iter([user])
        elif getattr(engine, "direct_audio", False):
            from .lfm import encode_audio
            check_cancel(cancel)
            wav = encode_audio(audio)
            emit({"type": "transcript", "text": f"Голосовая реплика · {len(audio) / 16000:.1f} с (без расшифровки)",
                  "_user_audio": wav, "input_mode": "audio"})
            emit({"type": "state", "state": "thinking"})
            phrases = engine.respond_audio(history, instruction, wav, cancel, response_style=response_style)
        else:
            emit({"type": "state", "state": "transcribing"})
            at = time.perf_counter()
            user = engine.transcribe(audio, cancel)
            metrics["asr_ms"] = round((time.perf_counter() - at) * 1000)
            if not user:
                emit({"type": "empty", "message": "Речь не удалось разобрать. Повторите реплику, пожалуйста."})
                return
            emit({"type": "transcript", "text": user})
            emit({"type": "state", "state": "thinking"})
            from .speech_rate import speech_rate_command, speech_rate_status, SPEECH_RATES
            selected_rate = speech_rate_command(user, speech_rate) if getattr(engine, "tts_backend", None) == "silero" else None
            rate_status = speech_rate_status(user) and getattr(engine, "tts_backend", None) == "silero"
            if selected_rate is not None or rate_status:
                previous_rate = speech_rate
                selected_rate = selected_rate or speech_rate
                speech_rate = selected_rate
                local_control = True
                emit({"type": "speech_rate", "value": speech_rate, "source": "voice"})
                acknowledgement = (f"Сейчас выбран {SPEECH_RATES[speech_rate].lower()} темп речи." if rate_status
                    else f"Уже включён {SPEECH_RATES[speech_rate].lower()} темп речи." if previous_rate == selected_rate
                    else {"slow": "Буду говорить медленнее.", "normal": "Возвращаю обычный темп речи.", "fast": "Буду говорить быстрее."}[speech_rate])
                phrases = iter([acknowledgement])
                metrics["response_origin"] = "speech_control"
            elif hasattr(engine, "respond_with_events"):
                def response_event(event):
                    if event["type"] == "knowledge" and event["phase"] == "complete":
                        metrics["knowledge_search_ms"] = event["search_ms"]
                    emit(event)
                phrases = engine.respond_with_events(history, instruction, user, cancel, response_event,
                                                     response_style=response_style)
            else:
                phrases = engine.respond(history, instruction, user, cancel, response_style=response_style)

        pending = ""
        phrase_id = 0
        first_token = True
        tts_time = 0.0
        audio_time = 0.0
        def synthesize(text):
            nonlocal phrase_id, tts_time, audio_time
            check_cancel(cancel)
            phrase_id += 1
            emit({"type": "phrase", "phrase_id": phrase_id, "text": text})
            at = time.perf_counter()
            spoken = engine.speak(text, voice, cancel) if speech_rate == "normal" else engine.speak(text, voice, cancel, speech_rate=speech_rate)
            for samples, sample_rate in spoken:
                check_cancel(cancel)
                if not len(samples):
                    continue
                if "first_audio_ms" not in metrics:
                    metrics["first_audio_ms"] = round((time.perf_counter() - started) * 1000)
                audio_time += len(samples) / sample_rate
                emit({"type": "audio", "phrase_id": phrase_id, "sample_rate": sample_rate,
                      "samples": np.asarray(samples, dtype="<f4").tobytes()})
            tts_time += time.perf_counter() - at
            emit({"type": "phrase_end", "phrase_id": phrase_id})

        try:
            for delta in phrases:
                check_cancel(cancel)
                if first_token:
                    if not preview and not local_control and (context := getattr(engine, "context_usage", None)):
                        emit({"type": "context", **context})
                        metrics["context"] = dict(context)
                    metrics["llm_first_token_ms"] = round((time.perf_counter() - started) * 1000 - metrics.get("asr_ms", 0) - metrics.get("knowledge_search_ms", 0))
                    first_token = False
                pending += delta
                emit({"type": "text_delta", "text": delta})
                while (end := phrase_boundary(pending, first=phrase_id == 0)):
                    text, pending = pending[:end].strip(), pending[end:]
                    if text:
                        synthesize(text)
            if pending.strip():
                synthesize(pending.strip())
        finally:
            close = getattr(phrases, "close", None)
            if close:
                close()
        metrics.update(tts_ms=round(tts_time * 1000), audio_seconds=round(audio_time, 2),
                       speech_rate=speech_rate,
                       tts_rtf=round(tts_time / audio_time, 3) if audio_time else None,
                       total_ms=round((time.perf_counter() - started) * 1000))
        emit({"type": "metrics", **metrics})
        emit({"type": "done"})
    except Cancelled:
        pass
    except Exception as exc:
        if not cancel.is_set():
            emit({"type": "error", "message": f"Ошибка обработки: {exc}"})
    finally:
        engine.clear_cache()
