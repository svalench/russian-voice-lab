"""Session protocol, audio buffering, playback receipts and bounded inference."""
import asyncio
import concurrent.futures
import contextlib
import json
from collections import deque
from dataclasses import dataclass, field
from threading import Event

import numpy as np
from fastapi import WebSocket

from .config import RESPONSE_STYLES, VOICES
from .engine import Cancelled, run_turn
from .speech_rate import SPEECH_RATES

MAX_SAMPLES = 16000 * 60
MAX_AUDIO_HISTORY_BYTES = 8 * 1024 * 1024
MAX_AUDIO_HISTORY_TURNS = 6


@dataclass
class Round:
    id: int
    user: str = ""
    user_audio: bytes | None = None
    audio_input: bool = False
    pending_input: np.ndarray | None = None
    input_end: int = 0
    phrases: dict = field(default_factory=dict)
    chunks: dict = field(default_factory=dict)
    preview: bool = False
    heard_override: str | None = None
    done: bool = False

    def heard(self):
        """Use complete phrase text; re-recognize only the audible partial phrase."""
        if self.heard_override is not None:
            return {"role": "assistant", "content": self.heard_override}
        completed = []
        partial = []
        rate = 24000
        for phrase_id, phrase in self.phrases.items():
            chunks = [x for x in self.chunks.values() if x["phrase_id"] == phrase_id]
            if phrase["ended"] and chunks and all(x["played"] == len(x["audio"]) for x in chunks):
                completed.append(phrase["text"])
            else:
                for chunk in chunks:
                    if chunk["played"]:
                        partial.append(chunk["audio"][:chunk["played"]])
                        rate = chunk["sample_rate"]
                break
        result = {"role": "assistant", "content": " ".join(completed)}
        if partial:
            audio = np.concatenate(partial)
            # Resample the actually played fragment for the same local 16 kHz ASR.
            if rate != 16000:
                audio = np.interp(np.arange(0, len(audio), rate / 16000), np.arange(len(audio)), audio).astype(np.float32)
            result.update(_heard_audio=audio, _round_id=self.id)
        return result


class Session:
    def __init__(self, ws, engine, executor):
        self.ws = ws
        self.send_lock = asyncio.Lock()
        self.engine = engine
        self.executor = executor
        self.outbox = asyncio.Queue(maxsize=24)
        self.cancel = Event()
        self.future = None
        self.rounds = []
        self.current = None
        self.turn_id = 0
        self.chunk_id = 0
        self.prebuffer = deque(maxlen=10)  # 320 ms at Silero v5's frame size.
        self.audio = []
        self.sample_count = 0
        self.total_samples = 0
        self.continuing = False
        self.recording = False
        self.listening = False
        self.instruction = ""
        self.response_style = getattr(engine, "default_response_style", "detailed")
        self.speech_rate = "normal"
        self.voice = getattr(engine, "voices", VOICES)[0]
        self.closed = False

    @property
    def busy(self):
        if self.listening or self.recording:
            return True
        if self.cancel.is_set():
            return False
        return bool(
            (self.future and not self.future.done()) or not self.outbox.empty()
            or (self.current and any(c["played"] < len(c["audio"]) for c in self.current.chunks.values()))
        )

    def receipt(self, data):
        round_ = next((r for r in self.rounds if r.id == data.get("turn_id")), None)
        if round_:
            for chunk_id, count in data.get("chunks", [])[:1500]:
                chunk = round_.chunks.get(chunk_id)
                if chunk:
                    chunk["played"] = max(chunk["played"], min(max(int(count), 0), len(chunk["audio"])))
                    if chunk["played"]:
                        round_.pending_input = None
            self.compact_round(round_)

    def compact_round(self, round_):
        if round_.done and round_.chunks and all(c["played"] == len(c["audio"]) for c in round_.chunks.values()):
            heard = round_.heard()
            round_.heard_override = heard["content"]
            round_.chunks.clear()

    def history(self):
        messages = []
        for round_ in self.rounds:
            if round_.preview or not round_.user:
                continue
            if round_.audio_input and round_.user_audio is None:
                continue
            user = {"role": "user", "content": round_.user}
            if round_.user_audio is not None:
                user["_user_audio"] = round_.user_audio
            messages.append(user)
            assistant = round_.heard()
            if assistant["content"] or "_heard_audio" in assistant:
                messages.append(assistant)
            else:
                # Merge consecutive user turns when the assistant was interrupted before speaking.
                if len(messages) >= 2 and messages[-2]["role"] == "user" and not round_.audio_input and "_user_audio" not in messages[-2]:
                    messages[-2]["content"] += "\n" + messages.pop()["content"]
        return messages

    async def send(self, event):
        async with self.send_lock:
            await self.ws.send_json(event)

    async def interrupt(self, receipt=None):
        if receipt:
            self.receipt(receipt)
        self.cancel.set()
        if self.future and not self.future.running():
            self.future.cancel()
        if self.current:
            heard = self.current.heard()
            if "_heard_audio" not in heard:
                self.current.heard_override = heard["content"]
                self.current.chunks.clear()
            self.current.pending_input = None
        self.turn_id += 1
        self.recording = False
        self.audio = []
        self.sample_count = 0
        await self.send({"type": "cancelled", "turn_id": self.turn_id})

    async def launch(self, preview=False):
        if self.engine.status["state"] != "ready":
            await self.send({"type": "error", "message": "Модели ещё не готовы. Дождитесь загрузки."})
            return
        # At most one executing + one pending turn. A replaced pending turn is cancelled.
        if self.future and not self.future.done() and not self.future.running():
            self.future.cancel()
        token = self.cancel = Event()
        turn_id = self.turn_id
        history = self.history()
        round_ = Round(turn_id, preview=preview)
        self.rounds.append(round_)
        self.rounds = self.rounds[-256:]
        self.current = round_
        audio = np.concatenate(self.audio) if self.audio else np.zeros(0, np.float32)
        round_.pending_input = audio if not preview else None
        round_.input_end = self.total_samples
        self.audio = []
        loop = asyncio.get_running_loop()

        def emit(event):
            if token.is_set() or self.closed:
                raise Cancelled()
            event["turn_id"] = turn_id
            future = asyncio.run_coroutine_threadsafe(self.outbox.put(event), loop)
            while True:
                try:
                    future.result(timeout=0.1)
                    break
                except concurrent.futures.TimeoutError:
                    if token.is_set() or self.closed:
                        future.cancel()
                        raise Cancelled()

        self.future = self.executor.submit(
            run_turn, self.engine, audio, history, self.instruction, self.voice, token, emit, preview, self.response_style, self.speech_rate,
        )

    async def sender(self):
        while True:
            event = await self.outbox.get()
            if event["turn_id"] != self.turn_id or self.cancel.is_set():
                continue
            round_ = self.current
            kind = event["type"]
            if kind == "history_update":
                old = next((r for r in self.rounds if r.id == event["round_id"]), None)
                if old:
                    old.heard_override = event["text"]
                    old.chunks.clear()
                await self.send(event)
            elif kind == "transcript":
                round_.user = event["text"]
                round_.user_audio = event.pop("_user_audio", None)
                round_.audio_input = round_.user_audio is not None
                size = count = 0
                for previous in reversed(self.rounds):
                    if previous.user_audio is not None:
                        size += len(previous.user_audio)
                        count += 1
                        if size > MAX_AUDIO_HISTORY_BYTES or count > MAX_AUDIO_HISTORY_TURNS:
                            previous.user_audio = None
                await self.send(event)
            elif kind == "phrase":
                round_.phrases[event["phrase_id"]] = {"text": event["text"], "ended": False}
                await self.send(event)
            elif kind == "speech_rate":
                self.speech_rate = event["value"]
                await self.send(event)
            elif kind == "phrase_end":
                round_.phrases[event["phrase_id"]]["ended"] = True
                await self.send(event)
            elif kind == "audio":
                self.chunk_id += 1
                raw = event.pop("samples")
                event["chunk_id"] = self.chunk_id
                round_.chunks[self.chunk_id] = {
                    "audio": np.frombuffer(raw, dtype="<f4"), "played": 0,
                    "phrase_id": event["phrase_id"], "sample_rate": event["sample_rate"],
                }
                # Cancellation/configuration replies also write to the socket.
                # Keep metadata and PCM atomic relative to those control replies.
                async with self.send_lock:
                    await self.ws.send_json(event)
                    await self.ws.send_bytes(raw)
            elif kind == "done":
                round_.done = True
                round_.pending_input = None
                self.compact_round(round_)
                await self.send(event)
            elif kind in ("empty", "error"):
                round_.pending_input = None
                await self.send(event)
            else:
                await self.send(event)

    async def handle(self, data):
        if not isinstance(data, dict):
            raise ValueError("Ожидается JSON-объект")
        kind = data.get("type")
        if kind == "configure":
            if self.recording or (self.future and not self.future.done() and not self.cancel.is_set()):
                await self.send({"type": "error", "message": "Настройки меняются между репликами."})
                return
            voice = data.get("voice", "Ryan")
            if voice not in getattr(self.engine, "voices", VOICES):
                raise ValueError("Неизвестный голос")
            response_style = data.get("response_style", "detailed")
            if response_style not in RESPONSE_STYLES:
                raise ValueError("Неизвестная длина ответа")
            mode = data.get("mode", "conversation")
            if mode not in ("conversation", "preview"):
                raise ValueError("Неизвестный режим сессии")
            self.listening = mode == "conversation"
            self.response_style = response_style
            speech_rate = data.get("speech_rate", "normal")
            if speech_rate not in SPEECH_RATES:
                raise ValueError("Неизвестный темп речи")
            if speech_rate != "normal" and getattr(self.engine, "tts_backend", None) != "silero":
                raise ValueError("Управление темпом доступно для Silero")
            self.speech_rate = speech_rate
            self.voice = voice
            self.instruction = str(data.get("instruction", ""))[:2000]
            await self.send({"type": "configured", "voice": voice, "response_style": self.response_style, "speech_rate": self.speech_rate})
        elif kind == "set_speech_rate":
            value = data.get("value")
            if value not in SPEECH_RATES or getattr(self.engine, "tts_backend", None) != "silero":
                raise ValueError("Неизвестный или неподдерживаемый темп речи")
            self.speech_rate = value
            await self.send({"type": "speech_rate", "value": value, "source": "control"})
        elif kind == "speech_start":
            if data.get("playback"):
                self.receipt(data["playback"])
            previous = self.current
            prefix = None
            end = 0
            if previous and not previous.preview and not previous.done and previous.pending_input is not None:
                # A zero-delay endpoint may cut a natural hesitation into two
                # requests. Preserve the first recording if no answer was heard.
                if not any(chunk["played"] for chunk in previous.chunks.values()):
                    prefix, end = previous.pending_input, previous.input_end
                    self.rounds.remove(previous)
            await self.interrupt()
            self.recording = True
            prebuffer = list(self.prebuffer)
            self.continuing = prefix is not None
            self.audio = [] if prefix is None else [prefix]
            # The rolling buffer can overlap the input retained above. Append
            # only new samples so a resumed word is never duplicated.
            overlap = max(0, end - (self.total_samples - sum(len(x) for x in prebuffer))) if self.continuing else 0
            for samples in prebuffer:
                if overlap >= len(samples):
                    overlap -= len(samples)
                    continue
                self.audio.append(samples[overlap:])
                overlap = 0
            self.sample_count = sum(len(x) for x in self.audio)
            if self.continuing:
                await self.send({"type": "turn_replaced", "round_id": previous.id, "turn_id": self.turn_id})
            await self.send({"type": "state", "state": "listening", "turn_id": self.turn_id})
        elif kind == "speech_end":
            if self.recording:
                self.recording = False
                if self.sample_count >= 1024:
                    await self.launch()
                else:
                    await self.send({"type": "input_rejected", "turn_id": self.turn_id,
                                     "message": "Реплика слишком короткая. Повторите её, пожалуйста."})
        elif kind in ("speech_misfire", "stop"):
            recover = kind == "speech_misfire" and self.recording and self.continuing
            retained = self.audio if recover else []
            if kind == "stop":
                self.listening = False
            await self.interrupt(data.get("playback"))
            self.prebuffer.clear()
            if recover:
                self.audio = retained
                self.sample_count = sum(len(x) for x in retained)
                await self.launch()
            elif kind == "speech_misfire":
                await self.send({"type": "input_rejected", "turn_id": self.turn_id,
                                 "message": "Реплика слишком короткая или неразборчивая. Повторите её, пожалуйста."})
        elif kind == "reset":
            await self.interrupt(data.get("playback"))
            self.rounds.clear()
            self.prebuffer.clear()
            await self.send({"type": "reset"})
        elif kind == "preview":
            self.listening = False
            await self.interrupt(data.get("playback"))
            await self.launch(preview=True)
        elif kind == "playback":
            self.receipt(data)
        else:
            raise ValueError("Неизвестное событие")

    async def receive_audio(self, raw):
        if len(raw) % 4 or len(raw) > 8192:
            raise ValueError("Некорректный PCM-фрагмент")
        samples = np.frombuffer(raw, dtype="<f4").copy()
        if not np.all(np.isfinite(samples)):
            raise ValueError("Некорректные значения PCM")
        self.prebuffer.append(samples)
        self.total_samples += len(samples)
        if self.recording:
            self.audio.append(samples)
            self.sample_count += len(samples)
            if self.sample_count > MAX_SAMPLES:
                await self.interrupt()
                await self.send({"type": "error", "message": "Реплика длиннее минуты. Сделайте паузу и повторите короче."})

    async def run(self):
        sender = asyncio.create_task(self.sender())
        try:
            await self.send({"type": "connected", "turn_id": self.turn_id})
            while not self.closed:
                message = await self.ws.receive()
                if self.closed:
                    return
                if message["type"] == "websocket.disconnect":
                    return
                try:
                    if message.get("bytes") is not None:
                        await self.receive_audio(message["bytes"])
                    elif len(message.get("text", "")) <= 100_000:
                        await self.handle(json.loads(message["text"]))
                    else:
                        raise ValueError("Слишком большое сообщение")
                except (ValueError, TypeError, KeyError) as exc:
                    await self.send({"type": "error", "message": f"Ошибка протокола: {exc}"})
        finally:
            self.closed = True
            self.cancel.set()
            if self.future:
                self.future.cancel()
            sender.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await sender
