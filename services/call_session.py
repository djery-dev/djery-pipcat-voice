"""One live phone call: listening, understanding, answering, being interrupted.

The previous handler did everything inside the loop that reads the caller's audio. While the
assistant "thought" (the brain can take 3 to 18 seconds) nothing was read, and what the caller said
in the meantime was thrown away. It also needed 0.8 s of its own speech and 150 ms of loud caller
speech before it would stop, and after an interruption it kept believing the caller had heard the
whole answer.

Here the reading loop never blocks. Work happens in small tasks:

  LISTENING  frames -> adaptive VAD -> utterance (with 300 ms of pre-roll so no first syllable is lost)
  STT stage  utterance -> normalised -> text. If the caller keeps talking during this stage, the new
             audio is joined to the old one and recognised once (nothing is cancelled twice or lost).
  BRAIN stage text -> brain (HTTP) -> TTS -> playback queue. Brain requests are serialised and are
             never cancelled once sent (the server may already have changed an order). If the caller
             spoke while the answer was being prepared, the stale answer is NOT played over them: the
             new utterance is answered instead, with the earlier exchange kept in the history.
  SPEAKING   a player task sends 20 ms frames paced against the clock. Sustained caller speech
             (clearly louder than echo) stops it at once; the history is trimmed to what was really
             said, and the caller's words are captured from their first syllable.
"""
import asyncio
import collections
import json
import logging
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional

from services.audio_levels import normalize_for_stt
from services.call_context import CallContext, CallIdentityError
from services.echo_filter import EchoGuard
from services.language_detection import Transcript, choose_language, unsupported_message

logger = logging.getLogger("pipcat.call_session")

FRAME_MS = 20

# Said once when the brain is slow, so the caller never sits in silence. It is not part of the conversation.
FILLERS = {
    "fr": "Un instant, je vérifie ça.",
    "en": "One moment, let me check.",
    "es": "Un momento, lo compruebo.",
    "de": "Einen Moment, ich prüfe das.",
}


@dataclass
class SessionConfig:
    preroll_ms: int = 300            # audio kept before speech is detected
    min_utterance_ms: int = 200      # shorter bursts are clicks/noise, not words
    max_utterance_bytes: int = 480000  # 15 s at 16 kHz / 16-bit
    barge_in_ms: int = 120           # sustained caller speech needed to interrupt
    barge_in_lockout_s: float = 0.3  # right after we start speaking, ignore the line (echo of our own voice)
    speaking_margin: float = 2.0     # while we speak, the caller must be this much above the threshold
    frame_delay_s: float = 0.020     # real time pacing of outbound frames (0 in tests)
    stale_wait_s: float = 4.0        # how long a ready answer waits for the caller to finish talking
    stt_gap_ms: int = 200            # silence inserted when two utterances are joined
    filler_after_s: float = 3.0      # say "one moment" if the brain has not answered by then (0 = never)
    echo_tail_s: float = 1.5         # seconds after the assistant stops during which its own words may still come back


class CallSession:
    def __init__(self, websocket, serializer, vad, stt, tts, brain, voice_for_language: Callable[[str], str],
                 config: Optional[SessionConfig] = None, clock: Callable[[], float] = time.perf_counter):
        self.ws = websocket
        self.serializer = serializer
        self.vad = vad
        self.stt = stt
        self.tts = tts
        self.brain = brain
        self.voice_for = voice_for_language
        self.cfg = config or SessionConfig()
        self.clock = clock

        self.call: Optional[CallContext] = None
        self.language = "fr"  # language of the call right now: the restaurant's at first, then the caller's
        self.history: list = []

        # listening
        self._preroll: collections.deque = collections.deque(maxlen=max(1, self.cfg.preroll_ms // FRAME_MS))
        self._buffer = bytearray()
        self._collecting = False
        self._loud_ms = 0.0
        self._interrupted_utterance = False
        self._collect_started_at = 0.0
        self._stt_started_at = 0.0

        # utterance pipeline
        self._seq = 0
        self._stt_task: Optional[asyncio.Task] = None
        self._stt_audio = b""
        self._brain_lock = asyncio.Lock()
        self._brain_tasks: set = set()

        # playback
        self._epoch = 0
        self._queue: asyncio.Queue = asyncio.Queue()
        self._player: Optional[asyncio.Task] = None
        self.speaking = False
        self._filler_active = False  # the short "one moment": the caller may talk over it without cutting the answer
        self.echo = EchoGuard(tail_s=self.cfg.echo_tail_s, clock=clock)
        self._speaking_since = 0.0
        self._played_texts: list = []
        self._now_text: Optional[str] = None
        self._frames_sent = 0
        self._frames_total = 0
        self._reply_index: Optional[int] = None

        self.events: list = []  # diagnostic trail, used by tests and logs

    # ------------------------------------------------------------------ events from the phone

    async def handle_event(self, data: dict) -> bool:
        """Returns False when the call must end."""
        event = data.get("event")

        if event == "start":
            return await self._on_start(data)
        if event == "media":
            if self.call is not None:
                await self._on_media(data.get("media", {}).get("payload", ""))
            return True
        if event == "stop":
            logger.info(f"[CALL ENDED] stream {self.serializer.stream_id}")
            return False
        return True

    async def _on_start(self, data: dict) -> bool:
        start = data.get("start", {})
        self.serializer.stream_id = (data.get("streamSid") or data.get("stream_id")
                                     or start.get("streamSid") or start.get("stream_id"))
        self._player = asyncio.create_task(self._player_loop())

        try:
            self.call = CallContext.from_start_event(start)
        except CallIdentityError as err:
            # Never fall back to a default restaurant: apologise and hang up.
            logger.error(f"[CALL REFUSED] {err}")
            await self._speak_direct(CallContext.not_configured_message("fr"), "fr")
            await self._drain(timeout=15.0)
            return False

        self.language = self.call.language
        logger.info(f"[CALL STARTED] stream {self.serializer.stream_id} call {self.call.voice_session_id} "
                    f"restaurant {self.call.restaurant_slug} language {self.call.language}")

        greeting = self.call.greeting()
        self.history.append({"role": "assistant", "content": greeting})
        await self._speak_direct(greeting, self.call.language)
        return True

    # ------------------------------------------------------------------ listening

    async def _on_media(self, payload_b64: str) -> None:
        if not payload_b64:
            return

        pcm = self.serializer.decode_inbound_media(payload_b64)
        now = self.clock()
        ev = self.vad.process_frame(pcm)
        self._preroll.append(pcm)

        if self.speaking and not self._filler_active:
            # Our own voice may come back through the line as echo: only clearly louder speech counts.
            if now - self._speaking_since > self.cfg.barge_in_lockout_s \
                    and ev["level"] > ev["threshold"] * self.cfg.speaking_margin:
                self._loud_ms += FRAME_MS
            else:
                self._loud_ms = 0.0

            if self._loud_ms >= self.cfg.barge_in_ms:
                await self._barge_in()
                # the interruption itself is the beginning of the caller's next sentence
                self._collecting = True
                self._collect_started_at = now
                self._interrupted_utterance = True  # even a one-word interruption ("stop", "non") counts
                self._buffer = bytearray(b"".join(self._preroll))
            else:
                self.vad.reset_state()  # never treat our own echo as a caller utterance
            return

        self._loud_ms = 0.0

        if not self._collecting:
            if ev["is_speech_frame"]:
                self._collecting = True
                self._collect_started_at = now
                self._buffer = bytearray(b"".join(self._preroll))  # includes this frame + 300 ms before it
            return

        if not ev["has_spoken_in_segment"]:
            # the detector gave up on this segment (constant noise): drop it instead of growing a buffer
            self._collecting = False
            self._buffer = bytearray()
            return

        self._buffer.extend(pcm)

        if ev["speech_ended"] or len(self._buffer) >= self.cfg.max_utterance_bytes:
            audio = bytes(self._buffer)
            long_enough = ev["speech_duration_ms"] >= self.cfg.min_utterance_ms \
                or len(self._buffer) >= self.cfg.max_utterance_bytes \
                or self._interrupted_utterance
            self._interrupted_utterance = False
            self._buffer = bytearray()
            self._collecting = False
            self._preroll.clear()
            self.vad.reset_state()
            if long_enough:
                self._start_utterance(audio, self._collect_started_at)
            else:
                self.events.append("ignored_short_noise")

    # ------------------------------------------------------------------ utterance pipeline

    def _start_utterance(self, audio: bytes, started_at: float = 0.0) -> None:
        self._seq += 1
        seq = self._seq

        if self._stt_task is not None and not self._stt_task.done():
            # Still understanding the previous sentence and the caller went on: understand them together.
            self._stt_task.cancel()
            gap = b"\x00\x00" * int(16000 * self.cfg.stt_gap_ms / 1000)
            audio = self._stt_audio + gap + audio
            started_at = self._stt_started_at or started_at
            self.events.append("merged_during_stt")

        self._stt_audio = audio
        self._stt_started_at = started_at
        self._stt_task = asyncio.create_task(self._stage_stt(audio, seq, started_at))

    async def _stage_stt(self, audio: bytes, seq: int, started_at: float = 0.0) -> None:
        t0 = self.clock()
        try:
            result = await self._transcribe(normalize_for_stt(audio))
        except asyncio.CancelledError:
            raise
        except Exception as err:
            logger.error(f"[STT ERROR] {err}")
            self._stt_audio = b""
            return
        text = (result.text or "").strip()
        stt_ms = (self.clock() - t0) * 1000
        self._stt_audio = b""

        if result.unsupported:
            # Arabic, Darija, ...: guessing in French would produce nonsense. Say so, in the call's language.
            logger.info(f"[CALLER SPOKE] unsupported language '{result.detected_label}' (STT {stt_ms:.0f} ms)")
            self.events.append("unsupported_language")
            await self._speak_direct(unsupported_message(self.language), self.language)
            return

        if not text:
            self.events.append("empty_transcript")
            return

        if self.echo.is_echo(text, heard_at=started_at or None):
            # the microphone picked up the assistant's own voice: answering it would be a conversation with itself
            logger.info(f"[ECHO DROPPED] '{text}' is the assistant's own voice")
            self.events.append(f"echo_dropped:{text}")
            return

        language = choose_language(result.language, text, self.language)
        if language != self.language:
            logger.info(f"[LANGUAGE] the caller now speaks {language} (was {self.language})")
            self.events.append(f"language:{self.language}->{language}")
            self.language = language

        logger.info(f"[CALLER SPOKE] lang={self.language} '{text}' (STT {stt_ms:.0f} ms, {result.engine or 'stt'})")
        self.events.append(f"heard:{text}")

        # Hand over to the brain stage as its own task, so a new utterance can never cancel a request
        # the server is already executing.
        task = asyncio.create_task(self._stage_brain(text, seq, self.language))
        self._brain_tasks.add(task)
        task.add_done_callback(self._brain_tasks.discard)

    async def _wait_until_caller_is_quiet(self) -> None:
        deadline = self.clock() + self.cfg.stale_wait_s
        while self._collecting and self.clock() < deadline:
            await asyncio.sleep(0.02)

    async def _transcribe(self, pcm: bytes) -> Transcript:
        if hasattr(self.stt, "transcribe_detect"):
            return await self.stt.transcribe_detect(pcm, hint=self.language)
        # a recogniser that cannot detect languages (tests, old engines): forced to the current language
        text = await self.stt.transcribe_audio(pcm, language=self.language)
        return Transcript(text or "", None, engine="forced")

    async def _stage_brain(self, text: str, seq: int, language: str) -> None:
        async with self._brain_lock:
            t0 = self.clock()
            epoch = self._epoch
            first = True
            chunks = []

            stream = self.brain.execute_turn_stream(
                restaurant_slug=self.call.restaurant_slug,
                message=text,
                conversation_id=self.call.conversation_id,
                customer_phone=self.call.caller_phone,
                messages_history=self.history,
                language=language,
                voice_session_id=self.call.voice_session_id,
                call_token=self.call.call_token,
            ).__aiter__()
            filler_said = False
            pending = asyncio.ensure_future(stream.__anext__())

            try:
                while True:
                    if not filler_said and self.cfg.filler_after_s > 0 and first:
                        done, _ = await asyncio.wait({pending}, timeout=self.cfg.filler_after_s)
                        if not done:
                            # Still thinking: never leave the caller in silence. The request keeps running.
                            filler_said = True
                            await self._say_filler(language)
                    try:
                        chunk = await pending
                    except StopAsyncIteration:
                        break

                    pending = asyncio.ensure_future(stream.__anext__())

                    if first:
                        first = False
                        self._reply_index = len(self.history) - 1 if self.history and self.history[-1].get("role") == "assistant" else None
                        # The caller may have started talking while we were thinking: do not talk over them,
                        # and if they said something new this answer is out of date.
                        await self._wait_until_caller_is_quiet()
                        if self._seq != seq:
                            if self._reply_index is not None and self._reply_index < len(self.history):
                                self.history[self._reply_index]["content"] += " [not heard: the caller spoke again]"
                            self.events.append(f"stale_answer_dropped:{text}")
                            logger.info(f"[ANSWER DROPPED] the caller spoke again while '{text}' was being answered")
                            return
                        if self._epoch != epoch:
                            return

                    chunks.append(chunk)
                    audio = await self.tts.generate_audio_bytes(
                        chunk["text"], language=language, voice_name=self.voice_for(language))
                    if self._epoch != epoch:
                        return  # interrupted while synthesising
                    if audio:
                        if len(chunks) == 1:
                            logger.info(f"[TIME TO FIRST AUDIO] {(self.clock() - t0) * 1000:.0f} ms after the question reached the brain")
                        await self._enqueue(audio, chunk["text"], new_reply=len(chunks) == 1)
            finally:
                if not pending.done():
                    pending.cancel()

    async def _say_filler(self, language: str) -> None:
        text = FILLERS.get(language, FILLERS["fr"])
        try:
            audio = await self.tts.generate_audio_bytes(text, language=language, voice_name=self.voice_for(language))
        except Exception as err:
            logger.error(f"[TTS ERROR] filler: {err}")
            return
        if audio and not self.speaking:  # never talk over an answer or the caller
            self.events.append("filler")
            self._filler_active = True
            await self._enqueue(audio, text, kind="filler")

    # ------------------------------------------------------------------ speaking

    async def _speak_direct(self, text: str, language: str) -> None:
        try:
            audio = await self.tts.generate_audio_bytes(text, language=language, voice_name=self.voice_for(language))
        except Exception as err:
            logger.error(f"[TTS ERROR] {err}")
            return
        if audio:
            await self._enqueue(audio, text, new_reply=True)

    async def _enqueue(self, audio: bytes, text: str, new_reply: bool = False, kind: str = "reply") -> None:
        if not self.speaking:
            self._speaking_since = self.clock()
        if new_reply:
            self._played_texts = []
        self.speaking = True  # set now: the player may need a moment to start
        await self._queue.put((self._epoch, audio, text, kind))

    async def _drain(self, timeout: float) -> None:
        try:
            await asyncio.wait_for(self._queue.join(), timeout=timeout)
        except asyncio.TimeoutError:
            pass

    async def _player_loop(self) -> None:
        try:
            while True:
                item = await self._queue.get()
                if item is None:
                    self._queue.task_done()
                    break
                epoch, audio, text, kind = item
                try:
                    if epoch != self._epoch:
                        continue
                    await self._play(epoch, audio, text, kind)
                except Exception as err:
                    logger.error(f"[PLAYER ERROR] {err}")
                finally:
                    self._queue.task_done()
                    self._now_text = None
                    if kind == "filler":
                        self._filler_active = False
                    if self._queue.empty():
                        self.speaking = False
        except asyncio.CancelledError:
            pass

    async def _play(self, epoch: int, audio: bytes, text: str, kind: str = "reply") -> None:
        # ffmpeg runs in a thread: a blocking conversion would freeze every other call of the process.
        mulaw = await asyncio.to_thread(self.serializer.audio_to_mulaw, audio)
        frames = self.serializer.chunk_mulaw_frames(mulaw, chunk_size=160)
        self._now_text = text
        self._frames_total = len(frames)
        self._frames_sent = 0
        next_at = self.clock()
        self.echo.assistant_said(text, duration_s=len(frames) * FRAME_MS / 1000.0, start=next_at)

        for frame in frames:
            if epoch != self._epoch:
                return
            await self.ws.send(json.dumps({
                "event": "media", "streamSid": self.serializer.stream_id, "media": {"payload": frame}}))
            self._frames_sent += 1
            # Pace against the clock: sleeping a fixed 20 ms always overshoots and drifts behind real time.
            next_at += self.cfg.frame_delay_s
            await asyncio.sleep(max(0.0, next_at - self.clock()))

        if kind == "reply":  # a filler is not part of what the assistant answered
            self._played_texts.append(text)

    # ------------------------------------------------------------------ interruption

    def _spoken_so_far(self) -> str:
        parts = list(self._played_texts)
        if self._now_text and self._frames_total:
            words = self._now_text.split()
            keep = int(len(words) * self._frames_sent / self._frames_total)
            if keep > 0:
                parts.append(" ".join(words[:keep]))
        return " ".join(parts).strip()

    async def _barge_in(self) -> None:
        logger.info("[BARGE-IN] the caller interrupted: stopping playback")
        spoken = self._spoken_so_far()

        self._epoch += 1  # every queued frame and every answer still being prepared is now stale
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
                self._queue.task_done()
            except Exception:
                break
        self.speaking = False
        self._filler_active = False
        self._loud_ms = 0.0
        self._now_text = None
        self.vad.reset_state()
        self.events.append("barge_in")

        try:
            await self.ws.send(self.serializer.build_clear_message())
        except Exception as err:
            logger.error(f"[BARGE-IN] could not clear the line: {err}")

        # The brain must know what the caller really heard, not the whole answer.
        idx = self._reply_index
        if idx is not None and idx < len(self.history) and self.history[idx].get("role") == "assistant":
            marker = "[the caller interrupted here]" if spoken else "[the caller interrupted before hearing this]"
            self.history[idx]["content"] = f"{spoken} {marker}".strip()
        self._reply_index = None

    # ------------------------------------------------------------------ end of call

    async def close(self) -> None:
        for task in [self._stt_task, *self._brain_tasks]:
            if task is not None and not task.done():
                task.cancel()
        if self._player is not None:
            self._player.cancel()
            try:
                await self._player
            except asyncio.CancelledError:
                pass
        await asyncio.gather(*[t for t in [self._stt_task, *self._brain_tasks] if t is not None], return_exceptions=True)
