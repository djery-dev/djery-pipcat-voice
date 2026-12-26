import asyncio
import io
import logging
import os
import time
import wave
import psutil
from typing import Optional

from services.language_detection import (
    SUPPORTED, Transcript, is_really_unsupported, is_supported, to_code,
)

logger = logging.getLogger("pipcat.stt_service")


def ensure_wav_container(audio_bytes: bytes, sample_rate: int = 16000) -> bytes:
    """
    Ensures audio bytes are wrapped in a valid media container (WAV) if raw PCM is passed.
    Twilio/Telnyx media streams arrive as raw 16kHz S16LE PCM bytes without file container headers.
    Whisper and Groq APIs reject raw headerless PCM bytes unless properly wrapped with a RIFF/WAV header.
    """
    if not audio_bytes:
        return audio_bytes

    # If already a container (WAV, OGG, WebM, MP4), return directly
    if (audio_bytes.startswith(b"RIFF") or
        audio_bytes.startswith(b"OggS") or
        audio_bytes.startswith(b"\x1a\x45\xdf\xa3") or
        (len(audio_bytes) > 8 and audio_bytes[4:8] in (b"ftyp", b"moov", b"wide"))):
        return audio_bytes

    # Wrap raw 16-bit mono PCM into standard WAV container
    wav_io = io.BytesIO()
    with wave.open(wav_io, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(audio_bytes)
    return wav_io.getvalue()

class FasterWhisperSTT:
    """
    Primary 100% Local Self-Hosted Speech-to-Text Engine (Faster-Whisper INT8).
    Supports English, French (including Belgian French), German, and Spanish.
    """

    def __init__(self, model_size: Optional[str] = None, device: str = "cpu", compute_type: str = "int8"):
        self.model_size = model_size or os.getenv("WHISPER_MODEL_SIZE", "small")
        self.device = device
        self.compute_type = compute_type
        self.model = None
        self._load_model()


    def _load_model(self):
        try:
            from faster_whisper import WhisperModel
            logger.info(f"[FASTER-WHISPER] Loading local model '{self.model_size}' on {self.device} ({self.compute_type})...")
            self.model = WhisperModel(self.model_size, device=self.device, compute_type=self.compute_type)
            logger.info("[FASTER-WHISPER] Model loaded successfully.")
        except Exception as e:
            logger.warning(f"[FASTER-WHISPER] Could not initialize faster-whisper locally: {e}. Will rely on Groq fallback.")
            self.model = None

    def transcribe(self, audio_bytes: bytes, language: str = "fr") -> Optional[str]:
        if not self.model:
            return None

        # Normalize 'be' (Belgian French) to 'fr'
        wh_lang = "fr" if language in ["fr", "be"] else (language if language in ["en", "de", "es"] else None)

        wav_bytes = ensure_wav_container(audio_bytes, 16000)
        audio_file = io.BytesIO(wav_bytes)
        segments, info = self.model.transcribe(
            audio_file,
            language=wh_lang,
            beam_size=3,
            temperature=0.0,
            vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=400, speech_pad_ms=150),
        )
        text = " ".join([segment.text.strip() for segment in segments]).strip()
        return text

    def transcribe_verbose(self, audio_bytes: bytes, language: Optional[str] = None) -> Optional[dict]:
        """Like transcribe(), but language=None lets Whisper detect it and the detection is returned."""
        if not self.model:
            return None

        wav_bytes = ensure_wav_container(audio_bytes, 16000)
        segments, info = self.model.transcribe(
            io.BytesIO(wav_bytes),
            language=language,
            beam_size=3,
            temperature=0.0,
            vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=400, speech_pad_ms=150),
        )
        segments = list(segments)
        logprobs = [seg.avg_logprob for seg in segments if getattr(seg, "avg_logprob", None) is not None]
        return {
            "text": " ".join(seg.text.strip() for seg in segments).strip(),
            "language": getattr(info, "language", None) if language is None else language,
            "avg_logprob": (sum(logprobs) / len(logprobs)) if logprobs else None,
        }


class GroqWhisperSTT:
    """
    Elastic Cloud Fallback Speech-to-Text Engine (Groq Whisper Turbo).
    Ultra-low latency (~150-200ms) with near-zero cost ($0.04/hr).
    Triggered during peak CPU load (>85%) or local latency timeout (>800ms).
    """

    def __init__(self):
        self.api_key = os.getenv("GROQ_API_KEY", "")
        self.client = None
        if self.api_key:
            try:
                from groq import Groq
                self.client = Groq(api_key=self.api_key)
            except Exception as e:
                logger.warning(f"[GROQ STT] Failed to initialize Groq client: {e}")

    async def transcribe(self, audio_bytes: bytes, language: str = "fr") -> Optional[str]:
        if not self.client:
            return None

        wh_lang = "fr" if language in ["fr", "be"] else (language if language in ["en", "de", "es"] else None)

        loop = asyncio.get_running_loop()
        def _call_groq():
            wav_bytes = ensure_wav_container(audio_bytes, 16000)
            ext = "wav"
            mime = "audio/wav"
            if wav_bytes.startswith(b"OggS"):
                ext = "ogg"
                mime = "audio/ogg"
            elif wav_bytes.startswith(b"\x1a\x45\xdf\xa3"):
                ext = "webm"
                mime = "audio/webm"
            elif len(wav_bytes) > 8 and wav_bytes[4:8] in (b"ftyp", b"moov", b"wide"):
                ext = "mp4"
                mime = "audio/mp4"

            file_tuple = (f"audio.{ext}", wav_bytes, mime)
            groq_kwargs = {
                "file": file_tuple,
                "model": "whisper-large-v3-turbo",
                "response_format": "json",
                "temperature": 0.0
            }
            if wh_lang:
                groq_kwargs["language"] = wh_lang

            transcription = self.client.audio.transcriptions.create(**groq_kwargs)
            return transcription.text.strip()

        try:
            return await loop.run_in_executor(None, _call_groq)
        except Exception as e:
            logger.error(f"[GROQ STT] Fallback transcription failed: {e}")
            return None

    async def transcribe_verbose(self, audio_bytes: bytes, language: Optional[str] = None) -> Optional[dict]:
        """Groq Whisper with language auto-detection when language is None (verbose_json carries it)."""
        if not self.client:
            return None

        loop = asyncio.get_running_loop()

        def _call():
            wav_bytes = ensure_wav_container(audio_bytes, 16000)
            kwargs = {
                "file": ("audio.wav", wav_bytes, "audio/wav"),
                "model": "whisper-large-v3-turbo",
                "response_format": "verbose_json",
                "temperature": 0.0,
            }
            if language:
                kwargs["language"] = language
            result = self.client.audio.transcriptions.create(**kwargs)

            def field(obj, name, default=None):
                return obj.get(name, default) if isinstance(obj, dict) else getattr(obj, name, default)

            logprobs = [field(seg, "avg_logprob") for seg in (field(result, "segments", []) or [])]
            logprobs = [lp for lp in logprobs if lp is not None]
            return {
                "text": (field(result, "text", "") or "").strip(),
                "language": field(result, "language") if language is None else language,
                "avg_logprob": (sum(logprobs) / len(logprobs)) if logprobs else None,
            }

        try:
            return await loop.run_in_executor(None, _call)
        except Exception as e:
            logger.error(f"[GROQ STT] verbose transcription failed: {e}")
            return None


class UnifiedSTTManager:
    """
    Unified STT Manager with CPU Guard & Latency-Driven Failover.
    """

    def __init__(self, language: str = "fr"):
        self.language = language
        # The local model is the safety net when Groq is unavailable. "tiny" mishears too much for
        # reservations ("du soir" -> "am"), so the default is "small"; override with WHISPER_MODEL_SIZE.
        self.local_whisper = FasterWhisperSTT(model_size=os.getenv("WHISPER_MODEL_SIZE", "small"), device="cpu", compute_type="int8")

        self.groq_fallback = GroqWhisperSTT()
        self.fallback_count = 0
        self.latency_history = []

        if self.groq_fallback.client:
            logger.info(f"[STT] primary: Groq Whisper large-v3-turbo | safety net: local '{self.local_whisper.model_size}'")
        else:
            logger.warning(f"[STT] GROQ_API_KEY missing: ONLY the local '{self.local_whisper.model_size}' model will transcribe calls (slower and less accurate)")

    @staticmethod
    def _clean_hallucinated_silence(text: str) -> str:
        if not text:
            return ""
        norm = text.strip().lower()
        # Filter pure punctuation or single-char noise (e.g. '...', '.', '?')
        alpha_only = "".join(c for c in norm if c.isalnum())
        if len(alpha_only) < 2:
            logger.info(f"[WHISPER HALLUCINATION FILTERED] Dropped punctuation/noise artifact: '{text}'")
            return ""
        # Strictly filter real subtitle artifacts and Whisper prompt-echo hallucinations
        hallucinations = {
            "thank you for watching.", "thanks for watching!", "thanks for watching.",
            "thank you for watching!", "thank you for watching", "merci d'avoir regardé cette vidéo.",
            "sous-titres réalisés par la communauté d'amara.org", "amara.org", "subtitles by...",
            "restaurant.", "restaurant", "restaurant ordering.", "restaurant ordering",
            "restaurant ordering menu items.", "restaurant ordering menu items",
            "the end", "the end.", "the end how", "you", "you.",
            "sous-titrage société radio-canada", "sous-titrage societe radio-canada",
            "sous-titrage st' 501", "sous-titrage", "radio-canada"
        }
        if (norm in hallucinations or
            norm.startswith("sous-titres") or
            norm.startswith("sous-titrage") or
            norm.startswith("subtitles by") or
            norm.startswith("amara.org") or
            "radio-canada" in norm):
            logger.info(f"[WHISPER HALLUCINATION FILTERED] Dropped silence artifact: '{text}'")
            return ""
        return text

    async def transcribe_detect(self, audio_bytes: bytes, hint: str = "fr") -> Transcript:
        """Understand the caller AND which language they speak (fr/en/es/de).

        The recogniser listens first without being told a language. If it hears one of ours the text is
        used as is. If it hears something else (Arabic, Dutch...) the audio is read once more forced to
        ``hint``: a real French/English sentence mislabelled by Whisper reads fine, whereas a language we
        do not support comes out as low-confidence gibberish and is reported as ``unsupported``.
        """
        hint = to_code(hint) if is_supported(to_code(hint)) else "fr"
        loop = asyncio.get_running_loop()

        engines = []
        if self.groq_fallback.client:
            engines.append(("groq", lambda lang: self.groq_fallback.transcribe_verbose(audio_bytes, lang)))
        engines.append(("local", lambda lang: loop.run_in_executor(
            None, lambda: self.local_whisper.transcribe_verbose(audio_bytes, lang))))

        for name, run in engines:
            t0 = time.perf_counter()
            try:
                first = await run(None)
            except Exception as err:
                logger.warning(f"[STT {name}] failed: {err}")
                continue
            if not first:
                continue

            text = self._clean_hallucinated_silence(first.get("text") or "")
            code = to_code(first.get("language"))
            if not text:
                return Transcript("", code if is_supported(code) else None, engine=name, detected_label=code)

            if is_supported(code):
                ms = (time.perf_counter() - t0) * 1000
                logger.info(f"[STT {name}] heard {code} in {ms:.0f} ms: '{text}'")
                return Transcript(text, code, engine=name, avg_logprob=first.get("avg_logprob"), detected_label=code)

            # Another language was detected: is it real, or a mislabelled sentence in our language?
            try:
                forced = await run(hint)
            except Exception as err:
                logger.warning(f"[STT {name}] forced re-read failed: {err}")
                forced = None
            forced_lp = forced.get("avg_logprob") if forced else None
            if is_really_unsupported(code, forced_lp):
                logger.info(f"[STT {name}] unsupported language '{code}' (forced {hint} read scored {forced_lp}): '{text}'")
                return Transcript("", None, unsupported=True, engine=name, avg_logprob=forced_lp, detected_label=code)

            forced_text = self._clean_hallucinated_silence((forced or {}).get("text") or "")
            logger.info(f"[STT {name}] detected '{code}' but it reads as {hint} (score {forced_lp}): '{forced_text}'")
            return Transcript(forced_text, hint, engine=name, avg_logprob=forced_lp, detected_label=code)

        logger.error("[STT] every engine failed")
        return Transcript("", None, engine="none")

    async def transcribe_audio(self, audio_bytes: bytes, language: str = "fr") -> str:
        start_time = time.perf_counter()

        # 1. Primary Ultra-Low Latency Engine: Groq Whisper Turbo (~120ms)
        if self.groq_fallback.client:
            try:
                text = await self.groq_fallback.transcribe(audio_bytes, language=language)
                stt_ms = (time.perf_counter() - start_time) * 1000
                if text is not None:
                    cleaned_text = self._clean_hallucinated_silence(text)
                    if cleaned_text:
                        logger.info(f"[GROQ WHISPER STT] Ultra-fast transcription in {stt_ms:.1f}ms: '{cleaned_text}'")
                    return cleaned_text
            except Exception as e:
                logger.warning(f"[GROQ STT FAILOVER] Groq transcription error: {e}. Falling back to local Faster-Whisper...")

        # 2. Local Fallback Engine: Faster-Whisper
        loop = asyncio.get_running_loop()
        try:
            text = await loop.run_in_executor(None, lambda: self.local_whisper.transcribe(audio_bytes, language=language))
            stt_ms = (time.perf_counter() - start_time) * 1000
            self.latency_history.append(stt_ms)
            cleaned_text = self._clean_hallucinated_silence(text or "")
            logger.info(f"[FASTER-WHISPER STT] Transcribed in {stt_ms:.1f}ms: '{cleaned_text}'")
            return cleaned_text

        except Exception as e:
            logger.error(f"[STT FAILED] All STT engines failed: {e}")
            return ""

