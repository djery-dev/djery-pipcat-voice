import asyncio
import io
import logging
import os
import time
from typing import AsyncGenerator, Dict, Optional
import edge_tts

import shutil

import re

logger = logging.getLogger("pipcat.tts_service")


def _format_en_24h_time(match: re.Match) -> str:
    h = int(match.group(1))
    m = match.group(2)
    if h == 0:
        return "midnight" if m == "00" else f"12:{m} AM"
    if h == 12:
        return "noon" if m == "00" else f"12:{m} PM"
    if h < 12:
        return f"{h} AM" if m == "00" else f"{h}:{m} AM"
    h12 = h - 12
    return f"{h12} PM" if m == "00" else f"{h12}:{m} PM"


def _format_fr_time(match: re.Match) -> str:
    h = int(match.group(1))
    m = match.group(2)
    if h in (0, 24):
        return "minuit" if m == "00" else f"minuit {m}"
    if h == 12:
        return "midi" if m == "00" else f"midi {m}"
    unit = "heure" if h == 1 else "heures"
    return f"{h} {unit}" if m == "00" else f"{h} {unit} {m}"


def _format_de_time(match: re.Match) -> str:
    h = int(match.group(1))
    m = match.group(2)
    if h in (0, 24):
        return "Mitternacht" if m == "00" else f"Mitternacht {m}"
    return f"{h} Uhr" if m == "00" else f"{h} Uhr {m}"


def _format_currency_unit(amount_int: str, cents: Optional[str], singular: str, plural: str, sep: str = " ") -> str:
    unit = singular if amount_int == "1" else plural
    if not cents or cents == "00":
        return f"{amount_int} {unit}"
    return f"{amount_int} {unit}{sep}{cents}"


def normalize_text_for_tts(text: str, language: Optional[str] = 'fr') -> str:
    """
    Normalizes markdown artifacts, 24-hour times, and currency amounts across FR/EN/ES/DE
    so neural TTS engines pronounce them naturally like a human speaker (e.g., '00:00' ->
    'midnight'/'minuit', '20:00' -> '8 PM', '19:30' -> '19 heures 30', '12.50 €' -> '12 euros 50').
    """
    if not text or not text.strip():
        return text

    lang = (language or 'fr').lower()
    if lang == 'be':
        lang = 'fr'

    # Strip stray markdown emphasis/code markers and collapse whitespace
    result = re.sub(r'(\*\*|__|`)+', '', text)
    result = re.sub(r'[ \t]{2,}', ' ', result).strip()

    if lang == 'fr':
        # Currency: suffix & prefix forms (€, euros, DH/MAD, $)
        result = re.sub(
            r'(\b\d+)(?:[\.,](\d{2}))?[ \t]*(?:€|euros?\b)',
            lambda m: _format_currency_unit(m.group(1), m.group(2), 'euro', 'euros'),
            result,
            flags=re.IGNORECASE,
        )
        result = re.sub(
            r'€[ \t]*(\d+)(?:[\.,](\d{2}))?\b',
            lambda m: _format_currency_unit(m.group(1), m.group(2), 'euro', 'euros'),
            result,
        )
        result = re.sub(
            r'(\b\d+)(?:[\.,](\d{2}))?[ \t]*(?:dh|mad|dirhams?)\b',
            lambda m: _format_currency_unit(m.group(1), m.group(2), 'dirham', 'dirhams'),
            result,
            flags=re.IGNORECASE,
        )
        result = re.sub(
            r'\$[ \t]*(\d+)(?:[\.,](\d{2}))?\b',
            lambda m: _format_currency_unit(m.group(1), m.group(2), 'dollar', 'dollars'),
            result,
        )
        result = re.sub(
            r'(\b\d+)(?:[\.,](\d{2}))?[ \t]*\$',
            lambda m: _format_currency_unit(m.group(1), m.group(2), 'dollar', 'dollars'),
            result,
        )

        # Times: handle 00:00/24:00 -> minuit and 12:00 -> midi before generic hour rules
        result = re.sub(
            r'\b(24|[01]?\d)[h:]([0-5]\d)(?::00)?(?:[ \t]*h(?:eures?)?)?\b',
            _format_fr_time,
            result,
            flags=re.IGNORECASE,
        )

    elif lang == 'en':
        # Currency: $, USD, €, EUR
        result = re.sub(
            r'\$[ \t]*(\d+)(?:[\.,](\d{2}))?\b',
            lambda m: _format_currency_unit(m.group(1), m.group(2), 'dollar', 'dollars'),
            result,
        )
        result = re.sub(
            r'(\b\d+)(?:[\.,](\d{2}))?[ \t]*(USD|dollars?)\b',
            lambda m: _format_currency_unit(m.group(1), m.group(2), 'dollar', 'dollars'),
            result,
            flags=re.IGNORECASE,
        )
        result = re.sub(
            r'(\b\d+)(?:[\.,](\d{2}))?[ \t]*(?:€|EUR\b|euros?\b)',
            lambda m: _format_currency_unit(m.group(1), m.group(2), 'euro', 'euros'),
            result,
            flags=re.IGNORECASE,
        )
        result = re.sub(
            r'€[ \t]*(\d+)(?:[\.,](\d{2}))?\b',
            lambda m: _format_currency_unit(m.group(1), m.group(2), 'euro', 'euros'),
            result,
        )

        # Simplify explicit AM/PM times with :00 (e.g., 10:00 AM -> 10 AM)
        result = re.sub(r'(\b\d{1,2}):00(?::00)?[ \t]*(AM|PM)\b', r'\1 \2', result, flags=re.IGNORECASE)
        # Convert 24:00 without AM/PM -> midnight
        result = re.sub(r'\b24:00(?::00)?\b(?![ \t]*(?:AM|PM)\b)', 'midnight', result, flags=re.IGNORECASE)
        # Convert 24-hour times without AM/PM to natural 12-hour speech
        result = re.sub(
            r'\b([01]?\d|2[0-3]):([0-5]\d)(?::00)?\b(?![ \t]*(?:AM|PM)\b)',
            _format_en_24h_time,
            result,
            flags=re.IGNORECASE,
        )

    elif lang == 'es':
        # Currency: €, euros, $
        result = re.sub(
            r'(\b\d+)(?:[\.,](\d{2}))?[ \t]*(?:€|euros?\b)',
            lambda m: _format_currency_unit(m.group(1), m.group(2), 'euro', 'euros', sep=' con '),
            result,
            flags=re.IGNORECASE,
        )
        result = re.sub(
            r'€[ \t]*(\d+)(?:[\.,](\d{2}))?\b',
            lambda m: _format_currency_unit(m.group(1), m.group(2), 'euro', 'euros', sep=' con '),
            result,
        )
        result = re.sub(
            r'\$[ \t]*(\d+)(?:[\.,](\d{2}))?\b',
            lambda m: _format_currency_unit(m.group(1), m.group(2), 'dólar', 'dólares', sep=' con '),
            result,
        )

        # Times: 00:00 / 24:00 -> medianoche before generic :00 rule
        result = re.sub(r'\b(?:00|24):00(?::00)?\b', 'medianoche', result)
        result = re.sub(
            r'\b([01]?\d|2[0-3]):00(?::00)?\b',
            lambda m: f"{int(m.group(1))} en punto",
            result,
        )

    elif lang == 'de':
        # Currency: €, Euro
        result = re.sub(
            r'(\b\d+)(?:[\.,](\d{2}))?[ \t]*(?:€|Euro\b)',
            lambda m: _format_currency_unit(m.group(1), m.group(2), 'Euro', 'Euro'),
            result,
            flags=re.IGNORECASE,
        )
        result = re.sub(
            r'€[ \t]*(\d+)(?:[\.,](\d{2}))?\b',
            lambda m: _format_currency_unit(m.group(1), m.group(2), 'Euro', 'Euro'),
            result,
        )

        # Convert ASCII umlaut transliterations for natural German pronunciation
        result = re.sub(
            r'\bgeoeffnet\b',
            lambda m: 'Geöffnet' if m.group(0)[0].isupper() else 'geöffnet',
            result,
            flags=re.IGNORECASE,
        )
        result = re.sub(
            r'\boeffnungszeiten\b',
            lambda m: 'Öffnungszeiten' if m.group(0)[0].isupper() else 'öffnungszeiten',
            result,
            flags=re.IGNORECASE,
        )

        # Times: 00:00/24:00 -> Mitternacht, H:00 -> H Uhr, H:MM -> H Uhr MM
        result = re.sub(
            r'\b(24|[01]?\d):([0-5]\d)(?::00)?\b',
            _format_de_time,
            result,
        )

    # General fallback for any remaining standalone decimal '.00' or ',00' (e.g. "10.00", "10,00", "10.00%", "0.00")
    result = re.sub(r'(?<!\d)(\d+)[\.,]00(?![\d])', r'\1', result)

    return result


class PiperTTSService:
    """
    Primary 100% Local Self-Hosted Neural TTS Engine (Piper ONNX).
    Provides instant sub-150ms Time-To-First-Byte on CPU with zero network dependency.
    """
    
    MODELS = {
        'fr': 'fr_FR-siwis-medium',
        'en': 'en_US-lessac-medium',
        'es': 'es_ES-davefx-medium',
        'de': 'de_DE-thorsten-medium',
    }

    _piper_checked = False
    _piper_available = False

    def __init__(self, language: str = 'fr'):
        self.language = language
        self.model_name = self.MODELS.get(language, 'fr_FR-siwis-medium')
        if not PiperTTSService._piper_checked:
            PiperTTSService._piper_available = bool(shutil.which("piper"))
            PiperTTSService._piper_checked = True
            if PiperTTSService._piper_available:
                logger.info(f"[PIPER TTS] Local Piper CLI binary detected. Initialized for language: {language} ({self.model_name})")
            else:
                logger.info("[PIPER TTS] Piper CLI not found in system PATH; using high-speed Edge-TTS directly.")

    async def generate_audio_stream(self, text: str) -> AsyncGenerator[bytes, None]:
        """Synthesizes text locally using Piper process or native ONNX inference."""
        if not text or not text.strip():
            return

        if not self._piper_available:
            raise RuntimeError("Piper binary not found on host system")

        start_time = time.perf_counter()
        
        # Piper CLI / ONNX execution in sub-process with streaming stdout
        proc = await asyncio.create_subprocess_exec(
            "piper",
            "--model", f"{self.model_name}.onnx",
            "--output_raw",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        
        stdout, stderr = await proc.communicate(input=text.encode('utf-8'))
        
        if proc.returncode != 0:
            raise RuntimeError(f"Piper execution failed with code {proc.returncode}: {stderr.decode('utf-8')}")

        ttfb_ms = (time.perf_counter() - start_time) * 1000
        logger.info(f"[PIPER TTS] Local synthesis complete in {ttfb_ms:.1f}ms for text length {len(text)}")
        yield stdout


BROKEN_VOICE_ALIASES = {
    'en-US-AndrewNeural': 'en-US-BrianMultilingualNeural',
    'en-US-AndrewMultilingualNeural': 'en-US-BrianMultilingualNeural',
}


def resolve_voice_alias(voice_name: Optional[str]) -> Optional[str]:
    if not voice_name:
        return voice_name
    cleaned = str(voice_name).strip()
    return BROKEN_VOICE_ALIASES.get(cleaned, cleaned)


class EdgeTTSFallbackService:
    """
    Secondary Online Fallback TTS Engine (Edge-TTS).
    Provides natural neural voices across multiple languages and accents.
    """

    VOICES = {
        'fr': 'fr-FR-VivienneMultilingualNeural',
        'be': 'fr-BE-CharlineNeural',
        'en': 'en-US-AvaMultilingualNeural',
        'es': 'es-ES-XimenaNeural',
        'de': 'de-DE-SeraphinaMultilingualNeural',
    }

    VOICE_CATALOG = {
        # Multilingual (Most natural human-like voices — FR, EN, ES, DE)
        'fr-FR-VivienneMultilingualNeural': 'Vivienne Multilingual (FR/EN/ES/DE Female)',
        'fr-FR-RemyMultilingualNeural': 'Rémy Multilingual (FR/EN/ES/DE Male)',
        'en-US-AvaMultilingualNeural': 'Ava Multilingual (FR/EN/ES/DE Female)',
        'en-US-EmmaMultilingualNeural': 'Emma Multilingual (FR/EN/ES/DE Female)',
        'en-US-BrianMultilingualNeural': 'Brian Multilingual (FR/EN/ES/DE Male)',
        'de-DE-SeraphinaMultilingualNeural': 'Seraphina Multilingual (DE/EN/FR/ES Female)',
        'de-DE-FlorianMultilingualNeural': 'Florian Multilingual (DE/EN/FR/ES Male)',

        # French & Belgian French
        'fr-FR-DeniseNeural': 'Denise (FR Female)',
        'fr-FR-HenriNeural': 'Henri (FR Male)',
        'fr-BE-CharlineNeural': 'Charline (BE Female)',
        'fr-BE-GerardNeural': 'Gérard (BE Male)',

        # English (UK)
        'en-GB-SoniaNeural': 'Sonia (UK Female)',
        'en-GB-RyanNeural': 'Ryan (UK Male)',

        # Spanish
        'es-ES-XimenaNeural': 'Ximena (ES Female)',
        'es-ES-ElviraNeural': 'Elvira (ES Female)',
        'es-ES-AlvaroNeural': 'Álvaro (ES Male)',

        # German
        'de-DE-KatjaNeural': 'Katja (DE Female)',
        'de-DE-ConradNeural': 'Conrad (DE Male)',
    }

    AUTO_VOICE_MAP = {
        'fr': 'fr-FR-VivienneMultilingualNeural',
        'be': 'fr-BE-CharlineNeural',
        'en': 'en-US-AvaMultilingualNeural',
        'es': 'es-ES-XimenaNeural',
        'de': 'de-DE-SeraphinaMultilingualNeural',
    }

    def __init__(self, language: str = 'fr', voice_name: Optional[str] = None, rate: str = '+0%', pitch: str = '+0Hz'):
        self.language = language
        resolved = resolve_voice_alias(voice_name)
        if not resolved or resolved == 'auto':
            self.voice_name = self.AUTO_VOICE_MAP.get(language, 'fr-FR-VivienneMultilingualNeural')
        else:
            self.voice_name = resolved
        self.rate = rate
        self.pitch = pitch

    async def generate_audio_stream(self, text: str) -> AsyncGenerator[bytes, None]:
        if not text or not text.strip():
            return

        communicate = edge_tts.Communicate(
            text=text,
            voice=self.voice_name,
            rate=self.rate,
            pitch=self.pitch
        )

        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                yield chunk["data"]


class UnifiedTTSManager:
    """
    Production TTS Manager with Automated Failover & Customizable Voice Options.
    Primary: Piper-TTS Local ONNX -> Fallback: Edge-TTS Neural Voices
    """

    def __init__(self, language: str = 'fr', voice_name: Optional[str] = None):
        self.language = language
        self.voice_name = voice_name
        self.piper = PiperTTSService(language=language)
        self.edge = EdgeTTSFallbackService(language=language, voice_name=voice_name)
        self.fallback_count = 0

    async def generate_audio_bytes(
        self,
        text: str,
        language: Optional[str] = None,
        voice_name: Optional[str] = None,
        rate: str = '+0%',
        pitch: str = '+0Hz',
    ) -> bytes:
        """
        Synthesizes audio with automatic failover, voice selection, and latency tracking.
        Primary: Edge-TTS Neural Voices (respects selected voice_name, retries default native voice on error)
        Fallback: Piper-TTS Local ONNX
        """
        start_time = time.perf_counter()
        lang = language or self.language
        v_name = resolve_voice_alias(voice_name or self.voice_name)
        default_voice = EdgeTTSFallbackService.AUTO_VOICE_MAP.get(lang, 'fr-FR-VivienneMultilingualNeural')

        # Pre-process text to normalize times, markdown, and currency amounts naturally
        normalized_text = normalize_text_for_tts(text, lang)

        # 1. Primary: Edge-TTS Neural Voices (retry once with native default voice if custom voice fails)
        candidate_voices = [v_name or default_voice]
        if candidate_voices[0] != default_voice:
            candidate_voices.append(default_voice)

        for attempt_idx, candidate in enumerate(candidate_voices):
            try:
                buffer = io.BytesIO()
                edge_service = EdgeTTSFallbackService(language=lang, voice_name=candidate, rate=rate, pitch=pitch)
                async for chunk in edge_service.generate_audio_stream(normalized_text):
                    buffer.write(chunk)
                ttfb_ms = (time.perf_counter() - start_time) * 1000
                data = buffer.getvalue()
                if len(data) > 0:
                    logger.info(f"[EDGE-TTS SUCCESS] Streamed {len(data)} bytes in {ttfb_ms:.1f}ms for voice='{candidate}'")
                    return data
            except Exception as ex:
                self.fallback_count += 1
                if attempt_idx < len(candidate_voices) - 1:
                    logger.warning(f"[EDGE-TTS RETRY # {self.fallback_count}] Voice '{candidate}' failed ({ex}). Retrying with default '{candidate_voices[attempt_idx + 1]}'...")
                else:
                    logger.warning(f"[EDGE-TTS FAILOVER # {self.fallback_count}] Edge-TTS failed ({ex}). Triggering Piper local fallback...")

        # 2. Safety Fallback: Piper-TTS Local ONNX (offline emergency fallback)
        if self.piper._piper_available:
            try:
                buffer = io.BytesIO()
                piper_service = PiperTTSService(language=lang) if lang != self.language else self.piper
                async for chunk in piper_service.generate_audio_stream(normalized_text):
                    buffer.write(chunk)
                data = buffer.getvalue()
                if len(data) > 0:
                    return data
            except Exception as e:
                logger.error(f"[TTS CRITICAL] Both Edge-TTS and Piper fallback failed: {e}")

        return b""
