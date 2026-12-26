import aiohttp
from aiohttp import web
import asyncio
import io
import json
import logging
import os
import random
import re
import time
from typing import Optional, Dict, Any
from dotenv import load_dotenv

from services.vad_service import SileroVAD
from services.stt_service import UnifiedSTTManager
from services.tts_service import UnifiedTTSManager, resolve_voice_alias
from services.djery_brain_pipeline import DjeryBrainPipeline
from services.telnyx_bridge import TelnyxFrameSerializer
from services.call_context import CallContext, CallIdentityError
from services.call_session import CallSession, SessionConfig, FILLERS
from services.echo_filter import EchoGuard

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("pipcat.master_server")

PORT = int(os.getenv("PORT", os.getenv("PIPCAT_PORT", "8765")))
BACKEND_URL = os.getenv("DJERY_BACKEND_URL", "http://127.0.0.1:8000")
VOICE_REVISION = "2026-12-26-v4-time-colon-fix"

brain_pipeline = DjeryBrainPipeline(backend_url=BACKEND_URL)
stt_manager = UnifiedSTTManager(language="fr")
tts_manager = UnifiedTTSManager(language="fr")

def _float_env(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


async def handle_telnyx_stream(websocket, path):
    """
    Handles one live phone call (Twilio / Telnyx media stream).

    All the logic (listening while thinking, interruption, history trimming) lives in
    services/call_session.py. Everything that identifies the call (restaurant, language, call id,
    call token) comes from the stream parameters Laravel put in the TwiML, and nothing is shared
    between two calls: each has its own conversation, history and voice-activity detector.
    """
    logger.info(f"[TELNYX CALL CONNECTED] Inbound media stream from {websocket.remote_address}")
    config = SessionConfig(
        barge_in_ms=int(_float_env("BARGE_IN_MS", 120)),
        barge_in_lockout_s=_float_env("BARGE_IN_LOCKOUT_S", 0.3),
        speaking_margin=_float_env("BARGE_IN_MARGIN", 2.0),
    )
    session = CallSession(
        websocket=websocket,
        serializer=TelnyxFrameSerializer(),
        vad=SileroVAD(speech_hangover_ms=_float_env("VAD_HANGOVER_MS", 800.0)),  # per call: it keeps state about the speaker
        stt=stt_manager,
        tts=tts_manager,
        brain=brain_pipeline,
        voice_for_language=get_voice_for_language,
        config=config,
    )

    try:
        async for raw_msg in websocket:
            try:
                data = json.loads(raw_msg)
            except Exception:
                continue
            if not await session.handle_event(data):
                break
    except Exception as e:
        logger.info(f"[TELNYX WS DISCONNECTED]: {e}")
    finally:
        await session.close()


def detect_spoken_language(text: str) -> str:
    """
    Automatically detects spoken language (fr, be, es, de, en) from customer speech.
    Supports standard French, Belgian French, Spanish, German, and English.
    """
    if not text:
        return "fr"
    low = text.lower()

    # Belgian French specific regional markers
    be_markers = [
        "septante", "nonante", "huitante", "octante", "gsm", "mitraillette", "fricadelle", 
        "frikandel", "jupiler", "une pinte", "à tantôt", "a tantot", "bourgmestre", 
        "chicon", "carbonnade", "waterzooi", "croquette de crevette", "s'il vous plaît", "sil vous plait"
    ]
    be_score = sum(2 for w in be_markers if re.search(rf"\b{re.escape(w)}\b", low))

    # Spanish cues & keywords
    es_words = [
        "hola", "buenos", "buenas", "días", "dias", "tardes", "noches", "por favor", "gracias", 
        "muchas gracias", "de nada", "quisiera", "quiero", "deseo", "me gustaría", "necesito",
        "mesa", "reserva", "reservar", "reservación", "reservacion", "carta", "menú", "menu", 
        "comida", "cenar", "cena", "almorzar", "almuerzo", "comer", "beber", "tomar", 
        "cuenta", "la cuenta", "para llevar", "a domicilio", "somos", "personas", 
        "uno", "una", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve", "diez", 
        "hoy", "mañana", "manana", "esta noche", "tienen", "hay", "cuánto", "cuanto", "precio", 
        "a qué hora", "sí", "si", "vale",
        "horario", "horarios", "abiertos", "abrimos", "abierto", "viernes", "lunes", "martes",
        "miércoles", "miercoles", "jueves", "sábado", "sabado", "domingo", "cuál", "cual",
        "dónde", "donde", "estamos"
    ]
    es_score = sum(1 for w in es_words if re.search(rf"\b{re.escape(w)}\b", low))

    # German cues & keywords
    de_words = [
        "hallo", "guten tag", "guten morgen", "guten abend", "guten", "tag", "abend", "danke", 
        "vielen dank", "bitte", "ich möchte", "ich mochte", "ich will", "ich hätte gern", "tisch", 
        "einen tisch", "reservieren", "reservierung", "uhr", "haben", "speisekarte", "karte", 
        "rechnung", "bestellen", "bestellung", "abholen", "liefern", "essen", "trinken", "wir sind", 
        "personen", "ein", "eine", "zwei", "drei", "vier", "fünf", "funf", "sechs", "sieben", 
        "acht", "neun", "zehn", "heute", "morgen", "ja", "nein",
        "wann", "freitag", "montag", "dienstag", "mittwoch", "donnerstag", "samstag", "sonntag",
        "geöffnet", "geoeffnet", "öffnungszeiten", "oeffnungszeiten", "offen", "geschlossen", "wo"
    ]
    de_score = sum(1 for w in de_words if re.search(rf"\b{re.escape(w)}\b", low))

    # French & Belgian French cues & keywords
    fr_words = [
        "bonjour", "bonsoir", "salut", "coucou", "s'il vous plaît", "sil vous plait", "s'il vous plait", "svp", 
        "merci", "merci beaucoup", "de rien", "je voudrais", "je veux", "j'aimerais", "commander", 
        "commande", "une commande", "frites", "boisson", "livraison", "emporter", "à emporter", "table", "une table", 
        "réservation", "reservation", "réserver", "reserver", "combien", "addition", "l'addition", 
        "un", "une", "deux", "trois", "quatre", "cinq", "six", "sept", "huit", "neuf", "dix", 
        "septante", "nonante", "personnes", "personne", "nous sommes", "plats", "menu", "la carte", 
        "carte", "oui", "non", "ce soir", "demain", "ce midi", "midi", "pour", "est-ce", "avez-vous"
    ]
    fr_score = sum(1 for w in fr_words if re.search(rf"\b{re.escape(w)}\b", low))

    # Common English cues & keywords
    en_words = [
        "hello", "hi", "hey", "good morning", "good afternoon", "good evening", "please", 
        "thank you", "thanks", "i want", "i would like", "i'd like", "i need", "order", "to order", 
        "place an order", "delivery", "takeout", "takeaway", "pickup", "book", "booking", 
        "book a table", "table", "a table", "reservation", "reserve", "tonight", "tomorrow", 
        "today", "how much", "bill", "the check", "check", "vegetarian", "gluten", "can i", 
        "do you", "do you have", "have", "what", "one", "two", "three", "four", "five", "six", "seven", 
        "eight", "nine", "ten", "food", "drinks", "yes", "no"
    ]
    en_score = sum(1 for w in en_words if re.search(rf"\b{re.escape(w)}\b", low))

    if be_score > 0 and (fr_score + be_score) >= max(es_score, de_score, en_score):
        return "be"

    scores = {"fr": fr_score, "es": es_score, "de": de_score, "en": en_score}
    max_lang = max(scores, key=scores.get)
    if scores[max_lang] > 0:
        return max_lang
    return None


def get_voice_for_language(lang: str, configured_voice: Optional[str] = None, v_map: Optional[dict] = None) -> str:
    """
    Selects a native neural speaker voice matching the target spoken language.
    Preserves gender preference from configured_voice, and only reuses configured_voice
    directly when its locale prefix already matches the target language family.
    """
    raw_lang = (lang or "fr").lower().strip()
    if raw_lang in ("auto", ""):
        clean_lang = "fr"
    else:
        clean_lang = raw_lang

    family = "fr" if clean_lang in ("fr", "be") else clean_lang

    if isinstance(v_map, dict):
        mapped = v_map.get(clean_lang) or v_map.get(family)
        if mapped and mapped != "auto":
            return resolve_voice_alias(str(mapped).strip())

    male_hints = ("andrew", "brian", "henri", "remy", "gerard", "ryan", "alvaro", "conrad", "florian", "yves", "christoph", "male")
    is_male = False
    cfg = resolve_voice_alias((configured_voice or "").strip())
    if cfg and cfg != "auto":
        cfg_lower = cfg.lower()
        is_male = any(h in cfg_lower for h in male_hints)
        cfg_prefix = cfg_lower.split("-", 1)[0] if "-" in cfg_lower else ""
        if cfg_prefix == family:
            return cfg

    female_map = {
        "fr": "fr-FR-VivienneMultilingualNeural",
        "be": "fr-BE-CharlineNeural",
        "en": "en-US-AvaMultilingualNeural",
        "es": "es-ES-XimenaNeural",
        "de": "de-DE-SeraphinaMultilingualNeural",
    }
    male_map = {
        "fr": "fr-FR-RemyMultilingualNeural",
        "be": "fr-BE-GerardNeural",
        "en": "en-US-BrianMultilingualNeural",
        "es": "es-ES-AlvaroNeural",
        "de": "de-DE-FlorianMultilingualNeural",
    }
    native_map = male_map if is_male else female_map
    return native_map.get(clean_lang, native_map.get(family, native_map["fr"]))


async def handle_browser_client(websocket, path):
    """
    Handles local browser testing for WebRTC / WebSocket widgets.
    Supports both text_prompt (from Web Speech API) and binary/base64 audio blobs (from browser mic).
    """
    logger.info(f"[BROWSER CLIENT CONNECTED] {websocket.remote_address}")
    session_config = {
        "restaurant_slug": "djery-classic",
        "language": "auto",
        "active_language": "fr",
        "last_spoken_language": "fr",
    }
    messages_history = []
    # The browser microphone picks up the speakers: what the assistant says must not come back as the caller.
    echo_guard = EchoGuard(tail_s=2.5)
    MP3_BYTES_PER_SECOND = 6000.0  # Edge-TTS speaks at roughly 48 kbit/s

    try:
        async for raw_message in websocket:
            user_text = ""
            req_lang = session_config.get("language", "auto")

            if isinstance(raw_message, bytes):
                # Direct audio binary chunk from browser microphone
                t_stt = time.perf_counter()
                logger.info(f"[BROWSER BINARY AUDIO] Received {len(raw_message)} bytes of audio stream. Transcribing...")
                user_text = await stt_manager.transcribe_audio(raw_message, language=req_lang)
                stt_latency = (time.perf_counter() - t_stt) * 1000
                logger.info(f"[BROWSER AUDIO STT RESULT] ({stt_latency:.1f}ms): '{user_text}'")

            else:
                try:
                    data = json.loads(raw_message)
                except Exception:
                    continue

                msg_type = data.get("type")

                if msg_type == "config":
                    session_config.update(data.get("payload", {}))
                    messages_history.clear()
                    cfg_lang = session_config.get("language", "auto")
                    if cfg_lang and cfg_lang != "auto":
                        clean_cfg = "fr" if cfg_lang == "be" else cfg_lang
                        session_config["active_language"] = clean_cfg
                        session_config["last_spoken_language"] = clean_cfg
                    logger.info(f"[BROWSER CONFIG] {session_config}")
                    await websocket.send(json.dumps({"type": "ready"}))

                    trigger_greeting = data.get("payload", {}).get("trigger_greeting", True)
                    if trigger_greeting:
                        req_lang = session_config.get("language", "fr")
                        if req_lang == "auto" or not req_lang or req_lang == "be":
                            req_lang = "fr"  # Default start language to French

                        restaurant_name = session_config.get("restaurant_name", "Djery Classic")
                        greetings_pools = {
                            "en": [
                                f"Hello and welcome to {restaurant_name}! How can I help you today?",
                                f"Welcome to {restaurant_name}! How may I assist you today?",
                                f"Hello! Thanks for calling {restaurant_name}. What can I do for you today?",
                                f"Welcome to {restaurant_name}! I can help with reservations, orders, menu details, or tracking. How can I help?",
                            ],
                            "fr": [
                                f"Bonjour et bienvenue chez {restaurant_name} ! Comment puis-je vous aider aujourd'hui ?",
                                f"Bienvenue chez {restaurant_name} ! Que puis-je faire pour vous aujourd'hui ?",
                                f"Bonjour ! Merci d'avoir contacté {restaurant_name}. Comment puis-je vous aider ?",
                                f"Bienvenue chez {restaurant_name} ! Je suis à votre service pour vos réservations, commandes ou questions.",
                            ],
                            "es": [
                                f"¡Hola y bienvenido a {restaurant_name}! ¿Cómo puedo ayudarle hoy?",
                                f"¡Bienvenido a {restaurant_name}! ¿En qué puedo ayudarle hoy?",
                                f"¡Hola! Gracias por llamar a {restaurant_name}. ¿Qué puedo hacer por usted hoy?",
                            ],
                            "de": [
                                f"Hallo und willkommen bei {restaurant_name}! Wie kann ich Ihnen heute helfen?",
                                f"Willkommen bei {restaurant_name}! Was kann ich heute für Sie tun?",
                                f"Hallo! Vielen Dank für Ihren Anruf bei {restaurant_name}. Wie kann ich Ihnen helfen?",
                            ],
                        }
                        req_pool = greetings_pools.get(req_lang, greetings_pools["fr"])
                        greeting_text = session_config.get("custom_greeting") or random.choice(req_pool)

                        logger.info(f"[INSTANT CALL GREETING] Djery AI starting conversation in '{req_lang}': '{greeting_text}'")

                        t0 = time.perf_counter()
                        current_lang = req_lang
                        session_config["active_language"] = current_lang
                        session_config["last_spoken_language"] = current_lang

                        # Record in history so LLM retains caller greeting context
                        messages_history.append({"role": "assistant", "content": greeting_text})

                        # Synthesize initial greeting audio with low-latency neural voice
                        v_name = get_voice_for_language(current_lang, session_config.get("voice_name"), session_config.get("voice_language_map"))
                        audio_bytes = await tts_manager.generate_audio_bytes(
                            greeting_text,
                            language=current_lang,
                            voice_name=v_name,
                            rate=session_config.get("voice_rate", "+0%"),
                            pitch=session_config.get("voice_pitch", "+0Hz"),
                        )
                        greet_ms = (time.perf_counter() - t0) * 1000
                        echo_guard.assistant_said(greeting_text, len(audio_bytes or b"") / MP3_BYTES_PER_SECOND)

                        # Send transcript payload to UI at the EXACT same instant audio begins
                        await websocket.send(json.dumps({
                            "type": "transcript",
                            "role": "assistant",
                            "content": greeting_text,
                            "metrics": {
                                "brain_ms": 1,
                                "tts_ttfb_ms": greet_ms,
                                "total_elapsed_ms": greet_ms
                            }
                        }))

                        await websocket.send(json.dumps({"type": "audio_start"}))
                        if audio_bytes:
                            await websocket.send(audio_bytes)
                        await websocket.send(json.dumps({"type": "audio_end"}))
                    continue

                elif msg_type == "set_language":
                    new_lang = data.get("language", "fr")
                    session_config["language"] = new_lang
                    clean_lang = "fr" if new_lang in ["be", "auto"] else new_lang
                    session_config["active_language"] = clean_lang
                    session_config["last_spoken_language"] = clean_lang
                    logger.info(f"[BROWSER CLIENT SET_LANGUAGE] Updated session language to: {new_lang} (active: {clean_lang})")
                    await websocket.send(json.dumps({"type": "language_updated", "language": new_lang}))
                    continue

                elif msg_type == "barge_in":
                    logger.info(f"[BROWSER BARGE-IN] User interrupted assistant speech for session: {session_config.get('restaurant_slug')}")
                    continue

                elif msg_type == "silence_prompt":
                    client_lang = data.get("language")
                    if client_lang and client_lang not in ["auto", None]:
                        req_lang = client_lang
                    else:
                        req_lang = session_config.get("active_language") or session_config.get("last_spoken_language") or session_config.get("language") or "fr"

                    if req_lang == "be" or not req_lang or req_lang == "auto":
                        req_lang = "fr"

                    silence_prompts = {
                        "fr": [
                            "Êtes-vous toujours là ? Je suis à votre écoute pour votre commande ou votre réservation.",
                            "Je reste à votre disposition. Dites simplement ce que vous désirez dès que vous êtes prêt."
                        ],
                        "en": [
                            "Are you still there? I'm listening whenever you're ready to place an order or book a table.",
                            "I'm still here. Just let me know what you need whenever you're ready."
                        ],
                        "es": [
                            "¿Sigue ahí? Le escucho cuando desee hacer un pedido o una reserva.",
                            "Sigo a su disposición. Dígame en qué puedo ayudarle cuando esté listo."
                        ],
                        "de": [
                            "Sind Sie noch da? Ich bin für Ihre Bestellung oder Reservierung da.",
                            "Ich bin weiterhin für Sie da. Sagen Sie mir einfach Bescheid, sobald Sie bereit sind."
                        ],
                    }
                    pool = silence_prompts.get(req_lang, silence_prompts["fr"])
                    count = int(data.get("count", 0))
                    prompt_text = pool[min(count, len(pool) - 1)]

                    v_name = get_voice_for_language(req_lang, session_config.get("voice_name"), session_config.get("voice_language_map"))
                    audio_bytes = await tts_manager.generate_audio_bytes(
                        prompt_text,
                        language=req_lang,
                        voice_name=v_name,
                        rate=session_config.get("voice_rate", "+0%"),
                        pitch=session_config.get("voice_pitch", "+0Hz"),
                    )

                    await websocket.send(json.dumps({
                        "type": "transcript",
                        "role": "assistant",
                        "content": prompt_text,
                        "is_silence": True
                    }))

                    await websocket.send(json.dumps({"type": "audio_start"}))
                    if audio_bytes:
                        await websocket.send(audio_bytes)
                    await websocket.send(json.dumps({"type": "audio_end"}))
                    continue

                elif msg_type == "audio_blob":
                    payload_b64 = data.get("data", "")
                    blob_lang = data.get("language") or req_lang
                    if payload_b64:
                        import base64
                        try:
                            audio_bytes = base64.b64decode(payload_b64)
                            t_stt = time.perf_counter()
                            user_text = await stt_manager.transcribe_audio(audio_bytes, language=blob_lang)
                            stt_latency = (time.perf_counter() - t_stt) * 1000
                            logger.info(f"[BROWSER B64 AUDIO STT RESULT] ({stt_latency:.1f}ms): '{user_text}'")
                            if user_text:
                                await websocket.send(json.dumps({
                                    "type": "transcript",
                                    "role": "user",
                                    "content": user_text
                                }))
                        except Exception as e:
                            logger.error(f"[BROWSER B64 DECODE ERR] {e}")

                elif msg_type == "text_prompt":
                    user_text = data.get("text", "").strip()
                    req_lang = data.get("language") or session_config.get("language", "auto")

            if not user_text:
                continue

            if msg_type != "text_prompt" and echo_guard.is_echo(user_text):
                logger.info(f"[BROWSER ECHO DROPPED] '{user_text}' is the assistant's own voice coming back through the microphone")
                continue

            user_clean_norm = re.sub(r'[^\w\s]', '', user_text.strip().lower())
            now_ts = time.time()
            last_prompt = session_config.get("last_user_prompt", "")
            last_ts = session_config.get("last_prompt_time", 0)

            # Drop pure Whisper / STT hallucinations and phantom filler noises
            if re.match(r'^(thank you for watching|thanks for watching|subtitles by|sous-titres|amara\.org|mbc)[.!]?$', user_clean_norm):
                logger.info(f"[BROWSER STT] Dropped phantom hallucination: '{user_text}'")
                continue

            # Drop immediate network duplicate (same text within 1.5s)
            if user_clean_norm and user_clean_norm == last_prompt and (now_ts - last_ts) < 1.5:
                logger.info(f"[BROWSER DEDUP] Dropping rapid network duplicate '{user_text}'")
                continue

            session_config["last_user_prompt"] = user_clean_norm
            session_config["last_prompt_time"] = now_ts
            # Determine turn language with adaptive cross-language switching
            session_lang = session_config.get("language", "auto")
            detected_lang = detect_spoken_language(user_text)

            if detected_lang:
                turn_lang = "fr" if detected_lang == "be" else detected_lang
                session_config["active_language"] = turn_lang
                session_config["last_spoken_language"] = turn_lang
                if session_lang != "auto" and detected_lang != session_lang:
                    logger.info(f"[LANG ADAPTIVE SWITCH] Session was '{session_lang}', switching to detected '{detected_lang}' from: '{user_text}'")
                    session_config["language"] = detected_lang
                    try:
                        await websocket.send(json.dumps({"type": "language_updated", "language": detected_lang}))
                    except Exception:
                        pass
                else:
                    try:
                        await websocket.send(json.dumps({"type": "language_updated", "language": detected_lang}))
                    except Exception:
                        pass
                current_lang = turn_lang
            else:
                # Ambiguous short utterance (e.g. dish name like 'Royal mania') -> preserve active/last spoken language!
                if req_lang and req_lang != "auto":
                    current_lang = "fr" if req_lang == "be" else req_lang
                else:
                    current_lang = session_config.get("active_language") or session_config.get("last_spoken_language") or "fr"
                session_config["active_language"] = current_lang
                session_config["last_spoken_language"] = current_lang
            
            t0 = time.perf_counter()
            logger.info(f"[BROWSER USER (turn lang={current_lang})]: '{user_text}'")

            # Broadcast user transcript to UI only for audio binary STT (not text_prompt, which client already rendered locally)
            if msg_type != "text_prompt":
                await websocket.send(json.dumps({
                    "type": "transcript",
                    "role": "user",
                    "content": user_text
                }))

            full_assistant_reply = ""
            chunks_to_speak = []
            turn_state = {}
            brain_latency = 0

            async def run_brain():
                nonlocal full_assistant_reply, turn_state, brain_latency
                async for chunk in brain_pipeline.execute_turn_stream(
                    restaurant_slug=session_config.get("restaurant_slug", "djery-classic"),
                    message=user_text,
                    conversation_id=session_config.get("conversation_id", f"voice_session_{int(time.time()*1000)}"),
                    messages_history=messages_history,
                    language=current_lang
                ):
                    full_assistant_reply = chunk.get("full_content") or chunk["text"]
                    chunks_to_speak.append(chunk["text"])
                    turn_state = chunk.get("state") or turn_state
                    brain_latency = chunk.get("brain_latency_ms", brain_latency)

            brain_task = asyncio.ensure_future(run_brain())
            done, _ = await asyncio.wait({brain_task}, timeout=3.0)
            if not done:
                # The brain is slow: say "one moment" once instead of leaving the caller in silence.
                filler_text = FILLERS.get(current_lang, FILLERS["fr"])
                try:
                    filler_audio = await tts_manager.generate_audio_bytes(
                        filler_text,
                        language=current_lang,
                        voice_name=get_voice_for_language(current_lang, session_config.get("voice_name"), session_config.get("voice_language_map")),
                        rate=session_config.get("voice_rate", "+0%"),
                        pitch=session_config.get("voice_pitch", "+0Hz"),
                    )
                    echo_guard.assistant_said(filler_text, len(filler_audio or b"") / MP3_BYTES_PER_SECOND)
                    await websocket.send(json.dumps({"type": "transcript", "role": "assistant", "content": filler_text, "is_filler": True}))
                    await websocket.send(json.dumps({"type": "audio_start"}))
                    if filler_audio:
                        await websocket.send(filler_audio)
                    await websocket.send(json.dumps({"type": "audio_end"}))
                except Exception as filler_err:
                    logger.warning(f"[BROWSER FILLER] could not say 'one moment': {filler_err}")
            await brain_task

            if not chunks_to_speak and full_assistant_reply:
                chunks_to_speak = [full_assistant_reply]

            if not chunks_to_speak:
                continue

            # Resolve authoritative TTS language from the actual reply so a single-language
            # configured speaker (e.g. Henri/FR) switches immediately on EN/ES/DE replies.
            state_lang = str((turn_state or {}).get("language") or "").lower().strip()
            if state_lang in ("en", "fr", "es", "de", "be"):
                tts_lang = state_lang
            else:
                tts_lang = detect_spoken_language(full_assistant_reply) or current_lang

            v_name = get_voice_for_language(tts_lang, session_config.get("voice_name"), session_config.get("voice_language_map"))

            # 1. Synthesize Chunk 0 immediately for ultra-fast lead-in TTFB (~400ms)
            chunk_0 = chunks_to_speak[0]
            t_tts0 = time.perf_counter()
            audio_0 = await tts_manager.generate_audio_bytes(
                chunk_0,
                language=tts_lang,
                voice_name=v_name,
                rate=session_config.get("voice_rate", "+0%"),
                pitch=session_config.get("voice_pitch", "+0Hz"),
            )
            tts0_ms = (time.perf_counter() - t_tts0) * 1000
            total_ttfb = (time.perf_counter() - t0) * 1000

            logger.info(f"[AUDIO PIPELINE TTFB] Chunk 0 ('{chunk_0[:30]}...') ready in {tts0_ms:.1f}ms. Total prompt-to-audio: {total_ttfb:.1f}ms")

            # 2. Release transcript and start audio AT THE EXACT SAME INSTANT
            await websocket.send(json.dumps({
                "type": "transcript",
                "role": "assistant",
                "content": full_assistant_reply,
                "chunk": chunk_0,
                "is_first": True,
                "state": turn_state,
                "metrics": {
                    "brain_ms": brain_latency,
                    "tts_ttfb_ms": tts0_ms,
                    "total_elapsed_ms": total_ttfb
                }
            }))

            await websocket.send(json.dumps({"type": "audio_start"}))
            spoken_bytes = len(audio_0 or b"")
            if audio_0:
                await websocket.send(audio_0)

            # 3. Concurrently synthesize and stream subsequent chunks while Chunk 0 is actively playing
            if len(chunks_to_speak) > 1:
                for next_chunk in chunks_to_speak[1:]:
                    if not next_chunk.strip():
                        continue
                    t_next = time.perf_counter()
                    audio_next = await tts_manager.generate_audio_bytes(
                        next_chunk,
                        language=tts_lang,
                        voice_name=v_name,
                        rate=session_config.get("voice_rate", "+0%"),
                        pitch=session_config.get("voice_pitch", "+0Hz"),
                    )
                    dur_next = (time.perf_counter() - t_next) * 1000
                    logger.info(f"[AUDIO PIPELINE STREAM] Next chunk ('{next_chunk[:30]}...') ready in {dur_next:.1f}ms ({len(audio_next)}B)")
                    if audio_next:
                        spoken_bytes += len(audio_next)
                        await websocket.send(audio_next)

            # 4. Notify browser that all chunks for this turn have been transmitted
            await websocket.send(json.dumps({"type": "audio_end"}))

            if full_assistant_reply:
                echo_guard.assistant_said(full_assistant_reply, spoken_bytes / MP3_BYTES_PER_SECOND)
                session_config["last_assistant_speech"] = re.sub(r'[^\w\s]', '', full_assistant_reply.lower())
                session_config["last_assistant_time"] = time.time()
    except Exception as e:
        logger.info(f"[BROWSER CLIENT DISCONNECTED]: {e}")


class WebSocketAdapter:
    def __init__(self, ws):
        self._ws = ws
        self.remote_address = ("client", 0)

    async def send(self, message):
        if isinstance(message, str):
            await self._ws.send_str(message)
        elif isinstance(message, (bytes, bytearray)):
            await self._ws.send_bytes(bytes(message))

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            msg = await self._ws.receive()
            if msg.type == aiohttp.WSMsgType.TEXT:
                return msg.data
            elif msg.type == aiohttp.WSMsgType.BINARY:
                return msg.data
            else:
                raise StopAsyncIteration
        except Exception:
            raise StopAsyncIteration

async def http_health(request):
    return web.json_response({
        "status": "online",
        "service": "Djery Pipcat Voice AI Worker",
        "port": PORT,
        "voice_revision": VOICE_REVISION,
    })

async def ws_route_handler(request):
    ws = web.WebSocketResponse()
    await ws.prepare(request)
    adapter = WebSocketAdapter(ws)
    path = request.path
    try:
        if "telnyx" in path or "twilio" in path:
            await handle_telnyx_stream(adapter, path)
        else:
            await handle_browser_client(adapter, path)
    except Exception as e:
        logger.info(f"[WS DISCONNECTED]: {e}")
    return ws

async def root_handler(request):
    if request.headers.get("Upgrade", "").lower() == "websocket":
        return await ws_route_handler(request)
    return await http_health(request)

def create_app():
    app = web.Application()
    app.router.add_get("/", root_handler)
    app.router.add_get("/health", http_health)
    app.router.add_get("/ws/browser", ws_route_handler)
    app.router.add_get("/ws/telnyx", ws_route_handler)
    app.router.add_get("/ws/twilio", ws_route_handler)
    app.router.add_get("/ws/pipcat", ws_route_handler)
    return app

if __name__ == "__main__":
    logger.info(f"🎙️ Starting Djery Voice AI Master Worker on port {PORT}...")
    logger.info(f"   -> STT: Faster-Whisper INT8 (Primary Local) | Groq Whisper Turbo (Fallback)")
    logger.info(f"   -> TTS: Piper-TTS ONNX (Primary Local) | Edge-TTS (Fallback)")
    logger.info(f"   -> Telephony: Telnyx TeXML Media Streams on /ws/telnyx")
    logger.info(f"   -> Browser Testing on /ws/browser & /ws/pipcat")
    logger.info(f"   -> HTTP Health Check on / & /health")
    app = create_app()
    web.run_app(app, host="0.0.0.0", port=PORT)
