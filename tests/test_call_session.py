"""The call as the caller lives it: soft voice, talking while the assistant thinks, interrupting it.

Everything around the session is faked (phone, speech recognition, brain, voice) so each test
drives exact audio and checks exactly what the session did with it."""
import asyncio
import base64
import json
import math
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from services.audio_levels import rms_dbfs  # noqa: E402
from services.call_session import FILLERS  # noqa: E402
from services.language_detection import Transcript  # noqa: E402
from services.call_session import CallSession, SessionConfig  # noqa: E402
from services.telnyx_bridge import TelnyxFrameSerializer  # noqa: E402
from services.vad_service import EnergyVAD  # noqa: E402

FRAME = 640  # 20 ms of 16 kHz 16-bit mono


def tone(ms, rms_db, freq=220):
    n = int(16000 * ms / 1000)
    peak = 32768 * (10 ** (rms_db / 20)) * math.sqrt(2)
    return b"".join(int(peak * math.sin(2 * math.pi * freq * i / 16000)).to_bytes(2, "little", signed=True) for i in range(n))


def noise(ms, rms_db, seed=3):
    rnd = random.Random(seed)
    amp = 32768 * (10 ** (rms_db / 20)) * math.sqrt(3)
    return b"".join(int(rnd.uniform(-amp, amp)).to_bytes(2, "little", signed=True) for _ in range(int(16000 * ms / 1000)))


class PhoneSerializer(TelnyxFrameSerializer):
    """Real outbound framing; inbound audio is handed over as base64 16 kHz PCM for easy test input."""

    def decode_inbound_media(self, payload_b64):
        return base64.b64decode(payload_b64)


class FakeWebSocket:
    def __init__(self):
        self.sent = []

    async def send(self, message):
        self.sent.append(json.loads(message))

    @property
    def media_frames(self):
        return [m for m in self.sent if m.get("event") == "media"]

    @property
    def clears(self):
        return [m for m in self.sent if m.get("event") == "clear"]


class FakeSTT:
    def __init__(self, answers, delay=0.0, hang_first=False):
        self.answers = list(answers)
        self.delay = delay
        self.hang_first = hang_first  # first recognition never finishes by itself (it gets cancelled/merged)
        self.calls = []  # (audio_bytes, language)
        self.finished = 0

    async def transcribe_audio(self, pcm, language="fr"):
        index = len(self.calls)  # the answer belongs to the call, not to the order calls finish in
        self.calls.append((pcm, language))
        if self.hang_first and index == 0:
            await asyncio.Event().wait()
        if self.delay:
            await asyncio.sleep(self.delay)
        self.finished += 1
        return self.answers[index] if index < len(self.answers) else ""


class DetectingSTT:
    """Like UnifiedSTTManager.transcribe_detect: returns the text AND the detected language."""

    def __init__(self, results):
        self.results = list(results)  # Transcript objects, one per recognition
        self.hints = []

    async def transcribe_detect(self, pcm, hint="fr"):
        self.hints.append(hint)
        return self.results[len(self.hints) - 1]


class FakeTTS:
    _cache = {}

    def __init__(self, seconds=0.4):
        self.seconds = seconds
        self.texts = []
        self.calls = []  # (text, language, voice_name)
        if seconds not in FakeTTS._cache:  # generating a tone sample by sample in Python is slow: do it once
            FakeTTS._cache[seconds] = tone(int(seconds * 1000), -20, freq=300)

    async def generate_audio_bytes(self, text, language=None, voice_name=None):
        self.texts.append(text)
        self.calls.append((text, language, voice_name))
        return FakeTTS._cache[self.seconds]


class FakeBrain:
    """Mimics DjeryBrainPipeline.execute_turn_stream, including how it edits the history."""

    def __init__(self, replies, delay=0.0, gate=None):
        self.replies = list(replies)
        self.delay = delay
        self.gate = gate  # an asyncio.Event: the FIRST request answers only once the test sets it
        self.messages = []
        self.languages = []

    async def execute_turn_stream(self, restaurant_slug, message, conversation_id, customer_phone=None,
                                  messages_history=None, language="fr", is_initial_greeting=False,
                                  voice_session_id=None, call_token=None):
        self.messages.append(message)
        self.languages.append(language)
        messages_history.append({"role": "user", "content": message})
        if self.gate is not None and len(self.messages) == 1:
            await self.gate.wait()
        if self.delay:
            await asyncio.sleep(self.delay)
        reply = self.replies.pop(0) if self.replies else "ok"
        messages_history.append({"role": "assistant", "content": reply})
        yield {"type": "sentence", "text": reply, "full_content": reply, "brain_latency_ms": 1.0}


START = {"event": "start", "streamSid": "MZtest", "start": {"customParameters": {
    "session_id": "call-uuid-1", "call_token": "1.sig", "restaurant_slug": "chez-nour",
    "restaurant_name": "Chez Nour", "language": "fr", "caller_phone": "+32470000001"}}}


class SessionTestCase(unittest.IsolatedAsyncioTestCase):
    def make(self, stt_answers=(), stt_delay=0.0, brain_replies=(), brain_delay=0.0, tts_seconds=0.4,
             stt_hang_first=False, brain_gate=None, detected=None, **cfg):
        defaults = dict(barge_in_lockout_s=0.0, frame_delay_s=0.0, stale_wait_s=2.0)
        defaults.update(cfg)
        self.ws = FakeWebSocket()
        self.stt = DetectingSTT(detected) if detected is not None else FakeSTT(stt_answers, stt_delay, stt_hang_first)
        self.tts = FakeTTS(tts_seconds)
        self.brain = FakeBrain(brain_replies, brain_delay, brain_gate)
        self.session = CallSession(
            websocket=self.ws, serializer=PhoneSerializer(), vad=EnergyVAD(), stt=self.stt, tts=self.tts,
            brain=self.brain, voice_for_language=lambda lang: f"voice-{lang}", config=SessionConfig(**defaults))
        return self.session

    async def asyncTearDown(self):
        await self.session.close()

    async def start(self):
        self.assertTrue(await self.session.handle_event(START))
        await self.session._drain(timeout=5)

    async def feed(self, pcm):
        for i in range(0, len(pcm) - FRAME + 1, FRAME):
            payload = base64.b64encode(pcm[i:i + FRAME]).decode()
            await self.session.handle_event({"event": "media", "media": {"payload": payload}})
            await asyncio.sleep(0)

    async def until(self, predicate, timeout=4.0):
        end = asyncio.get_running_loop().time() + timeout
        while not predicate():
            if asyncio.get_running_loop().time() > end:
                self.fail("timed out waiting for the condition")
            await asyncio.sleep(0.01)


class ListeningTest(SessionTestCase):
    async def test_a_soft_caller_is_heard_lifted_and_answered(self):
        self.make(stt_answers=["quelle heure vous fermez"], brain_replies=["Nous fermons a vingt-deux heures."])
        await self.start()
        await self.feed(noise(500, -56) + tone(700, -38) + noise(1100, -56))
        await self.until(lambda: self.brain.messages)

        self.assertEqual(self.brain.messages, ["quelle heure vous fermez"])
        heard_audio = self.stt.calls[0][0]
        self.assertGreater(rms_dbfs(heard_audio), -28, "a -38 dBFS voice reached the recogniser unamplified")
        self.assertGreater(len(heard_audio), 0.7 * 32000, "the sentence was cut")

    async def test_the_first_syllable_is_not_lost(self):
        self.make(stt_answers=["bonjour"], brain_replies=["Bonjour."])
        await self.start()
        lead = tone(300, -45)  # the very start of the word is soft
        await self.feed(noise(500, -56) + lead + tone(500, -30) + noise(1100, -56))
        await self.until(lambda: self.stt.calls)
        audio = self.stt.calls[0][0]
        # pre-roll keeps ~300 ms before the detector fired: more than the loud part alone
        self.assertGreater(len(audio), 0.5 * 32000 + 0.2 * 32000)

    async def test_a_click_is_not_a_sentence(self):
        self.make()
        await self.start()
        await self.feed(noise(500, -56) + tone(60, -20) + noise(1200, -56))
        await asyncio.sleep(0.1)
        self.assertEqual(self.stt.calls, [])
        self.assertIn("ignored_short_noise", self.session.events)

    async def test_the_assistant_answers_with_audio_on_the_line(self):
        self.make(stt_answers=["oui"], brain_replies=["D'accord."])
        await self.start()
        greeting_frames = len(self.ws.media_frames)
        self.assertGreater(greeting_frames, 0, "no greeting was played")
        await self.feed(noise(300, -56) + tone(600, -26) + noise(1000, -56))
        await self.until(lambda: len(self.ws.media_frames) > greeting_frames)
        await self.session._drain(timeout=5)
        frame = self.ws.media_frames[-1]
        self.assertEqual(frame["streamSid"], "MZtest")
        self.assertEqual(len(base64.b64decode(frame["media"]["payload"])), 160)  # 20 ms of 8 kHz mu-law


class WhileThinkingTest(SessionTestCase):
    async def test_speech_during_thinking_is_kept_and_the_stale_answer_is_not_played(self):
        gate = asyncio.Event()
        self.make(stt_answers=["un", "deux"], brain_replies=["reponse un", "reponse deux"], brain_gate=gate)
        await self.start()
        spoken_before = len(self.tts.texts)

        await self.feed(noise(300, -56) + tone(600, -26) + noise(1000, -56))  # first sentence
        await self.until(lambda: self.brain.messages)  # the brain is now thinking (held until we release it)
        await self.feed(tone(600, -26) + noise(1000, -56))  # the caller goes on meanwhile
        await self.until(lambda: len(self.stt.calls) == 2 and self.stt.finished == 2)
        gate.set()  # only now does the first answer come back: it is out of date
        await self.until(lambda: len(self.brain.messages) == 2)
        await self.until(lambda: "reponse deux" in self.tts.texts)

        self.assertEqual(self.brain.messages, ["un", "deux"], "what was said while thinking was lost")
        self.assertTrue(any(e.startswith("stale_answer_dropped") for e in self.session.events))
        self.assertEqual(self.tts.texts[spoken_before:], ["reponse deux"], "the out-of-date answer was spoken")

        roles = [m["role"] for m in self.session.history]
        self.assertEqual(roles, ["assistant", "user", "assistant", "user", "assistant"])
        self.assertIn("[not heard", self.session.history[2]["content"])

    async def test_the_brain_request_is_never_cancelled_by_new_speech(self):
        # cancelling would resend the same order: the server may already have added the dishes
        gate = asyncio.Event()
        self.make(stt_answers=["deux pizzas", "et un coca"], brain_replies=["ok pizzas", "ok coca"], brain_gate=gate)
        await self.start()
        await self.feed(noise(300, -56) + tone(600, -26) + noise(1000, -56))
        await self.until(lambda: self.brain.messages)
        await self.feed(tone(600, -26) + noise(1000, -56))
        await self.until(lambda: len(self.stt.calls) == 2 and self.stt.finished == 2)
        gate.set()
        await self.until(lambda: len(self.brain.messages) == 2)
        self.assertEqual(self.brain.messages, ["deux pizzas", "et un coca"], "each sentence is sent exactly once")

    async def test_two_sentences_close_together_are_recognised_as_one(self):
        self.make(stt_answers=["x", "je voudrais deux pizzas et un coca"], stt_hang_first=True, brain_replies=["ok"])
        await self.start()
        await self.feed(noise(300, -56) + tone(500, -26) + noise(900, -56))  # first part
        await self.until(lambda: len(self.stt.calls) == 1)  # recognition of it is under way (it never finishes alone)
        await self.feed(tone(500, -26) + noise(1000, -56))  # the caller continues
        await self.until(lambda: self.brain.messages)

        self.assertIn("merged_during_stt", self.session.events)
        self.assertEqual(len(self.stt.calls), 2)
        first_len, second_len = len(self.stt.calls[0][0]), len(self.stt.calls[1][0])
        self.assertGreater(second_len, first_len + 0.4 * 32000, "the second recognition did not include both parts")
        self.assertEqual(self.brain.messages, ["je voudrais deux pizzas et un coca"])


class InterruptionTest(SessionTestCase):
    async def asyncSetUp(self):
        self.reply = "un deux trois quatre cinq six sept huit neuf dix"

    async def test_the_caller_interrupts_and_is_heard(self):
        self.make(stt_answers=["la carte", "stop attendez"], brain_replies=[self.reply, "bien sur"],
                  tts_seconds=5.0, frame_delay_s=0.01)
        await self.start()
        await self.feed(noise(300, -56) + tone(600, -26) + noise(1000, -56))
        await self.until(lambda: self.session.speaking and self.session._frames_sent > 15)

        frames_when_interrupted = len(self.ws.media_frames)
        await self.feed(tone(500, -22, freq=180))  # the caller talks over the assistant
        self.assertEqual(len(self.ws.clears), 1, "the line was not cleared")
        self.assertFalse(self.session.speaking)
        self.assertIn("barge_in", self.session.events)

        await self.feed(noise(1100, -56))
        await self.until(lambda: len(self.brain.messages) == 2)
        self.assertEqual(self.brain.messages[1], "stop attendez")
        self.assertGreater(len(self.stt.calls[1][0]), 0.45 * 32000, "the interruption itself was not captured")
        self.assertLess(len(self.ws.media_frames) - frames_when_interrupted, 60, "the assistant kept talking")

    async def test_the_history_keeps_only_what_the_caller_really_heard(self):
        self.make(stt_answers=["la carte"], brain_replies=[self.reply], tts_seconds=5.0, frame_delay_s=0.01)
        await self.start()
        await self.feed(noise(300, -56) + tone(600, -26) + noise(1000, -56))
        await self.until(lambda: self.session.speaking and self.session._frames_sent > 100)
        await self.feed(tone(400, -22, freq=180))

        said = self.session.history[-1]["content"]
        self.assertIn("[the caller interrupted here]", said)
        spoken_words = said.replace("[the caller interrupted here]", "").split()
        self.assertGreater(len(spoken_words), 0)
        self.assertLess(len(spoken_words), len(self.reply.split()), "the brain would think the whole answer was heard")

    async def test_even_a_one_word_interruption_is_not_dropped(self):
        self.make(stt_answers=["la carte", "non"], brain_replies=[self.reply, "d'accord"], tts_seconds=5.0, frame_delay_s=0.01)
        await self.start()
        await self.feed(noise(300, -56) + tone(600, -26) + noise(1000, -56))
        await self.until(lambda: self.session.speaking and self.session._frames_sent > 10)
        await self.feed(tone(160, -22, freq=180) + noise(1100, -56))  # "non": barely 160 ms
        await self.until(lambda: len(self.stt.calls) == 2)

    async def test_echo_of_the_assistants_own_voice_is_not_an_interruption(self):
        self.make(stt_answers=["la carte"], brain_replies=[self.reply], tts_seconds=5.0, frame_delay_s=0.01)
        await self.start()
        await self.feed(noise(600, -56) + tone(600, -26) + noise(1000, -56))
        await self.until(lambda: self.session.speaking and self.session._frames_sent > 5)

        threshold = self.session.vad.threshold
        echo_db = 20 * math.log10(threshold * 1.4)  # above the speech threshold, below the interruption bar
        await self.feed(tone(600, echo_db, freq=250))

        self.assertNotIn("barge_in", self.session.events, "the assistant interrupted itself")
        self.assertEqual(len(self.stt.calls), 1, "echo was sent to speech recognition")

    async def test_background_noise_does_not_interrupt(self):
        self.make(stt_answers=["la carte"], brain_replies=[self.reply], tts_seconds=5.0, frame_delay_s=0.01)
        await self.start()
        await self.feed(noise(600, -56) + tone(600, -26) + noise(1000, -56))
        await self.until(lambda: self.session.speaking and self.session._frames_sent > 5)
        await self.feed(noise(800, -52, seed=9))
        self.assertNotIn("barge_in", self.session.events)


class LanguageTest(SessionTestCase):
    async def say(self):
        await self.feed(noise(300, -56) + tone(600, -26) + noise(1000, -56))

    async def test_an_english_caller_of_a_french_restaurant_is_answered_in_english(self):
        self.make(detected=[Transcript("I would like two pizzas please", "en", engine="groq")], brain_replies=["Of course."])
        await self.start()
        await self.say()
        await self.until(lambda: self.brain.messages)
        await self.until(lambda: len(self.tts.calls) >= 2)

        self.assertEqual(self.brain.languages, ["en"], "the brain was told the caller speaks French")
        text, language, voice = self.tts.calls[-1]
        self.assertEqual((language, voice), ("en", "voice-en"), "the answer was spoken with the French voice")
        self.assertEqual(self.session.language, "en")

    async def test_the_greeting_stays_in_the_restaurants_language(self):
        self.make(detected=[])
        await self.start()
        self.assertEqual(self.tts.calls[0][1], "fr")

    async def test_the_new_language_is_used_to_listen_to_the_next_sentence(self):
        self.make(detected=[Transcript("I would like two pizzas please", "en"), Transcript("and a cola", "en")],
                  brain_replies=["Sure.", "Done."])
        await self.start()
        await self.say()
        await self.until(lambda: self.brain.messages)
        await self.session._drain(timeout=5)
        await self.say()
        await self.until(lambda: len(self.stt.hints) == 2)
        self.assertEqual(self.stt.hints, ["fr", "en"], "the second sentence was still listened to as French")

    async def test_one_short_word_does_not_flip_the_call_to_another_language(self):
        self.make(detected=[Transcript("okay", "en")], brain_replies=["Tres bien."])
        await self.start()
        await self.say()
        await self.until(lambda: self.brain.messages)
        self.assertEqual(self.brain.languages, ["fr"])

    async def test_a_language_we_do_not_speak_gets_an_apology_not_a_wrong_answer(self):
        self.make(detected=[Transcript("", None, unsupported=True, engine="groq", detected_label="arabic")], brain_replies=["never"])
        await self.start()
        spoken = len(self.tts.texts)
        await self.say()
        await self.until(lambda: len(self.tts.texts) > spoken)

        self.assertEqual(self.brain.messages, [], "gibberish was sent to the brain")
        self.assertIn("Désolé", self.tts.texts[-1])
        self.assertIn("unsupported_language", self.session.events)

    async def test_an_engine_without_detection_still_works(self):
        self.make(stt_answers=["bonjour"], brain_replies=["Bonjour."])
        await self.start()
        await self.say()
        await self.until(lambda: self.brain.messages)
        self.assertEqual(self.brain.languages, ["fr"])


class FillerTest(SessionTestCase):
    async def say(self):
        await self.feed(noise(300, -56) + tone(600, -26) + noise(1000, -56))

    async def test_a_slow_brain_gets_a_spoken_one_moment_and_the_answer_still_comes(self):
        gate = asyncio.Event()
        self.make(stt_answers=["la carte"], brain_replies=["Voici la carte."], brain_gate=gate, filler_after_s=0.05)
        await self.start()
        await self.say()
        await self.until(lambda: "filler" in self.session.events)
        self.assertEqual(self.tts.texts.count(FILLERS["fr"]), 1, "the caller must hear exactly one 'one moment'")

        gate.set()  # the brain finally answers
        await self.until(lambda: "Voici la carte." in self.tts.texts)
        self.assertEqual(self.tts.texts.count(FILLERS["fr"]), 1, "said again")
        self.assertNotIn(FILLERS["fr"], [m["content"] for m in self.session.history], "a filler is not part of the conversation")

    async def test_a_quick_brain_gets_no_filler(self):
        self.make(stt_answers=["la carte"], brain_replies=["Voici la carte."], filler_after_s=1.0)
        await self.start()
        await self.say()
        await self.until(lambda: "Voici la carte." in self.tts.texts)
        self.assertNotIn("filler", self.session.events)
        self.assertNotIn(FILLERS["fr"], self.tts.texts)

    async def test_talking_over_the_filler_does_not_cancel_the_pending_answer_logic(self):
        gate = asyncio.Event()
        self.make(stt_answers=["la carte", "et les desserts"], brain_replies=["Voici la carte.", "Voici les desserts."],
                  brain_gate=gate, filler_after_s=0.05, tts_seconds=3.0, frame_delay_s=0.01)
        await self.start()
        await self.say()
        await self.until(lambda: "filler" in self.session.events)
        await self.until(lambda: self.session._filler_active)

        await self.feed(tone(500, -22, freq=180))  # the caller speaks while the filler plays
        self.assertNotIn("barge_in", self.session.events, "the filler was treated as an answer to interrupt")
        self.assertEqual(self.ws.clears, [])

        await self.feed(noise(1100, -56))
        await self.until(lambda: len(self.stt.calls) == 2)  # what they said was still heard
        gate.set()
        await self.until(lambda: len(self.brain.messages) == 2)
        self.assertEqual(self.brain.messages, ["la carte", "et les desserts"])


class EchoTest(SessionTestCase):
    async def say(self):
        await self.feed(noise(300, -56) + tone(600, -26) + noise(1000, -56))

    async def test_the_assistant_does_not_answer_its_own_voice(self):
        # the incident: it said "Que puis-je faire pour vous ?", the mic heard "que puis-je" and the brain answered it
        self.make(stt_answers=["bonjour", "que puis-je"], brain_replies=["Que puis-je faire pour vous ?", "never asked"])
        await self.start()
        await self.say()
        await self.until(lambda: "Que puis-je faire pour vous ?" in self.tts.texts)
        await self.session._drain(timeout=5)
        await self.say()
        await self.until(lambda: len(self.stt.calls) == 2)
        await asyncio.sleep(0.1)

        self.assertEqual(self.brain.messages, ["bonjour"], "the assistant answered itself")
        self.assertTrue(any(e.startswith("echo_dropped") for e in self.session.events))

    async def test_a_real_answer_right_after_the_assistant_is_not_dropped(self):
        self.make(stt_answers=["bonjour", "je veux voir le menu"], brain_replies=["Que puis-je faire pour vous ?", "Voici le menu."])
        await self.start()
        await self.say()
        await self.until(lambda: "Que puis-je faire pour vous ?" in self.tts.texts)
        await self.session._drain(timeout=5)
        await self.say()
        await self.until(lambda: len(self.brain.messages) == 2)
        self.assertEqual(self.brain.messages[1], "je veux voir le menu")

    async def test_repeating_its_words_long_after_it_stopped_is_a_real_caller(self):
        self.make(stt_answers=["bonjour", "que puis-je"], brain_replies=["Que puis-je faire pour vous ?", "Voici."], echo_tail_s=0.05)
        await self.start()
        await self.say()
        await self.until(lambda: "Que puis-je faire pour vous ?" in self.tts.texts)
        await self.session._drain(timeout=5)
        await asyncio.sleep(0.5)  # much later than the end of its speech plus the tail
        await self.say()
        await self.until(lambda: len(self.brain.messages) == 2)
        self.assertEqual(self.brain.messages[1], "que puis-je")


class CallStartTest(SessionTestCase):
    async def test_a_call_without_identity_is_refused_with_an_apology(self):
        self.make()
        refused = {"event": "start", "streamSid": "MZ", "start": {"customParameters": {}}}
        self.assertFalse(await self.session.handle_event(refused))
        self.assertGreater(len(self.ws.media_frames), 0, "the caller heard nothing")
        self.assertIn("indisponible", self.tts.texts[0])

    async def test_the_greeting_names_the_restaurant(self):
        self.make()
        await self.start()
        self.assertIn("Chez Nour", self.tts.texts[0])
        self.assertEqual(self.session.history[0]["role"], "assistant")

    async def test_media_before_start_is_ignored(self):
        self.make()
        await self.feed(tone(300, -20))
        self.assertEqual(self.stt.calls, [])

    async def test_stop_ends_the_call(self):
        self.make()
        await self.start()
        self.assertFalse(await self.session.handle_event({"event": "stop"}))


if __name__ == "__main__":
    unittest.main()
