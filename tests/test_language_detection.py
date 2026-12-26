"""The caller's language is detected on every sentence instead of being forced to the restaurant's."""
import asyncio
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from services.language_detection import (  # noqa: E402
    FORCED_MIN_LOGPROB, SUPPORTED, UNSUPPORTED_MESSAGES, choose_language, is_really_unsupported, to_code,
    unsupported_message,
)


class LanguageRulesTest(unittest.TestCase):
    def test_whisper_names_and_codes_are_normalised(self):
        self.assertEqual(to_code("French"), "fr")
        self.assertEqual(to_code("english"), "en")
        self.assertEqual(to_code("Spanish"), "es")
        self.assertEqual(to_code("German"), "de")
        self.assertEqual(to_code("be"), "fr")  # Belgian French
        self.assertEqual(to_code("arabic"), "arabic")
        self.assertIsNone(to_code(None))
        self.assertIsNone(to_code(""))

    def test_a_real_sentence_switches_the_language(self):
        self.assertEqual(choose_language("en", "I would like two pizzas", "fr"), "en")
        self.assertEqual(choose_language("de", "Ich möchte einen Tisch", "fr"), "de")

    def test_one_or_two_words_never_switch_the_language(self):
        self.assertEqual(choose_language("en", "okay", "fr"), "fr")
        # a dish name read from the menu is not a language switch
        self.assertEqual(choose_language("en", "Spicy Chicken Burger 2", "fr"), "fr")
        self.assertEqual(choose_language("en", "Brioche Bun please", "fr"), "fr")
        self.assertEqual(choose_language("es", "si gracias", "fr"), "fr")

    def test_an_unknown_or_missing_detection_keeps_the_current_language(self):
        self.assertEqual(choose_language(None, "whatever you say here", "es"), "es")
        self.assertEqual(choose_language("arabic", "a b c d e f", "fr"), "fr")

    def test_the_same_language_stays(self):
        self.assertEqual(choose_language("fr", "je voudrais une table", "fr"), "fr")

    def test_unsupported_only_when_our_language_reads_as_nonsense(self):
        self.assertTrue(is_really_unsupported("arabic", FORCED_MIN_LOGPROB - 0.3))
        self.assertFalse(is_really_unsupported("dutch", -0.4), "a clear forced reading means it was our language")
        self.assertFalse(is_really_unsupported("fr", -3.0), "a supported language is never unsupported")
        self.assertFalse(is_really_unsupported(None, -3.0))
        self.assertTrue(is_really_unsupported("arabic", None), "no score available: trust the detection")

    def test_every_supported_language_has_an_apology(self):
        for lang in SUPPORTED:
            self.assertIn(lang, UNSUPPORTED_MESSAGES)
            self.assertGreater(len(unsupported_message(lang)), 30)
        self.assertEqual(unsupported_message("xx"), UNSUPPORTED_MESSAGES["fr"])


class SttDetectionTest(unittest.IsolatedAsyncioTestCase):
    """UnifiedSTTManager.transcribe_detect with fake engines (no model, no network)."""

    def manager(self, groq=None, local=None):
        from services.stt_service import UnifiedSTTManager

        class Engine:
            def __init__(self, answers):
                self.client = object() if answers is not None else None
                self.answers = list(answers or [])
                self.calls = []

            async def transcribe_verbose(self, audio, language=None):
                self.calls.append(language)
                return self.answers.pop(0) if self.answers else None

        class Local:
            def __init__(self, answers):
                self.answers = list(answers or [])
                self.calls = []

            def transcribe_verbose(self, audio, language=None):
                self.calls.append(language)
                return self.answers.pop(0) if self.answers else None

        m = UnifiedSTTManager.__new__(UnifiedSTTManager)
        m.groq_fallback = Engine(groq)
        m.local_whisper = Local(local)
        return m

    async def test_a_supported_language_is_returned_with_its_text(self):
        m = self.manager(groq=[{"text": "Hello, two pizzas please", "language": "english", "avg_logprob": -0.2}])
        r = await m.transcribe_detect(b"\x00" * 4000, hint="fr")
        self.assertEqual((r.text, r.language, r.unsupported, r.engine), ("Hello, two pizzas please", "en", False, "groq"))
        self.assertEqual(m.groq_fallback.calls, [None], "one call, language auto-detected")

    async def test_arabic_that_reads_as_nonsense_in_french_is_unsupported(self):
        m = self.manager(groq=[
            {"text": "marhaba", "language": "arabic", "avg_logprob": -0.5},
            {"text": "mar aba bi gar", "language": "fr", "avg_logprob": -1.6},
        ])
        r = await m.transcribe_detect(b"\x00" * 4000, hint="fr")
        self.assertTrue(r.unsupported)
        self.assertEqual(r.text, "")
        self.assertEqual(r.detected_label, "arabic")
        self.assertEqual(m.groq_fallback.calls, [None, "fr"], "detected first, then re-read in the hint language")

    async def test_a_sentence_mislabelled_as_another_language_is_kept_in_ours(self):
        m = self.manager(groq=[
            {"text": "ik wil een tafel", "language": "dutch", "avg_logprob": -0.6},
            {"text": "Je voudrais une table", "language": "fr", "avg_logprob": -0.2},
        ])
        r = await m.transcribe_detect(b"\x00" * 4000, hint="fr")
        self.assertFalse(r.unsupported)
        self.assertEqual((r.text, r.language), ("Je voudrais une table", "fr"))

    async def test_silence_returns_empty_text(self):
        m = self.manager(groq=[{"text": "", "language": "french", "avg_logprob": None}])
        r = await m.transcribe_detect(b"\x00" * 4000)
        self.assertEqual(r.text, "")
        self.assertFalse(r.unsupported)

    async def test_when_groq_fails_the_local_model_takes_over(self):
        m = self.manager(groq=[], local=[{"text": "Hallo, einen Tisch bitte", "language": "de", "avg_logprob": -0.3}])
        r = await m.transcribe_detect(b"\x00" * 4000)
        self.assertEqual((r.language, r.engine), ("de", "local"))

    async def test_without_a_groq_key_only_the_local_model_is_used(self):
        m = self.manager(groq=None, local=[{"text": "Buenas noches, una mesa", "language": "es", "avg_logprob": -0.3}])
        r = await m.transcribe_detect(b"\x00" * 4000)
        self.assertEqual((r.language, r.engine), ("es", "local"))

    async def test_every_engine_failing_gives_an_empty_result_not_an_exception(self):
        m = self.manager(groq=[], local=[])
        r = await m.transcribe_detect(b"\x00" * 4000)
        self.assertEqual(r.text, "")
        self.assertIsNone(r.language)

    async def test_an_unknown_hint_falls_back_to_french(self):
        m = self.manager(groq=[
            {"text": "marhaba biki", "language": "arabic", "avg_logprob": -0.5},
            {"text": "bonjour a vous", "language": "fr", "avg_logprob": -0.1},
        ])
        await m.transcribe_detect(b"\x00" * 4000, hint="zz")
        self.assertEqual(m.groq_fallback.calls, [None, "fr"])


if __name__ == "__main__":
    unittest.main()
