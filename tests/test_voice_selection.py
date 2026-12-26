import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from main import detect_spoken_language, get_voice_for_language  # noqa: E402
from services.djery_brain_pipeline import DjeryBrainPipeline  # noqa: E402
from services.tts_service import normalize_text_for_tts, resolve_voice_alias  # noqa: E402


class VoiceSelectionTest(unittest.TestCase):
    def test_french_configured_voice_switches_to_native_speaker_for_other_languages(self):
        cfg = "fr-FR-VivienneMultilingualNeural"
        self.assertEqual(get_voice_for_language("fr", cfg), cfg)
        self.assertEqual(get_voice_for_language("en", cfg), "en-US-AvaMultilingualNeural")
        self.assertEqual(get_voice_for_language("es", cfg), "es-ES-XimenaNeural")
        self.assertEqual(get_voice_for_language("de", cfg), "de-DE-SeraphinaMultilingualNeural")

    def test_male_configured_voice_preserves_gender_across_languages(self):
        self.assertEqual(get_voice_for_language("en", "fr-FR-HenriNeural"), "en-US-BrianMultilingualNeural")
        self.assertEqual(get_voice_for_language("es", "fr-FR-HenriNeural"), "es-ES-AlvaroNeural")
        self.assertEqual(get_voice_for_language("de", "fr-FR-HenriNeural"), "de-DE-FlorianMultilingualNeural")
        self.assertEqual(get_voice_for_language("fr", "en-US-BrianMultilingualNeural"), "fr-FR-RemyMultilingualNeural")
        self.assertEqual(get_voice_for_language("be", "en-US-BrianMultilingualNeural"), "fr-BE-GerardNeural")

    def test_retired_andrew_voices_alias_to_brian(self):
        self.assertEqual(resolve_voice_alias("en-US-AndrewNeural"), "en-US-BrianMultilingualNeural")
        self.assertEqual(resolve_voice_alias("en-US-AndrewMultilingualNeural"), "en-US-BrianMultilingualNeural")
        self.assertEqual(get_voice_for_language("en", "en-US-AndrewNeural"), "en-US-BrianMultilingualNeural")
        self.assertEqual(get_voice_for_language("fr", "en-US-AndrewMultilingualNeural"), "fr-FR-RemyMultilingualNeural")

    def test_belgian_french_picks_native_be_speaker_when_config_is_not_french(self):
        self.assertEqual(get_voice_for_language("be", "auto"), "fr-BE-CharlineNeural")
        self.assertEqual(get_voice_for_language("be", "en-US-AvaMultilingualNeural"), "fr-BE-CharlineNeural")
        self.assertEqual(get_voice_for_language("be", "fr-FR-DeniseNeural"), "fr-FR-DeniseNeural")

    def test_explicit_voice_language_map_wins(self):
        v_map = {"en": "en-GB-SoniaNeural", "es": "es-ES-AlvaroNeural"}
        self.assertEqual(get_voice_for_language("en", "fr-FR-DeniseNeural", v_map), "en-GB-SoniaNeural")
        self.assertEqual(get_voice_for_language("es", "fr-FR-DeniseNeural", v_map), "es-ES-AlvaroNeural")
        self.assertEqual(get_voice_for_language("de", "fr-FR-DeniseNeural", v_map), "de-DE-SeraphinaMultilingualNeural")


class TestTtsNormalization(unittest.TestCase):
    def test_french_times_currencies_and_markdown(self):
        self.assertEqual(
            normalize_text_for_tts("Ouvert de **10:00** à 00:00, pause à 12:00 et **19:30**.", "fr"),
            "Ouvert de 10 heures à minuit, pause à midi et 19 heures 30.",
        )
        self.assertEqual(
            normalize_text_for_tts("Pizza à 12.50 €, eau à 1.00 € et burger à 10,00€.", "fr"),
            "Pizza à 12 euros 50, eau à 1 euro et burger à 10 euros.",
        )
        self.assertEqual(
            normalize_text_for_tts("Ouvert à 01h00 et 00h30.", "fr"),
            "Ouvert à 1 heure et minuit 30.",
        )

    def test_english_times_currencies_and_markdown(self):
        self.assertEqual(
            normalize_text_for_tts("Friday we are open from 10:00 to 00:00, kitchen closes at 20:00 and pickup at 19:30.", "en"),
            "Friday we are open from 10 AM to midnight, kitchen closes at 8 PM and pickup at 7:30 PM.",
        )
        self.assertEqual(
            normalize_text_for_tts("Lunch starts at 12:00 and lasts until 10:00 AM.", "en"),
            "Lunch starts at noon and lasts until 10 AM.",
        )
        self.assertEqual(
            normalize_text_for_tts("Pizza is **75 €**, dessert is 12.50 €, coffee is €1.00.", "en"),
            "Pizza is 75 euros, dessert is 12 euros 50, coffee is 1 euro.",
        )

    def test_spanish_times_and_currencies(self):
        self.assertEqual(
            normalize_text_for_tts("Abrimos de 10:00 a 00:00. Pizza 12,50 € y pan 1.00 €.", "es"),
            "Abrimos de 10 en punto a medianoche. Pizza 12 euros con 50 y pan 1 euro.",
        )

    def test_german_times_and_currencies(self):
        self.assertEqual(
            normalize_text_for_tts("Geöffnet von 10:00 bis 00:00, Küche bis 19:30. Pizza 12,50 €.", "de"),
            "Geöffnet von 10 Uhr bis Mitternacht, Küche bis 19 Uhr 30. Pizza 12 Euro 50.",
        )
        self.assertEqual(
            normalize_text_for_tts("Freitag haben wir von 10:00 bis 00:00 geoeffnet.", "de"),
            "Freitag haben wir von 10 Uhr bis Mitternacht geöffnet.",
        )

    def test_standalone_zero_zero_decimals_are_stripped(self):
        self.assertEqual(normalize_text_for_tts("Total 10.00, remise 10.00%, taxe 0.00.", "fr"), "Total 10, remise 10%, taxe 0.")
        self.assertEqual(normalize_text_for_tts("Total is 10,00 and 10.00 euros.", "en"), "Total is 10 and 10 euros.")

    def test_detect_spoken_language_hours_questions(self):
        self.assertEqual(detect_spoken_language("Hola, ¿cuál es el horario del viernes?"), "es")
        self.assertEqual(detect_spoken_language("Hallo, wann haben Sie am Freitag geöffnet?"), "de")
        self.assertEqual(detect_spoken_language("Freitag haben wir von 10:00 bis 00:00 geoeffnet."), "de")

    def test_end_to_end_clean_and_normalize_preserves_time_colons(self):
        cases = [
            ("en", "Friday we are open from 10:00 to 00:00.", "Friday we are open from 10 AM to midnight."),
            ("fr", "Ouvert de 10:00 à 00:00. Voici nos Pizza : Margherita 10.00 €.", "Ouvert de 10 heures à minuit. Voici nos Pizza: Margherita 10 euros."),
            ("es", "Viernes estamos abiertos de 10:00 a 00:00.", "Viernes estamos abiertos de 10 en punto a medianoche."),
            ("de", "Freitag haben wir von 10:00 bis 00:00 geoeffnet.", "Freitag haben wir von 10 Uhr bis Mitternacht geöffnet."),
            ("en", "Kitchen closes at 10:00:00 and pickup at 19:30.", "Kitchen closes at 10 AM and pickup at 7:30 PM."),
        ]
        for lang, raw, expected in cases:
            cleaned = DjeryBrainPipeline.clean_text_for_speech(raw, lang)
            normalized = normalize_text_for_tts(cleaned, lang)
            self.assertEqual(normalized, expected, f"[{lang}] cleaned={cleaned!r}")


if __name__ == "__main__":
    unittest.main()
