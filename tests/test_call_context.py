import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from services.call_context import CallContext, CallIdentityError  # noqa: E402


def start(**params):
    return {"streamSid": "MZ1", "customParameters": params}


GOOD = dict(session_id="0a1b-uuid", call_token="123.sig", restaurant_slug="chez-nour",
            restaurant_name="Chez Nour", language="fr", caller_phone="+32470000001")


class CallContextTest(unittest.TestCase):
    def test_reads_everything_from_the_stream(self):
        ctx = CallContext.from_start_event(start(**GOOD))
        self.assertEqual(ctx.voice_session_id, "0a1b-uuid")
        self.assertEqual(ctx.call_token, "123.sig")
        self.assertEqual(ctx.restaurant_slug, "chez-nour")
        self.assertEqual(ctx.restaurant_name, "Chez Nour")
        self.assertEqual(ctx.language, "fr")
        self.assertEqual(ctx.caller_phone, "+32470000001")

    def test_each_call_gets_its_own_conversation(self):
        a = CallContext.from_start_event(start(**GOOD))
        b = CallContext.from_start_event(start(**{**GOOD, "session_id": "other"}))
        self.assertNotEqual(a.conversation_id, b.conversation_id)
        self.assertTrue(a.conversation_id.startswith("call_"))

    def test_a_call_is_refused_rather_than_defaulted_to_another_restaurant(self):
        for missing in ("session_id", "call_token", "restaurant_slug"):
            params = {k: v for k, v in GOOD.items() if k != missing}
            with self.assertRaises(CallIdentityError, msg=missing):
                CallContext.from_start_event(start(**params))

    def test_no_parameters_at_all_is_refused(self):
        with self.assertRaises(CallIdentityError):
            CallContext.from_start_event({"streamSid": "MZ1"})

    def test_greeting_names_the_restaurant_in_its_language(self):
        self.assertIn("Chez Nour", CallContext.from_start_event(start(**GOOD)).greeting())
        de = CallContext.from_start_event(start(**{**GOOD, "language": "de"})).greeting()
        self.assertIn("willkommen", de.lower())
        self.assertIn("Chez Nour", de)

    def test_an_unknown_language_falls_back_to_french(self):
        ctx = CallContext.from_start_event(start(**{**GOOD, "language": "xx"}))
        self.assertEqual(ctx.language, "fr")

    def test_snake_case_parameters_are_accepted_too(self):
        ctx = CallContext.from_start_event({"custom_parameters": GOOD})
        self.assertEqual(ctx.restaurant_slug, "chez-nour")


if __name__ == "__main__":
    unittest.main()
