import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from services.echo_filter import EchoGuard, is_piece_of, tokens  # noqa: E402

REPLY = "Veuillez m'excuser. Que puis-je faire pour vous ? Je peux vous aider à passer une commande, réserver une table ou découvrir notre carte."


class PieceOfTest(unittest.TestCase):
    def test_words_are_compared_without_accents_or_punctuation(self):
        self.assertEqual(tokens("Que puis-je faire pour vous ?"), ["que", "puis", "je", "faire", "pour", "vous"])
        self.assertEqual(tokens("découvrir notre carte"), ["decouvrir", "notre", "carte"])

    def test_the_real_incident_is_an_echo(self):
        self.assertTrue(is_piece_of("que puis-je", REPLY))

    def test_a_fragment_with_a_misheard_word_is_still_an_echo(self):
        self.assertTrue(is_piece_of("réserver une table ou découvrir notre carte", REPLY))
        self.assertTrue(is_piece_of("je peux vous aider a passer une commande", REPLY))
        self.assertTrue(is_piece_of("reserver une tableau ou decouvrir notre carte", REPLY))

    def test_what_a_caller_really_says_is_not_an_echo(self):
        for said in ("donne-moi le menu", "je veux trois tiramisu", "une table pour quatre personnes", "oui", "les salades"):
            self.assertFalse(is_piece_of(said, REPLY), said)

    def test_a_single_word_is_never_judged_an_echo(self):
        self.assertFalse(is_piece_of("commande", REPLY))
        self.assertFalse(is_piece_of("carte", REPLY))

    def test_empty_inputs(self):
        self.assertFalse(is_piece_of("", REPLY))
        self.assertFalse(is_piece_of("que puis-je", ""))


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


class GuardTest(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.guard = EchoGuard(tail_s=1.5, clock=self.clock)

    def test_the_assistants_own_words_heard_while_it_speaks_are_dropped(self):
        self.guard.assistant_said(REPLY, duration_s=8.0)
        self.clock.now += 3.0
        self.assertTrue(self.guard.is_echo("que puis-je"))

    def test_the_tail_just_after_it_stops_is_still_echo(self):
        self.guard.assistant_said(REPLY, duration_s=8.0)
        self.clock.now += 8.0 + 1.0
        self.assertTrue(self.guard.is_echo("peux vous aider à passer une commande"))

    def test_long_after_it_stopped_a_caller_may_repeat_its_words(self):
        self.guard.assistant_said(REPLY, duration_s=8.0)
        self.clock.now += 8.0 + 5.0
        self.assertFalse(self.guard.is_echo("réserver une table"), "a caller answering must be heard")

    def test_other_words_are_never_dropped_even_while_it_speaks(self):
        self.guard.assistant_said(REPLY, duration_s=8.0)
        self.clock.now += 2.0
        self.assertFalse(self.guard.is_echo("donne-moi le menu"))

    def test_the_time_the_caller_started_speaking_decides(self):
        self.guard.assistant_said(REPLY, duration_s=4.0)  # speaks from 100 to 104
        self.clock.now = 120.0  # recognition finished much later...
        self.assertTrue(self.guard.is_echo("que puis-je", heard_at=102.0))  # ...but the audio began during speech
        self.assertFalse(self.guard.is_echo("que puis-je", heard_at=118.0))

    def test_nothing_said_means_nothing_is_echo(self):
        self.assertFalse(self.guard.is_echo("que puis-je"))

    def test_only_the_last_replies_are_remembered(self):
        replies = ["bonjour bienvenue chez nous", "nos pizzas sont cuites au feu de bois", "le tiramisu est fait maison",
                   "la livraison coute trois euros", "nous fermons a vingt deux heures"]
        for text in replies:
            self.guard.assistant_said(text, 1.0)
        self.clock.now += 0.5
        self.assertTrue(self.guard.is_echo("nous fermons a vingt deux heures"))
        self.assertFalse(self.guard.is_echo("pizzas sont cuites au feu de bois"), "the oldest reply is forgotten")


if __name__ == "__main__":
    unittest.main()
