import math
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from services.audio_levels import normalize_for_stt, normalize_playback, peak_dbfs, rms_dbfs  # noqa: E402
from services.vad_service import EnergyVAD, SileroVAD  # noqa: E402

FRAME = 320  # 20 ms of 16 kHz, 16-bit samples


def tone(ms, rms_db, freq=220, rate=16000):
    """A sine whose AVERAGE level is rms_db dBFS."""
    n = int(rate * ms / 1000)
    peak = 32768 * (10 ** (rms_db / 20)) * math.sqrt(2)
    return b"".join(int(peak * math.sin(2 * math.pi * freq * i / rate)).to_bytes(2, "little", signed=True) for i in range(n))


def noise(ms, rms_db, seed=1, rate=16000):
    rnd = random.Random(seed)
    amp = 32768 * (10 ** (rms_db / 20)) * math.sqrt(3)  # uniform noise: rms = amp / sqrt(3)
    return b"".join(int(rnd.uniform(-amp, amp)).to_bytes(2, "little", signed=True) for _ in range(int(rate * ms / 1000)))


def frames(pcm):
    step = FRAME * 2
    return [pcm[i:i + step] for i in range(0, len(pcm) - step + 1, step)]


def run(vad, pcm):
    return [vad.process_frame(f) for f in frames(pcm)]


class LevelsTest(unittest.TestCase):
    def test_a_quiet_voice_is_brought_to_the_phone_level(self):
        quiet = tone(1000, -22)
        out = normalize_playback(quiet)
        self.assertAlmostEqual(rms_dbfs(out), -16.0, delta=0.7)
        self.assertLessEqual(peak_dbfs(out), -1.4)

    def test_the_gain_never_pushes_a_peak_past_the_ceiling(self):
        # a voice with a very high crest factor: loud clicks over a quiet body
        spiky = tone(1000, -30) + tone(20, -9)
        out = normalize_playback(spiky)
        self.assertLessEqual(peak_dbfs(out), -1.4)

    def test_a_voice_that_is_too_hot_is_lowered(self):
        out = normalize_playback(tone(1000, -8))
        self.assertLess(rms_dbfs(out), -10)

    def test_silence_and_tiny_inputs_are_untouched(self):
        self.assertEqual(normalize_playback(b"\x00\x00" * 800), b"\x00\x00" * 800)
        self.assertEqual(normalize_playback(b""), b"")
        self.assertEqual(normalize_playback(b"\x01"), b"\x01")

    def test_a_soft_caller_is_lifted_for_speech_recognition(self):
        out = normalize_for_stt(tone(1000, -42))
        self.assertAlmostEqual(rms_dbfs(out), -22.0, delta=1.0)

    def test_line_noise_is_not_amplified(self):
        hiss = noise(1000, -65)
        self.assertEqual(normalize_for_stt(hiss), hiss)

    def test_a_loud_caller_is_left_alone(self):
        loud = tone(1000, -15)
        self.assertEqual(normalize_for_stt(loud), loud)


class AdaptiveVadTest(unittest.TestCase):
    def test_the_old_class_name_still_imports(self):
        self.assertIs(SileroVAD, EnergyVAD)

    def test_a_soft_voice_that_the_old_fixed_threshold_missed_is_detected(self):
        # old rule: speech only above 0.040 (-28 dBFS). A soft caller sits around -38 dBFS.
        vad = EnergyVAD()
        run(vad, noise(600, -56))  # the line is quiet: the detector learns it
        events = run(vad, tone(500, -38) + noise(1000, -56))
        self.assertTrue(any(e["speech_started"] for e in events), "soft speech was not detected")
        self.assertTrue(any(e["speech_ended"] for e in events))
        self.assertLess(0.0126, 0.040)  # i.e. the old detector could not have seen it

    def test_background_noise_alone_is_never_speech(self):
        vad = EnergyVAD()
        events = run(vad, noise(3000, -50))
        self.assertFalse(any(e["speech_started"] for e in events))

    def test_a_noisy_line_raises_the_bar(self):
        vad = EnergyVAD()
        run(vad, noise(1500, -38))  # a noisy street
        self.assertGreater(vad.threshold, 0.0099)
        events = run(vad, noise(1000, -38))
        self.assertFalse(any(e["speech_started"] for e in events))

    def test_speech_dips_do_not_end_the_sentence(self):
        vad = EnergyVAD()
        run(vad, noise(600, -56))
        # words with soft consonants: level drops to about 70% of the threshold for 100 ms
        thr_db = 20 * math.log10(vad.threshold)
        speech = tone(300, -30) + tone(100, thr_db - 3) + tone(300, -30)
        events = run(vad, speech)
        self.assertFalse(any(e["speech_ended"] for e in events), "a short dip ended the sentence")

    def test_constant_loud_noise_does_not_leave_the_line_stuck_on_speech(self):
        vad = EnergyVAD()
        run(vad, noise(600, -56))
        events = run(vad, tone(9000, -33))  # a fan switches on and stays on
        self.assertFalse(events[-1]["is_user_speaking"])

    def test_the_end_of_a_sentence_needs_the_hangover(self):
        vad = EnergyVAD(speech_hangover_ms=800)
        run(vad, noise(600, -56))
        events = run(vad, tone(500, -26) + noise(700, -56))
        self.assertFalse(any(e["speech_ended"] for e in events))
        events = run(vad, noise(200, -56))
        self.assertTrue(any(e["speech_ended"] for e in events))


if __name__ == "__main__":
    unittest.main()
