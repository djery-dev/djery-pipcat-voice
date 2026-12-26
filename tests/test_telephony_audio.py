"""The phone line speaks 8 kHz G.711 mu-law, 20 ms frames. These tests use real audio made by ffmpeg
(a tone, as MP3 and as WAV) so they prove the conversion, not just that a function returns bytes."""
import audioop
import base64
import json
import os
import shutil
import subprocess
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from services.telnyx_bridge import TelnyxFrameSerializer  # noqa: E402

HAS_FFMPEG = shutil.which("ffmpeg") is not None


def make_tone(codec_args, seconds=1.5, freq=440):
    """A sine tone encoded by ffmpeg ('-f mp3 ...' or '-f wav ...')."""
    return subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", f"sine=frequency={freq}:duration={seconds}",
         "-ar", "24000", "-ac", "1", *codec_args, "pipe:1"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True,
    ).stdout


@unittest.skipUnless(HAS_FFMPEG, "ffmpeg is required (it is installed in the worker's Docker image)")
class MuLawConversionTest(unittest.TestCase):
    def setUp(self):
        self.ser = TelnyxFrameSerializer()

    def assertSpeechLike(self, mulaw, seconds):
        # 8 kHz, one byte per sample
        self.assertAlmostEqual(len(mulaw) / 8000, seconds, delta=0.15)
        rms = audioop.rms(audioop.ulaw2lin(mulaw, 2), 2)
        self.assertGreater(rms, 300, "silent output")
        self.assertLess(rms, 20000, "clipped or noise-like output")

    def test_an_mp3_from_the_tts_becomes_phone_audio_of_the_same_length(self):
        mp3 = make_tone(["-c:a", "libmp3lame", "-f", "mp3"])
        self.assertTrue(mp3.startswith((b"ID3", b"\xff\xfb", b"\xff\xf3", b"\xff\xf2")))
        self.assertSpeechLike(self.ser.audio_to_mulaw(mp3), 1.5)

    def test_a_wav_becomes_phone_audio_of_the_same_length(self):
        wav = make_tone(["-f", "wav"])
        self.assertTrue(wav.startswith(b"RIFF"))
        self.assertSpeechLike(self.ser.audio_to_mulaw(wav), 1.5)

    def test_raw_16k_pcm_is_resampled_to_8k(self):
        pcm_16k = subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
             "-ar", "16000", "-ac", "1", "-f", "s16le", "pipe:1"], stdout=subprocess.PIPE, check=True).stdout
        self.assertSpeechLike(self.ser.audio_to_mulaw(pcm_16k, 16000), 1.0)

    def test_the_assistant_voice_leaves_at_phone_level_not_quiet(self):
        # a TTS voice around -22 dBFS used to reach the phone about 6 dB too quiet
        quiet_mp3 = make_tone(["-c:a", "libmp3lame", "-f", "mp3"], seconds=2.0)  # ffmpeg's default tone is about -21 dBFS
        mulaw = self.ser.audio_to_mulaw(quiet_mp3)
        level = 20 * __import__("math").log10(audioop.rms(audioop.ulaw2lin(mulaw, 2), 2) / 32768)
        self.assertGreater(level, -17.5)
        self.assertLess(level, -14.0)
        peak = 20 * __import__("math").log10(audioop.max(audioop.ulaw2lin(mulaw, 2), 2) / 32768)
        self.assertLess(peak, -0.5, "the voice clips on the line")

    def test_the_boost_is_capped_so_a_very_quiet_source_is_not_turned_into_hiss(self):
        very_quiet = make_tone(["-af", "volume=-24dB", "-c:a", "libmp3lame", "-f", "mp3"], seconds=1.0)
        mulaw = self.ser.audio_to_mulaw(very_quiet)
        level = 20 * __import__("math").log10(audioop.rms(audioop.ulaw2lin(mulaw, 2), 2) / 32768)
        self.assertLess(level, -25, "gain above +12 dB was applied")

    def test_a_hot_voice_is_not_made_louder(self):
        hot_mp3 = make_tone(["-af", "volume=9dB", "-c:a", "libmp3lame", "-f", "mp3"], seconds=1.0)
        mulaw = self.ser.audio_to_mulaw(hot_mp3)
        peak = 20 * __import__("math").log10(audioop.max(audioop.ulaw2lin(mulaw, 2), 2) / 32768)
        self.assertLess(peak, -0.5)

    def test_the_old_bug_would_have_produced_noise(self):
        # MP3 bytes read as 16 kHz PCM, which is what used to be sent to callers.
        mp3 = make_tone(["-c:a", "libmp3lame", "-f", "mp3"])
        wrong, _ = audioop.ratecv(mp3[: len(mp3) // 2 * 2], 2, 1, 16000, 8000, None)
        good = audioop.ulaw2lin(self.ser.audio_to_mulaw(mp3), 2)
        self.assertGreater(audioop.rms(wrong, 2), 3 * audioop.rms(good, 2))

    def test_corrupt_compressed_audio_gives_silence_never_noise(self):
        self.assertEqual(self.ser.audio_to_mulaw(b"ID3" + os.urandom(2000)), b"")
        self.assertEqual(self.ser.audio_to_mulaw(b"RIFF" + os.urandom(500)), b"")

    def test_empty_audio_is_empty(self):
        self.assertEqual(self.ser.audio_to_mulaw(b""), b"")


class FramingTest(unittest.TestCase):
    def setUp(self):
        self.ser = TelnyxFrameSerializer()

    def test_twilio_frames_are_20ms_of_8k_mulaw(self):
        mulaw = bytes(range(256)) * 10  # 2560 bytes = 320 ms
        frames = self.ser.chunk_mulaw_frames(mulaw, chunk_size=160)
        self.assertEqual(len(frames), 16)
        self.assertTrue(all(len(base64.b64decode(f)) == 160 for f in frames))
        self.assertEqual(b"".join(base64.b64decode(f) for f in frames), mulaw)

    def test_the_last_frame_may_be_shorter_and_nothing_is_lost(self):
        frames = self.ser.chunk_mulaw_frames(b"\x7f" * 400, chunk_size=160)
        self.assertEqual([len(base64.b64decode(f)) for f in frames], [160, 160, 80])

    def test_no_audio_means_no_frames(self):
        self.assertEqual(self.ser.chunk_mulaw_frames(b"", 160), [])

    def test_inbound_phone_audio_is_decoded_to_16k_pcm(self):
        # 100 ms of 8 kHz mu-law silence from the caller -> 16 kHz 16-bit PCM = 3200 bytes
        payload = base64.b64encode(b"\xff" * 800).decode()
        pcm = self.ser.decode_inbound_media(payload)
        self.assertAlmostEqual(len(pcm), 3200, delta=8)

    def test_the_media_message_carries_the_stream_id(self):
        self.ser.stream_id = "MZabc"
        msg = json.loads(self.ser.build_media_message(b"\x00\x00" * 1600))
        self.assertEqual(msg["event"], "media")
        self.assertEqual(msg["streamSid"], "MZabc")


class SttContainerTest(unittest.TestCase):
    """Whisper rejects headerless PCM; the phone stream is exactly that."""

    @classmethod
    def setUpClass(cls):
        try:
            from services.stt_service import ensure_wav_container
        except Exception as exc:  # psutil / whisper not installed in this environment
            raise unittest.SkipTest(f"stt_service cannot be imported here: {exc}")
        cls.wrap = staticmethod(ensure_wav_container)

    def test_raw_pcm_gets_a_wav_header(self):
        wav = self.wrap(b"\x01\x00" * 16000, 16000)
        self.assertTrue(wav.startswith(b"RIFF"))
        self.assertGreater(len(wav), 32000)

    def test_an_existing_container_is_left_alone(self):
        existing = b"RIFF" + b"\x00" * 40
        self.assertEqual(self.wrap(existing), existing)
        self.assertEqual(self.wrap(b"OggS" + b"\x00" * 10), b"OggS" + b"\x00" * 10)

    def test_empty_stays_empty(self):
        self.assertEqual(self.wrap(b""), b"")


if __name__ == "__main__":
    unittest.main()
