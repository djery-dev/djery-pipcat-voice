import logging

try:
    import audioop
except ImportError:  # Python 3.13+
    import audioop_lts as audioop

logger = logging.getLogger("pipcat.vad_service")

FULL_SCALE = 32768.0


class EnergyVAD:
    """Voice activity detector that adapts to the line.

    The previous detector compared every 20 ms frame with one fixed level (-28 dBFS). A caller who
    speaks softly, or whose microphone is quiet, sat below that level and was treated as silence:
    words were cut and sentences lost their beginning.

    This detector learns the background noise of the call and sets the speech threshold a few dB
    above it:
      * noise floor: follows the quietest frames quickly downwards and slowly upwards
      * threshold   = noise floor x 3 (about +9.5 dB), kept between -44 and -30 dBFS
      * hysteresis  : once a caller is speaking, the level may dip to 60% of the threshold
                      (soft consonants, breaths between words) without ending the sentence
      * watchdog    : "speech" that lasts more than 6 s without a break is really constant noise
                      (fan, street, open line): the floor is re-learned so the line does not stay stuck

    It is an energy detector, not a neural one (the old class was named Silero but never loaded a
    model). The alias ``SileroVAD`` is kept so existing imports keep working.
    """

    MIN_NOISE = 0.0015  # about -57 dBFS
    MAX_NOISE = 0.0200  # about -34 dBFS
    MIN_THRESHOLD = 0.0060  # about -44 dBFS
    MAX_THRESHOLD = 0.0300  # about -30 dBFS
    NOISE_MARGIN = 3.0
    RELEASE_RATIO = 0.6
    STUCK_SPEECH_MS = 6000.0

    def __init__(self, threshold: float = 0.5, sample_rate: int = 16000, speech_hangover_ms: float = 800.0,
                 min_speech_duration_ms: float = 150.0):
        # ``threshold`` is kept for signature compatibility; the real threshold is adaptive.
        self.sample_rate = sample_rate
        self.speech_hangover_ms = speech_hangover_ms
        self.min_speech_duration_ms = min_speech_duration_ms

        self.noise_floor = 0.004  # about -48 dBFS until the line has been heard
        self._continuous_speech_ms = 0.0
        self.reset_state()

    # ---- levels -------------------------------------------------------------------------

    @staticmethod
    def level(audio_chunk: bytes) -> float:
        """Average level of a 16-bit PCM chunk as 0..1 of full scale."""
        if len(audio_chunk) < 2:
            return 0.0
        return audioop.rms(audio_chunk, 2) / FULL_SCALE

    @property
    def threshold(self) -> float:
        return min(self.MAX_THRESHOLD, max(self.MIN_THRESHOLD, self.noise_floor * self.NOISE_MARGIN))

    def _learn_noise(self, level: float) -> None:
        if level < self.noise_floor:
            self.noise_floor += (level - self.noise_floor) * 0.25  # follow quiet moments fast
        else:
            self.noise_floor += (level - self.noise_floor) * 0.02  # drift up slowly
        self.noise_floor = min(self.MAX_NOISE, max(self.MIN_NOISE, self.noise_floor))

    # ---- state --------------------------------------------------------------------------

    def reset_state(self):
        """Resets utterance tracking for a new turn (the learned noise floor is kept)."""
        self.is_user_speaking = False
        self.silence_duration_ms = 0.0
        self.speech_duration_ms = 0.0
        self.has_spoken_in_segment = False
        self._continuous_speech_ms = 0.0

    # ---- detection ----------------------------------------------------------------------

    def is_speech(self, audio_chunk: bytes) -> bool:
        """Stateless check of one chunk against the current adaptive threshold."""
        if len(audio_chunk) < 320:  # ~10 ms of 16 kHz 16-bit audio
            return False
        return self.level(audio_chunk) > self.threshold

    def process_frame(self, audio_chunk: bytes) -> dict:
        """Processes one frame (normally 20 ms) and updates the utterance state.

        ``speech_ended`` is raised only after ``speech_hangover_ms`` of silence following speech.
        """
        chunk_ms = len(audio_chunk) / 32.0 if self.sample_rate == 16000 else 20.0
        level = self.level(audio_chunk)
        threshold = self.threshold

        if self.is_user_speaking:
            is_speech_frame = level > threshold * self.RELEASE_RATIO
        else:
            is_speech_frame = level > threshold

        # Constant "speech" is noise: learn it instead of staying stuck on it.
        if is_speech_frame:
            self._continuous_speech_ms += chunk_ms
            if self._continuous_speech_ms > self.STUCK_SPEECH_MS:
                self.noise_floor = min(self.MAX_NOISE, max(self.MIN_NOISE, level * 0.7))
                logger.info(f"[VAD] constant level {level:.4f} re-learned as line noise")
                self.reset_state()
                is_speech_frame = False
        else:
            self._continuous_speech_ms = 0.0
            if not self.is_user_speaking:
                self._learn_noise(level)

        speech_started = False
        speech_ended = False

        if is_speech_frame:
            self.silence_duration_ms = 0.0
            self.speech_duration_ms += chunk_ms
            self.has_spoken_in_segment = True

            if not self.is_user_speaking and self.speech_duration_ms >= self.min_speech_duration_ms:
                self.is_user_speaking = True
                speech_started = True
        else:
            if self.is_user_speaking or self.has_spoken_in_segment:
                self.silence_duration_ms += chunk_ms
                if self.silence_duration_ms >= self.speech_hangover_ms:
                    speech_ended = True
                    self.is_user_speaking = False

        return {
            "is_speech_frame": is_speech_frame,
            "is_user_speaking": self.is_user_speaking,
            "speech_started": speech_started,
            "speech_ended": speech_ended,
            "silence_duration_ms": self.silence_duration_ms,
            "speech_duration_ms": self.speech_duration_ms,
            "has_spoken_in_segment": self.has_spoken_in_segment,
            "level": level,
            "threshold": threshold,
        }


# Backwards-compatible name (the class never loaded a Silero model).
SileroVAD = EnergyVAD
