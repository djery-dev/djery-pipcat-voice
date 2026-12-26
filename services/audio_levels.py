"""Loudness helpers for phone audio (16-bit mono PCM).

Two jobs:
  * outbound: the AI voice must reach the caller at a normal phone level. The TTS voices come out
    around -22 dBFS, about 6 dB quieter than the -16 dBFS a phone call usually carries.
  * inbound: a soft or distant caller is lifted before speech recognition so words are not lost.

dBFS = decibels relative to full scale (0 dBFS is the loudest possible sample, values are negative).
Every 6 dB is roughly a doubling of the sample amplitude.
"""
import math

try:
    import audioop
except ImportError:  # Python 3.13+
    import audioop_lts as audioop

FULL_SCALE = 32768.0


def dbfs(value: float) -> float:
    """Convert a linear amplitude (0..32768) to dBFS. Silence returns -120."""
    if value <= 0:
        return -120.0
    return 20.0 * math.log10(value / FULL_SCALE)


def rms_dbfs(pcm: bytes) -> float:
    return dbfs(audioop.rms(pcm, 2)) if len(pcm) >= 2 else -120.0


def peak_dbfs(pcm: bytes) -> float:
    return dbfs(audioop.max(pcm, 2)) if len(pcm) >= 2 else -120.0


def _apply_gain(pcm: bytes, gain_db: float) -> bytes:
    if abs(gain_db) < 0.05:
        return pcm
    return audioop.mul(pcm, 2, 10 ** (gain_db / 20.0))


def normalize_playback(
    pcm: bytes,
    target_dbfs: float = -16.0,
    peak_ceiling_dbfs: float = -1.5,
    max_gain_db: float = 12.0,
) -> bytes:
    """Bring the AI voice to the phone-call level without clipping.

    The gain aims at ``target_dbfs`` (average level) but never lets the loudest sample pass
    ``peak_ceiling_dbfs`` and never exceeds ``max_gain_db``. A voice that is already loud enough
    is only lowered when it is above the target, so a hot TTS voice cannot distort on the line.
    """
    if len(pcm) < 4:
        return pcm

    rms = rms_dbfs(pcm)
    if rms <= -90:  # silence: nothing to amplify
        return pcm

    gain = target_dbfs - rms
    headroom = peak_ceiling_dbfs - peak_dbfs(pcm)  # how much we can add before the ceiling
    gain = min(gain, headroom, max_gain_db)
    return _apply_gain(pcm, gain)


def normalize_for_stt(
    pcm: bytes,
    target_dbfs: float = -22.0,
    max_gain_db: float = 24.0,
    floor_dbfs: float = -58.0,
    peak_ceiling_dbfs: float = -1.0,
) -> bytes:
    """Lift a quiet caller before speech recognition.

    Audio whose average level is below ``floor_dbfs`` is treated as line noise and left alone:
    amplifying it would only make Whisper hear voices in the static.
    """
    if len(pcm) < 4:
        return pcm

    rms = rms_dbfs(pcm)
    if rms < floor_dbfs:
        return pcm

    gain = target_dbfs - rms
    if gain <= 0:  # already loud enough: never make a caller louder than needed
        return pcm

    headroom = peak_ceiling_dbfs - peak_dbfs(pcm)
    return _apply_gain(pcm, min(gain, headroom, max_gain_db))
