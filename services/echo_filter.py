"""The assistant must not answer its own voice.

In a test call the assistant said "...Que puis-je faire pour vous ?", the microphone picked that up
through the speakers, speech recognition wrote "que puis-je", and the brain answered it as if the
caller had said it: a wasted turn (and 5 more seconds of silence) for nothing.

EchoGuard remembers what the assistant said and until when it was speaking. A transcript that arrives
while it speaks, or just after, and that is a piece of what it said, is its own echo and is dropped.
"""
import difflib
import re
import time
import unicodedata
from collections import deque
from typing import Callable, List, Optional


def tokens(text: str) -> List[str]:
    """Lower-case words without accents or punctuation: 'Que puis-je ?' -> ['que', 'puis', 'je']."""
    plain = unicodedata.normalize("NFKD", (text or "").lower())
    plain = "".join(c for c in plain if not unicodedata.combining(c))
    return re.findall(r"[a-z0-9]+", plain)


def is_piece_of(heard: str, said: str, min_tokens: int = 2, min_ratio: float = 0.82) -> bool:
    """True when `heard` reads like a fragment of `said` (a few mis-heard words are tolerated)."""
    h, s = tokens(heard), tokens(said)
    if len(h) < min_tokens or not s:
        return False

    # exact run of words
    n = len(h)
    for i in range(0, max(1, len(s) - n + 1)):
        if s[i:i + n] == h:
            return True

    # a window of about the same length that is almost the same (recognition errors)
    heard_text = " ".join(h)
    best = 0.0
    for width in {max(1, n - 1), n, n + 1}:
        for i in range(0, max(1, len(s) - width + 1)):
            window = " ".join(s[i:i + width])
            best = max(best, difflib.SequenceMatcher(None, heard_text, window).ratio())
    return best >= min_ratio


class EchoGuard:
    def __init__(self, tail_s: float = 1.5, remember: int = 3, min_tokens: int = 2,
                 clock: Callable[[], float] = time.monotonic):
        self.tail_s = tail_s
        self.min_tokens = min_tokens
        self.clock = clock
        self._said: deque = deque(maxlen=remember)  # (text, speaking_from, speaking_until)

    def assistant_said(self, text: str, duration_s: float, start: Optional[float] = None) -> None:
        """Call when the assistant starts speaking `text` (it will take about `duration_s`)."""
        start = self.clock() if start is None else start
        self._said.append((text, start, start + max(0.0, duration_s)))

    def is_echo(self, heard: str, heard_at: Optional[float] = None) -> bool:
        """`heard_at` is when the caller's audio started (default: now)."""
        at = self.clock() if heard_at is None else heard_at
        for text, start, until in self._said:
            if start - 0.5 <= at <= until + self.tail_s and is_piece_of(heard, text, self.min_tokens):
                return True
        return False
