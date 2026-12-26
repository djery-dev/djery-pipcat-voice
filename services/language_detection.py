"""Which language is the caller speaking right now?

Djery supports four languages on the phone: French, English, Spanish, German. The speech recogniser
used to be forced to the restaurant's language for the whole call (French for a Belgian restaurant).
A caller who spoke English, or Arabic/Darija, was then transcribed as gibberish "French" and the
assistant answered that gibberish: it looked stupid.

Now the recogniser listens first (auto-detect) and this module decides what to do with the answer.
"""
from dataclasses import dataclass
from typing import Optional

SUPPORTED = ("fr", "en", "es", "de")

# Whisper reports language names ("french") or codes ("fr").
_NAME_TO_CODE = {
    "french": "fr", "francais": "fr", "français": "fr", "fr": "fr", "be": "fr",
    "english": "en", "en": "en",
    "spanish": "es", "castilian": "es", "es": "es",
    "german": "de", "de": "de",
}

# How sure the forced re-reading must be (Whisper average log-probability of its own words) before we
# believe that a call detected as "arabic"/"dutch"/... is really French or English. Gibberish scores low.
FORCED_MIN_LOGPROB = -1.0

# A single short word ("oui", "ok", "hola") is too little to decide that the caller changed language.
MIN_WORDS_TO_SWITCH = 3

UNSUPPORTED_MESSAGES = {
    "fr": "Désolé, je ne parle que français, anglais, espagnol et allemand. Pouvez-vous répéter dans l'une de ces langues ?",
    "en": "Sorry, I only speak French, English, Spanish and German. Could you repeat that in one of those languages?",
    "es": "Lo siento, solo hablo francés, inglés, español y alemán. ¿Podría repetirlo en uno de esos idiomas?",
    "de": "Entschuldigung, ich spreche nur Französisch, Englisch, Spanisch und Deutsch. Könnten Sie das in einer dieser Sprachen wiederholen?",
}


@dataclass
class Transcript:
    text: str
    language: Optional[str] = None  # a code in SUPPORTED, or None when unknown
    unsupported: bool = False       # the caller speaks something we cannot serve (Arabic, ...)
    engine: str = ""
    avg_logprob: Optional[float] = None
    detected_label: Optional[str] = None  # what the recogniser said it heard, for the logs


def to_code(value: Optional[str]) -> Optional[str]:
    """'French' / 'fr' / 'be' -> 'fr'. Anything else is returned lower-cased (e.g. 'arabic'), None stays None."""
    if not value:
        return None
    key = str(value).strip().lower()
    return _NAME_TO_CODE.get(key, key)


def is_supported(code: Optional[str]) -> bool:
    return code in SUPPORTED


def is_really_unsupported(detected: Optional[str], forced_avg_logprob: Optional[float]) -> bool:
    """The recogniser heard another language. Believe it only if forcing our own language gives nonsense."""
    if detected is None or is_supported(detected):
        return False
    if forced_avg_logprob is None:
        return True
    return forced_avg_logprob < FORCED_MIN_LOGPROB


# Everyday words that prove a sentence is in a language. Dish names are not: "Spicy Chicken Burger 2" is
# English-looking but it is a French caller ordering from the menu, and must not flip the call to English.
_FUNCTION_WORDS = {
    "en": {"i", "you", "the", "a", "an", "to", "is", "are", "my", "me", "would", "like", "want", "can", "please",
           "do", "have", "with", "for", "and", "of", "it", "this", "that", "give", "what", "how", "your", "we"},
    "fr": {"je", "tu", "vous", "le", "la", "les", "un", "une", "des", "de", "du", "est", "pour", "avec", "et",
           "veux", "voudrais", "avez", "pouvez", "s'il", "ce", "que", "qui", "mon", "ma", "donnez", "moi"},
    "es": {"yo", "el", "la", "los", "las", "un", "una", "de", "es", "para", "con", "y", "quiero", "quisiera",
           "tiene", "puede", "por", "favor", "que", "mi", "me", "una", "dame"},
    "de": {"ich", "sie", "der", "die", "das", "ein", "eine", "und", "ist", "für", "mit", "möchte", "hätte",
           "bitte", "haben", "können", "kann", "zu", "mein", "mir", "bestellen", "einen"},
}
MIN_FUNCTION_WORDS_TO_SWITCH = 2


def _function_word_hits(text: str, language: str) -> int:
    words = {w.strip(".,;:!?¿¡\"'()").lower() for w in text.split()}
    return len(words & _FUNCTION_WORDS.get(language, set()))


def choose_language(detected: Optional[str], text: str, current: str) -> str:
    """The language to answer in. A caller switches language only with a real sentence: several words,
    at least two of them everyday words of that language (a menu item name does not count)."""
    if not is_supported(detected) or detected == current:
        return current
    if len(text.split()) < MIN_WORDS_TO_SWITCH:
        return current
    if _function_word_hits(text, detected) < MIN_FUNCTION_WORDS_TO_SWITCH:
        return current
    return detected


def unsupported_message(language: str) -> str:
    return UNSUPPORTED_MESSAGES.get(language, UNSUPPORTED_MESSAGES["fr"])
