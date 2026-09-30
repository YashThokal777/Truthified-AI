"""
Which language is this review in? en, hi (Devanagari), hinglish (romanised
Hindi), another language, or unknown.

language.py answers a narrower question ("can the English sentiment model
read this?") with a function-word heuristic and says a real detector would
be "a contained change" if needed. This is that detector, used to ROUTE text
to the right sentiment model (src/intelligence/sentiment.py), not to discard
it.

THREE STEPS, CHEAPEST FIRST
    1. Script. Mostly Devanagari letters -> "hi". Unambiguous, no model.
    2. Romanised Hindi. Share of tokens that are common Hinglish words
       (hai, nahi, bahut, accha, ...) at or above HINGLISH_RATIO -> "hinglish".
       No language-ID model handles this well: fastText lid.176 and Lingua
       were both trained on native-script Hindi, so "sound bahut accha hai"
       comes back as English or noise. A word list is the honest tool here.
    3. Lingua (lingua-language-detector), an n-gram language model, over a
       fixed set of languages likely on Indian and global storefronts.
       Chosen over fastText lid.176 because fasttext has no wheel for
       Python 3.13 on Windows (it needs a C++ build), and Lingua is more
       accurate on short text, which is most reviews.

    Fewer than MIN_TOKENS tokens -> "unknown": no detector is reliable on
    "good" or "nice product", and callers treat unknown as English, which is
    what the pipeline did before this module existed.
"""

from __future__ import annotations

import re
import threading
import unicodedata
from typing import Optional

MIN_TOKENS = 3
HINGLISH_RATIO = 0.2
MIN_LINGUA_CONFIDENCE = 0.5

# Common romanised-Hindi words. Deliberately EXCLUDES spellings that are also
# frequent English words ("to", "me", "main", "the", "par", "so", "hi",
# "is") -- one of those in an English review must not tip it to Hinglish.
HINGLISH_WORDS = frozenset("""
hai hain ho hoga hogi tha thi ka ki ke ko se mein mai nahi nahin nai bhi
bahut bohot bahot accha acha achha achchha kya kyu kyun ye yeh wo woh aur
kar karo karta karti karte raha rahi rahe hota hoti hote liye lekin sab
sabse kuch mat jo ek toh bhai yaar paisa paise wala wali wale bekar bakwas
mast badiya badhiya zabardast ekdum sahi galat dikkat pura poora kaafi kafi
thoda jyada zyada lagta lagti lage chalta chalti chal gaya gayi diya liya
mujhe mera meri mere hum humne maine apna apni phir abhi bilkul waise
""".split())

_TOKEN = re.compile(r"[a-z']+")

_DETECTOR = None
_DETECTOR_FAILED = False
_LOCK = threading.Lock()


def _detector():
    """Lingua over a fixed language set, built once. None if unavailable."""
    global _DETECTOR, _DETECTOR_FAILED
    if _DETECTOR is not None or _DETECTOR_FAILED:
        return _DETECTOR
    with _LOCK:
        if _DETECTOR is None and not _DETECTOR_FAILED:
            try:
                from lingua import Language, LanguageDetectorBuilder

                langs = [Language.ENGLISH, Language.HINDI, Language.BENGALI,
                         Language.TAMIL, Language.TELUGU, Language.MARATHI,
                         Language.URDU, Language.SPANISH, Language.FRENCH,
                         Language.GERMAN, Language.PORTUGUESE,
                         Language.INDONESIAN, Language.ARABIC]
                _DETECTOR = LanguageDetectorBuilder.from_languages(*langs).build()
            except Exception:  # noqa: BLE001 -- optional dependency
                _DETECTOR_FAILED = True
    return _DETECTOR


def devanagari_share(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for c in letters if "DEVANAGARI" in unicodedata.name(c, "")) / len(letters)


def hinglish_ratio(text: str) -> Optional[float]:
    tokens = _TOKEN.findall((text or "").lower())
    if len(tokens) < MIN_TOKENS:
        return None
    return sum(1 for t in tokens if t in HINGLISH_WORDS) / len(tokens)


def detect_language(text: str) -> str:
    """
    One of "en", "hi", "hinglish", "unknown", or another ISO 639-1 code
    ("es", "ta", ...). Never raises.
    """
    text = text or ""
    if devanagari_share(text) >= 0.5:
        return "hi"
    tokens = _TOKEN.findall(text.lower())
    if len(tokens) < MIN_TOKENS and not any(c.isalpha() and ord(c) > 0x2FF for c in text):
        return "unknown"
    ratio = hinglish_ratio(text)
    if ratio is not None and ratio >= HINGLISH_RATIO:
        return "hinglish"
    det = _detector()
    if det is None:
        from src.preprocess.language import looks_english

        return "en" if looks_english(text) else "unknown"
    try:
        values = det.compute_language_confidence_values(text)
    except Exception:  # noqa: BLE001
        return "unknown"
    if not values:
        return "unknown"
    top = values[0]
    if top.value < MIN_LINGUA_CONFIDENCE:
        return "unknown"
    return top.language.iso_code_639_1.name.lower()


def needs_multilingual_model(lang: str) -> bool:
    """True when the English sentiment model should not be trusted with it."""
    return lang not in ("en", "unknown")
