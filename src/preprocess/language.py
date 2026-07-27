"""
Can the English sentiment model be expected to read this text?

That is the only question this module answers. It is deliberately NOT language
identification: it does not name the language, and it will happily accept
English with heavy slang or misspelling, because the sentiment model does too.

WHY IT EXISTS
    `cardiffnlp/twitter-roberta-base-sentiment-latest` is an English model. Fed
    Hindi or romanised Hinglish it does not error -- it returns a
    confident-looking `neutral`. Nothing downstream can tell that apart from a
    genuine "no strong opinion", so the bad value propagates silently into the
    source sentiment distributions and out through f4 as cross-platform
    disagreement.

    E4a measured this: 18.8% of collected YouTube units are non-English, and
    YouTube's neutral rate is 70% against Amazon's 8%. Amazon reviews are
    overwhelmingly English, so the problem is invisible on that source alone.
    See src/eval/diagnose_f4.py.

WHY NOT A REAL LANGUAGE DETECTOR
    langdetect/langid/fastText would all be more accurate. They are also a new
    dependency and a model download, for a decision that only needs to be
    roughly right: the cost of a false negative is one discarded comment, and
    the cost of a false positive is one confidently-neutral unit -- the same
    failure we already have. If this heuristic proves inadequate, swapping in
    a real detector behind `looks_english()` is a contained change.

DEPLOYMENT NOTE
    `relevanceLanguage="en"` is already set on the YouTube search call. It
    biases which VIDEOS are returned; it does not constrain the language of the
    COMMENTS on them. Indian tech-review channels routinely post
    English-titled videos with Hinglish comment sections, which is precisely
    the population this module has to catch.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Optional

# The most frequent English function words. Function-word density is the signal:
# English prose runs 30-50% function words, whereas romanised Hinglish runs near
# zero because its function words ("hai", "ka", "mein", "bhai", "kya") are not
# in this set. Content words are useless here -- product comments in any
# language are full of English brand and spec terms.
ENGLISH_FUNCTION_WORDS = frozenset("""
the be to of and a in that have i it for not on with he as you do at this but his
by from they we say her she or an will my one all would there their what so up out
if about who get which go me when make can like time no just him know take people
""".split())

MIN_TOKENS_FOR_LANGUAGE_TEST = 5
ENGLISH_RATIO_FLOOR = 0.15

_TOKEN_RE = re.compile(r"[a-z']+")


def script_is_latin(text: str) -> bool:
    """
    False when the text is predominantly non-Latin script (Devanagari, Arabic,
    CJK...). Separate from the function-word test because it is unambiguous --
    no calibration judgement is involved.
    """
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return True  # emoji or punctuation only; length filters handle these
    latin = sum(1 for c in letters if "LATIN" in unicodedata.name(c, ""))
    return latin / len(letters) >= 0.5


def english_function_word_ratio(text: str) -> Optional[float]:
    """
    Fraction of tokens that are English function words, or None when the text is
    too short for the ratio to carry information.
    """
    tokens = _TOKEN_RE.findall(text.lower())
    if len(tokens) < MIN_TOKENS_FOR_LANGUAGE_TEST:
        return None
    return sum(1 for t in tokens if t in ENGLISH_FUNCTION_WORDS) / len(tokens)


def looks_english(text: str) -> bool:
    """
    Short text returns True. Below the token floor the ratio is noise, and
    guessing 'not English' there would discard short genuine opinions
    ("works great", "battery died in a week") wholesale -- exactly the units
    with the clearest sentiment.
    """
    if not script_is_latin(text):
        return False
    ratio = english_function_word_ratio(text)
    if ratio is None:
        return True
    return ratio >= ENGLISH_RATIO_FLOOR
