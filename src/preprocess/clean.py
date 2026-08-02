"""
Input normalisation: what reaches the sentiment model, and what does not.

WHY THIS EXISTS
    Nothing used to sit between the collectors and RoBERTa. Raw cached text went
    straight into `analyze_sentiment_batch`, carrying whatever markup the source
    platform happened to embed. Measured on the real corpus (2026-07-28):

        Amazon   52,000 units   11.5% contain HTML   26,676 `<br />` tags
                                 1.9% contain HTML entities (2,384 `&#34;`)
        YouTube   4,689 units   14.0% contain emoji

    `<br />` was never in the sentiment model's training distribution. It is
    tokenised as ordinary word-pieces and consumes attention that belongs to the
    review text, and in the 11.5% of Amazon units that carry it there are on
    average 4.5 such tags per unit.

THE ONE DECISION WORTH ARGUING ABOUT: EMOJI ARE KEPT
    The instinct is to strip emoji as noise. That would be wrong here, and the
    reason is specific to the model in use.

    `cardiffnlp/twitter-roberta-base-sentiment-latest` is trained on ~124M
    tweets. Emoji are not out-of-distribution for it -- they are among the most
    sentiment-bearing tokens it ever saw, and its tokenizer has learned
    representations for them. A thumbs-up carries polarity that "ok" does not.
    Stripping emoji would DESTROY signal while claiming to clean it.

    So the rule is not "remove non-text". It is:

        keep what the model was trained on   -- emoji, casual punctuation, caps
        remove what it never saw             -- HTML markup, control characters
        normalise what it saw in one form    -- URLs and @mentions, below

    A unit that is ONLY emoji with no words is a separate case: it has polarity
    but no analysable opinion, and `is_emoji_only` flags it for the collectors'
    noise filter rather than for stripping here.

URL AND MENTION CONVENTION
    The model card for this checkpoint specifies its own preprocessing: every
    URL becomes the literal token `http` and every @mention becomes `@user`.
    The model was trained on text in that form, so feeding it a raw URL is a
    third distribution mismatch on top of the two above. We match the published
    convention rather than invent one.

WHAT THIS MODULE IS NOT
    Not a language gate -- that is `language.py`, and it runs at collection
    time on different grounds (an English model returns confident `neutral` on
    Hinglish, which is unrecoverable downstream).
    Not a noise filter -- that is `is_noise()` in each collector.
    This module only normalises text that has already been accepted.

COST OF ADOPTING THIS
    `data/sentiment_cache.jsonl` is keyed by a hash of the text. Cleaning
    changes the text, so every cached inference is invalidated and the corpus
    needs a re-run (~40 min). That is the price of the fix and it should be paid
    once, deliberately, not discovered halfway through a report.
"""

from __future__ import annotations

import html
import re
import unicodedata

# ---------------------------------------------------------------------------
# Character classes
# ---------------------------------------------------------------------------

# Any tag-like construct. The `[a-zA-Z/]` guard is deliberate: it means a bare
# comparison such as "5 < 10 amps" is left alone, because `< ` does not start a
# tag name. Without the guard that review loses everything up to the next `>`.
_TAG_RE = re.compile(r"<[a-zA-Z/][^>]*>")

# Zero-width and bidirectional-control characters. These are invisible, survive
# every visual inspection, and tokenise as real input.
_INVISIBLE_RE = re.compile(
    "["
    "​-‏"   # zero-width space/joiner, LTR/RTL marks
    "‪-‮"   # bidi embedding/override
    "⁠-⁤"   # word joiner, invisible operators
    "﻿"          # BOM
    "]"
)

# C0/C1 control characters, keeping \t \n \r which carry structure.
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_MENTION_RE = re.compile(r"(?<![\w])@\w{2,}")
_WS_RE = re.compile(r"\s+")

# Emoji and pictographic ranges. Deliberately generous -- this is used to
# DETECT emoji (for auditing and for the emoji-only check), never to delete
# them, so a false positive costs nothing.
_EMOJI_RANGES = (
    (0x1F300, 0x1FAFF),  # symbols & pictographs, supplemental, extended-A
    (0x1F000, 0x1F2FF),  # mahjong/domino/playing cards, enclosed alphanumerics
    (0x2600, 0x27BF),    # misc symbols + dingbats
    (0x2B00, 0x2BFF),    # arrows/stars
    (0x1F1E6, 0x1F1FF),  # regional indicators (flags)
    (0xFE00, 0xFE0F),    # variation selectors
    (0x2190, 0x21FF),    # arrows
)


def is_emoji_char(ch: str) -> bool:
    o = ord(ch)
    return any(lo <= o <= hi for lo, hi in _EMOJI_RANGES)


def emoji_count(text: str) -> int:
    return sum(1 for c in text or "" if is_emoji_char(c))


def has_emoji(text: str) -> bool:
    return emoji_count(text) > 0


def is_emoji_only(text: str, min_letters: int = 3) -> bool:
    """
    Emoji (or punctuation) with essentially no words.

    Such a unit has polarity but no analysable opinion, and no aspect can ever
    be attached to it. The collectors' `is_noise` should reject it; this
    function exists so that decision is made in one place and can be audited.
    """
    if not text:
        return True
    letters = sum(1 for c in text if c.isalpha())
    return letters < min_letters


# ---------------------------------------------------------------------------
# Normalisation steps
# ---------------------------------------------------------------------------

def strip_html(text: str) -> str:
    """
    Remove tags, then decode entities.

    Order matters and this order is the safe one. Tags are removed from the raw
    string first, so a literal `&lt;` that decodes into `<` afterwards is NOT
    then treated as markup -- it is text the reviewer typed and it stays.

    Tags become a SPACE rather than nothing: 'company.<br />Update-' must not
    become 'company.Update-'. Whitespace is collapsed at the end of the
    pipeline, so the extra space costs nothing where it was not needed.
    """
    if not text:
        return ""
    return html.unescape(_TAG_RE.sub(" ", text))


def normalise_unicode(text: str) -> str:
    """
    NFKC, then drop invisible and control characters.

    NFKC folds fullwidth Latin, ligatures and enclosed alphanumerics onto their
    ordinary forms. It does not touch emoji -- they have no compatibility
    decomposition -- which is what makes it safe to apply here.
    """
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = _INVISIBLE_RE.sub("", text)
    return _CONTROL_RE.sub(" ", text)


def apply_model_convention(text: str) -> str:
    """
    URLs -> `http`, @mentions -> `@user`, per the checkpoint's model card.

    Not cosmetic. The model was trained on text already in this form, so a raw
    URL is out-of-distribution input in the same way `<br />` is.
    """
    if not text:
        return ""
    text = _URL_RE.sub("http", text)
    return _MENTION_RE.sub("@user", text)


def clean_for_sentiment(text: str) -> str:
    """
    The single entry point. Everything reaching the sentiment model goes
    through here.

    Emoji, casing and punctuation survive intact -- see the module docstring for
    why that is deliberate rather than an omission.
    """
    if not text:
        return ""
    text = strip_html(text)
    text = normalise_unicode(text)
    text = apply_model_convention(text)
    return _WS_RE.sub(" ", text).strip()


def needs_cleaning(text: str) -> bool:
    """True if `clean_for_sentiment` would change this text. For auditing."""
    return bool(text) and clean_for_sentiment(text) != text
