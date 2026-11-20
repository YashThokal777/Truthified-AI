"""
Sarcasm flags: reviews whose words are positive but whose meaning is not.

"Great, died in 2 days" reads as positive to a sentiment model. This module
runs cardiffnlp/twitter-roberta-base-irony (RoBERTa, SemEval-2018 irony
task) and flags a review only when THREE things agree:

    1. the irony model is confident (P(irony) >= IRONY_MIN),
    2. the sentiment model called it positive, and
    3. there is independent evidence the reviewer was unhappy: a star rating
       of 2 or below, or a complaint word in the text ("stopped working",
       "waste", "refund", ...).

The third condition is what keeps this honest. The irony model was trained
on tweets and fires on plenty of sincere enthusiasm ("best purchase ever!!");
requiring an unhappy signal it cannot see turns a noisy score into a
defensible flag.

A second, rule-based route catches deadpan sarcasm the tweet-trained model
misses ("Great sound, just perfect, returned it after it died on day three"
scores 0.09). It flags a positive-labelled review when ALL of these hold:

    a. it praises the product ("just perfect", "totally worth the money"),
    b. it has no contrast word ("but", "however", "otherwise", ...) -- "great
       sound but the battery died" is sincerely mixed, not sarcastic, and
    c. it reports an early failure ("lasted exactly 2 days", "died on day
       three"), or has a complaint word, a rating of 2 or below AND at least
       two praise words.

Negated praise ("not worth the money") does not count as praise.

This route needs no model, so it still runs when the irony model is not
installed.

DISPLAY ONLY
    Flags are shown on the insights panel and never change a review's
    sentiment label. Correcting the label before it is counted would change
    f4, which the E19 freeze rules out for now.
"""

from __future__ import annotations

import re
from typing import Optional, Sequence

from src.intelligence import local_models

MODEL_NAME = "cardiffnlp/twitter-roberta-base-irony"
IRONY_MIN = 0.7
MAX_TEXT_CHARS = 1000

_COMPLAINT = re.compile(
    r"\b(stopped working|stop working|not working|doesn'?t work|died|dead|broke|"
    r"broken|waste|useless|refund|returned|worst|defective|faulty|"
    r"disappoint\w*|pathetic|regret|bekar|bakwas|kharab)\b", re.IGNORECASE)

_PRAISE = re.compile(
    r"\b(amazing|awesome|superb|excellent|perfect|perfectly|fantastic|brilliant|"
    r"wonderful|great|love it|loved it|lovely|best (?:product|purchase|buy)|"
    r"worth (?:every|the) (?:penny|rupee|money)|totally worth|highly recommend\w*|"
    r"thanks?|kya baat|mast)\b", re.IGNORECASE)

# Words that mark a sincerely mixed review ("good sound but battery died").
_CONTRAST = re.compile(
    r"\b(but|however|though|although|except|otherwise|only (?:issue|problem|con|"
    r"drawback|complaint)|apart from|other than|lekin)\b", re.IGNORECASE)

_SPAN = r"(?:\d+|a|an|one|two|three|four|five|six|seven|first|second|third|single)"
_UNIT = r"(?:hours?|days?|weeks?|months?|uses?)"
# A failure tied to a short time: "lasted exactly 2 days", "died on day
# three", "stopped working after a week", "broke within 3 days".
_EARLY_FAILURE = re.compile(
    rf"\blasted (?:only |just |exactly |barely |all of )*{_SPAN} {_UNIT}\b"
    rf"|\b(?:died|dead|broke|broken|stopped working|stop working|not working|"
    rf"conked off|kharab ho gaya)\b[^.!?]{{0,40}}?\b(?:on day {_SPAN}\b|"
    rf"(?:in|after|within) (?:just |only |a |the )?(?:{_SPAN} )?{_UNIT}\b|"
    rf"(?:on|from) (?:the )?{_SPAN} {_UNIT}\b)", re.IGNORECASE)


def _load(path):
    from transformers import pipeline

    return pipeline("text-classification", model=str(path), tokenizer=str(path),
                    top_k=None, truncation=True, max_length=512)


def irony_scores(texts: Sequence[str], clf=None) -> Optional[list[float]]:
    """P(irony) per text, or None when the model is unavailable."""
    clf = clf if clf is not None else local_models.get("irony", _load)
    if clf is None:
        return None
    out = []
    for per_text in clf([t[:MAX_TEXT_CHARS] for t in texts], batch_size=32):
        scores = {e["label"].lower(): e["score"] for e in per_text}
        # The checkpoint's labels are "irony"/"non_irony"; older exports use
        # LABEL_1 for irony.
        out.append(float(scores.get("irony", scores.get("label_1", 0.0))))
    return out


def unhappy_signal(unit) -> Optional[str]:
    r = getattr(unit, "rating", None)
    if r is not None and r <= 2:
        return f"{r:g}-star rating"
    m = _COMPLAINT.search(getattr(unit, "text", "") or "")
    return f'says "{m.group(0)}"' if m else None


def rule_signal(unit) -> Optional[str]:
    """
    Evidence when a review praises the product, has no contrast word, and
    reports an early failure (or a complaint plus a rating of 2 or below).
    """
    text = getattr(unit, "text", "") or ""
    # "not worth the money" is a complaint, not praise.
    praise = [m for m in _PRAISE.finditer(text)
              if not re.search(r"\b(?:not|never|no)\s+(?:\w+\s+)?$", text[:m.start()])]
    if not praise or _CONTRAST.search(text):
        return None
    m = _EARLY_FAILURE.search(text)
    if m:
        return f'praises it but says "{m.group(0)}"'
    # Without an early failure, a low rating plus one stray praise word is
    # usually a sincere complaint ("the old one was perfect, this is
    # useless"), so ask for at least two praise words.
    r = getattr(unit, "rating", None)
    c = _COMPLAINT.search(text)
    if r is not None and r <= 2 and c and len(praise) >= 2:
        return f'praises it but gives {r:g} stars and says "{c.group(0)}"'
    return None


def flag_sarcasm(units: Sequence, clf=None) -> dict:
    """
    {"available", "reason", "n_checked", "flagged": [{"source", "text",
    "irony", "evidence", "route"}]}. Only positive-labelled reviews with an
    unhappy signal are sent to the irony model -- a sarcastic review already
    labelled negative is counted correctly, and one with no unhappy signal
    could not be flagged anyway. `n_checked` counts those sent. `route` is
    "model" or "rule" (see the top of this file); `irony` is None for a
    rule flag the model did not score.
    """
    positive = [u for u in units
                if getattr(u, "sentiment_label", None) == "positive"
                and getattr(u, "text", None)]
    # The unhappy-signal check is a regex and a rating read, so it runs
    # first: only reviews that pass it need the irony model (on 300 real
    # Flipkart reviews this cut the model pass from 267 reviews to a handful).
    candidates = [u for u in positive if unhappy_signal(u)]
    clf = clf if clf is not None else local_models.get("irony", _load)
    scores = (irony_scores([u.text for u in candidates], clf=clf)
              if clf is not None and candidates else [])
    irony = {id(u): p for u, p in zip(candidates, scores)}

    flagged = []
    for u in positive:
        p = irony.get(id(u))
        if p is not None and p >= IRONY_MIN:
            flagged.append({"source": u.source, "text": u.text[:300],
                            "irony": round(p, 3), "evidence": unhappy_signal(u),
                            "route": "model"})
            continue
        evidence = rule_signal(u)
        if evidence:
            flagged.append({"source": u.source, "text": u.text[:300],
                            "irony": None if p is None else round(p, 3),
                            "evidence": evidence, "route": "rule"})
    flagged.sort(key=lambda f: (f["route"] != "model", -(f["irony"] or 0)))
    reason = (None if clf is not None
              else "The irony model is not installed; only the rule check ran.")
    return {"available": True, "reason": reason,
            "n_checked": len(candidates) if clf is not None else 0,
            "flagged": flagged}
