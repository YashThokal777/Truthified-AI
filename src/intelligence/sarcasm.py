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


def flag_sarcasm(units: Sequence, clf=None) -> dict:
    """
    {"available", "reason", "n_checked", "flagged": [{"source", "text",
    "irony", "evidence"}]}. Only positive-labelled reviews with an unhappy
    signal are sent to the irony model -- a sarcastic review already
    labelled negative is counted correctly, and one with no unhappy signal
    could not be flagged anyway. `n_checked` counts those sent.
    """
    # The unhappy-signal check is a regex and a rating read, so it runs
    # first: only reviews that pass it can be flagged, and only they need
    # the irony model (on 300 real Flipkart reviews this cut the model pass
    # from 267 reviews to a handful).
    candidates = [u for u in units
                  if getattr(u, "sentiment_label", None) == "positive"
                  and getattr(u, "text", None) and unhappy_signal(u)]
    clf = clf if clf is not None else local_models.get("irony", _load)
    if clf is None:
        return {"available": False, "reason": "The irony model is not installed.",
                "n_checked": 0, "flagged": []}
    if not candidates:
        return {"available": True, "reason": None, "n_checked": 0, "flagged": []}
    scores = irony_scores([u.text for u in candidates], clf=clf)
    flagged = []
    for u, p in zip(candidates, scores):
        if p < IRONY_MIN:
            continue
        evidence = unhappy_signal(u)
        if evidence is None:
            continue
        flagged.append({"source": u.source, "text": u.text[:300],
                        "irony": round(p, 3), "evidence": evidence})
    flagged.sort(key=lambda f: -f["irony"])
    return {"available": True, "reason": None, "n_checked": len(candidates),
            "flagged": flagged}
