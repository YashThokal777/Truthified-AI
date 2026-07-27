"""
Weak (silver) sentiment labels derived from Amazon star ratings.

The idea: a 5-star review is almost always positive text and a 1-star review is
almost always negative text, so the rating supplies a free label. Thousands of
them, at zero annotation cost.

    4-5 stars -> positive
    1-2 stars -> negative
    3 stars   -> DISCARDED

Discarding 3-star is the important decision. Those reviews are genuinely mixed
("decent but overpriced") and there is no defensible single label for them.
Forcing them into `neutral` teaches the evaluation that mixed text is neutral
text, which is exactly the confusion this project cannot afford: mixed opinions
are the signal f4 exists to detect.

WHAT THIS CAN AND CANNOT TELL YOU
---------------------------------
Rating measures satisfaction with the PRODUCT. Sentiment measures tone of the
TEXT. They agree most of the time, and the gap is systematic, not random:

  - "Great headphones, arrived smashed, courier's fault"  -> 1 star, positive text
  - "Works exactly as described."                          -> 5 stars, neutral text
  - Sarcasm                                                -> any star, inverted text

So a disagreement between model and weak label is NOT automatically a model
error -- it may be a label error. Which means:

  * A LOW score is strong evidence of a real problem.
  * A HIGH score is good evidence the model is fine.
  * The exact number is a floor on true accuracy, not an estimate of it.

To convert the floor into an estimate, hand-check ~100 disagreements (about two
hours) and measure how many were the label's fault rather than the model's.
`export_disagreements()` writes exactly that file.

This is standard weak supervision, and stating the limitation plainly is much
stronger than presenting a silver number as if it were gold.
"""

from __future__ import annotations

import csv
import json
import random
from collections import Counter
from pathlib import Path
from typing import Optional

DATA_ROOT = Path(__file__).resolve().parents[2] / "data"
DEFAULT_CACHE = DATA_ROOT / "raw_cache.jsonl"

POSITIVE_STARS = {4.0, 5.0}
NEGATIVE_STARS = {1.0, 2.0}
AMBIGUOUS_STARS = {3.0}

MIN_WORDS = 5  # "Great!" carries no analysable sentiment signal


def rating_to_sentiment(rating: Optional[float]) -> Optional[str]:
    """Star rating -> weak sentiment label, or None if unusable."""
    if rating is None:
        return None
    if rating in POSITIVE_STARS:
        return "positive"
    if rating in NEGATIVE_STARS:
        return "negative"
    return None  # 3-star and anything unexpected


def build_weak_label_set(
    cache_path: Path = DEFAULT_CACHE,
    max_per_class: Optional[int] = None,
    balance: bool = True,
    min_words: int = MIN_WORDS,
    seed: int = 20260726,
) -> list[dict]:
    """
    Build a silver-labelled evaluation set from the cached corpus.

    balance=True equalises the classes. Real review corpora are heavily
    positive-skewed (typically 60-70% five-star), and on a skewed set a model
    that predicts "positive" unconditionally scores about 65% accuracy while
    being useless. Balancing makes the headline number mean something; macro-F1
    is reported either way.
    """
    if not cache_path.exists():
        raise FileNotFoundError(
            f"No corpus at {cache_path}. Run: python -m src.collect.amazon_loader"
        )

    rows = []
    for line in cache_path.open(encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        label = rating_to_sentiment(rec.get("rating"))
        if label is None:
            continue
        text = (rec.get("text") or "").strip()
        if len(text.split()) < min_words:
            continue
        rows.append({
            "text": text,
            "weak_label": label,
            "rating": rec.get("rating"),
            "product_id": rec.get("product_id"),
            "source": rec.get("source", "amazon"),
        })

    rng = random.Random(seed)
    rng.shuffle(rows)

    if balance:
        by_class: dict[str, list] = {"positive": [], "negative": []}
        for r in rows:
            by_class[r["weak_label"]].append(r)
        n = min(len(by_class["positive"]), len(by_class["negative"]))
        if max_per_class:
            n = min(n, max_per_class)
        rows = by_class["positive"][:n] + by_class["negative"][:n]
        rng.shuffle(rows)
    elif max_per_class:
        rows = rows[: max_per_class * 2]

    return rows


def describe(rows: list[dict]) -> str:
    counts = Counter(r["weak_label"] for r in rows)
    stars = Counter(r["rating"] for r in rows)
    lines = [
        f"  weak-labelled units : {len(rows)}",
        f"  class balance       : " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())),
        f"  star breakdown      : " + ", ".join(f"{int(k)}*={v}" for k, v in sorted(stars.items())),
        f"  products covered    : {len({r['product_id'] for r in rows})}",
    ]
    return "\n".join(lines)


def export_disagreements(
    rows: list[dict], predictions: list[dict], out_path: Path, limit: int = 100
) -> Path:
    """
    Write model/label disagreements for the ~2-hour human spot-check.

    Add a `verdict` column by hand:
        model_wrong  -> a genuine model error
        label_wrong  -> the star rating did not reflect the text
        both_defensible -> genuinely ambiguous text

    The proportion of `label_wrong` is the correction factor between the silver
    number and true accuracy.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    disagreements = [
        {
            "text": r["text"][:1000],
            "rating": r["rating"],
            "weak_label": r["weak_label"],
            "model_label": p["label"],
            "model_confidence": round(max(p["scores"].values()), 4),
            "verdict": "",  # fill in by hand
            "notes": "",
        }
        for r, p in zip(rows, predictions)
        if p["label"] != r["weak_label"]
    ]
    disagreements.sort(key=lambda d: -d["model_confidence"])  # confident errors first

    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(disagreements[0].keys())
                                if disagreements else ["text"])
        writer.writeheader()
        for row in disagreements[:limit]:
            writer.writerow(row)
    return out_path
