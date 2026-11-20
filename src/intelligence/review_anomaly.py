"""
Unusual reviewer behaviour, found without labels: an Isolation Forest over
behavioural signals of each review.

WHY UNSUPERVISED
    f1's detectors are trained on or tuned to labelled corpora (Salminen's
    GPT-2 text, Ott's paid hotel reviews), and the obvious objection is that
    real fake-review campaigns on Amazon.in look like neither. An Isolation
    Forest needs no labels: it scores how EASY a review is to separate from
    the rest of the same product's reviews using random splits. Reviews that
    arrive in a burst, with an extreme star rating, very short text and no
    verified purchase separate quickly -- whatever the campaign looked like.

FEATURES (reworked 2026-09-26 -- the first set flagged ordinary reviews)
    The first version used rating gap, "extreme" (1/5 stars), length,
    verified status and helpful votes. On a live Samsung Galaxy A35 its top
    five were plain 5-star Amazon reviews ("Good one Good purchase according
    to price"), explained as "rating far from the product average; extreme
    star rating": 5 stars is the MOST common rating, and Reddit/YouTube have
    no rating at all, so imputing their median made every rated review look
    unusual. It also called a single "!" "many exclamation marks" because the
    reason used a z-score against reviews that mostly have none.

    Now each feature is a signal a shopper would call suspicious:
        burst        other reviews from the same site within +-48 hours (log)
        duplicate    other reviews with the same text once case and
                     punctuation are removed, DUPLICATE_MIN_WORDS+ words (log)
        gibberish    share of words that are not words ("lihvffrth")
        mismatch     star rating contradicting the text's sentiment
                     (5 stars, negative text; 1-2 stars, positive text)
        fabrication  the heuristic fake-review check's phi(u)
        new_account  account younger than NEW_ACCOUNT_DAYS (Reddit/YouTube)
        shouting     share of capital letters (long enough texts only)
        exclaim      exclamation marks
    and the forest is fit PER SITE (Amazon/Flipkart, Reddit, YouTube), so a
    review is only compared with reviews that carry the same signals.

WHY A REVIEW IS SHOWN
    At least one REASON must hold on its own absolute threshold (e.g.
    exclamation marks per word, not "more than average"), AND either the
    forest calls it an outlier or the reason is one of STRONG_REASONS
    (duplicate text, gibberish, contradicting stars, fake-review match). A
    review the forest isolates for no reason a person could check is never
    shown.

DISPLAY ONLY
    Scores are per product (the forest is fit on this product's reviews
    alone) and are never fed into the Trust Score -- the E19 freeze covers
    every factor. `agreement` reports the rank correlation with the existing
    heuristic fabrication score, which is the honest way to say whether the
    two methods see the same reviews as suspicious.
"""

from __future__ import annotations

import math
import re
from typing import Optional, Sequence

MIN_UNITS = 30
MIN_GROUP = 20            # reviews from one site before its own forest is fit
BURST_WINDOW_H = 48
MAX_FLAGGED = 10
N_ESTIMATORS = 200
NEW_ACCOUNT_DAYS = 30

# Absolute thresholds for a reason to be shown -- never relative to the product.
REASON_RULES = {
    "duplicate": (lambda v: v >= math.log1p(1), "same text as another review"),
    "gibberish": (lambda v: v >= 0.3, "contains words that are not words"),
    "mismatch": (lambda v: v >= 0.6, None),        # text built per review, see _why
    "fabrication": (lambda v: v >= 0.5, "matches a known fake-review pattern"),
    "new_account": (lambda v: v >= 1.0, f"posted from an account under {NEW_ACCOUNT_DAYS} days old"),
    "shouting": (lambda v: v >= 0.6, "written mostly in capitals"),
    # per word: one "!!!" in a 40-word review is emphasis, not shouting
    "exclaim": (lambda v: v >= 0.15, "many exclamation marks"),
    "burst": (lambda v: v >= math.log1p(10), None),  # text built per review
}
FEATURE_NAMES = list(REASON_RULES)
# Problems a person can check directly: shown even when the forest does not
# isolate the review (live 2026-09-26: "lihvffrth Good" was not an outlier
# among short 5-star reviews, but its gibberish is plain to see). The forest
# still orders what is shown.
STRONG_REASONS = ("duplicate", "gibberish", "mismatch", "fabrication")

_VOWELS = set("aeiouy")
_WORD = re.compile(r"[A-Za-z]{4,}")
_CONSONANT_RUN = re.compile(r"[^aeiouy\W\d_]{5,}", re.I)
_NORM = re.compile(r"[\W_]+")
DUPLICATE_MIN_WORDS = 5   # "Good product" from many buyers is normal, not copying


def _gibberish_share(text: str) -> Optional[float]:
    words = _WORD.findall(text or "")
    if not words:
        return None
    bad = sum(1 for w in words if not (set(w.lower()) & _VOWELS) or _CONSONANT_RUN.search(w))
    return bad / len(words)


def _site(source: str) -> str:
    return "shop" if source in ("amazon", "flipkart") else "youtube" if source.startswith("youtube") else source


def _features(units: Sequence) -> dict[str, list[Optional[float]]]:
    import bisect
    from collections import Counter

    times: dict[str, list[float]] = {}
    for u in units:
        ts = getattr(u, "timestamp", None)
        if ts is not None and not getattr(u, "timestamp_inherited", False):
            times.setdefault(u.source, []).append(ts.timestamp())
    for v in times.values():
        v.sort()

    norm = [_NORM.sub(" ", (getattr(u, "text", "") or "").lower()).strip() for u in units]
    counts = Counter(n for n in norm if len(n.split()) >= DUPLICATE_MIN_WORDS)

    cols: dict[str, list[Optional[float]]] = {k: [] for k in FEATURE_NAMES}
    for u, n in zip(units, norm):
        text = getattr(u, "text", "") or ""
        ts = getattr(u, "timestamp", None)
        # Store reviews only: comments under a video or post arrive in a burst
        # by nature (live 2026-09-26: "posted within 2 days of 20 other
        # reviews" was every YouTube comment on a launch video).
        if _site(u.source) == "shop" and ts is not None and not getattr(u, "timestamp_inherited", False):
            arr, t, w = times[u.source], ts.timestamp(), BURST_WINDOW_H * 3600
            k = bisect.bisect_right(arr, t + w) - bisect.bisect_left(arr, t - w) - 1
            cols["burst"].append(math.log1p(max(k, 0)))
        else:
            cols["burst"].append(None)
        cols["duplicate"].append(math.log1p(counts[n] - 1) if counts.get(n, 0) > 1 else 0.0)
        cols["gibberish"].append(_gibberish_share(text))

        r = getattr(u, "rating", None)
        sc = getattr(u, "sentiment_scores", None) or {}
        if r is None or not sc:
            cols["mismatch"].append(None)
        elif r >= 4:
            cols["mismatch"].append(float(sc.get("negative", 0.0)))
        elif r <= 2:
            cols["mismatch"].append(float(sc.get("positive", 0.0)))
        else:
            cols["mismatch"].append(0.0)

        cols["fabrication"].append(getattr(u, "fabrication_prob", None))
        age = getattr(u, "account_age_days", None)
        cols["new_account"].append(None if age is None else (1.0 if age < NEW_ACCOUNT_DAYS else 0.0))
        letters = [c for c in text if c.isalpha()]
        cols["shouting"].append(sum(c.isupper() for c in letters) / len(letters) if len(letters) >= 12 else 0.0)
        n_excl = text.count("!")
        cols["exclaim"].append(n_excl / max(len(text.split()), 1) if n_excl >= 3 else 0.0)
    return cols


def _why(values: dict, unit) -> list[str]:
    """Reasons that hold on their own absolute threshold, strongest first."""
    out = []
    for name, (holds, label) in REASON_RULES.items():
        v = values.get(name)
        if v is None or not holds(v):
            continue
        if name == "mismatch":
            r = getattr(unit, "rating", None)
            label = (f"{r:g}-star rating but the text reads negative" if r and r >= 4
                     else f"{r:g}-star rating but the text reads positive")
        elif name == "burst":
            label = f"posted within 2 days of {round(math.expm1(v))} other reviews"
        out.append(label)
    return out


def _matrix(cols: dict[str, list[Optional[float]]]):
    import numpy as np

    names, columns = [], []
    for name, vals in cols.items():
        present = [v for v in vals if v is not None]
        if not present or len(set(present)) < 2:
            continue  # all missing, or constant: carries no information
        med = float(np.median(present))
        columns.append([med if v is None else float(v) for v in vals])
        names.append(name)
    if not columns:
        return names, None
    X = np.asarray(columns, dtype="float64").T
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    return names, (X - mu) / sd


def _spearman(a: Sequence[float], b: Sequence[float]) -> Optional[float]:
    if len(a) < 5 or len(set(a)) < 2 or len(set(b)) < 2:
        return None  # undefined for a constant input
    from scipy.stats import spearmanr

    rho = spearmanr(a, b).statistic
    return None if rho is None or math.isnan(rho) else round(float(rho), 3)


def score_anomalies(units: Sequence, seed: int = 0) -> dict:
    """
    {"available", "reason", "n_units", "n_flagged", "features_used",
     "flagged": [{"index", "source", "text", "score", "why"}], "agreement"}

    `score` is in [0, 1], higher = more unusual (rank of the forest's
    anomaly score within the review's own site). See WHY A REVIEW IS SHOWN.
    """
    units = [u for u in units if getattr(u, "text", None)]
    if len(units) < MIN_UNITS:
        return {"available": False, "n_units": len(units), "n_flagged": 0,
                "reason": f"Needs at least {MIN_UNITS} reviews; this product has {len(units)}.",
                "features_used": [], "flagged": [], "agreement": None}

    from sklearn.ensemble import IsolationForest

    cols = _features(units)
    raw = [None] * len(units)
    rank = [0.0] * len(units)
    outlier = [False] * len(units)
    used: set[str] = set()
    groups: dict[str, list[int]] = {}
    for i, u in enumerate(units):
        groups.setdefault(_site(u.source), []).append(i)
    checked = 0
    for idxs in groups.values():
        if len(idxs) < MIN_GROUP:
            continue
        checked += len(idxs)
        names, X = _matrix({k: [v[i] for i in idxs] for k, v in cols.items()})
        if X is None or len(names) < 2:
            continue  # nothing varies: no review on this site stands out
        used.update(names)
        forest = IsolationForest(n_estimators=N_ESTIMATORS, contamination="auto",
                                 random_state=seed).fit(X)
        scores = (-forest.score_samples(X)).tolist()
        decision = forest.decision_function(X).tolist()
        order = sorted(range(len(idxs)), key=lambda j: scores[j])
        for pos, j in enumerate(order):
            rank[idxs[j]] = pos / max(len(idxs) - 1, 1)
        for j, i in enumerate(idxs):
            raw[i], outlier[i] = scores[j], decision[j] < 0

    # Every review is checked against STRONG_REASONS -- they need no forest,
    # so a site with too few reviews for one (10 Amazon.in reviews on a live
    # Galaxy A35, holding "lihvffrth Good") is still covered. Forest-scored
    # reviews come first, most unusual first.
    flagged = []
    for i in sorted(range(len(units)), key=lambda i: (raw[i] is None, -rank[i])):
        if len(flagged) >= MAX_FLAGGED:
            break
        values = {k: cols[k][i] for k in cols}
        why = _why(values, units[i])
        strong = any(values.get(k) is not None and REASON_RULES[k][0](values[k]) for k in STRONG_REASONS)
        if not why or not (outlier[i] or strong):
            continue  # isolated for no reason a person could check, or not unusual at all
        u = units[i]
        flagged.append({"index": i, "source": u.source, "text": u.text[:300],
                        "score": round(rank[i], 3), "why": why})

    phis = [(raw[i], units[i].fabrication_prob) for i in range(len(units))
            if raw[i] is not None and getattr(units[i], "fabrication_prob", None) is not None]
    agreement = None
    if phis:
        rho = _spearman([p[0] for p in phis], [p[1] for p in phis])
        agreement = {"with": "heuristic fabrication score", "spearman": rho, "n": len(phis)}

    return {"available": True, "reason": None, "n_units": len(units),
            "n_flagged": len(flagged), "features_used": sorted(used | {"strong rules"}),
            "flagged": flagged, "agreement": agreement}
