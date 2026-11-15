"""
Topicality: is this unit about THIS product at all?

WHY THIS EXISTS
    relevance.py asks "is this text an opinion about using a product" from
    surface patterns (video-address phrasing, bare questions, donation asks).
    It cannot see the failure the E5 annotators wrote down most often for the
    products the Trust Score over-rated:

        B071CMGRLL (silicone skins for a security camera): 62 credible
            "reddit" units, all from r/SkincareAddiction sunscreen threads
            that a search for "skins" pulled in.
        B084JBVY4S (Lego-style keycaps): r/legocirclejerk and a cartoon
            nostalgia video.
        B01LQF8B7G: "general Apple Watch discussion that almost never
            addresses this ID product".

    Every one of those units is a real, fluent, on-pattern opinion. It is just
    an opinion about something else, and v1 counted it at the highest source
    weight in the system (LAMBDA["reddit"] = 1.0).

WHAT IT MEASURES
    Cosine similarity between a unit's sentence embedding and the embedding of
    the product title, both from the multilingual MiniLM encoder the evidence
    assistant already loads (embeddings.embedder()). Two uses:

    1. THREAD-LEVEL HARD FILTER. Units are grouped by Reddit thread or YouTube
       video. A group whose MEAN similarity is below TAU_GROUP is off-topic as
       a whole and its units get irrelevance_prob = 1.0 (reason
       "off_topic_thread"), which credible_subset already drops. Averaging over
       the thread is what makes this usable: one short on-topic comment
       ("works great") is indistinguishable from an off-topic one, but thirty
       comments about sunscreen are not.

    2. UNIT-LEVEL SOFT WEIGHT. For conversational sources each surviving unit
       gets relevance_weight = P(about this product | similarity), a logistic
       curve. It scales how much the unit counts toward evidence sufficiency
       (score_v2.f6_usable_evidence); it never removes a unit. Marketplace
       reviews and creator transcripts are attached to the product by the
       platform or by the collector's video-relevance check, so they keep
       weight 1.0.

HOW THE THREE CONSTANTS WERE SET -- WITHOUT ANY HUMAN LABEL
    src/eval/e28_topicality.py builds its own ground truth from marketplace
    reviews: a review paired with its own listing title is on-topic by
    construction, the same review paired with a different product's title is
    off-topic by construction. Only products that appear in NEITHER human
    annotation set (E5, held-out E19) are used, so nothing here was tuned on a
    product a human rated. TAU_GROUP is the balanced-error-optimal cut on
    10-review group means; (A, B) are the logistic fit on single reviews. The
    values and their provenance live in topicality_calibration.json.

OPT-IN
    Nothing in the v1 scoring path calls this module. It runs only under
    src.trust.score_v2 (TRUTHIFIED_TRUST_MODEL=v2), so the E19 freeze on the
    production score is untouched.
"""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Optional, Sequence

CALIBRATION_PATH = Path(__file__).with_name("topicality_calibration.json")

# Sources whose units are attached to the product by search, not by the
# platform. Only these are filtered or down-weighted.
CONVERSATIONAL_SOURCES = ("reddit", "youtube")

# A group mean over fewer units than this is one or two comments' worth of
# noise, not a statement about the thread; such groups are never hard-filtered
# (their units still get the soft weight). Fixed before v2 was scored.
GROUP_MIN = 5

REASON = "off_topic_thread"
REASON_LABEL = "from a thread or video about something else"

_FALLBACK = {"tau_group": 0.225, "a": -1.2438, "b": 5.3659}

_VIDEO_ID_RE = re.compile(r"[?&]v=([\w-]+)")


def calibration() -> dict:
    """The fitted constants, or the documented fallback if the file is absent."""
    try:
        data = json.loads(CALIBRATION_PATH.read_text(encoding="utf-8"))
        return {k: float(data[k]) for k in ("tau_group", "a", "b")}
    except (OSError, KeyError, ValueError):
        return dict(_FALLBACK)


def group_key(unit) -> Optional[tuple]:
    """(source, thread-or-video id) for conversational units, else None."""
    source = getattr(unit, "source", None)
    if source not in CONVERSATIONAL_SOURCES:
        return None
    url = getattr(unit, "source_url", None) or ""
    if source == "youtube":
        m = _VIDEO_ID_RE.search(url)
        return (source, m.group(1) if m else url)
    # reddit: every comment carries its thread's permalink
    return (source, url.split("?")[0].rstrip("/"))


def relevance_probability(similarity: float, a: float, b: float) -> float:
    return 1.0 / (1.0 + math.exp(-(a + b * similarity)))


def similarities(units: Sequence, title: str, embed=None) -> Optional[list[float]]:
    """Cosine similarity of each unit's text to the title, or None when no
    embedder is available (the caller then leaves every unit untouched)."""
    if not title or not units:
        return None
    if embed is None:
        from src.intelligence.embeddings import embedder

        model = embedder()
        if model is None:
            return None
        embed = model.embed
    vecs = embed([title] + [(getattr(u, "text", "") or "")[:1000] for u in units])
    t = vecs[0]
    return [float(sum(x * y for x, y in zip(v, t))) for v in vecs[1:]]


def apply_topicality(units: Sequence, title: str, embed=None,
                     sims: Optional[Sequence[float]] = None,
                     tau_group: Optional[float] = None) -> dict:
    """
    Mark off-topic threads and set relevance_weight on every unit.

    Must run BEFORE relevance.apply_relevance_filter: that function never
    overwrites an existing irrelevance_prob, so a unit this marks stays marked.

    `sims` lets a caller that already holds the similarities (the evaluation
    scripts, which embed once and sweep thresholds) skip the encoder.

    Returns a small ledger; every unit ends with a relevance_weight in [0, 1].
    Units of a product with no title, or when no embedder is installed, all get
    weight 1.0 and nothing is filtered -- v2 then degrades to gating alone
    rather than guessing.
    """
    cal = calibration()
    tau = cal["tau_group"] if tau_group is None else tau_group
    units = list(units)
    if sims is None:
        sims = similarities(units, title, embed)
    if sims is None:
        for u in units:
            u.relevance_weight = 1.0
        return {"applied": False, "n_units": len(units), "n_off_topic_units": 0,
                "n_off_topic_groups": 0}

    groups: dict[tuple, list[int]] = defaultdict(list)
    for i, u in enumerate(units):
        key = group_key(u)
        if key is not None:
            groups[key].append(i)

    off_groups = 0
    off_units = 0
    off_idx: set[int] = set()
    for key, idx in groups.items():
        if len(idx) < GROUP_MIN:
            continue
        if sum(sims[i] for i in idx) / len(idx) < tau:
            off_groups += 1
            off_idx.update(idx)

    for i, u in enumerate(units):
        if i in off_idx:
            u.relevance_weight = 0.0
            if getattr(u, "irrelevance_prob", None) is None:
                u.irrelevance_prob = 1.0
                u.irrelevance_reason = REASON
                off_units += 1
        elif getattr(u, "source", None) in CONVERSATIONAL_SOURCES:
            u.relevance_weight = relevance_probability(sims[i], cal["a"], cal["b"])
        else:
            u.relevance_weight = 1.0

    return {"applied": True, "n_units": len(units), "n_off_topic_units": off_units,
            "n_off_topic_groups": off_groups, "tau_group": tau}
