"""
Two-level bootstrap confidence interval for the Trust Score.

Four rules, each fixing a specific defect in the previous implementation:

1. phi and sigma are computed ONCE, before the loop, and never redrawn inside it.
   The old code re-sampled a random placeholder fabrication probability on every
   iteration, so the interval measured the random number generator rather than
   the data.

2. Resampling is STRATIFIED BY SOURCE, preserving per-source counts. Unstratified
   resampling can produce a sample containing zero Reddit units, which leaves f4
   undefined and makes that iteration incomparable with the others. The source
   composition is a property of the evidence base, not something to resample.

3. One SHARED logit offset is drawn per iteration and applied to every unit.
   This is the level that matters, and the reason is worth understanding:

     design                              95% CI          width
     resample units only                 [73.2, 74.5]     1.32
     + independent per-unit noise         [73.0, 74.4]     1.45
     + shared calibration bias sd 0.25   [72.4, 74.9]     2.49
     + shared calibration bias sd 0.50   [70.8, 75.5]     4.71

   A 1.32-point interval on a model with F1 = 0.93 is not believable. Adding
   INDEPENDENT noise to each unit's phi barely helps -- averaging 140 independent
   errors cancels them, which is what averaging does. What does not cancel is a
   SYSTEMATIC error: if the model is globally slightly overconfident it is
   overconfident on all 140 units at once, and the bias passes straight through
   the average untouched.

4. Fixed seed. The same evidence must always produce the same interval.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Callable, Optional, Sequence

import numpy as np

from src.trust.constants import B_BOOT, SEED, SIGMA_CAL, SIGMA_SENT


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def shift_sentiment(scores: dict, delta: float) -> dict:
    """
    Apply a shared calibration offset to one unit's sentiment distribution.

    ADDED 2026-08-05, because level 2 had become INERT. It shifted only phi and
    sigma, and after f1 was disabled (E9b) and f3 was rebuilt on a declared flag
    rather than promo_prob (E12), BOTH ARE None ON EVERY UNIT. So the shared
    calibration bias -- the level this module's docstring calls the one that
    matters -- was multiplying an empty set, and every interval collapsed to the
    unit-resampling-only width the same docstring calls "not believable". Median
    CI across the corpus fell from 3.4 points to 0.44, which on a score whose
    corpus spread is 7.7 points claims ~18x more precision than the measurement
    has.

    Sentiment is now the corpus's only remaining per-unit MODEL output, and it
    has a measured calibration (E3a: ECE 0.0117), so it is the right thing to
    perturb.

    THE SHIFT IS ON THE DIRECTIONAL AXIS ONLY, matching how f4 consumes these
    scores. f4 marginalises neutral away and compares P(positive | expressed a
    valence), so a calibration error that matters to f4 is one that tilts
    positive against negative. Shifting all three bins jointly would move
    neutral mass that f4 has already decided to ignore, i.e. inject noise into
    a quantity no factor reads.
    """
    pos = float(scores.get("positive", 0.0))
    neg = float(scores.get("negative", 0.0))
    neu = float(scores.get("neutral", 0.0))
    directional = pos + neg
    if directional <= 0.0:
        return dict(scores)
    p = _sigmoid(_logit(np.array([pos / directional])) + delta)[0]
    return {"positive": p * directional, "neutral": neu,
            "negative": (1.0 - p) * directional}


class _ShiftedUnit:
    """
    A lightweight view over a unit with phi/sigma/sentiment replaced for one
    bootstrap iteration. Avoids mutating the real units, which would corrupt
    later iterations and any caller holding a reference.
    """

    __slots__ = ("_u", "fabrication_prob", "promo_prob", "sentiment_scores")

    def __init__(self, unit, phi: Optional[float], sigma: Optional[float],
                 sentiment: Optional[dict] = None):
        self._u = unit
        self.fabrication_prob = phi
        self.promo_prob = sigma
        self.sentiment_scores = sentiment

    def __getattr__(self, name):
        return getattr(self._u, name)


def bootstrap_confidence_interval(
    units: Sequence,
    score_fn: Callable[[Sequence], Optional[float]],
    n_iterations: int = B_BOOT,
    sigma_cal: float = SIGMA_CAL,
    sigma_sent: float = SIGMA_SENT,
    seed: int = SEED,
    percentiles: tuple[float, float] = (2.5, 97.5),
) -> Optional[tuple[float, float]]:
    """
    Percentile bootstrap interval.

    score_fn takes a list of units and returns the score, or None if the sample
    cannot be scored. Iterations returning None are skipped.

    Set sigma_cal = 0.0 to disable level 2 (useful for showing, in the report,
    how misleadingly narrow the unit-only interval is).
    """
    if not units:
        return None

    rng = np.random.default_rng(seed)

    strata: dict[str, list[int]] = defaultdict(list)
    for i, u in enumerate(units):
        strata[u.source].append(i)
    stratum_indices = [np.array(v) for v in strata.values()]

    # Level 0: point estimates, computed ONCE and never redrawn.
    phi0 = np.array(
        [
            np.nan if getattr(u, "fabrication_prob", None) is None else u.fabrication_prob
            for u in units
        ],
        dtype=float,
    )
    sig0 = np.array(
        [np.nan if getattr(u, "promo_prob", None) is None else u.promo_prob for u in units],
        dtype=float,
    )
    has_phi = ~np.isnan(phi0)
    has_sig = ~np.isnan(sig0)
    sent0 = [getattr(u, "sentiment_scores", None) for u in units]

    # If NOTHING model-derived is present, level 2 has nothing to act on and the
    # interval is unit-resampling only -- which this module's own docstring calls
    # not believable. That must be visible to the caller rather than silently
    # producing a narrow number, because a narrow interval reads as precision.
    calibration_reaches_something = bool(
        has_phi.any() or has_sig.any() or any(s for s in sent0))

    scores: list[float] = []
    for _ in range(n_iterations):
        # Level 1: stratified resampling of units, per-source counts preserved.
        idx = np.concatenate(
            [rng.choice(s, size=s.size, replace=True) for s in stratum_indices]
        )

        # Level 2: ONE shared calibration offset for the whole iteration,
        # applied to every MODEL-DERIVED quantity present -- phi, sigma AND
        # sentiment. Sentiment was missing here until 2026-08-05, which made
        # this whole level inert once f1 was disabled and f3 moved off
        # promo_prob; see shift_sentiment's docstring.
        if sigma_cal > 0 or sigma_sent > 0:
            delta = float(rng.normal(0.0, sigma_cal))
            phi = phi0[idx].copy()
            sig = sig0[idx].copy()
            m_phi = has_phi[idx]
            m_sig = has_sig[idx]
            if m_phi.any():
                phi[m_phi] = _sigmoid(_logit(phi[m_phi]) + delta)
            if m_sig.any():
                sig[m_sig] = _sigmoid(_logit(sig[m_sig]) + delta)
            # A SEPARATE offset, drawn from SIGMA_SENT, not from sigma_cal.
            # phi and sentiment are different models with separately measured
            # calibrations; sharing one sd would apply the fabrication model's
            # uncertainty to the sentiment model. Drawn independently because
            # nothing ties the two models' biases together.
            d_sent = float(rng.normal(0.0, sigma_sent))
            sent = [shift_sentiment(sent0[j], d_sent) if sent0[j] else None
                    for j in idx]
        else:
            phi = phi0[idx]
            sig = sig0[idx]
            sent = [sent0[j] for j in idx]

        sample = [
            _ShiftedUnit(
                units[j],
                None if np.isnan(phi[k]) else float(phi[k]),
                None if np.isnan(sig[k]) else float(sig[k]),
                sent[k],
            )
            for k, j in enumerate(idx)
        ]

        value = score_fn(sample)
        if value is not None:
            scores.append(value)

    if len(scores) < 2:
        return None
    lower, upper = np.percentile(np.array(scores), list(percentiles))
    return float(lower), float(upper)
