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

from src.trust.constants import B_BOOT, SEED, SIGMA_CAL


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


class _ShiftedUnit:
    """
    A lightweight view over a unit with phi/sigma replaced for one bootstrap
    iteration. Avoids mutating the real units, which would corrupt later
    iterations and any caller holding a reference.
    """

    __slots__ = ("_u", "fabrication_prob", "promo_prob")

    def __init__(self, unit, phi: Optional[float], sigma: Optional[float]):
        self._u = unit
        self.fabrication_prob = phi
        self.promo_prob = sigma

    def __getattr__(self, name):
        return getattr(self._u, name)


def bootstrap_confidence_interval(
    units: Sequence,
    score_fn: Callable[[Sequence], Optional[float]],
    n_iterations: int = B_BOOT,
    sigma_cal: float = SIGMA_CAL,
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

    scores: list[float] = []
    for _ in range(n_iterations):
        # Level 1: stratified resampling of units, per-source counts preserved.
        idx = np.concatenate(
            [rng.choice(s, size=s.size, replace=True) for s in stratum_indices]
        )

        # Level 2: ONE shared calibration offset for the whole iteration.
        if sigma_cal > 0:
            delta = float(rng.normal(0.0, sigma_cal))
            phi = phi0[idx].copy()
            sig = sig0[idx].copy()
            m_phi = has_phi[idx]
            m_sig = has_sig[idx]
            if m_phi.any():
                phi[m_phi] = _sigmoid(_logit(phi[m_phi]) + delta)
            if m_sig.any():
                sig[m_sig] = _sigmoid(_logit(sig[m_sig]) + delta)
        else:
            phi = phi0[idx]
            sig = sig0[idx]

        sample = [
            _ShiftedUnit(
                units[j],
                None if np.isnan(phi[k]) else float(phi[k]),
                None if np.isnan(sig[k]) else float(sig[k]),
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
