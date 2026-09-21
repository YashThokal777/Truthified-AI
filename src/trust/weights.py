"""
Factor weights: entropy weighting, bounded, with f6 excluded.

Why weights are derived rather than chosen: "we set authenticity to 0.3 because
it felt most important" is indefensible. The entropy weight method (standard in
multi-criteria decision making) derives weights from how much each factor
actually discriminates between products:

    a factor that gives nearly the same value for every product cannot help you
    tell products apart, so it gets a small weight. A factor that spreads
    products out is doing work, so it gets a big weight.

Two things the method does NOT do, both of which are managed here:

  1. It measures SPREAD, not IMPORTANCE. It has no idea what "trust" means, so a
     noisy factor gets a high weight. Hence W_FLOOR / W_CEIL.
  2. On realistic data the divergences d_j come out tiny and close together
     (0.0006 to 0.0094), so raw weights swing 16x on fourth-decimal differences
     in entropy. Hence the bounded projection.

And the trap that motivated the design -- see EXCLUDE_F6_RATIONALE below.
"""

from __future__ import annotations

import math

import numpy as np

from src.trust.constants import FACTOR_KEYS, W6_FIXED, W_CEIL, W_FLOOR

EXCLUDE_F6_RATIONALE = """
Entropy weighting over all SIX factors, computed on a realistic corpus:

  factor                        sd      entropy E    d = 1-E     raw w
  f1 Authenticity               0.092   0.998783     0.001217    0.052
  f2 Reviewer credibility       0.130   0.995921     0.004079    0.175
  f3 Sponsorship independence   0.073   0.999387     0.000613    0.026
  f4 Cross-platform agreement   0.171   0.994551     0.005449    0.234
  f5 Temporal consistency       0.117   0.998331     0.001669    0.072
  f6 Evidence sufficiency       0.203   0.990564     0.009436    0.441  <-- 44%

f6 takes 44% of the score and f3 gets 2.6%. Review counts vary across products
by orders of magnitude, so Evidence Sufficiency has by far the widest spread and
entropy weighting hands it the crown. The Trust Score would then mostly be
measuring HOW MANY REVIEWS EXIST -- which is not credibility at all. A product
with 400 fake reviews would outscore one with 40 honest ones.

The deeper point: f6 is not a credibility factor. It measures how much we know,
not how believable it is. Letting a variance-driven method set its weight is a
category error.

Fix: entropy-weight f1..f5 only, fix w6 = 0.12 by rubric, bound all final
weights to [0.10, 0.25].
"""

# Fitted weights, refitted 2026-09-09 on the real evaluation set.
#
# Superseded the v1.0 placeholders, which were computed on a SYNTHETIC
# 300-product corpus purely to demonstrate the mechanism and expose the f6
# trap, and were marked "NOT RESULTS" pending exactly this refit.
#
# Fitted by fit_weights() over the 72 products for which all six factors are
# computable, entropy-weighting f1..f5 with w6 held at W6_FIXED by rubric and
# every final weight projected onto [W_FLOOR, W_CEIL].
#
# What the refit did, and why. Reviewer Credibility falls from 0.25 to the
# floor: its spread across products is 0.021, the narrowest of the six, so it
# separates almost nothing. Temporal Consistency rises to the ceiling on a
# spread of 0.217. Human validation reached the same conclusion from the other
# direction, f2 correlating negatively and f5 among the two positives, so the
# variance-based and correlation-based readings agree.
DEFAULT_WEIGHTS = {
    "f1": 0.12666667,
    "f2": 0.12666667,
    "f3": 0.12666667,
    "f4": 0.2500,
    "f5": 0.2500,
    "f6": 0.1200,
}

EQUAL_WEIGHTS = {k: 1.0 / 6.0 for k in FACTOR_KEYS}  # baseline for E6


def entropy_weights(matrix: np.ndarray) -> np.ndarray:
    """
    Raw entropy weights for the columns of `matrix` (rows = products).

        q_ij = x_ij / sum_i x_ij
        E_j  = -(1/ln m) sum_i q_ij ln q_ij      in [0, 1]
        d_j  = 1 - E_j
        w_j  = d_j / sum_k d_k
    """
    X = np.asarray(matrix, dtype=float)
    if X.ndim != 2 or X.shape[0] < 2:
        raise ValueError("need at least 2 products to compute entropy weights")
    X = np.clip(X, 1e-9, None)  # zeros would make the log undefined
    Q = X / X.sum(axis=0, keepdims=True)
    E = -(Q * np.log(Q)).sum(axis=0) / math.log(X.shape[0])
    d = 1.0 - E
    if d.sum() <= 0:
        return np.full(X.shape[1], 1.0 / X.shape[1])
    return d / d.sum()


def fit_weights(
    factor_matrix: np.ndarray,
    w6: float = W6_FIXED,
    floor: float = W_FLOOR,
    ceil: float = W_CEIL,
) -> dict[str, float]:
    """
    Fit the production weight vector.

    `factor_matrix` is (n_products, 6). Column 5 (f6) is IGNORED -- see
    EXCLUDE_F6_RATIONALE. Entropy weights are computed over f1..f5 and then
    projected onto the box [floor, ceil] by iterative clip-and-renormalise, so
    every FINAL weight obeys the bounds.
    """
    X = np.asarray(factor_matrix, dtype=float)
    if X.shape[1] != 6:
        raise ValueError(f"expected 6 factor columns, got {X.shape[1]}")

    w = entropy_weights(X[:, :5])
    budget = 1.0 - w6
    lo, hi = floor / budget, ceil / budget  # bounds inside the 5-factor simplex
    for _ in range(200):
        w = np.clip(w, lo, hi)
        total = w.sum()
        if total <= 0:
            w = np.full(5, 1.0 / 5.0)
            break
        w = w / total

    final = np.concatenate([w * budget, [w6]])
    return {k: float(v) for k, v in zip(FACTOR_KEYS, final)}


def renormalise(weights: dict[str, float], available: list[str]) -> dict[str, float]:
    """
    Restrict the weight vector to the factors actually available and renormalise
    so it still sums to 1 (FR23), then TS = 100 * sum_{i in available} w'_i f_i.

    NOT the plain proportional rule. w6 is pinned and the rest share what is
    left, which is the whole point of the function:

        w'_6 = W6_FIXED                                     if f6 available
        w'_i = (1 - w'_6) * w_i / sum_{j != 6} w_j           for the others
        w'_i =              w_i / sum_j       w_j           if f6 is missing

    Do NOT impute a value for a missing factor instead. Imputing invents an
    observation; this honestly reports "we measured these five things".

    f6 IS HELD AT W6_FIXED, NOT RENORMALISED WITH THE REST (fixed 2026-08-02).
    Renormalising proportionally treated w6 as though it had been derived like
    the others, and it was not: EXCLUDE_F6_RATIONALE above fixes it at 0.12 by
    rubric precisely because entropy weighting hands it 44% and the score then
    mostly measures HOW MANY REVIEWS EXIST. Proportional renormalisation undid
    that decision quietly, every time any factor was missing:

        available                     f6 share
        all six                         12.0%
        no f4                           16.0%
        no f4, no f3 (or no f1)         19.3%
        f2,f5,f6 only                   24.0%

    (recomputed 2026-09-09 under the refitted weights; the pre-refit figures
    were 13.7 / 19.1 / 23.7). f4 is uncomputable for 240 of the 333 scored
    products and some factor drops for 261 of them, so proportional
    renormalisation would have scored most of the evaluation set with f6 at 16%
    or more rather than 12%. The fewer factors survive, the more the score
    drifts toward the one factor that is not about credibility at all -- the
    exact trap w6 was fixed to avoid, reappearing through the renormalisation
    path instead of the fitting path.

    So the rubric share is preserved and only the entropy-weighted factors share
    the remaining budget.
    """
    if not available:
        raise ValueError("no factors available")

    others = [k for k in available if k != "f6"]
    if not others:
        return {"f6": 1.0}  # nothing to share the budget with

    w6 = W6_FIXED if "f6" in available else 0.0
    budget = 1.0 - w6
    total = sum(weights[k] for k in others)
    if total <= 0:
        out = {k: budget / len(others) for k in others}
    else:
        out = {k: weights[k] / total * budget for k in others}
    if w6:
        out["f6"] = w6
    return {k: out[k] for k in available}


def sensitivity_perturbations(
    weights: dict[str, float], pct: float = 0.20
) -> list[tuple[str, str, dict[str, float]]]:
    """
    Generate the +/-pct single-weight perturbations for E7.

    Yields (factor_key, direction, perturbed_and_renormalised_weights).
    """
    out = []
    for key in FACTOR_KEYS:
        for direction, mult in (("up", 1.0 + pct), ("down", 1.0 - pct)):
            perturbed = dict(weights)
            perturbed[key] = weights[key] * mult
            total = sum(perturbed.values())
            out.append((key, direction, {k: v / total for k, v in perturbed.items()}))
    return out
