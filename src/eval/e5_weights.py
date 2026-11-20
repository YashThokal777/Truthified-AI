"""
E15 -- do the factor weights survive contact with human judgement?

THE QUESTION
    DEFAULT_WEIGHTS were fitted on a SYNTHETIC 300-product corpus, purely to
    demonstrate the mechanism and expose the f6 trap. They have never been
    checked against a human target, because until E5 there was no human target.
    There is one now: 60 products rated by three annotators at alpha 0.648.

    E5's headline is that the Trust Score does NOT track those ratings
    (spearman -0.110, 95% CI [-0.413, +0.221], n=50). But three of the four
    available factors lean the RIGHT way individually --

        f6 +0.271    f5 +0.255    f2 +0.180    f4 -0.196 (n=15)

    -- which points at the weighting rather than the measurements. f4 carries
    0.25, the joint-highest weight, and pulls against the other three.

PRE-REGISTERED, AND STATED BEFORE THE NUMBERS
    1. BASELINE: the current weights, scored by Spearman against mean human
       rating. This is the primary result and needs no fitting.
    2. REFIT: search the weight simplex for the allocation that best matches
       human judgement, evaluated by LEAVE-ONE-OUT CROSS-VALIDATION -- fit on
       49 products, predict the held-out one, repeat, correlate the 50
       out-of-fold predictions.
    3. SUCCESS = the out-of-fold estimate beats the baseline with a bootstrap
       interval that EXCLUDES the baseline. Anything else and the current
       weights stand and the null is reported.
    4. The IN-SAMPLE fit is computed and printed too, precisely so the gap
       between it and the out-of-fold number is visible. On 50 products with
       four factors that gap is the whole story, and reporting only the
       in-sample figure is how a refit gets talked into having worked.

WHY THIS IS EXPECTED TO FAIL, AND WHY IT IS STILL WORTH RUNNING
    50 products, and f4 is available on 15 of them. That is very little data
    for even four free parameters. The honest outcome is most likely "no
    weighting beats the synthetic one out-of-fold", and that IS a result: it
    says the score's problem is not a tuning problem. Running it under CV and
    reporting the null is stronger than either refitting in-sample or declining
    to look.

THE BOUNDS ARE KEPT, AND THAT IS A DECISION
    W_FLOOR = 0.10 stops any factor being switched off entirely, which on 50
    products is exactly what an unconstrained fit would do to f4 -- and
    "the best weights are the ones that delete the factor with the least data"
    is an overfitting artefact, not a finding. The floor makes the search
    answer a narrower and more honest question: within the design's own
    constraints, is there a better allocation?

Run:  python -m src.eval.e5_weights
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import Optional

import numpy as np

from src.eval.score_annotation import (
    _spearman,
    bootstrap_ci,
    load_factors,
    load_ratings,
    load_trust_scores,
)
from src.trust.constants import SEED, W_FLOOR
from src.trust.weights import DEFAULT_WEIGHTS

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
OUT = DATA_DIR / "eval" / "e5_weights.json"

# Factors that vary on the annotated sample. f1 WAS excluded here because f1
# was closed (E14) -- stale as of 2026-08-27, see score_corpus.py's own
# staleness note: heuristic_fabrication has been live since 2026-08-20 and
# this script simply was not re-run against it until now. Re-checked live:
# score_annotation's STEP 2c reports f1 at n=22, rho=+0.031, genuinely
# variable (not constant), so it belongs in the fit. f3 stays excluded --
# still "constant over these products -- no rank order to correlate" per
# that same re-run, unchanged by anything f1 or f4 touched.
FIT_KEYS = ("f1", "f2", "f4", "f5", "f6")
GRID_STEP = 0.05


def build_matrix(mean_human: dict[str, float], factors: dict[str, dict]):
    """(products, human ratings, factor matrix with NaN for absent factors)."""
    pids, y, rows = [], [], []
    for pid, rating in sorted(mean_human.items()):
        f = factors.get(pid)
        if not f:
            continue
        vals = [f.get(k) for k in FIT_KEYS]
        # A product needs at least two factors for a weighted mean to mean
        # anything; below that the "score" is one factor wearing a weight.
        if sum(v is not None for v in vals) < 2:
            continue
        pids.append(pid)
        y.append(rating)
        rows.append([np.nan if v is None else float(v) for v in vals])
    return pids, np.asarray(y, float), np.asarray(rows, float)


def score_with(weights: np.ndarray, X: np.ndarray) -> np.ndarray:
    """
    Weighted mean over the factors PRESENT for each product, renormalised.

    Same rule score.py uses: an absent factor is dropped and the remaining
    weights are renormalised, rather than treated as a zero.
    """
    W = np.where(np.isnan(X), 0.0, weights[None, :])
    V = np.nan_to_num(X, nan=0.0)
    denom = W.sum(axis=1)
    denom[denom == 0] = np.nan
    return 100.0 * (W * V).sum(axis=1) / denom


def candidate_weights(step: float = GRID_STEP, floor: float = W_FLOOR):
    """Every allocation on the simplex at `step`, with each weight >= floor."""
    n = len(FIT_KEYS)
    ticks = int(round(1.0 / step))
    lo = int(round(floor / step))
    out = []
    for combo in itertools.product(range(lo, ticks + 1), repeat=n - 1):
        rest = ticks - sum(combo)
        if rest < lo:
            continue
        w = np.array([*combo, rest], dtype=float) * step
        out.append(w)
    return out


def best_weights(y: np.ndarray, X: np.ndarray, grid) -> tuple[np.ndarray, float]:
    best, best_rho = None, -np.inf
    for w in grid:
        rho = _spearman(y, score_with(w, X))
        if rho == rho and rho > best_rho:
            best, best_rho = w, rho
    return best, best_rho


def loo_cv(y: np.ndarray, X: np.ndarray, grid) -> np.ndarray:
    """Out-of-fold predictions: for each product, fit on the other n-1
    (57 on the current 58-product set).

    If every fold picks the same grid point as the full-data fit, the
    out-of-fold predictions ARE the in-sample ones and the two rho values
    come out identical -- which is what happened on 2026-09-15 (0.7622 for
    both, so every fold evidently kept the full fit's f6 = 0.50, f5 = 0.20,
    rest at the 0.10 floor). A stable optimum, not a leak -- but the
    "held-out" gain is mostly f6; see refit_oof_vs_f6_alone in
    data/eval/e17_paired_bootstrap.json."""
    oof = np.empty(len(y))
    for i in range(len(y)):
        keep = np.ones(len(y), dtype=bool)
        keep[i] = False
        w, _ = best_weights(y[keep], X[keep], grid)
        if w is None:
            oof[i] = np.nan
            continue
        oof[i] = score_with(w, X[i:i + 1])[0]
    return oof


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--step", type=float, default=GRID_STEP)
    args = ap.parse_args()

    ratings = load_ratings()
    if len(ratings) < 2:
        print("  Need all three annotators. Run score_annotation first.")
        return 1
    per_unit: dict[str, list] = {}
    for per_annotator in ratings.values():
        for pid, v in per_annotator.items():
            per_unit.setdefault(pid, []).append(v)
    mean_human = {p: float(np.mean(v)) for p, v in per_unit.items()
                  if len(v) == len(ratings)}

    factors = load_factors()
    pids, y, X = build_matrix(mean_human, factors)
    trust = load_trust_scores()

    print("=" * 70)
    print("E15  DO THE WEIGHTS SURVIVE CONTACT WITH HUMAN JUDGEMENT?")
    print("=" * 70)
    print(f"\n  products with a human rating and >= 2 factors : {len(pids)}")
    for i, k in enumerate(FIT_KEYS):
        print(f"    {k} available on {int((~np.isnan(X[:, i])).sum()):>3}")

    # ---------------------------------------------------------- baseline
    base_w = np.array([DEFAULT_WEIGHTS[k] for k in FIT_KEYS], dtype=float)
    base_pred = score_with(base_w, X)
    base_rho = _spearman(y, base_pred)
    lo, hi = bootstrap_ci(lambda idx: _spearman(y[idx], base_pred[idx]), len(y))
    print(f"\n  BASELINE -- current DEFAULT_WEIGHTS (fitted on SYNTHETIC data)")
    print(f"    weights {dict(zip(FIT_KEYS, base_w.round(4)))}")
    print(f"    spearman vs human  {base_rho:+.4f}   95% CI [{lo:+.4f}, {hi:+.4f}]")

    # THE BASELINE ABOVE IS NOT THE SHIPPED SCORE, and conflating them would be
    # a serious misreading. It is the default weights over FIT_KEYS only, which
    # is the right comparison for the refit (same factor set, same rule) but
    # excludes f3 -- and f3 turns out to matter enormously. Both are printed.
    shipped = [(mean_human[p], trust[p]) for p in pids if p in trust]
    if len(shipped) >= 3:
        r = _spearman([a for a, _ in shipped], [b for _, b in shipped])
        print(f"    SHIPPED score (includes f3), n={len(shipped)}:  {r:+.4f}")
        print(f"    ^ the difference from the line above is f3 alone.")

    # ------------------------------------------------------- EXPLORATORY
    # Which factor SUBSET tracks human judgement? Reported as exploratory and
    # NOT as a result: four subsets were compared after seeing the data, so the
    # interval on the best of them is optimistic by an unquantified amount.
    # Confirming it needs a pre-registered test on products these annotators
    # have not seen, which do not exist yet.
    print(f"\n  EXPLORATORY -- factor subsets (NOT pre-registered, see caveat)")
    from src.trust.weights import renormalise
    for keys in (("f2", "f3", "f4", "f5", "f6"), ("f2", "f4", "f5", "f6"),
                 ("f2", "f3", "f5", "f6"), ("f2", "f5", "f6")):
        vals = []
        for pid in pids:
            f = {k: factors[pid][k] for k in keys
                 if factors[pid].get(k) is not None}
            if not f:
                vals.append(np.nan)
                continue
            w = renormalise(DEFAULT_WEIGHTS, list(f))
            vals.append(100.0 * sum(w[k] * f[k] for k in f))
        v = np.asarray(vals, float)
        m = ~np.isnan(v)
        rho = _spearman(y[m], v[m])
        slo, shi = bootstrap_ci(
            lambda idx, yy=y[m], vv=v[m]: _spearman(yy[idx], vv[idx]), int(m.sum()))
        star = " *" if slo > 0 else ""
        print(f"    {'+'.join(keys):<22} {rho:+.4f}  CI [{slo:+.4f}, {shi:+.4f}]{star}")
    print("    * interval excludes zero. FOUR subsets were compared after")
    print("    seeing the data -- treat the best as a hypothesis, not a finding.")

    grid = candidate_weights(step=args.step)
    print(f"\n  search space: {len(grid):,} allocations "
          f"(step {args.step}, floor {W_FLOOR})")

    # ------------------------------------------------------- in-sample fit
    w_in, rho_in = best_weights(y, X, grid)
    print(f"\n  IN-SAMPLE BEST (reported so the overfit is visible, NOT a result)")
    print(f"    weights {dict(zip(FIT_KEYS, w_in.round(4)))}")
    print(f"    spearman {rho_in:+.4f}")

    # ------------------------------------------------ leave-one-out CV
    oof = loo_cv(y, X, grid)
    ok = ~np.isnan(oof)
    cv_rho = _spearman(y[ok], oof[ok])
    cv_lo, cv_hi = bootstrap_ci(
        lambda idx: _spearman(y[ok][idx], oof[ok][idx]), int(ok.sum()))
    print(f"\n  OUT-OF-FOLD (leave-one-out, n={int(ok.sum())})  <- THE HONEST NUMBER")
    print(f"    spearman {cv_rho:+.4f}   95% CI [{cv_lo:+.4f}, {cv_hi:+.4f}]")

    passed = bool(cv_lo > base_rho)
    print(f"\n  PRE-REGISTERED BAR: out-of-fold interval must EXCLUDE the")
    print(f"  baseline {base_rho:+.4f}")
    print(f"  VERDICT: {'PASS -- refit beats the synthetic weights' if passed else 'FAIL -- the current weights stand'}")
    if not passed:
        print("\n    No allocation of the available factors reliably matches human")
        print("    judgement better than weights fitted on synthetic data. The")
        print("    gap between the in-sample and out-of-fold numbers")
        print(f"    ({rho_in:+.4f} vs {cv_rho:+.4f}) is what 50 products with four")
        print("    free parameters buys you, and it is why the CV was")
        print("    pre-registered rather than added afterwards.")
        print("\n    Read this as: the score's problem is NOT a tuning problem.")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "n_products": len(pids), "fit_keys": list(FIT_KEYS),
        "baseline_weights": dict(zip(FIT_KEYS, base_w.tolist())),
        "baseline_spearman": base_rho, "baseline_ci": [lo, hi],
        "in_sample_weights": dict(zip(FIT_KEYS, w_in.tolist())),
        "in_sample_spearman": rho_in,
        "oof_spearman": cv_rho, "oof_ci": [cv_lo, cv_hi],
        "passed": passed,
    }, indent=2), encoding="utf-8")
    print(f"\n  written to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
