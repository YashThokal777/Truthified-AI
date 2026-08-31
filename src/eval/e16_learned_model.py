"""
E16 -- two experiments neither previously reported as a finding: does a
LEARNED (not hand-weighted, not grid-searched-with-a-floor) combination of
the reliable factors track human judgement better than the current score,
and does the score discriminate a coarser trust question even where it
cannot predict the fine-grained rating.

PRE-REGISTERED, STATED BEFORE THE NUMBERS

    16a. RIDGE REGRESSION on f2, f5, f6 -- the three factors available for
    ALL 50 rated products (f1 at n=22 and f4 at n=15 have real missingness
    a linear model cannot absorb without imputation, which restricting to
    the fully-observed three avoids rather than papers over). This is a
    genuinely different model family from E15's grid search: continuous,
    possibly-negative coefficients, an intercept, and L2 shrinkage instead
    of a hard floor per weight. Evaluated by NESTED leave-one-out CV: the
    regularisation strength (alpha) is chosen by an inner cross-validation
    on the 49 training products only, never by looking at the held-out
    one. A naive "pick alpha on all 50, then LOO the model" pipeline would
    leak the held-out product's information into the very alpha being
    evaluated against it -- this avoids that leak on purpose.

    SUCCESS for 16a: the out-of-fold interval must exclude BOTH zero and
    the CURRENT DEFAULT_WEIGHTS score restricted to the same three factors
    -- the identical bar E15 set for itself, not a looser one invented
    because E15 failed.

    16b. COARSER DISCRIMINATION. Split the 50 scored products into the
    human-rated bottom third and top third (dropping the middle third, the
    standard tercile-discrimination design -- keeping it would dilute a
    genuinely coarser question back into the fine-grained one E5 already
    answered). Mann-Whitney U on the Trust Score between those two groups
    -- not Spearman: a real, different, and looser question than "does the
    exact rank order match," decided before looking at which way it comes
    out.

    SUCCESS for 16b: p < 0.05, two-sided, AND the direction is that
    human-top-third products score higher on the Trust Score than
    human-bottom-third ones. Both conditions were fixed before running --
    a numerically "significant" separation in the WRONG direction is not a
    version of success, it is a different, worse finding, and is reported
    as such if it happens.

WHY NOT XGBOOST OR A DEEPER MODEL
    n=50, three to five real features. A model with materially more
    capacity than ridge regression does not have more signal to find here
    -- it has more ways to fit this specific 50-product sample and call it
    a pattern. E15's own grid search already showed the shape of that
    failure directly: in-sample fit 0.336, out-of-fold 0.187. A more
    flexible model without E15's W_FLOOR-style regularisation would be
    expected to widen that gap, not close it.

Run:  python -m src.eval.e16_learned_model
"""

from __future__ import annotations

import argparse
from typing import Optional

import numpy as np

from src.eval.score_annotation import (
    _spearman,
    bootstrap_ci,
    load_factors,
    load_ratings,
    load_trust_scores,
)
from src.trust.constants import SEED
from src.trust.weights import DEFAULT_WEIGHTS, renormalise

FULLY_OBSERVED_KEYS = ("f2", "f5", "f6")
ALPHA_GRID = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)


def _build_full_matrix(mean_human: dict[str, float], factors: dict[str, dict]):
    """Products with ALL of f2, f5, f6 present -- no NaN, no imputation."""
    pids, y, rows = [], [], []
    for pid, rating in sorted(mean_human.items()):
        f = factors.get(pid)
        if not f:
            continue
        vals = [f.get(k) for k in FULLY_OBSERVED_KEYS]
        if any(v is None for v in vals):
            continue
        pids.append(pid)
        y.append(rating)
        rows.append([float(v) for v in vals])
    return pids, np.asarray(y, float), np.asarray(rows, float)


def _fit_ridge_predict(X_train, y_train, X_test, alpha: float) -> float:
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(X_train)
    model = Ridge(alpha=alpha, random_state=SEED)
    model.fit(scaler.transform(X_train), y_train)
    return float(model.predict(scaler.transform(X_test))[0])


def _inner_cv_best_alpha(X: np.ndarray, y: np.ndarray, grid=ALPHA_GRID) -> float:
    """Leave-one-out on the TRAINING fold only -- selecting alpha here
    never sees the outer fold's held-out product."""
    n = len(y)
    best_alpha, best_rho = grid[0], -np.inf
    for alpha in grid:
        preds = np.empty(n)
        for i in range(n):
            keep = np.ones(n, dtype=bool)
            keep[i] = False
            preds[i] = _fit_ridge_predict(X[keep], y[keep], X[i:i + 1], alpha)
        rho = _spearman(y, preds)
        if rho == rho and rho > best_rho:
            best_alpha, best_rho = alpha, rho
    return best_alpha


def nested_loo_ridge(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Outer leave-one-out. For each held-out product, alpha is chosen by
    an INNER leave-one-out over the other 49 only, then the model is
    refit on all 49 at that alpha and used once, on the product neither
    the fit nor the alpha selection ever saw."""
    n = len(y)
    oof = np.empty(n)
    for i in range(n):
        keep = np.ones(n, dtype=bool)
        keep[i] = False
        alpha = _inner_cv_best_alpha(X[keep], y[keep])
        oof[i] = _fit_ridge_predict(X[keep], y[keep], X[i:i + 1], alpha)
    return oof


def run_16a(pids, y, X) -> dict:
    baseline_w = renormalise(DEFAULT_WEIGHTS, list(FULLY_OBSERVED_KEYS))
    baseline_pred = np.array([
        100.0 * sum(baseline_w[k] * X[i, j] for j, k in enumerate(FULLY_OBSERVED_KEYS))
        for i in range(len(pids))
    ])
    baseline_rho = _spearman(y, baseline_pred)
    b_lo, b_hi = bootstrap_ci(lambda idx: _spearman(y[idx], baseline_pred[idx]), len(y))

    oof = nested_loo_ridge(X, y)
    oof_rho = _spearman(y, oof)
    o_lo, o_hi = bootstrap_ci(lambda idx: _spearman(y[idx], oof[idx]), len(y))

    passed = bool(o_lo > 0 and o_lo > baseline_rho)
    return {
        "n": len(pids), "baseline_rho": baseline_rho, "baseline_ci": [b_lo, b_hi],
        "oof_rho": oof_rho, "oof_ci": [o_lo, o_hi], "passed": passed,
    }


def run_16b(pids_all, trust: dict[str, float], mean_human: dict[str, float]) -> dict:
    from scipy.stats import mannwhitneyu

    scored = [(pid, mean_human[pid], trust[pid]) for pid in pids_all if pid in trust]
    scored.sort(key=lambda t: t[1])  # by human rating ascending
    n = len(scored)
    third = n // 3
    bottom = scored[:third]
    top = scored[-third:]

    bottom_scores = np.array([t for _, _, t in bottom])
    top_scores = np.array([t for _, _, t in top])
    stat, p = mannwhitneyu(top_scores, bottom_scores, alternative="two-sided")
    right_direction = bool(np.median(top_scores) > np.median(bottom_scores))
    passed = bool(p < 0.05 and right_direction)
    return {
        "n_total_scored": n, "n_per_group": third,
        "bottom_human_range": [bottom[0][1], bottom[-1][1]],
        "top_human_range": [top[0][1], top[-1][1]],
        "median_trust_bottom_group": float(np.median(bottom_scores)),
        "median_trust_top_group": float(np.median(top_scores)),
        "right_direction": right_direction,
        "mannwhitney_u": float(stat), "p_value": float(p), "passed": passed,
    }


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.parse_args(argv)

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
    trust = load_trust_scores()

    print("=" * 70)
    print("E16a  A LEARNED (RIDGE) COMBINATION OF f2+f5+f6 -- NESTED LOO-CV")
    print("=" * 70)
    pids, y, X = _build_full_matrix(mean_human, factors)
    print(f"\n  products with f2, f5 AND f6 all present: {len(pids)}")
    r = run_16a(pids, y, X)
    print(f"  baseline (current weights, f2+f5+f6 only)  rho {r['baseline_rho']:+.4f}"
          f"   95% CI [{r['baseline_ci'][0]:+.4f}, {r['baseline_ci'][1]:+.4f}]")
    print(f"  ridge, nested LOO-CV                        rho {r['oof_rho']:+.4f}"
          f"   95% CI [{r['oof_ci'][0]:+.4f}, {r['oof_ci'][1]:+.4f}]")
    print(f"\n  PRE-REGISTERED BAR: out-of-fold CI lower bound must exceed BOTH")
    print(f"  zero and the baseline point estimate ({r['baseline_rho']:+.4f})")
    print(f"  VERDICT: {'PASS' if r['passed'] else 'FAIL'}")

    print("\n" + "=" * 70)
    print("E16b  DOES THE TRUST SCORE SEPARATE TOP-THIRD FROM BOTTOM-THIRD?")
    print("=" * 70)
    r2 = run_16b(list(mean_human), trust, mean_human)
    print(f"\n  n={r2['n_total_scored']} scored products, "
          f"{r2['n_per_group']} per tercile group")
    print(f"  bottom third human rating range: {r2['bottom_human_range']}")
    print(f"  top third human rating range:    {r2['top_human_range']}")
    print(f"  median Trust Score, bottom group: {r2['median_trust_bottom_group']:.1f}")
    print(f"  median Trust Score, top group:    {r2['median_trust_top_group']:.1f}")
    print(f"  Mann-Whitney U={r2['mannwhitney_u']:.1f}  p={r2['p_value']:.4f}")
    print(f"  direction: {'top group scores HIGHER (expected)' if r2['right_direction'] else 'top group scores LOWER (backwards)'}")
    print(f"\n  PRE-REGISTERED BAR: p < 0.05 AND top-group median > bottom-group median")
    print(f"  VERDICT: {'PASS' if r2['passed'] else 'FAIL'}")

    import json
    from pathlib import Path
    out = Path(__file__).resolve().parents[2] / "data" / "eval" / "e16_learned_model.json"
    out.write_text(json.dumps({"e16a": r, "e16b": r2}, indent=2), encoding="utf-8")
    print(f"\n  written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
