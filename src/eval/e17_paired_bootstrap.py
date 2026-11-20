"""
E17 -- paired bootstrap on differences between correlated correlations.

WHY THIS EXISTS
    The paper's stated significance rule (Section IV-A) is: declare a
    difference only when two bootstrap confidence intervals do not overlap.
    But the weight-refit test (Algorithm 2 / e5_weights.py) instead compares
    the out-of-fold interval's LOWER bound against the baseline's POINT
    ESTIMATE -- a different, weaker criterion. A reviewer caught this.

    The correct fix for "does A beat B against the same human target" is not
    two separate intervals eyeballed for overlap; it is ONE bootstrap on the
    DIFFERENCE, resampling products (not annotators, not independently per
    side) and computing both correlations on the SAME resampled products each
    time. That preserves the pairing -- A and B are scored against the same
    human judgements on the same products -- and gives a direct interval on
    Delta rho = rho(A, human) - rho(B, human) whose exclusion of zero is
    the actual claim being made.

COMPARISONS RUN, EACH PRE-SPECIFIED BEFORE LOOKING AT THE OUTPUT
    1. Weight-refit (out-of-fold) vs the five-factor baseline it is compared
       against in the paper (Section IV-D's own test, redone properly).
    2. Trust Score (shipped, six factors) vs the star rating -- the
       "comparison of record" the paper calls undecided.
    3. Trust Score vs review count.
    4. Trust Score vs Evidence Sufficiency (f6) alone -- does the composite
       beat its own strongest single factor?
    5. Weight-refit (out-of-fold) vs f6 alone -- the refit concentrates
       weight on f6 (Section IV-D warns about this); does it actually beat
       just using f6 directly, or is it f6 wearing a different weight
       vector?

    (1) and (5) are the primary comparisons motivating this script. (2)-(4)
    are secondary/exploratory -- pre-registered here as such, not chosen
    after seeing which look favourable, and multiplicity is not corrected
    for across them; report each with its own interval and let the reader
    weigh it accordingly.

Run:  python -m src.eval.e17_paired_bootstrap
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.eval.e5_weights import FIT_KEYS, build_matrix, candidate_weights, score_with
from src.eval.e6_baselines import load_meta, load_unit_counts
from src.eval.score_annotation import _spearman, load_factors, load_ratings, load_trust_scores
from src.trust.constants import SEED, W_FLOOR
from src.trust.weights import DEFAULT_WEIGHTS

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
OUT = DATA_DIR / "eval" / "e17_paired_bootstrap.json"
N_BOOT = 2000


def _delta_ci(y: np.ndarray, a: np.ndarray, b: np.ndarray, seed: int = SEED):
    """
    Bootstrap CI on Delta rho = spearman(a, y) - spearman(b, y), resampling
    PRODUCTS -- the same resampled index set scores both a and b against y,
    which is what makes this a PAIRED comparison rather than two independent
    ones.
    """
    n = len(y)
    rho_a = _spearman(y, a)
    rho_b = _spearman(y, b)
    delta = rho_a - rho_b
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, size=n)
        ra = _spearman(y[idx], a[idx])
        rb = _spearman(y[idx], b[idx])
        d = ra - rb
        if d == d:
            draws.append(d)
    lo, hi = np.percentile(np.array(draws), [2.5, 97.5]) if draws else (float("nan"), float("nan"))
    return {
        "rho_a": rho_a, "rho_b": rho_b, "delta": delta,
        "delta_ci": [float(lo), float(hi)], "n": n,
        "excludes_zero": bool(lo == lo and (lo > 0 or hi < 0)),
    }


def refit_oof_predictions(mean_human: dict, factors: dict):
    """
    Exactly e5_weights.loo_cv's out-of-fold predictions, but also returning
    the matched product ids and the five-factor baseline predictions on the
    SAME products, aligned -- e5_weights.py itself never materialises this
    aligned triple (human, oof, baseline), which is what a paired test needs.
    """
    pids, y, X = build_matrix(mean_human, factors)
    grid = candidate_weights(step=0.05, floor=W_FLOOR)
    base_w = np.array([DEFAULT_WEIGHTS[k] for k in FIT_KEYS], dtype=float)
    base_pred = score_with(base_w, X)

    oof = np.empty(len(y))
    for i in range(len(y)):
        keep = np.ones(len(y), dtype=bool)
        keep[i] = False

        def best(y_sub, X_sub):
            best_w, best_rho = None, -np.inf
            for w in grid:
                r = _spearman(y_sub, score_with(w, X_sub))
                if r == r and r > best_rho:
                    best_w, best_rho = w, r
            return best_w

        w = best(y[keep], X[keep])
        oof[i] = score_with(w, X[i:i + 1])[0] if w is not None else np.nan

    ok = ~np.isnan(oof)
    return pids[ok] if isinstance(pids, np.ndarray) else [p for p, k in zip(pids, ok) if k], \
        y[ok], oof[ok], base_pred[ok]


def main() -> int:
    ratings = load_ratings()
    if len(ratings) < 2:
        print("  Need the E5 human ratings. Run score_annotation first.")
        return 1
    per: dict = {}
    for d in ratings.values():
        for p, v in d.items():
            per.setdefault(p, []).append(v)
    mean_human = {p: float(np.mean(v)) for p, v in per.items() if len(v) == len(ratings)}

    trust = load_trust_scores()
    factors = load_factors()
    meta = load_meta()
    counts = load_unit_counts()

    print("=" * 72)
    print("E17  PAIRED BOOTSTRAP ON DIFFERENCES BETWEEN CORRELATED CORRELATIONS")
    print("=" * 72)

    results = {}

    # ---- (1) & (5): refit out-of-fold vs baseline, and vs f6 alone --------
    pids, y_refit, oof, base_pred = refit_oof_predictions(mean_human, factors)
    f6_on_refit_set = np.array([factors[p].get("f6") if factors.get(p) else None for p in pids], dtype=float)
    ok6 = ~np.isnan(f6_on_refit_set)

    print(f"\n  [1] Weight-refit (out-of-fold) vs five-factor baseline, n={len(y_refit)}")
    r1 = _delta_ci(y_refit, oof, base_pred)
    results["refit_oof_vs_baseline"] = r1
    print(f"      refit  rho={r1['rho_a']:+.4f}   baseline rho={r1['rho_b']:+.4f}")
    print(f"      Delta rho = {r1['delta']:+.4f}   95% CI [{r1['delta_ci'][0]:+.4f}, {r1['delta_ci'][1]:+.4f}]"
          f"   excludes zero: {r1['excludes_zero']}")

    if ok6.sum() >= 4:
        y6, oof6, f6v = y_refit[ok6], oof[ok6], f6_on_refit_set[ok6]
        print(f"\n  [5] Weight-refit (out-of-fold) vs f6 alone, n={ok6.sum()}")
        r5 = _delta_ci(y6, oof6, f6v)
        results["refit_oof_vs_f6_alone"] = r5
        print(f"      refit  rho={r5['rho_a']:+.4f}   f6 alone rho={r5['rho_b']:+.4f}")
        print(f"      Delta rho = {r5['delta']:+.4f}   95% CI [{r5['delta_ci'][0]:+.4f}, {r5['delta_ci'][1]:+.4f}]"
              f"   excludes zero: {r5['excludes_zero']}")

    # ---- (2)-(4): Trust Score vs star rating / review count / f6 alone ----
    def aligned(a: dict, b: dict):
        keys = [p for p in mean_human if p in a and a[p] is not None and p in b and b[p] is not None]
        return (np.array([mean_human[p] for p in keys], float),
                np.array([a[p] for p in keys], float),
                np.array([b[p] for p in keys], float))

    star = {p: m["avg_rating"] for p, m in meta.items() if m.get("avg_rating") is not None}
    review_count = {p: float(n) for p, n in counts.items()}
    f6_all = {p: f.get("f6") for p, f in factors.items() if f.get("f6") is not None}

    print(f"\n  [2] Trust Score vs star rating (comparison of record)")
    y2, a2, b2 = aligned(trust, star)
    r2 = _delta_ci(y2, a2, b2)
    results["trust_vs_star_rating"] = r2
    print(f"      Trust Score rho={r2['rho_a']:+.4f}   star rating rho={r2['rho_b']:+.4f}   n={r2['n']}")
    print(f"      Delta rho = {r2['delta']:+.4f}   95% CI [{r2['delta_ci'][0]:+.4f}, {r2['delta_ci'][1]:+.4f}]"
          f"   excludes zero: {r2['excludes_zero']}")

    print(f"\n  [3] Trust Score vs review count")
    y3, a3, b3 = aligned(trust, review_count)
    r3 = _delta_ci(y3, a3, b3)
    results["trust_vs_review_count"] = r3
    print(f"      Trust Score rho={r3['rho_a']:+.4f}   review count rho={r3['rho_b']:+.4f}   n={r3['n']}")
    print(f"      Delta rho = {r3['delta']:+.4f}   95% CI [{r3['delta_ci'][0]:+.4f}, {r3['delta_ci'][1]:+.4f}]"
          f"   excludes zero: {r3['excludes_zero']}")

    print(f"\n  [4] Trust Score vs Evidence Sufficiency (f6) alone")
    y4, a4, b4 = aligned(trust, f6_all)
    r4 = _delta_ci(y4, a4, b4)
    results["trust_vs_f6_alone"] = r4
    print(f"      Trust Score rho={r4['rho_a']:+.4f}   f6 alone rho={r4['rho_b']:+.4f}   n={r4['n']}")
    print(f"      Delta rho = {r4['delta']:+.4f}   95% CI [{r4['delta_ci'][0]:+.4f}, {r4['delta_ci'][1]:+.4f}]"
          f"   excludes zero: {r4['excludes_zero']}")

    print("\n  Comparisons [2]-[4] are secondary/exploratory, pre-specified here")
    print("  before running, not corrected for multiplicity across each other.")
    print("  [1] and [5] are the primary comparisons this script exists to run.")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n  written to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
