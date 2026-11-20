"""
E19 -- final analysis on the held-out validation set (E18), run ONCE.

Run this after all three annotation_{a,b,c}.csv in data/annotation_heldout/
are complete, and not before -- PROTOCOL_frozen_before_annotation.json's
analysis plan is followed exactly, in order, with no weight/threshold/factor
change between freezing that protocol and running this script. That is what
makes this a confirmatory test rather than another exploratory one.

Steps, matching the frozen protocol:
    1. Krippendorff's ordinal alpha (score_annotation.krippendorff_alpha_ordinal)
    2. Spearman(mean human, Trust Score) with bootstrap CI (score_annotation.analyse)
    3. Paired bootstrap Delta-rho vs star rating, review count, f6 alone
       (same method as e17_paired_bootstrap.py, re-run on this new sample)

Run:  python -m src.eval.e19_heldout_analysis
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.eval.e6_baselines import load_meta, load_unit_counts
from src.eval.e17_paired_bootstrap import _delta_ci
from src.eval.score_annotation import (
    ALPHA_FLOOR,
    analyse,
    load_factors,
    load_ratings,
    load_trust_scores,
)

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
HELDOUT_DIR = DATA_DIR / "annotation_heldout"
OUT = DATA_DIR / "eval" / "e19_heldout_analysis.json"


def main() -> int:
    if not HELDOUT_DIR.exists():
        print(f"  {HELDOUT_DIR} does not exist. Run "
              "src.eval.build_heldout_annotation_set first.")
        return 1

    ratings = load_ratings(HELDOUT_DIR)
    ratings = {k: v for k, v in ratings.items() if v}
    if len(ratings) < 2:
        print("  Held-out ratings incomplete. Fill trust_rating_1_7 in all three")
        print(f"  {HELDOUT_DIR}/annotation_{{a,b,c}}.csv, then re-run.")
        return 1
    n_complete = sum(1 for v in ratings.values() if v)
    print("=" * 72)
    print("E19  HELD-OUT VALIDATION SET -- FINAL ANALYSIS (RUN ONCE)")
    print("=" * 72)
    print(f"\n  annotators submitted: {list(ratings.keys())}")
    for who, d in ratings.items():
        print(f"    {who}: {len(d)} products rated")

    trust = load_trust_scores()
    r = analyse(ratings, trust)

    print(f"\n  STEP 1 -- AGREEMENT")
    print(f"    Krippendorff's alpha (ordinal)  {r['krippendorff_alpha_ordinal']:.4f}"
          f"   floor {ALPHA_FLOOR}")
    if not r["alpha_passes"]:
        print("    BELOW FLOOR -- step 2/3 results below are not interpretable")
        print("    as validation; report the alpha failure itself.")

    print(f"\n  STEP 2 -- VALIDITY  (n = {r['n_matched_to_score']})")
    print(f"    spearman(mean human, Trust Score)  {r['spearman_human_vs_score']:+.4f}"
          f"   95% CI [{r['spearman_ci'][0]:+.4f}, {r['spearman_ci'][1]:+.4f}]")
    print(f"    (original 60-product set: rho=+0.4220  CI [+0.178,+0.619])")

    # ---- Step 3: paired bootstrap vs star rating / review count / f6 alone
    per: dict = {}
    for d in ratings.values():
        for p, v in d.items():
            per.setdefault(p, []).append(v)
    mean_human = {p: float(np.mean(v)) for p, v in per.items() if len(v) == len(ratings)}
    factors = load_factors()
    meta = load_meta()
    counts = load_unit_counts()

    def aligned(a: dict, b: dict):
        keys = [p for p in mean_human if p in a and a[p] is not None and p in b and b[p] is not None]
        return (np.array([mean_human[p] for p in keys], float),
                np.array([a[p] for p in keys], float),
                np.array([b[p] for p in keys], float))

    star = {p: m["avg_rating"] for p, m in meta.items() if m.get("avg_rating") is not None}
    review_count = {p: float(n) for p, n in counts.items()}
    f6_all = {p: f.get("f6") for p, f in factors.items() if f.get("f6") is not None}

    print(f"\n  STEP 3 -- PAIRED BOOTSTRAP (same method as e17, re-run here)")
    step3 = {}
    for name, other in (("star rating", star), ("review count", review_count),
                        ("f6 alone", f6_all)):
        y, a, b = aligned(trust, other)
        if len(y) < 4:
            print(f"    Trust Score vs {name}: n={len(y)}, too few to test")
            continue
        d = _delta_ci(y, a, b)
        step3[name] = d
        print(f"    Trust Score vs {name}  (n={d['n']})")
        print(f"      Trust rho={d['rho_a']:+.4f}   {name} rho={d['rho_b']:+.4f}")
        print(f"      Delta rho = {d['delta']:+.4f}   95% CI [{d['delta_ci'][0]:+.4f}, {d['delta_ci'][1]:+.4f}]"
              f"   excludes zero: {d['excludes_zero']}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"agreement_and_validity": r, "paired_bootstrap": step3},
                              indent=2, default=str), encoding="utf-8")
    print(f"\n  written to {OUT}")
    print("\n  This script is meant to be run ONCE. If it needs to be run again")
    print("  after changing weights/thresholds/factors, that is no longer a")
    print("  held-out confirmatory test -- say so explicitly in the paper.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
