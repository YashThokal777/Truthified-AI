"""
E18 -- does weighting f6 by evidence informativeness change anything, and
does it change the right things.

WHAT THIS CAN AND CANNOT ANSWER TODAY
    The real question -- "does informativeness-weighted f6 correlate BETTER
    with human trust judgement than baseline f6" -- needs E5's annotation
    data, which does not exist yet (the real annotators have not started;
    see docs/methodology.md's retraction notice). Running that comparison
    now would mean testing against either no target or the withdrawn one,
    which is the exact mistake the retraction exists to prevent.

    So this script does two different things, clearly separated:

    1. DESCRIPTIVE, run now: does the weighting change f6 in the DIRECTION
       and MAGNITUDE it should -- do products whose credible evidence is
       mostly "Excellent"/"Nice!" get penalised, and by how much, relative
       to products with the same unit COUNT but detailed reviews. This is
       a sanity check on the mechanism, not a validation of it.

    2. PRE-REGISTERED, stated now and run LATER once E5 lands: the actual
       ablation. Success criterion, fixed before any human data exists --
       Spearman(mean human rating, trust score using weighted f6) must
       clear Spearman(mean human rating, trust score using baseline f6)
       by more than the two bootstrap CIs' overlap, i.e. a real difference,
       not a favourable point estimate on noise. Same bar E16 set for
       itself against E15's baseline. If weighted f6 does NOT clear it,
       f6_evidence_sufficiency stays exactly as it is and this file reports
       that as the result -- not as a failed experiment to bury.

WHY THIS DOESN'T TOUCH THE PRODUCTION SCORE
    f6_evidence_sufficiency_weighted (factors.py) is a standalone function,
    never called from compute_all_factors/compute_trust_score. Nothing a
    live user sees changes until part 2 above has actually run and passed.

Run:
    python -m src.eval.e18_informativeness_ablation
"""

from __future__ import annotations

import argparse
from collections import Counter
from typing import Optional

import numpy as np

DATA_DIR_NAME = "eval"


def run_descriptive(min_units: int = 20, top_n: int = 8) -> list[dict]:
    import json
    from pathlib import Path

    from src.collect.amazon_loader import opinion_unit_from_cache_dict
    from src.data.audit import _load_corpus
    from src.intelligence.informativeness import apply_informativeness
    from src.trust.factors import (
        credible_subset,
        f6_evidence_sufficiency,
        f6_evidence_sufficiency_weighted,
    )

    rows, _ = _load_corpus()
    by_product: dict[str, list] = {}
    for r in rows:
        by_product.setdefault(r["product_id"], []).append(r)

    results = []
    for pid, recs in by_product.items():
        units = [opinion_unit_from_cache_dict(r) for r in recs]
        credible = credible_subset(units)
        if len(credible) < min_units:
            continue
        apply_informativeness(credible)
        baseline = f6_evidence_sufficiency(credible)
        weighted = f6_evidence_sufficiency_weighted(credible)
        if baseline is None or weighted is None:
            continue
        tiers = Counter(getattr(u, "informativeness", None) for u in credible)
        results.append({
            "product_id": pid, "n_credible": len(credible),
            "f6_baseline": baseline, "f6_weighted": weighted,
            "delta": weighted - baseline, "tiers": dict(tiers),
        })

    results.sort(key=lambda r: r["delta"])

    print("=" * 74)
    print("E18 DESCRIPTIVE -- BASELINE f6 vs INFORMATIVENESS-WEIGHTED f6")
    print("=" * 74)
    print(f"\n  n = {len(results)} products with >= {min_units} credible units")
    deltas = np.array([r["delta"] for r in results])
    print(f"  mean delta = {deltas.mean():+.4f}   "
          f"median = {np.median(deltas):+.4f}   "
          f"sd = {deltas.std():.4f}")
    print(f"  ({(deltas < -0.01).mean():.1%} of products drop by more than "
          f"0.01, {(deltas > 0.01).mean():.1%} rise by more than 0.01)")

    print(f"\n  --- {top_n} products penalised MOST by informativeness weighting ---")
    for r in results[:top_n]:
        t = r["tiers"]
        print(f"\n  {r['product_id']:<24} n={r['n_credible']:<4} "
              f"f6 {r['f6_baseline']:.3f} -> {r['f6_weighted']:.3f}  "
              f"({r['delta']:+.3f})")
        print(f"    tiers: low={t.get('low', 0)} moderate={t.get('moderate', 0)} "
              f"high={t.get('high', 0)} unscored={t.get(None, 0)}")

    print(f"\n  --- {top_n} products HELPED most (detailed-evidence-heavy) ---")
    for r in results[-top_n:][::-1]:
        t = r["tiers"]
        print(f"\n  {r['product_id']:<24} n={r['n_credible']:<4} "
              f"f6 {r['f6_baseline']:.3f} -> {r['f6_weighted']:.3f}  "
              f"({r['delta']:+.3f})")
        print(f"    tiers: low={t.get('low', 0)} moderate={t.get('moderate', 0)} "
              f"high={t.get('high', 0)} unscored={t.get(None, 0)}")

    out = (Path(__file__).resolve().parents[2] / "data" / DATA_DIR_NAME
           / "e18_informativeness_ablation.json")
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n  full table written to {out}")
    return results


def print_preregistration() -> None:
    print("\n" + "=" * 74)
    print("PRE-REGISTERED FOR WHEN E5 DATA EXISTS -- NOT RUN YET")
    print("=" * 74)
    print("""
  Once the real annotation (data/annotation/annotation_{a,b,c}.csv) is
  complete and score_annotation.py's agreement check passes:

    1. Recompute the Trust Score for all 50 rated-and-scored products
       twice: once with f6_evidence_sufficiency (baseline, current
       production), once with f6_evidence_sufficiency_weighted substituted
       in its place -- everything else (f1-f5, weights, calibration)
       IDENTICAL between the two runs.
    2. Spearman(mean human rating, trust score), bootstrap 95% CI, for
       both versions -- same method score_annotation.py already uses.

  SUCCESS: the weighted-f6 CI's lower bound must exceed the baseline
  CI's point estimate -- the same bar E16 held itself to against E15,
  not a looser one invented after the fact.

  FAILURE, EQUALLY REPORTABLE: if the weighted version does not clear
  that bar, f6_evidence_sufficiency is left exactly as it is, this
  document is updated to say so, and f6_evidence_sufficiency_weighted
  stays in the codebase as a negative result, not deleted -- the same
  status E16's ridge regression and tercile test already have.
""")


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--min-units", type=int, default=20)
    ap.add_argument("--top", type=int, default=8)
    args = ap.parse_args(argv)

    run_descriptive(min_units=args.min_units, top_n=args.top)
    print_preregistration()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
