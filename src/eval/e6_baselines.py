"""
E6 -- does the Trust Score beat doing something much simpler?

THE QUESTION THE SRS CALLS NEVER-CUT
    A six-factor score with a bootstrap interval is only worth building if it
    beats the alternatives an ordinary person already has. The cheapest of those
    is the star rating on the listing. If the Trust Score cannot beat that
    against human judgement, the honest report says so in the abstract.

    E5 supplies the target this needs and did not exist until now: mean
    trustworthiness rating from three annotators at alpha 0.648, over the 50
    annotated products that carry a score.

    It matters more after E15. The Trust Score does NOT track human judgement
    (rho -0.110, 95% CI [-0.413, +0.221]). E6 decides how that reads:

      - if every baseline is equally flat, the finding is "judging an evidence
        base is hard, and nothing simple does it either" -- a result about the
        problem
      - if the star rating clearly beats it, the finding is "our score is worse
        than the number already printed on the page" -- a result about us

    Those are very different papers and the difference is one experiment.

PRE-REGISTERED READING, STATED BEFORE THE NUMBERS
    E6 IS DESCRIPTIVE, NOT PASS/FAIL. With n=50 the intervals are wide and
    several baselines will overlap. The rules, fixed here so they cannot be
    chosen once the ordering is visible:

    1. Report EVERY baseline with its bootstrap interval. No baseline is
       omitted for being embarrassing.
    2. Declare a difference ONLY when the intervals do not overlap. A higher
       point estimate on overlapping intervals is not a win, and ranking six
       numbers by point estimate alone would be exactly the error E14 refused.
    3. The comparison of record is the Trust Score against B1, the star rating.
       That is the one an examiner will ask about.

WHY THESE BASELINES
    B1  average star rating      what the platform already shows the user
    B2  review count             the "more reviews = more trustworthy" instinct,
                                 and the trap the SRS caught in weighting: f6
                                 alone would have taken 41% of the weight
    B3  positive sentiment share what a naive sentiment dashboard would report
    B4  equal-weighted factors   isolates whether the WEIGHTS earn their keep,
                                 separately from whether the factors do
    B5  best single factor       isolates whether COMBINING earns its keep --
                                 if one factor alone matches the composite, the
                                 composite is decoration

Run:  python -m src.eval.e6_baselines
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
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

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
META = DATA_DIR / "meta_cache.jsonl"
SENTIMENT_CACHE = DATA_DIR / "sentiment_cache.jsonl"
SCORES = DATA_DIR / "eval" / "corpus_scores.json"
OUT = DATA_DIR / "eval" / "e6_baselines.json"

FACTOR_KEYS = ("f1", "f2", "f3", "f4", "f5", "f6")


def load_meta() -> dict[str, dict]:
    if not META.exists():
        return {}
    out = {}
    with META.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    continue
                out[d.get("product_id")] = d
    return out


def load_unit_counts() -> dict[str, int]:
    if not SCORES.exists():
        return {}
    return {r["product_id"]: r.get("n_units", 0)
            for r in json.loads(SCORES.read_text(encoding="utf-8"))}


def positive_share() -> dict[str, float]:
    """
    B3: share of a product's units the sentiment model calls positive.

    Read from the corpus cache rather than recomputed -- score_corpus already
    paid for this inference and the cache is keyed by text hash.
    """
    from src.collect.amazon_loader import opinion_unit_from_cache_dict
    from src.data.audit import _load_corpus
    from src.eval.score_corpus import _key

    if not SENTIMENT_CACHE.exists():
        return {}
    cache = {}
    with SENTIMENT_CACHE.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    continue
                cache[d.get("key")] = d

    rows, _ = _load_corpus()
    pos: dict[str, list] = defaultdict(list)
    for r in rows:
        pid = r.get("product_id")
        text = r.get("text") or ""
        hit = cache.get(_key(text))
        if not hit:
            continue
        scores = hit.get("scores") or {}
        if not scores:
            continue
        label = max(("positive", "neutral", "negative"),
                    key=lambda k: scores.get(k, 0.0))
        pos[pid].append(1.0 if label == "positive" else 0.0)
    return {p: float(np.mean(v)) for p, v in pos.items() if v}


def equal_weight_score(factors: dict) -> Optional[float]:
    """B4: the same factors, weighted equally over whatever is available."""
    vals = [factors[k] for k in FACTOR_KEYS if factors.get(k) is not None]
    return 100.0 * float(np.mean(vals)) if vals else None


def evaluate(name: str, values: dict[str, float], human: dict[str, float],
             note: str = "") -> dict:
    pairs = [(human[p], values[p]) for p in human
             if p in values and values[p] is not None]
    if len(pairs) < 4:
        return {"name": name, "n": len(pairs), "rho": float("nan"),
                "ci": [float("nan"), float("nan")], "note": note}
    y = np.array([a for a, _ in pairs], float)
    x = np.array([b for _, b in pairs], float)
    rho = _spearman(y, x)
    lo, hi = bootstrap_ci(lambda idx: _spearman(y[idx], x[idx]), len(y))
    return {"name": name, "n": len(pairs), "rho": rho, "ci": [lo, hi],
            "note": note}


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()

    ratings = load_ratings()
    if len(ratings) < 2:
        print("  E6 needs the E5 human ratings. Run score_annotation first.")
        return 1
    per: dict[str, list] = defaultdict(list)
    for d in ratings.values():
        for p, v in d.items():
            per[p].append(v)
    human = {p: float(np.mean(v)) for p, v in per.items() if len(v) == len(ratings)}

    trust = load_trust_scores()
    factors = load_factors()
    meta = load_meta()
    counts = load_unit_counts()

    print("=" * 72)
    print("E6  DOES THE TRUST SCORE BEAT THE SIMPLE ALTERNATIVES?")
    print("=" * 72)
    print(f"\n  target: mean human rating from {len(ratings)} annotators, "
          f"{len(human)} products")

    results = [
        evaluate("Trust Score", trust, human, "the system"),
        evaluate("B1 average star rating",
                 {p: m["avg_rating"] for p, m in meta.items()
                  if m.get("avg_rating") is not None},
                 human, "what the listing already shows"),
        evaluate("B2 review count", {p: float(n) for p, n in counts.items()},
                 human, "more reviews = more trustworthy?"),
        evaluate("B3 positive sentiment share", positive_share(), human,
                 "a naive sentiment dashboard"),
        evaluate("B4 equal-weighted factors",
                 {p: equal_weight_score(f) for p, f in factors.items()},
                 human, "do the WEIGHTS earn their keep?"),
    ]
    for k in ("f2", "f5", "f6"):
        results.append(evaluate(
            f"B5 single factor {k}",
            {p: f[k] for p, f in factors.items() if f.get(k) is not None},
            human, "does COMBINING earn its keep?"))

    print(f"\n  {'baseline':<28}{'n':>5}{'rho':>9}{'95% CI':>22}")
    print("  " + "-" * 64)
    for r in sorted(results, key=lambda r: (-r["rho"]) if r["rho"] == r["rho"] else 9):
        ci = f"[{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}]" if r["rho"] == r["rho"] else "--"
        print(f"  {r['name']:<28}{r['n']:>5}{r['rho']:>+9.3f}{ci:>22}")

    ts = next(r for r in results if r["name"] == "Trust Score")
    b1 = next(r for r in results if r["name"].startswith("B1"))
    print(f"\n  THE COMPARISON OF RECORD -- Trust Score vs the star rating")
    print(f"    Trust Score  {ts['rho']:+.3f}  [{ts['ci'][0]:+.3f}, {ts['ci'][1]:+.3f}]  n={ts['n']}")
    print(f"    B1 stars     {b1['rho']:+.3f}  [{b1['ci'][0]:+.3f}, {b1['ci'][1]:+.3f}]  n={b1['n']}")

    overlap = not (ts["ci"][0] > b1["ci"][1] or b1["ci"][0] > ts["ci"][1])
    if overlap:
        print("\n    INTERVALS OVERLAP -- no difference is demonstrated, in either")
        print("    direction. Per the pre-registration, a higher point estimate")
        print("    on overlapping intervals is NOT a win, and this is reported as")
        print("    'no baseline separated' rather than ranked.")
    elif ts["rho"] > b1["rho"]:
        print("\n    The Trust Score beats the star rating, intervals disjoint.")
    else:
        print("\n    THE STAR RATING BEATS THE TRUST SCORE, intervals disjoint.")
        print("    This belongs in the abstract, not a limitations paragraph.")

    print("\n  n=50 gives wide intervals. Overlapping baselines are reported as")
    print("  indistinguishable, which is the honest reading of this sample size.")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"n_annotators": len(ratings),
                               "n_products": len(human),
                               "results": results,
                               "trust_vs_b1_overlap": bool(overlap)},
                              indent=2), encoding="utf-8")
    print(f"\n  written to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
