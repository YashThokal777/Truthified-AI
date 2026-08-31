"""
E17 -- where does the Trust Score disagree with human judgement, and why.

WHAT THIS IS AND ISN'T
    Not a fix for E5/E6/E15's null result. Those experiments answer "does
    the score track human judgement, on average, across 50 products" --
    the honest answer is no. This asks a different, complementary
    question: on the specific products where the two disagree MOST, what
    does the actual evidence look like? That is a real research question
    in its own right (this project's own guidance: "where does automated
    evidence assessment fail" is more interesting than a bare correlation
    number), and it is only meaningful once §5.3's null result is already
    reported honestly -- this is not offered as a way around it.

METHOD
    For each of the 50 rated-and-scored products, both the mean human
    rating (1-7) and the Trust Score (0-100) are converted to a rank
    (percentile within the 50), and the two ranks are compared directly --
    NOT the raw values, which live on different, non-comparable scales.
    The largest-|rank gap| products are the ones where the system's
    ordering and the humans' ordering disagree most. For each, the actual
    factor breakdown and a sample of the underlying evidence text are
    pulled so the disagreement can be READ, not just measured.

    Two failure directions are reported separately, not pooled:
      OVER-TRUSTING : system ranks it trustworthy, humans rank it low
      UNDER-TRUSTING: system ranks it untrustworthy, humans rank it high
    because a system that is wrong in only one direction has a different,
    more specific problem than one that is wrong in both.

Run:  python -m src.eval.e17_error_analysis
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Optional

import numpy as np

from src.data.audit import _load_corpus
from src.collect.amazon_loader import opinion_unit_from_cache_dict
from src.eval.score_annotation import load_factors, load_ratings, load_trust_scores

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
OUT = DATA_DIR / "eval" / "e17_error_analysis.json"


def _percentile_rank(values: dict[str, float]) -> dict[str, float]:
    """0..1 rank within `values`, ties averaged -- comparable across two
    differently-scaled measurements (1-7 human scale, 0-100 Trust Score)."""
    items = sorted(values.items(), key=lambda kv: kv[1])
    n = len(items)
    out = {}
    i = 0
    while i < n:
        j = i
        while j < n and items[j][1] == items[i][1]:
            j += 1
        avg_rank = (i + j - 1) / 2.0
        for k in range(i, j):
            out[items[k][0]] = avg_rank / (n - 1) if n > 1 else 0.5
        i = j
    return out


def build_gap_table(mean_human: dict[str, float], trust: dict[str, float]) -> list[dict]:
    common = sorted(set(mean_human) & set(trust))
    human_rank = _percentile_rank({p: mean_human[p] for p in common})
    trust_rank = _percentile_rank({p: trust[p] for p in common})
    rows = []
    for p in common:
        gap = trust_rank[p] - human_rank[p]  # + = system ranks it MORE trustworthy than humans do
        rows.append({
            "product_id": p, "mean_human": mean_human[p], "trust_score": trust[p],
            "human_rank": human_rank[p], "trust_rank": trust_rank[p], "gap": gap,
        })
    return rows


def _sample_texts(product_id: str, n: int = 3) -> list[dict]:
    """A few real review/comment texts for this product, from the same
    historical corpus the factors were computed from -- so the disagreement
    can be read against the actual evidence, not just its summary
    statistics."""
    rows, _ = _load_corpus()
    units = [r for r in rows if r["product_id"] == product_id]
    if not units:
        return []
    rng = np.random.default_rng(20260828)
    idx = rng.choice(len(units), size=min(n, len(units)), replace=False)
    out = []
    for i in idx:
        u = opinion_unit_from_cache_dict(units[int(i)])
        out.append({"source": u.source, "rating": u.rating,
                    "text": (u.text or "")[:220]})
    return out


def main(argv: Optional[list[str]] = None) -> int:
    # Review text is real, uncontrolled internet text and can carry
    # characters (emoji, curly quotes) Windows' console codepage cannot
    # print -- replace rather than crash the whole analysis over one glyph.
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                                   errors="replace")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--top", type=int, default=5,
                    help="how many products to detail per failure direction")
    args = ap.parse_args(argv)

    ratings = load_ratings()
    per_unit: dict[str, list] = {}
    for per_annotator in ratings.values():
        for pid, v in per_annotator.items():
            per_unit.setdefault(pid, []).append(v)
    mean_human = {p: float(np.mean(v)) for p, v in per_unit.items()
                  if len(v) == len(ratings)}
    trust = load_trust_scores()
    factors = load_factors()

    rows = build_gap_table(mean_human, trust)
    rows.sort(key=lambda r: r["gap"])

    print("=" * 74)
    print("E17  WHERE THE TRUST SCORE AND HUMAN JUDGEMENT DISAGREE MOST")
    print("=" * 74)
    print(f"\n  n = {len(rows)} products with both a human rating and a Trust Score")
    gaps = np.array([r["gap"] for r in rows])
    print(f"  mean |rank gap| = {np.abs(gaps).mean():.3f}  "
          f"(0 = perfect rank agreement, 1 = maximally opposite)")

    print(f"\n--- UNDER-TRUSTING: system ranks LOW, humans rank HIGH (top {args.top}) ---")
    for r in rows[:args.top]:
        f = factors.get(r["product_id"], {})
        print(f"\n  {r['product_id']}   human={r['mean_human']:.2f}/7 (rank {r['human_rank']:.2f})"
              f"   trust={r['trust_score']:.1f}/100 (rank {r['trust_rank']:.2f})   gap={r['gap']:+.3f}")
        print(f"    factors: " + ", ".join(f"{k}={v:.2f}" for k, v in sorted(f.items()) if v is not None))
        for s in _sample_texts(r["product_id"]):
            rating_note = f" {s['rating']}*" if s["rating"] else ""
            print(f"    [{s['source']}{rating_note}] {s['text']}")

    print(f"\n--- OVER-TRUSTING: system ranks HIGH, humans rank LOW (top {args.top}) ---")
    for r in rows[-args.top:][::-1]:
        f = factors.get(r["product_id"], {})
        print(f"\n  {r['product_id']}   human={r['mean_human']:.2f}/7 (rank {r['human_rank']:.2f})"
              f"   trust={r['trust_score']:.1f}/100 (rank {r['trust_rank']:.2f})   gap={r['gap']:+.3f}")
        print(f"    factors: " + ", ".join(f"{k}={v:.2f}" for k, v in sorted(f.items()) if v is not None))
        for s in _sample_texts(r["product_id"]):
            rating_note = f" {s['rating']}*" if s["rating"] else ""
            print(f"    [{s['source']}{rating_note}] {s['text']}")

    OUT.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"\n  full gap table written to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
