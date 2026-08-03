"""
E8  IS f2 MEASURING CREDIBILITY, OR CONTRIBUTING A CONSTANT?

THE QUESTION
    f2 is the highest-weighted surviving factor. With f1 and f3 unavailable it
    takes 0.345 of the score when f4 is present and 0.568 when it is not -- and
    f4 is uncomputable for 177 of the 288 scorable products, so for the MAJORITY
    of the corpus f2 is the majority of the score.

    A factor carrying that much weight has to discriminate. This measures
    whether it does.

WHAT IT FOUND (2026-08-03, 66,633 units / 288 scorable products)

    f2 across products    mean 0.473   sd 0.021   min 0.377   max 0.501

    Two things are wrong with that, and the second is worse.

    1. THE RANGE IS 0.12 OF A [0, 1] SCALE. In trust-score points f2
       contributes 13.0-17.3 (4-factor) or 21.4-28.5 (3-factor) -- so its TOTAL
       variation across the entire corpus is 4.3 and 7.0 points respectively.
       The rest is a constant offset dressed as a measurement.

    2. NO PRODUCT EXCEEDS THE PRIOR. max f2 = 0.501. The scale is one-sided:
       the best-evidenced product in the corpus scores exactly "we do not know",
       and every other product is worse than that. f2 cannot say an author base
       IS credible, only that it is less incredible than another.

WHY -- AND K_SHRINK IS NOT THE WHOLE ANSWER
    Shrinkage exists so an author we know almost nothing about cannot look
    highly credible: c = (n*c_raw + K*0.5)/(n+K), K_SHRINK = 5.

    But n is not variable in this corpus. Measured:

        amazon    n=4 for 100% of units      (the rubric's maximum)
        flipkart  n=2 for 100%
        youtube   n=0 for 34%, n=1 for 66%   (like_count only since 2026-07-28)

    Amazon supplies the FULL four signals for every single unit, so the "thin
    evidence" case shrinkage protects against does not occur there at all. With
    n fixed, c is an affine function of c_raw -- shrinkage stops being adaptive
    regularisation and becomes a uniform contraction toward 0.5.

    And because K < n never holds (K=5 > n=4), the prior outweighs the data for
    EVERY author in the corpus. c is confined to [0.278, 0.722] by construction.

    Loosening K widens the range but does not fix the one-sidedness:

        K      f2 sd    f2 min   f2 max    rho vs K=5
        1      0.051    0.275    0.502     0.9869
        2      0.037    0.316    0.502     0.9955
        5      0.021    0.377    0.501     1.0000
        8      0.015    0.408    0.501     0.9989

    max stays at ~0.50 whatever K is, because the raw rubric itself averages
    c_raw = 0.421. The ceiling is in the rubric, not in the shrinkage. Note rho
    is high but NOT 1.0 -- K does re-rank slightly, because the three sources
    have different n, so the transform is not uniform for a mixed-source product.

WHAT THIS DOES NOT DECIDE
    Whether the rubric is wrong or the corpus genuinely has mediocre authors.
    There is no ground truth on author credibility here -- that is what E5's
    human annotation is for. What is established is narrower and sufficient to
    act on: a factor with 0.568 of the weight varies by 7 score points end to
    end, and the same objection that rejected asserting f3 = 1.0 (a constant
    with a floor weight adds points without adding information) applies to f2
    with four times the weight.

Run:  python -m src.eval.diagnose_f2
"""

from __future__ import annotations

import collections
from datetime import datetime
from typing import Optional

import numpy as np

from src.data.audit import _load_corpus
from src.intelligence.credibility import author_review_counts, raw_credibility
from src.preprocess.schema import OpinionUnit
from src.trust import factors as F
from src.trust.constants import CRED_PRIOR, K_SHRINK, N_MIN
from src.trust.weights import DEFAULT_WEIGHTS, renormalise

K_GRID = (1, 2, 3, 5, 8)


def unit_from_row(d: dict) -> OpinionUnit:
    """Tolerant reader -- a null timestamp is legal (Flipkart has none)."""
    ts = d.get("timestamp")
    if isinstance(ts, str):
        try:
            ts = datetime.fromisoformat(ts)
        except ValueError:
            ts = None
    elif not isinstance(ts, datetime):
        ts = None
    u = OpinionUnit(
        text=d.get("text", ""), source=d.get("source", "amazon"), timestamp=ts,
        author_hash=d.get("author_hash", ""), rating=d.get("rating"),
        product_id=d.get("product_id", ""), source_url=d.get("source_url"),
        verified_purchase=d.get("verified_purchase"),
        helpful_vote=d.get("helpful_vote"),
    )
    if d.get("like_count") is not None:
        u.like_count = d["like_count"]
    return u


def signal_counts(units, n_reviews) -> dict[str, collections.Counter]:
    """How many signals each source actually supplies. The whole argument."""
    out: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for u in units:
        _, n = raw_credibility(u, n_reviews.get(u.author_hash, 0))
        out[u.source][n] += 1
    return dict(out)


def f2_with_k(units, n_reviews, k: float) -> Optional[float]:
    """f2 recomputed with a different shrinkage strength."""
    for u in units:
        c_raw, n = raw_credibility(u, n_reviews.get(u.author_hash, 0))
        u.author_credibility = (CRED_PRIOR if c_raw is None
                                else (n * c_raw + k * CRED_PRIOR) / (n + k))
    return F.f2_reviewer_credibility(units)


_SIGNAL_NAMES = {
    "W_VERIFIED": "verified_purchase",
    "W_N_REVIEWS": "n_reviews",
    "W_HELPFUL": "helpful_vote",
    "W_RATING_MODERATION": "rating_moderation",
}


def signal_decomposition(units, n_reviews) -> list[dict]:
    """
    Mean value of each Amazon signal, which is where f2's flatness comes from.

    The rubric is not mis-normalised -- raw_credibility renormalises over the
    signals PRESENT, so a maximally credible author scores exactly 1.0. The
    flatness is that none of the four signals VARY on this data.
    """
    import src.intelligence.credibility as C

    lookup = {getattr(C, k): v for k, v in _SIGNAL_NAMES.items()}
    vals: dict[str, list[float]] = collections.defaultdict(list)
    amazon = [u for u in units if getattr(u, "source", "") == "amazon"]
    for u in amazon:
        for w, v in C._amazon_signals(u, n_reviews.get(u.author_hash, 0)):
            vals[lookup[w]].append(v)

    weights = {v: getattr(C, k) for k, v in _SIGNAL_NAMES.items()}
    out = []
    for name in _SIGNAL_NAMES.values():
        arr = np.array(vals[name]) if vals[name] else np.array([0.0])
        out.append({"signal": name, "weight": weights[name],
                    "mean": float(arr.mean()), "sd": float(arr.std()),
                    "contributes": weights[name] * float(arr.mean())})
    return out


def contribution_range(lo: float, hi: float) -> dict:
    """f2's span in trust-score POINTS, which is what a reader actually sees."""
    out = {}
    for label, avail in (("with f4", ["f2", "f4", "f5", "f6"]),
                         ("without f4", ["f2", "f5", "f6"])):
        w = renormalise(DEFAULT_WEIGHTS, avail)["f2"]
        out[label] = {"weight": w, "lo": 100 * w * lo, "hi": 100 * w * hi,
                      "span": 100 * w * (hi - lo)}
    return out


def main() -> int:
    print("=" * 74)
    print("E8  IS f2 MEASURING CREDIBILITY, OR CONTRIBUTING A CONSTANT?")
    print("=" * 74)

    rows, _ = _load_corpus()
    units = [unit_from_row(r) for r in rows]
    n_reviews = author_review_counts(units)
    print(f"\n  {len(units):,} units")

    print("\n--- how many signals does each source actually supply? ---")
    counts = signal_counts(units, n_reviews)
    for s in sorted(counts):
        tot = sum(counts[s].values())
        dist = "  ".join(f"n={k}:{v/tot:.0%}" for k, v in sorted(counts[s].items()))
        print(f"  {s:<10} {dist}")
    print("\n  Amazon supplies the rubric's MAXIMUM for every unit, so the thin-")
    print("  evidence case shrinkage exists for never arises there. With n fixed,")
    print("  shrinkage is a uniform contraction toward the prior, not adaptive")
    print(f"  regularisation -- and K_SHRINK={K_SHRINK} > 4 means the prior outweighs")
    print("  the data for every author in the corpus.")

    by_product = collections.defaultdict(list)
    for u in units:
        by_product[u.product_id].append(u)
    prods = {p: us for p, us in by_product.items() if len(us) >= N_MIN}

    print(f"\n--- f2 across {len(prods)} scorable products, by shrinkage strength ---")
    print(f"  {'K':<4} {'mean':>8} {'sd':>8} {'min':>8} {'max':>8}")
    series = {}
    for k in K_GRID:
        vals = [v for v in (f2_with_k(us, n_reviews, k) for us in prods.values())
                if v is not None]
        series[k] = np.array(vals)
        flag = "   <- current" if k == K_SHRINK else ""
        print(f"  {k:<4} {series[k].mean():>8.3f} {series[k].std():>8.3f} "
              f"{series[k].min():>8.3f} {series[k].max():>8.3f}{flag}")

    cur = series[K_SHRINK]
    print(f"\n  max f2 stays at ~{cur.max():.2f} for every K. The ceiling is in the")
    print("  RUBRIC, not the shrinkage: no product's author base can score above")
    print('  the prior, so f2 never says "credible", only "less incredible".')

    print("\n--- what that is worth in trust-score points ---")
    for label, d in contribution_range(float(cur.min()), float(cur.max())).items():
        print(f"  {label:<12} weight {d['weight']:.3f}   "
              f"contributes {d['lo']:.1f}-{d['hi']:.1f} pts   "
              f"total spread {d['span']:.1f} pts")
    print("\n  f4 is uncomputable for most products, so the 'without f4' row is")
    print("  the common case: f2 is the majority of the score and varies by 7")
    print("  points across the entire corpus. That is the same objection that")
    print("  rejected asserting f3 = 1.0, at four times the weight.")

    print("\n--- WHY: every signal in the rubric is near-constant ---")
    dec = signal_decomposition(units, n_reviews)
    print(f"  {'signal':<20} {'weight':>7} {'mean':>7} {'sd':>7} {'contributes':>12}")
    print("  " + "-" * 56)
    for d in dec:
        print(f"  {d['signal']:<20} {d['weight']:>7.2f} {d['mean']:>7.3f} "
              f"{d['sd']:>7.3f} {d['contributes']:>12.3f}")
    print(f"  {'':<20} {'':<7} {'':<7} {'c_raw':>7} "
          f"{sum(d['contributes'] for d in dec):>12.3f}")

    counts = np.array([n_reviews.get(u.author_hash, 0)
                       for u in units if getattr(u, "source", "") == "amazon"])
    once = float((counts <= 1).mean())
    print(f"\n  verified_purchase is 1.0 for {dec[0]['mean']:.0%} of units, so it is")
    print("  nearly a constant despite carrying 40% of the rubric.")
    print(f"  n_reviews sits at its floor for {once:.0%} of units, because an author")
    print("  appears ONCE in a 300-review-per-product sample of a 43.9M-review")
    print("  corpus. IT MEASURES OUR SAMPLING RATE, NOT THE AUTHOR'S HISTORY --")
    print("  the same class of defect as f5 pooling two collection windows.")
    print("  helpful_vote is ~0 because votes are sparse; rating_moderation is")
    print("  ~0 because 62% of the corpus is 5-star, i.e. maximally extreme.")
    print("\n  So f2 is not reporting that these authors are mediocre. It is")
    print("  reporting that nothing it can observe about them varies.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
