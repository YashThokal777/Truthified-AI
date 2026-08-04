"""
E11 -- f3's OTHER term: does promotional register exist, vary, and mean
anything f1 does not already say?

WHY THIS EXISTS
    f3 is specified as

        sigma(u) = P(promotional | text) * (1 - disclosed(u))
        f3       = 1 - sum_C(omega * sigma) / sum_C(omega)

    `src.eval.diagnose_f3` (E3b) measured the `disclosed` term -- 15 explicit
    disclosures in 66,689 units, 13.8x lower after Amazon's 2016 ban -- and
    concluded there was nothing to measure. That conclusion is right about
    disclosure and does not settle f3, because f3 returns None for a DIFFERENT
    reason. From `src.trust.factors`:

        scored = [u for u in credible if u.promo_prob is not None]
        if not scored:
            return None

    `promo_prob` is declared in the schema, the DB model and the bootstrap, and
    NOTHING IN THE PROJECT EVER COMPUTES IT. f3 is unavailable because P(promo)
    was never built, not because disclosure is rare.

    The arithmetic in fact runs the other way from E3b's conclusion. If
    disclosure ~ 0 then (1 - disclosed) ~ 1, so

        sigma ~ P(promo)

    and the near-zero disclosure rate does not kill f3 -- it SIMPLIFIES it to
    "what share of the credible evidence reads as promotional". That quantity
    has never been measured on this corpus. This script measures it, before any
    Gemini pipeline or annotation budget is committed.

THE TWO GATES, in order, cheapest first
    A. DOES IT VARY?  If the per-product promotional rate is near-constant, f3
       discriminates between no products and is closed for good -- this time on
       evidence about the term that actually blocks it.

    B. IS IT JUST f1 AGAIN?  f1's detector learned Ott's construct: text written
       by people who had never used the product. Promotional register -- hype,
       superlatives, no specific experience -- is plausibly the SAME surface
       signal. `build_f1_validation.py` asks its annotators, in as many words,
       whether text "reads like someone describing REAL USE". If P(promo) is
       collinear with phi, then f3 is f1 wearing a hat, and entropy weighting
       would hand real weight to a duplicate. Measured on the cheap proxy first:
       if the lexicon is already collinear, a better classifier will be too.

THREE LEXICONS, MEASURED SEPARATELY -- the distinction is the point
    Reused from `src.intelligence.reddit_product_intel` rather than rewritten,
    so there is one definition. (That module is Reddit-specific and its Reddit
    data never joined the corpus, so these regexes are currently dead code. If
    f3 ships, the lexicon should move to a neutral home -- not refactored
    pre-emptively here, because it may not ship.)

        SPONSORED_RE   disclosure  -- the (1 - disclosed) term. E3b's territory.
        AFFILIATE_RE   commercial INTENT -- "use my link", "promo code", amzn.to
        PROMO_RE       promotional REGISTER -- "game-changer", "blown away"

    These are not interchangeable, and B is expected to treat them differently.
    Hype is a matter of TONE, which is exactly what a fabrication detector keys
    on, so PROMO_RE is the one at risk of duplicating f1. Affiliate intent is a
    matter of the author's COMMERCIAL RELATIONSHIP, evidenced by links and
    codes rather than adjectives -- much closer to what "sponsorship
    independence" is supposed to name, and much less likely to be collinear.
    If A and B come back "affiliate yes, hype no", that is a result: it says
    build f3 on commercial intent and leave register to f1.

KNOWN FALSE FRIEND, stated up front because it decides whether step C is
optional (it is not). `reddit_product_intel` documents it against its own
lexicon: a genuine enthusiast "will trip the promotional-language check".
PROMO_RE cannot separate a shill from someone who simply loves their
headphones, and AFFILIATE_RE will fire on people COMPLAINING about affiliate
spam. Nothing here is a validated measurement of promotional content; it is a
prevalence-and-variance probe on a proxy. The blinded stratified hand-check
(the design `build_f1_validation.py` already implements) is what would turn it
into one.

Run:  python -m src.eval.diagnose_f3_promo
      python -m src.eval.diagnose_f3_promo --phi-sample 0    (skip gate B unit-level)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.data.audit import _load_corpus
from src.intelligence.reddit_product_intel import (
    AFFILIATE_RE,
    PROMO_RE,
    SPONSORED_RE,
)

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
OUT_PATH = DATA_DIR / "eval" / "f3_promo_diagnosis.json"
SCORES_PATH = DATA_DIR / "eval" / "corpus_scores.json"

SEED = 42

LEXICONS = {
    "hype": PROMO_RE,
    "affiliate": AFFILIATE_RE,
    "disclosure": SPONSORED_RE,
}

# Gate thresholds. Stated as constants so the verdict is not eyeballed.
#
# VARY_SD_MIN: below this, the per-product rate is a constant in all but name.
#   0.01 = one unit in a hundred, which is smaller than the sampling noise on a
#   product with 200 units, so a spread under it cannot be distinguished from
#   noise anyway.
VARY_SD_MIN = 0.01
# COLLINEAR_MAX: above this at PRODUCT level, f3 is not carrying independent
#   information. 0.70 -> r^2 ~ 0.49, i.e. half the variance shared. Chosen
#   before seeing the numbers.
COLLINEAR_MAX = 0.70


def flag_units(rows: list[dict]) -> dict[str, np.ndarray]:
    """Boolean hit vector per lexicon, aligned to `rows`."""
    texts = [str(r.get("text", "")) for r in rows]
    return {
        name: np.array([bool(rx.search(t)) for t in texts], dtype=bool)
        for name, rx in LEXICONS.items()
    }


def per_product_rates(rows: list[dict], hits: np.ndarray) -> dict[str, float]:
    """Share of a product's units that the lexicon flags."""
    num: dict[str, int] = {}
    den: dict[str, int] = {}
    for r, h in zip(rows, hits):
        pid = r["product_id"]
        den[pid] = den.get(pid, 0) + 1
        num[pid] = num.get(pid, 0) + int(h)
    return {p: num[p] / den[p] for p in den}


def _spread(values: list[float]) -> dict:
    a = np.array(values, dtype=float)
    return {
        "n": int(a.size),
        "mean": float(a.mean()),
        "sd": float(a.std()),
        "min": float(a.min()),
        "p25": float(np.percentile(a, 25)),
        "median": float(np.median(a)),
        "p75": float(np.percentile(a, 75)),
        "max": float(a.max()),
        "share_zero": float((a == 0).mean()),
    }


def _pearson(x: list[float], y: list[float]) -> float:
    a, b = np.array(x, dtype=float), np.array(y, dtype=float)
    if a.size < 3 or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _rule(title: str) -> None:
    print()
    print("=" * 74)
    print(title)
    print("=" * 74)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phi-sample", type=int, default=8000,
                    help="units to score with the f1 detector for the "
                         "unit-level collinearity check; 0 skips it")
    args = ap.parse_args()

    _rule("E11  f3's P(promo) TERM -- prevalence, variance, and overlap with f1")

    rows, present = _load_corpus()
    if not rows:
        print("  No corpus cached.")
        return 1
    print(f"\n  corpus {len(rows)} units   {present}")

    hits = flag_units(rows)
    payload: dict = {"n_units": len(rows), "sources": present, "lexicons": {}}

    # ------------------------------------------------------- prevalence
    _rule("PREVALENCE -- how much is there at all?")
    sources = np.array([r.get("source", "amazon") for r in rows])
    print(f"  {'lexicon':<12}{'overall':>12}", end="")
    for s in sorted(present):
        print(f"{s:>12}", end="")
    print()
    for name, h in hits.items():
        rec = {"overall": float(h.mean()), "hits": int(h.sum()), "by_source": {}}
        print(f"  {name:<12}{h.mean() * 100:>11.3f}%", end="")
        for s in sorted(present):
            m = sources == s
            r = float(h[m].mean()) if m.any() else 0.0
            rec["by_source"][s] = r
            print(f"{r * 100:>11.3f}%", end="")
        print()
        payload["lexicons"][name] = rec

    print("\n  For scale, E3b's disclosure figure was 0.023% on a narrower")
    print("  pattern set. `disclosure` here is a WIDER regex than E3b's and is")
    print("  reported for continuity, not as a correction to it.")

    # ------------------------------------------------ GATE A: does it vary?
    _rule("GATE A  DOES IT VARY ACROSS PRODUCTS?")

    scorable: set[str] = set()
    if SCORES_PATH.exists():
        scored = json.loads(SCORES_PATH.read_text(encoding="utf-8"))
        scorable = {r["product_id"] for r in scored if not r["refused"]}
        print(f"  restricted to the {len(scorable)} products score_corpus "
              f"actually scored")
    else:
        print("  no corpus_scores.json -- using all products")

    for name, h in hits.items():
        rates = per_product_rates(rows, h)
        if scorable:
            rates = {p: v for p, v in rates.items() if p in scorable}
        if not rates:
            continue
        sp = _spread(list(rates.values()))
        payload["lexicons"][name]["per_product"] = sp
        verdict = "VARIES" if sp["sd"] >= VARY_SD_MIN else "near-constant"
        print(f"\n  {name}   [{verdict}]")
        print(f"    mean {sp['mean']:.4f}   sd {sp['sd']:.4f}   "
              f"range {sp['min']:.4f}-{sp['max']:.4f}")
        print(f"    p25 {sp['p25']:.4f}   median {sp['median']:.4f}   "
              f"p75 {sp['p75']:.4f}")
        print(f"    products with ZERO flagged units: "
              f"{sp['share_zero'] * 100:.1f}%")

    print(f"\n  gate: sd >= {VARY_SD_MIN} to count as varying.")

    # --------------------------------- GATE B: product-level overlap with f1
    _rule("GATE B  IS IT JUST f1 AGAIN?  (product level)")

    if not SCORES_PATH.exists():
        print("  no corpus_scores.json -- run score_corpus first")
    else:
        scored = json.loads(SCORES_PATH.read_text(encoding="utf-8"))
        f1_by_product = {
            r["product_id"]: r["factors"]["f1"]
            for r in scored
            if not r["refused"] and r["factors"].get("f1") is not None
        }
        print(f"  {len(f1_by_product)} products carry an f1.")
        print("  Both quantities use ALL units for the product -- f1 from")
        print("  score_corpus, the rate from the lexicon -- so no phi is")
        print("  recomputed here and nothing is subsampled.")
        payload["product_level_vs_f1"] = {}
        for name, h in hits.items():
            rates = per_product_rates(rows, h)
            common = [p for p in f1_by_product if p in rates]
            if len(common) < 3:
                continue
            r = _pearson([rates[p] for p in common],
                         [f1_by_product[p] for p in common])
            payload["product_level_vs_f1"][name] = {"r": r, "n": len(common)}
            flag = "" if not np.isfinite(r) or abs(r) < COLLINEAR_MAX \
                else "   <-- COLLINEAR"
            print(f"    r({name} rate, f1) = {r:+.3f}   n={len(common)}{flag}")

        print(f"\n  Expect NEGATIVE r: f1 = 1 - weighted mean phi, so a more")
        print("  promotional product should score LOWER on f1 if the two")
        print("  measure the same thing.")
        print(f"  gate: |r| > {COLLINEAR_MAX} at product level means f3 is not")
        print("  carrying independent information.")

    # ------------------------------------ GATE B: unit-level overlap with phi
    if args.phi_sample > 0:
        _rule("GATE B  IS IT JUST f1 AGAIN?  (unit level, phi vs flag)")
        from src.intelligence.fake_detect import get_detector

        rng = np.random.default_rng(SEED)
        n = min(args.phi_sample, len(rows))
        idx = rng.choice(len(rows), n, replace=False)
        sample = [rows[i] for i in idx]
        print(f"  scoring {n} units with the cached f1 detector...")
        det = get_detector()
        phi = det.phi([str(r.get("text", "")) for r in sample])

        payload["unit_level_vs_phi"] = {"n": n}
        for name, h in hits.items():
            hs = h[idx]
            if hs.sum() == 0:
                print(f"    {name:<12} no flagged units in the sample")
                continue
            r = _pearson(hs.astype(float).tolist(), phi.tolist())
            mean_hit = float(phi[hs].mean())
            mean_miss = float(phi[~hs].mean()) if (~hs).any() else float("nan")
            payload["unit_level_vs_phi"][name] = {
                "r": r, "n_flagged": int(hs.sum()),
                "mean_phi_flagged": mean_hit, "mean_phi_clean": mean_miss,
            }
            print(f"    {name:<12} r={r:+.3f}   n_flagged={int(hs.sum()):<6} "
                  f"mean phi  flagged {mean_hit:.3f}  clean {mean_miss:.3f}")

        print("\n  The two MEAN PHI columns are the readable version of r: if")
        print("  the detector already scores flagged text higher, f3's signal")
        print("  is inside f1 and the composite would double-count it.")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n  written to {OUT_PATH.relative_to(DATA_DIR.parent)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
