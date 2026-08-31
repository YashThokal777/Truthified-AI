"""
Score the real corpus end to end -- the first time f4 runs on collected data.

Everything before this point either scored synthetic units or scored one source,
and f4 (Cross-Platform Agreement) returns None with fewer than two qualifying
sources. So the project's headline factor has never produced a number from real
evidence. This script produces it.

WHAT IT DOES
    1. Loads every cached unit from every collector (Amazon + YouTube today).
    2. Restricts to products f4 can actually be computed for: >= N_SRC units in
       at least two sources. Total corpus size is irrelevant to this -- 52,000
       Amazon reviews on their own yield zero.
    3. Runs sentiment over those units, cached on disk by text hash so an
       interrupted run resumes instead of re-spending an hour of inference.
    4. Computes the full trust score per product and reports the f4 distribution.

f1's HISTORY, AND A STALENESS BUG IN THIS SCRIPT FIXED 2026-08-27
    phi came from the real detector (fake_detect.build_f1_detector, trained on
    Ott: human deception, 1,600 hotel reviews, 5-fold CV 0.831 accuracy / 0.905
    ROC-AUC) between 2026-08-03 and 2026-08-04, with the transfer to electronics
    flagged as unvalidated. build_f1_validation.py then ran and the transfer did
    not hold: ROC-AUC 0.550, 95% CI [0.419, 0.681], against 100 blind labels of
    this corpus. fake_detect.F1_ENABLED has been False since -- permanently, not
    provisionally, and it stays False.

    A label-free REPLACEMENT (src/intelligence/heuristic_fabrication.py,
    HEURISTIC_F1_ENABLED = True) has been live in the actual product --
    demo.py, src/api/main.py -- since 2026-08-20. THIS SCRIPT WAS NOT: it kept
    calling fake_detect.apply_fabrication, gated on the permanently-False
    F1_ENABLED, so f1 was silently skipped -- not "mostly None because the
    heuristic rarely fires" but never invoked at all -- for every evaluation
    run in between, INCLUDING the one behind this project's headline
    rho = -0.11 (E5) and the weight refit that found no allocation beats the
    synthetic baseline (E15, data/eval/e5_weights.json). Fixed here to call
    heuristic_fabrication instead, matching the live pipeline.

    THE SCORES IN data/eval/corpus_scores.json (and everything downstream of
    it -- e5_annotation.json, e5_weights.json, e6_baselines.json) PREDATE THIS
    FIX and were produced with f1 silently absent throughout. Re-run this
    script, then score_annotation.py, e6_baselines.py and e5_weights.py, before
    quoting any of those numbers as current: phi does not only feed f1, it sets
    the credible subset and omega for f2/f4/f5/f6, so every factor can move,
    not just the one that was missing.

WHAT IT DOES NOT DO
    f1 is unavailable (E9b) and f3 is unavailable by decision (E11), so both
    return None and score.py renormalises over what remains -- f2, f4, f5, f6.
    f2 is built but near-flat (see src/eval/diagnose_f2.py, E8). The trust scores
    printed here are therefore still not final results.

Run:  python -m src.eval.score_corpus
      python -m src.eval.score_corpus --limit 5      (a quick smoke test)
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

import numpy as np

from src.collect.amazon_loader import opinion_unit_from_cache_dict
from src.data.audit import _load_corpus, f4_eligible_products
from src.preprocess.schema import OpinionUnit
from src.trust import factors as F
from src.trust.constants import D0, N_MIN, N_SRC, SIGMA_CAL
from src.trust.score import compute_trust_score

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
SENTIMENT_CACHE = DATA_DIR / "sentiment_cache.jsonl"
OUT_PATH = DATA_DIR / "eval" / "corpus_scores.json"

BATCH_SIZE = 32
CHECKPOINT_EVERY = 20  # batches; ~640 units between flushes


# ------------------------------------------------------------------ sentiment
def _key(text: str) -> str:
    """
    Cache key. Hashing the text rather than keying on (product, index) means a
    unit scored once is never scored again even if the corpus is recollected in
    a different order -- and duplicate comment text across products costs one
    inference, not two.
    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def load_sentiment_cache() -> dict[str, dict]:
    if not SENTIMENT_CACHE.exists():
        return {}
    cache: dict[str, dict] = {}
    with SENTIMENT_CACHE.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue  # a torn final line from an interrupted run
            cache[row["key"]] = row
    return cache


def annotate_sentiment(units: list[OpinionUnit]) -> int:
    """
    Fill sentiment_label/sentiment_scores on every unit, running inference only
    for texts not already cached. Returns the number of new inferences.
    """
    cache = load_sentiment_cache()
    todo_idx = [i for i, u in enumerate(units) if _key(u.text) not in cache]
    print(f"  {len(units) - len(todo_idx)} cached, {len(todo_idx)} to infer")

    if todo_idx:
        from src.intelligence.sentiment import MODEL_NAME, analyze_sentiment_batch

        print(f"  model: {MODEL_NAME}")
        start = time.time()
        SENTIMENT_CACHE.parent.mkdir(parents=True, exist_ok=True)
        with SENTIMENT_CACHE.open("a", encoding="utf-8") as sink:
            for n, i in enumerate(range(0, len(todo_idx), BATCH_SIZE), 1):
                chunk = todo_idx[i:i + BATCH_SIZE]
                texts = [units[j].text for j in chunk]
                results = analyze_sentiment_batch(texts, batch_size=BATCH_SIZE)
                for j, res in zip(chunk, results):
                    row = {"key": _key(units[j].text), "label": res["label"],
                           "scores": res["scores"]}
                    cache[row["key"]] = row
                    sink.write(json.dumps(row) + "\n")
                if n % CHECKPOINT_EVERY == 0:
                    sink.flush()
                    done = min(i + BATCH_SIZE, len(todo_idx))
                    rate = done / max(time.time() - start, 1e-9)
                    eta = (len(todo_idx) - done) / max(rate, 1e-9)
                    print(f"    {done}/{len(todo_idx)}  {rate:.1f} units/s  "
                          f"eta {eta / 60:.1f} min")
        print(f"  inference done in {(time.time() - start) / 60:.1f} min")

    for u in units:
        row = cache.get(_key(u.text))
        if row:
            u.sentiment_label = row["label"]
            u.sentiment_scores = row["scores"]
    return len(todo_idx)


# --------------------------------------------------------------------- report
def _fmt_dist(d: tuple[float, float, float]) -> str:
    return f"pos {d[0]:.2f} / neu {d[1]:.2f} / neg {d[2]:.2f}"


def describe_disagreement(units: list[OpinionUnit]) -> Optional[dict]:
    """
    The arithmetic behind one product's f4, unpacked. f4 alone is a number
    between 0 and 1; what makes it reportable is being able to say WHICH source
    disagrees and in which direction.

    BOTH bases are reported, and they are not interchangeable:

      `distributions`  three-bin, including neutral. The READING view -- what a
                       person needs to see to understand the product, and the
                       only place the neutral rate f4 sets aside is visible.
      `directions`     two-bin, neutral abstaining. The basis f4 is COMPUTED on.

    `js_distance` is measured on `directions`, not on `distributions`. Computing
    it on the three-bin view would put a divergence next to an f4 that does not
    follow from it -- the reader would check exp(-d/D0) against the printed f4,
    find it does not reconcile, and be right to distrust both numbers.
    """
    credible = F.credible_subset(units)
    dists = F.source_sentiment_distributions(credible)
    directions = F.source_direction_distributions(credible)
    if len(directions) < 2:
        return None
    keys = sorted(directions)
    pairs = [(a, b, F.jensen_shannon_distance(directions[a], directions[b]))
             for i, a in enumerate(keys) for b in keys[i + 1:]]
    return {
        "distributions": {k: list(v) for k, v in dists.items()},
        "directions": {k: list(v) for k, v in directions.items()},
        "pairs": [{"a": a, "b": b, "js_distance": d} for a, b, d in pairs],
        "f4": F.f4_cross_platform_agreement(credible),
    }


def main(limit: Optional[int] = None) -> int:
    print("=" * 74)
    print("SCORING THE REAL CORPUS  (first f4 computation on collected data)")
    print("=" * 74)

    rows, present = _load_corpus()
    if not rows:
        print("  No corpus cached. Run: python -m src.collect.amazon_loader")
        return 1
    print(f"  sources on disk: {present}")

    # SCORE EVERY SCORABLE PRODUCT, not only the f4-eligible ones.
    #
    # This script filtered to f4-eligible products because it was written to
    # demonstrate f4 running on real data for the first time, and back then f1
    # was a hash and f2/f3 were unbuilt, so an f4-less product had nothing left
    # worth printing. That is no longer true: f1, f2, f5 and f6 all compute, and
    # F_MIN is 3. Keeping the filter meant reporting 111 products when 288 are
    # scorable -- and a reader would reasonably take 111 as the ceiling.
    #
    # f4-eligibility is still reported, because "which products can be checked
    # across platforms" is a real and much smaller number, and conflating it
    # with "which products can be scored" is what the old filter did implicitly.
    counts: dict[str, int] = defaultdict(int)
    for r in rows:
        counts[r["product_id"]] += 1
    scorable = sorted(p for p, n in counts.items() if n >= N_MIN)
    f4_ok = set(f4_eligible_products(rows))
    if not scorable:
        print(f"\n  No product has >= {N_MIN} units, so none can be scored.")
        return 1
    if limit:
        scorable = scorable[:limit]
    print(f"  scorable products (>= {N_MIN} units): {len(scorable)}")
    print(f"  ... of which f4-eligible (>= {N_SRC} in 2+ sources): "
          f"{len(f4_ok & set(scorable))}")

    eligible = scorable
    by_product: dict[str, list[OpinionUnit]] = defaultdict(list)
    wanted = set(eligible)
    for r in rows:
        if r["product_id"] in wanted:
            by_product[r["product_id"]].append(opinion_unit_from_cache_dict(r))
    units = [u for us in by_product.values() for u in us]
    print(f"  units to score: {len(units):,}")

    print("\n--- sentiment ---")
    annotate_sentiment(units)

    # Credibility is scored per product, not corpus-wide: the n_reviews signal
    # counts how often an author appears in THIS product's evidence, which is a
    # different and more informative quantity than their global history.
    print("\n--- credibility (f2) ---")
    from src.intelligence import credibility

    for us in by_product.values():
        credibility.apply_credibility(us)
    print(credibility.describe(units))

    # ------------------------------------------------------------ f1 (phi)
    # Applied here, as a pipeline step, for the same reason credibility is:
    # compute_trust_score must not carry a heavy model import, and "did a real
    # phi get used?" should be answerable by reading the pipeline.
    #
    # HEURISTIC, NOT fake_detect -- CHANGED 2026-08-27. This script called
    # fake_detect.apply_fabrication (gated on fake_detect.F1_ENABLED, which
    # has been False since 2026-08-04) for every run up to and including
    # the corpus_scores.json / e5_weights.json / e6_baselines.json this
    # project's headline rho = -0.11 was measured against. That means f1
    # was NEVER COMPUTED AT ALL for any of those numbers -- not "mostly
    # None because the label-free signals rarely fire" (the live app's
    # honest failure mode) but literally skipped, `apply_fabrication`
    # never called, every unit's fabrication_prob left at None by this
    # script specifically. demo.py and src/api/main.py have both called
    # heuristic_fabrication.apply_heuristic_fabrication (HEURISTIC_F1_
    # ENABLED = True) since 2026-08-20 -- this script was simply never
    # updated to match, and every evaluation run since then has silently
    # been measuring a version of the pipeline the live app does not run.
    # See E5/E6/E15's own re-run notes (data/eval/*.json) for what changed
    # once this was fixed.
    print("\n--- fabrication (f1) ---")
    from src.intelligence import heuristic_fabrication

    if heuristic_fabrication.HEURISTIC_F1_ENABLED:
        n_scored = 0
        for us in by_product.values():
            n_scored += heuristic_fabrication.apply_heuristic_fabrication(us)
        phis = [u.fabrication_prob for u in units
                if getattr(u, "fabrication_prob", None) is not None]
        if phis:
            arr = np.array(phis)
            print(f"  scored {n_scored:,} units   mean phi {arr.mean():.4f}   "
                  f"median {np.median(arr):.4f}")
            print(f"  flagged at TAU_FAB: {(arr >= 0.5).mean():.2%}")
        print("  label-free heuristic (src/intelligence/heuristic_fabrication.py): "
              "cross-account duplicates, rating/sentiment mismatch, templated "
              "language, timing bursts, new-account-no-detail -- max-combined. "
              "fake_detect's supervised classifier remains disabled "
              "(F1_ENABLED = False): 0.508 AUC, human-verified, does not "
              "transfer from hotel-review deception to this corpus.")
    else:
        print("  HEURISTIC_F1_ENABLED is False -- f1 will report unavailable.")

    # Relevance filter -- excludes units that are not opinions about the
    # product at all (video/creator praise, bare questions, off-topic
    # remarks) from credible_subset, hence from f2/f5/f6/sentiment. See
    # src/intelligence/relevance.py's own docstring for what motivated
    # this (E17's error analysis) and its measured precision/recall.
    print("\n--- relevance filter ---")
    from src.intelligence import relevance

    if relevance.HEURISTIC_RELEVANCE_ENABLED:
        n_rel_scored = 0
        for us in by_product.values():
            n_rel_scored += relevance.apply_relevance_filter(us)
        irrs = [u.irrelevance_prob for u in units
                if getattr(u, "irrelevance_prob", None) is not None]
        if irrs:
            arr = np.array(irrs)
            print(f"  scored {n_rel_scored:,} units   "
                  f"flagged at TAU_RELEVANCE: {(arr > 0.5).mean():.2%}")
    else:
        print("  HEURISTIC_RELEVANCE_ENABLED is False -- filter will not run.")

    # Informativeness -- how much a unit actually SAYS, independent of
    # relevance/genuineness. REPORTING ONLY: feeds the Evidence Quality
    # dashboard panel, never f6 itself (see f6_evidence_sufficiency_weighted's
    # own docstring in factors.py for why production f6 stays baseline until
    # E5 validates the weighted variant).
    print("\n--- informativeness ---")
    from src.intelligence import informativeness

    n_info_scored = 0
    for us in by_product.values():
        n_info_scored += informativeness.apply_informativeness(us)
    tiers = Counter(u.informativeness for u in units
                    if getattr(u, "informativeness", None) is not None)
    print(f"  scored {n_info_scored:,} units   {dict(tiers)}")

    # f3 (sponsorship) -- ground truth, not a classifier: YouTube's own
    # creator-declared paid-promotion flag, joined to comments by video id.
    print("\n--- sponsorship (f3) ---")
    from src.intelligence import sponsorship

    n_spon = 0
    for us in by_product.values():
        n_spon += sponsorship.apply_sponsorship(us)
    if n_spon:
        flagged = sum(1 for u in units if getattr(u, "video_sponsored", None))
        print(f"  resolved {n_spon:,} YouTube units to a video declaration")
        print(f"  from a DECLARED paid promotion: {flagged:,} "
              f"({flagged / max(n_spon, 1):.2%})")
        print(f"  {sponsorship.F3_PROVENANCE}")
    else:
        print("  No video declarations resolved -- f3 will report unavailable.")
        print("  Run: python -m src.collect.youtube_video_meta")

    print("\n--- trust scores ---")
    results = []
    for pid in eligible:
        us = by_product[pid]
        res = compute_trust_score(us)
        detail = describe_disagreement(us)
        results.append({"product_id": pid, "n_units": len(us),
                        "trust_score": res["trust_score"],
                        "ci": res["confidence_interval"],
                        "band": res["band"],
                        "refused": res["refused"],
                        "refusal_reason": res["refusal_reason"],
                        "factors": res["factors"],
                        "factors_unavailable": res["factors_unavailable"],
                        "n_credible_per_source": res["n_credible_per_source"],
                        "disagreement": detail})

    scored = [r for r in results if not r["refused"]]
    refused = [r for r in results if r["refused"]]
    f4s = [r["factors"]["f4"] for r in scored if r["factors"].get("f4") is not None]

    print(f"  scored {len(scored)}, refused {len(refused)}")
    if refused:
        reasons = defaultdict(int)
        for r in refused:
            reasons[(r["refusal_reason"] or "")[:60]] += 1
        for reason, n in sorted(reasons.items(), key=lambda kv: -kv[1]):
            print(f"    {n:>3}x  {reason}")

    if f4s:
        s = sorted(f4s)
        print(f"\n  f4 over {len(f4s)} product(s)")
        print(f"    min {s[0]:.3f}   p25 {s[len(s)//4]:.3f}   median {s[len(s)//2]:.3f}"
              f"   p75 {s[3*len(s)//4]:.3f}   max {s[-1]:.3f}")
        print(f"    mean {sum(s)/len(s):.3f}")
        print(f"\n    D0 = {D0}, so f4 = exp(-d/{D0}): d=0 -> 1.00, d=0.35 -> 0.37,")
        print("    d=0.70 -> 0.14. A flat spread near 1.0 would mean the mapping is")
        print("    still too generous and is not discriminating between products.")

        by_f4 = sorted((r for r in scored if r["factors"].get("f4") is not None),
                       key=lambda r: r["factors"]["f4"])
        print("\n  most cross-platform disagreement:")
        print("    'dir' is the two-bin basis f4 is computed on -- neutral mass")
        print("    abstains rather than counting as a third position. The three-bin")
        print("    figures are shown because the neutral rate f4 sets aside is")
        print("    something a reader must be able to see, not because f4 uses it.")
        for r in by_f4[:5]:
            d = r["disagreement"]
            ts = "" if r["trust_score"] is None else f"  TS={r['trust_score']:.1f}"
            print(f"    {r['product_id']}  f4={r['factors']['f4']:.3f}{ts}")
            directions = d.get("directions", {})
            for src, dist in sorted(d["distributions"].items()):
                dir_ = directions.get(src)
                dir_s = "" if dir_ is None else f"   dir pos {dir_[0]:.2f} / neg {dir_[1]:.2f}"
                print(f"        {src:<9} {_fmt_dist(tuple(dist))}"
                      f"  (n={r['n_credible_per_source'].get(src, 0)}){dir_s}")
        print("\n  least:")
        for r in by_f4[-3:]:
            print(f"    {r['product_id']}  f4={r['factors']['f4']:.3f}")

    tss = sorted(r["trust_score"] for r in scored if r["trust_score"] is not None)
    if tss:
        print(f"\n  trust score  min {tss[0]:.1f}  median {tss[len(tss)//2]:.1f}  "
              f"max {tss[-1]:.1f}")
        widths = [r["ci"][1] - r["ci"][0] for r in scored if r["ci"]]
        if widths:
            widths.sort()
            print(f"  CI width     median {widths[len(widths)//2]:.1f} points "
                  f"(SIGMA_CAL = {SIGMA_CAL}, fitted on out-of-fold Ott\n"
                  f"               residuals -- a fitted basis, not a validated one)")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n  written to {OUT_PATH.relative_to(DATA_DIR.parent)}")

    # Derived, not hardcoded. This block asserted "f1 and f3 are UNAVAILABLE"
    # and "f4 on only 84 of 329" for a day after both stopped being true, which
    # is the specific way a hand-written caveat fails: it survives the change it
    # describes and keeps printing with authority.
    missing = defaultdict(int)
    for r in results:
        for k in (r.get("factors_unavailable") or []):
            missing[k] += 1
    n_scored = len(results)
    print(f"\n  CAVEAT: of {n_scored} scored products, factors unavailable:")
    for k in sorted(missing):
        print(f"    {k}  on {missing[k]}/{n_scored}")
    print("  Everything else was computed. What that is worth, factor by factor:")
    print("  f1: OFF since 2026-08-04 (E9b). The Ott-trained detector scores")
    print("      0.905 AUC on hotel reviews and 0.550 [0.419, 0.681] on 100 blind")
    print("      labels of THIS corpus -- an interval containing chance. Switched")
    print("      off rather than reported, because phi also set the credible")
    print("      subset and omega for f2/f4/f5/f6, so a near-chance cut was")
    print("      dropping ~8% of units from every factor, not just from f1.")
    print("  f3: REBUILT 2026-08-04 (E12) on YouTube's creator-declared paid-")
    print("      promotion flag -- ground truth, not a classifier. Computable")
    print("      for products with >= F3_SRC_MIN youtube units. It UNDER-counts:")
    print("      the flag is self-declared, so a high f3 means 'no DECLARED")
    print("      sponsorship', never 'no sponsorship'.")
    print("  f6: saturated (>= 0.99) for ~56% of products; its ceiling is")
    print("      MAX_REVIEWS_PER_PRODUCT, a collection choice, not a property.")
    print()
    print("  f2 is built but structurally near-flat. Amazon supplies at most 4")
    print("  signals per unit against K_SHRINK=5, so the prior holds >= 5/9 of the")
    print("  weight for every unit and c is bounded to [0.278, 0.722] by")
    print("  construction -- observed range 0.297-0.618, i.e. f2 is already at its")
    print("  structural limit rather than being held back by the data. YouTube")
    print("  sits exactly at the prior: like_count is only persisted for units")
    print("  collected after 2026-07-28. Whether K_SHRINK=5 is right when a source")
    print("  can only ever offer 4 signals is a calibration question worth asking.")
    return 0


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Score the real corpus")
    ap.add_argument("--limit", type=int, default=None,
                    help="only score this many products (smoke test)")
    args = ap.parse_args()
    raise SystemExit(main(limit=args.limit))
