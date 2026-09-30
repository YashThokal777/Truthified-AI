"""
E24 -- does the Product Score's review-only part agree with expert ratings?

Pre-registered in docs/e24_product_score_prereg.md (2026-09-25) before any
Product Score was compared with any expert rating. This script refuses to
run unless that document still hashes to PREREG_SHA256 below, so the
analysis can't drift from what was registered.

    python -m src.eval.e24_product_score --verify-lock
    python -m src.eval.e24_product_score                     # cached expert ratings only
    python -m src.eval.e24_product_score --collect-experts   # LIVE: ~2 Google searches per
                                                             # product in the owner's Chrome

Only the review-only part is tested (sentiment + features + stars, with
expert ratings left out and the rest renormalised, exactly as the live code
does when no rating exists) -- expert ratings are an INPUT to the full score,
so testing that against them would be circular. See the pre-registration.

Products: the E5 development set, evidence from the stored corpus (no live
collection). The E19 held-out set is never read.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PREREG = ROOT / "docs" / "e24_product_score_prereg.md"
PREREG_SHA256 = "437730f881e1d8b6226ab5038ef328305457b1afa59a3024d7dd507549866c83"
OUT_PATH = ROOT / "data" / "eval" / "e24_product_score.json"
PRODUCTS_CSV = ROOT / "data" / "annotation" / "annotation_a.csv"

MIN_EXPERT_RATINGS = 2
MIN_PRODUCTS = 25
SENSITIVITY = (0.8, 1.2)
REVIEW_ONLY = ("sentiment", "aspects", "stars")


def prereg_hash() -> str:
    """SHA-256 of the pre-registration with line endings normalised -- git on
    Windows rewrites LF as CRLF on checkout, which must not break the lock."""
    return hashlib.sha256(PREREG.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def verify_lock() -> bool:
    ok = PREREG.exists() and prereg_hash() == PREREG_SHA256
    print(f"  pre-registration {'matches the lock' if ok else 'DOES NOT match the lock -- refusing to run'}")
    return ok


def load_products() -> list[tuple[str, str]]:
    with PRODUCTS_CSV.open(encoding="utf-8") as f:
        return [(r["product_id"], r["title"]) for r in csv.DictReader(f) if r["product_id"]]


def load_units(wanted: set[str]) -> dict[str, list]:
    from src.collect.amazon_loader import opinion_unit_from_cache_dict
    from src.data.audit import _load_corpus

    rows, _ = _load_corpus()
    by = defaultdict(list)
    for r in rows:
        if r["product_id"] in wanted:
            by[r["product_id"]].append(opinion_unit_from_cache_dict(r))
    return dict(by)


def prepare(units_by: dict[str, list], titles: dict[str, str]) -> dict[str, tuple]:
    """The live pipeline's order (services._assess), per product -> (units, result, aspects)."""
    from src.api.services import _aspect_breakdown
    from src.eval.score_corpus import annotate_sentiment
    from src.intelligence import (absa, credibility, heuristic_fabrication, informativeness,
                                  relevance, sponsorship)
    from src.intelligence.aspect_taxonomy import detect_category, patterns_for
    from src.trust import factors as F
    from src.trust.score import compute_trust_score

    annotate_sentiment([u for us in units_by.values() for u in us])
    out = {}
    for pid, us in units_by.items():
        credibility.apply_credibility(us)
        heuristic_fabrication.apply_heuristic_fabrication(us)
        relevance.apply_relevance_filter(us)
        informativeness.apply_informativeness(us)
        sponsorship.apply_sponsorship(us)
        absa.apply_absa(us, patterns=patterns_for(detect_category(titles[pid])))
        result = compute_trust_score(us)
        aspects = [] if result.get("refused") else _aspect_breakdown(us, F, titles[pid])
        out[pid] = (us, result, aspects)
    return out


def review_only_score(units, result, aspects, weights=None):
    from src.intelligence import product_score as PS

    original = dict(PS.WEIGHTS)
    try:
        if weights:
            PS.WEIGHTS.update(weights)
        return PS.compute_product_score(units, result, aspects, experts=None)
    finally:
        PS.WEIGHTS.clear()
        PS.WEIGHTS.update(original)


def raw_stars(units) -> float | None:
    stars = [u.rating for u in units if u.source == "amazon" and isinstance(u.rating, (int, float))]
    return 100 * (sum(stars) / len(stars) - 1) / 4 if stars else None


def expert_ratings(title: str, collect: bool) -> dict:
    from src.collect.expert_reviews import cached_expert_reviews, collect_expert_reviews

    data = collect_expert_reviews(title) if collect else cached_expert_reviews(title)
    return (data or {}).get("ratings") or {"n": 0, "mean": None, "items": []}


def main(argv: list[str] | None = None) -> int:
    from src.eval.e17_paired_bootstrap import _delta_ci
    from src.eval.score_annotation import spearman_with_ci

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--verify-lock", action="store_true", help="check the pre-registration hash and exit")
    ap.add_argument("--collect-experts", action="store_true",
                    help="LIVE: search for expert reviews (Google via the owner's Chrome) for uncached products")
    args = ap.parse_args(argv)

    if not verify_lock():
        return 2
    if args.verify_lock:
        return 0

    products = load_products()
    titles = dict(products)
    prepared = prepare(load_units(set(titles)), titles)
    print(f"  {len(prepared)} of {len(products)} E5 products have evidence in the corpus")

    rows = []
    for pid, (units, result, aspects) in prepared.items():
        ps = review_only_score(units, result, aspects)
        ratings = expert_ratings(titles[pid], args.collect_experts)
        rows.append({"product_id": pid, "title": titles[pid],
                     "review_only": ps.get("score") if ps.get("available") else None,
                     "reliable": bool(ps.get("reliable")), "refused": bool(result.get("refused")),
                     "raw_stars": raw_stars(units),
                     "expert_n": ratings["n"], "expert_mean": ratings["mean"]})

    included = [r for r in rows if r["expert_n"] >= MIN_EXPERT_RATINGS and not r["refused"]
                and r["review_only"] is not None and r["reliable"] and r["raw_stars"] is not None]
    n = len(included)
    report = {"experiment": "E24", "run_at": datetime.now(timezone.utc).isoformat(),
              "prereg": str(PREREG.relative_to(ROOT)), "prereg_sha256": PREREG_SHA256,
              "n_products": len(rows), "n_included": n, "min_products": MIN_PRODUCTS,
              "expert_lookup": "live" if args.collect_experts else "cache only", "rows": rows}

    if n < MIN_PRODUCTS:
        report["outcome"] = "underpowered"
        report["summary"] = (f"Only {n} products met the inclusion rule (need {MIN_PRODUCTS}); "
                             "no conclusion is drawn, per the pre-registration.")
    else:
        pids = [r["product_id"] for r in included]
        y = np.array([r["expert_mean"] for r in included], float)
        a = np.array([r["review_only"] for r in included], float)
        b = np.array([r["raw_stars"] for r in included], float)
        rho, lo, hi, _ = spearman_with_ci(a, y)
        report["h1"] = {"rho": rho, "ci": [lo, hi], "supported": bool(lo > 0)}
        s_rho, s_lo, s_hi, _ = spearman_with_ci(b, y)
        report["h2"] = {"raw_stars_rho": s_rho, "raw_stars_ci": [s_lo, s_hi], **_delta_ci(y, a, b)}
        sens = []
        for key in REVIEW_ONLY:
            for factor in SENSITIVITY:
                from src.intelligence import product_score as PS

                scores = []
                for pid in pids:
                    units, result, aspects = prepared[pid]
                    ps = review_only_score(units, result, aspects, {key: PS.WEIGHTS[key] * factor})
                    scores.append(ps["score"])
                r, l, h, _ = spearman_with_ci(np.array(scores, float), y)
                sens.append({"weight": key, "factor": factor, "rho": r, "ci": [l, h]})
        report["sensitivity"] = sens
        robust = report["h1"]["supported"] and all(s["ci"][0] > 0 for s in sens)
        report["outcome"] = ("supported_robust" if robust else
                             "supported_not_robust" if report["h1"]["supported"] else "not_supported")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    print(f"  outcome: {report['outcome']} (n = {n})  ->  {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
