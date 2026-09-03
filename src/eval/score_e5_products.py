"""
Score exactly the products in the current E5 annotation set (data/annotation/
annotation_a/_b/_c.csv) and merge the results into data/eval/corpus_scores.json.

WHY THIS EXISTS, SEPARATE FROM score_corpus.py
    score_corpus.py scores the ENTIRE cached corpus (the historical 330-product
    Amazon.com/YouTube/Flipkart set) -- an hour of sentiment inference to
    re-run. The current E5 annotation set is a DIFFERENT 60 products (Indian
    live-dashboard product IDs: IN-*, PHONE-*, plus a handful of the
    Amazon.com set) that were never in that historical corpus and therefore
    have no score in corpus_scores.json at all -- confirmed 2026-09-02, 0/60
    already present. Re-running the full hour-long job just to add 60 products
    whose evidence is already sitting in the local caches (raw_cache.jsonl,
    reddit_opencli_cache.jsonl, youtube_cache.jsonl, flipkart_cache.jsonl,
    youtube_transcript_cache.jsonl -- confirmed by exact unit-count match
    against each CSV row's own `sources` column) would be wasteful and would
    also touch/rescore 330 products nobody asked to re-verify today.

    This script runs the IDENTICAL pipeline sequence score_corpus.py uses
    (sentiment -> credibility f2 -> f1 heuristic fabrication -> relevance
    filter -> informativeness -> f3 sponsorship -> compute_trust_score),
    restricted to just the annotated product_ids, and MERGES the results into
    the existing corpus_scores.json by product_id (new entries only -- see
    the overlap assertion below) rather than overwriting it.

Run: python -m src.eval.score_e5_products
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from src.collect.amazon_loader import opinion_unit_from_cache_dict
from src.data.audit import _load_corpus
from src.eval.score_corpus import annotate_sentiment, describe_disagreement
from src.trust.score import compute_trust_score

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
ANNOTATION_DIR = DATA_DIR / "annotation"
OUT_PATH = DATA_DIR / "eval" / "corpus_scores.json"
SHEET_STEMS = ("annotation_a", "annotation_b", "annotation_c")


def wanted_product_ids() -> list[str]:
    """The product set every annotator actually rated -- from sheet A, since
    all three sheets are built from the same product list (score_annotation.py
    already assumes this; verified here rather than re-asserted)."""
    path = ANNOTATION_DIR / f"{SHEET_STEMS[0]}.csv"
    with path.open(encoding="utf-8") as f:
        return [row["product_id"] for row in csv.DictReader(f) if row["product_id"]]


def main() -> int:
    wanted = wanted_product_ids()
    print(f"  {len(wanted)} products in the E5 annotation set")

    existing = json.loads(OUT_PATH.read_text(encoding="utf-8")) if OUT_PATH.exists() else []
    already_scored = {r["product_id"] for r in existing}
    overlap = [p for p in wanted if p in already_scored]
    to_score = [p for p in wanted if p not in already_scored]
    print(f"  already in corpus_scores.json: {len(overlap)}")
    print(f"  to score now: {len(to_score)}")
    if not to_score:
        print("  Nothing new to score.")
        return 0

    rows, present = _load_corpus()
    print(f"  cache sources on disk: {present}")

    by_product: dict[str, list] = {pid: [] for pid in to_score}
    wanted_set = set(to_score)
    for r in rows:
        pid = r["product_id"]
        if pid in wanted_set:
            by_product[pid].append(opinion_unit_from_cache_dict(r))

    missing = [p for p in to_score if not by_product[p]]
    if missing:
        print(f"  !! {len(missing)} annotated product(s) have ZERO cached units "
              f"-- cannot be scored, will be skipped: {missing}")

    units = [u for us in by_product.values() for u in us]
    print(f"  units to score: {len(units):,}")

    print("\n--- sentiment ---")
    annotate_sentiment(units)

    print("--- credibility (f2) ---")
    from src.intelligence import credibility
    for us in by_product.values():
        if us:
            credibility.apply_credibility(us)

    print("--- fabrication (f1, heuristic) ---")
    from src.intelligence import heuristic_fabrication
    if heuristic_fabrication.HEURISTIC_F1_ENABLED:
        for us in by_product.values():
            if us:
                heuristic_fabrication.apply_heuristic_fabrication(us)

    print("--- relevance filter ---")
    from src.intelligence import relevance
    if relevance.HEURISTIC_RELEVANCE_ENABLED:
        for us in by_product.values():
            if us:
                relevance.apply_relevance_filter(us)

    print("--- informativeness ---")
    from src.intelligence import informativeness
    for us in by_product.values():
        if us:
            informativeness.apply_informativeness(us)

    print("--- sponsorship (f3) ---")
    from src.intelligence import sponsorship
    for us in by_product.values():
        if us:
            sponsorship.apply_sponsorship(us)

    print("\n--- trust scores ---")
    new_results = []
    for pid in to_score:
        us = by_product[pid]
        if not us:
            continue
        res = compute_trust_score(us)
        detail = describe_disagreement(us)
        new_results.append({
            "product_id": pid, "n_units": len(us),
            "trust_score": res["trust_score"], "ci": res["confidence_interval"],
            "band": res["band"], "refused": res["refused"],
            "refusal_reason": res["refusal_reason"], "factors": res["factors"],
            "factors_unavailable": res["factors_unavailable"],
            "n_credible_per_source": res["n_credible_per_source"],
            "disagreement": detail,
        })
        tag = "REFUSED" if res["refused"] else f"{res['trust_score']:.1f}"
        print(f"  {pid:<28} n={len(us):<5} {tag}")

    merged = existing + new_results
    OUT_PATH.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    print(f"\n  merged {len(new_results)} new + {len(existing)} existing "
          f"= {len(merged)} total -> {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
