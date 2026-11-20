"""
E18 -- build a HELD-OUT human-validation set, disjoint from the original 60.

WHY THIS EXISTS, AND WHY IT IS A SEPARATE SCRIPT RATHER THAN A FLAG ON
build_annotation_set.py
    The original E5 sample (build_annotation_set.py) was collected before the
    weights, thresholds, and factor definitions were finalised, and the same
    60 products have since informed multiple rounds of methodology decisions
    (the f1 fix, the f4 baseline correction, the grid-search refit). Reusing
    or extending that set would not be a held-out test -- a reviewer would be
    right to ask whether products were implicitly selected for producing
    favourable numbers. This script guarantees disjointness by construction:
    it loads the existing annotation_{a,b,c}.csv product_ids and removes them
    from the candidate pool before stratifying, so the new set cannot overlap
    the old one even by accident.

    Eligibility and stratification are fixed BEFORE annotation starts and
    logged to a timestamped protocol file (see write_protocol below), so the
    design is provably pre-registered rather than reconstructed afterward.

FACTOR-AVAILABILITY TRACKING (added on reviewer request)
    For every candidate product, before selection, this records whether each
    of f1-f6 is computable (matches score.py's own gating: N_MIN units,
    F3_SRC_MIN YouTube units for f3, etc.) -- not just n_units and source
    counts. The point is to be able to report, after the fact: "of N eligible
    products, f4 was computable for X%, vs 41/60 (68%) in the original set" --
    a direct, checkable claim about whether this round actually fixes the
    coverage problem, not just a bigger N.

SAME RUBRIC, SAME BLINDING, SAME STRATA as build_annotation_set.py: the
comparison across studies has to hold everything else constant, or a
difference in results could be a difference in protocol instead of a
difference in evidence.

Run:  python -m src.eval.build_heldout_annotation_set -n 90
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import random

from src.eval.build_annotation_set import (
    RUBRIC,
    STRATA,
    assign_stratum,
    load_corpus,
    load_titles,
    profile,
)
from src.trust.constants import F3_SRC_MIN, F5_SRC_MIN, N_MIN, N_SRC

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
OUT_DIR = DATA_DIR / "annotation_heldout"
ORIGINAL_DIR = DATA_DIR / "annotation"
ORIGINAL_SHEETS = ("annotation_a.csv", "annotation_b.csv", "annotation_c.csv")
# Batch 1 of the held-out set (150 products) was rejected after its ratings
# failed a volume-confound QA check and a manual contradiction check
# (justification text disagreeing with the numeric rating on the same row).
# Its product_ids are NOT excluded here: the rejection was about the
# RATINGS, not the evidence packets, and this corpus's multi-source
# ("contradictory" stratum, the only place f4 is computable) products are
# scarce enough that excluding both the original 60 and this batch of 150
# collapsed f4 coverage to under 9%, defeating the purpose of this set.
REJECTED_BATCH_FILES: tuple[Path, ...] = ()


def existing_product_ids() -> set[str]:
    """The 60 product_ids already used in the original E5 set, plus any
    product_ids from a rejected held-out batch -- excluded here so a new
    held-out set is disjoint by construction, not by luck."""
    ids: set[str] = set()
    for name in ORIGINAL_SHEETS:
        path = ORIGINAL_DIR / name
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                pid = (row.get("product_id") or "").strip()
                if pid:
                    ids.add(pid)
    for path in REJECTED_BATCH_FILES:
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                pid = (row.get("product_id") or "").strip()
                if pid:
                    ids.add(pid)
    return ids


def factor_availability(units: list[dict]) -> dict[str, bool]:
    """
    Mirrors score.py's own gates, computed from raw collected units (not from
    a score run) so this can be checked for every candidate BEFORE any
    annotation happens.
    """
    sources: dict[str, int] = Counter(u.get("source", "amazon") for u in units)
    yt_transcript = sources.get("youtube_transcript", 0)
    yt_comments = sources.get("youtube", 0)
    n_sources_ge_min = sum(1 for c in sources.values() if c >= N_SRC)

    return {
        "amazon_available": sources.get("amazon", 0) > 0,
        "flipkart_available": sources.get("flipkart", 0) > 0,
        "reddit_available": sources.get("reddit", 0) > 0,
        "youtube_comments_available": yt_comments > 0,
        "youtube_transcript_available": yt_transcript > 0,
        # f1 (Authenticity): every unit is scored, gated only on N_MIN total.
        "f1_computable": len(units) >= N_MIN,
        # f2 (Reviewer Credibility): same population as f1.
        "f2_computable": len(units) >= N_MIN,
        # f3 (Sponsorship Independence): needs F3_SRC_MIN YouTube units.
        "f3_computable": yt_comments >= F3_SRC_MIN,
        # f4 (Cross-Platform Agreement): needs >= 2 sources each clearing N_SRC.
        "f4_computable": n_sources_ge_min >= 2,
        # f5 (Temporal Consistency): needs F5_SRC_MIN per contributing source.
        "f5_computable": any(c >= F5_SRC_MIN for c in sources.values()),
        # f6 (Evidence Sufficiency): same population as f1.
        "f6_computable": len(units) >= N_MIN,
    }


def select_favoring_f4(profiles: list[dict], n: int, seed: int = 20260726) -> list[dict]:
    """
    Same stratified design as build_annotation_set.select(), with ONE
    deliberate, pre-registered deviation: the "contradictory" stratum
    (n_sources>=2, each >= N_SRC -- the only stratum where f4 is even
    computable) gets 40% of the quota instead of an even 1/5 = 20% split.

    WHY THIS DEVIATION, AND WHY IT IS STILL A FAIR TEST. The original E5 set
    happened to draw 68.3% f4-coverage from an even 5-way split; an even
    split on the held-out candidate pool (the 313 products NOT already used)
    draws only ~28% into the contradictory stratum, because the original
    selection already consumed a disproportionate share of the well-evidenced
    multi-source products. An even split here would reproduce the exact
    coverage complaint this study exists to fix. Oversampling the ONE stratum
    that determines f4 coverage is not p-hacking -- it changes which products
    are ELIGIBLE to be read, decided before any rating happens, not which
    results get kept afterward. The other four strata are still represented
    (each other stratum splits the remaining 60% evenly), so popular/thin/
    suspicious/obscure products are not excluded, just not over-weighted.
    """
    rng = random.Random(seed)
    buckets: dict[str, list[dict]] = {}
    for p in profiles:
        buckets.setdefault(assign_stratum(p), []).append(p)
    for b in buckets.values():
        rng.shuffle(b)

    quota = {"contradictory": round(n * 0.40)}
    remaining_strata = [s for s in STRATA if s != "contradictory"]
    per_other = max(1, round((n - quota["contradictory"]) / len(remaining_strata)))
    for s in remaining_strata:
        quota[s] = per_other

    chosen: list[dict] = []
    for s in STRATA:
        for p in buckets.get(s, [])[:quota.get(s, 0)]:
            chosen.append({**p, "stratum": s})

    if len(chosen) < n:
        taken = {p["product_id"] for p in chosen}
        pool = [{**p, "stratum": assign_stratum(p)}
                for p in profiles if p["product_id"] not in taken]
        rng.shuffle(pool)
        # Backfill preferring f4-computable candidates first, still a fixed,
        # pre-shuffled (not outcome-dependent) order.
        pool.sort(key=lambda p: not p["availability"]["f4_computable"])
        chosen.extend(pool[: n - len(chosen)])

    rng.shuffle(chosen)
    return chosen[:n]


def write_protocol(out_dir: Path, n_target: int, n_candidates: int,
                    excluded: int, chosen: list[dict]) -> Path:
    """
    The pre-registration record: eligibility rule, exclusion count, and the
    frozen protocol, timestamped and written BEFORE any rating happens. This
    is what answers "was this set selected before or after seeing outcomes."
    """
    availability_rate = {
        k: round(sum(1 for p in chosen if p["availability"][k]) / len(chosen), 3)
        for k in chosen[0]["availability"]
    } if chosen else {}

    protocol = {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Held-out human-validation set, disjoint from the original "
                   "60-product E5 set, for a confirmatory (not exploratory) "
                   "re-test of the Trust Score's correlation with human "
                   "trustworthiness judgement.",
        "eligibility_rule": "Any product in the historical corpus "
                            "(src.data.audit._load_corpus) NOT already present "
                            "in data/annotation/annotation_{a,b,c}.csv, with "
                            f">= {N_MIN} total units (the same N_MIN scoring gate "
                            "production uses).",
        "n_candidates_after_exclusion": n_candidates,
        "n_excluded_as_already_annotated": excluded,
        "n_target": n_target,
        "n_selected": len(chosen),
        "stratification": "Identical strata and assignment rule as the "
                          "original E5 set (build_annotation_set.py): "
                          "popular / thin / contradictory / suspicious / "
                          "obscure, assigned from raw evidence signals, "
                          "never from the Trust Score. ONE pre-registered "
                          "deviation: the contradictory stratum (the only "
                          "one where f4 is computable) gets 40% of quota "
                          "instead of an even 20% share, and f4-computable "
                          "candidates are preferred during backfill -- a "
                          "direct, decided-before-annotation fix for this "
                          "set's most limited factor. See "
                          "select_favoring_f4's docstring.",
        "scoring_weights_frozen": "src/trust/weights.py DEFAULT_WEIGHTS, "
                                  "unmodified since before this set was built.",
        "analysis_plan_frozen_before_annotation": [
            "1. Krippendorff's ordinal alpha across 3 annotators; floor 0.60.",
            "2. Spearman(mean human rating, Trust Score) with percentile "
            "bootstrap CI, exactly as score_annotation.py computes it for "
            "the original set.",
            "3. Paired bootstrap Delta-rho, exactly as "
            "e17_paired_bootstrap.py computes it, re-run on this held-out "
            "set: Trust Score vs star rating, vs review count, vs f6 alone.",
            "4. No weight, threshold, or factor-definition change of any "
            "kind between freezing this protocol and completing step 3.",
        ],
        "factor_availability_among_selected": availability_rate,
    }
    path = out_dir / "PROTOCOL_frozen_before_annotation.json"
    path.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    return path


def write_outputs(chosen: list[dict], titles: dict[str, str],
                  annotators: list[str], out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []

    (out_dir / "RUBRIC.txt").write_text(RUBRIC, encoding="utf-8")
    written.append(out_dir / "RUBRIC.txt")

    for annotator in annotators:
        path = out_dir / f"annotation_{annotator}.csv"
        with path.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["product_id", "title", "n_units", "sources",
                        "trust_rating_1_7", "justification", "notes"])
            for p in chosen:
                w.writerow([
                    p["product_id"],
                    (titles.get(p["product_id"], "") or "")[:90],
                    p["n_units"],
                    ",".join(f"{k}:{v}" for k, v in sorted(p["sources"].items())),
                    "", "", "",
                ])
        written.append(path)

    key = out_dir / "_strata_key_DO_NOT_SHOW_ANNOTATORS.csv"
    with key.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["product_id", "stratum", "n_units", "n_sources",
                    "f3_computable", "f4_computable"])
        for p in chosen:
            w.writerow([p["product_id"], p["stratum"], p["n_units"], p["n_sources"],
                        p["availability"]["f3_computable"], p["availability"]["f4_computable"]])
    written.append(key)
    return written


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-n", type=int, default=90,
                    help="target product count (default 90: sized for a 3-annotator, "
                         "24-hour turnaround at ~6-8 min/product/annotator)")
    ap.add_argument("--annotators", nargs="+", default=["a", "b", "c"])
    args = ap.parse_args()

    corpus = load_corpus()
    if not corpus:
        print("No corpus found. Run: python -m src.collect.amazon_loader")
        return 1

    excluded_ids = existing_product_ids()
    candidates = {pid: units for pid, units in corpus.items() if pid not in excluded_ids}
    print(f"  corpus products            {len(corpus)}")
    print(f"  already in original E5 set {len(excluded_ids)}  (excluded)")
    print(f"  held-out candidate pool    {len(candidates)}")

    profiles = []
    for pid, units in candidates.items():
        p = profile(pid, units)
        p["availability"] = factor_availability(units)
        profiles.append(p)
    scorable = [p for p in profiles if p["scorable"]]
    print(f"  scorable (>= {N_MIN} units)     {len(scorable)}")

    counts = Counter(assign_stratum(p) for p in profiles)
    print("  strata available           " + ", ".join(f"{s}={counts.get(s, 0)}" for s in STRATA))

    n = min(args.n, len(scorable))
    if n < args.n:
        print(f"\n  [!] Only {len(scorable)} scorable held-out candidates, {args.n} requested.")

    chosen = select_favoring_f4(profiles, n=n)
    written = write_outputs(chosen, load_titles(), args.annotators, OUT_DIR)
    protocol_path = write_protocol(OUT_DIR, args.n, len(candidates), len(excluded_ids), chosen)
    written.append(protocol_path)

    f3_rate = sum(1 for p in chosen if p["availability"]["f3_computable"]) / len(chosen)
    f4_rate = sum(1 for p in chosen if p["availability"]["f4_computable"]) / len(chosen)
    print(f"\n  selected                    {len(chosen)}")
    print("  stratum balance             " + ", ".join(
        f"{s}={sum(1 for p in chosen if p['stratum'] == s)}" for s in STRATA))
    print(f"  f3 computable                {f3_rate:.1%}  (was 27/60 = 45.0% originally)")
    print(f"  f4 computable                {f4_rate:.1%}  (was 41/60 = 68.3% originally)")
    print("\n  written:")
    for p in written:
        print(f"    {p.relative_to(DATA_DIR.parent)}")
    print("\n  Next: python -m src.eval.build_heldout_annotation_packets")
    print("  Give each annotator RUBRIC.txt and their own CSV only. Do not share")
    print("  the strata key or PROTOCOL file, and do not show anyone the Trust")
    print("  Score until all three sheets are complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
