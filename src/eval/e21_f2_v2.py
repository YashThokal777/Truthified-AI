"""
E21 -- does credibility.py's opt-in v2 fix f2?

E8 (src/eval/diagnose_f2.py) found f2 near-constant across the corpus
(sd 0.021, range 0.377-0.501, no product above the 0.5 prior). v2 replaces
shrinkage with confidence-weighted voting, scales heavy-tailed counts
per platform, and adds a review-depth signal every platform has -- see
credibility.py's v2 section for the full rationale.

This script measures v1 and v2 side by side on three tests, and changes
nothing in production (CREDIBILITY_MODEL is switched in-process only):

  1. SPREAD -- product-level f2 across every scorable product in the
     historical corpus, and author-level c(u) by source.
  2. ZERO-SIGNAL -- an author with no observable signal must add no vote:
     adding such authors to a product must leave f2 unchanged, and a product
     with only such authors must get f2 = None, not a made-up number.
  3. HUMAN AGREEMENT -- Spearman rho of f2 (and of the Trust Score) against
     the E5 human ratings, v1 vs v2, plus a paired bootstrap on the
     difference.

ON TEST 3 -- EXPLORATORY, NOT CONFIRMATORY. v2's design was fixed before
this script looked at any human rating, and rho is reported from one run,
not tuned. But the E5 set is the same 58 products every earlier change was
also checked against, so a better rho here is a lead, not a result. The
confirmatory test is the frozen held-out set (data/annotation_heldout/,
E19), whose protocol forbids any factor change until it is analysed --
which is why v2 is opt-in and v1 remains the default.

HELD-OUT MODE (--heldout) is H2 of the E19 protocol amendment
(docs/e19_amendment_1_f2_v2.md): the same test 3, on the 90 held-out
products, run only after E19's own steps 1-3. --verify-lock checks that
every file H2 depends on still matches the hashes locked in that amendment.

Run:  python -m src.eval.e21_f2_v2
      python -m src.eval.e21_f2_v2 --verify-lock
      python -m src.eval.e21_f2_v2 --heldout      (after E19 only)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.collect.amazon_loader import opinion_unit_from_cache_dict
from src.data.audit import _load_corpus
from src.eval.e17_paired_bootstrap import _delta_ci
from src.eval.score_annotation import load_ratings, load_sheet_rows, spearman_with_ci
from src.eval.score_corpus import annotate_sentiment
from src.eval.score_e5_products import wanted_product_ids
from src.intelligence import credibility as CR
from src.preprocess.schema import OpinionUnit
from src.trust import factors as F
from src.trust.constants import N_MIN
from src.trust.score import compute_trust_score
from src.trust.weights import DEFAULT_WEIGHTS

ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = ROOT / "data" / "eval" / "e21_f2_v2.json"
HELDOUT_OUT = ROOT / "data" / "eval" / "e21_f2_v2_heldout.json"
HELDOUT_DIR = ROOT / "data" / "annotation_heldout"
AMENDMENT = ROOT / "docs" / "e19_amendment_1_f2_v2.md"
MODELS = ("v1", "v2")

# Every file the H2 computation depends on beyond what the original E19
# freeze already covers. Hashed with line endings normalised to LF, so a
# checkout's CRLF conversion (core.autocrlf) does not read as a change.
LOCKED_FILES = (
    "src/intelligence/credibility.py",
    "src/intelligence/credibility_ecdf.json",
    "src/intelligence/informativeness.py",
    "src/intelligence/heuristic_fabrication.py",
    "src/trust/factors.py",
    "src/preprocess/schema.py",
    "src/eval/e21_f2_v2.py",
    "src/eval/e17_paired_bootstrap.py",
    "src/eval/score_annotation.py",
)


def file_hash(rel: str) -> str:
    data = (ROOT / rel).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def verify_lock() -> bool:
    """Compare each LOCKED_FILES hash against the amendment's table."""
    locked = dict(re.findall(r"`([^`]+)` \| `([0-9a-f]{64})`", AMENDMENT.read_text(encoding="utf-8")))
    ok = True
    for rel in LOCKED_FILES:
        now = file_hash(rel)
        match = locked.get(rel) == now
        ok &= match
        print(f"  {'OK     ' if match else 'CHANGED'} {rel}")
    return ok


def load_products() -> dict[str, list]:
    rows, _ = _load_corpus()
    by = defaultdict(list)
    for r in rows:
        by[r["product_id"]].append(r)
    return {p: [opinion_unit_from_cache_dict(r) for r in rs]
            for p, rs in by.items() if len(rs) >= N_MIN}


def prepare(products: dict) -> None:
    """The same pipeline order score_corpus.py / score_e5_products.py run,
    minus credibility, which is applied per model below."""
    from src.intelligence import heuristic_fabrication, informativeness, relevance, sponsorship

    annotate_sentiment([u for us in products.values() for u in us])
    for us in products.values():
        if heuristic_fabrication.HEURISTIC_F1_ENABLED:
            heuristic_fabrication.apply_heuristic_fabrication(us)
        if relevance.HEURISTIC_RELEVANCE_ENABLED:
            relevance.apply_relevance_filter(us)
        informativeness.apply_informativeness(us)
        sponsorship.apply_sponsorship(us)


def use_model(model: str, products: dict) -> None:
    CR.CREDIBILITY_MODEL = model
    for us in products.values():
        CR.apply_credibility(us)


def _dist(vals) -> dict:
    a = np.asarray([v for v in vals if v is not None], dtype=float)
    if not a.size:
        return {"n": 0}
    return {"n": int(a.size), "mean": round(float(a.mean()), 4), "sd": round(float(a.std()), 4),
            "min": round(float(a.min()), 4), "p5": round(float(np.percentile(a, 5)), 4),
            "median": round(float(np.median(a)), 4), "p95": round(float(np.percentile(a, 95)), 4),
            "max": round(float(a.max()), 4), "share_above_0.5": round(float((a > 0.5).mean()), 4)}


# ------------------------------------------------------------------ test 1

def spread(products: dict) -> dict:
    out = {}
    for model in MODELS:
        use_model(model, products)
        f2 = [F.f2_reviewer_credibility(F.credible_subset(us)) for us in products.values()]
        by_source = defaultdict(list)
        for us in products.values():
            for u in us:
                by_source[u.source].append(u.author_credibility)
        d = _dist(f2)
        d["trust_points_swing"] = (round(100 * DEFAULT_WEIGHTS["f2"] * (d["max"] - d["min"]), 2)
                                   if d["n"] else None)
        out[model] = {"product_f2": d, "author_c_by_source": {s: _dist(v) for s, v in by_source.items()},
                      "products_without_f2": sum(v is None for v in f2)}
    return out


# ------------------------------------------------------------------ test 2

def zero_signal() -> dict:
    def unit(author, **kw):
        base = dict(text=kw.pop("text", "x"), source=kw.pop("source", "amazon"),
                    timestamp=datetime(2024, 1, 1, tzinfo=timezone.utc),
                    author_hash=author, rating=None, product_id="P")
        base.update(kw)
        return OpinionUnit(**base)

    detailed = "Battery lasted about 9 hours after 2 weeks of daily use, better than my old pair."
    known = [unit(f"k{i}", verified_purchase=True, helpful_vote=i, text=detailed) for i in range(3)]
    # unknown source: no rubric at all -> no signal under either model
    blind = [unit(f"z{i}", source="youtube_transcript", text="") for i in range(5)]
    out = {}
    for model in MODELS:
        CR.CREDIBILITY_MODEL = model
        a, b, c = list(known), list(known) + list(blind), list(blind)
        for us in (a, b, c):
            CR.apply_credibility(us)
        fa, fb, fc = (F.f2_reviewer_credibility(us) for us in (a, b, c))
        out[model] = {"f2_known_only": fa, "f2_known_plus_5_blind": fb, "f2_blind_only": fc,
                      "blind_authors_change_f2": abs(fa - fb) > 1e-12,
                      "blind_only_is_none": fc is None}
    return out


# ------------------------------------------------------------------ test 3

def human_agreement(products: dict, directory: Path | None = None) -> dict:
    """Test 3 on the E5 set (default) or on `directory`'s sheets (H2)."""
    ratings = load_ratings(directory) if directory else load_ratings()
    per = defaultdict(list)
    for r in ratings.values():
        for pid, v in r.items():
            per[pid].append(v)
    human = {p: float(np.mean(v)) for p, v in per.items() if len(v) == len(ratings)}
    # every sheet lists the same products; take them from the first
    ids = ([str(r["product_id"]).strip()
            for r in next(iter(load_sheet_rows(directory).values()))]
           if directory else wanted_product_ids())
    e5 = [p for p in ids if p in products and p in human]

    stored = {r["product_id"]: r for r in json.loads(
        (ROOT / "data" / "eval" / "corpus_scores.json").read_text(encoding="utf-8"))}

    res = {m: {} for m in MODELS}
    for model in MODELS:
        CR.CREDIBILITY_MODEL = model
        for p in e5:
            CR.apply_credibility(products[p])
            r = compute_trust_score(products[p])
            res[model][p] = (None if r["refused"] else r["trust_score"], r["factors"].get("f2"))

    # v1 here must reproduce the stored E5 scores, or nothing below means anything
    diffs = [abs(res["v1"][p][1] - stored[p]["factors"]["f2"]) for p in e5
             if p in stored and res["v1"][p][1] is not None and stored[p]["factors"].get("f2") is not None]

    out = {"n_products_rated": len(e5), "v1_replication_max_abs_f2_diff": max(diffs) if diffs else None}
    for label, idx in (("f2", 1), ("trust_score", 0)):
        both = [p for p in e5 if all(res[m][p][idx] is not None for m in MODELS)]
        y = np.array([human[p] for p in both])
        block = {}
        for m in MODELS:
            x = [res[m][p][idx] for p in both]
            rho, lo, hi, n = spearman_with_ci(x, y)
            block[m] = {"rho": round(rho, 4), "ci95": [round(lo, 4), round(hi, 4)], "n": n,
                        "excludes_zero": bool(lo > 0 or hi < 0)}
        d = _delta_ci(y, np.array([res["v2"][p][idx] for p in both]),
                      np.array([res["v1"][p][idx] for p in both]))
        block["delta_v2_minus_v1"] = {"delta": round(d["delta"], 4),
                                      "ci95": [round(v, 4) for v in d["delta_ci"]],
                                      "excludes_zero": d["excludes_zero"]}
        out[label] = block
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--heldout", action="store_true")
    ap.add_argument("--verify-lock", action="store_true")
    args = ap.parse_args(argv)
    if args.verify_lock:
        return 0 if verify_lock() else 1
    if args.heldout:
        if not verify_lock():
            print("  a locked file changed since the amendment -- H2 is no longer "
                  "the pre-registered test; not running it.")
            return 1
        wanted = {str(r["product_id"]).strip()
                  for r in next(iter(load_sheet_rows(HELDOUT_DIR).values()))}
        # every pipeline step is per product, so scoring only these is exact
        products = {p: us for p, us in load_products().items() if p in wanted}
        prepare(products)
        out = human_agreement(products, HELDOUT_DIR)
        CR.CREDIBILITY_MODEL = "v1"
        HELDOUT_OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(json.dumps(out, indent=1))
        return 0

    products = load_products()
    print(f"  {len(products)} scorable products, {sum(map(len, products.values())):,} units")
    prepare(products)
    out = {"spread": spread(products), "zero_signal": zero_signal(),
           "human_agreement": human_agreement(products),
           "production_model_unchanged": "v1"}
    CR.CREDIBILITY_MODEL = "v1"
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
