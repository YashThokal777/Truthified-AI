"""
E29 -- does Trust Score v2 agree with human judgement better than v1?

WHAT v2 IS
    src/trust/score_v2.py. Three changes, each answering a failure E5 exposed:
    off-topic threads removed and conversational units relevance-weighted
    (src/intelligence/topicality.py, calibrated label-free by E28), evidence
    sufficiency applied as a gate instead of an additive 12% term, and the
    redesigned reviewer-credibility estimator (credibility v2, E21).

STATUS OF THIS RESULT -- READ BEFORE QUOTING A NUMBER FROM IT
    EXPLORATORY. The 58 E5 products are the set v1's failures were diagnosed
    on, and v2 was designed after reading the annotators' justifications for
    those same products. No constant in v2 was FITTED to a human rating --
    tau, a and b come from unrated products, the factor weights are v1's,
    KAPPA is v1's -- but the design choices were informed by this set, so an
    improvement here is expected and is not confirmation. The confirmatory
    test is H3 in docs/e19_amendment_2_trust_v2.md, on the 90 held-out
    products, run with --heldout once they are rated.

    To make the extent of the search visible rather than leave it implied:
    `design_variants_examined` in the output records how many scoring
    variants were looked at on E5 while v2 was being designed, and the
    ablation table reports every component, including the ones that add
    nothing.

WHAT IS REPORTED
    1. Replication: v1 recomputed here must equal the stored E5 scores.
    2. Ablation ladder, each rung's Spearman rho against the mean human
       rating with a bootstrap CI and a paired Delta-rho against v1.
    3. v2 against the comparisons the paper already makes for v1: star
       rating, review count, v1's f6 alone, and v2's own gate alone.
    4. Sensitivity of v2's rho to tau_group across a wide range, so the
       result can be seen not to sit on a knife edge.
    5. What the v2 refusal gate does: which products it declines and how
       humans rated them.

    The correlation uses `raw_score` (the gated score before the refusal
    gate) so that v1 and v2 are compared on the SAME 58 products. The
    scored-only subset is reported alongside.

Run:  python -m src.eval.e29_trust_v2
      python -m src.eval.e29_trust_v2 --heldout        (H3, after E19 step 3)
      python -m src.eval.e29_trust_v2 --print-lock     (hash table for the amendment)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.collect.amazon_loader import opinion_unit_from_cache_dict
from src.data.audit import _load_corpus
from src.eval.e17_paired_bootstrap import _delta_ci
from src.eval.e28_topicality import load_titles
from src.eval.e6_baselines import load_meta, load_unit_counts
from src.eval.score_annotation import (
    load_factors,
    load_ratings,
    load_sheet_rows,
    load_trust_scores,
    spearman_with_ci,
)
from src.eval.score_corpus import annotate_sentiment
from src.eval.score_e5_products import wanted_product_ids
from src.intelligence import credibility as CR
from src.intelligence import topicality
from src.trust import factors as F
from src.trust.score import _weighted_sum, compute_trust_score
from src.trust.score_v2 import compute_trust_score_v2, f6_usable_evidence, gated_score
from src.trust.weights import DEFAULT_WEIGHTS

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "eval" / "e29_trust_v2.json"
SCORES_OUT = ROOT / "data" / "eval" / "trust_v2_e5_scores.json"
HELDOUT_OUT = ROOT / "data" / "eval" / "e29_trust_v2_heldout.json"
HELDOUT_DIR = ROOT / "data" / "annotation_heldout"
AMENDMENT = ROOT / "docs" / "e19_amendment_2_trust_v2.md"

# Scoring variants looked at on E5 during design (gate forms, informativeness
# weighting, hard vs soft relevance, threshold values, which quality factors
# enter Q, source-weighted counts). Counted from the design session's four
# exploration passes (11 + 33 + 19 + 18) so the search is on the record.
DESIGN_VARIANTS_EXAMINED = 81

TAU_SWEEP = (0.15, 0.175, 0.20, 0.225, 0.25, 0.275, 0.30, 0.325, 0.35)

LOCKED_FILES = (
    "src/intelligence/topicality.py",
    "src/intelligence/topicality_calibration.json",
    "src/trust/score_v2.py",
    "src/trust/score.py",
    "src/trust/factors.py",
    "src/trust/weights.py",
    "src/trust/constants.py",
    "src/trust/bootstrap.py",
    "src/intelligence/credibility.py",
    "src/intelligence/credibility_ecdf.json",
    "src/intelligence/relevance.py",
    "src/intelligence/heuristic_fabrication.py",
    "src/intelligence/informativeness.py",
    "src/intelligence/sponsorship.py",
    "src/intelligence/embeddings.py",
    "src/preprocess/schema.py",
    "src/eval/e29_trust_v2.py",
    "src/eval/e17_paired_bootstrap.py",
    "src/eval/score_annotation.py",
)


# ------------------------------------------------------------------ locking

def file_hash(rel: str) -> str:
    data = (ROOT / rel).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def lock_table() -> str:
    return "\n".join(f"| `{rel}` | `{file_hash(rel)}` |" for rel in LOCKED_FILES)


def verify_lock() -> bool:
    if not AMENDMENT.exists():
        print(f"  {AMENDMENT} not found")
        return False
    locked = dict(re.findall(r"`([^`]+)` \| `([0-9a-f]{64})`",
                             AMENDMENT.read_text(encoding="utf-8")))
    ok = True
    for rel in LOCKED_FILES:
        match = locked.get(rel) == file_hash(rel)
        ok &= match
        print(f"  {'OK     ' if match else 'CHANGED'} {rel}")
    return ok


# ------------------------------------------------------------------ pipeline

def load_units(wanted: set[str]) -> dict[str, list]:
    rows, _ = _load_corpus()
    by = defaultdict(list)
    for r in rows:
        if r["product_id"] in wanted:
            by[r["product_id"]].append(opinion_unit_from_cache_dict(r))
    return dict(by)


def title_similarities(products: dict[str, list], titles: dict[str, str]) -> dict[str, list]:
    """One encoder pass per product, reused by every variant and every tau."""
    out = {}
    for pid, units in products.items():
        out[pid] = topicality.similarities(units, titles.get(pid, ""))
    return out


def run_variant(wanted: set[str], titles: dict, sims: dict, *, topical: bool,
                soft: bool = True, cred_model: str = "v1", tau=None) -> dict[str, dict]:
    """Score every wanted product under one configuration, from fresh units."""
    from src.intelligence import heuristic_fabrication, informativeness, relevance, sponsorship

    products = load_units(wanted)
    annotate_sentiment([u for us in products.values() for u in us])
    out = {}
    CR.CREDIBILITY_MODEL = cred_model
    try:
        for pid, units in products.items():
            ledger = None
            if topical:
                ledger = topicality.apply_topicality(units, titles.get(pid, ""),
                                                     sims=sims.get(pid), tau_group=tau)
                if not soft:
                    for u in units:
                        if u.relevance_weight > 0:
                            u.relevance_weight = 1.0
            if heuristic_fabrication.HEURISTIC_F1_ENABLED:
                heuristic_fabrication.apply_heuristic_fabrication(units)
            if relevance.HEURISTIC_RELEVANCE_ENABLED:
                relevance.apply_relevance_filter(units)
            informativeness.apply_informativeness(units)
            sponsorship.apply_sponsorship(units)
            CR.apply_credibility(units)

            credible = F.credible_subset(units)
            fv = F.compute_all_factors(units, credible)
            gate = f6_usable_evidence(credible)
            additive, _ = _weighted_sum(fv, DEFAULT_WEIGHTS)
            gated, _ = gated_score(fv, gate)
            out[pid] = {"factors": fv, "gate": gate, "additive": additive, "gated": gated,
                        "n_units": len(units), "n_credible": len(credible),
                        "n_off_topic": (ledger or {}).get("n_off_topic_units", 0)}
    finally:
        CR.CREDIBILITY_MODEL = "v1"
    return out


def final_v2(wanted: set[str], titles: dict, sims: dict) -> dict[str, dict]:
    """The shipped v2 call, with its interval, for the per-product record."""
    from src.intelligence import heuristic_fabrication, informativeness, relevance, sponsorship

    products = load_units(wanted)
    annotate_sentiment([u for us in products.values() for u in us])
    out = {}
    CR.CREDIBILITY_MODEL = "v2"
    try:
        for pid, units in products.items():
            topicality.apply_topicality(units, titles.get(pid, ""), sims=sims.get(pid))
            heuristic_fabrication.apply_heuristic_fabrication(units)
            relevance.apply_relevance_filter(units)
            informativeness.apply_informativeness(units)
            sponsorship.apply_sponsorship(units)
            CR.apply_credibility(units)
            r = compute_trust_score_v2(units)
            out[pid] = {k: r[k] for k in (
                "trust_score", "raw_score", "confidence_interval", "band", "refused",
                "refusal_reason", "factors", "gate", "quality", "weights_used",
                "n_total", "n_credible", "n_credible_per_source", "n_excluded_irrelevant",
                "excluded_irrelevant_by_reason")}
    finally:
        CR.CREDIBILITY_MODEL = "v1"
    return out


# ------------------------------------------------------------------ analysis

def mean_human(directory: Path | None = None) -> dict[str, float]:
    ratings = load_ratings(directory) if directory else load_ratings()
    per = defaultdict(list)
    for r in ratings.values():
        for pid, v in r.items():
            per[pid].append(v)
    return {p: float(np.mean(v)) for p, v in per.items() if len(v) == len(ratings)}


def _rho(values: dict, human: dict, pids: list[str]) -> dict:
    keep = [p for p in pids if values.get(p) is not None]
    rho, lo, hi, n = spearman_with_ci([values[p] for p in keep], [human[p] for p in keep])
    return {"rho": round(rho, 4), "ci95": [round(lo, 4), round(hi, 4)], "n": n,
            "excludes_zero": bool(lo > 0 or hi < 0)}


def _paired(a: dict, b: dict, human: dict, pids: list[str]) -> dict:
    keep = [p for p in pids if a.get(p) is not None and b.get(p) is not None]
    d = _delta_ci(np.array([human[p] for p in keep], float),
                  np.array([a[p] for p in keep], float),
                  np.array([b[p] for p in keep], float))
    return {"rho_a": round(d["rho_a"], 4), "rho_b": round(d["rho_b"], 4),
            "delta": round(d["delta"], 4), "ci95": [round(v, 4) for v in d["delta_ci"]],
            "n": d["n"], "excludes_zero": d["excludes_zero"]}


def _take(variant: dict, key: str) -> dict:
    return {p: r[key] for p, r in variant.items()}


def analyse_e5() -> dict:
    human = mean_human()
    stored = load_trust_scores()
    stored_factors = load_factors()
    ids = [p for p in wanted_product_ids() if p in human and stored.get(p) is not None]
    wanted = set(ids)
    titles = load_titles()
    print(f"  {len(ids)} E5 products with a human mean and a stored v1 score")

    sims = title_similarities(load_units(wanted), titles)

    base = run_variant(wanted, titles, sims, topical=False)
    hard = run_variant(wanted, titles, sims, topical=True, soft=False)
    softv = run_variant(wanted, titles, sims, topical=True, soft=True)
    full = run_variant(wanted, titles, sims, topical=True, soft=True, cred_model="v2")

    v1 = {p: stored[p] for p in ids}
    diffs = [abs(base[p]["additive"] - v1[p]) for p in ids if base[p]["additive"] is not None]
    ladder = {
        "v1 (shipped)": v1,
        "v1 + topic filter": _take(hard, "additive"),
        "v1 + gate": _take(base, "gated"),
        "topic filter + gate": _take(hard, "gated"),
        "+ soft relevance weight": _take(softv, "gated"),
        "v2 (+ credibility v2)": _take(full, "gated"),
    }
    v2 = ladder["v2 (+ credibility v2)"]

    out = {
        "status": "EXPLORATORY: v2 was designed on this set; see module docstring",
        "design_variants_examined": DESIGN_VARIANTS_EXAMINED,
        "n_products": len(ids),
        "calibration": topicality.calibration(),
        "v1_replication_max_abs_diff": round(max(diffs), 6) if diffs else None,
        "ablation": {},
    }
    for name, values in ladder.items():
        block = _rho(values, human, ids)
        if name != "v1 (shipped)":
            block["delta_vs_v1"] = _paired(values, v1, human, ids)
        out["ablation"][name] = block

    meta, counts = load_meta(), load_unit_counts()
    star = {p: m.get("avg_rating") for p, m in meta.items() if m.get("avg_rating") is not None}
    review_count = {p: float(n) for p, n in counts.items()}
    f6_v1 = {p: (stored_factors.get(p) or {}).get("f6") for p in ids}
    gate = _take(full, "gate")
    out["v2_vs"] = {
        "v1_trust_score": _paired(v2, v1, human, ids),
        "star_rating": _paired(v2, star, human, ids),
        "review_count": _paired(v2, review_count, human, ids),
        "v1_f6_alone": _paired(v2, f6_v1, human, ids),
        "v2_gate_alone": _paired(v2, gate, human, ids),
    }
    out["v2_factors"] = {k: _rho({p: full[p]["factors"].get(k) for p in ids}, human, ids)
                         for k in ("f1", "f2", "f3", "f4", "f5")}
    out["v2_factors"]["gate"] = _rho(gate, human, ids)

    out["tau_sensitivity"] = {}
    for tau in TAU_SWEEP:
        v = run_variant(wanted, titles, sims, topical=True, soft=True, cred_model="v2", tau=tau)
        out["tau_sensitivity"][f"{tau:.3f}"] = _rho(_take(v, "gated"), human, ids)

    final = final_v2(wanted, titles, sims)
    SCORES_OUT.write_text(json.dumps(
        [{"product_id": p, "human_mean": human[p], "v1_trust_score": v1[p], **final[p]}
         for p in ids], indent=2), encoding="utf-8")
    refused = [p for p in ids if final[p]["refused"]]
    scored = [p for p in ids if not final[p]["refused"]]
    out["v2_refusal_gate"] = {
        "n_refused": len(refused),
        "n_scored": len(scored),
        "refused_products": {p: {"human_mean": round(human[p], 2),
                                 "n_credible": final[p]["n_credible"]} for p in refused},
        "human_mean_refused": round(float(np.mean([human[p] for p in refused])), 3) if refused else None,
        "human_mean_scored": round(float(np.mean([human[p] for p in scored])), 3),
        "scored_only": {
            "v2": _rho({p: final[p]["trust_score"] for p in scored}, human, scored),
            "v1": _rho(v1, human, scored),
            "delta_v2_minus_v1": _paired({p: final[p]["trust_score"] for p in scored},
                                         v1, human, scored),
        },
        "max_abs_raw_vs_variant_diff": round(max(
            abs(final[p]["raw_score"] - v2[p]) for p in ids
            if final[p]["raw_score"] is not None and v2[p] is not None), 6),
    }
    out["n_off_topic_units_removed"] = int(sum(r["n_off_topic"] for r in full.values()))
    out["n_units"] = int(sum(r["n_units"] for r in full.values()))
    out["production_model_unchanged"] = "v1"
    return out


def analyse_heldout() -> dict:
    """H3: Delta rho = rho(v2 raw score, human) - rho(v1 Trust Score, human)."""
    human = mean_human(HELDOUT_DIR)
    ids = [str(r["product_id"]).strip()
           for r in next(iter(load_sheet_rows(HELDOUT_DIR).values()))]
    ids = [p for p in ids if p in human]
    wanted = set(ids)
    titles = load_titles()
    products = load_units(wanted)
    sims = title_similarities(products, titles)

    # v1 exactly as E19 step 2 scores it: the shipped function, shipped gate
    from src.intelligence import heuristic_fabrication, informativeness, relevance, sponsorship
    annotate_sentiment([u for us in products.values() for u in us])
    v1 = {}
    for pid, units in products.items():
        CR.apply_credibility(units)
        heuristic_fabrication.apply_heuristic_fabrication(units)
        relevance.apply_relevance_filter(units)
        informativeness.apply_informativeness(units)
        sponsorship.apply_sponsorship(units)
        r = compute_trust_score(units, n_iterations=0)
        v1[pid] = None if r["refused"] else r["trust_score"]

    full = run_variant(wanted, titles, sims, topical=True, soft=True, cred_model="v2")
    v2 = _take(full, "gated")
    both = [p for p in ids if v1.get(p) is not None and v2.get(p) is not None]
    return {"n_rated": len(ids), "n_in_test": len(both),
            "v1": _rho(v1, human, both), "v2": _rho(v2, human, both),
            "h3_delta_v2_minus_v1": _paired(v2, v1, human, both)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--heldout", action="store_true")
    ap.add_argument("--print-lock", action="store_true")
    ap.add_argument("--verify-lock", action="store_true")
    args = ap.parse_args(argv)
    if args.print_lock:
        print(lock_table())
        return 0
    if args.verify_lock:
        return 0 if verify_lock() else 1
    if args.heldout:
        if not verify_lock():
            print("  a locked file changed since the amendment -- H3 is no longer "
                  "the pre-registered test; not running it.")
            return 1
        out = analyse_heldout()
        HELDOUT_OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(json.dumps(out, indent=1))
        return 0
    out = analyse_e5()
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "v2_refusal_gate"}, indent=1))
    print(json.dumps(out["v2_refusal_gate"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
