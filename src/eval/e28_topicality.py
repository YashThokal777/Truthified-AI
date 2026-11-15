"""
E28 -- calibrate and check the topicality filter without a human label.

THE GROUND TRUTH IS BUILT, NOT ANNOTATED
    A marketplace review is about the listing it was posted on. So:

        (review, its own listing's title)        -> on-topic by construction
        (review, a different product's title)    -> off-topic by construction

    That gives as many labelled pairs as there are reviews, at no annotation
    cost and with no judgement call. The "different product" is drawn at
    random from the same corpus, so many negatives are near misses (two phone
    cases, two cameras), which is the hard case the filter has to handle.

WHICH PRODUCTS
    Only products that are in NEITHER human annotation set: not in
    data/annotation (E5, the set every earlier change was checked on) and not
    in data/annotation_heldout (E19). The constants this script writes were
    therefore never exposed to a product a human rated.

WHAT IT FITS
    tau_group  the cut on the MEAN similarity of a group of GROUP_SIZE
               reviews that minimises balanced error between own-title and
               other-title groups. Used for the thread-level hard filter.
    a, b       logistic regression P(own title | similarity) on single
               reviews. Used for the unit-level soft weight.

WHAT IT CHECKS (Part B)
    data/annotation/relevance_dev_set.csv -- 129 units the developer labelled
    relevant / irrelevant for relevance.py, before topicality existed.
    Precision and recall of "flagged irrelevant" for the v1 heuristics alone
    and for topicality + heuristics. This is a component check on labels that
    played no part in the calibration, not a trust-score validation.

Run:  python -m src.eval.e28_topicality            (calibrate + check)
      python -m src.eval.e28_topicality --check    (Part B only)
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.collect.amazon_loader import opinion_unit_from_cache_dict
from src.data.audit import _load_corpus
from src.intelligence import topicality
from src.trust.constants import SEED

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
OUT = DATA / "eval" / "e28_topicality.json"
FIRST_HAND = ("amazon", "flipkart")
MIN_REVIEWS = 10      # a product needs this many first-hand reviews to be used
MAX_REVIEWS = 60      # per product, so a 300-review listing cannot dominate
GROUP_SIZE = 10


def load_titles() -> dict[str, str]:
    out = {}
    for line in (DATA / "meta_cache.jsonl").open(encoding="utf-8"):
        line = line.strip()
        if line:
            rec = json.loads(line)
            if rec.get("canonical_title"):
                out[rec["product_id"]] = rec["canonical_title"]
    return out


def rated_product_ids() -> set[str]:
    ids: set[str] = set()
    for directory in ("annotation", "annotation_heldout"):
        path = DATA / directory / "annotation_a.csv"
        if path.exists():
            ids |= {r["product_id"] for r in csv.DictReader(path.open(encoding="utf-8"))}
    return ids


def _embed(texts: list[str]) -> np.ndarray:
    from src.intelligence.embeddings import embedder

    model = embedder()
    if model is None:
        raise SystemExit("  the local embedder is not installed: "
                         "python -m src.intelligence.local_models --download")
    return np.asarray(model.embed([t[:1000] for t in texts]), dtype=float)


def calibrate(seed: int = SEED) -> dict:
    rows, _ = _load_corpus()
    titles = load_titles()
    rated = rated_product_ids()
    by: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        if r.get("source") in FIRST_HAND and (r.get("text") or "").strip():
            by[r["product_id"]].append(r["text"])
    pids = sorted(p for p, v in by.items()
                  if p not in rated and p in titles and len(v) >= MIN_REVIEWS)
    rng = np.random.default_rng(seed)
    texts, owner = [], []
    for i, p in enumerate(pids):
        pick = by[p]
        if len(pick) > MAX_REVIEWS:
            pick = [pick[j] for j in sorted(rng.choice(len(pick), MAX_REVIEWS, replace=False))]
        texts.extend(pick)
        owner.extend([i] * len(pick))
    owner = np.asarray(owner)
    print(f"  {len(pids)} unrated products, {len(texts):,} first-hand reviews")
    E = _embed(texts)
    T = _embed([titles[p] for p in pids])

    # every review gets one own-title and one other-title similarity
    other = rng.integers(0, len(pids) - 1, size=len(texts))
    other = np.where(other >= owner, other + 1, other)  # never its own product
    sim_own = np.einsum("ij,ij->i", E, T[owner])
    sim_oth = np.einsum("ij,ij->i", E, T[other])

    from sklearn.linear_model import LogisticRegression

    X = np.concatenate([sim_own, sim_oth])[:, None]
    y = np.concatenate([np.ones(len(sim_own)), np.zeros(len(sim_oth))])
    lr = LogisticRegression().fit(X, y)
    a, b = float(lr.intercept_[0]), float(lr.coef_[0, 0])
    unit_acc = float((lr.predict(X) == y).mean())

    # group level: consecutive groups of GROUP_SIZE reviews of one product,
    # against its own title and against ONE other product's title
    g_own, g_oth = [], []
    for i in range(len(pids)):
        idx = np.flatnonzero(owner == i)
        for s in range(0, len(idx) - GROUP_SIZE + 1, GROUP_SIZE):
            g = E[idx[s:s + GROUP_SIZE]]
            j = int(rng.integers(0, len(pids) - 1))
            j = j + 1 if j >= i else j
            g_own.append(float((g @ T[i]).mean()))
            g_oth.append(float((g @ T[j]).mean()))
    g_own, g_oth = np.asarray(g_own), np.asarray(g_oth)
    cands = np.round(np.arange(0.0, 0.5001, 0.005), 3)
    errs = [((g_own < t).mean() + (g_oth >= t).mean()) / 2 for t in cands]
    k = int(np.argmin(errs))
    tau = float(cands[k])

    cal = {
        "tau_group": tau, "a": round(a, 4), "b": round(b, 4),
        "provenance": {
            "script": "src/eval/e28_topicality.py",
            "fitted_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "seed": seed,
            "n_products": len(pids),
            "n_reviews": len(texts),
            "n_groups": int(len(g_own)),
            "group_size": GROUP_SIZE,
            "products_excluded_as_human_rated": len(rated),
            "labels": "own-title vs other-title pairs of marketplace reviews; no human label",
            "group_balanced_error_at_tau": round(float(errs[k]), 4),
            "group_recall_on_topic_at_tau": round(float((g_own >= tau).mean()), 4),
            "group_recall_off_topic_at_tau": round(float((g_oth < tau).mean()), 4),
            "unit_logistic_accuracy": round(unit_acc, 4),
            "unit_similarity_own_median": round(float(np.median(sim_own)), 4),
            "unit_similarity_other_median": round(float(np.median(sim_oth)), 4),
        },
    }
    topicality.CALIBRATION_PATH.write_text(json.dumps(cal, indent=2), encoding="utf-8")
    print(f"  tau_group={tau:.3f} (balanced error {errs[k]:.3f}), a={a:.3f}, b={b:.3f}")
    return cal


def _prf(y_true, y_pred) -> dict:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t and p)
    fp = sum(1 for t, p in zip(y_true, y_pred) if not t and p)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t and not p)
    return {"precision": round(tp / (tp + fp), 4) if tp + fp else None,
            "recall": round(tp / (tp + fn), 4) if tp + fn else None,
            "tp": tp, "fp": fp, "fn": fn}


def check_dev_set() -> dict:
    """Part B: flagged-irrelevant precision/recall, heuristics vs topicality + heuristics."""
    from src.intelligence import relevance

    labelled = list(csv.DictReader(
        (DATA / "annotation" / "relevance_dev_set.csv").open(encoding="utf-8")))
    wanted = {r["product_id"] for r in labelled}
    titles = load_titles()
    rows, _ = _load_corpus()

    def fresh() -> dict[str, list]:
        by = defaultdict(list)
        for r in rows:
            if r["product_id"] in wanted:
                by[r["product_id"]].append(opinion_unit_from_cache_dict(r))
        return by

    def flags(with_topicality: bool) -> dict[tuple, bool]:
        out = {}
        for pid, units in fresh().items():
            if with_topicality:
                topicality.apply_topicality(units, titles.get(pid, ""))
            relevance.apply_relevance_filter(units)
            for u in units:
                irr = getattr(u, "irrelevance_prob", None)
                out[(pid, (u.text or "")[:80])] = bool(irr is not None and irr > 0.5)
        return out

    v1, v2 = flags(False), flags(True)
    y, p1, p2 = [], [], []
    for row in labelled:
        key = (row["product_id"], row["text_prefix"])
        if key in v1:
            y.append(int(row["is_irrelevant"]))
            p1.append(v1[key])
            p2.append(v2[key])
    return {"n_matched": len(y), "n_irrelevant": int(sum(y)),
            "heuristics_only": _prf(y, p1),
            "topicality_plus_heuristics": _prf(y, p2)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="Part B only; do not refit")
    args = ap.parse_args(argv)
    out = {}
    if not args.check:
        out["calibration"] = calibrate()
    else:
        out["calibration"] = json.loads(topicality.CALIBRATION_PATH.read_text(encoding="utf-8"))
    out["dev_set_check"] = check_dev_set()
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out["dev_set_check"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
