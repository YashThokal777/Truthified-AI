"""
E26 - fake-review detection on ELECTRONICS, no hotel data.

E25 compared DeBERTa-v3-small with XGBoost on Ott (hotel reviews). This
replaces the domain: train on 9 non-electronics Salminen categories, test on
Salminen Electronics_5 (Part A), then score our own 100 human-labelled
electronics units (Part B). Everything is fixed in
docs/e26_electronics_f1_prereg.md, and this script refuses to run if that
document has changed since it was locked.

Run:
    python -m src.eval.e26_electronics_f1
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PREREG = ROOT / "docs" / "e26_electronics_f1_prereg.md"
PREREG_SHA256 = "71b5f7e4946303220af7bb519ddaa2bdad260f2a4c206a9c4316c60e6852069a"
OUT_PATH = ROOT / "data" / "eval" / "e26_electronics_f1.json"
ANN = ROOT / "data" / "annotation"
SEED = 20260726
N_TRAIN, N_CALIB = 4000, 700
TEST_CATEGORY = "Electronics_5"
N_BOOT = 2000


def prereg_hash() -> str:
    return hashlib.sha256(PREREG.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def stratified_sample(cat: np.ndarray, y: np.ndarray, pool: np.ndarray, n: int,
                      rng: np.random.Generator) -> np.ndarray:
    """n indices from pool, proportional to each (category, label) cell."""
    cells = Counter(zip(cat[pool], y[pool]))
    total = sum(cells.values())
    out = []
    for (c, lab), size in sorted(cells.items()):
        k = int(round(n * size / total))
        members = pool[(cat[pool] == c) & (y[pool] == lab)]
        out.extend(rng.choice(members, min(k, len(members)), replace=False))
    return np.array(sorted(out))


def auc_ci(p: np.ndarray, y: np.ndarray, seed: int = SEED) -> dict:
    from src.intelligence.fake_detect import roc_auc

    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() != y[idx].max():
            vals.append(roc_auc(p[idx], y[idx]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {"auc": roc_auc(p, y), "ci95": [float(lo), float(hi)], "n": int(len(y))}


def summary(p: np.ndarray, y: np.ndarray) -> dict:
    from src.eval.metrics import expected_calibration_error

    pred = (p >= 0.5).astype(int)
    conf = np.where(pred == 1, p, 1 - p)
    ece, _ = expected_calibration_error(conf.tolist(), (pred == y).tolist())
    return {**auc_ci(p, y), "accuracy": float((pred == y).mean()), "ece": float(ece)}


def human_set():
    """The 100 human-labelled units: texts, product ids, majority 'not real use'."""
    from src.eval.build_f1_validation import human_agreement, majority_labels, read_labels

    per = {w: read_labels(ANN / f"f1_validation_{w}.csv") for w in ("a", "b", "c")}
    labels, split = majority_labels(per)
    with (ANN / "f1_validation_a.csv").open(encoding="utf-8-sig") as f:
        text = {int(r["row_id"]): r["text"] for r in csv.DictReader(f)}
    with (ANN / "_f1_validation_KEY_DO_NOT_SHOW.csv").open(encoding="utf-8") as f:
        key = {int(r["row_id"]): r for r in csv.DictReader(f)}
    rows = sorted(labels)
    return ({"row": rows, "text": [text[r] for r in rows],
             "product_id": [key[r]["product_id"] for r in rows],
             "y": np.array([0 if labels[r] else 1 for r in rows])},
            {"pairwise_agreement": human_agreement(per), "split_rows": split})


def heuristic_phi(texts: list[str], products: list[str]) -> np.ndarray:
    """Production phi: the shipped heuristic run over each unit's whole product."""
    from src.data.audit import _load_corpus
    from src.eval.diagnose_f2 import unit_from_row
    from src.intelligence.heuristic_fabrication import apply_heuristic_fabrication

    def norm(s: str) -> str:
        return " ".join(s.split()).lower()

    rows, _ = _load_corpus()
    wanted = set(products)
    by_prod: dict[str, list] = {}
    for r in rows:
        if r.get("product_id") in wanted:
            by_prod.setdefault(r["product_id"], []).append(unit_from_row(r))
    lookup = {}
    for pid, units in by_prod.items():
        for u in units:
            u.fabrication_prob = None
        apply_heuristic_fabrication(units)
        for u in units:
            lookup.setdefault((pid, norm(u.text)), u.fabrication_prob)
    phi = [lookup.get((p, norm(t))) for t, p in zip(texts, products)]
    missing = sum(v is None for v in phi)
    if missing:
        print(f"  heuristic: {missing} units not found or unexamined -> phi 0", flush=True)
    return np.array([0.0 if v is None else float(v) for v in phi]), missing


def run() -> dict:
    from sklearn.isotonic import IsotonicRegression

    from src.intelligence.fake_detect import load_salminen, train_on
    from src.intelligence.fake_detect_deberta import (_fine_tune, _predict,
                                                      paired_bootstrap_auc)

    t0 = time.time()
    hs, hmeta = human_set()
    print(f"  Part B: {len(hs['y'])} human-labelled units, {hs['y'].sum()} 'not real use'", flush=True)
    h_heur, h_missing = heuristic_phi(hs["text"], hs["product_id"])

    sal = load_salminen()
    rng = np.random.default_rng(SEED)
    test = np.where(sal.group == TEST_CATEGORY)[0]
    pool = np.where(sal.group != TEST_CATEGORY)[0]
    train = stratified_sample(sal.group, sal.y, pool, N_TRAIN, rng)
    rest = np.setdiff1d(pool, train)
    calib = stratified_sample(sal.group, sal.y, rest, N_CALIB, rng)
    assert not (set(train) & set(calib)) and not (set(test) & (set(train) | set(calib)))
    print(f"  Part A: train {len(train)} calib {len(calib)} test {len(test)}", flush=True)

    print("  XGBoost...", flush=True)
    xgb = train_on(sal, train, calib, seed=SEED)
    x_test = xgb.phi(sal.text[test])
    x_human = xgb.phi(hs["text"])

    print("  DeBERTa (CPU)...", flush=True)
    tok, model, losses = _fine_tune(sal.text[train], sal.y[train], SEED)
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(_predict(tok, model, sal.text[calib]), sal.y[calib])
    d_test = np.clip(iso.predict(_predict(tok, model, sal.text[test])), 0, 1)
    d_human = np.clip(iso.predict(_predict(tok, model, hs["text"])), 0, 1)

    y = sal.y[test]
    deb, xg = summary(d_test, y), summary(x_test, y)
    h1 = paired_bootstrap_auc(d_test, x_test, y, seed=SEED)
    hy = hs["y"]
    part_b = {"deberta": auc_ci(d_human, hy), "xgboost": auc_ci(x_human, hy),
              "heuristic_production": {**auc_ci(h_heur, hy), "units_unmatched": h_missing},
              "n": int(len(hy)), "n_not_real_use": int(hy.sum()), **hmeta}
    report = {
        "experiment": "E26", "prereg": str(PREREG.relative_to(ROOT)),
        "prereg_sha256": PREREG_SHA256, "seed": SEED,
        "part_a": {"test_category": TEST_CATEGORY, "n_train": int(len(train)),
                   "n_calib": int(len(calib)), "n_test": int(len(test)),
                   "deberta": deb, "xgboost": xg, "deberta_train_loss": losses},
        "h1_auc_difference": h1, "h1_supported": bool(h1["ci95"][0] > 0),
        "h2_supported": bool(deb["ci95"][0] >= 0.80),
        "part_b": part_b, "h3_supported": bool(part_b["deberta"]["ci95"][0] > 0.5),
        "minutes": round((time.time() - t0) / 60, 1),
    }
    OUT_PATH.write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "part_a"}, indent=1, default=float))
    print(f"  A: DeBERTa AUC {deb['auc']:.4f} XGBoost {xg['auc']:.4f}; written to {OUT_PATH}")
    return report


def main() -> int:
    if prereg_hash() != PREREG_SHA256:
        print("  pre-registration DOES NOT match the lock -- refusing to run")
        return 1
    run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
