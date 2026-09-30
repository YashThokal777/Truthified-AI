"""
E25: a fine-tuned DeBERTa-v3-small deception detector, compared with the
production XGBoost f1 detector on Ott's own 5 folds.

Pre-registered in docs/e25_deberta_f1_prereg.md BEFORE any training; this
script refuses to run unless that file still hashes to PREREG_SHA256. The
hyperparameters below are the ones the document fixes. Changing them means a
new pre-registration, not an edit here.

    python -m src.intelligence.fake_detect_deberta --verify-lock
    python -m src.intelligence.fake_detect_deberta --run   # ~1-2 h on CPU

Writes data/eval/e25_deberta_f1.json. Nothing here is wired into scoring:
production f1 is unchanged whatever this finds (prereg section 6).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Sequence

import numpy as np

from src.trust.constants import SEED

ROOT = Path(__file__).resolve().parents[2]
PREREG = ROOT / "docs" / "e25_deberta_f1_prereg.md"
PREREG_SHA256 = "bb54755032e3369115e66b654e398f210847ecbae67f91682ac4fab2b84e697e"
OUT_PATH = ROOT / "data" / "eval" / "e25_deberta_f1.json"

BASE = "deberta_small"  # local_models registry name -> microsoft/deberta-v3-small
MAX_TOKENS = 256
EPOCHS = 3
LR = 3e-5
WARMUP = 0.10
BATCH = 16
WEIGHT_DECAY = 0.01
CAL_SHARE = 0.15
N_BOOT = 2000


def prereg_hash() -> str:
    return hashlib.sha256(PREREG.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def verify_lock() -> bool:
    ok = PREREG.exists() and prereg_hash() == PREREG_SHA256
    print(f"  pre-registration {'matches the lock' if ok else 'DOES NOT match the lock -- refusing to run'}")
    return ok


def ott_folds(groups: np.ndarray, seed: int = SEED):
    """(held, train, calib, test) per fold, drawn with the SAME generator
    sequence as fake_detect.cross_validate_ott, so both models see
    identical splits. Pinned by tests/test_e25_deberta.py."""
    rng = np.random.default_rng(seed)
    for held in sorted(set(groups)):
        test = np.where(groups == held)[0]
        rest = np.where(groups != held)[0]
        rng.shuffle(rest)
        n_cal = max(1, int(len(rest) * CAL_SHARE))
        yield held, rest[n_cal:], rest[:n_cal], test


def _fine_tune(texts: Sequence[str], y: np.ndarray, seed: int):
    import torch
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              get_linear_schedule_with_warmup)

    from src.intelligence.local_models import is_downloaded, model_dir

    if not is_downloaded(BASE):
        raise FileNotFoundError("microsoft/deberta-v3-small is not in data/models/deberta_v3_small; "
                                "run python -m src.intelligence.local_models --download deberta_small")
    torch.manual_seed(seed)
    path = model_dir(BASE)
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path, num_labels=2)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    steps = EPOCHS * ((len(texts) + BATCH - 1) // BATCH)
    sched = get_linear_schedule_with_warmup(opt, int(WARMUP * steps), steps)
    gen = np.random.default_rng(seed)
    losses = []
    model.train()
    for epoch in range(EPOCHS):
        order = gen.permutation(len(texts))
        total = 0.0
        for i in range(0, len(order), BATCH):
            idx = order[i:i + BATCH]
            enc = tok([texts[j] for j in idx], padding=True, truncation=True,
                      max_length=MAX_TOKENS, return_tensors="pt")
            out = model(**enc, labels=torch.tensor(y[idx], dtype=torch.long))
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            total += float(out.loss) * len(idx)
        losses.append(total / len(texts))
        print(f"    epoch {epoch + 1}/{EPOCHS} loss {losses[-1]:.4f}", flush=True)
    model.eval()
    return tok, model, losses


def _predict(tok, model, texts: Sequence[str]) -> np.ndarray:
    import torch

    out = []
    for i in range(0, len(texts), 32):
        enc = tok(list(texts[i:i + 32]), padding=True, truncation=True,
                  max_length=MAX_TOKENS, return_tensors="pt")
        with torch.inference_mode():
            out.append(torch.softmax(model(**enc).logits, -1)[:, 1].numpy())
    return np.concatenate(out)


class _Precomputed:
    """fake_detect.evaluate wants an object with .phi(texts)."""
    def __init__(self, phi: np.ndarray):
        self._phi = phi

    def phi(self, texts):
        return self._phi


def paired_bootstrap_auc(a: np.ndarray, b: np.ndarray, y: np.ndarray,
                         n: int = N_BOOT, seed: int = SEED) -> dict:
    """CI of AUC(a) - AUC(b), resampling reviews with both models paired."""
    from src.intelligence.fake_detect import roc_auc

    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        diffs.append(roc_auc(a[idx], y[idx]) - roc_auc(b[idx], y[idx]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff": roc_auc(a, y) - roc_auc(b, y), "ci95": [float(lo), float(hi)],
            "n_boot": len(diffs)}


def run(seed: int = SEED) -> dict:
    from sklearn.isotonic import IsotonicRegression

    from src.eval.metrics import expected_calibration_error
    from src.intelligence.fake_detect import cross_validate_ott, evaluate, load_ott, roc_auc

    t0 = time.time()
    ott = load_ott()
    folds, oof, oof_y = [], [], []
    for held, train, calib, test in ott_folds(ott.group, seed):
        print(f"  fold {held}: train {len(train)} calib {len(calib)} test {len(test)}", flush=True)
        tok, model, losses = _fine_tune(ott.text[train], ott.y[train], seed)
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(_predict(tok, model, ott.text[calib]), ott.y[calib])
        phi = np.clip(iso.predict(_predict(tok, model, ott.text[test])), 0.0, 1.0)
        r = evaluate(_Precomputed(phi), ott.text[test], ott.y[test], f"held-out {held}")
        r["train_loss"] = losses
        folds.append(r)
        oof.append(phi); oof_y.append(ott.y[test])
        print(f"    AUC {r['roc_auc']:.4f} acc {r['accuracy']:.4f}", flush=True)

    phi = np.concatenate(oof)
    y = np.concatenate(oof_y)
    base = cross_validate_ott(seed=seed, lexical=True)
    if not np.array_equal(base["oof_y"], y):
        raise RuntimeError("baseline and DeBERTa folds differ; the comparison would be unpaired")
    b_phi = base["oof_phi"]

    def pooled(p):
        pred = (p >= 0.5).astype(int)
        conf = np.where(pred == 1, p, 1 - p)
        ece, _ = expected_calibration_error(conf.tolist(), (pred == y).tolist())
        return {"accuracy": float((pred == y).mean()), "roc_auc": roc_auc(p, y),
                "ece": float(ece), "n": int(len(y))}

    deb, xgb = pooled(phi), pooled(b_phi)
    h1 = paired_bootstrap_auc(phi, b_phi, y, seed=seed)
    report = {
        "experiment": "E25", "prereg": str(PREREG.relative_to(ROOT)), "prereg_sha256": PREREG_SHA256,
        "seed": seed, "hyperparameters": {"base": "microsoft/deberta-v3-small",
                                          "max_tokens": MAX_TOKENS, "epochs": EPOCHS, "lr": LR,
                                          "warmup": WARMUP, "batch": BATCH,
                                          "weight_decay": WEIGHT_DECAY},
        "deberta": {"folds": folds, "pooled": deb},
        "xgboost": {"folds": base["folds"], "pooled": xgb},
        "h1_auc_difference": h1,
        "h1_supported": bool(h1["ci95"][0] > 0),
        "h2_ece_difference": deb["ece"] - xgb["ece"],
        "h2_supported": bool(deb["ece"] - xgb["ece"] <= 0.02),
        "minutes": round((time.time() - t0) / 60, 1),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    print(f"\n  DeBERTa AUC {deb['roc_auc']:.4f}  XGBoost AUC {xgb['roc_auc']:.4f}  "
          f"diff {h1['diff']:+.4f} CI [{h1['ci95'][0]:+.4f}, {h1['ci95'][1]:+.4f}]")
    print(f"  H1 {'supported' if report['h1_supported'] else 'not supported'}; "
          f"H2 {'supported' if report['h2_supported'] else 'not supported'}")
    print(f"  written to {OUT_PATH}")
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="E25 DeBERTa vs XGBoost on Ott")
    ap.add_argument("--verify-lock", action="store_true")
    ap.add_argument("--run", action="store_true")
    args = ap.parse_args(argv)
    if not verify_lock():
        return 2
    if args.run:
        run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
