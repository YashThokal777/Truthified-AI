"""
E14 -- the last thing that could rescue f1: an IN-DOMAIN weak label.

THE PROBLEM THIS ADDRESSES
    f1 has failed twice, and the two failures are complementary:

        Salminen  right domain (Amazon product reviews)
                  wrong construct (GPT-2 machine text)     -> E2, chance on Ott
        Ott       right construct (human deception)
                  wrong domain (Chicago hotel reviews)     -> E9b, 0.550 on ours

    No public corpus is both. Ott is hotels because Ott had to COMMISSION its
    fakes -- MTurk workers paid ~$1 to write a review of a hotel they had never
    visited -- and hotels were chosen precisely because anyone can fake one
    without expertise. That is what makes the cues non-transferable to
    electronics, where a faked review has to survive model numbers and specs.

    So the only remaining route is a label from THIS corpus. Amazon marks
    `verified_purchase`, and "reviewed it without buying it" is close to Ott's
    actual construct: its deceptive half was written by people who had never
    stayed at the hotel.

WHY THIS IS A TEST, NOT A PLAN
    verified_purchase is a MUCH looser proxy than stars->sentiment (E3a), and it
    has a confound visible before any model is trained:

        verified=True    48,700 (93.7%)   mean text 235 chars
        verified=False    3,300 ( 6.3%)   mean text 566 chars

    Unverified reviews are 2.4x longer, so a classifier can score well by
    learning "long = unverified", which is not deception. `unverified` also
    captures gifts, bought-elsewhere, and Amazon Vine -- free product, honest
    review, and often a long careful one, which is likely WHY the lengths differ.

    So the headline number here is the LENGTH-MATCHED one. The uncontrolled
    number is reported beside it deliberately: the gap between them is the size
    of the confound, and it is a finding in its own right.

PRE-REGISTERED, and stated here before the numbers so it cannot be moved
    1. Train verified-vs-unverified in-domain, LENGTH-MATCHED.
    2. Validate against E9b's 100 blind labels -- the only judgements of the
       actual construct (does this read like real use) that exist for this
       corpus.
    3. SUCCESS = ROC-AUC on those labels clearly above 0.550 (E9b's figure for
       the Ott detector), with an interval that excludes it.
    4. Anything else: f1 stays off, and three measured negatives are the result.

    NOTE THE VALIDATION SET'S OWN LIMIT. E9b's labels are LLM-produced, not the
    human hand-check build_f1_validation.py specifies. A model agreeing with
    them is agreeing with one automated rater, which is weaker evidence than it
    looks -- and the two could share a blind spot. This test can therefore
    FALSIFY f1 cheaply but cannot CONFIRM it; a pass here earns the human
    replication, it does not substitute for it.

Run:  python -m src.eval.f1_verified_purchase
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from src.intelligence.fake_detect import Corpus, roc_auc, train_on
from src.trust.constants import SEED

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
RAW_CACHE = DATA_DIR / "raw_cache.jsonl"
SHEET = DATA_DIR / "annotation" / "f1_validation.csv"
OUT = DATA_DIR / "eval" / "f1_verified_purchase.json"

MIN_WORDS = 8          # same floor as the E9b sheet: shorter carries no judgement
N_LENGTH_BUCKETS = 20  # quantile buckets for the matched sample
TARGET_AUC = 0.550     # E9b's figure. The bar this has to clear.


def load_amazon_units() -> tuple[list[str], np.ndarray]:
    """Texts and y (1 = UNVERIFIED purchase) from the Amazon cache."""
    texts, y = [], []
    with RAW_CACHE.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            v = d.get("verified_purchase")
            if v not in (True, False):
                continue
            t = (d.get("text") or "").strip()
            if len(t.split()) < MIN_WORDS:
                continue
            texts.append(t)
            y.append(0 if v else 1)
    return texts, np.array(y, dtype=int)


def length_matched(texts: list[str], y: np.ndarray, seed: int = SEED):
    """
    Sample verified units to match the unverified length distribution.

    Buckets on quantiles of the MINORITY class's lengths, then draws an equal
    number of majority units from each bucket. After this, length carries no
    information about the label -- so any remaining signal is not length.
    """
    rng = np.random.default_rng(seed)
    lens = np.array([len(t) for t in texts])
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]

    edges = np.quantile(lens[pos], np.linspace(0, 1, N_LENGTH_BUCKETS + 1))
    edges[0], edges[-1] = -np.inf, np.inf

    keep_pos, keep_neg = [], []
    for i in range(N_LENGTH_BUCKETS):
        lo, hi = edges[i], edges[i + 1]
        p = pos[(lens[pos] >= lo) & (lens[pos] < hi)]
        n = neg[(lens[neg] >= lo) & (lens[neg] < hi)]
        take = min(len(p), len(n))
        if take == 0:
            continue
        keep_pos.extend(rng.choice(p, take, replace=False))
        keep_neg.extend(rng.choice(n, take, replace=False))

    idx = np.array(sorted(keep_pos + keep_neg))
    return idx, lens


def _corpus(texts: list[str], y: np.ndarray, idx: np.ndarray, name: str) -> Corpus:
    return Corpus(text=np.array([texts[i] for i in idx]), y=y[idx],
                  group=np.zeros(len(idx), dtype=int), name=name)


def cross_validate(corpus: Corpus, folds: int = 5, seed: int = SEED) -> dict:
    """Stratified k-fold. Returns mean ROC-AUC of held-out predictions."""
    rng = np.random.default_rng(seed)
    n = len(corpus.y)
    order = rng.permutation(n)
    fold_of = np.zeros(n, dtype=int)
    for cls in (0, 1):
        members = order[corpus.y[order] == cls]
        fold_of[members] = np.arange(len(members)) % folds

    aucs, oof = [], np.zeros(n)
    for k in range(folds):
        test = np.where(fold_of == k)[0]
        rest = np.where(fold_of != k)[0]
        cal = rest[:max(1, len(rest) // 8)]
        tr = rest[len(rest) // 8:]
        det = train_on(corpus, tr, cal, lexical=True, seed=seed)
        p = det.phi(corpus.text[test])
        oof[test] = p
        aucs.append(roc_auc(p, corpus.y[test]))
    return {"auc_mean": float(np.mean(aucs)), "auc_folds": [float(a) for a in aucs],
            "oof": oof}


def load_e9b_labels() -> tuple[list[str], np.ndarray]:
    """E9b's sheet: texts and y (1 = judged NOT to read like real use)."""
    import csv

    texts, y = [], []
    with SHEET.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            v = (row.get("reads_like_real_use_yes_no") or "").strip().lower()
            if v in ("y", "yes", "1", "true"):
                lab = 0
            elif v in ("n", "no", "0", "false"):
                lab = 1
            else:
                continue
            texts.append(row["text"])
            y.append(lab)
    return texts, np.array(y, dtype=int)


def hanley_ci(auc: float, n_pos: int, n_neg: int) -> tuple[float, float]:
    """Hanley-McNeil 95% interval, the same estimator E9b's CI used."""
    if n_pos == 0 or n_neg == 0:
        return float("nan"), float("nan")
    q1 = auc / (2 - auc)
    q2 = 2 * auc * auc / (1 + auc)
    se = math.sqrt((auc * (1 - auc) + (n_pos - 1) * (q1 - auc ** 2)
                    + (n_neg - 1) * (q2 - auc ** 2)) / (n_pos * n_neg))
    return auc - 1.96 * se, auc + 1.96 * se


def _rule(t: str) -> None:
    print("\n" + "=" * 70)
    print(t)
    print("=" * 70)


def main() -> int:
    _rule("E14  f1 ON AN IN-DOMAIN WEAK LABEL (verified_purchase)")
    texts, y = load_amazon_units()
    lens = np.array([len(t) for t in texts])
    print(f"\n  units {len(texts):,}   unverified {int(y.sum()):,} "
          f"({y.mean():.1%})")
    print(f"  mean length   verified {lens[y == 0].mean():.0f}   "
          f"unverified {lens[y == 1].mean():.0f}   "
          f"ratio {lens[y == 1].mean() / lens[y == 0].mean():.2f}x")

    # ---- the confound, sized before any model is trained -------------------
    auc_len = roc_auc(lens.astype(float), y)
    print(f"\n  LENGTH ALONE predicts the label at ROC-AUC {auc_len:.3f}")
    print("  That is the number the matched design exists to remove.")

    # ---- uncontrolled, for contrast ----------------------------------------
    rng = np.random.default_rng(SEED)
    pos = np.where(y == 1)[0]
    neg = rng.choice(np.where(y == 0)[0], len(pos), replace=False)
    raw_idx = np.array(sorted(list(pos) + list(neg)))
    raw = cross_validate(_corpus(texts, y, raw_idx, "unmatched"))
    print(f"\n  in-domain CV, UNMATCHED   ROC-AUC {raw['auc_mean']:.3f}")

    # ---- the pre-registered design -----------------------------------------
    idx, _ = length_matched(texts, y)
    corpus = _corpus(texts, y, idx, "length-matched")
    ml = np.array([len(t) for t in corpus.text])
    print(f"\n  LENGTH-MATCHED sample: {len(idx):,} units "
          f"({int(corpus.y.sum()):,} unverified)")
    print(f"    mean length   verified {ml[corpus.y == 0].mean():.0f}   "
          f"unverified {ml[corpus.y == 1].mean():.0f}   "
          f"length-only AUC now {roc_auc(ml.astype(float), corpus.y):.3f}")
    matched = cross_validate(corpus)
    print(f"    in-domain CV  ROC-AUC {matched['auc_mean']:.3f}   "
          f"folds {[round(a, 3) for a in matched['auc_folds']]}")

    # ---- the decision: transfer to the E9b labels --------------------------
    _rule("THE PRE-REGISTERED TEST: does it beat 0.550 on E9b's labels?")
    det = train_on(corpus, np.arange(len(corpus.y))[len(corpus.y) // 8:],
                   np.arange(len(corpus.y))[:len(corpus.y) // 8],
                   lexical=True, seed=SEED)
    e_texts, e_y = load_e9b_labels()
    phi = det.phi(e_texts)
    auc = roc_auc(phi, e_y)
    lo, hi = hanley_ci(auc, int(e_y.sum()), int((1 - e_y).sum()))
    print(f"\n  n {len(e_y)}   not-real-use {int(e_y.sum())}   "
          f"real-use {int((1 - e_y).sum())}")
    print(f"  ROC-AUC {auc:.3f}   95% CI [{lo:.3f}, {hi:.3f}]")
    print(f"  bar to clear: {TARGET_AUC:.3f} (E9b, the Ott detector)")

    passed = bool(lo > TARGET_AUC)
    print(f"\n  VERDICT: {'PASS' if passed else 'FAIL'} -- "
          + ("the interval clears the bar; this earns the HUMAN replication, "
             "it does not replace it."
             if passed else
             "the interval does not exclude E9b's figure. f1 stays off."))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "n_units": len(texts), "unverified_rate": float(y.mean()),
        "length_only_auc": float(auc_len),
        "cv_unmatched": raw["auc_mean"], "cv_matched": matched["auc_mean"],
        "matched_n": int(len(idx)),
        "e9b_auc": float(auc), "e9b_ci": [float(lo), float(hi)],
        "target": TARGET_AUC, "passed": passed,
        "validation_labels": "LLM-produced (E9b), not the specified human check",
    }, indent=2), encoding="utf-8")
    print(f"\n  written to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
