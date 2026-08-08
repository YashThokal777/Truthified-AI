"""
E9b - the hand-check that decides whether f1 can be switched on.

WHAT IS BEING DECIDED
    `fake_detect.build_f1_detector()` is cross-validated at 0.831 accuracy /
    0.905 ROC-AUC on Ott -- human deception, the construct f1 names. But Ott is
    1,600 HOTEL reviews and this corpus is 66,633 ELECTRONICS reviews, and that
    transfer is unmeasured because we have no deception labels of our own.

    Until it is measured, switching f1 on would drop 8.4% of units from every
    product's credible subset on an untested assumption -- and phi does not only
    feed f1, it sets omega for f2/f3/f5/f6 and decides subset membership. So the
    question is narrow and worth answering cheaply: does this detector's phi
    mean anything on OUR text?

WHY THE SAMPLE IS STRATIFIED, AND WHY THAT MATTERS MORE THAN IT SOUNDS
    Sampling only the units the detector FLAGS measures precision and nothing
    else. It cannot see a single false negative, so it cannot tell a detector
    that flags 8% correctly from one that flags 8% correctly and misses 40% more.
    Recall needs units the detector called clean.

    So the sample is drawn across three phi bands and the SAMPLING RATE OF EACH
    IS RECORDED. The bands are deliberately unequal -- flagged units are rare, so
    they are over-sampled -- which means raw counts from the returned sheet are
    NOT corpus rates. `estimate_performance()` reweights by 1/sampling_rate to
    recover them. Reading the sheet's raw precision as the corpus precision is
    the mistake this docstring exists to prevent.

BLINDING
    The annotator sheet carries the text and nothing else: no phi, no band, no
    detector verdict, and the rows are shuffled. Showing any of them would make
    the agreement statistic measure suggestibility rather than deception.

WHAT THE ANNOTATOR IS ASKED
    Not "is this fake" -- nobody can know that from text alone, and a rubric that
    pretends otherwise produces confident noise. They are asked whether the text
    reads like someone describing REAL USE of the product, which is the
    observable proxy Ott's own construct rests on: its deceptive half was
    written by people who had never stayed at the hotel.

Run:
    python -m src.eval.build_f1_validation            # write the sheet
    python -m src.eval.build_f1_validation --score    # after labels come back
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from src.trust.constants import SEED, TAU_FAB

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
OUT_DIR = DATA_DIR / "annotation"
SHEET = OUT_DIR / "f1_validation.csv"
KEY = OUT_DIR / "_f1_validation_KEY_DO_NOT_SHOW.csv"

# (name, lower bound, upper bound, how many to draw)
#
# 40 flagged, 30 borderline, 30 clean. The flagged band is over-sampled roughly
# 10x relative to its corpus share -- that is the point, and it is why the key
# records sampling_rate per band.
BANDS = (
    ("flagged", TAU_FAB, 1.01, 40),
    ("borderline", 0.20, TAU_FAB, 30),
    ("clean", 0.0, 0.20, 30),
)

MIN_WORDS = 8  # a 3-word review gives an annotator nothing to judge


def sample_units(phi: np.ndarray, texts: Sequence[str], meta: Sequence[dict],
                 seed: int = SEED) -> list[dict]:
    """Draw a stratified sample and record each band's sampling rate."""
    rng = np.random.default_rng(seed)
    eligible = np.array([len(str(t).split()) >= MIN_WORDS for t in texts])
    out: list[dict] = []
    for name, lo, hi, want in BANDS:
        idx = np.where((phi >= lo) & (phi < hi) & eligible)[0]
        if len(idx) == 0:
            continue
        take = min(want, len(idx))
        chosen = rng.choice(idx, size=take, replace=False)
        rate = take / len(idx)          # what fraction of this band we looked at
        for i in chosen:
            out.append({
                "unit_index": int(i),
                "band": name,
                "phi": float(phi[i]),
                "sampling_rate": rate,
                "band_size": int(len(idx)),
                "text": str(texts[i]),
                **meta[int(i)],
            })
    rng.shuffle(out)                    # blinding: band must not be inferable
    return out


def write_sheet(sample: list[dict], sheet: Path = SHEET, key: Path = KEY) -> None:
    """Two files: a blinded sheet for the annotator, a key for the analyst."""
    sheet.parent.mkdir(parents=True, exist_ok=True)
    with sheet.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, ["row_id", "text", "reads_like_real_use_yes_no",
                               "confidence_1_5", "notes"])
        w.writeheader()
        for n, r in enumerate(sample, 1):
            w.writerow({"row_id": n, "text": r["text"],
                        "reads_like_real_use_yes_no": "",
                        "confidence_1_5": "", "notes": ""})
    with key.open("w", encoding="utf-8", newline="") as f:
        cols = ["row_id", "unit_index", "band", "phi", "sampling_rate",
                "band_size", "product_id", "source"]
        w = csv.DictWriter(f, cols, extrasaction="ignore")
        w.writeheader()
        for n, r in enumerate(sample, 1):
            w.writerow({"row_id": n, **r})


def estimate_performance(labels: dict[int, bool], key_rows: list[dict]) -> dict:
    """
    Corpus-level precision/recall from a stratified sample.

    `labels[row_id]` is True when the annotator judged the text to read like
    REAL USE, so a fabrication is `not labels[row_id]`.

    Every count is weighted by 1/sampling_rate, because the bands were sampled
    at deliberately different rates. Unweighted counts describe the sheet, not
    the corpus, and the difference is large -- the flagged band is over-sampled
    about tenfold.
    """
    tp = fp = fn = tn = 0.0
    for r in key_rows:
        rid = int(r["row_id"])
        if rid not in labels:
            continue
        w = 1.0 / float(r["sampling_rate"])
        flagged = float(r["phi"]) >= TAU_FAB
        fabricated = not labels[rid]
        if flagged and fabricated:
            tp += w
        elif flagged and not fabricated:
            fp += w
        elif not flagged and fabricated:
            fn += w
        else:
            tn += w
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = (2 * prec * rec / (prec + rec)
          if prec == prec and rec == rec and prec + rec else float("nan"))
    return {"precision": prec, "recall": rec, "f1": f1,
            "weighted_tp": tp, "weighted_fp": fp,
            "weighted_fn": fn, "weighted_tn": tn,
            "n_labelled": sum(1 for r in key_rows if int(r["row_id"]) in labels)}


def read_labels(path: Path) -> dict[int, bool]:
    """{row_id: reads_like_real_use} from one sheet. Missing file -> empty."""
    out: dict[int, bool] = {}
    if not path.exists():
        return out
    with path.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            v = (row.get("reads_like_real_use_yes_no") or "").strip().lower()
            if v in ("y", "yes", "1", "true"):
                out[int(row["row_id"])] = True
            elif v in ("n", "no", "0", "false"):
                out[int(row["row_id"])] = False
    return out


def human_agreement(per_rater: dict[str, dict[int, bool]]) -> Optional[float]:
    """Mean pairwise agreement on rows both raters labelled."""
    names = sorted(per_rater)
    if len(names) < 2:
        return None
    scores = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            shared = set(per_rater[a]) & set(per_rater[b])
            if shared:
                scores.append(
                    sum(per_rater[a][r] == per_rater[b][r] for r in shared) / len(shared))
    return float(np.mean(scores)) if scores else None


def majority_labels(per_rater: dict[str, dict[int, bool]]) -> tuple[dict[int, bool], int]:
    """
    Majority vote per row, plus how many rows split evenly.

    An evenly split row is EXCLUDED rather than broken by a tie-break. With two
    raters that is any disagreement; the alternative -- picking one rater's
    answer, or the model's -- would quietly decide the contested cases using
    exactly the judgement the study exists to test.
    """
    rows: dict[int, list[bool]] = {}
    for labels in per_rater.values():
        for r, v in labels.items():
            rows.setdefault(r, []).append(v)
    out: dict[int, bool] = {}
    split = 0
    for r, votes in rows.items():
        yes = sum(votes)
        if yes * 2 == len(votes):
            split += 1
            continue
        out[r] = yes * 2 > len(votes)
    return out, split


def _load_corpus_sample(limit: int = 8000):
    from src.data.audit import _load_corpus
    from src.eval.diagnose_f2 import unit_from_row

    rows, _ = _load_corpus()
    rng = np.random.default_rng(SEED)
    if len(rows) > limit:
        rows = [rows[i] for i in rng.choice(len(rows), limit, replace=False)]
    units = [unit_from_row(r) for r in rows]
    texts = [u.text for u in units]
    meta = [{"product_id": u.product_id, "source": u.source} for u in units]
    return texts, meta


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--score", action="store_true",
                    help="read the completed sheet and estimate performance")
    args = ap.parse_args()

    if args.score:
        if not KEY.exists():
            print(f"Need {KEY.name}.")
            return 1
        with KEY.open(encoding="utf-8") as f:
            key_rows = list(csv.DictReader(f))

        # THREE HUMAN SHEETS, WITH THE LLM'S KEPT SEPARATE.
        # The original single-sheet path was written when the only labels were
        # the model's. E9b's whole weakness is that those labels are not human,
        # so the replication reads f1_validation_{a,b,c}.csv and treats
        # f1_validation_llm.csv as a COMPARISON, never as a vote.
        per_rater = {who: read_labels(OUT_DIR / f"f1_validation_{who}.csv")
                     for who in ("a", "b", "c")}
        per_rater = {k: v for k, v in per_rater.items() if v}
        llm = read_labels(OUT_DIR / "f1_validation_llm.csv")

        if not per_rater:
            print("  No human labels yet.")
            print("  Fill reads_like_real_use_yes_no in f1_validation_a/_b/_c.csv.")
            print(f"  The model's own labels are preserved in f1_validation_llm.csv"
                  f" ({len(llm)} rows) and are NOT used as a rater.")
            return 1

        print("=" * 70)
        print("E9b  f1 TRANSFER CHECK -- human replication")
        print("=" * 70)
        print(f"\n  human raters: {sorted(per_rater)}   "
              f"{ {k: len(v) for k, v in per_rater.items()} }")

        agree = human_agreement(per_rater)
        if agree is not None:
            print(f"  pairwise agreement between humans: {agree:.1%}")

        labels, split = majority_labels(per_rater)
        print(f"  majority label on {len(labels)} rows"
              + (f"; {split} rows split evenly and are excluded" if split else ""))

        if llm:
            shared = set(labels) & set(llm)
            if shared:
                match = sum(1 for r in shared if labels[r] == llm[r]) / len(shared)
                print(f"\n  LLM vs HUMAN MAJORITY: {match:.1%} agreement on "
                      f"{len(shared)} rows")
                print("  This is the number that says what the LLM labels were")
                print("  worth. It is reported, not used -- the estimate below")
                print("  rests on the humans alone.")

        res = estimate_performance(labels, key_rows)
        print(f"\n  labelled rows: {res['n_labelled']}")
        print(f"  precision {res['precision']:.3f}   recall {res['recall']:.3f}"
              f"   F1 {res['f1']:.3f}")
        print("\n  Counts are weighted by 1/sampling_rate. The flagged band was")
        print("  over-sampled, so the sheet's raw precision is NOT the corpus's.")
        print("\n  Switch f1 on only if precision clears what the report is willing")
        print("  to defend -- phi sets the credible subset, so a false positive")
        print("  silently deletes a real opinion from every downstream factor.")
        return 0

    from src.intelligence.fake_detect import build_f1_detector

    print("Training the Ott (human-deception) detector...")
    det = build_f1_detector()
    texts, meta = _load_corpus_sample()
    print(f"Scoring {len(texts):,} sampled units...")
    phi = det.phi(texts)

    sample = sample_units(phi, texts, meta)
    write_sheet(sample)
    print(f"\n  {len(sample)} units drawn across {len(BANDS)} phi bands:")
    for name, lo, hi, _ in BANDS:
        n = sum(1 for r in sample if r["band"] == name)
        pool = next((r["band_size"] for r in sample if r["band"] == name), 0)
        print(f"    {name:<12} {n:>3} of {pool:>5} in band "
              f"[{lo:.2f}, {hi:.2f})")
    print(f"\n  annotator sheet : {SHEET}")
    print(f"  analyst key     : {KEY}   <- do NOT show the annotator")
    print("\n  The sheet is blinded and shuffled: no phi, no band, no verdict.")
    print("  Ask: does this read like someone describing REAL USE of the")
    print("  product? Then run --score.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
