"""
E5's analysis: do three humans agree with each other, and does the score agree
with them?

TWO QUESTIONS, IN THIS ORDER, AND THE ORDER IS NOT NEGOTIABLE

    1. AGREEMENT FIRST. Krippendorff's alpha (ordinal) over the three raters.
       If the humans do not agree with each other, "trustworthiness of an
       evidence base" is not being measured consistently, and there is no
       target for the score to be validated against.

    2. VALIDITY SECOND, and only if step 1 passes. Correlation between the
       mean human rating and the Trust Score.

    RUBRIC.txt states the threshold in advance: below about 0.60, revisit the
    rubric with a shared pilot of 10 products and re-rate. This module refuses
    to print the correlation as a headline when alpha is below that, because
    "reporting a strong correlation on top of poor agreement is not a result,
    and an examiner will ask" -- the rubric's own words. A correlation against
    a target nobody can reproduce is a correlation with noise.

WHY ORDINAL AND NOT NOMINAL
    The scale is 1-7 and ordered: a 6-vs-7 disagreement is smaller than a
    1-vs-7 disagreement, and nominal alpha would score both as simply "unequal",
    throwing away the ordering that makes the scale a scale. Ordinal alpha's
    metric also accounts for how the ratings are distributed -- disagreeing
    across a densely used region counts for less than crossing a sparse one.

WHY SPEARMAN AND NOT PEARSON FOR THE VALIDITY STEP
    The human scale is ordinal with 7 points; the Trust Score is continuous on
    0-100. Pearson would assume the human 1-7 spacing is linear in trust, which
    is exactly what a 7-point rubric does not promise. Both are reported, with
    Spearman as the headline.

Run:  python -m src.eval.score_annotation
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
ANNOTATION_DIR = DATA_DIR / "annotation"
SCORES = DATA_DIR / "eval" / "corpus_scores.json"
OUT = DATA_DIR / "eval" / "e5_annotation.json"

SHEETS = ("annotation_a.csv", "annotation_b.csv", "annotation_c.csv")
ALPHA_FLOOR = 0.60  # RUBRIC.txt, stated before any data was collected
RATING_COL = "trust_rating_1_7"


def load_ratings(directory: Optional[Path] = None,
                 sheets: Sequence[str] = SHEETS) -> dict[str, dict[str, float]]:
    """{annotator: {product_id: rating}}, skipping blanks and bad values."""
    directory = directory or ANNOTATION_DIR
    out: dict[str, dict[str, float]] = {}
    for name in sheets:
        path = directory / name
        if not path.exists():
            continue
        who = name.replace("annotation_", "").replace(".csv", "")
        got: dict[str, float] = {}
        with path.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                raw = (row.get(RATING_COL) or "").strip()
                if not raw:
                    continue
                try:
                    v = float(raw)
                except ValueError:
                    continue
                if 1 <= v <= 7:
                    got[row["product_id"]] = v
        out[who] = got
    return out


def krippendorff_alpha_ordinal(ratings: dict[str, dict[str, float]]) -> float:
    """
    Krippendorff's alpha with the ordinal difference metric.

    Implemented directly rather than pulled from a dependency: it is ~30 lines,
    the project already avoids adding packages for small jobs, and an alpha that
    silently uses the NOMINAL metric -- which is what most quick implementations
    default to -- would understate agreement on an ordered scale and could send
    the whole annotation back for a re-rate it did not need.
    """
    by_unit: dict[str, list[float]] = defaultdict(list)
    for per_annotator in ratings.values():
        for pid, v in per_annotator.items():
            by_unit[pid].append(v)
    # Only units rated by >= 2 people are pairable.
    units = {u: vs for u, vs in by_unit.items() if len(vs) >= 2}
    if not units:
        return float("nan")

    values = sorted({v for vs in units.values() for v in vs})
    if len(values) < 2:
        return 1.0  # everyone gave the same value to everything

    index = {v: i for i, v in enumerate(values)}
    n_c = np.zeros(len(values))
    for vs in units.values():
        for v in vs:
            n_c[index[v]] += 1
    n_total = n_c.sum()

    # Ordinal metric: delta^2(c,k) = ( sum_{g=c..k} n_g - (n_c + n_k)/2 )^2
    cum = np.cumsum(n_c)
    delta2 = np.zeros((len(values), len(values)))
    for i in range(len(values)):
        for j in range(len(values)):
            lo, hi = min(i, j), max(i, j)
            span = cum[hi] - (cum[lo - 1] if lo > 0 else 0.0)
            delta2[i, j] = (span - (n_c[i] + n_c[j]) / 2.0) ** 2

    # Observed disagreement
    do = 0.0
    for vs in units.values():
        m = len(vs)
        if m < 2:
            continue
        for a in vs:
            for b in vs:
                do += delta2[index[a], index[b]] / (m - 1)
    do /= n_total

    # Expected disagreement
    de = 0.0
    for i in range(len(values)):
        for j in range(len(values)):
            de += n_c[i] * n_c[j] * delta2[i, j]
    de /= n_total * (n_total - 1)

    return 1.0 - do / de if de else float("nan")


def _spearman(x: Sequence[float], y: Sequence[float]) -> float:
    def rank(a):
        a = np.asarray(a, dtype=float)
        order = a.argsort()
        r = np.empty(len(a), dtype=float)
        r[order] = np.arange(len(a), dtype=float)
        # average ties, or the coefficient is wrong on a 7-point scale where
        # ties are the norm rather than an edge case
        for v in np.unique(a):
            m = a == v
            r[m] = r[m].mean()
        return r
    rx, ry = rank(x), rank(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def _pearson(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def load_trust_scores(path: Optional[Path] = None) -> dict[str, float]:
    path = path or SCORES
    if not path.exists():
        return {}
    return {r["product_id"]: r["trust_score"]
            for r in json.loads(path.read_text(encoding="utf-8"))
            if r.get("trust_score") is not None}


def analyse(ratings, trust) -> dict:
    per_unit = defaultdict(list)
    for per_annotator in ratings.values():
        for pid, v in per_annotator.items():
            per_unit[pid].append(v)

    alpha = krippendorff_alpha_ordinal(ratings)
    names = sorted(ratings)
    pairwise = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            shared = sorted(set(ratings[a]) & set(ratings[b]))
            if len(shared) >= 3:
                pairwise[f"{a}-{b}"] = _spearman([ratings[a][p] for p in shared],
                                                 [ratings[b][p] for p in shared])

    complete = [p for p, vs in per_unit.items() if len(vs) == len(ratings)]
    matched = [p for p in complete if p in trust]
    mean_human = [float(np.mean(per_unit[p])) for p in matched]
    system = [trust[p] for p in matched]

    return {
        "n_annotators": len(ratings),
        "rated_per_annotator": {k: len(v) for k, v in ratings.items()},
        "n_products_all_rated": len(complete),
        "n_matched_to_score": len(matched),
        "krippendorff_alpha_ordinal": alpha,
        "alpha_floor": ALPHA_FLOOR,
        "alpha_passes": bool(alpha == alpha and alpha >= ALPHA_FLOOR),
        "pairwise_spearman": pairwise,
        "spearman_human_vs_score": _spearman(mean_human, system) if len(matched) >= 3 else float("nan"),
        "pearson_human_vs_score": _pearson(mean_human, system) if len(matched) >= 3 else float("nan"),
        "mean_human_rating": float(np.mean(mean_human)) if mean_human else float("nan"),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", type=Path, default=None)
    args = ap.parse_args()

    ratings = load_ratings(args.dir)
    ratings = {k: v for k, v in ratings.items() if v}
    if not ratings:
        print("  No ratings found yet.")
        print(f"  Fill {RATING_COL} in annotation_a/_b/_c.csv, then re-run.")
        print("  Evidence to read: data/annotation/evidence_packets.html")
        return 1

    r = analyse(ratings, load_trust_scores())
    print("=" * 68)
    print("E5  TRUSTWORTHINESS ANNOTATION")
    print("=" * 68)
    print(f"\n  annotators {r['n_annotators']}   rated {r['rated_per_annotator']}")
    print(f"  products rated by all: {r['n_products_all_rated']}")

    print("\n  STEP 1 -- AGREEMENT (this gates everything below)")
    print(f"    Krippendorff's alpha (ordinal)  {r['krippendorff_alpha_ordinal']:.4f}"
          f"   floor {r['alpha_floor']}")
    for k, v in r["pairwise_spearman"].items():
        print(f"    pairwise spearman {k}          {v:+.4f}")

    if not r["alpha_passes"]:
        print("\n    BELOW THE FLOOR. The construct is not being measured")
        print("    consistently, so the score has no stable target to be")
        print("    validated against. RUBRIC.txt's remedy: revisit the rubric")
        print("    with a shared pilot of 10 products, then re-rate.")
        print("\n    The score correlation is deliberately NOT the headline here.")
        print("    Reporting one on top of poor agreement is not a result.")

    print(f"\n  STEP 2 -- VALIDITY   (n = {r['n_matched_to_score']} products)")
    print(f"    spearman(mean human, Trust Score)  {r['spearman_human_vs_score']:+.4f}")
    print(f"    pearson                            {r['pearson_human_vs_score']:+.4f}")
    if r["alpha_passes"]:
        print("\n    Alpha cleared the floor, so this correlation is interpretable.")
    else:
        print("\n    Interpret only after alpha clears the floor.")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(r, indent=2), encoding="utf-8")
    print(f"\n  written to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
