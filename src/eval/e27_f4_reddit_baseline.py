"""
E27 - measure the Reddit platform baselines f4 has never had. Nothing is applied.

F4_BASELINE_PAIR_DISTANCE (src/trust/constants.py) corrects Amazon-YouTube and
Flipkart-YouTube for the platform-selection gap, but every pair naming Reddit
gets 0.0 because Reddit postdates that measurement. This measures the missing
offsets with the same method (JS distance, base 2, between the corpus-wide mean
direction distributions of the two sources), checks the method by reproducing
the shipped Amazon-YouTube value, and asks what the correction WOULD do to f4
and the Trust Score against the E5 human ratings.

The E19 protocol freezes every factor definition, so this is a what-if only:
the shipped constants are not touched.

Run:
    python -m src.eval.e27_f4_reddit_baseline
"""

from __future__ import annotations

import itertools
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial.distance import jensenshannon

from src.eval.score_annotation import _spearman, bootstrap_ci, load_ratings
from src.trust.constants import D0, F4_BASELINE_PAIR_DISTANCE
from src.trust.weights import DEFAULT_WEIGHTS, renormalise

ROOT = Path(__file__).resolve().parents[2]
SCORES = ROOT / "data" / "eval" / "corpus_scores.json"
OUT_PATH = ROOT / "data" / "eval" / "e27_f4_reddit_baseline.json"


def measure_baselines(products: list[dict]) -> dict:
    dirs: dict[str, dict[str, list]] = defaultdict(dict)
    for p in products:
        for s, v in ((p.get("disagreement") or {}).get("directions") or {}).items():
            dirs[s][p["product_id"]] = v
    out = {}
    for a, b in itertools.combinations(sorted(dirs), 2):
        common = sorted(set(dirs[a]) & set(dirs[b]))
        if not common:
            continue
        ma = np.mean(list(dirs[a].values()), 0)
        mb = np.mean(list(dirs[b].values()), 0)
        gaps = [dirs[a][k][0] - dirs[b][k][0] for k in common]
        out[f"{a}-{b}"] = {
            "baseline": float(jensenshannon(ma, mb, base=2)),
            "n_products_a": len(dirs[a]), "n_products_b": len(dirs[b]),
            "n_matched": len(common),
            "pos_share_a": float(ma[0]), "pos_share_b": float(mb[0]),
            "mean_pos_gap_matched": float(np.mean(gaps)),
            "sd_pos_gap_matched": float(np.std(gaps, ddof=1)) if len(gaps) > 1 else None,
        }
    return out


def f4_with(pairs: list[dict], baselines: dict) -> float:
    ex = [max(0.0, q["js_distance"] - baselines.get(frozenset({q["a"], q["b"]}), 0.0))
          for q in pairs]
    return math.exp(-float(np.mean(ex)) / D0)


def trust(factors: dict) -> float:
    avail = [k for k, v in factors.items() if v is not None]
    w = renormalise(DEFAULT_WEIGHTS, avail)
    return 100 * sum(w[k] * factors[k] for k in avail)


def main() -> int:
    products = json.loads(SCORES.read_text(encoding="utf-8"))
    measured = measure_baselines(products)
    new = dict(F4_BASELINE_PAIR_DISTANCE)
    for key, m in measured.items():
        if "reddit" in key:
            new[frozenset(key.split("-"))] = m["baseline"]

    ratings = load_ratings()
    per = defaultdict(list)
    for d in ratings.values():
        for pid, v in d.items():
            per[pid].append(v)
    human = {p: float(np.mean(v)) for p, v in per.items() if len(v) == len(ratings)}

    rows, repro_err, n_reddit = [], 0.0, 0
    for p in products:
        pairs = (p.get("disagreement") or {}).get("pairs") or []
        if p.get("refused") or not pairs or p["factors"].get("f4") is None:
            continue
        old = f4_with(pairs, F4_BASELINE_PAIR_DISTANCE)
        repro_err = max(repro_err, abs(old - p["factors"]["f4"]))
        f4n = f4_with(pairs, new)
        n_reddit += any("reddit" in (q["a"], q["b"]) for q in pairs)
        fac = dict(p["factors"])
        fac_new = {**fac, "f4": f4n}
        rows.append((p["product_id"], fac["f4"], f4n, p["trust_score"], trust(fac_new),
                     abs(trust(fac) - p["trust_score"])))

    def rho(idx_val):
        pairs = [(human[r[0]], r[idx_val]) for r in rows if r[0] in human]
        y = np.array([a for a, _ in pairs]); x = np.array([b for _, b in pairs])
        lo, hi = bootstrap_ci(lambda i: _spearman(y[i], x[i]), len(y))
        return {"rho": _spearman(y, x), "ci95": [lo, hi], "n": len(y)}

    def paired(i_new, i_old):
        pairs = [(human[r[0]], r[i_new], r[i_old]) for r in rows if r[0] in human]
        y, a, b = (np.array(c) for c in zip(*pairs))
        lo, hi = bootstrap_ci(lambda i: _spearman(y[i], a[i]) - _spearman(y[i], b[i]), len(y))
        return {"delta": _spearman(y, a) - _spearman(y, b), "ci95": [lo, hi]}

    report = {
        "experiment": "E27", "applied_to_production": False,
        "method": "JS distance (base 2) between corpus-wide mean direction distributions",
        "measured": measured,
        "method_check_amazon_youtube": {"shipped": 0.0938,
                                         "remeasured": measured["amazon-youtube"]["baseline"]},
        "f4_reproduction_max_abs_error": repro_err,
        "products_with_f4": len(rows), "products_with_a_reddit_pair": n_reddit,
        "median_f4": {"shipped": float(np.median([r[1] for r in rows])),
                      "with_reddit_baseline": float(np.median([r[2] for r in rows]))},
        "f4_rank_preservation_spearman": _spearman([r[1] for r in rows], [r[2] for r in rows]),
        "human_agreement": {"f4_shipped": rho(1), "f4_with_reddit_baseline": rho(2),
                            "f4_delta": paired(2, 1),
                            "trust_shipped": rho(3), "trust_with_reddit_baseline": rho(4),
                            "trust_delta": paired(4, 3)},
        "trust_reproduction_max_abs_error": max(r[5] for r in rows),
    }
    OUT_PATH.write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    print(json.dumps(report, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
