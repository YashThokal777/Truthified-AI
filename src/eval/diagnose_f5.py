"""
Is f5 measuring the product, or measuring how the corpus was collected?

THE QUESTION
    f5 (Temporal Consistency) penalises bursty arrival, on the theory that a
    sudden cluster of praise is a review campaign. It currently runs over the
    pooled credible set -- every source's timestamps in one stream.

    But the two sources do not occupy the same time window. Amazon reviews
    accumulate from launch onward, over years. YouTube comments cluster around
    whenever a review video happened to be uploaded. Pool them and you get a
    bimodal arrival pattern with a large gap in the middle, and burstiness reads
    that gap as a campaign.

    If that is what is happening, f5 is measuring an artefact of the collection
    method, not a property of the product -- the same failure shape as f4 being
    fed unusable YouTube text, in a different factor.

WHAT THIS MEASURES
    Burstiness computed three ways per product: Amazon only, YouTube only, and
    pooled. If pooled is systematically worse than either source alone, the
    pooling is manufacturing the signal.

STATUS -- the basis fix has landed (2026-07-28)
    This tool found the problem and production f5 was changed in response:
    `f5_temporal_consistency` now computes the penalty per source and combines
    by evidence mass, mirroring f4's per-source treatment. Measured effect on
    the 46 two-source products: f5 mean 0.252 -> 0.354.

    The tool is kept as the standing witness for that decision. It still reads
    the raw caches and still computes the POOLED basis, so re-running it
    reproduces the artefact that justified the change -- if someone reintroduces
    pooling, the gap between this diagnostic and production f5 closes and that
    is the signal. `tests/test_factors.py::TestF5PerSourceBasis` pins the
    production side.

    What the fix did NOT settle is CALIBRATION. Per-source f5 is 0.354 on
    average with nothing above 0.532, so the factor is still barely
    discriminating -- the burstiness and spike thresholds were set on synthetic
    data with smooth arrival, and real review streams are genuinely bursty. f5
    remains unreportable until that is addressed, and the trap there is that
    tuning until the histogram looks reasonable defines "normal" as "whatever
    this corpus does".

Run:  python -m src.eval.diagnose_f5
"""

from __future__ import annotations

import json
import statistics as st
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Optional, Sequence

from src.trust.factors import burstiness, spike_ratio  # noqa: F401 - re-exported
from src.trust.factors import f5_penalty as production_f5_penalty

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
EVAL_DIR = DATA_DIR / "eval"
CORPUS_SCORES = EVAL_DIR / "corpus_scores.json"
OUT_PATH = EVAL_DIR / "f5_diagnosis.json"

SOURCE_CACHES = {
    "amazon": "raw_cache.jsonl",
    "youtube": "youtube_cache.jsonl",
    "reddit": "reddit_cache.jsonl",
}

# Below this a burstiness estimate is noise, not a measurement.
MIN_STAMPS = 5


def _parse(ts: str) -> datetime:
    return datetime.fromisoformat(ts)


def load_timestamps_by_product() -> dict[str, dict[str, list[datetime]]]:
    """{product_id: {source: [timestamp, ...]}} across every collector cache."""
    out: dict[str, dict[str, list[datetime]]] = defaultdict(lambda: defaultdict(list))
    for source, filename in SOURCE_CACHES.items():
        path = DATA_DIR / filename
        if not path.exists():
            continue
        for line in path.open(encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            pid = rec.get("product_id")
            ts = rec.get("timestamp")
            if pid and ts:
                out[pid][rec.get("source", source)].append(_parse(ts))
    return out


def f5_penalty(stamps: Sequence[datetime]) -> Optional[float]:
    """
    The penalty term from f5_temporal_consistency, on a bare timestamp list.

    DELEGATES to production rather than restating the arithmetic. It used to
    restate it, and that is exactly how this diagnostic came to be measuring a
    formula that no longer existed when f5's spike denominator was corrected in
    E7 -- the drift its own docstring warned about, arriving by the route it
    warned about. The only thing kept here is the MIN_STAMPS gate, which is a
    property of the diagnostic's sample, not of the formula.
    """
    if len(stamps) < MIN_STAMPS:
        return None
    return production_f5_penalty(list(stamps))


def diagnose(by_product: dict[str, dict[str, list[datetime]]],
             product_ids: Optional[set[str]] = None) -> dict:
    rows = []
    for pid, by_source in by_product.items():
        if product_ids is not None and pid not in product_ids:
            continue
        sources = {s: ts for s, ts in by_source.items() if len(ts) >= MIN_STAMPS}
        if len(sources) < 2:
            continue  # pooling can only distort where there are 2+ sources

        pooled = [t for ts in sources.values() for t in ts]
        per_source = {s: burstiness(ts) for s, ts in sources.items()}
        per_source = {s: b for s, b in per_source.items() if b is not None}
        b_pooled = burstiness(pooled)
        if b_pooled is None or not per_source:
            continue

        # Two comparisons, because they answer different questions and the
        # weaker one alone is misleading:
        #   vs MAX  -- "is pooled worse than the worst single source?"
        #              conservative; a single bursty source masks the effect.
        #   vs MEAN -- "did pooling create burstiness that is in no source?"
        #              this is the superadditivity test, and it is the one that
        #              detects two non-overlapping time windows.
        rows.append({
            "product_id": pid,
            "burstiness_per_source": per_source,
            "burstiness_pooled": b_pooled,
            "burstiness_worst_single": max(per_source.values()),
            "burstiness_mean_single": st.mean(per_source.values()),
            "inflation_vs_worst": b_pooled - max(per_source.values()),
            "inflation_vs_mean": b_pooled - st.mean(per_source.values()),
            "f5_pooled": 1.0 - (f5_penalty(pooled) or 0.0),
            "f5_worst_per_source": 1.0 - max(
                (f5_penalty(ts) or 0.0) for ts in sources.values()
            ),
            "n_per_source": {s: len(ts) for s, ts in sources.items()},
        })

    if not rows:
        return {"n_products": 0, "rows": []}

    infl_worst = [r["inflation_vs_worst"] for r in rows]
    infl_mean = [r["inflation_vs_mean"] for r in rows]
    f5p = [r["f5_pooled"] for r in rows]
    f5s = [r["f5_worst_per_source"] for r in rows]

    # Per-source burstiness aggregated across products, for the report table.
    by_source: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        for s, b in r["burstiness_per_source"].items():
            by_source[s].append(b)

    return {
        "n_products": len(rows),
        "burstiness_by_source": {
            s: {"mean": st.mean(v), "median": st.median(v), "n": len(v)}
            for s, v in sorted(by_source.items())
        },
        "burstiness_pooled_mean": st.mean(r["burstiness_pooled"] for r in rows),
        "burstiness_worst_single_mean": st.mean(r["burstiness_worst_single"] for r in rows),
        "burstiness_mean_single_mean": st.mean(r["burstiness_mean_single"] for r in rows),
        "inflation_vs_worst_mean": st.mean(infl_worst),
        "inflation_vs_worst_median": st.median(infl_worst),
        "n_inflated_vs_worst": sum(1 for i in infl_worst if i > 0),
        "inflation_vs_mean_mean": st.mean(infl_mean),
        "inflation_vs_mean_median": st.median(infl_mean),
        "n_inflated_vs_mean": sum(1 for i in infl_mean if i > 0),
        "f5_pooled_mean": st.mean(f5p),
        "f5_pooled_median": st.median(f5p),
        "f5_per_source_mean": st.mean(f5s),
        "f5_per_source_median": st.median(f5s),
        "f5_shift": st.mean(f5s) - st.mean(f5p),
        "rows": sorted(rows, key=lambda r: -r["inflation_vs_mean"]),
    }


def report(d: dict) -> None:
    if not d.get("n_products"):
        print("No product has 2+ sources with enough timestamps. Nothing to diagnose.")
        return

    n = d["n_products"]
    print("=" * 70)
    print("f5 DIAGNOSIS -- is pooling sources manufacturing burstiness?")
    print("=" * 70)
    print(f"\n{n} products with 2+ sources and >= {MIN_STAMPS} timestamps each.\n")

    print("  burstiness by basis:")
    for s, v in d["burstiness_by_source"].items():
        print(f"    {s:<14}mean {v['mean']:.3f}   median {v['median']:.3f}   n={v['n']}")
    print(f"    {'POOLED':<14}mean {d['burstiness_pooled_mean']:.3f}   "
          f"median {d['inflation_vs_mean_median'] + d['burstiness_mean_single_mean']:.3f}")

    print(f"\n  superadditivity (pooled - mean of its own sources)")
    print(f"    inflation        +{d['inflation_vs_mean_mean']:.3f} "
          f"(median +{d['inflation_vs_mean_median']:.3f})")
    print(f"    products         {d['n_inflated_vs_mean']}/{n}")
    print(f"\n  conservative check (pooled - worst single source)")
    print(f"    inflation        {d['inflation_vs_worst_mean']:+.3f} "
          f"(median {d['inflation_vs_worst_median']:+.3f})")
    print(f"    products         {d['n_inflated_vs_worst']}/{n}")

    print(f"\n  f5 as computed (pooled)           "
          f"mean {d['f5_pooled_mean']:.3f}  median {d['f5_pooled_median']:.3f}")
    print(f"  f5 worst-per-source               "
          f"mean {d['f5_per_source_mean']:.3f}  median {d['f5_per_source_median']:.3f}")
    print(f"  shift                             {d['f5_shift']:+.3f}")

    print("\n  Worst-affected products:")
    print(f"    {'product':<14}{'pooled':>9}{'src mean':>10}{'inflation':>11}   per-source n")
    for r in d["rows"][:8]:
        counts = ", ".join(f"{s}={n_}" for s, n_ in sorted(r["n_per_source"].items()))
        print(f"    {r['product_id']:<14}{r['burstiness_pooled']:>9.3f}"
              f"{r['burstiness_mean_single']:>10.3f}{r['inflation_vs_mean']:>+11.3f}   {counts}")

    print("\n" + "-" * 70)
    superadditive = (d["n_inflated_vs_mean"] / n > 0.75
                     and d["inflation_vs_mean_mean"] > 0.1)
    still_low = d["f5_per_source_mean"] < 0.6

    if superadditive:
        print("VERDICT: pooling is manufacturing burstiness. TWO separate problems.")
        print()
        print("  1. POOLING IS SUPERADDITIVE. Pooled burstiness exceeds the mean")
        print("     of the very sources it pools, in most products. Burstiness")
        print("     cannot legitimately appear from combining two streams that")
        print("     each lack it -- this is the signature of two non-overlapping")
        print("     time windows. Amazon accumulates from launch over years;")
        print("     YouTube comments cluster around video upload dates; the gap")
        print("     between them reads as a burst.")
        print()
        print("     f5 is partly measuring WHEN THE CORPUS WAS COLLECTED rather")
        print("     than how the product's opinion arrived. Same failure shape as")
        print("     f4 being fed unusable YouTube text: a sound factor, contaminated")
        print("     input.")
        print()
        print("     The fix mirrors what f4 already does correctly -- f4 never")
        print("     pools sources, it compares them. Compute f5 per source, then")
        print("     combine, rather than pooling timestamps into one stream.")
        if still_low:
            print()
            print("  2. A LOW PER-SOURCE MEAN IS NO LONGER EVIDENCE OF")
            print(f"     MISCALIBRATION. Per-source f5 is {d['f5_per_source_mean']:.3f} on average, and")
            print("     the zero point was checked directly in E7: a Poisson stream")
            print("     scores 0.976, so the scale is right and what is left is a")
            print("     property of the arrival data. Real review arrival IS bursty")
            print("     (launches, sales, holidays, solicitation emails).")
            print()
            print("     DO NOT retune until the histogram looks reasonable. That")
            print("     defines 'normal' as 'whatever this corpus does' and assumes")
            print("     the corpus is clean. Run src.eval.calibrate_f5, which")
            print("     compares each source against its OWN matched null.")
    elif still_low:
        print("VERDICT: pooling is not the main problem, and a low mean is not by")
        print(f"itself a calibration fault -- per-source mean {d['f5_per_source_mean']:.3f} against a")
        print("Poisson null of 0.976 (E7). Real review streams are genuinely")
        print("bursty. Run src.eval.calibrate_f5 rather than retuning by histogram.")
    else:
        print("VERDICT: f5 looks sound on this corpus. Neither pooling distortion")
        print("nor a compressed range.")
    print("-" * 70)


def main() -> None:
    by_product = load_timestamps_by_product()
    if not by_product:
        print("No source caches found. Run the collectors first.")
        return

    # Restrict to the products actually scored, so this lines up with
    # corpus_scores.json rather than describing a different population.
    pids = None
    if CORPUS_SCORES.exists():
        pids = {r["product_id"] for r in json.loads(CORPUS_SCORES.read_text())}

    d = diagnose(by_product, pids)
    report(d)

    if d.get("n_products"):
        EVAL_DIR.mkdir(parents=True, exist_ok=True)
        OUT_PATH.write_text(json.dumps(d, indent=2), encoding="utf-8")
        print(f"\nWritten to {OUT_PATH.relative_to(DATA_DIR.parent)}")


if __name__ == "__main__":
    main()
