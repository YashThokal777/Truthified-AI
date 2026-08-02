"""
What would f5 score a product whose reviews arrive at random?

THE QUESTION THIS ANSWERS
    f5's basis is fixed (per source, not pooled) but its thresholds are not
    calibrated. Per-source f5 averages ~0.35 with nothing above ~0.53, which
    reads as "every product is suspicious" and is not discriminating.

    The obvious move -- retune until the histogram over this corpus looks
    reasonable -- defines "normal" as "whatever this corpus does", which quietly
    assumes the corpus is clean. That is the trap recorded in NEXT_STEPS.

    This escapes it by calibrating against a target that comes from OUTSIDE the
    corpus: a Poisson null. Burstiness is constructed so that B = 0 IS
    random/Poisson arrival, so "what does a constant-rate arrival process score"
    is a question about the statistic, not about the data.

WHY THAT IS THE RIGHT NULL
    A product whose reviews arrive at a constant average rate, with no campaign,
    is the textbook definition of "nothing suspicious happening". f5 should score
    it near 1.0. If it does not, the thresholds are provably wrong -- and that
    conclusion holds no matter how contaminated the real corpus turns out to be,
    which is exactly the property the tuning-by-histogram approach lacks.

    Matched by construction: each simulated stream uses the SAME n and the SAME
    observed span as the real source it stands in for, because burstiness is
    finite-size biased and a null at a different n is not a null.

WHAT IT DOES NOT DO
    It does not change any constant. F5_BURST_WEIGHT, F5_SPIKE_WEIGHT and
    F5_SPIKE_DIVISOR are read, never written. Choosing the new values is a
    modelling decision; this supplies the evidence for it.

    Note it also cannot settle the UPPER end -- "how bursty is bursty enough to
    call a campaign" has no null to appeal to and remains a judgement. What this
    fixes is the zero point, which is the half that is answerable.

Run:  python -m src.eval.calibrate_f5
"""

from __future__ import annotations

import json
import statistics as st
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from src.eval.diagnose_f5 import MIN_STAMPS, SOURCE_CACHES, load_timestamps_by_product
from src.trust.constants import (
    F5_BURST_WEIGHT,
    F5_SPIKE_DIVISOR,
    F5_SPIKE_WEIGHT,
    F5_SRC_MIN,
    SEED,
)
from src.trust.factors import burstiness, spike_ratio  # noqa: F401 - re-exported
from src.trust.factors import f5_penalty as production_f5_penalty

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
OUT_PATH = DATA_DIR / "eval" / "f5_calibration.json"

N_SIM = 400  # simulated streams per real source; SE of the mean ~ sd/20


def _penalty_from_days(days: np.ndarray) -> Optional[float]:
    """
    f5's penalty term on a bare array of arrival times in days.

    DELEGATES to production `f5_penalty` rather than restating its arithmetic.
    It used to restate it, which is precisely how this tool came to be
    calibrating a formula that no longer existed once E7 corrected f5's spike
    denominator -- the drift its own docstring warned about, by the route it
    warned about. A calibration of the wrong formula is worse than none, because
    it looks like evidence.

    Timezone-aware UTC, not naive. A naive datetime near day 0 is converted from
    LOCAL time by .timestamp(), so in any zone east of UTC it lands before the
    epoch and Windows raises OSError 22. Only differences matter here, so the
    absolute anchor is arbitrary -- but it must be a legal one.
    """
    stamps = [datetime.fromtimestamp(d * 86400.0, tz=timezone.utc)
              for d in np.sort(days)]
    return production_f5_penalty(stamps)


def poisson_null(n: int, span_days: float, rng: np.random.Generator,
                 n_sim: int = N_SIM) -> list[float]:
    """
    f5 for `n_sim` streams of n arrivals drawn uniformly over `span_days`.

    Uniform order statistics ARE the Poisson process conditioned on n events in
    the window, which is the right null here: we are asking about the SHAPE of
    arrival given how many reviews exist, not about the rate itself.
    """
    out = []
    for _ in range(n_sim):
        days = rng.uniform(0.0, span_days, size=n)
        p = _penalty_from_days(days)
        if p is not None:
            out.append(1.0 - p)
    return out


def calibrate(by_product: dict[str, dict[str, list[datetime]]]) -> dict:
    rng = np.random.default_rng(SEED)
    rows = []
    for pid, by_source in by_product.items():
        for src, stamps in by_source.items():
            if len(stamps) < max(MIN_STAMPS, F5_SRC_MIN):
                continue
            days = np.sort(np.array([t.timestamp() for t in stamps])) / 86400.0
            span = float(days[-1] - days[0])
            if span <= 0:
                continue
            observed = _penalty_from_days(days)
            if observed is None:
                continue
            null = poisson_null(len(stamps), span, rng)
            if not null:
                continue
            rows.append({
                "product_id": pid,
                "source": src,
                "n": len(stamps),
                "span_days": span,
                "f5_observed": 1.0 - observed,
                "f5_null_mean": st.mean(null),
                "f5_null_p05": float(np.percentile(null, 5)),
                "f5_null_p50": float(np.percentile(null, 50)),
                "f5_null_p95": float(np.percentile(null, 95)),
            })

    if not rows:
        return {"n_sources": 0, "rows": []}

    obs = [r["f5_observed"] for r in rows]
    null = [r["f5_null_mean"] for r in rows]
    # How many real sources are actually MORE bursty than a random stream?
    below_null = sum(1 for r in rows if r["f5_observed"] < r["f5_null_p05"])
    return {
        "n_sources": len(rows),
        "n_sim_per_source": N_SIM,
        "f5_observed_mean": st.mean(obs),
        "f5_observed_median": st.median(obs),
        "f5_null_mean": st.mean(null),
        "f5_null_median": st.median(null),
        "gap": st.mean(obs) - st.mean(null),
        "n_below_null_p05": below_null,
        "by_source": {
            s: {
                "observed_mean": st.mean([r["f5_observed"] for r in rows if r["source"] == s]),
                "null_mean": st.mean([r["f5_null_mean"] for r in rows if r["source"] == s]),
                "n": sum(1 for r in rows if r["source"] == s),
            }
            for s in sorted({r["source"] for r in rows})
        },
        "rows": rows,
    }


def report(d: dict) -> None:
    if not d.get("n_sources"):
        print("No source has enough timestamps to calibrate against. "
              "Run the collectors first.")
        return

    n = d["n_sources"]
    print("=" * 72)
    print("f5 CALIBRATION -- what does f5 score a RANDOM arrival process?")
    print("=" * 72)
    print(f"\n{n} product-sources, {d['n_sim_per_source']} simulated streams each,")
    print("each matched to the real source's n and observed span.\n")

    print(f"  f5 observed (real data)   mean {d['f5_observed_mean']:.3f}   "
          f"median {d['f5_observed_median']:.3f}")
    print(f"  f5 under a POISSON NULL   mean {d['f5_null_mean']:.3f}   "
          f"median {d['f5_null_median']:.3f}")
    print(f"  gap (observed - null)     {d['gap']:+.3f}")

    print("\n  by source:")
    for s, v in d["by_source"].items():
        print(f"    {s:<10} observed {v['observed_mean']:.3f}   "
              f"null {v['null_mean']:.3f}   n={v['n']}")

    print(f"\n  real sources below the null's 5th percentile: "
          f"{d['n_below_null_p05']}/{n}")
    print("  (i.e. genuinely more bursty than random -- the population f5 is")
    print("   actually meant to flag)")

    print("\n" + "-" * 72)
    null_mean = d["f5_null_mean"]
    if null_mean < 0.85:
        print("VERDICT: the thresholds are MISCALIBRATED, independently of this corpus.")
        print()
        print(f"  A constant-rate arrival process -- nothing suspicious happening,")
        print(f"  by construction -- scores f5 = {null_mean:.3f}. It should score near")
        print("  1.0. So most of the penalty f5 assigns to real products is not a")
        print("  finding about those products; it is the floor the statistic sits at.")
        print()
        print(f"  Note the gap: observed {d['f5_observed_mean']:.3f} vs null "
              f"{null_mean:.3f} = {d['gap']:+.3f}.")
        print()
        print("  THIS CONCLUSION DOES NOT DEPEND ON THE CORPUS BEING CLEAN, which")
        print("  is why it is worth more than tuning until the histogram looks")
        print("  reasonable. The null is a property of the statistic.")

        below_rate = d["n_below_null_p05"] / d["n_sources"]
        print()
        print("  BUT THE NULL DOES NOT FINISH THE JOB, and this is the part worth")
        print("  reading carefully:")
        print()
        print(f"    {d['n_below_null_p05']}/{d['n_sources']} ({below_rate*100:.0f}%) real sources are more bursty")
        print("    than the 5th percentile of their OWN matched null.")
        print()
        if below_rate > 0.5:
            print("  Real review arrival is genuinely, systematically non-Poisson --")
            print("  launches, sales, holidays and review-solicitation emails are")
            print("  real and they are not a campaign. So 'more bursty than random'")
            print("  is the NORM for honest reviews, not a red flag.")
            print()
            print("  Consequence: calibrating so that Poisson scores 1.0 fixes the")
            print("  ZERO POINT provably, but would still leave most real products")
            print("  bunched low, because they are legitimately not Poisson. The")
            print("  null answers 'where is zero', not 'what is normal'.")
            print()
            print("  Choosing the reference for NORMAL ORGANIC ARRIVAL remains a")
            print("  judgement, and it is the half that has no null to appeal to.")
            print("  What this run buys is that the judgement is now ONE decision")
            print("  instead of two, and the other one is settled by arithmetic.")
    else:
        print("VERDICT: the zero point looks sound -- a random stream scores")
        print(f"f5 = {null_mean:.3f}, close to the 1.0 it should. Any compression in")
        print("the observed range is then a real property of the arrival data, not")
        print("an artefact of where the thresholds sit.")
    print()
    print("  Deciding the new constants is a MODELLING decision and is not made")
    print("  here. F5_BURST_WEIGHT / F5_SPIKE_WEIGHT / F5_SPIKE_DIVISOR are read,")
    print("  never written.")
    print("-" * 72)


def main() -> int:
    by_product = load_timestamps_by_product()
    if not by_product:
        print("No source caches found. Run the collectors first.")
        return 1
    d = calibrate(by_product)
    report(d)
    if d.get("n_sources"):
        OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        OUT_PATH.write_text(json.dumps(d, indent=2), encoding="utf-8")
        print(f"\nWritten to {OUT_PATH.relative_to(DATA_DIR.parent)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
