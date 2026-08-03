"""
E10  FIT SIGMA_CAL -- the last placeholder in the scoring path.

WHAT SIGMA_CAL IS FOR
    The confidence interval is a TWO-LEVEL bootstrap. Level 1 resamples units,
    which captures "we happened to collect these reviews rather than others".
    Level 2 adds ONE shared logit-scale offset per iteration, which captures
    something level 1 structurally cannot: the detector being systematically
    miscalibrated.

    That distinction is the whole point. Independent per-unit error averages
    away across 140 units; a systematic bias does not. An interval built from
    level 1 alone is narrow, stable, and wrong.

WHY IT COULD NOT BE FITTED UNTIL NOW
    constants.py has carried `SIGMA_CAL = 0.35  # MUST BE REFITTED as the sd of
    the logit-scale residual across reliability-diagram bins once the detector
    is calibrated`. Until 2026-08-03 there was no calibrated detector -- phi was
    a hash -- so there were no residuals to take an sd of. 0.35 was a guess, and
    the CI widths it produced were flagged as provisional everywhere they were
    printed.

THE ESTIMATE
    Out-of-fold predictions from `cross_validate_ott` are the only honestly
    held-out calibrated probabilities the project has: every phi in them was
    produced by a model that never saw that unit, and passed through the same
    isotonic step production uses. Bin them into a reliability diagram, and for
    each bin compare the predicted probability with the observed frequency on
    the LOGIT scale, because that is the scale the bootstrap perturbs on:

        residual_b = logit(observed_b) - logit(predicted_b)
        SIGMA_CAL  = sd over bins of residual_b

    Both an unweighted and a count-weighted sd are reported. The literal reading
    of the note is unweighted; the count-weighted figure is the defensible one,
    because a bin holding 9 units gives a residual as noisy as its sample and
    an unweighted sd lets that noise set the width of every interval in the
    project. Where they disagree materially, that disagreement is itself worth
    seeing, so both are printed.

WHAT THIS DOES NOT FIX
    A calibration measured on Ott (hotels) is being used to widen intervals on
    electronics reviews, which is the same unvalidated transfer f1 itself
    carries. It is a better basis than a guess, not a validated one.

Run:  python -m src.eval.calibrate_sigma
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from src.trust.constants import SIGMA_CAL

OUT_PATH = Path(__file__).resolve().parents[2] / "data" / "eval" / "sigma_cal.json"

N_BINS = 10
MIN_BIN = 20      # below this a bin's observed frequency is noise, not a residual
EPS = 1e-3        # keeps logit finite when a bin is all-0 or all-1


def _logit(p: np.ndarray | float) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), EPS, 1.0 - EPS)
    return np.log(p / (1.0 - p))


def reliability_bins(phi: Sequence[float], y: Sequence[int],
                     n_bins: int = N_BINS, min_bin: int = MIN_BIN) -> list[dict]:
    """
    One row per populated bin: predicted probability vs observed frequency.

    Bins with fewer than `min_bin` units are dropped rather than kept with a
    wide error bar. Keeping them would let a 3-unit bin whose observed frequency
    is 0.0 or 1.0 dominate the sd, and that is a statement about the bin's size,
    not about the detector's calibration.
    """
    phi = np.asarray(phi, dtype=float)
    y = np.asarray(y, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (phi >= lo) & (phi <= hi) if hi == 1.0 else (phi >= lo) & (phi < hi)
        n = int(m.sum())
        if n < min_bin:
            continue
        pred, obs = float(phi[m].mean()), float(y[m].mean())
        out.append({"lo": float(lo), "hi": float(hi), "n": n,
                    "predicted": pred, "observed": obs,
                    "residual_logit": float(_logit(obs) - _logit(pred))})
    return out


def fit_sigma(bins: Sequence[dict]) -> dict:
    """Unweighted and count-weighted sd of the logit residual across bins."""
    if len(bins) < 2:
        return {"unweighted": float("nan"), "weighted": float("nan"),
                "n_bins": len(bins), "n_units": sum(b["n"] for b in bins)}
    r = np.array([b["residual_logit"] for b in bins], dtype=float)
    w = np.array([b["n"] for b in bins], dtype=float)
    mu_w = float((w * r).sum() / w.sum())
    var_w = float((w * (r - mu_w) ** 2).sum() / w.sum())
    return {"unweighted": float(r.std(ddof=1)),
            "weighted": float(np.sqrt(var_w)),
            "mean_residual": float(r.mean()),
            "mean_residual_weighted": mu_w,
            "n_bins": len(bins), "n_units": int(w.sum())}


def main() -> int:
    from src.intelligence.fake_detect import cross_validate_ott

    print("=" * 74)
    print("E10  FITTING SIGMA_CAL FROM THE CALIBRATED DETECTOR")
    print("=" * 74)
    print("\n  Cross-validating on Ott to get out-of-fold probabilities...")
    cv = cross_validate_ott()
    phi, y = cv["oof_phi"], cv["oof_y"]
    print(f"  {len(y):,} out-of-fold predictions "
          f"(accuracy {cv['pooled']['accuracy']:.4f}, "
          f"AUC {cv['pooled']['roc_auc']:.4f})")

    bins = reliability_bins(phi, y)
    print(f"\n--- reliability diagram ({len(bins)} bins with >= {MIN_BIN} units) ---")
    print(f"  {'bin':<12} {'n':>5} {'predicted':>10} {'observed':>9} "
          f"{'residual (logit)':>18}")
    print("  " + "-" * 58)
    for b in bins:
        print(f"  [{b['lo']:.1f},{b['hi']:.1f})  {b['n']:>5} {b['predicted']:>10.3f} "
              f"{b['observed']:>9.3f} {b['residual_logit']:>18.3f}")

    fit = fit_sigma(bins)
    print(f"\n--- SIGMA_CAL ---")
    print(f"  unweighted sd over bins   {fit['unweighted']:.4f}")
    print(f"  count-weighted sd         {fit['weighted']:.4f}   <- recommended")
    print(f"  current constant          {SIGMA_CAL:.4f}")
    print(f"\n  mean residual {fit['mean_residual']:+.4f} (weighted "
          f"{fit['mean_residual_weighted']:+.4f}) -- a mean far from 0 would mean")
    print("  the detector is biased, not merely uncertain, and isotonic should")
    print("  have removed that. Near 0 is the expected result.")

    rec = fit["weighted"]
    if rec == rec:
        direction = "narrower" if rec < SIGMA_CAL else "wider"
        print(f"\n  Fitted value is {'below' if rec < SIGMA_CAL else 'above'} the "
              f"0.35 guess, so intervals become {direction}.")
        print("  CAVEAT: measured on Ott (hotels) and applied to electronics --")
        print("  the same unvalidated transfer f1 itself carries. A fitted basis,")
        print("  not a validated one.")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps({"bins": bins, "fit": fit,
                                    "current_constant": SIGMA_CAL}, indent=2),
                        encoding="utf-8")
    print(f"\n  written to {OUT_PATH.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
