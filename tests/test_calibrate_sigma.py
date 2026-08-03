"""
Tests for the SIGMA_CAL fit (E10).

SIGMA_CAL sets the width of every confidence interval the project reports, so
the arithmetic that produces it needs pinning harder than most. Two properties
carry it:

  1. the residual is measured on the LOGIT scale, because that is the scale the
     bootstrap perturbs on -- a probability-scale sd would be a different
     quantity wearing the same name
  2. sparse bins are dropped, because a 3-unit bin whose observed frequency is
     0.0 or 1.0 produces a huge residual that is a statement about the bin's
     size and would otherwise set the width of every interval in the project
"""

import numpy as np
import pytest

from src.eval.calibrate_sigma import MIN_BIN, N_BINS, fit_sigma, reliability_bins


def _perfect(n=20_000, seed=0):
    """
    A perfectly calibrated detector: P(y=1) really is phi.

    n is large on purpose. The residual is measured on the LOGIT scale, where
    sensitivity is 1/(p(1-p)) -- so near phi = 0.05 a binomial wobble of half a
    percentage point is a logit residual of ~0.1. At 200 units per bin even a
    perfect detector shows residuals around 0.65, which is the fixture being
    underpowered rather than the detector being miscalibrated. 2,000 per bin
    puts the sampling noise well below the effect these tests are about.
    """
    rng = np.random.default_rng(seed)
    phi = rng.uniform(0.02, 0.98, n)
    y = (rng.random(n) < phi).astype(int)
    return phi, y


class TestReliabilityBins:
    def test_perfect_calibration_gives_near_zero_residuals(self):
        phi, y = _perfect()
        bins = reliability_bins(phi, y)
        assert bins, "a uniform phi should populate several bins"
        assert max(abs(b["residual_logit"]) for b in bins) < 0.6

    def test_predicted_and_observed_are_both_reported(self):
        phi, y = _perfect()
        for b in reliability_bins(phi, y):
            assert 0.0 <= b["predicted"] <= 1.0
            assert 0.0 <= b["observed"] <= 1.0
            assert b["n"] >= MIN_BIN

    def test_sparse_bins_are_dropped(self):
        """THE guard. Without it a 3-unit bin at observed 0.0 contributes a
        residual of several logits and dominates the sd."""
        phi = np.concatenate([np.full(500, 0.25), np.array([0.95, 0.96, 0.97])])
        y = np.concatenate([(np.arange(500) % 4 == 0).astype(int), [0, 0, 0]])
        bins = reliability_bins(phi, y)
        assert all(b["n"] >= MIN_BIN for b in bins)
        assert all(b["lo"] < 0.9 for b in bins), "the 3-unit high bin survived"

    def test_an_overconfident_detector_shows_negative_residuals(self):
        """phi says 0.9, reality says 0.5 -> logit(0.5) - logit(0.9) < 0."""
        rng = np.random.default_rng(1)
        phi = rng.uniform(0.85, 0.95, 600)
        y = (rng.random(600) < 0.5).astype(int)
        bins = reliability_bins(phi, y)
        assert bins and all(b["residual_logit"] < 0 for b in bins)

    def test_extreme_bins_do_not_produce_infinities(self):
        phi = np.full(200, 0.999)
        y = np.ones(200, dtype=int)
        for b in reliability_bins(phi, y):
            assert np.isfinite(b["residual_logit"])

    def test_bin_count_is_configurable_and_bounded(self):
        phi, y = _perfect()
        assert len(reliability_bins(phi, y, n_bins=N_BINS)) <= N_BINS


class TestFitSigma:
    def test_perfect_calibration_fits_a_small_sigma(self):
        phi, y = _perfect()
        f = fit_sigma(reliability_bins(phi, y))
        assert f["weighted"] < 0.5
        assert abs(f["mean_residual"]) < 0.5

    def test_weighted_and_unweighted_are_both_returned(self):
        phi, y = _perfect()
        f = fit_sigma(reliability_bins(phi, y))
        for k in ("unweighted", "weighted", "n_bins", "n_units"):
            assert k in f

    def test_weighting_follows_bin_size(self):
        """A large well-behaved bin and a small wild one: the weighted sd must
        sit below the unweighted, or the weighting is not doing its job."""
        bins = [
            {"n": 900, "residual_logit": 0.01, "predicted": .3, "observed": .3,
             "lo": .3, "hi": .4},
            {"n": 25, "residual_logit": 1.40, "predicted": .8, "observed": .95,
             "lo": .8, "hi": .9},
        ]
        f = fit_sigma(bins)
        assert f["weighted"] < f["unweighted"]

    def test_too_few_bins_is_nan_not_a_confident_zero(self):
        """One bin has no spread. Returning 0.0 would silently disable level 2
        of the bootstrap and make every interval implausibly tight."""
        f = fit_sigma([{"n": 100, "residual_logit": 0.2, "predicted": .5,
                        "observed": .55, "lo": .5, "hi": .6}])
        assert np.isnan(f["unweighted"]) and np.isnan(f["weighted"])

    def test_empty_input_is_safe(self):
        f = fit_sigma([])
        assert np.isnan(f["weighted"])
        assert f["n_units"] == 0


class TestLogitScale:
    def test_residual_is_on_the_logit_scale_not_the_probability_scale(self):
        """
        0.90 -> 0.95 is +0.05 in probability and +0.75 in logit. The bootstrap
        perturbs logits, so the sd must be measured there; measuring on the
        probability scale would understate the width near 0 and 1.
        """
        bins = [{"n": 100, "predicted": 0.90, "observed": 0.95,
                 "lo": .9, "hi": 1.0, "residual_logit": 0.0}]
        got = reliability_bins(np.full(100, 0.90), np.concatenate(
            [np.ones(95, int), np.zeros(5, int)]))
        assert got
        assert got[0]["residual_logit"] == pytest.approx(0.7472, abs=1e-3)
        assert got[0]["residual_logit"] > 0.05, "looks like a probability-scale diff"
