"""
The Dawid-Skene label model's estimator contract.

WHAT IS ACTUALLY BEING PINNED HERE
    Not "the label model is accurate" -- on synthetic data any combiner can
    be made to look good, and on the live corpus there is no ground truth to
    be accurate against (that absence is the entire reason this module
    exists; see its docstring).

    What these pin is the two claims the module makes that max() cannot:
      1. A signal that APPLIED AND CLEARED a unit is evidence FOR that unit,
         distinguishable from a signal that never applied at all.
      2. Per-signal reliability is recoverable without ever seeing a label.
    Plus the invariants an EM implementation has to hold regardless of data:
    monotone likelihood, and a class orientation that cannot silently invert.

    Small n and loose iteration budgets throughout -- these are correctness
    tests, not the convergence study that lives in the module's own
    --self-test (which uses 4000 units and takes seconds).
"""

import numpy as np
import pytest

from src.intelligence.label_model import (
    ABSTAIN,
    VOTE_CLEAN,
    VOTE_FIRED,
    fit,
    predict_proba,
)


def _synthetic(n=800, seed=7, specs=None):
    """Votes from signals with known error rates. specs are
    (P(fire|genuine), P(fire|fabricated), P(abstain))."""
    rng = np.random.default_rng(seed)
    specs = specs or [(0.02, 0.60, 0.40), (0.12, 0.70, 0.20), (0.40, 0.80, 0.10)]
    true = (rng.random(n) < 0.3).astype(int)
    votes = []
    for i in range(n):
        row = []
        for p_fp, p_tp, p_abstain in specs:
            if rng.random() < p_abstain:
                row.append(ABSTAIN)
            else:
                p = p_tp if true[i] else p_fp
                row.append(VOTE_FIRED if rng.random() < p else VOTE_CLEAN)
        votes.append(row)
    return votes, true


class TestEstimatorInvariants:
    def test_likelihood_is_monotone_non_decreasing(self):
        """EM's defining guarantee. A decrease means the M-step and the
        E-step disagree about the model, which is a real bug and not a
        tuning issue."""
        votes, _ = _synthetic()
        lls = []
        for max_iter in range(1, 12):
            lls.append(fit(votes, max_iter=max_iter)["log_likelihood"])
        finite = [x for x in lls if np.isfinite(x)]
        assert finite == sorted(finite), f"likelihood decreased: {finite}"

    def test_posteriors_are_probabilities(self):
        votes, _ = _synthetic()
        p = fit(votes)["posteriors"]
        assert np.all(p >= 0.0) and np.all(p <= 1.0)

    def test_converges_within_the_default_budget(self):
        votes, _ = _synthetic()
        assert fit(votes)["converged"] is True

    def test_rejects_empty_input(self):
        with pytest.raises(ValueError):
            fit([])


class TestTheClaimsMaxCannotMake:
    """The two structural arguments in the module docstring, as tests."""

    def test_a_clean_vote_is_evidence_of_genuineness(self):
        """
        THE CORE CLAIM. Two units, neither with any signal firing: one that
        every signal examined and cleared, one that every signal abstained
        on. max() scores both identically (nothing fired, so nothing is
        added). The label model must rank the examined-and-cleared unit as
        LESS suspicious -- absence of evidence and evidence of absence are
        different, and only one combiner can tell them apart.
        """
        votes, _ = _synthetic()
        cleared = [VOTE_CLEAN, VOTE_CLEAN, VOTE_CLEAN]
        unexamined = [ABSTAIN, ABSTAIN, ABSTAIN]
        out = fit(votes)
        p = predict_proba([cleared, unexamined],
                          out["class_prior"], out["confusion"])
        assert p[0] < p[1], (
            f"examined-and-cleared ({p[0]:.4f}) must score below "
            f"never-examined ({p[1]:.4f})")

    def test_an_unexamined_unit_falls_back_to_the_class_prior(self):
        """With nothing observed, the answer must be the base rate -- not
        0, which would assert genuineness nobody checked."""
        votes, _ = _synthetic()
        out = fit(votes)
        p = predict_proba([[ABSTAIN, ABSTAIN, ABSTAIN]],
                          out["class_prior"], out["confusion"])
        assert p[0] == pytest.approx(out["class_prior"][1], abs=1e-9)

    def test_recovers_which_signal_is_more_reliable_without_labels(self):
        """
        Signal 0 is near-perfect (2% false positives), signal 2 is
        trigger-happy (40%). Nothing in the input says so. The fitted
        confusion matrices must still separate them -- that estimate is the
        interpretable output the paper's claim rests on.
        """
        votes, _ = _synthetic()
        conf = fit(votes)["confusion"]
        precision = conf[:, 1, VOTE_FIRED] / (
            conf[:, 1, VOTE_FIRED] + conf[:, 0, VOTE_FIRED])
        assert precision[0] > precision[2], (
            f"the reliable signal ({precision[0]:.3f}) should outrank the "
            f"trigger-happy one ({precision[2]:.3f})")


class TestClassOrientation:
    """
    Label switching is the failure mode that matters most here: an inverted
    model returns confident, plausible, exactly-backwards fabrication
    probabilities. It must be impossible, not merely unlikely.
    """

    def test_class_one_is_the_class_signals_fire_on(self):
        votes, true = _synthetic()
        out = fit(votes)
        fired_any = np.array([any(v == VOTE_FIRED for v in r) for r in votes])
        assert out["posteriors"][fired_any].mean() > out["posteriors"][~fired_any].mean()

    def test_posteriors_correlate_with_the_planted_truth_not_against_it(self):
        """Sign check. A model that ranked fabricated units BELOW genuine
        ones would still have a valid likelihood -- this is what stops that
        being returned as a result."""
        votes, true = _synthetic()
        p = fit(votes)["posteriors"]
        assert p[true == 1].mean() > p[true == 0].mean()


class TestAbstentionHandling:
    def test_a_signal_that_always_abstains_does_not_break_the_fit(self):
        """Real case: `new account, no grounded detail` never applies to an
        all-Amazon product, since Amazon carries no account age."""
        votes, _ = _synthetic()
        with_dead = [row + [ABSTAIN] for row in votes]
        out = fit(with_dead)
        assert out["converged"]
        assert np.all(np.isfinite(out["posteriors"]))

    def test_a_signal_that_never_fires_does_not_produce_infinities(self):
        """Smoothing's job -- without pseudocounts an unfired signal gets
        P(fire | class) = 0 and the first real firing yields log(0)."""
        votes, _ = _synthetic()
        with_silent = [row + [VOTE_CLEAN] for row in votes]
        out = fit(with_silent)
        assert np.all(np.isfinite(out["confusion"]))
        p = predict_proba([[VOTE_CLEAN] * 3 + [VOTE_FIRED]],
                          out["class_prior"], out["confusion"])
        assert np.isfinite(p[0])
