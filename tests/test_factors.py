"""
Tests for the six Trust Score factors and the score orchestrator.

Covers the edge cases that break naive implementations: empty input, a single
unit, a single source, and missing model outputs. Also pins the numbers from
docs/trust_score_spec.md so a refactor cannot silently change the maths.

Run:  python -m pytest tests/ -v
"""

from datetime import datetime, timedelta, timezone

import pytest

from src.preprocess.schema import OpinionUnit
from src.trust import factors as F
from src.trust.constants import LAMBDA, N_MIN
from src.trust.score import compute_trust_score, placeholder_fabrication_probability
from src.trust.weights import DEFAULT_WEIGHTS, fit_weights, renormalise

BASE = datetime(2024, 1, 1, tzinfo=timezone.utc)


def make_unit(source="amazon", phi=None, sigma=None, cred=None, day=0,
              label="positive", scores=None, author=None, disclosed=False):
    return OpinionUnit(
        text="a review of reasonable length about the product",
        source=source,
        timestamp=BASE + timedelta(days=day),
        author_hash=author or f"author-{source}-{day}",
        rating=4.0 if source == "amazon" else None,
        product_id="B0TEST0001",
        sentiment_label=label,
        sentiment_scores=scores or {"positive": 0.8, "neutral": 0.15, "negative": 0.05},
        fabrication_prob=phi,
        promo_prob=sigma,
        is_disclosed=disclosed,
        author_credibility=cred,
    )


# ============================================================ schema contract
class TestSchemaContract:
    def test_rejects_naive_timestamp(self):
        """The timestamp rule is enforced at construction, not hoped for."""
        with pytest.raises(ValueError, match="timezone-aware"):
            OpinionUnit(text="t", source="amazon", timestamp=datetime(2024, 1, 1),
                        author_hash="a", rating=None, product_id="p")

    def test_rejects_unknown_source(self):
        with pytest.raises(ValueError, match="source must be one of"):
            OpinionUnit(text="t", source="flipkart", timestamp=BASE,
                        author_hash="a", rating=None, product_id="p")

    def test_rating_is_optional(self):
        """Reddit and YouTube have no ratings and nothing may depend on them."""
        u = OpinionUnit(text="t", source="reddit", timestamp=BASE,
                        author_hash="a", rating=None, product_id="p")
        assert u.rating is None


# ============================================================ weights
class TestWeights:
    def test_source_weights_ordered_by_incentive(self):
        assert LAMBDA["reddit"] > LAMBDA["youtube"] > LAMBDA["amazon"]

    def test_reddit_is_worth_two_amazon(self):
        assert LAMBDA["reddit"] / LAMBDA["amazon"] == pytest.approx(2.0)

    def test_effective_weight_discounts_likely_fakes(self):
        clean, dirty = make_unit(phi=0.0), make_unit(phi=0.9)
        assert F.effective_weight(clean) > F.effective_weight(dirty)

    def test_default_weights_sum_to_one(self):
        assert sum(DEFAULT_WEIGHTS.values()) == pytest.approx(1.0, abs=1e-6)

    def test_renormalise_restores_unit_sum(self):
        w = renormalise(DEFAULT_WEIGHTS, ["f1", "f2", "f5"])
        assert sum(w.values()) == pytest.approx(1.0)

    def test_single_source_renormalisation_matches_spec(self):
        w = renormalise(DEFAULT_WEIGHTS, ["f1", "f2", "f3", "f5", "f6"])
        assert w["f1"] == pytest.approx(0.1620, abs=5e-4)
        assert w["f2"] == pytest.approx(0.3333, abs=5e-4)
        assert w["f5"] == pytest.approx(0.1827, abs=5e-4)

    def test_fitted_weights_respect_the_box_and_fix_w6(self):
        import numpy as np
        rng = np.random.default_rng(7)
        X = np.column_stack([
            np.clip(rng.normal(mu, sd, 300), 0.01, 1)
            for mu, sd in [(.80, .10), (.62, .14), (.88, .08),
                           (.70, .18), (.85, .12), (.66, .22)]
        ])
        w = fit_weights(X)
        assert sum(w.values()) == pytest.approx(1.0, abs=1e-9)
        assert w["f6"] == pytest.approx(0.12)
        assert all(0.10 - 1e-9 <= v <= 0.25 + 1e-9 for v in w.values())

    def test_f6_would_dominate_if_entropy_weighted(self):
        """
        Regression guard for the trap that motivated excluding f6: entropy
        weighting over all six factors gives it ~44% of the score, turning the
        Trust Score into a review counter.
        """
        import numpy as np
        from src.trust.weights import entropy_weights
        rng = np.random.default_rng(7)
        X = np.column_stack([
            np.clip(rng.normal(mu, sd, 300), 0.01, 1)
            for mu, sd in [(.80, .10), (.62, .14), (.88, .08),
                           (.70, .18), (.85, .12), (.66, .22)]
        ])
        assert entropy_weights(X)[5] > 0.35
        assert fit_weights(X)["f6"] == pytest.approx(0.12)  # and the fix holds


# ============================================================ f1
class TestF1Authenticity:
    def test_worked_example_from_spec(self):
        units = [make_unit("amazon", phi=0.10, day=0),
                 make_unit("amazon", phi=0.80, day=1),
                 make_unit("reddit", phi=0.12, day=2)]
        assert F.f1_authenticity(units) == pytest.approx(0.715, abs=1e-3)

    def test_source_weighting_changes_the_answer(self):
        """If it matched the unweighted mean, lambda would not be doing anything."""
        units = [make_unit("amazon", phi=0.10, day=0),
                 make_unit("amazon", phi=0.80, day=1),
                 make_unit("reddit", phi=0.12, day=2)]
        unweighted = 1 - (0.10 + 0.80 + 0.12) / 3
        assert F.f1_authenticity(units) != pytest.approx(unweighted, abs=1e-3)

    def test_none_when_nothing_scored(self):
        assert F.f1_authenticity([make_unit(phi=None)]) is None

    def test_empty_returns_none(self):
        assert F.f1_authenticity([]) is None

    def test_uses_all_units_not_just_credible(self):
        """
        f1 must see the units it condemns. Measuring the fabricated share of the
        already-filtered subset would give a high f1 for every product.
        """
        units = [make_unit("amazon", phi=0.05, day=0), make_unit("amazon", phi=0.95, day=1)]
        assert F.f1_authenticity(units) == pytest.approx(0.5, abs=1e-6)


# ============================================================ f2
class TestF2ReviewerCredibility:
    def test_weighted_mean(self):
        units = [make_unit("reddit", phi=0.0, cred=0.9, day=0, author="a"),
                 make_unit("reddit", phi=0.0, cred=0.5, day=1, author="b")]
        assert F.f2_reviewer_credibility(units) == pytest.approx(0.7, abs=1e-6)

    def test_none_without_credibility_estimates(self):
        assert F.f2_reviewer_credibility([make_unit(cred=None)]) is None

    def test_author_deduplication(self):
        """One author writing many units must not get many votes."""
        many = [make_unit("amazon", phi=0.0, cred=0.1, day=d, author="spammer")
                for d in range(20)]
        one = [make_unit("amazon", phi=0.0, cred=0.9, day=99, author="honest")]
        result = F.f2_reviewer_credibility(many + one)
        naive = (20 * 0.1 + 0.9) / 21
        assert result > naive  # capping pulled the prolific author's influence down

    def test_shrinkage_pulls_unknown_authors_to_neutral(self):
        assert F.shrink_credibility(0.95, 1) == pytest.approx(0.5750, abs=1e-4)
        assert F.shrink_credibility(0.90, 30) == pytest.approx(0.8429, abs=1e-4)
        assert F.shrink_credibility(0.10, 1) == pytest.approx(0.4333, abs=1e-4)

    def test_shrinkage_is_monotone_in_evidence(self):
        vals = [F.shrink_credibility(0.9, n) for n in (1, 2, 5, 10, 30)]
        assert vals == sorted(vals)


# ============================================================ f3
class TestF3SponsorshipIndependence:
    def test_disclosed_promotion_does_not_penalise(self):
        disclosed = [make_unit(phi=0.0, sigma=0.95, disclosed=True)]
        assert F.f3_sponsorship_independence(disclosed) == pytest.approx(1.0, abs=1e-6)

    def test_undisclosed_promotion_penalises_heavily(self):
        undisclosed = [make_unit(phi=0.0, sigma=0.95, disclosed=False)]
        assert F.f3_sponsorship_independence(undisclosed) == pytest.approx(0.05, abs=1e-6)

    def test_none_without_estimates(self):
        assert F.f3_sponsorship_independence([make_unit(sigma=None)]) is None


# ============================================================ f4
class TestF4CrossPlatformAgreement:
    def test_none_with_one_source(self):
        units = [make_unit("amazon", phi=0.0, day=d) for d in range(30)]
        assert F.f4_cross_platform_agreement(units) is None

    def test_identical_distributions_give_one(self):
        scores = {"positive": 0.7, "neutral": 0.2, "negative": 0.1}
        units = ([make_unit("amazon", phi=0.0, day=d, scores=scores) for d in range(15)]
                 + [make_unit("reddit", phi=0.0, day=d, scores=scores) for d in range(15)])
        assert F.f4_cross_platform_agreement(units) == pytest.approx(1.0, abs=1e-6)

    def test_disagreement_lowers_the_factor(self):
        rosy = {"positive": 0.85, "neutral": 0.10, "negative": 0.05}
        grim = {"positive": 0.20, "neutral": 0.25, "negative": 0.55}
        units = ([make_unit("amazon", phi=0.0, day=d, scores=rosy) for d in range(15)]
                 + [make_unit("reddit", phi=0.0, day=d, scores=grim) for d in range(15)])
        assert F.f4_cross_platform_agreement(units) < 0.5

    def test_source_below_minimum_is_excluded(self):
        units = ([make_unit("amazon", phi=0.0, day=d) for d in range(15)]
                 + [make_unit("reddit", phi=0.0, day=d) for d in range(3)])
        assert F.f4_cross_platform_agreement(units) is None  # reddit has < N_SRC

    def test_js_distance_beats_raw_jsd_for_spread(self):
        """The reason f4 uses sqrt(JSD) with exponential decay, pinned as a test."""
        P, Q = (0.70, 0.20, 0.10), (0.40, 0.30, 0.30)
        assert F.jensen_shannon_divergence(P, Q) == pytest.approx(0.0749, abs=1e-3)
        assert F.jensen_shannon_distance(P, Q) == pytest.approx(0.2737, abs=1e-3)
        assert 1 - F.jensen_shannon_divergence(P, Q) > 0.92  # the unusable version

    def test_jsd_properties(self):
        P, Q = (0.7, 0.2, 0.1), (0.4, 0.3, 0.3)
        assert F.jensen_shannon_divergence(P, P) == pytest.approx(0.0, abs=1e-12)
        assert F.jensen_shannon_divergence(P, Q) == pytest.approx(
            F.jensen_shannon_divergence(Q, P), abs=1e-12)
        assert F.jensen_shannon_divergence((1, 0, 0), (0, 0, 1)) == pytest.approx(1.0, abs=1e-9)


# ============================================================ f5
class TestF5TemporalConsistency:
    def test_regular_arrivals_score_high(self):
        units = [make_unit("amazon", phi=0.0, day=d * 2) for d in range(30)]
        assert F.f5_temporal_consistency(units) > 0.95

    def test_campaign_is_penalised(self):
        clumped = [make_unit("amazon", phi=0.0, day=10) for _ in range(20)]
        spread = [make_unit("amazon", phi=0.0, day=d * 12) for d in range(10)]
        for i, u in enumerate(clumped):
            u.author_hash = f"burst-{i}"
        assert F.f5_temporal_consistency(clumped + spread) < 0.6

    def test_none_with_too_few_units(self):
        assert F.f5_temporal_consistency([make_unit(day=d) for d in range(3)]) is None

    def test_burstiness_bounds(self):
        regular = [BASE + timedelta(days=2 * i) for i in range(30)]
        assert F.burstiness(regular) == pytest.approx(-1.0, abs=1e-6)


# ============================================================ f6
class TestF6EvidenceSufficiency:
    def test_saturation_points_from_spec(self):
        import math
        from src.trust.constants import KAPPA
        assert 1 - math.exp(-35 / KAPPA) == pytest.approx(0.5034, abs=1e-3)
        assert 1 - math.exp(-100 / KAPPA) == pytest.approx(0.8647, abs=1e-3)

    def test_monotone_in_evidence(self):
        small = [make_unit("amazon", phi=0.1, day=d) for d in range(10)]
        large = [make_unit("amazon", phi=0.1, day=d) for d in range(100)]
        assert F.f6_evidence_sufficiency(large) > F.f6_evidence_sufficiency(small)

    def test_empty_is_zero(self):
        assert F.f6_evidence_sufficiency([]) == 0.0

    def test_kish_equals_n_for_equal_weights(self):
        assert F.kish_effective_n([0.5] * 40) == pytest.approx(40.0, abs=1e-9)

    def test_kish_falls_for_unequal_weights(self):
        assert F.kish_effective_n([1.0] * 20 + [0.1] * 20) < 40.0


# ============================================================ orchestrator
class TestComputeTrustScore:
    def test_refuses_below_n_min(self):
        result = compute_trust_score([make_unit("amazon", day=d) for d in range(8)],
                                     n_iterations=50)
        assert result["refused"] is True
        assert result["trust_score"] is None
        assert "at least 20" in result["refusal_reason"]

    def test_empty_input_refuses_cleanly(self):
        result = compute_trust_score([], n_iterations=50)
        assert result["refused"] is True
        assert result["n_total"] == 0

    def test_single_unit_refuses_cleanly(self):
        result = compute_trust_score([make_unit()], n_iterations=50)
        assert result["refused"] is True

    def test_scores_above_n_min(self):
        units = [make_unit("amazon", day=d, cred=0.6, sigma=0.05) for d in range(40)]
        result = compute_trust_score(units, n_iterations=200)
        assert result["refused"] is False
        assert 0 <= result["trust_score"] <= 100

    def test_contributions_sum_to_the_score(self):
        units = [make_unit("amazon", day=d, cred=0.6, sigma=0.05) for d in range(40)]
        result = compute_trust_score(units, n_iterations=200)
        total = sum(c["contribution"] for c in result["contributions"].values())
        assert 100 * total == pytest.approx(result["trust_score"], abs=1e-6)

    def test_weights_used_sum_to_one(self):
        units = [make_unit("amazon", day=d) for d in range(40)]
        result = compute_trust_score(units, n_iterations=100)
        assert sum(result["weights_used"].values()) == pytest.approx(1.0, abs=1e-9)

    def test_unavailable_factors_are_dropped_and_reported(self):
        units = [make_unit("amazon", day=d) for d in range(40)]  # no cred, no promo
        result = compute_trust_score(units, n_iterations=100)
        assert "f2" in result["factors_unavailable"]
        assert "f3" in result["factors_unavailable"]
        assert "f4" in result["factors_unavailable"]  # single source
        assert "f2" not in result["weights_used"]

    def test_single_source_flagged(self):
        units = [make_unit("amazon", day=d) for d in range(40)]
        assert compute_trust_score(units, n_iterations=100)["single_source"] is True

    def test_disagreement_costs_points(self):
        """The project's central claim, as a test."""
        rosy = {"positive": 0.85, "neutral": 0.10, "negative": 0.05}
        grim = {"positive": 0.20, "neutral": 0.25, "negative": 0.55}
        agree = ([make_unit("amazon", day=d, scores=rosy, cred=0.6, sigma=0.05) for d in range(20)]
                 + [make_unit("reddit", day=d, scores=rosy, cred=0.6, sigma=0.05, author=f"r{d}")
                    for d in range(20)])
        disagree = ([make_unit("amazon", day=d, scores=rosy, cred=0.6, sigma=0.05) for d in range(20)]
                    + [make_unit("reddit", day=d, scores=grim, cred=0.6, sigma=0.05, author=f"r{d}")
                       for d in range(20)])
        a = compute_trust_score(agree, n_iterations=200)["trust_score"]
        d = compute_trust_score(disagree, n_iterations=200)["trust_score"]
        assert a - d > 5, f"disagreement must cost real points, got {a - d:.1f}"

    def test_fake_heavy_scores_lower(self):
        clean = [make_unit("amazon", day=d, phi=0.05, cred=0.6, sigma=0.02) for d in range(40)]
        dirty = [make_unit("amazon", day=d, phi=0.45, cred=0.6, sigma=0.02) for d in range(40)]
        c = compute_trust_score(clean, use_placeholder=False, n_iterations=200)["trust_score"]
        f = compute_trust_score(dirty, use_placeholder=False, n_iterations=200)["trust_score"]
        assert c > f

    def test_explain_never_raises(self):
        from src.trust.score import explain
        for n in (0, 1, 8, 40):
            units = [make_unit("amazon", day=d) for d in range(n)]
            assert isinstance(explain(compute_trust_score(units, n_iterations=50)), str)


# ============================================================ the bootstrap bug
class TestBootstrapDeterminism:
    """
    The defect this suite exists to prevent coming back: the old implementation
    re-drew a random placeholder phi inside every bootstrap iteration, so the
    interval measured the RNG rather than the data.
    """

    def test_placeholder_phi_is_deterministic(self):
        u = make_unit()
        assert placeholder_fabrication_probability(u) == placeholder_fabrication_probability(u)

    def test_placeholder_phi_varies_between_units(self):
        values = {placeholder_fabrication_probability(make_unit("amazon", day=d))
                  for d in range(20)}
        assert len(values) > 15, "placeholder must vary across units, deterministically"

    def test_placeholder_phi_in_expected_range(self):
        for d in range(50):
            phi = placeholder_fabrication_probability(make_unit("amazon", day=d))
            assert 0.10 <= phi <= 0.20

    def test_identical_input_gives_identical_score_and_ci(self):
        units = [make_unit("amazon", day=d, cred=0.6, sigma=0.05) for d in range(40)]
        a = compute_trust_score(units, n_iterations=300)
        b = compute_trust_score(
            [make_unit("amazon", day=d, cred=0.6, sigma=0.05) for d in range(40)],
            n_iterations=300,
        )
        assert a["trust_score"] == pytest.approx(b["trust_score"], abs=1e-9)
        assert a["confidence_interval"][0] == pytest.approx(b["confidence_interval"][0], abs=1e-9)
        assert a["confidence_interval"][1] == pytest.approx(b["confidence_interval"][1], abs=1e-9)

    def test_shared_calibration_bias_widens_the_interval(self):
        """Independent noise averages away; a systematic bias does not."""
        units = [make_unit("amazon", day=d, phi=0.15, cred=0.6, sigma=0.05)
                 for d in range(120)]
        narrow = compute_trust_score(units, sigma_cal=0.0, n_iterations=1500,
                                     use_placeholder=False)
        wide = compute_trust_score(units, sigma_cal=0.5, n_iterations=1500,
                                   use_placeholder=False)
        w_narrow = narrow["ci_width"]
        w_wide = wide["ci_width"]
        assert w_wide > w_narrow, f"{w_wide:.2f} should exceed {w_narrow:.2f}"

    def test_stratified_resampling_preserves_source_mix(self):
        """
        Unstratified resampling can produce a sample with zero units from a
        source, leaving f4 undefined for that iteration.
        """
        from src.trust.bootstrap import bootstrap_confidence_interval
        units = ([make_unit("amazon", day=d) for d in range(30)]
                 + [make_unit("reddit", day=d, author=f"r{d}") for d in range(12)])
        seen = []

        def spy(sample):
            counts = {}
            for u in sample:
                counts[u.source] = counts.get(u.source, 0) + 1
            seen.append(counts)
            return 50.0

        bootstrap_confidence_interval(units, spy, n_iterations=200)
        assert all(c.get("amazon") == 30 and c.get("reddit") == 12 for c in seen)
