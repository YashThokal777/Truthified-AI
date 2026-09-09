"""
Tests for the six Trust Score factors and the score orchestrator.

Covers the edge cases that break naive implementations: empty input, a single
unit, a single source, and missing model outputs. Also pins the numbers from
docs/trust_score_spec.md so a refactor cannot silently change the maths.

Run:  python -m pytest tests/ -v
"""

import math
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from src.preprocess.schema import OpinionUnit
from src.trust import factors as F
from src.trust.constants import D0, F3_SRC_MIN, LAMBDA, N_MIN
from src.trust.score import compute_trust_score, placeholder_fabrication_probability
from src.trust.weights import DEFAULT_WEIGHTS, fit_weights, renormalise

BASE = datetime(2024, 1, 1, tzinfo=timezone.utc)


def make_unit(source="amazon", phi=None, sigma=None, cred=None, day=0,
              label="positive", scores=None, author=None, disclosed=False,
              sponsored=None):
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
        video_sponsored=sponsored,
    )


# ============================================================ schema contract
class TestSchemaContract:
    def test_rejects_naive_timestamp(self):
        """The timestamp rule is enforced at construction, not hoped for."""
        with pytest.raises(ValueError, match="timezone-aware"):
            OpinionUnit(text="t", source="amazon", timestamp=datetime(2024, 1, 1),
                        author_hash="a", rating=None, product_id="p")

    def test_rejects_unknown_source(self):
        # Was "flipkart" until 2026-07-30, when Flipkart became a real source and
        # this test started asserting the opposite of the truth. Uses a platform
        # the project has no collector for, so it cannot rot the same way.
        with pytest.raises(ValueError, match="source must be one of"):
            OpinionUnit(text="t", source="tiktok", timestamp=BASE,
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
        assert w["f1"] == pytest.approx(0.1769, abs=5e-4)
        assert w["f2"] == pytest.approx(0.1769, abs=5e-4)
        assert w["f5"] == pytest.approx(0.3492, abs=5e-4)

    def test_f6_keeps_its_rubric_weight_when_factors_drop_out(self):
        """
        REGRESSION. w6 is fixed at 0.12 by rubric, not derived, because entropy
        weighting hands f6 44% and the score then mostly measures HOW MANY
        REVIEWS EXIST. Renormalising it proportionally with the derived weights
        reinstated that trap whenever a factor was missing -- 19.1% with f4
        absent, 23.7% with f1 and f4 both absent -- and f4 is uncomputable for
        199 of the 283 scorable products.
        """
        from src.trust.constants import W6_FIXED

        for avail in (["f1", "f2", "f3", "f4", "f5", "f6"],
                      ["f1", "f2", "f5", "f6"],
                      ["f2", "f5", "f6"],
                      ["f2", "f4", "f6"]):
            w = renormalise(DEFAULT_WEIGHTS, avail)
            assert w["f6"] == pytest.approx(W6_FIXED, abs=1e-9), avail
            assert sum(w.values()) == pytest.approx(1.0)

    def test_f6_alone_takes_the_whole_weight(self):
        """Degenerate but must be total: nothing else is there to share with."""
        assert renormalise(DEFAULT_WEIGHTS, ["f6"]) == {"f6": 1.0}

    def test_renormalise_without_f6_is_proportional(self):
        w = renormalise(DEFAULT_WEIGHTS, ["f4", "f5"])
        assert sum(w.values()) == pytest.approx(1.0)
        # f4 and f5 both sit at W_CEIL in DEFAULT, so renormalising the pair
        # must leave them equal. f2 was the other half of this pair before the
        # refit dropped it to the floor.
        assert w["f4"] == pytest.approx(w["f5"], abs=1e-9)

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
    """
    f3 is scoped to YouTube only (2026-08-04): Amazon's incentivised-review
    population was removed by FTC-driven platform policy in 2016, so there is
    no structural way for undisclosed sponsorship to appear in Amazon review
    text. make_unit() defaults to source="amazon" -- every unit below sets
    source="youtube" explicitly so these tests exercise the platform the
    factor actually applies to, not the one it is scoped away from.
    """

    @staticmethod
    def _yt(n, sponsored, start=0):
        """n YouTube units, enough to clear F3_SRC_MIN unless said otherwise."""
        return [make_unit(source="youtube", phi=0.0, sponsored=sponsored,
                          day=start + d) for d in range(n)]

    def test_a_declared_sponsored_video_penalises_in_full(self):
        assert F.f3_sponsorship_independence(
            self._yt(12, True)) == pytest.approx(0.0, abs=1e-6)

    def test_an_undeclared_video_does_not_penalise(self):
        assert F.f3_sponsorship_independence(
            self._yt(12, False)) == pytest.approx(1.0, abs=1e-6)

    def test_f3_is_the_unsponsored_share_of_evidence_mass(self):
        """Fifteen clean units and five sponsored -> f3 = 0.75, by evidence mass."""
        units = self._yt(15, False) + self._yt(5, True, start=15)
        assert F.f3_sponsorship_independence(units) == pytest.approx(0.75, abs=1e-6)

    def test_none_without_estimates(self):
        """'Never asked' is not 'not sponsored' -- an unset flag yields None."""
        assert F.f3_sponsorship_independence(self._yt(12, None)) is None

    def test_below_the_gate_returns_none(self):
        """
        f3 is a SHARE, so its resolution is 1/n. Ungated, three comments on one
        sponsored video score 0.000 -- the most extreme value the factor can
        take, off three units. Measured on the real corpus: 6 of the 10
        penalised products had fewer than 10 YouTube units and two scored
        exactly 0.000 on 3 and 7. Same gate, value and reason as F5_SRC_MIN.
        """
        assert F.f3_sponsorship_independence(self._yt(F3_SRC_MIN - 1, True)) is None
        assert F.f3_sponsorship_independence(
            self._yt(F3_SRC_MIN, True)) == pytest.approx(0.0, abs=1e-6)

    def test_the_gate_counts_resolved_units_not_all_youtube_units(self):
        """
        A product with 50 YouTube comments of which 4 resolve to a video
        declaration has 4 units of evidence about sponsorship, not 50. Counting
        the unresolved ones would clear the gate on units that tell f3 nothing.
        """
        units = self._yt(4, True) + self._yt(46, None, start=4)
        assert F.f3_sponsorship_independence(units) is None

    def test_amazon_units_excluded_even_when_flagged(self):
        """
        The scoping decision, locked in: an Amazon unit must not enter f3 --
        that source cannot structurally carry the signal, so any flag on it is
        noise, not evidence.
        """
        amazon = [make_unit(source="amazon", phi=0.0, sponsored=True, day=d)
                  for d in range(12)]
        assert F.f3_sponsorship_independence(amazon) is None

    def test_amazon_units_do_not_dilute_youtube_signal(self):
        """Mixed sources: only the YouTube units should count toward f3."""
        mixed = [make_unit(source="amazon", phi=0.0, sponsored=True, day=d)
                 for d in range(12)] + self._yt(12, False, start=12)
        assert F.f3_sponsorship_independence(mixed) == pytest.approx(1.0, abs=1e-6)

    def test_creator_disclosure_does_not_exempt_the_commenter(self):
        """
        `(1 - disclosed)` exempts a unit whose OWN AUTHOR disclosed. The paid
        declaration belongs to the video's CREATOR; the commenter disclosed
        nothing and is still speaking under an ad.

        Applying the exemption here would also be self-defeating: the
        declaration IS the detector, so disclosed would be true exactly when
        sponsorship is detected and f3 would be 1.0 everywhere.
        """
        units = [make_unit(source="youtube", phi=0.0, sponsored=True,
                           disclosed=True, day=d) for d in range(12)]
        assert F.f3_sponsorship_independence(units) == pytest.approx(0.0, abs=1e-6)

    def test_computed_over_all_units_not_the_credible_subset(self):
        """
        THE REGRESSION THAT MAKES f3 MEAN ANYTHING. credible_subset drops units
        with promo_prob > TAU_PROMO. If f3 were measured over that subset, the
        sponsored units would already be gone and every product would score 1.0
        -- the trap f1_authenticity's docstring names.

        Here the sponsored unit also carries a high promo_prob, so it IS absent
        from the credible subset; f3 must still see it.
        """
        units = self._yt(6, False) + [
            make_unit(source="youtube", phi=0.0, sponsored=True, sigma=0.99,
                      day=6 + d) for d in range(6)
        ]
        credible = F.credible_subset(units)
        assert len(credible) == 6, "precondition: the sponsored units are filtered out"
        assert F.f3_sponsorship_independence(units) == pytest.approx(0.5, abs=1e-6)
        assert F.compute_all_factors(units, credible)["f3"] == pytest.approx(0.5, abs=1e-6)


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


# ============================================================ f4 neutral basis
class TestF4NeutralIsAbstention:
    """
    f4 is computed on the TWO-BIN direction distribution: neutral mass abstains
    rather than counting as a third position. Measured on 46 products, the two
    sources' neutral rates correlate -0.032 -- it is a platform level offset
    (amazon 0.159, youtube 0.478), not a product property.
    """

    def test_abstention_is_not_contradiction(self):
        """
        THE regression test, and the whole argument in one case. Both sources
        agree the product is good; one source is simply far more talkative about
        it. Three-bin scores that as substantial disagreement. It is not
        disagreement -- neither source contradicts the other.
        """
        decisive = {"positive": 0.90, "neutral": 0.05, "negative": 0.05}
        reticent = {"positive": 0.27, "neutral": 0.70, "negative": 0.03}
        units = ([make_unit("amazon", phi=0.0, day=d, scores=decisive) for d in range(15)]
                 + [make_unit("youtube", phi=0.0, day=d, scores=reticent) for d in range(40)])

        three_bin = F.source_sentiment_distributions(units)
        pooled_three = math.exp(
            -F.jensen_shannon_distance(three_bin["amazon"], three_bin["youtube"]) / D0)
        assert pooled_three < 0.55, "three-bin should have called this disagreement"

        assert F.f4_cross_platform_agreement(units) > 0.75

    def test_opposite_verdicts_are_still_penalised(self):
        """Two-bin must not launder genuine contradiction into agreement."""
        rosy = {"positive": 0.85, "neutral": 0.10, "negative": 0.05}
        grim = {"positive": 0.10, "neutral": 0.10, "negative": 0.80}
        units = ([make_unit("amazon", phi=0.0, day=d, scores=rosy) for d in range(15)]
                 + [make_unit("youtube", phi=0.0, day=d, scores=grim) for d in range(15)])
        assert F.f4_cross_platform_agreement(units) < 0.3

    def test_neutral_mass_abstains_it_does_not_get_a_full_vote(self):
        """
        The reason this is marginalisation and not "renormalise each unit".
        Per-unit renormalisation would give a 96%-neutral unit the same say as a
        confident one; aggregating first gives it 4% of a say.
        """
        confident_pos = {"positive": 0.96, "neutral": 0.02, "negative": 0.02}
        faint_neg = {"positive": 0.01, "neutral": 0.96, "negative": 0.03}

        # Fourteen confident positives and one unit that leans negative, faintly.
        units = [make_unit("amazon", phi=0.0, day=d, scores=confident_pos)
                 for d in range(14)]
        units += [make_unit("amazon", phi=0.0, day=99, scores=faint_neg)]
        d = F.source_direction_distributions(units)["amazon"]
        assert d[0] > 0.9, "a near-fully-neutral unit must not swing the direction"

    def test_gate_counts_directional_units_not_raw_units(self):
        """
        A source with plenty of units but almost no expressed valence must not
        clear a gate that exists to guarantee enough evidence. 30 units that are
        95% neutral supply 1.5 units of direction.
        """
        decisive = {"positive": 0.90, "neutral": 0.05, "negative": 0.05}
        all_neutral = {"positive": 0.025, "neutral": 0.95, "negative": 0.025}
        units = ([make_unit("amazon", phi=0.0, day=d, scores=decisive) for d in range(30)]
                 + [make_unit("youtube", phi=0.0, day=d, scores=all_neutral)
                    for d in range(30)])

        # The three-bin view still admits youtube -- 30 units is 30 units.
        assert "youtube" in F.source_sentiment_distributions(units)
        # The direction view does not: 30 x 0.05 = 1.5 effective units.
        assert "youtube" not in F.source_direction_distributions(units)
        assert F.f4_cross_platform_agreement(units) is None

    def test_reporting_view_keeps_the_neutral_bin(self):
        """
        Two-bin is the basis f4 is computed on, NOT a claim that neutral is
        uninteresting. A reader still needs to see it, so the three-bin
        distributions remain available and unchanged.
        """
        scores = {"positive": 0.5, "neutral": 0.4, "negative": 0.1}
        units = [make_unit("amazon", phi=0.0, day=d, scores=scores) for d in range(15)]
        dist = F.source_sentiment_distributions(units)["amazon"]
        assert len(dist) == 3
        assert dist[1] == pytest.approx(0.4, abs=1e-9)

    def test_platform_neutral_offset_no_longer_adds_a_divergence_floor(self):
        """
        The artefact, stated directly: two sources with IDENTICAL verdicts but
        different chattiness must score the same as two sources with identical
        everything. Under three-bin they did not.
        """
        base = {"positive": 0.80, "neutral": 0.10, "negative": 0.10}    # 8:1
        chatty = {"positive": 0.40, "neutral": 0.55, "negative": 0.05}  # 8:1, half as
                                                                        # much of it
        matched = ([make_unit("amazon", phi=0.0, day=d, scores=base) for d in range(15)]
                   + [make_unit("youtube", phi=0.0, day=d, scores=base) for d in range(15)])
        offset = ([make_unit("amazon", phi=0.0, day=d, scores=base) for d in range(15)]
                  + [make_unit("youtube", phi=0.0, day=d, scores=chatty) for d in range(30)])

        assert F.f4_cross_platform_agreement(matched) == pytest.approx(1.0, abs=1e-6)
        assert F.f4_cross_platform_agreement(offset) == pytest.approx(1.0, abs=1e-6)


class TestF4BaselineCalibration:
    """
    F4_BASELINE_PAIR_DISTANCE corrects a real, measured confound: even two
    sources that agreed PERFECTLY about a product show a nonzero raw JS
    distance from platform-level selection effects alone (a purchase-gated
    marketplace reads more positive than an open comment section,
    regardless of the product) -- see that constant's own comment for the
    corpus measurement. Uncorrected, every product was charged roughly
    this same amount as if it were product-specific disagreement.
    """

    def test_measured_pair_gets_its_baseline_subtracted(self):
        raw = 0.15
        excess = F._excess_pair_distance("amazon", "youtube", raw)
        assert excess == pytest.approx(raw - 0.0938, abs=1e-6)

    def test_unmeasured_pair_passes_through_unchanged(self):
        """Reddit postdates the corpus this baseline was measured on -- an
        unmeasured pair must get NO correction, not a guessed one."""
        raw = 0.20
        assert F._excess_pair_distance("amazon", "reddit", raw) == raw
        assert F._excess_pair_distance("reddit", "youtube", raw) == raw

    def test_floored_at_zero_not_negative(self):
        """A product where the two sources agree MORE than their own
        baseline is real evidence of agreement -- it must read as 0 excess
        disagreement, not a negative number that could invert the sign
        somewhere downstream."""
        assert F._excess_pair_distance("amazon", "youtube", 0.01) == 0.0

    def test_lookup_is_symmetric_in_source_order(self):
        assert (F._excess_pair_distance("amazon", "youtube", 0.15)
                == F._excess_pair_distance("youtube", "amazon", 0.15))

    def test_a_product_within_the_platform_baseline_now_reads_as_full_agreement(self):
        """
        Integration-level check through the real f4 function: amazon and
        youtube distributions close enough that their RAW distance sits
        inside the measured baseline gap must now score perfect agreement,
        where the uncalibrated version would have read this as partial
        disagreement purely from the platform-typical gap.
        """
        amazon_scores = {"positive": 0.80, "neutral": 0.10, "negative": 0.10}
        youtube_scores = {"positive": 0.76, "neutral": 0.10, "negative": 0.14}
        units = ([make_unit("amazon", phi=0.0, day=d, scores=amazon_scores)
                  for d in range(15)]
                 + [make_unit("youtube", phi=0.0, day=d, scores=youtube_scores)
                    for d in range(15)])

        dists = F.source_direction_distributions(units)
        raw = F.jensen_shannon_distance(dists["amazon"], dists["youtube"])
        assert raw < 0.0938, "fixture must sit inside the measured baseline to test the floor"

        assert F.f4_cross_platform_agreement(units) == pytest.approx(1.0, abs=1e-6)

    def test_calibration_never_lowers_f4_relative_to_the_raw_calculation(self):
        """Excess distance <= raw distance always (the floor is 0, never a
        boost past it) -- calibration can only remove a penalty, never add
        one a genuine disagreement didn't already have."""
        rosy = {"positive": 0.85, "neutral": 0.10, "negative": 0.05}
        grim = {"positive": 0.20, "neutral": 0.25, "negative": 0.55}
        units = ([make_unit("amazon", phi=0.0, day=d, scores=rosy) for d in range(15)]
                 + [make_unit("youtube", phi=0.0, day=d, scores=grim) for d in range(15)])

        dists = F.source_direction_distributions(units)
        raw_d = F.jensen_shannon_distance(dists["amazon"], dists["youtube"])
        raw_f4 = math.exp(-raw_d / D0)
        calibrated_f4 = F.f4_cross_platform_agreement(units)
        assert calibrated_f4 >= raw_f4 - 1e-9


class TestF4Continued:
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


# ============================================================ f5 zero point
class TestSpikeExcess:
    """
    E7, 2026-08-02. `spike_ratio` divided an observed MAXIMUM window count by
    the MEAN expected count. A maximum over overlapping windows exceeds a mean
    by construction, so a Poisson stream scored 7.70 on a statistic where 1.0
    means "nothing unusual", the term saturated for 98.7% of real sources, and
    the resulting flat 0.4 penalty capped f5 at 0.6 and stopped it
    discriminating. `spike_excess` divides by the EXPECTED MAXIMUM instead.

    These pin the property that makes the statistic meaningful: it must sit at
    ~1.0 for random arrival, BELOW it for regular arrival, and clearly above it
    for a campaign. The old one failed the first two.
    """

    @staticmethod
    def _stamps(days):
        return [BASE + timedelta(days=float(d)) for d in sorted(days)]

    def test_random_arrival_sits_near_one(self):
        """THE regression. The old statistic averaged 10.15 here."""
        rng = np.random.default_rng(11)
        vals = [F.spike_excess(self._stamps(rng.uniform(0, 365, 60)))
                for _ in range(25)]
        vals = [v for v in vals if v is not None]
        assert 0.75 < float(np.mean(vals)) < 1.25

    def test_regular_arrival_is_below_one(self):
        """A metronome is LESS peaked than chance, so it must score under 1.0 --
        which is what removes the 0.016 penalty floor the old form left."""
        assert F.spike_excess(self._stamps(np.arange(0, 100, 2.0))) < 1.0

    def test_a_campaign_is_far_above_one(self):
        base = list(np.random.default_rng(3).uniform(0, 365, 60))
        assert F.spike_excess(self._stamps(base + [100.0] * 40)) > 3.0

    def test_none_when_the_span_is_one_window(self):
        """A single window cannot be busier than itself."""
        assert F.spike_excess(self._stamps([0.0, 1.0, 2.0, 3.0])) is None

    def test_is_deterministic(self):
        """A trust score that moved between two runs on identical evidence
        would be indefensible, and the reference is estimated by simulation."""
        days = list(np.random.default_rng(5).uniform(0, 365, 50))
        assert F.spike_excess(self._stamps(days)) == F.spike_excess(self._stamps(days))

    def test_old_statistic_is_retained_but_unused(self):
        """`spike_ratio` stays as the standing witness, and still misbehaves --
        that is the point of keeping it."""
        rng = np.random.default_rng(11)
        s = self._stamps(rng.uniform(0, 365, 60))
        assert F.spike_ratio(s) > 2.0
        assert F.spike_excess(s) < 2.0


class TestF5PenaltyIsOneDefinition:
    """
    Production f5, diagnose_f5 and calibrate_f5 each restated this formula, and
    each warned in its own docstring about drifting from the others. When E7
    changed the spike denominator, two of the three silently began measuring a
    formula that no longer existed. They now delegate.
    """

    def test_diagnostics_agree_with_production(self):
        import src.eval.calibrate_f5 as C
        import src.eval.diagnose_f5 as D

        days = np.sort(np.random.default_rng(2).uniform(0, 400, 40))
        stamps = [BASE + timedelta(days=float(d)) for d in days]
        production = F.f5_penalty(stamps)
        assert D.f5_penalty(stamps) == pytest.approx(production, abs=1e-12)
        assert C._penalty_from_days(days) == pytest.approx(production, abs=1e-12)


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


# ============================================================ f5 basis
class TestF5PerSourceBasis:
    """
    f5 must be computed per source and combined, never on the pooled timestamp
    stream. diagnose_f5 measured pooled burstiness exceeding the mean of its own
    sources in 39/46 products -- an artefact of Amazon and YouTube occupying
    different windows. These pin the fix so pooling cannot come back.
    """

    def test_non_overlapping_windows_do_not_manufacture_burstiness(self):
        """
        THE regression test. Two sources, each perfectly regular internally, but
        separated by a multi-year gap -- exactly the corpus's shape. Pooled, the
        gap reads as a campaign; per-source, there is nothing to penalise.
        """
        amazon = [make_unit("amazon", phi=0.0, day=d * 7) for d in range(30)]
        youtube = [make_unit("youtube", phi=0.0, day=1500 + d * 7) for d in range(30)]

        # What the old pooled basis would have seen.
        pooled_stamps = [u.timestamp for u in amazon + youtube]
        assert F.burstiness(pooled_stamps) > 0.5, "gap should look bursty when pooled"

        # What the fixed basis reports.
        assert F.f5_temporal_consistency(amazon + youtube) > 0.95

    def test_matches_single_source_when_only_one_source(self):
        """No pooling is possible with one source, so the value must not move."""
        units = [make_unit("amazon", phi=0.0, day=d * 2) for d in range(30)]
        assert F.f5_temporal_consistency(units) == pytest.approx(
            1.0 - F._f5_penalty(units), abs=1e-12
        )

    def test_campaign_in_one_source_is_still_penalised(self):
        """The fix must not launder a real campaign into a clean second source."""
        clumped = [make_unit("amazon", phi=0.0, day=10) for _ in range(30)]
        for i, u in enumerate(clumped):
            u.author_hash = f"burst-{i}"
        spread = [make_unit("amazon", phi=0.0, day=d * 12) for d in range(10)]
        clean_youtube = [make_unit("youtube", phi=0.0, day=d * 7) for d in range(15)]

        amazon_only = F.f5_temporal_consistency(clumped + spread)
        with_youtube = F.f5_temporal_consistency(clumped + spread + clean_youtube)
        assert amazon_only < 0.6
        assert with_youtube < 0.8, "a clean second source must not erase a campaign"

    def test_thin_source_is_gated_out(self):
        """
        Below F5_SRC_MIN a per-source burstiness estimate is noise. A 6-comment
        bursty tail must not move f5 for a product with 40 clean Amazon reviews.
        """
        amazon = [make_unit("amazon", phi=0.0, day=d * 3) for d in range(40)]
        thin_bursty = [make_unit("youtube", phi=0.0, day=900) for _ in range(6)]
        for i, u in enumerate(thin_bursty):
            u.author_hash = f"yt-{i}"
        assert F.f5_temporal_consistency(amazon + thin_bursty) == pytest.approx(
            F.f5_temporal_consistency(amazon), abs=1e-12
        )

    def test_combination_is_weighted_by_evidence_mass(self):
        """
        A qualifying but small bursty source must move f5 by less than a plain
        mean would. Plain mean would put it halfway; evidence weighting puts it
        near the large clean source.
        """
        amazon = [make_unit("amazon", phi=0.0, day=d * 3) for d in range(200)]
        yt_bursty = [make_unit("youtube", phi=0.0, day=900 + (d // 9)) for d in range(12)]
        for i, u in enumerate(yt_bursty):
            u.author_hash = f"yt-{i}"

        combined = F.f5_temporal_consistency(amazon + yt_bursty)
        amazon_alone = F.f5_temporal_consistency(amazon)
        yt_alone = F.f5_temporal_consistency(yt_bursty)
        assert yt_alone < amazon_alone
        plain_mean = (amazon_alone + yt_alone) / 2
        assert combined > plain_mean
        assert combined < amazon_alone  # it still counts for something

    def test_more_sources_cannot_mechanically_lower_f5(self):
        """
        The reason the combination is not max(). Adding an equally clean source
        must not push f5 down -- a product should not score worse for being
        better covered.
        """
        amazon = [make_unit("amazon", phi=0.0, day=d * 5) for d in range(30)]
        youtube = [make_unit("youtube", phi=0.0, day=d * 5) for d in range(30)]
        reddit = [make_unit("reddit", phi=0.0, day=d * 5) for d in range(30)]
        one = F.f5_temporal_consistency(amazon)
        three = F.f5_temporal_consistency(amazon + youtube + reddit)
        assert three == pytest.approx(one, abs=1e-9)

    def test_none_when_no_source_qualifies(self):
        """
        8 + 8 units used to yield a pooled number. That number was the artefact,
        so None is the honest replacement, not a regression.
        """
        units = ([make_unit("amazon", phi=0.0, day=d) for d in range(8)]
                 + [make_unit("youtube", phi=0.0, day=900 + d) for d in range(8)])
        assert F.f5_temporal_consistency(units) is None

    def test_units_without_timestamps_are_ignored(self):
        """
        Built on an IRREGULAR stream on purpose. A metronome scores exactly 1.0
        since E7, so dropping units from one leaves the value pinned at the
        ceiling and the test cannot see whether they were ignored or not.
        """
        days = [0, 1, 2, 3, 4, 20, 40, 41, 42, 70, 71, 100, 130, 131, 160, 190,
                191, 192, 220, 250, 251, 280, 310, 311, 340, 370, 371, 400, 430, 431]
        units = [make_unit("amazon", phi=0.0, day=d) for d in days]
        stamped = F.f5_temporal_consistency(units)
        assert stamped < 1.0, "the fixture must not sit at the ceiling"
        for u in units[:3]:
            u.timestamp = None
        assert F.f5_temporal_consistency(units) is not None
        assert F.f5_temporal_consistency(units) != pytest.approx(stamped, abs=1e-12)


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
        """
        use_placeholder=True explicitly. It was the default until 2026-08-02;
        without it these bare fixtures have no phi, no credibility and no
        sentiment, so only f5 and f6 compute and the F_MIN gate refuses before
        any weights are assigned. The fixture is testing the weight arithmetic,
        not the gate.
        """
        units = [make_unit("amazon", day=d) for d in range(40)]
        result = compute_trust_score(units, n_iterations=100, use_placeholder=True)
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
