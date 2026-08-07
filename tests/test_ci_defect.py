"""
The confidence interval defects found 2026-08-05, pinned so they cannot return.

Three separate faults produced one symptom -- intervals ~18x narrower than the
measurement supports, and 13 of exactly zero width:

  1. The SHARED reader dropped `like_count`, so every YouTube author scored the
     credibility prior and f2 was constant under resampling.
  2. Level 2 (the shared calibration offset) perturbed only phi and sigma, both
     of which became None everywhere once f1 was disabled and f3 moved to a
     declared flag -- so the level the module calls "the one that matters" was
     multiplying an empty set.
  3. f4 was pinned at its point estimate, so the headline factor contributed no
     uncertainty at all.
"""

from datetime import datetime, timedelta, timezone

import pytest

from src.collect.amazon_loader import opinion_unit_from_cache_dict
from src.intelligence import credibility
from src.trust.bootstrap import bootstrap_confidence_interval, shift_sentiment
from src.trust.constants import SIGMA_CAL, SIGMA_SENT

BASE = datetime(2024, 1, 1, tzinfo=timezone.utc)


class TestSharedLoaderKeepsLikeCount:
    """
    FAULT 1. youtube_loader writes like_count and its own reader maps it, but
    score_corpus and every eval tool go through the SHARED reader, which dropped
    it. credibility._youtube_signals then saw no signal for any YouTube unit.
    """

    row = {
        "text": "the bass on these is genuinely good for the money",
        "source": "youtube", "timestamp": "2024-03-01T00:00:00+00:00",
        "author_hash": "abc", "rating": None, "product_id": "P1",
        "source_url": "https://www.youtube.com/watch?v=v1&lc=c1",
        "like_count": 910,
    }

    def test_like_count_survives_the_shared_reader(self):
        assert opinion_unit_from_cache_dict(self.row).like_count == 910

    def test_credibility_now_varies_with_likes(self):
        """
        The consequence: without like_count every YouTube author scored exactly
        the prior, so f2 was a constant and could not move the bootstrap.
        """
        hi = opinion_unit_from_cache_dict({**self.row, "like_count": 910})
        lo = opinion_unit_from_cache_dict({**self.row, "like_count": 0,
                                           "author_hash": "def"})
        credibility.apply_credibility([hi, lo])
        assert hi.author_credibility != lo.author_credibility
        assert hi.author_credibility > lo.author_credibility

    def test_absent_like_count_is_still_legal(self):
        row = {k: v for k, v in self.row.items() if k != "like_count"}
        assert opinion_unit_from_cache_dict(row).like_count is None


class TestShiftSentiment:
    """FAULT 2. Sentiment is the only per-unit model output left to perturb."""

    scores = {"positive": 0.7, "neutral": 0.2, "negative": 0.1}

    def test_zero_delta_is_identity(self):
        got = shift_sentiment(self.scores, 0.0)
        for k, v in self.scores.items():
            assert got[k] == pytest.approx(v, abs=1e-9)

    def test_neutral_mass_is_untouched(self):
        """
        f4 marginalises neutral away, so moving it would inject noise into a
        quantity no factor reads.
        """
        for d in (-1.0, -0.3, 0.3, 1.0):
            assert shift_sentiment(self.scores, d)["neutral"] == pytest.approx(0.2)

    def test_total_mass_is_preserved(self):
        for d in (-1.0, 0.5, 2.0):
            assert sum(shift_sentiment(self.scores, d).values()) == pytest.approx(1.0)

    def test_positive_delta_tilts_positive(self):
        assert shift_sentiment(self.scores, 1.0)["positive"] > 0.7
        assert shift_sentiment(self.scores, -1.0)["positive"] < 0.7

    def test_an_all_neutral_unit_has_nothing_to_tilt(self):
        s = {"positive": 0.0, "neutral": 1.0, "negative": 0.0}
        assert shift_sentiment(s, 2.0) == s

    def test_sentiment_sigma_is_not_the_fabrication_sigma(self):
        """
        SIGMA_CAL was fitted on out-of-fold OTT residuals -- the FABRICATION
        model's uncertainty. Reusing it for sentiment produced corpus CI widths
        of 8-17 points from the calibration term alone, on a corpus whose whole
        spread is 7.7. The sentiment model has its own measured calibration
        (E3a, ECE 0.0117) and is far better calibrated.
        """
        assert SIGMA_SENT < SIGMA_CAL
        assert SIGMA_SENT == pytest.approx(0.13)


class Unit:
    def __init__(self, i, source="amazon", pos=0.8):
        self.text = f"review number {i} about the product"
        self.source = source
        self.timestamp = BASE + timedelta(days=i)
        self.author_hash = f"a{i}"
        self.rating = 4.0
        self.product_id = "P1"
        self.fabrication_prob = None
        self.promo_prob = None
        self.video_sponsored = None
        self.author_credibility = 0.5
        self.sentiment_scores = {"positive": pos, "neutral": 0.1,
                                 "negative": round(0.9 - pos, 3)}


class TestLevelTwoIsNoLongerInert:
    """
    FAULT 2's symptom: with phi and sigma absent, the calibration level did
    nothing and the interval collapsed to unit resampling only.
    """

    @staticmethod
    def _width(sigma_sent):
        units = [Unit(i) for i in range(40)]
        # A score that depends ONLY on sentiment, so any width must come from
        # the calibration offset rather than from resampling other factors.
        def score(sample):
            return 100.0 * sum(u.sentiment_scores["positive"] for u in sample) / len(sample)
        ci = bootstrap_confidence_interval(units, score, n_iterations=300,
                                           sigma_cal=0.0, sigma_sent=sigma_sent)
        return ci[1] - ci[0]

    def test_sentiment_calibration_widens_the_interval(self):
        assert self._width(0.0) == pytest.approx(0.0, abs=1e-9)
        assert self._width(0.13) > 0.5

    def test_wider_sigma_gives_a_wider_interval(self):
        assert self._width(0.40) > self._width(0.13)


class TestF4IsNoLongerPinned:
    """
    FAULT 3. f4 is the headline factor and contributed zero uncertainty, because
    score_sample overwrote it with the point estimate. f5 stays pinned for a
    reason that does NOT apply to f4: resampling with replacement duplicates
    timestamps, and duplicates are zero-length gaps, so the bootstrap would
    manufacture burstiness that is an artefact of the scheme.
    """

    def test_score_sample_no_longer_overwrites_f4(self):
        import inspect
        import src.trust.score as S

        src = inspect.getsource(S.compute_trust_score)
        assert 'vals["f5"] = factor_values["f5"]' in src
        assert 'vals["f4"] = factor_values["f4"]' not in src

    def test_f5_is_still_pinned_and_the_reason_is_recorded(self):
        import inspect
        import src.trust.score as S

        src = inspect.getsource(S.compute_trust_score)
        assert "zero-length gaps" in src
