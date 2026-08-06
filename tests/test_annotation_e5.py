"""
E5's two tools: the evidence packets annotators read, and the agreement
statistic that decides whether their ratings mean anything.

What is pinned here is what would silently invalidate the study: annotators
seeing different units, the packets leaking the system's own output, and an
alpha that does not behave like an agreement coefficient.
"""

import csv
from datetime import datetime, timedelta, timezone

import pytest

from src.eval.build_annotation_packets import (
    build_html,
    sample_across_time,
)
from src.eval.score_annotation import (
    ALPHA_FLOOR,
    analyse,
    krippendorff_alpha_ordinal,
    load_ratings,
)

BASE = datetime(2020, 1, 1, tzinfo=timezone.utc)


class U:
    def __init__(self, day=None, text="a review of the product", source="amazon",
                 rating=4.0, author="a1"):
        self.timestamp = None if day is None else BASE + timedelta(days=day)
        self.text = text
        self.source = source
        self.rating = rating
        self.author_hash = author
        self.verified_purchase = True
        self.helpful_vote = 0


class TestSampling:
    def test_all_annotators_get_identical_units(self):
        """
        THE PROPERTY THE STUDY RESTS ON. If each annotator saw a different
        sample, alpha would count sampling variation as disagreement and a low
        value could not be distinguished from an unclear rubric.
        """
        units = [U(day=d) for d in range(200)]
        assert [id(u) for u in sample_across_time(units, 20)] == \
               [id(u) for u in sample_across_time(units, 20)]

    def test_spans_the_whole_date_range(self):
        """
        Taking the first or top-voted N would hide clustering -- the exact cue
        the rubric asks annotators to judge ("many reviews within a few days").
        """
        units = [U(day=d) for d in range(365)]
        got = sample_across_time(units, 20)
        days = [(u.timestamp - BASE).days for u in got]
        assert min(days) < 30 and max(days) > 330

    def test_returns_everything_when_below_the_cap(self):
        units = [U(day=d) for d in range(5)]
        assert len(sample_across_time(units, 20)) == 5

    def test_undated_units_are_kept_not_dropped(self):
        """
        Flipkart supplies no timestamps. Dropping them would remove a whole
        source from what the annotator rates, misrepresenting the evidence base.
        """
        units = [U(day=d) for d in range(100)] + [U(day=None) for _ in range(10)]
        got = sample_across_time(units, 20)
        assert any(u.timestamp is None for u in got)

    def test_respects_the_cap(self):
        units = [U(day=d) for d in range(500)]
        assert len(sample_across_time(units, 20)) <= 20

    def test_empty_input(self):
        assert sample_across_time([], 20) == []


class TestPacketBlinding:
    def test_packet_contains_no_system_output(self):
        """
        E5 tests whether the score agrees with human judgement. A human who has
        seen the score is no longer independent of it.
        """
        products = [{"product_id": "P1", "title": "A Thing", "n_units": "40",
                     "sources": "amazon:40"}]
        html = build_html(products, {"P1": [U(day=1)]}).lower()
        for leak in ("trust score", "trust_score", "f1=", "f5=", "fabrication_prob",
                     "sentiment_label", "confidence interval"):
            assert leak not in html, leak

    def test_packet_shows_the_rubric_cues(self):
        """Ratings, dates and an author tag are all named cues in RUBRIC.txt."""
        products = [{"product_id": "P1", "title": "A Thing", "n_units": "2",
                     "sources": "amazon:2"}]
        html = build_html(products, {"P1": [U(day=1, rating=5.0)]})
        assert "2020-01-02" in html
        assert "★" in html
        assert "A1" in html

    def test_same_author_gets_one_tag_across_their_units(self):
        products = [{"product_id": "P1", "title": "T", "n_units": "3",
                     "sources": "amazon:3"}]
        units = [U(day=1, author="x"), U(day=2, author="x"), U(day=3, author="y")]
        html = build_html(products, {"P1": units})
        assert html.count("A1") == 2 and html.count("A2") == 1

    def test_text_is_escaped(self):
        products = [{"product_id": "P1", "title": "T", "n_units": "1",
                     "sources": "amazon:1"}]
        html = build_html(products, {"P1": [U(day=1, text="<script>bad()</script>")]})
        assert "<script>" not in html


def spread(mapping):
    return {"a": dict(mapping), "b": dict(mapping), "c": dict(mapping)}


class TestKrippendorff:
    def test_perfect_agreement_is_one(self):
        assert krippendorff_alpha_ordinal(
            spread({f"p{i}": (i % 7) + 1 for i in range(30)})) == pytest.approx(1.0)

    def test_random_ratings_are_near_zero(self):
        import random
        random.seed(0)
        r = {k: {f"p{i}": random.randint(1, 7) for i in range(60)} for k in "abc"}
        assert abs(krippendorff_alpha_ordinal(r)) < 0.25

    def test_systematic_disagreement_is_negative(self):
        r = {"a": {f"p{i}": (i % 7) + 1 for i in range(30)},
             "b": {f"p{i}": 7 - (i % 7) for i in range(30)}}
        assert krippendorff_alpha_ordinal(r) < 0

    def test_ordinal_metric_beats_nominal_on_near_misses(self):
        """
        Off-by-one on a 7-point scale is near-agreement. A nominal metric would
        score it as total disagreement and could send a perfectly usable
        annotation back for a re-rate it did not need.
        """
        near = {"a": {f"p{i}": (i % 7) + 1 for i in range(40)},
                "b": {f"p{i}": min(7, (i % 7) + 1 + (i % 2)) for i in range(40)}}
        assert krippendorff_alpha_ordinal(near) > 0.7

    def test_no_pairable_units(self):
        a = krippendorff_alpha_ordinal({"a": {"p1": 5}})
        assert a != a  # NaN


class TestAnalyse:
    def test_alpha_gates_the_validity_claim(self):
        """
        The rubric fixes the floor in advance. `alpha_passes` is what the report
        must consult before quoting a correlation.
        """
        import random
        random.seed(1)
        r = {k: {f"p{i}": random.randint(1, 7) for i in range(40)} for k in "abc"}
        out = analyse(r, {f"p{i}": 50 + i for i in range(40)})
        assert out["alpha_passes"] is False
        assert out["alpha_floor"] == ALPHA_FLOOR

    def test_reports_correlation_when_agreement_is_good(self):
        r = spread({f"p{i}": (i % 7) + 1 for i in range(40)})
        out = analyse(r, {f"p{i}": 10 * ((i % 7) + 1) for i in range(40)})
        assert out["alpha_passes"] is True
        assert out["spearman_human_vs_score"] > 0.95


class TestLoadRatings:
    def test_skips_blanks_and_out_of_range(self, tmp_path):
        p = tmp_path / "annotation_a.csv"
        with p.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, ["product_id", "trust_rating_1_7"])
            w.writeheader()
            for pid, v in (("p1", "5"), ("p2", ""), ("p3", "9"), ("p4", "x"),
                           ("p5", "1")):
                w.writerow({"product_id": pid, "trust_rating_1_7": v})
        got = load_ratings(tmp_path, sheets=("annotation_a.csv",))
        assert got["a"] == {"p1": 5.0, "p5": 1.0}

    def test_missing_sheet_is_not_an_error(self, tmp_path):
        assert load_ratings(tmp_path, sheets=("annotation_a.csv",)) == {}
