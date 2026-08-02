"""
Flipkart source: the loader, and the two scoring defects it exposed.

The scoring tests here are not about Flipkart specifically. They pin the
behaviour of a source with NO TIMESTAMPS, which Flipkart is the first example of
and which broke two things that had never been exercised before.
"""

from datetime import datetime, timezone

import pytest

from src.collect.flipkart_loader import (
    MIN_WORDS,
    _clean,
    _parse_rating,
    _synthetic_author,
    resolve_product_id,
    unit_from_cache,
)
from src.preprocess.schema import VALID_SOURCES, OpinionUnit
from src.trust.constants import F_MIN, LAMBDA, SOURCE_RUBRIC
from src.trust.score import compute_trust_score, placeholder_fabrication_probability

BASE = datetime(2024, 1, 1, tzinfo=timezone.utc)


def _unit(text="the build quality is good and it lasted a year", source="flipkart",
          timestamp=None, author="a", rating=4.0, product_id="IN-X"):
    return OpinionUnit(text=text, source=source, timestamp=timestamp,
                       author_hash=author, rating=rating, product_id=product_id)


class TestSourceRegistration:
    def test_flipkart_is_a_valid_source(self):
        assert "flipkart" in VALID_SOURCES

    def test_flipkart_is_not_relabelled_amazon(self):
        """The corpus is amazon.COM; calling Indian Flipkart data 'amazon' would
        misreport both platform and market, and would make f4 uncomputable by
        collapsing two platforms into one label."""
        assert "flipkart" in LAMBDA
        assert LAMBDA["flipkart"] == LAMBDA["amazon"]  # same marketplace structure

    def test_rubric_grades_the_platform_not_our_export(self):
        """Our snapshot lacks author/timestamp. That is a dataset limitation and
        must not be smuggled in as a lower source weight."""
        assert SOURCE_RUBRIC["flipkart"] == SOURCE_RUBRIC["amazon"]


class TestProductResolution:
    def test_maps_listing_substring_to_product_id(self):
        assert resolve_product_id(
            "boAt Rockerz 510 Super Extra Bass Bluetooth Headset (Molten Orange)"
        ) == "IN-BOAT-RKZ510"

    def test_listing_variants_collapse_onto_one_product(self):
        """Colour and bundle variants are one product, exactly as parent_asin
        collapses Amazon variants."""
        a = resolve_product_id("OnePlus Bullets Wireless Z2 Bluetooth Headset (Acoustic Red)")
        b = resolve_product_id("OnePlus Bullets Wireless Z2 with Fast Charge, 30 Hrs Battery")
        assert a == b == "IN-ONEPLUS-BULLETSZ2"

    def test_unmapped_listing_returns_none(self):
        assert resolve_product_id("Some Unrelated Cricket Bat") is None


class TestFieldHandling:
    def test_clean_strips_encoding_damage(self):
        """The scrape left runs of '?' where emoji/Devanagari failed to encode."""
        assert _clean("great sound?????? loved it") == "great sound loved it"

    @pytest.mark.parametrize("raw,expected", [
        (5.0, 5.0), ("4", 4.0), (0.0, None), (9.0, None), (None, None), ("", None),
    ])
    def test_rating_parsing_rejects_out_of_scale(self, raw, expected):
        assert _parse_rating(raw) == expected

    def test_clean_keeps_a_real_question_mark(self):
        """REGRESSION. Stripping every '?' also flattened genuine interrogatives,
        and a question is a different speech act from an assertion -- which is
        what the sentiment model is reading."""
        assert _clean("Is this good for gaming? Battery lasts") == \
            "Is this good for gaming? Battery lasts"

    def test_clean_strips_a_standalone_question_mark(self):
        """A '?' with a space in front of it replaced a character, it is not
        punctuation on the preceding word."""
        assert _clean("nice product ?") == "nice product"

    def test_identical_texts_get_different_authors(self):
        """Flipkart gives no author. Collapsing two identical reviews onto one
        synthetic author would invent an author who wrote the same thing twice --
        the exact pattern the fabrication detector hunts for."""
        a = _synthetic_author("IN-X", "same text", 1, "train")
        b = _synthetic_author("IN-X", "same text", 2, "train")
        assert a != b

    def test_authors_do_not_collide_across_splits(self):
        """REGRESSION. `index` restarts at 0 per split, so identical text at the
        same offset in train and test hashed to one author. db.load.row_id keys
        timestamp-less rows on (product_id, author_hash), so that collision also
        made the second review a duplicate primary key and dropped it."""
        a = _synthetic_author("IN-X", "same text", 7, "train")
        b = _synthetic_author("IN-X", "same text", 7, "test")
        assert a != b

    def test_cache_roundtrip_keeps_timestamp_none(self):
        u = unit_from_cache({"product_id": "IN-X", "source": "flipkart",
                             "text": "good product overall", "rating": 4.0,
                             "timestamp": None, "author_hash": "h"})
        assert u.timestamp is None
        assert u.source == "flipkart"

    def test_min_words_floor_is_above_rating_noise(self):
        """'nice', 'good product' are rating noise, not analysable opinions."""
        assert MIN_WORDS >= 4


class TestPlaceholderWithoutTimestamp:
    """
    REGRESSION. placeholder_fabrication_probability built its seed with
    `unit.timestamp.isoformat()`, which raised AttributeError on a None
    timestamp. apply_placeholder_fabrication swallowed it via an `except
    AttributeError` written for frozen dataclasses, so phi silently stayed None
    for every Flipkart unit and f1 reported "not available".
    """

    def test_does_not_raise_on_none_timestamp(self):
        phi = placeholder_fabrication_probability(_unit(timestamp=None))
        assert 0.0 <= phi <= 1.0

    def test_f1_is_available_for_a_timestampless_source(self):
        """
        use_placeholder=True explicitly: this pins that a None timestamp does not
        break the PLACEHOLDER, which is what the regression was about. Since
        2026-08-02 the placeholder is opt-in, so f1 is legitimately None by
        default -- see compute_trust_score for why the real detector is not
        wired in either.
        """
        units = [_unit(text=f"a genuinely useful review number {i} about the build",
                       author=f"h{i}") for i in range(40)]
        result = compute_trust_score(units, use_placeholder=True)
        assert result["factors"]["f1"] is not None, "f1 must survive a None timestamp"

    def test_timestamp_still_seeds_phi_when_present(self):
        """The sentinel must only apply when the timestamp is genuinely absent."""
        with_stamp = placeholder_fabrication_probability(_unit(timestamp=BASE))
        without = placeholder_fabrication_probability(_unit(timestamp=None))
        assert with_stamp != without


class TestPersistenceWithoutTimestamp:
    """
    REGRESSION. Two layers below the dataclass also assumed a timestamp always
    exists: db.load.row_id called .isoformat() on it, and the opinion_units
    column was NOT NULL while OpinionUnit.timestamp has always been Optional --
    so the database was stricter than the schema and rejected rows the schema
    accepts. These are unit tests on the id function and the column metadata; no
    live database is required.
    """

    def test_row_id_handles_none_timestamp(self):
        from src.db.load import row_id
        assert row_id(_unit(timestamp=None))  # must not raise

    def test_row_id_distinguishes_units_by_author(self):
        from src.db.load import row_id
        assert row_id(_unit(timestamp=None, author="a")) != \
               row_id(_unit(timestamp=None, author="b"))

    def test_row_id_is_stable(self):
        from src.db.load import row_id
        assert row_id(_unit(timestamp=None)) == row_id(_unit(timestamp=None))

    def test_timestamp_column_is_nullable(self):
        """A placeholder date would satisfy NOT NULL by fabricating exactly the
        arrival pattern f5 exists to measure."""
        from src.db.models import OpinionUnitRecord
        assert OpinionUnitRecord.__table__.c.timestamp.nullable is True


class TestMinimumFactorGate:
    """
    REGRESSION. Unavailable factors are dropped and the rest renormalised, so
    with only f6 left it took w=1.0 and the score became a restatement of the
    review count: the Hindware chimney (402 Flipkart units, no timestamps, one
    platform) scored exactly 100.0 with a zero-width CI.
    """

    def _flipkart_only(self, n=402):
        return [_unit(text=f"review {i} the suction is strong and installation was fine",
                      author=f"h{i}") for i in range(n)]

    def test_single_platform_no_timestamps_is_refused(self):
        result = compute_trust_score(self._flipkart_only())
        assert result["refused"] is True
        assert result["trust_score"] is None

    def test_refusal_names_the_missing_factors(self):
        """The actionable part is WHICH evidence is missing, not that it failed."""
        result = compute_trust_score(self._flipkart_only())
        assert "factors are computable" in result["refusal_reason"]
        assert result["factors_unavailable"], "must record what was missing"

    def test_no_perfect_score_from_volume_alone(self):
        """The specific bug: many reviews and nothing else must never read 100."""
        result = compute_trust_score(self._flipkart_only())
        assert result["trust_score"] != 100.0

    def test_gate_does_not_fire_on_a_normal_two_source_product(self):
        """F_MIN was chosen so the existing corpus is untouched."""
        units = (
            [_unit(source="flipkart", timestamp=None, author=f"f{i}",
                   text=f"flipkart review {i} about the sound and the fit") for i in range(30)]
            + [_unit(source="youtube", timestamp=BASE.replace(day=1 + i % 27), rating=None,
                     author=f"y{i}", text=f"youtube comment {i} on how it actually sounds")
               for i in range(30)]
        )
        result = compute_trust_score(units, use_placeholder=True)
        assert result["refused"] is False
        assert len(result["factors_available"]) >= F_MIN
