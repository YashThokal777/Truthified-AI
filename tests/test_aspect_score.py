"""
_aspect_breakdown's `score` field (src/api/services.py) -- the flash.co-style
per-aspect bar added 2026-09-23. See that function's own docstring for why
this is "% of credible mentions positive", not a product-quality rating.
"""

from datetime import datetime, timedelta, timezone

from src.api.services import _aspect_breakdown
from src.preprocess.schema import OpinionUnit
from src.trust import factors as F


def _unit(i: int, polarity: str, source: str = "amazon") -> OpinionUnit:
    base = datetime(2026, 1, 1, tzinfo=timezone.utc)
    return OpinionUnit(
        text=f"unit {i} about the battery, {polarity}",
        source=source, timestamp=base + timedelta(days=i),
        author_hash=f"author{i:04d}".ljust(64, "0"),
        rating=4.0, product_id="TEST",
        source_url=f"https://example.test/{i}",
        fabrication_prob=0.0,
        aspect_polarities={"battery": polarity},
    )


class TestAspectScore:
    def test_score_is_percent_positive_of_the_pooled_distribution(self):
        # 8 positive, 2 negative, 10 total (N_SRC) -- clears the min_units
        # gate for aggregate mode.
        units = [_unit(i, "positive") for i in range(8)] + \
                [_unit(i, "negative") for i in range(8, 10)]

        out = _aspect_breakdown(units, F, title="some earbuds")
        battery = next(a for a in out if a["aspect"] == "battery")
        assert battery["score"] == 80
        assert battery["n_units"] == 10

    def test_score_is_none_below_the_reporting_threshold(self):
        """Too few mentions to report at all -- the aspect itself is
        omitted from the breakdown, same as before this field existed."""
        units = [_unit(i, "positive") for i in range(3)]

        out = _aspect_breakdown(units, F, title="some earbuds")
        assert not any(a["aspect"] == "battery" for a in out)

    def test_score_present_in_cross_platform_mode_too(self):
        """Two sources each clearing N_SRC -- cross_platform mode -- must
        still carry the SAME pooled score, not omit it."""
        units = ([_unit(i, "positive", source="amazon") for i in range(9)]
                 + [_unit(i, "negative", source="amazon") for i in range(9, 10)]
                 + [_unit(i, "positive", source="reddit") for i in range(10, 19)]
                 + [_unit(i, "negative", source="reddit") for i in range(19, 20)])

        out = _aspect_breakdown(units, F, title="some earbuds")
        battery = next(a for a in out if a["aspect"] == "battery")
        assert battery["mode"] == "cross_platform"
        assert battery["score"] == 90
