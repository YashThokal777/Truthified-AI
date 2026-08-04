"""
f3's input path: video id -> declared paid promotion -> `video_sponsored`.

The failure modes pinned here are the joins, not the arithmetic. factors.py
tests f3's formula; what can silently go wrong upstream is reading the COMMENT
id as the video id, treating "never asked" as "not sponsored", or letting the
flag reach `promo_prob` and evict units from every other factor.
"""

from datetime import datetime, timedelta, timezone

import pytest

from src.collect.youtube_video_meta import (
    load_video_cache,
    save_video_cache,
    video_id_from_url,
    video_ids_in_corpus,
)
from src.intelligence.sponsorship import apply_sponsorship
from src.preprocess.schema import OpinionUnit
from src.trust import factors as F

BASE = datetime(2024, 1, 1, tzinfo=timezone.utc)


def unit(source="youtube", url=None, day=0, sponsored=None):
    return OpinionUnit(
        text="a comment of reasonable length about the product",
        source=source,
        timestamp=BASE + timedelta(days=day),
        author_hash=f"a{day}",
        rating=None,
        product_id="B0TEST0001",
        source_url=url,
        video_sponsored=sponsored,
    )


class TestVideoIdFromUrl:
    def test_reads_the_v_parameter_not_the_comment_id(self):
        """
        THE JOIN BUG THIS EXISTS TO PREVENT. Comment URLs are
        `...watch?v=<video>&lc=<comment>`. Splitting on '=' or taking the tail
        returns the COMMENT id, which is an equally plausible-looking opaque
        string -- so the join would silently match nothing and every f3 would
        come back None with no error anywhere.
        """
        url = "https://www.youtube.com/watch?v=Zs36PXiD1LY&lc=UgxedHzkLbYvObZ15"
        assert video_id_from_url(url) == "Zs36PXiD1LY"

    def test_plain_watch_url(self):
        assert video_id_from_url("https://www.youtube.com/watch?v=abc123") == "abc123"

    def test_none_and_garbage_are_safe(self):
        assert video_id_from_url(None) is None
        assert video_id_from_url("") is None
        assert video_id_from_url("https://example.com/nope") is None


class TestVideoCacheRoundTrip:
    def test_save_then_load(self, tmp_path):
        p = tmp_path / "v.jsonl"
        recs = {"v1": {"video_id": "v1", "has_paid_product_placement": True,
                       "ppd_present": True, "title": "t"}}
        save_video_cache(recs, p)
        assert load_video_cache(p)["v1"]["has_paid_product_placement"] is True

    def test_missing_file_is_an_empty_cache_not_an_error(self, tmp_path):
        assert load_video_cache(tmp_path / "absent.jsonl") == {}

    def test_corrupt_line_is_skipped(self, tmp_path):
        p = tmp_path / "v.jsonl"
        p.write_text('{"video_id": "ok", "ppd_present": true}\nNOT JSON\n',
                     encoding="utf-8")
        assert list(load_video_cache(p)) == ["ok"]

    def test_ids_in_corpus_maps_videos_to_products(self, tmp_path):
        p = tmp_path / "c.jsonl"
        p.write_text(
            '{"product_id": "P1", "source_url": "https://y/watch?v=v1&lc=c1"}\n'
            '{"product_id": "P2", "source_url": "https://y/watch?v=v1&lc=c2"}\n'
            '{"product_id": "P1", "source_url": "https://y/watch?v=v2&lc=c3"}\n',
            encoding="utf-8")
        got = video_ids_in_corpus(p)
        assert got["v1"] == {"P1", "P2"}
        assert got["v2"] == {"P1"}


CACHE = {
    "vpaid": {"video_id": "vpaid", "ppd_present": True,
              "has_paid_product_placement": True},
    "vclean": {"video_id": "vclean", "ppd_present": True,
               "has_paid_product_placement": False},
    "vunknown": {"video_id": "vunknown", "ppd_present": False,
                 "has_paid_product_placement": None},
}


class TestApplySponsorship:
    def test_sets_true_for_a_declared_video(self):
        u = unit(url="https://y/watch?v=vpaid&lc=x")
        assert apply_sponsorship([u], cache=CACHE) == 1
        assert u.video_sponsored is True

    def test_sets_false_for_a_cached_undeclared_video(self):
        u = unit(url="https://y/watch?v=vclean&lc=x")
        apply_sponsorship([u], cache=CACHE)
        assert u.video_sponsored is False

    def test_never_asked_stays_none(self):
        """
        A video whose paidProductPlacementDetails part did not come back is
        UNKNOWN, not clean. Recording it as False would let a gap in the API
        response read downstream as evidence of no sponsorship.
        """
        u = unit(url="https://y/watch?v=vunknown&lc=x")
        apply_sponsorship([u], cache=CACHE)
        assert u.video_sponsored is None

    def test_uncached_video_stays_none(self):
        u = unit(url="https://y/watch?v=vmissing&lc=x")
        apply_sponsorship([u], cache=CACHE)
        assert u.video_sponsored is None

    def test_non_youtube_units_are_untouched(self):
        u = unit(source="amazon", url="https://y/watch?v=vpaid&lc=x")
        assert apply_sponsorship([u], cache=CACHE) == 0
        assert u.video_sponsored is None

    def test_existing_values_are_never_overwritten(self):
        u = unit(url="https://y/watch?v=vpaid&lc=x", sponsored=False)
        assert apply_sponsorship([u], cache=CACHE) == 0
        assert u.video_sponsored is False

    def test_empty_cache_is_safe(self):
        u = unit(url="https://y/watch?v=vpaid&lc=x")
        assert apply_sponsorship([u], cache={}) == 0

    def test_it_does_not_touch_promo_prob(self):
        """
        THE SIDE EFFECT THIS MODULE EXISTS TO AVOID. credible_subset drops units
        with promo_prob > TAU_PROMO, so routing video sponsorship through that
        field would evict the unit from f2/f4/f5/f6 -- a much larger change than
        building f3, and one that would also defeat f3 by removing exactly the
        units it measures.
        """
        u = unit(url="https://y/watch?v=vpaid&lc=x")
        apply_sponsorship([u], cache=CACHE)
        assert u.promo_prob is None
        assert F.credible_subset([u]) == [u]


class TestEndToEnd:
    def test_url_join_produces_a_real_f3(self):
        """Nine comments on a clean video, three on a sponsored one -> 0.75."""
        units = [unit(url="https://y/watch?v=vclean&lc=c%d" % d, day=d)
                 for d in range(9)]
        units += [unit(url="https://y/watch?v=vpaid&lc=p%d" % d, day=9 + d)
                  for d in range(3)]
        assert apply_sponsorship(units, cache=CACHE) == 12
        assert F.f3_sponsorship_independence(units) == pytest.approx(0.75, abs=1e-6)

    def test_the_gate_applies_to_the_joined_units(self):
        """
        F3_SRC_MIN is enforced on units that resolved to a declaration. Four
        comments on a sponsored video would otherwise score f3 = 0.000 -- the
        factor's most extreme value off four units of evidence.
        """
        units = [unit(url="https://y/watch?v=vpaid&lc=c%d" % d, day=d)
                 for d in range(4)]
        assert apply_sponsorship(units, cache=CACHE) == 4
        assert F.f3_sponsorship_independence(units) is None

    def test_without_the_step_f3_is_none(self):
        """
        f3 is unavailable until apply_sponsorship runs. That is the point of it
        being a separate pipeline step: "did a real sponsorship signal reach
        f3?" stays answerable by looking, rather than defaulting silently.
        """
        units = [unit(url="https://y/watch?v=vpaid&lc=c1")]
        assert F.f3_sponsorship_independence(units) is None
