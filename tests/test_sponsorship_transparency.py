"""
The sponsorship panel's contract (src/api/services._sponsorship_transparency).

What is pinned here is what would let the panel claim more than the evidence
supports: a rate reported below the gate f3 itself respects, an unresolved
flag counted as "not sponsored", or a video counted once per comment.

Nothing here touches the network or the real video cache -- load_video_cache
is patched per test, so these assert on the derivation alone.
"""

from datetime import datetime, timezone
from unittest.mock import patch

from src.api.services import _sponsorship_transparency
from src.preprocess.schema import OpinionUnit
from src.trust.constants import F3_SRC_MIN

BASE = datetime(2026, 1, 1, tzinfo=timezone.utc)

PAID = {"kind": "paid", "quote": "this video is sponsored by Acme", "start": 42}


def comment(video_id, i=0, sponsored=None):
    return OpinionUnit(
        text=f"a viewer comment {i}", source="youtube", timestamp=BASE,
        author_hash=f"c{video_id}{i}".ljust(64, "0"), rating=None,
        product_id="TEST",
        source_url=f"https://www.youtube.com/watch?v={video_id}&lc=comment{i}",
        video_sponsored=sponsored,
    )


def transcript(video_id, disclosure=None, sponsored=None):
    return OpinionUnit(
        text="the creator's spoken review", source="youtube_transcript",
        timestamp=BASE, author_hash=f"t{video_id}".ljust(64, "0"), rating=None,
        product_id="TEST",
        source_url=f"https://www.youtube.com/watch?v={video_id}",
        video_sponsored=sponsored, sponsorship_disclosure=disclosure,
    )


def run(units, cache=None):
    with patch("src.collect.youtube_video_meta.load_video_cache",
               return_value=cache or {}):
        return _sponsorship_transparency(units)


def resolved_comments(video_id, n, sponsored):
    """Flag-carrying comments, the units f3's own gate counts."""
    return [comment(video_id, i, sponsored=sponsored) for i in range(n)]


class TestGate:
    def test_no_youtube_units_at_all(self):
        out = run([])
        assert out["status"] == "no_youtube"
        assert out["videos_total"] == 0
        assert out["matrix"] is None

    def test_rates_are_withheld_below_the_factors_own_gate(self):
        """
        f3 abstains below F3_SRC_MIN because a share's resolution is 1/n.
        A panel reporting one anyway would make exactly the claim the
        factor declined to make.
        """
        out = run(resolved_comments("vid1", F3_SRC_MIN - 1, sponsored=True))
        assert out["status"] == "below_gate"
        assert out["matrix"] is None
        assert out["comments_under_sponsored"] is None

    def test_rates_appear_once_the_gate_is_cleared(self):
        out = run(resolved_comments("vid1", F3_SRC_MIN, sponsored=True))
        assert out["status"] == "ok"
        assert out["matrix"] is not None
        assert out["comments_under_sponsored"] == F3_SRC_MIN

    def test_individual_items_survive_below_the_gate(self):
        """A quote with a timestamp is a checkable fact about ONE video, not
        a rate -- it does not depend on the sample being big enough."""
        out = run([comment("vid1", 0, sponsored=True), transcript("vid1", PAID)])
        assert out["status"] == "below_gate"
        assert len(out["items"]) == 1
        assert out["items"][0]["spoken"] == PAID


class TestVideoCounting:
    def test_many_comments_on_one_video_are_one_video(self):
        out = run(resolved_comments("vid1", F3_SRC_MIN, sponsored=True))
        assert out["videos_total"] == 1
        assert out["videos_declared"] == 1
        assert out["comments_total"] == F3_SRC_MIN

    def test_a_comment_url_joins_on_the_video_not_the_comment(self):
        """Comment URLs carry `&lc=<comment>`; reading the tail instead of
        the `v` parameter would key every comment as its own video."""
        units = [comment("vid1", i, sponsored=True) for i in range(3)]
        assert run(units)["videos_total"] == 1

    def test_separate_videos_stay_separate(self):
        units = (resolved_comments("vid1", 5, sponsored=True)
                 + resolved_comments("vid2", 5, sponsored=False))
        out = run(units)
        assert out["videos_total"] == 2
        assert out["videos_declared"] == 1
        assert out["comments_under_sponsored"] == 5


class TestMatrix:
    def test_cells_sum_to_the_video_total(self):
        # vid1 + vid2 supply the 10 RESOLVED units the gate counts; vid3's
        # carry no flag and deliberately do not count toward it.
        units = (resolved_comments("vid1", 5, sponsored=True)
                 + resolved_comments("vid2", 5, sponsored=False)
                 + resolved_comments("vid3", 4, sponsored=None)
                 + [transcript("vid4", PAID)])
        out = run(units)
        assert sum(out["matrix"].values()) == out["videos_total"]

    def test_ticked_but_never_said_is_declared_only(self):
        out = run(resolved_comments("vid1", F3_SRC_MIN, sponsored=True))
        assert out["matrix"]["declared_only"] == 1
        assert out["matrix"]["both"] == 0

    def test_said_but_never_ticked_is_spoken_only(self):
        """The case YouTube's own flag misses -- the reason both signals are
        kept apart rather than collapsed into f3's single share."""
        units = (resolved_comments("vid1", F3_SRC_MIN, sponsored=False)
                 + [transcript("vid1", PAID, sponsored=False)])
        out = run(units)
        assert out["matrix"]["spoken_only"] == 1
        assert out["videos_spoken"] == 1
        assert out["videos_declared"] == 0

    def test_ticked_and_said_is_both(self):
        units = (resolved_comments("vid1", F3_SRC_MIN, sponsored=True)
                 + [transcript("vid1", PAID, sponsored=True)])
        out = run(units)
        assert out["matrix"]["both"] == 1
        assert out["matrix"]["declared_only"] == 0

    def test_an_unresolved_flag_is_unknown_not_neither(self):
        """
        Absence of evidence is not evidence of absence -- the same rule
        credible_subset keeps. A video whose flag never resolved is not a
        video known to be unsponsored.
        """
        units = (resolved_comments("vid1", F3_SRC_MIN, sponsored=False)
                 + [comment("vid2", 0, sponsored=None)])
        out = run(units)
        assert out["matrix"]["unknown"] == 1
        assert out["matrix"]["neither"] == 1


class TestItems:
    def test_a_video_with_no_signal_is_not_listed(self):
        out = run(resolved_comments("vid1", F3_SRC_MIN, sponsored=False))
        assert out["items"] == []

    def test_the_quote_deep_links_to_its_timestamp(self):
        out = run([transcript("vid1", PAID)])
        assert out["items"][0]["quote_url"] == (
            "https://www.youtube.com/watch?v=vid1&t=42s")

    def test_a_disclosure_without_a_timestamp_has_no_deep_link(self):
        out = run([transcript("vid1", {"kind": "paid", "quote": "sponsored"})])
        assert out["items"][0]["quote_url"] is None

    def test_the_undisclosed_case_is_listed_first(self):
        """Ticked-but-never-said is what a reader most needs to see: a
        disclosure the platform holds and the viewer never hears."""
        units = (resolved_comments("vid1", 3, sponsored=True)
                 + [transcript("vid1", PAID, sponsored=True)]
                 + resolved_comments("vid2", 3, sponsored=True))
        out = run(units)
        assert [i["kind"] for i in out["items"]] == ["declared_only", "both"]

    def test_titles_and_channels_come_from_the_meta_cache(self):
        cache = {"vid1": {"video_id": "vid1", "title": "A review",
                          "channel_title": "Some Channel"}}
        out = run([comment("vid1", 0, sponsored=True)], cache=cache)
        assert out["items"][0]["title"] == "A review"
        assert out["items"][0]["channel"] == "Some Channel"

    def test_the_meta_cache_fills_a_flag_the_units_never_carried(self):
        """The same file f3's flag came from originally -- a gap-filler, not
        a second source of truth."""
        cache = {"vid1": {"video_id": "vid1", "has_paid_product_placement": True}}
        out = run([comment("vid1", 0, sponsored=None)], cache=cache)
        assert out["videos_declared"] == 1
        assert out["items"][0]["declared"] is True

    def test_a_missing_meta_record_leaves_the_title_null_not_invented(self):
        out = run([comment("vid1", 0, sponsored=True)])
        assert out["items"][0]["title"] is None
        assert out["items"][0]["channel"] is None
