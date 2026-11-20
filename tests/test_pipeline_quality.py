"""
Live-pipeline fixes found by running a real assessment on 2026-09-28 (boAt
Stone 350 Plus): Reddit threads that weren't about the product, a candidate
title that had lost its brand, and clarify chips carrying a store page's
<title> junk.
"""

from unittest.mock import patch

from fastapi.testclient import TestClient

from src.api.main import build_app
from src.api.services import _clean_candidate_title
from src.collect.reddit_opencli import collect_for_product, thread_matcher


class TestThreadMatcher:
    def test_a_bare_model_number_needs_the_name_too(self):
        about = thread_matcher("boAt Stone 350 Plus, 12W Signature Sound", "boAt")
        assert not about({"title": "First Haul to Germany (Yeezy 350, slides)"})
        assert not about({"title": "Bloons TD 6 - Update Notes!"})
        assert about({"title": "Stone 350 vs JBL Go 3"})
        assert about({"title": "x", "selftext": "my boat stone 350 died after a month"})

    def test_a_model_code_is_enough_on_its_own(self):
        assert thread_matcher("Sony WH-1000XM5 Wireless Headphones", "Sony")({"title": "WH-1000XM5 vs QC45"})
        assert thread_matcher("Samsung Galaxy S24 Ultra 5G", "Samsung")({"title": "S24 Ultra camera"})
        assert not thread_matcher("Samsung Galaxy S24 Ultra 5G", "Samsung")({"title": "Galaxy Watch"})

    def test_off_topic_threads_are_never_read(self):
        posts = [{"id": "a", "title": "Gamepass sorted by score", "created_utc": 1.7e9},
                 {"id": "b", "title": "boAt Stone 350 after a year", "created_utc": 1.7e9}]
        read = []

        def read_post(pid):
            read.append(pid)
            return []

        with patch("src.collect.reddit_opencli.search_posts", return_value=posts), \
             patch("src.collect.reddit_opencli.read_post", read_post):
            collect_for_product("P", "q", about=thread_matcher("boAt Stone 350 Plus", "boAt"))
        assert read == ["b"]


class TestCandidateTitles:
    def test_store_page_title_junk_is_removed(self):
        assert _clean_candidate_title("Buy boAt Stone 350 Bluetooth Speaker Online at Best Price in India") \
            == "boAt Stone 350 Bluetooth Speaker"
        assert _clean_candidate_title("boAt Stone 352/358 Bluetooth Speaker with 10W", max_words=6) \
            == "boAt Stone 352/358 Bluetooth Speaker"

    def test_the_typed_brand_is_put_back_on_a_brandless_listing(self):
        hits = [("Stone 350 Plus, 12W Signature Sound, Portable Bluetooth Speaker", "B0H367SSG2")]
        with patch("src.resolve.fast_search.search_candidates", return_value=hits):
            body = TestClient(build_app(frontend_dist=None)).get(
                "/api/resolve", params={"q": "boat stone 350 plus"}).json()
        assert body["candidates"][0]["title"].startswith("boAt Stone 350 Plus")


class TestMessyTitles:
    """A title built from a doubled query and a store page's <title>:
    "Boat speaker Buy boAt Stone 350 Bluetooth Speaker" (2026-09-28)."""

    TITLE = "Boat speaker Buy boAt Stone 350 Bluetooth Speaker"

    def test_query_drops_store_and_category_words(self):
        from src.collect.reddit_loader import build_query

        assert build_query(self.TITLE, "Boat") == "Boat Stone 350 review"

    def test_model_number_is_found_past_the_first_words(self):
        about = thread_matcher(self.TITLE, "Boat")
        assert not about({"title": "Football man turns taylor fan", "selftext": "I will buy a boat someday"})
        assert about({"title": "Stone 350 after one year"})

    def test_scattered_words_in_a_long_post_do_not_count(self):
        """Seen live: a boot-buying guide and Bloons TD 6 patch notes, whose
        bodies contain "boat" and "350" far apart."""
        about = thread_matcher(self.TITLE, "Boat")
        filler = "word " * 40
        assert not about({"title": "The 2018 Beginners Boot Buying Guide",
                          "selftext": f"boat shoes {filler} around $350 {filler} stone grey"})
        assert not about({"title": "Bloons TD 6 v38.0 Update Notes",
                          "selftext": f"monkey buccaneer boat {filler} costs 350"})
        assert about({"title": "help", "selftext": "my boat stone 350 stopped charging"})


class TestYoutubeVideos:
    def test_query_drops_store_and_category_words(self):
        from src.collect.youtube_loader import build_search_query

        assert build_search_query("Boat speaker Buy boAt Stone 350 Bluetooth Speaker", "Boat") \
            .startswith("Boat Stone 350")

    def test_live_path_only_keeps_videos_that_name_the_product(self):
        from src.collect.youtube_loader import collect_for_product

        videos = [{"video_id": "a", "title": "boAt Stone 1800 Plus unboxing"},
                  {"video_id": "b", "title": "boAt Stone 350 honest review"}]
        fetched = []
        with patch("src.collect.youtube_loader.search_videos", return_value=videos), \
             patch("src.collect.youtube_loader.fetch_comments",
                   side_effect=lambda client, vid, n: fetched.append(vid) or []), \
             patch("src.collect.youtube_loader.time.sleep"):
            collect_for_product(None, "P", "q", product_title="boAt Stone 350", brand="boAt",
                                about=thread_matcher("boAt Stone 350", "boAt"))
        assert fetched == ["b"]


def test_spec_list_after_comma_does_not_veto_the_exact_listing():
    """Live 2026-09-30: "IPX7" in the spec tail was read as the model number
    and capped the exact boAt Rockerz 255 Pro+ listing at 0.4."""
    from src.api.services import _candidate_relevance, _clean_candidate_title

    title = "boAt Rockerz 255 Pro+, 60H Battery, Fast Charge, IPX7, Dual Pair"
    assert _clean_candidate_title(title) == "boAt Rockerz 255 Pro+"
    assert _candidate_relevance("boat rockerz 255 pro", title) >= 0.55


def test_find_listing_skips_a_different_model_or_tier(monkeypatch):
    """Live 2026-10-13: "iphone 17 pro" took Amazon's first hit, an iPhone 16,
    and the page showed that phone's photos, specs and reviews."""
    from src.collect import amazon_in_opencli as A

    hits = [("iPhone 16 128 GB: 5G Mobile Phone, A18 Chip", "B0DGJH8RYG"),
            ("iPhone 17 512 GB: A19 Chip", "B0FQG1YHYR"),
            ("iPhone 17 Pro (256 GB) - Cosmic Orange", "B0REALPRO01")]
    monkeypatch.setattr(A, "search_amazon_in", lambda q: hits)
    assert A.find_listing("iphone 17 pro")[1] == "B0REALPRO01"
    monkeypatch.setattr(A, "search_amazon_in", lambda q: hits[:2])
    assert A.find_listing("iphone 17 pro") is None
    # a query naming no tier or model still takes the top result
    assert A.find_listing("iphone")[1] == "B0DGJH8RYG"
