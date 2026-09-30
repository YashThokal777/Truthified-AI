"""
Tests for the Reddit collector (public JSON API, no credentials).

Everything runs offline: requests.get is monkeypatched with a fake that returns
pre-built JSON payloads, so parsing, filtering, and normalisation are testable
without network access.
"""

from datetime import timezone
from unittest.mock import MagicMock, patch

import pytest

from src.collect.reddit_loader import (
    _cache_dict, _hash_author, _make_unit, _to_utc, build_query,
    collect_for_product, fetch_thread_comments, is_noise,
    search_subreddit, unit_from_cache,
)


# ---------------------------------------------------------------------------
# Timestamp
# ---------------------------------------------------------------------------

class TestTimestamps:
    def test_seconds_not_milliseconds(self):
        """The bug this guards: copying /1000 from the Amazon collector."""
        dt = _to_utc(1700000000.0)
        assert dt.year == 2023
        assert dt.tzinfo is not None

    def test_dividing_by_1000_would_land_in_1970(self):
        assert _to_utc(1700000000.0 / 1000).year == 1970

    def test_always_utc(self):
        assert _to_utc(1700000000.0).tzinfo == timezone.utc


# ---------------------------------------------------------------------------
# Author hashing
# ---------------------------------------------------------------------------

class TestAuthorHashing:
    def test_raw_username_never_stored(self):
        h = _hash_author("some_real_username")
        assert "some_real_username" not in h
        assert len(h) == 64

    def test_deleted_author_is_stable(self):
        assert _hash_author(None) == _hash_author("[deleted]")


# ---------------------------------------------------------------------------
# Noise filter
# ---------------------------------------------------------------------------

class TestNoiseFilter:
    def test_short_text_rejected(self):
        assert is_noise("great") is True

    def test_substantive_text_kept(self):
        assert is_noise("I used these for six months and the hinge cracked twice") is False

    def test_bot_text_rejected(self):
        assert is_noise("I am a bot, and this action was performed automatically") is True

    def test_affiliate_spam_rejected(self):
        assert is_noise("Best price here https://amzn.to/3xYz check it out now friends") is True

    def test_heavily_downvoted_rejected(self):
        assert is_noise("this is a perfectly long comment about the product", score=-20) is True

    def test_empty_rejected(self):
        assert is_noise("") is True


# ---------------------------------------------------------------------------
# Query building
# ---------------------------------------------------------------------------

class TestQueryBuilding:
    def test_extracts_model_number(self):
        q = build_query("Sony WH-1000XM5 Wireless Industry Leading Noise Canceling "
                        "Headphones with Auto Optimizer", brand="Sony")
        assert "WH-1000XM5" in q
        assert len(q.split()) <= 7  # 6-token cap + the fixed "review" suffix

    def test_keyword_stuffed_title_is_truncated(self):
        long_title = " ".join(["Widget"] * 40)
        assert len(build_query(long_title).split()) <= 7

    def test_punctuation_stripped(self):
        assert "," not in build_query("Anker, Soundcore! Life Q30 (Black)")

    def test_no_duplicate_tokens(self):
        q = build_query("Sony Sony Sony WH-1000XM5", brand="Sony")
        assert q.lower().split().count("sony") == 1

    def test_always_ends_in_review(self):
        """
        REGRESSION 2026-08-21: a bare product name is a site-wide Reddit
        search with nothing biasing it toward actual discussion of the
        product -- confirmed live to pull in posts sharing only a word, not
        a product (see build_query's own docstring). "review" is a fixed,
        always-present suffix, not something that only shows up sometimes.
        """
        assert build_query("iPhone 17").endswith("review")
        assert build_query("Arctic Fox Mouse", brand="Arctic Fox").endswith("review")
        assert build_query("").endswith("review")

    def test_review_suffix_is_not_counted_against_the_word_cap(self):
        """The 6-token cap bounds the product-identifying phrase; "review"
        is appended after, not one of the 6 competing keywords."""
        long_title = " ".join(["Widget"] * 40)
        q = build_query(long_title)
        assert q.endswith(" review")
        assert len(q[: -len(" review")].split()) <= 6


# ---------------------------------------------------------------------------
# Unit construction
# ---------------------------------------------------------------------------

class TestUnitConstruction:
    def test_reddit_units_have_no_rating(self):
        u = _make_unit("a comment long enough to be kept here", 1700000000.0,
                       "user", "P1", "/r/x/comments/1/")
        assert u.rating is None
        assert u.source == "reddit"

    def test_source_url_built(self):
        u = _make_unit("a comment long enough to be kept here", 1700000000.0,
                       "user", "P1", "/r/x/comments/1/")
        assert u.source_url == "https://reddit.com/r/x/comments/1/"

    def test_cache_round_trip(self):
        u = _make_unit("a comment long enough to be kept here", 1700000000.0,
                       "user", "P1", "/r/x/comments/1/")
        r = unit_from_cache(_cache_dict(u))
        assert r.timestamp == u.timestamp
        assert r.author_hash == u.author_hash
        assert r.rating is None


# ---------------------------------------------------------------------------
# HTTP helpers — fake requests.get responses
# ---------------------------------------------------------------------------

def _search_response(post_ids: list[str]) -> dict:
    """Minimal /search.json payload."""
    return {
        "data": {
            "children": [
                {"kind": "t3", "data": {
                    "id": pid,
                    "selftext": "",
                    "score": 5,
                    "author": "op",
                    "created_utc": 1700000000.0,
                    "permalink": f"/r/test/{pid}/",
                }}
                for pid in post_ids
            ]
        }
    }


def _thread_response(comments: list[dict]) -> list:
    """Minimal <permalink>.json payload (two-element list)."""
    return [
        {"data": {"children": []}},  # post listing (index 0)
        {"data": {"children": [      # comment listing (index 1)
            {"kind": "t1", "data": {
                "id": c["id"],
                "body": c["body"],
                "author": c.get("author", "user"),
                "score": c.get("score", 5),
                "created_utc": 1700000000.0,
                "permalink": f"/r/test/{c['id']}/",
            }}
            for c in comments
        ]}},
    ]


class FakeResponse:
    def __init__(self, payload, status_code=200):
        self._payload = payload
        self.status_code = status_code

    def json(self):
        return self._payload


class TestSearchSubreddit:
    def test_returns_submission_dicts(self, monkeypatch):
        import src.collect.reddit_loader as rl
        monkeypatch.setattr(rl.requests, "get",
                            lambda *a, **k: FakeResponse(_search_response(["abc", "def"])))
        monkeypatch.setattr(rl, "REQUEST_SLEEP", 0)
        results = search_subreddit("headphones", "sony xm5")
        assert len(results) == 2
        assert results[0]["id"] == "abc"

    def test_http_error_returns_empty(self, monkeypatch):
        import src.collect.reddit_loader as rl
        monkeypatch.setattr(rl.requests, "get",
                            lambda *a, **k: FakeResponse({}, status_code=500))
        monkeypatch.setattr(rl, "REQUEST_SLEEP", 0)
        assert search_subreddit("headphones", "q") == []

    def test_network_error_returns_empty(self, monkeypatch):
        import src.collect.reddit_loader as rl
        def boom(*a, **k): raise ConnectionError("no route")
        monkeypatch.setattr(rl.requests, "get", boom)
        monkeypatch.setattr(rl, "REQUEST_SLEEP", 0)
        assert search_subreddit("headphones", "q") == []


class TestFetchThreadComments:
    def test_parses_top_level_comments(self, monkeypatch):
        import src.collect.reddit_loader as rl
        payload = _thread_response([
            {"id": "c1", "body": "battery life is outstanding after six months"},
        ])
        monkeypatch.setattr(rl.requests, "get", lambda *a, **k: FakeResponse(payload))
        monkeypatch.setattr(rl, "REQUEST_SLEEP", 0)
        comments = fetch_thread_comments("/r/test/abc/")
        assert len(comments) == 1
        assert comments[0]["body"] == "battery life is outstanding after six months"

    def test_missing_comment_listing_returns_empty(self, monkeypatch):
        import src.collect.reddit_loader as rl
        monkeypatch.setattr(rl.requests, "get", lambda *a, **k: FakeResponse([{}]))
        monkeypatch.setattr(rl, "REQUEST_SLEEP", 0)
        assert fetch_thread_comments("/r/test/abc/") == []


# ---------------------------------------------------------------------------
# collect_for_product end-to-end (offline)
# ---------------------------------------------------------------------------

class TestCollectForProduct:
    def _setup(self, monkeypatch, search_ids, comment_lists):
        """
        search_ids: list of post IDs returned by search
        comment_lists: list of comment payloads per post (parallel to search_ids)
        """
        import src.collect.reddit_loader as rl
        import time as _time
        monkeypatch.setattr(rl, "REQUEST_SLEEP", 0)
        monkeypatch.setattr(_time, "sleep", lambda _: None)

        thread_calls = {"n": 0}

        def fake_get(url, params=None, **kwargs):
            if "search" in url:
                return FakeResponse(_search_response(search_ids))
            idx = thread_calls["n"] % max(len(comment_lists), 1)
            thread_calls["n"] += 1
            return FakeResponse(_thread_response(comment_lists[idx]))

        monkeypatch.setattr(rl.requests, "get", fake_get)

    def test_collects_substantive_comments(self, monkeypatch):
        self._setup(monkeypatch,
                    search_ids=["p1"],
                    comment_lists=[[
                        {"id": "c1", "body": "The battery life is genuinely excellent after six months"},
                        {"id": "c2", "body": "noise cancelling is best in class for the price"},
                    ]])
        units = collect_for_product("P1", "sony xm5", subreddits=["headphones"])
        assert len(units) == 2
        assert all(u.source == "reddit" for u in units)

    def test_noise_comments_excluded(self, monkeypatch):
        self._setup(monkeypatch,
                    search_ids=["p1"],
                    comment_lists=[[
                        {"id": "c1", "body": "nice"},       # too short (1 word)
                        {"id": "c2", "body": "This headset has truly exceptional noise cancellation for the price"},
                    ]])
        units = collect_for_product("P1", "sony xm5", subreddits=["headphones"])
        assert len(units) == 1

    def test_deleted_author_skipped(self, monkeypatch):
        self._setup(monkeypatch,
                    search_ids=["p1"],
                    comment_lists=[[
                        {"id": "c1", "body": "excellent long comment about the product quality",
                         "author": "[deleted]"},
                        {"id": "c2", "body": "actually quite good build quality for the price"},
                    ]])
        units = collect_for_product("P1", "q", subreddits=["headphones"])
        assert len(units) == 1

    def test_duplicate_ids_deduped(self, monkeypatch):
        import src.collect.reddit_loader as rl
        monkeypatch.setattr(rl, "REQUEST_SLEEP", 0)
        same_comment = {"id": "c1", "body": "great noise cancellation and highly recommended for daily commute use"}
        monkeypatch.setattr(
            rl.requests, "get",
            lambda url, **k: FakeResponse(
                _search_response(["p1"])
                if "search" in url
                else _thread_response([same_comment, same_comment])
            )
        )
        units = collect_for_product("P1", "q", subreddits=["headphones"])
        assert len(units) == 1

    def test_search_failure_returns_empty_not_raises(self, monkeypatch):
        import src.collect.reddit_loader as rl
        monkeypatch.setattr(rl, "REQUEST_SLEEP", 0)
        monkeypatch.setattr(rl, "time", type("t", (), {"sleep": staticmethod(lambda _: None)})())
        monkeypatch.setattr(rl.requests, "get",
                            lambda *a, **k: FakeResponse({}, status_code=500))
        result = collect_for_product("P1", "q", subreddits=["headphones", "gadgets"])
        assert isinstance(result, list)

    def test_no_results_returns_empty(self, monkeypatch):
        import src.collect.reddit_loader as rl
        monkeypatch.setattr(rl, "REQUEST_SLEEP", 0)
        monkeypatch.setattr(rl.requests, "get",
                            lambda *a, **k: FakeResponse(_search_response([])))
        assert collect_for_product("P1", "very obscure product 9999x", subreddits=["headphones"]) == []


# ---------------------------------------------------------------------------
# Circuit breaker — being cut off is a result, not a reason to keep knocking
# ---------------------------------------------------------------------------

class TestCircuitBreaker:
    def test_sustained_failures_raise_rather_than_grind_on(self, monkeypatch):
        import src.collect.reddit_loader as rl
        monkeypatch.setattr(rl, "REQUEST_SLEEP", 0)
        monkeypatch.setattr(rl, "time", type("t", (), {"sleep": staticmethod(lambda _: None)})())
        monkeypatch.setattr(rl.requests, "get",
                            lambda *a, **k: FakeResponse({}, status_code=403))
        rl.reset_failure_counter()
        subs = [f"sub{i}" for i in range(rl.MAX_CONSECUTIVE_FAILURES + 2)]
        with pytest.raises(rl.RedditBlocked):
            collect_for_product("P1", "q", subreddits=subs)

    def test_one_off_failure_does_not_trip_it(self, monkeypatch):
        """A single 500 is noise. Tripping on it would abort healthy runs."""
        import src.collect.reddit_loader as rl
        monkeypatch.setattr(rl, "REQUEST_SLEEP", 0)
        monkeypatch.setattr(rl, "time", type("t", (), {"sleep": staticmethod(lambda _: None)})())
        rl.reset_failure_counter()
        monkeypatch.setattr(rl.requests, "get",
                            lambda *a, **k: FakeResponse({}, status_code=500))
        assert collect_for_product("P1", "q", subreddits=["headphones"]) == []

    def test_success_resets_the_counter(self, monkeypatch):
        """Otherwise scattered failures across a long run accumulate to a false trip."""
        import src.collect.reddit_loader as rl
        monkeypatch.setattr(rl, "REQUEST_SLEEP", 0)
        monkeypatch.setattr(rl, "time", type("t", (), {"sleep": staticmethod(lambda _: None)})())
        rl.reset_failure_counter()
        calls = {"n": 0}

        def alternating(url, **k):
            calls["n"] += 1
            if calls["n"] % 2:
                return FakeResponse({}, status_code=403)
            return FakeResponse(_search_response([]))

        monkeypatch.setattr(rl.requests, "get", alternating)
        subs = [f"sub{i}" for i in range(rl.MAX_CONSECUTIVE_FAILURES * 3)]
        collect_for_product("P1", "q", subreddits=subs)  # must not raise
        assert rl._failures["consecutive"] < rl.MAX_CONSECUTIVE_FAILURES


# ---------------------------------------------------------------------------
# Checkpointing — a multi-hour run must survive being cut off
# ---------------------------------------------------------------------------

class TestCheckpointing:
    @staticmethod
    def _isolate(monkeypatch, tmp_path):
        import src.collect.reddit_loader as rl
        monkeypatch.setattr(rl, "REQUEST_SLEEP", 0)
        monkeypatch.setattr(rl, "REDDIT_CACHE", tmp_path / "reddit_cache.jsonl")
        monkeypatch.setattr(rl, "REDDIT_PROGRESS", tmp_path / "reddit_progress.json")
        return rl

    def test_zero_yield_product_is_recorded_as_attempted(self, monkeypatch, tmp_path):
        """'Asked Reddit, found nothing' must be distinguishable from 'never asked'."""
        rl = self._isolate(monkeypatch, tmp_path)
        monkeypatch.setattr(rl.requests, "get",
                            lambda *a, **k: FakeResponse(_search_response([])))
        products = [{"product_id": "P1", "canonical_title": "Sony WH-1000XM5", "brand": "Sony"}]
        assert rl.collect_reddit(products, subreddits=["headphones"]) == []
        assert rl.load_progress(tmp_path / "reddit_progress.json") == {"P1"}

    def test_second_run_skips_attempted_products(self, monkeypatch, tmp_path):
        rl = self._isolate(monkeypatch, tmp_path)
        hits = {"n": 0}

        def counting(url, **k):
            hits["n"] += 1
            return FakeResponse(_search_response([]))

        monkeypatch.setattr(rl.requests, "get", counting)
        products = [{"product_id": "P1", "canonical_title": "Sony WH-1000XM5", "brand": "Sony"}]
        rl.collect_reddit(products, subreddits=["headphones"])
        after_first = hits["n"]
        rl.collect_reddit(products, subreddits=["headphones"])
        assert hits["n"] == after_first, "resumed run re-requested a finished product"

    def test_units_are_on_disk_before_the_run_ends(self, monkeypatch, tmp_path):
        """The point of checkpointing: a kill mid-run does not lose collected units."""
        rl = self._isolate(monkeypatch, tmp_path)
        comment = {"id": "c1", "body": "the noise cancelling on these is genuinely excellent for flights"}
        monkeypatch.setattr(
            rl.requests, "get",
            lambda url, **k: FakeResponse(
                _search_response(["p1"]) if "search" in url
                else _thread_response([comment])
            ),
        )
        products = [
            {"product_id": "P1", "canonical_title": "Sony WH-1000XM5", "brand": "Sony"},
            {"product_id": "P2", "canonical_title": "Bose QC45", "brand": "Bose"},
        ]
        rl.collect_reddit(products, subreddits=["headphones"])
        cached = rl.load_from_cache(tmp_path / "reddit_cache.jsonl")
        assert len(cached) >= 1
        assert rl.load_progress(tmp_path / "reddit_progress.json") == {"P1", "P2"}

    def test_resume_does_not_duplicate_earlier_units(self, monkeypatch, tmp_path):
        rl = self._isolate(monkeypatch, tmp_path)
        comment = {"id": "c1", "body": "the noise cancelling on these is genuinely excellent for flights"}
        monkeypatch.setattr(
            rl.requests, "get",
            lambda url, **k: FakeResponse(
                _search_response(["p1"]) if "search" in url
                else _thread_response([comment])
            ),
        )
        p1 = [{"product_id": "P1", "canonical_title": "Sony WH-1000XM5", "brand": "Sony"}]
        p2 = [{"product_id": "P2", "canonical_title": "Bose QC45", "brand": "Bose"}]
        rl.collect_reddit(p1, subreddits=["headphones"])
        rl.collect_reddit(p1 + p2, subreddits=["headphones"])
        texts = [u.text for u in rl.load_from_cache(tmp_path / "reddit_cache.jsonl")]
        assert len(texts) == len(set(texts)), "resume re-appended an already-cached comment"
