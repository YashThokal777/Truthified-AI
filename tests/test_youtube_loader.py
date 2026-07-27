"""
Tests for the YouTube collector.

Everything runs offline against faked API client objects, so parsing, filtering,
quota arithmetic, and normalisation are testable without a live API key.
"""

from datetime import timezone

import pytest

from src.collect.youtube_loader import (
    _cache_dict, _hash_author, _make_unit, build_search_query, collect_for_product,
    estimate_quota, fetch_comments, is_noise, parse_youtube_timestamp, search_videos,
    unit_from_cache,
)


class TestTimestamps:
    def test_iso8601_with_z_parses(self):
        dt = parse_youtube_timestamp("2024-03-15T10:23:45Z")
        assert (dt.year, dt.month, dt.day) == (2024, 3, 15)
        assert dt.tzinfo is not None

    def test_result_is_utc(self):
        assert parse_youtube_timestamp("2024-03-15T10:23:45Z").tzinfo == timezone.utc

    def test_fractional_seconds_supported(self):
        dt = parse_youtube_timestamp("2024-03-15T10:23:45.123Z")
        assert dt.year == 2024

    def test_bare_epoch_number_would_crash_not_silently_misparse(self):
        """
        Guards the failure mode this format most invites: someone "simplifying"
        this into datetime.fromtimestamp(value). That must fail loudly on a
        string, not silently produce a wrong date.
        """
        with pytest.raises((ValueError, TypeError)):
            parse_youtube_timestamp("1700000000")  # not a valid ISO string


class TestAuthorHashing:
    def test_channel_id_never_stored_raw(self):
        h = _hash_author("UC_real_channel_id_123")
        assert "UC_real_channel_id_123" not in h
        assert len(h) == 64

    def test_missing_channel_is_stable(self):
        assert _hash_author(None) == _hash_author(None)


class TestNoiseFilter:
    def test_short_text_rejected(self):
        assert is_noise("nice") is True

    def test_substantive_comment_kept(self):
        assert is_noise("The battery life on this thing dropped fast after six months") is False

    def test_first_comments_rejected(self):
        assert is_noise("first!!") is True

    def test_year_watching_spam_rejected(self):
        assert is_noise("who's watching in 2026") is True

    def test_self_promo_rejected(self):
        assert is_noise("great review, subscribe to my channel for more tech content") is True

    def test_bare_timestamp_rejected(self):
        assert is_noise("3:42") is True

    def test_empty_rejected(self):
        assert is_noise("") is True


class TestQueryBuilding:
    def test_extracts_model_number(self):
        q = build_search_query("Sony WH-1000XM5 Wireless Noise Canceling Headphones "
                               "with Auto Optimizer", brand="Sony")
        assert "WH-1000XM5" in q

    def test_biases_toward_review_content(self):
        assert build_search_query("Anker Soundcore Q30").endswith("review")

    def test_truncates_keyword_stuffed_titles(self):
        long_title = " ".join(["Ultra"] * 40)
        assert len(build_search_query(long_title).split()) <= 6

    def test_no_duplicate_tokens(self):
        q = build_search_query("Sony Sony Sony WH-1000XM5", brand="Sony")
        assert q.lower().split().count("sony") == 1


class TestQuotaEstimate:
    def test_matches_hand_calculation(self):
        """
        Hand check: 10 products x 2 videos each.
          search:   10 x 100 = 1000
          videos.list batched 20 ids -> ceil(20/50) = 1 call = 1 unit
          comments: 20 videos x 1 = 20
          total: 1021
        """
        est = estimate_quota(10, videos_per_product=2)
        assert est["search_units"] == 1000
        assert est["videos_list_units"] == 1
        assert est["comment_units"] == 20
        assert est["total_units"] == 1021

    def test_days_needed_is_ceiling(self):
        est = estimate_quota(100, videos_per_product=2)  # ~10210 units
        assert est["days_needed"] == 2  # just over one day's quota

    def test_300_products_needs_multiple_days(self):
        """
        The number that matters for planning: at 300 products this takes
        several days on the free tier, not one -- this is documented in
        NEXT_STEPS.md so it is not a surprise mid-collection.
        """
        est = estimate_quota(300, videos_per_product=2)
        assert est["days_needed"] >= 3

    def test_products_per_day_is_reasonable(self):
        est = estimate_quota(1)
        assert 50 <= est["products_per_day"] <= 100


class TestUnitConstruction:
    def test_youtube_units_have_no_rating(self):
        u = _make_unit("a comment long enough to be kept in the corpus", "2024-03-15T10:23:45Z",
                       "UC123", "P1", "vid1", "c1")
        assert u.rating is None
        assert u.source == "youtube"

    def test_source_url_includes_video_and_comment(self):
        u = _make_unit("a comment long enough to be kept in the corpus", "2024-03-15T10:23:45Z",
                       "UC123", "P1", "vid1", "c1")
        assert "vid1" in u.source_url and "c1" in u.source_url

    def test_cache_round_trip(self):
        u = _make_unit("a comment long enough to be kept in the corpus", "2024-03-15T10:23:45Z",
                       "UC123", "P1", "vid1", "c1")
        r = unit_from_cache(_cache_dict(u))
        assert r.timestamp == u.timestamp
        assert r.author_hash == u.author_hash
        assert r.rating is None


class FakeExec:
    def __init__(self, payload=None, error=None):
        self._payload, self._error = payload, error
    def execute(self):
        if self._error:
            raise self._error
        return self._payload


class FakeSearchResource:
    def __init__(self, items): self._items = items
    def list(self, **kwargs):
        return FakeExec({"items": [{"id": {"videoId": v}} for v in self._items]})


class FakeCommentThreadsResource:
    def __init__(self, comments_by_video, error_videos=None):
        self._comments = comments_by_video
        self._errors = error_videos or {}
    def list(self, videoId, **kwargs):
        if videoId in self._errors:
            return FakeExec(error=self._errors[videoId])
        items = [
            {"id": c["id"], "snippet": {"topLevelComment": {"snippet": {
                "textDisplay": c["text"], "publishedAt": c["published_at"],
                "authorChannelId": {"value": c["author_channel_id"]},
                "likeCount": c.get("like_count", 0),
            }}}}
            for c in self._comments.get(videoId, [])
        ]
        return FakeExec({"items": items})


class FakeYouTubeClient:
    def __init__(self, video_ids, comments_by_video, error_videos=None):
        self._search = FakeSearchResource(video_ids)
        self._comments = FakeCommentThreadsResource(comments_by_video, error_videos)
    def search(self): return self._search
    def commentThreads(self): return self._comments


class TestSearchAndFetch:
    def test_search_returns_video_ids(self):
        client = FakeYouTubeClient(["v1", "v2"], {})
        assert search_videos(client, "sony xm5 review") == ["v1", "v2"]

    def test_search_failure_returns_empty(self):
        class Broken:
            def search(self):
                class R:
                    def list(self, **k):
                        return FakeExec(error=RuntimeError("quota exceeded"))
                return R()
        assert search_videos(Broken(), "q") == []

    def test_fetch_comments_parses_snippet(self):
        client = FakeYouTubeClient([], {"v1": [
            {"id": "c1", "text": "great sound but the app is buggy",
             "author_channel_id": "UC1", "published_at": "2024-03-15T10:23:45Z"},
        ]})
        comments = fetch_comments(client, "v1")
        assert len(comments) == 1
        assert comments[0]["text"] == "great sound but the app is buggy"

    def test_disabled_comments_handled_gracefully(self):
        client = FakeYouTubeClient([], {}, error_videos={"v1": RuntimeError("commentsDisabled")})
        assert fetch_comments(client, "v1") == []


class TestCollectForProduct:
    def test_end_to_end_offline(self, monkeypatch):
        monkeypatch.setattr("src.collect.youtube_loader.REQUEST_SLEEP", 0)
        client = FakeYouTubeClient(["v1"], {"v1": [
            {"id": "c1", "text": "battery life is genuinely excellent for me",
             "author_channel_id": "UC1", "published_at": "2024-03-15T10:23:45Z"},
            {"id": "c2", "text": "first!!", "author_channel_id": "UC2",
             "published_at": "2024-03-15T10:24:00Z"},
        ]})
        units = collect_for_product(client, "P1", "sony xm5 review")
        assert len(units) == 1  # "first!!" filtered as noise
        assert units[0].source == "youtube"

    def test_no_videos_found_returns_empty(self, monkeypatch):
        monkeypatch.setattr("src.collect.youtube_loader.REQUEST_SLEEP", 0)
        client = FakeYouTubeClient([], {})
        assert collect_for_product(client, "P1", "obscure product review") == []


class TestCredentialErrors:
    def test_missing_api_key_gives_actionable_message(self, monkeypatch):
        monkeypatch.delenv("YOUTUBE_API_KEY", raising=False)
        from src.collect import youtube_loader
        # Neutralise .env loading: without this the result depends on whether
        # the machine running the tests happens to have a real key on disk.
        monkeypatch.setattr(youtube_loader, "load_env", lambda: None)
        with pytest.raises((RuntimeError, ImportError)) as exc:
            youtube_loader.get_youtube_client()
        msg = str(exc.value).lower()
        assert "console.cloud.google.com" in msg or "google-api-python-client" in msg


# ---------------------------------------------------------------------------
# Quota exhaustion — the expected ending of a 300-product run, not an anomaly
# ---------------------------------------------------------------------------

class TestQuotaExhaustion:
    # Shape of a real googleapiclient HttpError for an exhausted quota.
    QUOTA_ERR = RuntimeError(
        '<HttpError 403 when requesting https://www.googleapis.com/youtube/v3/search'
        ' returned "The request cannot be completed because you have exceeded your'
        ' quota.". Details: "[{\'domain\': \'youtube.quota\','
        ' \'reason\': \'quotaExceeded\'}]">'
    )

    def test_search_raises_on_quota_rather_than_returning_empty(self):
        """Returning [] here is the dangerous path: it looks like 'no videos'."""
        import src.collect.youtube_loader as yl

        class Broken:
            def search(self):
                class R:
                    def list(self, **k):
                        return FakeExec(error=TestQuotaExhaustion.QUOTA_ERR)
                return R()

        with pytest.raises(yl.QuotaExceeded):
            yl.search_videos(Broken(), "q")

    def test_comment_fetch_raises_on_quota(self):
        import src.collect.youtube_loader as yl
        client = FakeYouTubeClient([], {}, error_videos={"v1": self.QUOTA_ERR})
        with pytest.raises(yl.QuotaExceeded):
            yl.fetch_comments(client, "v1")

    def test_ordinary_failure_still_swallowed(self):
        """Only quota stops the run; a single broken video must not."""
        import src.collect.youtube_loader as yl
        client = FakeYouTubeClient([], {}, error_videos={"v1": RuntimeError("videoNotFound")})
        assert yl.fetch_comments(client, "v1") == []

    def test_quota_stop_preserves_units_collected_before_it(self, monkeypatch, tmp_path):
        """The whole point: day one's work survives hitting the ceiling."""
        import src.collect.youtube_loader as yl
        monkeypatch.setattr(yl, "REQUEST_SLEEP", 0)
        monkeypatch.setattr(yl, "YOUTUBE_CACHE", tmp_path / "youtube_cache.jsonl")
        monkeypatch.setattr(yl, "YOUTUBE_PROGRESS", tmp_path / "youtube_progress.json")
        monkeypatch.setattr(yl, "get_youtube_client", lambda: None)

        calls = {"n": 0}

        def fake_collect(client, product_id, query, *a, **k):
            calls["n"] += 1
            if calls["n"] == 1:
                return [yl._make_unit("the battery genuinely lasts all day for me",
                                      "2024-03-15T10:23:45Z", "UC1", product_id, "v1", "c1")]
            raise yl.QuotaExceeded("quota gone")

        monkeypatch.setattr(yl, "collect_for_product", fake_collect)
        products = [
            {"product_id": "P1", "canonical_title": "Sony WH-1000XM5", "brand": "Sony"},
            {"product_id": "P2", "canonical_title": "Bose QC45", "brand": "Bose"},
        ]
        yl.collect_youtube(products)

        assert len(yl.load_from_cache(tmp_path / "youtube_cache.jsonl")) == 1
        # P1 done, P2 must NOT be marked attempted -- tomorrow has to retry it.
        assert yl.load_progress(tmp_path / "youtube_progress.json") == {"P1"}

    def test_resume_does_not_re_spend_quota_on_finished_products(self, monkeypatch, tmp_path):
        import src.collect.youtube_loader as yl
        monkeypatch.setattr(yl, "REQUEST_SLEEP", 0)
        monkeypatch.setattr(yl, "YOUTUBE_CACHE", tmp_path / "youtube_cache.jsonl")
        monkeypatch.setattr(yl, "YOUTUBE_PROGRESS", tmp_path / "youtube_progress.json")
        monkeypatch.setattr(yl, "get_youtube_client", lambda: None)

        asked: list[str] = []

        def fake_collect(client, product_id, query, *a, **k):
            asked.append(product_id)
            return []

        monkeypatch.setattr(yl, "collect_for_product", fake_collect)
        products = [{"product_id": "P1", "canonical_title": "Sony WH-1000XM5", "brand": "Sony"}]
        yl.collect_youtube(products)
        yl.collect_youtube(products)
        assert asked == ["P1"], f"re-spent 100 quota units on a finished product: {asked}"

    def test_zero_coverage_product_is_recorded(self, monkeypatch, tmp_path):
        """'No YouTube discussion' is a finding and must not be re-queried."""
        import src.collect.youtube_loader as yl
        monkeypatch.setattr(yl, "REQUEST_SLEEP", 0)
        monkeypatch.setattr(yl, "YOUTUBE_CACHE", tmp_path / "youtube_cache.jsonl")
        monkeypatch.setattr(yl, "YOUTUBE_PROGRESS", tmp_path / "youtube_progress.json")
        monkeypatch.setattr(yl, "get_youtube_client", lambda: None)
        monkeypatch.setattr(yl, "collect_for_product", lambda *a, **k: [])
        products = [{"product_id": "P1", "canonical_title": "Obscure Thing", "brand": "X"}]
        assert yl.collect_youtube(products) == []
        assert yl.load_progress(tmp_path / "youtube_progress.json") == {"P1"}


class TestDotenvLoading:
    def test_env_file_is_actually_read(self, monkeypatch, tmp_path):
        """
        Regression: python-dotenv was a dependency that nothing ever called, so
        a correctly-filled .env still produced 'Missing YOUTUBE_API_KEY'.
        """
        from src.collect import youtube_loader
        monkeypatch.delenv("YOUTUBE_API_KEY", raising=False)
        env = tmp_path / ".env"
        env.write_text("YOUTUBE_API_KEY=key-from-dotenv\n", encoding="utf-8")
        youtube_loader.load_env(env)
        import os
        assert os.environ.get("YOUTUBE_API_KEY") == "key-from-dotenv"

    def test_real_env_var_wins_over_dotenv(self, monkeypatch, tmp_path):
        """override=False: an explicitly exported key must not be shadowed."""
        from src.collect import youtube_loader
        monkeypatch.setenv("YOUTUBE_API_KEY", "key-from-environment")
        env = tmp_path / ".env"
        env.write_text("YOUTUBE_API_KEY=key-from-dotenv\n", encoding="utf-8")
        youtube_loader.load_env(env)
        import os
        assert os.environ.get("YOUTUBE_API_KEY") == "key-from-environment"
