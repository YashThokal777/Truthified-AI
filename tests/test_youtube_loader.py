"""
Tests for the YouTube collector.

Everything runs offline against faked API client objects, so parsing, filtering,
quota arithmetic, and normalisation are testable without a live API key.
"""

from datetime import timezone

import pytest

from src.collect.youtube_loader import (
    _cache_dict, _hash_author, _make_unit, _model_number, build_search_query,
    collect_for_product, estimate_quota, fetch_comments, is_noise,
    parse_youtube_timestamp, search_videos, unit_from_cache, video_is_relevant,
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

    def test_search_calls_are_counted_as_their_own_ceiling(self):
        """
        Search is metered twice -- against the 10,000-unit budget AND against
        'Search Queries per day'. On 2026-07-28 the search ceiling fired while
        videos.list (1 unit) still succeeded, proving the two are independent.
        One search.list call is made per product, so searches/day is products/day.
        """
        from src.collect.youtube_loader import DAILY_SEARCH_QUERIES
        est = estimate_quota(250, videos_per_product=2)
        assert est["search_calls"] == 250
        assert est["days_by_search"] == -(-250 // DAILY_SEARCH_QUERIES)
        assert est["days_needed"] >= est["days_by_search"]
        assert est["products_per_day"] <= DAILY_SEARCH_QUERIES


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
    """
    Accepts either a bare video id or an (id, title) pair, so tests that do not
    care about titles stay readable while the relevance tests can set one.
    """

    def __init__(self, items): self._items = items

    def list(self, **kwargs):
        out = []
        for v in self._items:
            vid, title = v if isinstance(v, tuple) else (v, "")
            out.append({"id": {"videoId": vid}, "snippet": {"title": title}})
        return FakeExec({"items": out})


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
    def test_search_returns_video_ids_and_titles(self):
        client = FakeYouTubeClient([("v1", "Sony XM5 Review"), "v2"], {})
        assert search_videos(client, "sony xm5 review") == [
            {"video_id": "v1", "title": "Sony XM5 Review"},
            {"video_id": "v2", "title": ""},
        ]

    def test_search_requests_the_snippet_part(self):
        """
        The title must come from the SAME search.list call. Fetching it
        separately would add a videos.list round trip per product for data that
        search.list already returns at no extra cost -- search.list is priced
        per call, not per part.
        """
        seen = {}

        class Recording:
            def search(self):
                class R:
                    def list(self, **kwargs):
                        seen.update(kwargs)
                        return FakeExec({"items": []})
                return R()

        search_videos(Recording(), "q")
        assert "snippet" in seen["part"]
        assert seen["relevanceLanguage"] == "en"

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


class TestQuotaClassification:
    """
    'rateLimitExceeded' carries BOTH a per-day search ceiling and genuinely
    transient limits, so the reason code alone cannot say whether to come back
    tomorrow or wait ten seconds. Only the message can. Getting this wrong in
    the pessimistic direction throws away a quota day; in the optimistic
    direction it hammers a limit that will not clear.
    """

    # Verbatim shape of the real 429 observed on 2026-07-28.
    SEARCH_PER_DAY = RuntimeError(
        "<HttpError 429 when requesting https://youtube.googleapis.com/youtube/v3/"
        "search returned \"Quota exceeded for quota metric 'Search Queries' and "
        "limit 'Search Queries per day' of service 'youtube.googleapis.com'\". "
        "Details: \"[{'message': \"Quota exceeded\", 'domain': 'global', "
        "'reason': 'rateLimitExceeded'}]\">"
    )
    TRANSIENT = RuntimeError(
        "<HttpError 403 when requesting ... returned \"Rate Limit Exceeded\". "
        "Details: \"[{'domain': 'youtube.quota', 'reason': 'rateLimitExceeded', "
        "'message': 'Rate Limit Exceeded'}]\">"
    )
    CLASSIC_DAILY = RuntimeError(
        "<HttpError 403 ... 'reason': 'quotaExceeded', 'message': "
        "'The request cannot be completed because you have exceeded your quota.'>"
    )

    def test_search_per_day_is_a_daily_quota_despite_the_reason_code(self):
        import src.collect.youtube_loader as yl
        with pytest.raises(yl.QuotaExceeded, match="Search Queries per day"):
            yl._raise_if_quota(self.SEARCH_PER_DAY)

    def test_transient_rate_limit_is_not_a_spent_quota_day(self):
        """
        Regression: this used to raise QuotaExceeded and print 're-run
        tomorrow', abandoning ~10,000 units that were still available.
        """
        import src.collect.youtube_loader as yl
        with pytest.raises(yl.RateLimited):
            yl._raise_if_quota(self.TRANSIENT)
        assert not issubclass(yl.RateLimited, yl.QuotaExceeded)

    def test_classic_daily_quota_still_recognised(self):
        import src.collect.youtube_loader as yl
        with pytest.raises(yl.QuotaExceeded):
            yl._raise_if_quota(self.CLASSIC_DAILY)

    def test_unrelated_error_passes_through(self):
        import src.collect.youtube_loader as yl
        yl._raise_if_quota(RuntimeError("videoNotFound"))  # must not raise

    def test_transient_limit_stops_the_run_without_losing_units(
            self, monkeypatch, tmp_path):
        """A RateLimited escaping collect_for_product must not crash the run."""
        import src.collect.youtube_loader as yl
        monkeypatch.setattr(yl, "REQUEST_SLEEP", 0)
        monkeypatch.setattr(yl, "YOUTUBE_CACHE", tmp_path / "youtube_cache.jsonl")
        monkeypatch.setattr(yl, "YOUTUBE_PROGRESS", tmp_path / "youtube_progress.json")
        monkeypatch.setattr(yl, "get_youtube_client", lambda: None)

        def fake_collect(client, product_id, query, *a, **k):
            if product_id == "P2":
                raise yl.RateLimited("transient")
            return [yl._make_unit("the battery genuinely lasts all day for me",
                                  "2024-03-15T10:23:45Z", "UC1", product_id, "v1", "c1")]

        monkeypatch.setattr(yl, "collect_for_product", fake_collect)
        products = [{"product_id": f"P{i}", "canonical_title": f"T{i}", "brand": "B"}
                    for i in range(1, 4)]

        yl.collect_youtube(products)  # must not propagate
        # P1's unit survives; P2 is NOT marked attempted, so it is retried.
        assert len(yl.load_from_cache(tmp_path / "youtube_cache.jsonl")) == 1
        assert yl.load_progress(tmp_path / "youtube_progress.json") == {"P1"}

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

    def test_limit_applies_to_remaining_products_not_the_whole_list(
            self, monkeypatch, tmp_path):
        """
        Regression: `limit_products` sliced `products` BEFORE the resume filter,
        so on any run after the first it sliced products that were already
        attempted, found nothing to do, and printed "Cache hit" without spending
        a single quota unit. `--limit 5` against 107 already-attempted products
        collected nothing at all -- the exact opposite of the flag's purpose,
        and silent.
        """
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
        products = [{"product_id": f"P{i}", "canonical_title": f"Thing {i}",
                     "brand": "B"} for i in range(6)]

        yl.collect_youtube(products, limit_products=2)
        assert asked == ["P0", "P1"]

        # The second run must move ON, not re-slice the same two.
        yl.collect_youtube(products, limit_products=2)
        assert asked == ["P0", "P1", "P2", "P3"]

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


class TestVideoRelevance:
    """
    E4a found 34.5% of collected comments do not mention the product, because
    search.list returns the best match for a query rather than a match. These
    pin the check that stops comment quota being spent on the wrong video.
    """

    WYZE = "Wyze Cam Outdoor 1080p HD Wireless Camera"
    AUPET = "AUPET Cute Wish Cat Ceramic Bowl Set"

    def test_model_number_in_title_is_enough(self):
        assert video_is_relevant("Reviewing the WH-1000XM5 after a year",
                                 "Sony WH-1000XM5 Wireless Headphones", "Sony")

    def test_brand_in_title_is_enough(self):
        assert video_is_relevant("Wyze finally fixed the app", self.WYZE, "Wyze")

    def test_two_distinctive_words_are_enough(self):
        """Roundups rarely name the brand in the title but do discuss the product."""
        assert video_is_relevant("Best outdoor security camera picks for 2024",
                                 self.WYZE, None)

    def test_the_actual_failure_case_is_rejected(self):
        """
        'AUPET Cute Wish Cat' returned cat videos. This is the exact shape that
        put ~1,100 off-topic comments into the corpus.
        """
        assert not video_is_relevant("My cat sees a doll for the first time",
                                     self.AUPET, "AUPET")

    def test_tokusatsu_case_is_rejected(self):
        assert not video_is_relevant("Every Kamen Rider transformation ranked",
                                     "MarioRetro Gamecube Adaptor Controllers",
                                     "MarioRetro")

    def test_one_generic_word_is_not_enough(self):
        """
        'wireless' alone must not qualify a video, or the filter passes almost
        every consumer-electronics video ever made.
        """
        assert not video_is_relevant("Wireless charging explained", self.WYZE, None)

    def test_empty_title_is_rejected(self):
        assert not video_is_relevant("", self.WYZE, "Wyze")

    def test_missing_brand_does_not_crash(self):
        assert video_is_relevant("Wyze Cam Outdoor review", self.WYZE, None)


class TestModelNumber:
    def test_extracts_hyphenated_model(self):
        assert _model_number("Sony WH-1000XM5 Headphones") == "WH-1000XM5"

    def test_ignores_pure_words_and_pure_numbers(self):
        assert _model_number("Premium Leather Case 2 Pack") is None

    def test_none_when_absent(self):
        assert _model_number("Ceramic Cat Bowl") is None

    def test_size_specs_are_not_model_numbers(self):
        """
        Regression from the first live run. '32-Inch' mixes letters and digits
        and was being returned as the model code for the OmniMount sound bar
        mount, whose real code (OCSBA) is pure alpha and invisible to the
        heuristic. Returning None is strictly better than returning a
        measurement: None falls through to the brand and word checks, whereas a
        wrong "model number" is the strongest signal in video_is_relevant and
        never matches anything.
        """
        assert _model_number(
            "OmniMount OCSBA Universal Sound Bar Mount for 32-Inch or Larger") is None
        assert _model_number("Verbatim CD-R Blank Discs 700MB 80-Minutes") != "700MB"
        assert _model_number("3Pack 3ft iPhone Charger Cable") is None

    def test_real_models_survive_the_spec_filter(self):
        """The spec filter must not eat genuine codes that start with digits."""
        assert _model_number("Planet Audio P9759B Single Din") == "P9759B"
        assert _model_number("LG AN-MR21GC Magic Remote") == "AN-MR21GC"


class TestRelevanceIgnoresSeparators:
    """
    Creators punctuate brand names however they like. Matching raw lowercase
    substrings makes 'Omni-Mount' and 'OmniMount' different brands, and the
    failure is silent and one-directional.
    """

    OMNIMOUNT = "OmniMount OCSBA Universal Sound Bar Mount for 32-Inch or Larger"

    def test_the_case_the_live_run_rejected(self):
        """
        THE regression test. The spot-check's only rejection was this video,
        which is about exactly this brand. All three checks failed at once and
        two of them for reasons unrelated to relevance.
        """
        assert video_is_relevant(
            "Amazing Omni-Mount TV Wall Mount Full Motion Articulation",
            self.OMNIMOUNT, "OmniMount")

    def test_hyphenated_model_matches_unhyphenated_title(self):
        assert video_is_relevant("WH1000XM5 vs AirPods Max",
                                 "Sony WH-1000XM5 Headphones", "Sony")

    def test_spaced_brand_matches_solid_brand(self):
        assert video_is_relevant("Sound Core Liberty 4 honest review",
                                 "Soundcore Liberty 4 Earbuds", "Soundcore")

    def test_still_rejects_a_genuinely_unrelated_video(self):
        """
        Permissive is not the same as useless. Ignoring separators must not
        start accepting the cat videos this check exists to reject.
        """
        assert not video_is_relevant(
            "CUTE CAT COMPILATION 2024 - try not to laugh",
            "AUPET Cute Wish Cat Ceramic Bowl Set", "AUPET")

    def test_plurals_still_match_via_the_substring_rule(self):
        """
        The word rule keeps its original SUBSTRING test and only GAINS the
        squashed form as an extra way to hit, so nothing that used to pass can
        now fail. Pinned because the tempting 'tidy-up' -- switching the word
        rule to token matching so hyphens split cleanly -- would silently start
        rejecting plurals, which is how roundup videos are matched.

        Here 'webcam' hits inside 'webcams' and 'logitech' hits directly: two
        distinctive words, so the roundup is kept.
        """
        assert video_is_relevant("top 5 logitech webcams compared 2024",
                                 "Logitech C920 HD Pro Webcam", "Logitech")


class TestBrandMatchRespectsWordBoundaries:
    """
    REGRESSION. Ignoring separators was applied to the BRAND as a raw substring
    search, which is the failure matcher.brand_of already documents and guards
    against: a short brand hidden inside an unrelated word accepts every video.
    Each false accept spends search quota plus a comment fetch on a video about
    something else.
    """

    def test_short_brand_does_not_match_inside_a_word(self):
        """'Best DSLR Camera' squashes to '...dslrcamera...', which contains
        'rca'. Every RCA product accepted camera videos."""
        assert not video_is_relevant(
            "Best DSLR Camera under 50000 - Canon vs Nikon",
            "RCA 32 Class HD LED TV", "RCA")

    def test_two_letter_brand_does_not_match_inside_a_word(self):
        assert not video_is_relevant("The best flagship phones of 2024",
                                     "LG Refrigerator 260 L Double Door", "LG")

    def test_separator_insensitivity_survives(self):
        """The span form is what keeps the Omni-Mount fix working -- 'omni' and
        'mount' are consecutive tokens, so they join back into the brand."""
        assert video_is_relevant(
            "Amazing Omni-Mount TV Wall Mount Full Motion Articulation",
            "OmniMount OCSBA Universal Sound Bar Mount", "OmniMount")

    def test_brand_still_matches_when_it_is_a_plain_word(self):
        assert video_is_relevant("boAt Rockerz 450 long term review",
                                 "boAt Rockerz 450 Headphones", "boAt")


class TestLanguageGate:
    """
    The English sentiment model returns a confident-looking `neutral` for
    Hinglish rather than erroring, and nothing downstream can tell that apart
    from a real neutral opinion. Collection time is the last point where the
    distinction still exists.
    """

    def test_hinglish_is_noise(self):
        assert is_noise("Mujhe aapka koi bhi video dekhkar bahut jyada khushi hota hai")

    def test_devanagari_is_noise(self):
        assert is_noise("अच्छी जानकारी भाई मज़ा आ गया मैं कल ही चार्जर लाया")

    def test_english_opinion_survives(self):
        assert not is_noise(
            "the battery life is genuinely excellent but the app is buggy")

    def test_short_english_still_filtered_on_length_not_language(self):
        """
        MIN_WORDS already rejects this. The language gate must not be the reason,
        or short genuine opinions in other contexts would be lost to it.
        """
        from src.preprocess.language import looks_english
        assert looks_english("works great")
        assert is_noise("works great")


class TestOffTopicVideosAreSkippedBeforeSpendingQuota:
    def test_comments_not_fetched_for_irrelevant_video(self, monkeypatch):
        """
        The saving is the point: fetch_comments is what costs quota, so the
        skip has to happen before it, not after.
        """
        monkeypatch.setattr("src.collect.youtube_loader.REQUEST_SLEEP", 0)
        fetched = []

        client = FakeYouTubeClient(
            [("v1", "My cat sees a doll for the first time")],
            {"v1": [{"id": "c1", "text": "that cat is adorable honestly wow",
                     "author_channel_id": "UC1",
                     "published_at": "2024-03-15T10:23:45Z"}]})

        from src.collect import youtube_loader
        real_fetch = youtube_loader.fetch_comments

        def spy(client_, video_id, *a, **k):
            fetched.append(video_id)
            return real_fetch(client_, video_id, *a, **k)

        monkeypatch.setattr("src.collect.youtube_loader.fetch_comments", spy)
        units = collect_for_product(client, "P1", "aupet cat bowl review",
                                    product_title="AUPET Cute Wish Cat Ceramic Bowl",
                                    brand="AUPET")
        assert units == []
        assert fetched == []

    def test_relevant_video_is_still_collected(self, monkeypatch):
        monkeypatch.setattr("src.collect.youtube_loader.REQUEST_SLEEP", 0)
        client = FakeYouTubeClient(
            [("v1", "Wyze Cam Outdoor review after 6 months")],
            {"v1": [{"id": "c1",
                     "text": "the night vision on this is genuinely very good",
                     "author_channel_id": "UC1",
                     "published_at": "2024-03-15T10:23:45Z"}]})
        units = collect_for_product(client, "P1", "wyze cam outdoor review",
                                    product_title="Wyze Cam Outdoor 1080p Camera",
                                    brand="Wyze")
        assert len(units) == 1

    def test_no_product_title_skips_the_check_rather_than_rejecting(self, monkeypatch):
        """
        Absence of a title is not evidence the video is wrong. Failing closed
        here would silently zero out every product lacking metadata.
        """
        monkeypatch.setattr("src.collect.youtube_loader.REQUEST_SLEEP", 0)
        client = FakeYouTubeClient(
            [("v1", "completely unrelated title")],
            {"v1": [{"id": "c1", "text": "this thing works really well for me",
                     "author_channel_id": "UC1",
                     "published_at": "2024-03-15T10:23:45Z"}]})
        assert len(collect_for_product(client, "P1", "q")) == 1

    def test_an_off_topic_title_the_console_cannot_encode_does_not_crash_the_run(
            self, monkeypatch):
        """
        Regression: a real off-topic video title containing an emoji
        (U+1F525) killed a live 50-product run on product 1 -- Windows'
        default console codepage (cp1252) cannot encode it, and the skip
        notice's bare print() took the whole collection down with an
        UnicodeEncodeError, not just that one product.
        """
        monkeypatch.setattr("src.collect.youtube_loader.REQUEST_SLEEP", 0)

        class Cp1252Stdout:
            encoding = "cp1252"

            def write(self, s):
                # A real cp1252 stdout would raise exactly like the live bug
                # did; encoding here re-creates that check without needing a
                # real Windows console in CI.
                s.encode("cp1252")

            def flush(self):
                pass

        monkeypatch.setattr("sys.stdout", Cp1252Stdout())
        client = FakeYouTubeClient(
            [("v1", "Unboxing my new phone \U0001f525\U0001f525 SO HYPED")],
            {"v1": [{"id": "c1", "text": "irrelevant comment",
                     "author_channel_id": "UC1",
                     "published_at": "2024-03-15T10:23:45Z"}]})
        # Must not raise, and the off-topic video must still be skipped
        # (i.e. the encoding fix did not accidentally relax the relevance
        # check itself).
        units = collect_for_product(client, "P1", "aupet cat bowl review",
                                    product_title="AUPET Cute Wish Cat Ceramic Bowl",
                                    brand="AUPET")
        assert units == []


class TestConsoleSafe:
    def test_replaces_characters_the_target_encoding_cannot_represent(self):
        from src.collect.youtube_loader import _console_safe

        out = _console_safe("Unboxing \U0001f525 review", encoding="cp1252")
        assert "\U0001f525" not in out
        assert "Unboxing" in out and "review" in out

    def test_leaves_representable_text_unchanged(self):
        from src.collect.youtube_loader import _console_safe

        assert _console_safe("Plain ASCII title", encoding="cp1252") == "Plain ASCII title"
