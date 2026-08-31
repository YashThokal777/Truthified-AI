"""
Tests for per-author profile lookup (src/collect/author_profiles.py).

Everything runs offline: the opencli subprocess call and the YouTube API
client are always mocked, so this never touches a real browser session or
the YouTube API -- same discipline tests/test_reddit_live.py and
tests/test_youtube_live.py already apply to their own modules.
"""

from unittest.mock import MagicMock, patch

from src.collect.author_profiles import (
    MAX_AUTHOR_LOOKUPS_PER_PASS,
    OpenCliError,
    _account_age_days,
    _channel_age_days,
    _hash_author,
    _parse_karma,
    get_reddit_profile,
    get_youtube_profiles,
)


class TestParsing:
    def test_account_age_days_parses_a_real_date(self):
        # Fixed reference would drift as "today" changes; just check it's a
        # large, positive, plausible number of days for a 2012 account.
        days = _account_age_days("2012-01-05")
        assert days is not None and days > 3000

    def test_account_age_days_none_for_unparseable_input(self):
        assert _account_age_days(None) is None
        assert _account_age_days("") is None
        assert _account_age_days("not a date") is None

    def test_channel_age_days_parses_iso8601(self):
        days = _channel_age_days("2015-03-12T10:00:00Z")
        assert days is not None and days > 3000

    def test_channel_age_days_none_for_unparseable_input(self):
        assert _channel_age_days(None) is None
        assert _channel_age_days("not a timestamp") is None

    def test_parse_karma_strips_commas(self):
        assert _parse_karma("12,345") == 12345

    def test_parse_karma_plain_digits(self):
        assert _parse_karma("2000") == 2000

    def test_parse_karma_none_for_no_digits(self):
        assert _parse_karma(None) is None
        assert _parse_karma("") is None
        assert _parse_karma("n/a") is None

    def test_hash_author_matches_reddit_and_youtube_collectors(self):
        """MUST match reddit_loader._hash_author / youtube_loader._hash_author
        exactly -- see the module docstring on why a mismatch here would
        silently never join to anything."""
        from src.collect.reddit_loader import _hash_author as reddit_hash
        from src.collect.youtube_loader import _hash_author as youtube_hash

        assert _hash_author("some_user") == reddit_hash("some_user")
        assert _hash_author("UC12345") == youtube_hash("UC12345")


class TestGetRedditProfile:
    def test_deleted_author_returns_none_without_any_call(self):
        with patch("src.collect.author_profiles._run_reddit_user") as mock_run:
            assert get_reddit_profile("[deleted]") is None
            assert get_reddit_profile(None) is None
        mock_run.assert_not_called()

    def test_fetch_returns_parsed_profile(self):
        with patch("src.collect.author_profiles._run_reddit_user",
                   return_value={"Account Created": "2020-01-01", "Total Karma": "500"}):
            result = get_reddit_profile("new_user")
        assert result["author_karma"] == 500
        assert result["account_age_days"] is not None

    def test_failed_lookup_degrades_to_none_without_raising(self):
        with patch("src.collect.author_profiles._run_reddit_user",
                   side_effect=OpenCliError("dead session")):
            result = get_reddit_profile("some_user")
        assert result is None


class TestGetYoutubeProfiles:
    def test_channels_are_fetched_in_one_batch(self):
        client = MagicMock()
        client.channels().list().execute.return_value = {
            "items": [{"id": "UC2", "snippet": {"publishedAt": "2018-06-01T00:00:00Z"}}]
        }

        result = get_youtube_profiles(["UC2"], client=client)

        assert "UC2" in result
        assert result["UC2"]["account_age_days"] is not None

    def test_api_failure_degrades_to_empty_without_raising(self):
        client = MagicMock()
        client.channels().list().execute.side_effect = RuntimeError("quota exceeded")

        result = get_youtube_profiles(["UC3"], client=client)

        assert result == {}

    def test_empty_input_returns_empty_without_calling_the_client(self):
        client = MagicMock()
        assert get_youtube_profiles([], client=client) == {}
        client.channels.assert_not_called()


class TestCap:
    def test_max_author_lookups_per_pass_is_a_small_positive_number(self):
        """Pinned so a future change to this constant is a deliberate edit,
        not an accidental one -- see module docstring on why Reddit's
        per-author opencli call needs a per-pass cap at all."""
        assert 0 < MAX_AUTHOR_LOOKUPS_PER_PASS <= 25
