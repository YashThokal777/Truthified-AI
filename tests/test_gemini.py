"""
generate_json's retry/timeout contract -- a regression suite for a real bug,
verified live: a single transient 503 from Gemini's own servers made one
chat message hang for ~30s (the old _TIMEOUT_S) before silently degrading to
the template answer, with no attempt to recover. See gemini.py's own
_TIMEOUT_S comment for the live reproduction.

Mocks requests.post and time.sleep directly (generate_json's own `import
requests` / `import time` are local, but those names still resolve through
the same sys.modules entries these patches target) so these tests run
instantly regardless of _TIMEOUT_S or _RETRY_DELAY_S's real values.
"""

from unittest.mock import MagicMock, patch

import pytest

requests = pytest.importorskip("requests")

from src.intelligence import gemini  # noqa: E402


def _response(status_code, body=None):
    resp = MagicMock()
    resp.status_code = status_code
    if status_code >= 400:
        resp.raise_for_status.side_effect = requests.HTTPError(f"{status_code} error", response=resp)
    else:
        resp.raise_for_status.side_effect = None
    resp.json.return_value = body or {
        "candidates": [{"content": {"parts": [{"text": '{"answer": "ok"}'}]}}]
    }
    return resp


@pytest.fixture(autouse=True)
def fake_key(monkeypatch):
    monkeypatch.setattr(gemini, "api_key", lambda: "fake-key")


class TestNoRetryNeeded:
    def test_success_on_first_try_makes_exactly_one_call(self):
        with patch("requests.post", return_value=_response(200)) as post:
            out = gemini.generate_json("sys", "user")
        assert out == {"answer": "ok"}
        assert post.call_count == 1


class TestRetriesOnTransientFailure:
    def test_a_5xx_then_success_recovers_within_one_retry(self):
        with patch("requests.post", side_effect=[_response(503), _response(200)]) as post, \
             patch("time.sleep") as sleep:
            out = gemini.generate_json("sys", "user")
        assert out == {"answer": "ok"}
        assert post.call_count == 2
        sleep.assert_called_once()

    def test_a_timeout_then_success_recovers_within_one_retry(self):
        with patch("requests.post",
                   side_effect=[requests.exceptions.Timeout(), _response(200)]) as post, \
             patch("time.sleep") as sleep:
            out = gemini.generate_json("sys", "user")
        assert out == {"answer": "ok"}
        assert post.call_count == 2
        sleep.assert_called_once()

    def test_two_consecutive_5xx_raises_after_exactly_two_attempts(self):
        with patch("requests.post", side_effect=[_response(503), _response(503)]) as post, \
             patch("time.sleep"):
            with pytest.raises(requests.HTTPError):
                gemini.generate_json("sys", "user")
        assert post.call_count == 2

    def test_two_consecutive_timeouts_raises_after_exactly_two_attempts(self):
        with patch("requests.post",
                   side_effect=[requests.exceptions.Timeout(), requests.exceptions.Timeout()]) as post, \
             patch("time.sleep"):
            with pytest.raises(requests.exceptions.Timeout):
                gemini.generate_json("sys", "user")
        assert post.call_count == 2


class TestNoRetryOnClientError:
    """
    A 429 (quota) or 401 (bad key) describes something an immediate retry
    cannot fix -- retrying just doubles the wasted time on an error that
    will recur identically. Only 5xx and Timeout are worth a second try.
    """

    def test_429_quota_error_raises_immediately_with_no_retry(self):
        with patch("requests.post", return_value=_response(429)) as post, \
             patch("time.sleep") as sleep:
            with pytest.raises(requests.HTTPError):
                gemini.generate_json("sys", "user")
        assert post.call_count == 1
        sleep.assert_not_called()

    def test_401_auth_error_raises_immediately_with_no_retry(self):
        with patch("requests.post", return_value=_response(401)) as post:
            with pytest.raises(requests.HTTPError):
                gemini.generate_json("sys", "user")
        assert post.call_count == 1


class TestNoKeyConfigured:
    def test_raises_without_ever_calling_the_network(self, monkeypatch):
        monkeypatch.setattr(gemini, "api_key", lambda: None)
        with patch("requests.post") as post:
            with pytest.raises(RuntimeError):
                gemini.generate_json("sys", "user")
        post.assert_not_called()
