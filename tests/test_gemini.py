"""
src/intelligence/gemini.py -- the shared JSON-generation client, its
per-provider retry/timeout contract, and the four-provider fallback chain
added 2026-09-15 (Gemini -> Groq -> Claude Haiku -> OpenAI).

Mocks requests.post and time.sleep directly (each raw-HTTP provider's own
`import requests` / `import time` are local, but those names still resolve
through the same sys.modules entries these patches target) so these tests
run instantly regardless of _TIMEOUT_S or _RETRY_DELAY_S's real values.
Claude goes through `_claude_client` instead (the `anthropic` SDK doesn't
use `requests`), monkeypatched to a fake client rather than reaching into
the `anthropic` package's own internals.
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
def only_gemini_configured(monkeypatch):
    """The default for every test in this file: Gemini has a key, nothing
    else does -- so a Gemini failure falls through the other three
    immediately (no key, no network) and the chain's own aggregate-failure
    behaviour is exercised without a real Groq/Claude/OpenAI call. Tests
    that want a specific backup to succeed override its key/call locally."""
    monkeypatch.setattr(gemini, "api_key", lambda: "fake-key")
    monkeypatch.setattr(gemini, "_groq_api_key", lambda: None)
    monkeypatch.setattr(gemini, "_anthropic_api_key", lambda: None)
    monkeypatch.setattr(gemini, "_openai_api_key", lambda: None)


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

    def test_two_consecutive_5xx_falls_through_to_the_next_provider(self):
        """Gemini alone still retries once and then gives up -- but now that
        failure falls through the chain instead of raising directly. With
        nothing else configured (the default fixture), the chain raises a
        RuntimeError naming every provider, not Gemini's own HTTPError."""
        with patch("requests.post", side_effect=[_response(503), _response(503)]) as post, \
             patch("time.sleep"):
            with pytest.raises(RuntimeError, match="Gemini.*Groq.*Claude.*OpenAI"):
                gemini.generate_json("sys", "user")
        assert post.call_count == 2  # both from Gemini; Groq/OpenAI never reach the network

    def test_two_consecutive_timeouts_falls_through_to_the_next_provider(self):
        with patch("requests.post",
                   side_effect=[requests.exceptions.Timeout(), requests.exceptions.Timeout()]) as post, \
             patch("time.sleep"):
            with pytest.raises(RuntimeError):
                gemini.generate_json("sys", "user")
        assert post.call_count == 2


class TestNoRetryOnClientError:
    """
    A 429 (quota) or 401 (bad key) describes something an immediate retry
    cannot fix -- retrying just doubles the wasted time on an error that
    will recur identically. Only 5xx and Timeout are worth a second try;
    everything else should move straight to the next provider.
    """

    def test_429_quota_error_moves_on_with_no_retry(self):
        with patch("requests.post", return_value=_response(429)) as post, \
             patch("time.sleep") as sleep:
            with pytest.raises(RuntimeError):
                gemini.generate_json("sys", "user")
        assert post.call_count == 1
        sleep.assert_not_called()

    def test_401_auth_error_moves_on_with_no_retry(self):
        with patch("requests.post", return_value=_response(401)) as post:
            with pytest.raises(RuntimeError):
                gemini.generate_json("sys", "user")
        assert post.call_count == 1


class TestNoKeyConfigured:
    def test_no_provider_configured_raises_without_ever_calling_the_network(self, monkeypatch):
        monkeypatch.setattr(gemini, "api_key", lambda: None)
        with patch("requests.post") as post:
            with pytest.raises(RuntimeError):
                gemini.generate_json("sys", "user")
        post.assert_not_called()


class TestFallbackChain:
    """The behaviour the whole chain exists for: when Gemini fails (quota,
    outage, no key), a configured backup is used instead, and the caller
    sees the exact same return shape either way."""

    def test_gemini_quota_error_falls_through_to_groq(self, monkeypatch):
        monkeypatch.setattr(gemini, "_groq_api_key", lambda: "groq-key")
        with patch("requests.post", side_effect=[
            _response(429),  # Gemini: quota, no retry
            _response(200, {"choices": [{"message": {"content": '{"answer": "from groq"}'}}]}),
        ]) as post:
            out = gemini.generate_json("sys", "user")
        assert out == {"answer": "from groq"}
        assert post.call_count == 2
        assert post.call_args_list[1].args[0] == gemini._GROQ_ENDPOINT

    def test_groq_and_claude_down_falls_through_to_openai(self, monkeypatch):
        monkeypatch.setattr(gemini, "_groq_api_key", lambda: "groq-key")
        monkeypatch.setattr(gemini, "_anthropic_api_key", lambda: "claude-key")
        monkeypatch.setattr(gemini, "_openai_api_key", lambda: "openai-key")
        monkeypatch.setattr(gemini, "_claude_client",
                            lambda key: MagicMock(messages=MagicMock(
                                create=MagicMock(side_effect=RuntimeError("claude down")))))
        with patch("requests.post", side_effect=[
            _response(429),  # Gemini
            _response(500), _response(500),  # Groq: two attempts, still failing
            _response(200, {"choices": [{"message": {"content": '{"answer": "from openai"}'}}]}),
        ]):
            out = gemini.generate_json("sys", "user")
        assert out == {"answer": "from openai"}

    def test_no_provider_at_all_raises_naming_every_provider(self, monkeypatch):
        monkeypatch.setattr(gemini, "api_key", lambda: None)
        with pytest.raises(RuntimeError) as exc_info:
            gemini.generate_json("sys", "user")
        msg = str(exc_info.value)
        for name in ("Gemini", "Groq", "Claude", "OpenAI"):
            assert name in msg


class TestGroqProvider:
    def test_no_key_raises_without_a_network_call(self, monkeypatch):
        monkeypatch.setattr(gemini, "_groq_api_key", lambda: None)
        with patch("requests.post") as post:
            with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
                gemini._call_groq("sys", "user")
        post.assert_not_called()

    def test_parses_the_chat_completion_shape(self, monkeypatch):
        monkeypatch.setattr(gemini, "_groq_api_key", lambda: "fake-key")
        body = {"choices": [{"message": {"content": '{"answer": "hi"}'}}]}
        with patch("requests.post", return_value=_response(200, body)) as post:
            out = gemini._call_groq("sys", "user")
        assert out == {"answer": "hi"}
        assert post.call_args.args[0] == gemini._GROQ_ENDPOINT
        assert post.call_args.kwargs["json"]["response_format"] == {"type": "json_object"}

    def test_a_code_fenced_reply_is_still_parsed(self, monkeypatch):
        monkeypatch.setattr(gemini, "_groq_api_key", lambda: "fake-key")
        body = {"choices": [{"message": {"content": '```json\n{"answer": "hi"}\n```'}}]}
        with patch("requests.post", return_value=_response(200, body)):
            assert gemini._call_groq("sys", "user") == {"answer": "hi"}


class TestOpenAiProvider:
    def test_no_key_raises_without_a_network_call(self, monkeypatch):
        monkeypatch.setattr(gemini, "_openai_api_key", lambda: None)
        with patch("requests.post") as post:
            with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
                gemini._call_openai("sys", "user")
        post.assert_not_called()

    def test_parses_the_chat_completion_shape(self, monkeypatch):
        monkeypatch.setattr(gemini, "_openai_api_key", lambda: "fake-key")
        body = {"choices": [{"message": {"content": '{"answer": "hi"}'}}]}
        with patch("requests.post", return_value=_response(200, body)) as post:
            out = gemini._call_openai("sys", "user")
        assert out == {"answer": "hi"}
        assert post.call_args.args[0] == gemini._OPENAI_ENDPOINT


class TestClaudeProvider:
    def _client(self, text):
        block = MagicMock(type="text", text=text)
        return MagicMock(messages=MagicMock(create=MagicMock(
            return_value=MagicMock(content=[block]))))

    def test_no_key_raises_without_building_a_client(self, monkeypatch):
        monkeypatch.setattr(gemini, "_anthropic_api_key", lambda: None)
        with patch.object(gemini, "_claude_client") as client_factory:
            with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
                gemini._call_claude("sys", "user")
        client_factory.assert_not_called()

    def test_parses_a_plain_json_reply(self, monkeypatch):
        monkeypatch.setattr(gemini, "_anthropic_api_key", lambda: "fake-key")
        monkeypatch.setattr(gemini, "_claude_client", lambda key: self._client('{"answer": "hi"}'))
        assert gemini._call_claude("sys", "user") == {"answer": "hi"}

    def test_a_code_fenced_reply_is_still_parsed(self, monkeypatch):
        """Seen from Claude specifically, never from Gemini's JSON mode --
        the whole reason _strip_code_fence exists."""
        monkeypatch.setattr(gemini, "_anthropic_api_key", lambda: "fake-key")
        fenced = '```json\n{"answer": "hi"}\n```'
        monkeypatch.setattr(gemini, "_claude_client", lambda key: self._client(fenced))
        assert gemini._call_claude("sys", "user") == {"answer": "hi"}

    def test_no_text_block_raises(self, monkeypatch):
        monkeypatch.setattr(gemini, "_anthropic_api_key", lambda: "fake-key")
        client = MagicMock(messages=MagicMock(create=MagicMock(
            return_value=MagicMock(content=[]))))
        monkeypatch.setattr(gemini, "_claude_client", lambda key: client)
        with pytest.raises(RuntimeError):
            gemini._call_claude("sys", "user")
