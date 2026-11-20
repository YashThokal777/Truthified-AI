"""
Shared JSON-generation client for every AI-generated feature in this
project (the review summary, the spec/compatibility fallback, RAG chat
generation, and the chatbot) -- a system prompt, a user prompt, a JSON
object back. Lives here once rather than being reimplemented per feature
and drifting on retries, timeouts, or the JSON-mode config.

ADDED 2026-09-15: a FALLBACK CHAIN across four providers, requested
directly after Gemini's free-tier daily quota ran out mid-demo and every
AI feature silently degraded to its template/no-AI behaviour at once.
`generate_json` now tries, in order, Gemini -> Groq -> Claude Haiku 4.5 ->
OpenAI, and returns the first one that produces a valid JSON object. Only
one needs to be configured for AI features to work at all; more configured
keys just means more headroom before every feature falls back to its own
non-AI behaviour (a template answer, a plain review-count summary, the
listing/review-excerpt fallback in chat, ...) -- see each feature's own
"NEVER RAISES" contract for what that degraded behaviour looks like.

This module keeps the name `gemini.py` (not `llm.py` or `providers.py`)
because renaming it would touch every caller's `from src.intelligence.gemini
import ...` and every test that patches `src.intelligence.<caller>.api_key`/
`generate_json` (those names are RE-EXPORTED via that import, so tests patch
them at the CALLER's module, not here) -- purely cosmetic churn for zero
behaviour change. `api_key()` / `MODEL_NAME` keep their original, narrower
meaning (Gemini's own key/model) for exactly that reason: nothing outside
this file needs to change to get the fallback chain, including every
existing test that mocks `generate_json` wholesale (those tests exercise
the CALLER's handling of a success/failure, never this module's internals,
so they are unaffected by what happens inside `generate_json`).

WHICH MODEL ANSWERED (fixed 2026-09-27): callers gate on `any_api_key()`
(any of the four keys), not `api_key()` (Gemini's alone) -- before, a
Groq-only setup skipped the chain entirely for the summary, the chat and
the spec answers. And `generate_json` still returns exactly the model's
parsed JSON, nothing added (pinned by tests/test_gemini.py); the provider
that answered is recorded per thread and read back with
`consume_model_used()`, so a card no longer says "gemini-3.5-flash-lite"
when Groq wrote it.

`load_env` is reused from src.collect.youtube_loader rather than
reimplemented: python-dotenv is a declared dependency but nothing calls
load_dotenv() by default (see that module's docstring, which names
DATABASE_URL as having "the same problem") -- so a correctly-filled .env
still produces "key not configured" unless something calls it first.

Each provider's own call function RAISES on failure rather than swallowing
it -- callers already have their own never-crash boundary (the same one
every external call in this project uses -- opencli, the YouTube Data API,
the old anthropic client) and want the real exception text to report as
their own `reason` field. `generate_json` itself raises only once every
provider in the chain has failed, aggregating each one's reason.
"""

from __future__ import annotations

import json
import os
import re
import threading
from typing import Callable, Optional

from src.collect.youtube_loader import load_env

# Pinned, not "gemini-flash-latest" -- that alias silently started resolving
# to gemini-3.7-flash, whose free tier is 20 requests/DAY for the whole app
# (confirmed live: a 429 naming
# generate_content_free_tier_requests limit=20). gemini-3.5-flash-lite is a
# Lite-tier model, which free-tier Gemini has historically quoted the most
# generous daily cap of any tier, and a versioned name so a future Google
# promotion cannot repeat this silently -- it has to be a deliberate bump
# here instead.
MODEL_NAME = "gemini-3.5-flash-lite"
_ENDPOINT = (
    f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL_NAME}:generateContent"
)
# CORRECTION, 2026-09-22: the "1-2s" figure above no longer holds for
# gemini-3.5-flash-lite -- verified live, a trivial "say hi" prompt now
# takes 8-15s even at generationConfig.thinkingConfig.thinkingLevel=LOW,
# because this model runs an extended "thinking" pass before answering
# (visible as a non-empty `thoughtSignature` on every response) that this
# module does not request and cannot fully disable (thinkingBudget=0 and
# thinkingLevel=NONE both return 400 INVALID_ARGUMENT for this model).
# 12s meant a call that was actually going to succeed in ~13-15s got
# killed and reported as a provider failure instead. 25s is generous
# headroom over the observed worst case (15.2s) without making a genuinely
# hung request expensive to wait out. The three backup providers below
# share this same timeout/retry shape -- one HTTP round trip, one retry on
# a 5xx or a timeout, none on anything else -- for the same reason, not
# because any of them were separately measured this slow.
_TIMEOUT_S = 25
# ONE retry, and only for failures that are plausibly transient (a 5xx from
# the provider's own servers, or the request timing out outright) -- never
# for a 4xx: 429 (quota) won't be fixed by an immediate retry, and retrying
# a 401/400 just doubles the wasted time on an error that will recur
# identically -- it should instead fall through to the next provider below.
_RETRY_DELAY_S = 1.0

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def api_key() -> Optional[str]:
    load_env()
    return os.environ.get("GEMINI_API_KEY") or None


def any_api_key() -> Optional[str]:
    """The first configured key of the four providers, or None. What every
    AI feature gates on -- generate_json tries them all."""
    return api_key() or _groq_api_key() or _anthropic_api_key() or _openai_api_key()


def _groq_api_key() -> Optional[str]:
    load_env()
    return os.environ.get("GROQ_API_KEY") or None


def _anthropic_api_key() -> Optional[str]:
    load_env()
    return os.environ.get("ANTHROPIC_API_KEY") or None


def _openai_api_key() -> Optional[str]:
    load_env()
    return os.environ.get("OPENAI_API_KEY") or None


def _strip_code_fence(text: str) -> str:
    """Some models wrap JSON in a ```json ... ``` fence despite being asked
    not to (seen live from Claude, never from Gemini's JSON mode) -- stripped
    defensively rather than trusted away by prompt wording alone."""
    return _CODE_FENCE_RE.sub("", text.strip()).strip()


def _post_json_with_retry(url: str, headers: dict, payload: dict) -> dict:
    """POST -> parsed JSON body, shared by every raw-HTTP provider below
    (Gemini, Groq, OpenAI -- Claude goes through the `anthropic` SDK
    instead, which has its own retry handling). One retry, after
    _RETRY_DELAY_S, on a request timeout or a 5xx response; a 4xx raises
    immediately -- see _RETRY_DELAY_S's own comment for why."""
    import time

    import requests

    for attempt in (1, 2):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=_TIMEOUT_S)
        except requests.exceptions.Timeout:
            if attempt == 1:
                time.sleep(_RETRY_DELAY_S)
                continue
            raise
        if resp.status_code >= 500 and attempt == 1:
            time.sleep(_RETRY_DELAY_S)
            continue
        resp.raise_for_status()
        return resp.json()
    raise AssertionError("unreachable: the loop above always returns or raises")


def _call_gemini(system_prompt: str, user_prompt: str) -> dict:
    """The original, single-provider Gemini call -- unchanged behaviour,
    just factored out so `generate_json` can try it as one link in the
    chain. Raises RuntimeError immediately if GEMINI_API_KEY is unset,
    without any network call (tests/test_gemini.py pins this)."""
    key = api_key()
    if not key:
        raise RuntimeError("GEMINI_API_KEY is not configured.")
    payload = {
        "contents": [{"parts": [{"text": user_prompt}]}],
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "generationConfig": {"responseMimeType": "application/json"},
    }
    headers = {"Content-Type": "application/json", "X-goog-api-key": key}
    body = _post_json_with_retry(_ENDPOINT, headers, payload)
    text = body["candidates"][0]["content"]["parts"][0]["text"]
    return json.loads(text)


# Groq's Chat Completions endpoint is OpenAI-compatible, so no dedicated SDK
# is needed -- same "talk to the REST API directly" choice this module
# already made for Gemini. json_object mode is supported by every current
# Groq-hosted instruct model; llama-3.3-70b-versatile is used for its JSON
# reliability on a structured-extraction task like this one, not for
# conversational quality. Verify in Groq's console (console.groq.com) that
# this model id is still live before relying on it -- hosted model
# lineups on Groq change on their own schedule, not this project's.
GROQ_MODEL = "llama-3.3-70b-versatile"
_GROQ_ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"


def _call_groq(system_prompt: str, user_prompt: str) -> dict:
    key = _groq_api_key()
    if not key:
        raise RuntimeError("GROQ_API_KEY is not configured.")
    payload = {
        "model": GROQ_MODEL,
        "messages": [{"role": "system", "content": system_prompt},
                     {"role": "user", "content": user_prompt}],
        "response_format": {"type": "json_object"},
    }
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}
    body = _post_json_with_retry(_GROQ_ENDPOINT, headers, payload)
    text = body["choices"][0]["message"]["content"]
    return json.loads(_strip_code_fence(text))


# Pinned per this session's own environment guidance on the current Haiku
# id (2026-09-15) -- Claude Haiku 4.5 is the cheapest current Claude model
# with strong JSON-following behaviour, and `anthropic` is already an
# installed dependency (see requirements.txt). Uses the plain
# `client.messages.create` call shape stable across SDK versions, not any
# newer beta feature (adaptive thinking, structured outputs, effort) --
# this project's installed SDK version may predate those.
CLAUDE_MODEL = "claude-haiku-4-5-20251001"
_CLAUDE_MAX_TOKENS = 2048


def _claude_client(key: str):
    """Its own function so tests can monkeypatch the client instead of
    reaching into the `anthropic` package -- one fresh client per call,
    since this is a rarely-used fallback path, not a hot one."""
    import anthropic

    return anthropic.Anthropic(api_key=key)


def _call_claude(system_prompt: str, user_prompt: str) -> dict:
    key = _anthropic_api_key()
    if not key:
        raise RuntimeError("ANTHROPIC_API_KEY is not configured.")
    client = _claude_client(key)
    response = client.messages.create(
        model=CLAUDE_MODEL, max_tokens=_CLAUDE_MAX_TOKENS,
        system=system_prompt + "\n\nRespond with the JSON object only -- no "
                               "markdown code fence, no text before or after it.",
        messages=[{"role": "user", "content": user_prompt}],
    )
    text = next((b.text for b in response.content if getattr(b, "type", None) == "text"), None)
    if not text:
        raise RuntimeError("Claude returned no text content.")
    return json.loads(_strip_code_fence(text))


# Same "no dedicated SDK, plain REST" choice as Groq -- an `openai` package
# dependency would exist for this one fallback call alone. Verify in
# platform.openai.com/docs/models that this is still the cheapest current
# small model before relying on it; OpenAI's small-model lineup has moved
# on its own schedule independent of this project (this project's own
# training data predates 2026-09).
OPENAI_MODEL = "gpt-4o-mini"
_OPENAI_ENDPOINT = "https://api.openai.com/v1/chat/completions"


def _call_openai(system_prompt: str, user_prompt: str) -> dict:
    key = _openai_api_key()
    if not key:
        raise RuntimeError("OPENAI_API_KEY is not configured.")
    payload = {
        "model": OPENAI_MODEL,
        "messages": [{"role": "system", "content": system_prompt},
                     {"role": "user", "content": user_prompt}],
        "response_format": {"type": "json_object"},
    }
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}
    body = _post_json_with_retry(_OPENAI_ENDPOINT, headers, payload)
    text = body["choices"][0]["message"]["content"]
    return json.loads(_strip_code_fence(text))


# Try order: Gemini first (this project's original, still-free provider),
# then Groq (also has a meaningful free tier, so a quota-exhausted Gemini
# doesn't necessarily start costing money), then Claude Haiku (cheap, and
# the SDK is already installed), then OpenAI last. Reorder this tuple to
# change the chain -- nothing else references the order.
_PROVIDERS: tuple[tuple[str, Callable[[str, str], dict]], ...] = (
    ("Gemini", _call_gemini),
    ("Groq", _call_groq),
    ("Claude", _call_claude),
    ("OpenAI", _call_openai),
)


_PROVIDER_MODEL = {"Gemini": MODEL_NAME, "Groq": GROQ_MODEL,
                   "Claude": CLAUDE_MODEL, "OpenAI": OPENAI_MODEL}
_USED = threading.local()


def consume_model_used(default: Optional[str] = MODEL_NAME) -> Optional[str]:
    """The model behind this thread's last successful generate_json call,
    then forgotten; `default` when there is none (e.g. generate_json was
    replaced by a test double)."""
    model = getattr(_USED, "model", None)
    _USED.model = None
    return model or default


def generate_json(system_prompt: str, user_prompt: str) -> dict:
    """
    Try each provider in `_PROVIDERS`, in order; return the first one that
    returns a valid JSON object. Every caller's contract is unchanged: the
    return value IS the model's parsed JSON, nothing added -- so a caller
    written before this fallback chain existed (checking `parsed.get("x")`
    directly) needs no changes to benefit from it.

    Raises RuntimeError only once EVERY provider has failed (not configured,
    or a real call failure) -- its message names each provider and its own
    reason, so a caller's `except Exception as e: reason = str(e)` still
    surfaces something a person can act on ("add a GROQ_API_KEY", not just
    "something went wrong"). A provider that isn't configured costs nothing
    but the time to check its own env var -- no network call is made for it.
    """
    reasons = []
    _USED.model = None
    for name, call in _PROVIDERS:
        try:
            parsed = call(system_prompt, user_prompt)
            _USED.model = _PROVIDER_MODEL.get(name)
            return parsed
        except Exception as e:  # noqa: BLE001 -- try the next provider
            reasons.append(f"{name}: {type(e).__name__}: {e}")
    raise RuntimeError("Every AI provider failed or is unconfigured -- "
                       + " | ".join(reasons))
