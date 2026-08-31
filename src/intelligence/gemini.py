"""
Thin, shared wrapper around the Gemini REST API (generateContent).

Both llm_summary.py (the AI review summary card) and src/rag/retrieve.py
(chat generation) need the same thing -- a system prompt, a user prompt, and
a JSON object back -- so it lives here once rather than being reimplemented
twice and drifting on retries, timeouts, or the JSON-mode config.

`load_env` is reused from src.collect.youtube_loader rather than
reimplemented: python-dotenv is a declared dependency but nothing calls
load_dotenv() by default (see that module's docstring, which names
DATABASE_URL as having "the same problem") -- so a correctly-filled .env
still produces "key not configured" unless something calls it first.

Raises on failure rather than swallowing it: callers already have their own
never-crash boundary (the same one every external call in this project uses
-- opencli, the YouTube Data API, the old anthropic client) and want the
real exception text to report as their own `reason` field.
"""

from __future__ import annotations

import json
import os
from typing import Optional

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
# Verified live: a real call to this model normally completes in 1-2s.
# 30s meant one momentary Gemini-side hiccup could make a single chat
# message hang for up to half a minute before silently degrading to the
# template answer -- reproduced live as a 503 that resolved on its own
# within seconds. 12s is generous headroom over the real success case
# without making a transient failure that expensive to wait out.
_TIMEOUT_S = 12
# ONE retry, and only for failures that are plausibly transient (a 5xx from
# Gemini's own servers, or the request timing out outright) -- never for a
# 4xx: 429 (quota) won't be fixed by an immediate retry, and retrying a 401/
# 400 just doubles the wasted time on an error that will recur identically.
_RETRY_DELAY_S = 1.0


def api_key() -> Optional[str]:
    load_env()
    return os.environ.get("GEMINI_API_KEY") or None


def generate_json(system_prompt: str, user_prompt: str) -> dict:
    """POST to Gemini, asking for a JSON object back. Raises on any failure
    (no key, network error, non-2xx, malformed JSON) -- see module docstring
    for why that's the caller's job to catch, not this function's.

    Retries ONCE, after _RETRY_DELAY_S, on a request timeout or a 5xx
    response -- see _TIMEOUT_S's own comment for the live 503 this is a
    direct response to. A 4xx (bad key, quota) is raised immediately: it
    describes something an instant retry cannot fix.
    """
    import time

    import requests

    key = api_key()
    if not key:
        raise RuntimeError("GEMINI_API_KEY is not configured.")
    payload = {
        "contents": [{"parts": [{"text": user_prompt}]}],
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "generationConfig": {"responseMimeType": "application/json"},
    }
    headers = {"Content-Type": "application/json", "X-goog-api-key": key}

    for attempt in (1, 2):
        try:
            resp = requests.post(_ENDPOINT, headers=headers, json=payload,
                                  timeout=_TIMEOUT_S)
        except requests.exceptions.Timeout:
            if attempt == 1:
                time.sleep(_RETRY_DELAY_S)
                continue
            raise
        if resp.status_code >= 500 and attempt == 1:
            time.sleep(_RETRY_DELAY_S)
            continue
        resp.raise_for_status()
        text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
        return json.loads(text)
