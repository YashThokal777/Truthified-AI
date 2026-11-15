"""
Per-author profile lookup: Reddit account age/karma, YouTube channel age.

WHY THIS EXISTS
    src.intelligence.credibility's f2 rubric was already fully built to
    consume these two signals and had nothing populating them:
    `_reddit_signals` reads `account_age_days` (weight 0.35) and
    `author_karma` (weight 0.35) -- its own comment says they were "unused
    while Reddit is deferred but kept so the collector can switch on
    without a second implementation appearing elsewhere." Reddit stopped
    being deferred long before anything closed that gap. `_youtube_signals`
    reads only `like_count` (weight 0.30); the project's own spec allocates
    channel age 0.50 -- the single largest YouTube credibility signal --
    and that module's docstring already names why it's missing: "needs a
    channels.list call the collector does not make."

    Both are the same shape as a bug this project already hit once:
    `like_count` was declared on OpinionUnit and read by credibility.py, but
    missing from the opinion_units DB table, so every YouTube author scored
    exactly the neutral prior until the column was added
    (OpinionUnitRecord's own comment records the incident -- a real 50.7-
    vs-49.3 divergence). This module is what closes the same class of gap
    for account age and karma.

WHY NO CACHE
    Every assessment re-collects live and holds nothing between requests
    (see demo.collect_live_units) -- there is no "repeat view of the same
    product" for a per-author cache to pay off on, so a lookup simply runs
    every time a unit's author needs a signal. MAX_AUTHOR_LOOKUPS_PER_PASS
    still caps the Reddit side (below) since the throttled cost is real
    regardless of caching.

WHY THE CAP ON REDDIT LOOKUPS, AND NOT ON YOUTUBE'S
    `opencli reddit user <username>` is a throttled browser-session call,
    one per DISTINCT AUTHOR, confirmed live to return `Account Created` /
    `Post Karma` / `Comment Karma` / `Total Karma` as JSON. A product with
    20 distinct Reddit commenters would add ~20 throttled calls to its
    collection if this ran unbounded -- a second real latency cost stacked
    on top of collection itself. MAX_AUTHOR_LOOKUPS_PER_PASS caps how many
    authors get profiled in one pass, the same capping instinct this
    project applies everywhere else expensive per-item work happens
    (REVIEW_LIMIT, MAX_VIDEOS_PER_PRODUCT, ...) -- an author beyond the cap
    simply gets no signal this pass, the same "absence of evidence"
    fallback credibility.py already handles. YouTube's channels.list is
    batched (50 ids/call) with no comparable per-call cost, so it has no cap.

NEVER RAISES. A dead OpenCLI session, a suspended/deleted Reddit account, a
    YouTube quota error -- every failure degrades to "no profile for this
    author," never a crash. Matches reddit_live.py / youtube_live.py's own
    contract: a live page view must still render whatever evidence it has.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import subprocess

from src.collect.bridge_lock import OPENCLI_WINDOW_ARGS
import time
from datetime import datetime, timezone
from typing import Optional

logger = logging.getLogger(__name__)

MAX_AUTHOR_LOOKUPS_PER_PASS = 10  # reddit only -- see module docstring

REQUEST_SLEEP = 2.0
CLI_TIMEOUT = 60

_OPENCLI = shutil.which("opencli")
_CMD_METACHARS = re.compile(r"[&|<>^\"%\r\n\t\x00]+")


class OpenCliError(RuntimeError):
    """opencli failed, timed out, or returned something unparseable."""


def _safe_arg(arg: str) -> str:
    return " ".join(_CMD_METACHARS.sub(" ", str(arg)).split())


def _hash_author(raw: Optional[str]) -> str:
    """MUST match reddit_loader._hash_author / youtube_loader._hash_author
    exactly -- a different formula here would key a different author_hash
    than the one already sitting on the unit, and a future author-keyed
    feature would silently never join to anything. Kept as a public,
    tested contract even though nothing in this module calls it internally
    any more (there is no cache left to key)."""
    return hashlib.sha256((raw or "unknown").encode("utf-8")).hexdigest()


# --------------------------------------------------------------------- reddit

def _run_reddit_user(username: str) -> dict:
    if _OPENCLI is None:
        raise OpenCliError(
            "opencli not found on PATH. Install: agent-reach install --system "
            "--channels reddit\nThen connect the browser extension; verify "
            "with `opencli doctor`."
        )
    cmd = [_OPENCLI, "reddit", "user", _safe_arg(username), "-f", "json", *OPENCLI_WINDOW_ARGS]
    try:
        proc = subprocess.run(
            cmd, capture_output=True, timeout=CLI_TIMEOUT, shell=False,
            encoding="utf-8", errors="replace",
        )
    except FileNotFoundError as e:
        raise OpenCliError(f"could not execute {_OPENCLI!r}: {e}")
    except subprocess.TimeoutExpired:
        raise OpenCliError(f"opencli timed out after {CLI_TIMEOUT}s: reddit user {username}")
    finally:
        time.sleep(REQUEST_SLEEP)

    if proc.returncode != 0:
        raise OpenCliError(f"opencli failed (reddit user {username}): "
                           f"{proc.stderr.strip()[:400]}")
    try:
        rows = json.loads(proc.stdout)
    except json.JSONDecodeError as e:
        raise OpenCliError(f"could not parse opencli output as JSON: {e}")
    # Confirmed live: `field`/`value` rows, e.g.
    # [{"field": "Account Created", "value": "2012-01-05"}, ...]
    if isinstance(rows, list):
        return {r.get("field"): r.get("value") for r in rows if isinstance(r, dict)}
    return rows if isinstance(rows, dict) else {}


_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _account_age_days(created_str: Optional[str]) -> Optional[int]:
    """'2012-01-05' -> days since, against now. None for anything that
    doesn't parse -- never a guessed age."""
    if not created_str or not _DATE_RE.match(created_str.strip()):
        return None
    try:
        created = datetime.strptime(created_str.strip(), "%Y-%m-%d").replace(tzinfo=timezone.utc)
    except ValueError:
        return None
    days = (datetime.now(timezone.utc) - created).days
    return days if days >= 0 else None


def _parse_karma(karma_str: Optional[str]) -> Optional[int]:
    """'2,000' / '2000' -> 2000. None for anything with no digits at all."""
    if not karma_str:
        return None
    digits = re.sub(r"[^\d]", "", str(karma_str))
    return int(digits) if digits else None


def get_reddit_profile(username: Optional[str]) -> Optional[dict]:
    """
    {"account_age_days": int|None, "author_karma": int|None} for one Reddit
    user. None only if nothing could be determined at all (dead session,
    deleted/suspended account, opencli not installed) -- treat exactly like
    credibility.py already treats a missing signal: absence of evidence, not
    evidence of anything.
    """
    if not username or username in ("[deleted]", "[removed]"):
        return None

    try:
        fields = _run_reddit_user(username)
    except OpenCliError as e:
        logger.warning("reddit user lookup failed for %r: %s", username, e)
        return None

    age_days = _account_age_days(fields.get("Account Created"))
    karma = _parse_karma(fields.get("Total Karma"))
    return {"account_age_days": age_days, "author_karma": karma}


# -------------------------------------------------------------------- youtube

def _channel_age_days(published_at: Optional[str]) -> Optional[int]:
    """YouTube's ISO 8601 `snippet.publishedAt` -> days since, against now."""
    if not published_at:
        return None
    try:
        created = datetime.fromisoformat(published_at.replace("Z", "+00:00"))
    except ValueError:
        return None
    days = (datetime.now(timezone.utc) - created).days
    return days if days >= 0 else None


def get_youtube_profiles(channel_ids: list[str], client=None) -> dict[str, dict]:
    """
    {channel_id: {"account_age_days": int|None}} for every requested id,
    batched 50-per-call (channels.list's own limit, same batching
    youtube_video_meta.fetch_video_meta already uses). Never raises -- a
    failed batch just means those channels get no signal this pass, same
    contract as the Reddit side.
    """
    out: dict[str, dict] = {}
    to_fetch = list(dict.fromkeys(cid for cid in channel_ids if cid))
    if not to_fetch:
        return out

    try:
        if client is None:
            from src.collect.youtube_loader import get_youtube_client

            client = get_youtube_client()
        for i in range(0, len(to_fetch), 50):
            chunk = to_fetch[i:i + 50]
            resp = client.channels().list(id=",".join(chunk), part="snippet").execute()
            for item in resp.get("items", []):
                cid = item.get("id")
                if not cid:
                    continue
                published = (item.get("snippet") or {}).get("publishedAt")
                out[cid] = {"account_age_days": _channel_age_days(published)}
    except Exception as e:  # noqa: BLE001 - a page view must not 500 on this
        logger.warning("youtube channel lookup failed: %s: %s", type(e).__name__, e)
    return out
