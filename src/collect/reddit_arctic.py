"""
Reddit collection via Arctic Shift -- free, no key, no account.

STATUS: UNTESTED AGAINST THE LIVE API.
    Written from the published API reference
    (https://github.com/ArthurHeitmann/arctic_shift/blob/master/api/README.md)
    but never executed against the real endpoint, because the environment it was
    written in had no route to that host. The request shapes and the response
    parsing are therefore *believed* correct, not *known* correct.

    Run `--check` first. It makes one small request and prints what came back.
    If that works, everything else in this module is ordinary code.

WHY THIS EXISTS ALONGSIDE reddit_apify.py

    Arctic Shift is the academic successor to Pushshift: monthly Reddit dumps
    plus a query API, maintained for researchers. Compared with the Apify
    scraper it is better on three axes that matter to this project:

    1. FREE. No token, no billing, no $5 monthly ceiling.

    2. REAL VOTE SCORES. This is the big one. The Apify scraper returns
       `score: 0` for nearly everything because Reddit withholds vote data from
       scrapers, which makes `MIN_SCORE` filtering inert and costs f2 a
       credibility signal. Arctic Shift archives the score field itself, so
       scores come back populated -- with one caveat, below.

    3. CITABLE PROVENANCE. Pushshift and its successors are used and cited in
       a large published literature on Reddit. "Collected via the Arctic Shift
       research archive" is a sentence an examiner has seen before. "Collected
       via a commercial scraping service" is not.

    It is still NOT Reddit's official API, so it does not make the compliance
    question disappear -- `reddit_research_proposal.md` says "only through the
    officially sanctioned program and its API", and an archive is neither. It is
    a considerably more defensible departure than a commercial scraper, and it
    is the one to report if you use it.

THE SCORE CAVEAT, WHICH IS NOT OPTIONAL TO UNDERSTAND
    Arctic Shift archives a post the moment it appears, then updates it. Per the
    API docs: "After roughly 36 hours, all data is updated... Before that,
    `score`, `num_comments`, etc. will be 1 or 0."

    So a thread from last week has a real score; a thread from this morning has
    a placeholder 1 that looks exactly like a real score of 1. Filtering on
    score without excluding recent content silently drops good recent comments
    and treats placeholders as data.

    `MIN_ARCHIVE_AGE_HOURS` handles this: anything younger is marked
    `score_observed: False`, the same flag the Apify path uses for withheld
    scores. Downstream code already respects that flag, so both collectors stay
    interchangeable.

OUTPUT IS IDENTICAL TO reddit_apify.py
    Same normalised record schema, same cache file, same analyser. You can mix
    corpora from both collectors -- `collection_method` distinguishes them per
    record, so a mixed corpus stays auditable rather than becoming a blend
    nobody can decompose later.

RUN
    python -m src.collect.reddit_arctic --check          # one request, prove it works
    python -m src.collect.reddit_arctic --limit 5        # five terms
    python -m src.collect.reddit_arctic                  # all 261, free

    python -m src.intelligence.reddit_product_intel      # same analyser as before

BE CONSIDERATE
    This is a free service run by a volunteer with, in its own words, "no uptime
    or performance guarantees". REQUEST_SLEEP is deliberately above what the
    rate limiter demands. Do not lower it. If you need the whole corpus at once,
    the project's monthly .zst dumps are the intended route for bulk work.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import requests

from src.collect.reddit_apify import (
    DELETED_AUTHORS,
    OUT_DIR,
    RAW_CACHE,
    is_noise,
)
from src.collect.reddit_terms import PRODUCT_TERMS, TERM_LOOKUP, subreddits_for

API_BASE = "https://arctic-shift.photon-reddit.com/api"

PROGRESS = OUT_DIR / "reddit_arctic_progress.json"

POSTS_PER_TERM = 70
COMMENTS_PER_POST = 25

# Keyword search must be scoped to a subreddit, so each term is searched across
# several. See `reddit_terms.subreddits_for`.
MAX_SUBREDDITS_PER_TERM = 6
MIN_POSTS_PER_SUBREDDIT = 15

# Subreddits that returned nothing, for any term. Reported at the end of a run
# so the routing map can be pruned against evidence -- some names in it are
# conventional guesses and a wrong one silently costs a request per term.
EMPTY_SUBREDDITS: set[str] = set()
REQUEST_SLEEP = 2.0          # seconds; above what the limiter needs, on purpose
TIMEOUT = 45
MAX_CONSECUTIVE_FAILURES = 8

# Escalating backoff for 429/422 ("slow down") responses, seconds, retrying the
# SAME request each time -- not moving to a different subreddit or post, since
# a real run showed the throttle is not query-specific: three different
# subreddits in the same term's search all got 422'd in a row. A flat 30s retry
# just re-hits the same wall every 30s; this waits progressively longer instead,
# up to 12.5 minutes total, before giving up on that one request.
RATE_LIMIT_BACKOFFS = (30, 60, 120, 240, 300)

# Below this age the archive's score/num_comments are placeholders, not data.
MIN_ARCHIVE_AGE_HOURS = 36

# NOT SENT AS A REQUEST PARAMETER. `fields` was accepted in manual testing on
# 2026-07-30 (see --check) and then rejected on every request minutes later in
# a real collection run: "Unknown query parameter: 'fields'". The API's own
# docs warn that search-related parameters "might change and are not
# guaranteed", and this is that warning being right. Rather than depend on a
# parameter proven to be unstable under this volunteer service, every request
# now fetches the server's full default record and `normalise_post` /
# `normalise_comment` below pick out only the fields they use via `.get()` --
# so extra fields in the response are simply ignored, not an error.
#
# These constants are kept as documentation of what downstream code actually
# relies on (and are pinned by test_arctic_requests_only_documented_fields),
# not as something sent over the wire.
#
# `permalink` is deliberately absent even from this documentation list: it is
# not in the API's selectable-fields reference at all, and `url` on a link post
# holds the external target (observed: "https://v.redd.it/okxsr0qbt0ah1"), not
# the thread. Permalinks are rebuilt in `_permalink()` from subreddit + id,
# which Reddit resolves fine without the title slug.
POST_FIELDS = "id,title,selftext,subreddit,score,num_comments,created_utc,author"
COMMENT_FIELDS = "id,body,author,score,created_utc,link_id,parent_id,subreddit"

# Parameter names the live server has rejected with "Unknown query parameter",
# learned at runtime and never sent again this process. Populated by `_get`.
# `fields` is seeded in pre-emptively -- proven unreliable above, no reason to
# spend a request rediscovering that.
_UNSUPPORTED_PARAMS: set[str] = {"fields"}

_UNKNOWN_PARAM_RE = re.compile(r"[Uu]nknown query parameter:?\s*'(\w+)'")


class ArcticError(RuntimeError):
    """Arctic Shift is unreachable, erroring, or throttling us."""


_failures = {"consecutive": 0}


def reset_failures() -> None:
    _failures["consecutive"] = 0
    # `fields` stays excluded -- it is proven unreliable, not merely unlucky
    # once. Anything else learned mid-run (parameters we don't already know
    # about) is worth re-probing on a fresh run in case it was transient.
    _UNSUPPORTED_PARAMS.intersection_update({"fields"})


def _note_failure(what: str) -> None:
    _failures["consecutive"] += 1
    if _failures["consecutive"] >= MAX_CONSECUTIVE_FAILURES:
        raise ArcticError(
            f"{_failures['consecutive']} consecutive failures (last: {what}). "
            "Stopping rather than hammering a free service. Progress is saved; "
            "re-run to resume."
        )


def _get(path: str, params: dict, session: requests.Session) -> Optional[list]:
    """
    One GET against the API. Returns the `data` list, or None on failure.

    Arctic Shift wraps results as {"data": [...]}. A bare list is accepted too,
    so a future change of envelope does not silently yield zero records.

    Retries in-place (bounded, no recursion) for two recoverable cases:

      * 429/422 ("...slow down...") -- rate limiting. RETRIES THE SAME REQUEST
        with escalating backoff (RATE_LIMIT_BACKOFFS), not a flat 30s. A real
        run showed the throttle is not tied to a specific query: three
        DIFFERENT subreddit searches in the same term all got 422'd in a row,
        which means moving to a different request does not help, and a flat
        30s retry just re-hits the same wall every 30s. This waits
        progressively longer -- 30s, 60s, 120s, 240s, 300s -- before finally
        giving up on that one request, which only then counts as a single
        failure toward the hard-failure breaker.
      * 400 "Unknown query parameter: 'x'" -- the server rejecting a parameter
        it accepted minutes before in manual testing. `x` is remembered in
        `_UNSUPPORTED_PARAMS` so no later call anywhere in the run sends it
        again, and this call retries immediately without it.

    Both retry paths run inside one bounded loop rather than recursion, so
    neither a server that always claims a fresh unknown parameter nor one that
    never stops throttling can hang the run indefinitely.
    """
    attempt = dict(params)
    rate_limit_tries = 0
    for _ in range(4 + len(RATE_LIMIT_BACKOFFS)):
        attempt = {k: v for k, v in attempt.items() if k not in _UNSUPPORTED_PARAMS}
        try:
            resp = session.get(f"{API_BASE}{path}", params=attempt, timeout=TIMEOUT)
        except requests.RequestException as e:
            print(f"    request error: {type(e).__name__}")
            _note_failure(type(e).__name__)
            return None
        finally:
            time.sleep(REQUEST_SLEEP)

        if resp.status_code in (429, 422):
            detail = (resp.text or "").strip()[:200]
            if rate_limit_tries >= len(RATE_LIMIT_BACKOFFS):
                waited = sum(RATE_LIMIT_BACKOFFS)
                print(f"    HTTP {resp.status_code}: {detail}")
                print(f"    still rate-limited after {waited}s of escalating "
                      f"backoff -- giving up on this request")
                _note_failure(f"HTTP {resp.status_code} (persistent rate limit)")
                return None
            backoff = RATE_LIMIT_BACKOFFS[rate_limit_tries]
            rate_limit_tries += 1
            print(f"    HTTP {resp.status_code}: {detail}")
            print(f"    backing off {backoff}s and retrying the same request "
                  f"({rate_limit_tries}/{len(RATE_LIMIT_BACKOFFS)})")
            time.sleep(backoff)
            continue  # same params, same endpoint -- not a failure by itself

        if resp.status_code == 400:
            detail = (resp.text or "").strip()[:300]
            m = _UNKNOWN_PARAM_RE.search(detail)
            if m and m.group(1) in attempt:
                bad = m.group(1)
                print(f"    server rejects parameter '{bad}' -- dropping it "
                      f"for the rest of this run and retrying")
                _UNSUPPORTED_PARAMS.add(bad)
                continue  # retry without it; does not count as a failure
            print(f"    HTTP 400: {detail}")
            _note_failure("HTTP 400")
            return None

        if resp.status_code != 200:
            detail = (resp.text or "").strip()[:300]
            print(f"    HTTP {resp.status_code}{': ' + detail if detail else ''}")
            _note_failure(f"HTTP {resp.status_code}")
            return None

        try:
            payload = resp.json()
        except ValueError:
            _note_failure("non-JSON response")
            return None

        if isinstance(payload, dict):
            if "error" in payload:
                # "Query timed out" is the documented failure for keyword search
                # on an unoptimised parameter combination -- a real answer, not
                # a bug worth retrying.
                print(f"    API error: {payload['error']}")
                _note_failure(str(payload["error"])[:60])
                return None
            data = payload.get("data", [])
        else:
            data = payload

        if not isinstance(data, list):
            _note_failure("unexpected payload shape")
            return None

        _failures["consecutive"] = 0
        return data

    _note_failure("repeated unknown-parameter rejections")
    return None


# --------------------------------------------------------------------------
# Normalisation -- must match reddit_apify.normalise() exactly
# --------------------------------------------------------------------------

def _score_is_real(created_utc: float) -> bool:
    """
    False while the archive still holds a placeholder.

    Arctic Shift writes a post the instant it appears and backfills the true
    score later; before that, `score` is 1 or 0 and indistinguishable from a
    genuine low score. Age is the only available discriminator.
    """
    try:
        created = datetime.fromtimestamp(float(created_utc), tz=timezone.utc)
    except (TypeError, ValueError, OSError):
        return False
    return datetime.now(timezone.utc) - created > timedelta(hours=MIN_ARCHIVE_AGE_HOURS)


def _iso(created_utc: float) -> Optional[str]:
    """Arctic Shift gives Unix SECONDS -- same as Reddit, unlike Amazon's ms."""
    try:
        return datetime.fromtimestamp(float(created_utc), tz=timezone.utc).isoformat()
    except (TypeError, ValueError, OSError):
        return None


def _permalink(post: dict) -> str:
    pl = post.get("permalink") or ""
    if pl.startswith("http"):
        return pl
    if pl:
        return f"https://www.reddit.com{pl}"
    sub, pid = post.get("subreddit", ""), post.get("id", "")
    return f"https://www.reddit.com/r/{sub}/comments/{pid}/" if sub and pid else ""


def normalise_post(post: dict, term: str) -> Optional[dict]:
    brand, category = TERM_LOOKUP.get(term, ("", ""))
    body = (post.get("selftext") or "").strip()
    if body in ("[deleted]", "[removed]"):
        body = ""
    return {
        "kind": "post",
        "search_term": term,
        "brand": brand,
        "category": category,
        "id": post.get("id"),
        "title": (post.get("title") or "").strip(),
        "text": body,
        "is_opinion_unit": bool(body) and not is_noise(body),
        "author": post.get("author") or None,
        "subreddit": post.get("subreddit") or "",
        "score": post.get("score") or 0,
        "score_observed": _score_is_real(post.get("created_utc")),
        "num_comments": post.get("num_comments") or 0,
        "created_at": _iso(post.get("created_utc")),
        "url": _permalink(post),
        "collection_method": "arctic_shift_archive",
        "scraped_at": datetime.now(timezone.utc).isoformat(),
    }


def normalise_comment(c: dict, term: str, post: dict) -> Optional[dict]:
    brand, category = TERM_LOOKUP.get(term, ("", ""))
    body = (c.get("body") or "").strip()
    author = c.get("author")
    if author in DELETED_AUTHORS or body in ("[deleted]", "[removed]"):
        return None
    if is_noise(body):
        return None
    post_url = _permalink(post)
    return {
        "kind": "comment",
        "search_term": term,
        "brand": brand,
        "category": category,
        "id": c.get("id"),
        "post_id": post.get("id"),
        "post_title": (post.get("title") or "").strip(),
        "text": body,
        "is_opinion_unit": True,
        "author": author,
        "subreddit": c.get("subreddit") or post.get("subreddit") or "",
        "score": c.get("score") or 0,
        "score_observed": _score_is_real(c.get("created_utc")),
        "created_at": _iso(c.get("created_utc")),
        "url": f"{post_url.rstrip('/')}/{c.get('id')}/" if post_url else "",
        "collection_method": "arctic_shift_archive",
        "scraped_at": datetime.now(timezone.utc).isoformat(),
    }


def flatten_tree(nodes: list, out: Optional[list] = None) -> list[dict]:
    """
    Depth-first flatten of /api/comments/tree.

    Nodes with "kind": "more" are collapsed stubs holding only child IDs, not
    text -- skipped rather than followed. Chasing them would multiply requests
    against a free service for the least-upvoted tail of each thread.
    """
    out = [] if out is None else out
    for node in nodes or []:
        if not isinstance(node, dict):
            continue
        if node.get("kind") == "more":
            continue
        if node.get("body") is not None:
            out.append(node)
        for key in ("replies", "children"):
            kids = node.get(key)
            if isinstance(kids, list):
                flatten_tree(kids, out)
            elif isinstance(kids, dict):
                flatten_tree(kids.get("data", {}).get("children", []), out)
    return out


# --------------------------------------------------------------------------
# Collection
# --------------------------------------------------------------------------

def search_posts(term: str, session: requests.Session,
                 limit: int = POSTS_PER_TERM,
                 max_subs: int = MAX_SUBREDDITS_PER_TERM) -> list[dict]:
    """
    Keyword search for one product, across its candidate subreddits.

    `query` cannot be used unscoped -- the API rejects it with
        "'query' query parameter requires one of: author, subreddit"
    so there is no search-all-of-Reddit. Each subreddit is queried separately
    and results are merged and de-duplicated by post id, since the same thread
    can surface from two communities in the map.

    Per-subreddit budget is the term budget divided by the number of subreddits,
    with a floor -- otherwise a term with six candidate communities would take
    ~12 posts from each and miss the deep discussion in the one that matters.
    """
    subs = subreddits_for(term, max_subs)
    if not subs:
        return []

    per_sub = max(MIN_POSTS_PER_SUBREDDIT, limit // max(1, len(subs)))
    merged: dict[str, dict] = {}
    empty: list[str] = []

    for sub in subs:
        if len(merged) >= limit:
            break
        data = _get("/posts/search", {
            "subreddit": sub,
            "query": term,
            "limit": min(per_sub, 100),
            "sort": "desc",
            # no "fields" -- see POST_FIELDS docstring; the server rejects it
        }, session)
        if data is None:
            continue
        if not data:
            # Either the subreddit does not exist or nobody there discusses this
            # product. Both are worth knowing; neither is an error.
            empty.append(sub)
            continue
        for post in data:
            pid = post.get("id")
            if pid and pid not in merged:
                merged[pid] = post

    if empty:
        EMPTY_SUBREDDITS.update(empty)
    return list(merged.values())[:limit]


def fetch_comments(post_id: str, session: requests.Session,
                   limit: int = COMMENTS_PER_POST) -> list[dict]:
    data = _get("/comments/tree", {
        "link_id": f"t3_{post_id}",
        "limit": limit,
        # no "fields" -- see POST_FIELDS docstring; the server rejects it
    }, session)
    return flatten_tree(data or [])


def collect_term(term: str, session: requests.Session,
                 posts_per_term: int, comments_per_post: int) -> list[dict]:
    records: list[dict] = []
    posts = search_posts(term, session, posts_per_term)
    if not posts:
        return records

    for post in posts:
        rec = normalise_post(post, term)
        if rec:
            records.append(rec)
        pid = post.get("id")
        if not pid:
            continue
        for c in fetch_comments(pid, session, comments_per_post):
            crec = normalise_comment(c, term, post)
            if crec:
                records.append(crec)
    return records


def load_progress() -> dict:
    if not PROGRESS.exists():
        return {"completed": [], "posts": 0, "comments": 0}
    try:
        return json.loads(PROGRESS.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {"completed": [], "posts": 0, "comments": 0}


def save_progress(state: dict) -> None:
    PROGRESS.parent.mkdir(parents=True, exist_ok=True)
    PROGRESS.write_text(json.dumps(state, indent=2), encoding="utf-8")


def check(session: requests.Session) -> int:
    """
    Escalating probe: narrow the failure instead of reporting one.

    Runs three requests, simplest last, so a failure says which layer broke --
    the host, the endpoint, or a parameter. A single all-or-nothing request told
    us only "HTTP 400", which is how an unsupported `fields` value went
    undiagnosed for a round trip.
    """
    # `before` pushes the sample past the backfill window. Without it the API
    # returns whatever was posted minutes ago, whose score is a placeholder 1 --
    # which an earlier version of this check counted as "non-zero, therefore
    # real" and reported scores as working when they were not.
    old = (datetime.now(timezone.utc) - timedelta(days=30)).date().isoformat()

    probes = [
        ("scoped keyword search -- exactly what collection uses",
         {"subreddit": "Roborock", "query": "Roborock S8", "limit": 3,
          "before": old, "sort": "desc"}),
        ("subreddit listing, no keyword",
         {"subreddit": "Roborock", "limit": 3, "before": old}),
        ("unscoped keyword search -- EXPECTED TO FAIL, documents the constraint",
         {"query": "Roborock S8", "limit": 2}),
    ]

    data = None
    primary_ok = False
    for i, (label, params) in enumerate(probes):
        print(f"GET {API_BASE}/posts/search  {params}")
        result = _get("/posts/search", params, session)
        if result:
            print(f"  -> OK ({len(result)} records) [{label}]\n")
            if data is None:
                data = result
            if i == 0:
                primary_ok = True
        elif result == []:
            print(f"  -> reachable, zero records [{label}]\n")
        else:
            if i == 2:
                print("  -> failed, as expected: `query` needs a subreddit scope.\n")
            else:
                print(f"  -> FAILED [{label}]\n")
                if i == 0:
                    print("  Suspect `fields` -- only documented selectable fields")
                    print("  are accepted. See POST_FIELDS.\n")

    if not data:
        print("FAILED -- nothing usable from any probe.")
        print("Check https://status.arctic-shift.photon-reddit.com and retry;")
        print("the service is volunteer-run with no uptime guarantee.")
        return 1

    print(f"Sample record:\n{json.dumps(data[0], indent=2)[:800]}\n")

    # Only records past the backfill window can testify about scores.
    settled = [d for d in data if _score_is_real(d.get("created_utc"))]
    real = [d for d in settled if (d.get("score") or 0) > 1]

    print(f"Records old enough for scores to have settled: {len(settled)}/{len(data)}")
    if not settled:
        print(f"Every sampled record is younger than {MIN_ARCHIVE_AGE_HOURS}h, so this")
        print("says nothing about scores either way. Not a failure.")
    elif real:
        print(f"Of those, {len(real)} carry a real score "
              f"(e.g. {max(d.get('score') or 0 for d in real)}).")
        print("Vote data is genuinely available -- the advantage over the Apify")
        print("path, where score is 0 for nearly everything.")
    else:
        print("Settled records all show score <= 1. That is possible for a quiet")
        print("subreddit, but if it persists across samples, treat scores as")
        print("unavailable and rely on `score_observed` downstream.")

    if not primary_ok:
        print("\nWARNING: the scoped keyword search failed. That is the query")
        print("collection depends on -- do not start a full run until it passes.")
        return 1

    print("\nReady. Next: python -m src.collect.reddit_arctic --limit 5")
    return 0


def collect(limit: Optional[int] = None, resume: bool = True,
            posts_per_term: int = POSTS_PER_TERM,
            comments_per_post: int = COMMENTS_PER_POST) -> None:
    state = load_progress() if resume else {"completed": [], "posts": 0, "comments": 0}
    done = set(state["completed"])
    todo = [t for t, _, _ in PRODUCT_TERMS if t not in done]
    if limit:
        todo = todo[:limit]

    if not todo:
        print("Nothing to do: every term already collected.")
        return

    reset_failures()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_provenance()

    est_requests = len(todo) * (1 + posts_per_term)
    print(f"{len(todo)} terms to collect ({len(done)} already done).")
    print(f"~{est_requests:,} requests at {REQUEST_SLEEP}s each "
          f"= ~{est_requests * REQUEST_SLEEP / 3600:.1f} hours. Cost: $0.")
    print("Interruptible -- progress is saved per term.\n")

    session = requests.Session()
    session.headers["User-Agent"] = "truthified-ai/0.1 (academic research; non-commercial)"

    try:
        for i, term in enumerate(todo, 1):
            print(f"  [{i}/{len(todo)}] {term}")
            try:
                records = collect_term(term, session, posts_per_term, comments_per_post)
            except ArcticError:
                raise
            except Exception as e:  # noqa: BLE001
                print(f"    failed: {type(e).__name__}: {e}")
                continue

            posts = sum(1 for r in records if r["kind"] == "post")
            comments = len(records) - posts
            with RAW_CACHE.open("a", encoding="utf-8") as sink:
                for r in records:
                    sink.write(json.dumps(r, ensure_ascii=False) + "\n")

            state["posts"] += posts
            state["comments"] += comments
            state["completed"].append(term)
            save_progress(state)
            print(f"        {posts} posts, {comments} comments")
    except ArcticError as e:
        print(f"\n[!] STOPPED: {e}")
    except KeyboardInterrupt:
        print("\nInterrupted. Progress saved -- re-run to resume.")

    print(f"\n{state['posts']} posts, {state['comments']} comments total.")
    print(f"Raw records: {RAW_CACHE}")

    if EMPTY_SUBREDDITS:
        # Some names in the routing map are conventional guesses. One that does
        # not exist costs a wasted request on every term routed to it and
        # returns nothing, so it is worth knowing which -- but "empty" can also
        # just mean nobody there discussed this product, so this is a list to
        # review, not to delete blindly.
        print(f"\n{len(EMPTY_SUBREDDITS)} subreddit(s) returned nothing all run:")
        print("  " + ", ".join(sorted(EMPTY_SUBREDDITS)))
        print("  Check these exist; prune BRAND_SUBREDDITS / CATEGORY_SUBREDDITS")
        print("  in src/collect/reddit_terms.py for any that do not.")

    print("\nNext: python -m src.intelligence.reddit_product_intel")


def write_provenance() -> None:
    (OUT_DIR / "PROVENANCE_arctic.md").write_text(
        "# Provenance -- Reddit Arctic Shift corpus\n\n"
        f"Collected: {datetime.now(timezone.utc).date().isoformat()}\n"
        "Method: **Arctic Shift research archive** "
        "(https://github.com/ArthurHeitmann/arctic_shift)\n"
        "Reddit official API: **not used**\n\n"
        "Arctic Shift is the academic successor to Pushshift, widely cited in\n"
        "published Reddit research. It is an archive, not Reddit's sanctioned\n"
        "API, so this remains a documented departure from the position stated\n"
        "in `reddit_research_proposal.md` -- a more defensible one than a\n"
        "commercial scraper, but a departure, and it must be reported as such.\n\n"
        "## Notes\n\n"
        f"- Vote scores are archived and generally real, but posts younger than\n"
        f"  ~{MIN_ARCHIVE_AGE_HOURS}h carry placeholder values. Those records are\n"
        "  marked `score_observed: false`; respect that flag before computing\n"
        "  anything score-weighted.\n"
        "- Records carry `collection_method: arctic_shift_archive`, so a corpus\n"
        "  mixing this with the Apify collector stays decomposable.\n"
        "- Archive lags live Reddit by a short interval; very recent discussion\n"
        "  may be absent.\n",
        encoding="utf-8",
    )


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Free Reddit collection via Arctic Shift")
    ap.add_argument("--check", action="store_true",
                    help="make one request and print the result (do this first)")
    ap.add_argument("--limit", type=int, help="only the first N pending terms")
    ap.add_argument("--posts", type=int, default=POSTS_PER_TERM)
    ap.add_argument("--comments", type=int, default=COMMENTS_PER_POST)
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args(argv)

    session = requests.Session()
    session.headers["User-Agent"] = "truthified-ai/0.1 (academic research; non-commercial)"

    if args.check:
        try:
            return check(session)
        except ArcticError as e:
            print(f"FAILED: {e}", file=sys.stderr)
            return 1

    collect(limit=args.limit, resume=not args.no_resume,
            posts_per_term=args.posts, comments_per_post=args.comments)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
