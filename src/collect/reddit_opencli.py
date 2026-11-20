"""
Reddit collection via OpenCLI (part of Agent Reach), browser-session backend.

READ THIS BEFORE RUNNING -- it is neither `reddit_loader.py` nor `reddit_apify.py`.

`reddit_loader.py` targets Reddit's own unauthenticated .json endpoints and is
blocked (HTTP 403, verified 2026-07-27). `reddit_apify.py` pays a third-party
Apify actor and produces a SEPARATE standalone corpus with no parent_asin --
it does not feed the main pipeline. This module is a third path: it drives
OpenCLI (github.com/jackwener/opencli), which reaches Reddit through the
project owner's own logged-in browser session via a Chrome extension. No API
key, no per-request cost.

Like reddit_apify.py, this is a documented departure from the position
`reddit_research_proposal.md` states to Reddit in writing -- that data is used
"only through the officially sanctioned program and its API". That decision
belongs to the project owner, not to this file; what this file insists on is
that the departure is recorded rather than laundered (see write_provenance()).

UNLIKE reddit_apify.py, units here carry a real product_id (from
data/meta_cache.jsonl), because collection is driven by the same per-product
query reddit_loader.py builds rather than a fixed brand-term list. That makes
the corpus ELIGIBLE for the main pipeline and for f4 cross-platform agreement.

It is not yet WIRED to it, and this file used to claim otherwise. Nothing reads
data/reddit_opencli_cache.jsonl into Postgres: src/db/load.py is the only
module that writes OpinionUnitRecord and its __main__ loads Amazon only, so
`python -m src.collect.reddit_opencli` produces a cache file no command
consumes. Two things must be true before a loader is written, or it will
corrupt the database quietly:

  * `src.db.load.row_id` hashes (product_id | author_hash | timestamp) and
    nothing else. Because every comment in a thread shares its post's
    timestamp (below), two different comments by one author in one thread hash
    IDENTICALLY, and the INSERT's `on_conflict_do_nothing` would drop the
    second without a word. row_id needs a per-unit component first.
  * f5 must keep excluding these units (`timestamp_inherited`, below).

VERIFIED 2026-08-09 against live `opencli reddit search` / `opencli reddit
read` output (see data/reddit_opencli_PROVENANCE.md). Two things the
--help text did not make obvious:

  * `read`'s `type` field is `"POST"` for the submission, `"L0"` for a real
    top-level comment, and `"L1"` for an un-expanded "N more replies" stub
    (empty author, empty-string score, no real text) -- NOT `"post"` /
    `"comment"`. Only "L0" rows are real comments; everything else is
    skipped.
  * `read` NEVER returns a per-item timestamp, for the post or any comment,
    confirmed on live output, not an edge case. Every comment in this corpus
    therefore carries its PARENT POST's `created_utc`, via
    `_comment_timestamp()`'s fallback, AND sets `timestamp_inherited=True`.
    That flag is not documentation -- f5 (Temporal Consistency) reads it and
    excludes the unit. Without it, 25 comments sharing one post time are 25
    arrivals in zero seconds, burstiness saturates, and f5 reports a review
    campaign that is purely an artefact of how this source is read. The flag
    turns a confidently wrong f5 into an unavailable one. Treat any f5 built
    from this corpus as post-level resolution at best.

REQUIRES
    OpenCLI daemon running, its browser extension connected, and the project
    owner logged into reddit.com in that Chrome. Verify first:
        opencli doctor         # should show "Extension: connected"

RUN IT
    python -m src.collect.reddit_opencli --limit 2      # small run first
    python -m src.collect.reddit_opencli                # all products

Resumable like reddit_loader.py: attempted product_ids are recorded in
data/reddit_opencli_progress.json and skipped on re-run.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess

from src.collect.bridge_lock import OPENCLI_WINDOW_ARGS
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from src.collect.bridge_lock import one_browser_job
from src.collect.reddit_loader import (
    DELETED_AUTHORS,
    _dedup_key,
    _hash_author,
    build_query,
    is_noise,
    load_products,
)
from src.preprocess.schema import OpinionUnit

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
OUT_CACHE = DATA_DIR / "reddit_opencli_cache.jsonl"
PROGRESS = DATA_DIR / "reddit_opencli_progress.json"
PROVENANCE = DATA_DIR / "reddit_opencli_PROVENANCE.md"

POSTS_PER_PRODUCT = 5        # search results per product
COMMENTS_PER_POST = 25       # top-level comments per thread (opencli default)
COMMENT_DEPTH = 1            # top-level only -- replies double-count one opinion
REQUEST_SLEEP = 2.0          # seconds between opencli calls; real browser, real account
CLI_TIMEOUT = 60             # seconds per opencli subprocess call
MAX_CONSECUTIVE_FAILURES = 3  # a dead session fails EVERY product; stop, don't crawl
REDDIT_EPOCH_YEAR = 2005     # Reddit launched; anything earlier is bad data, not history


class OpenCliError(RuntimeError):
    """opencli failed, timed out, or returned something unparseable."""


# Resolved once at import time via shutil.which, NOT called bare as "opencli".
# npm's global install puts a .cmd shim on Windows (verified 2026-08-09:
# `where opencli` -> AppData\Roaming\npm\opencli.cmd), and Windows'
# CreateProcess cannot execute a bare name that only exists as a .cmd --
# subprocess raised "opencli not found" even though `opencli ...` worked fine
# typed directly into a shell. The RESOLVED ABSOLUTE PATH is what fixes that;
# shell=True was never required for it, and is not used (see _run).
_OPENCLI = shutil.which("opencli")

# Characters cmd.exe acts on rather than passes through. Stripped from every
# argument because a product name is free text that reaches a command line.
#
# WHY, given shell=False: on Windows a .cmd target is still executed BY
# cmd.exe -- CreateProcess hands batch files to the interpreter -- so the
# command line gets a round of cmd parsing that subprocess's quoting was never
# designed to survive (CVE-2024-1874 is exactly this, and whether a given
# Python patch release hardens it is not something this collector should have
# to depend on). `--live "M&M"` has no space, so list2cmdline does not quote
# it, and the `&` separates a second command. Nothing is lost by removing
# these: no Reddit product search needs `&`, `|`, `%` or a redirect, and a
# stripped name still searches.
_CMD_METACHARS = re.compile(r"[&|<>^\"%\r\n\t\x00]+")


def _safe_arg(arg: str) -> str:
    """Neutralise shell metacharacters in one argument.

    Replaced with a space rather than deleted -- 'Bose&Sony' should search as
    two words, not as 'BoseSony' -- then whitespace is renormalised so the
    query opencli receives has no double spaces in it.
    """
    return " ".join(_CMD_METACHARS.sub(" ", str(arg)).split())


# ---------------------------------------------------------------------------
# OpenCLI subprocess wrapper
# ---------------------------------------------------------------------------

@one_browser_job(busy_error=OpenCliError)
def _run(args: list[str]) -> list[dict] | dict:
    """Run `opencli <args> -f json` and parse the result. Sleeps after every
    call -- this drives a real, logged-in browser session, not a stateless
    API, and REQUEST_SLEEP is the throttle that keeps it looking like one
    person browsing rather than a script."""
    if _OPENCLI is None:
        raise OpenCliError(
            "opencli not found on PATH. Install: "
            "agent-reach install --system --channels reddit\n"
            "Then connect the browser extension and log into reddit.com; "
            "verify with `opencli doctor`."
        )
    cmd = [_OPENCLI, *(_safe_arg(a) for a in args), "-f", "json", *OPENCLI_WINDOW_ARGS]
    try:
        proc = subprocess.run(
            # shell=False. It was shell=True with a LIST, which is two bugs:
            # on Windows every argument went through cmd.exe unquoted, and on
            # POSIX shell=True with a list runs only cmd[0] -- this module ran
            # bare `opencli`, with no subcommand and no query, and searched
            # nothing at all on macOS/Linux.
            cmd, capture_output=True, timeout=CLI_TIMEOUT, shell=False,
            # opencli (Node) always emits UTF-8; the Windows default codepage
            # (cp1252 on this machine) can't decode Reddit post text and
            # crashed the subprocess reader thread. errors="replace" so one
            # bad byte in one post doesn't take down the whole run.
            encoding="utf-8", errors="replace",
        )
    except FileNotFoundError as e:
        raise OpenCliError(f"could not execute {_OPENCLI!r}: {e}")
    except subprocess.TimeoutExpired:
        raise OpenCliError(f"opencli timed out after {CLI_TIMEOUT}s: {' '.join(args)}")
    finally:
        time.sleep(REQUEST_SLEEP)

    if proc.returncode != 0:
        raise OpenCliError(f"opencli failed ({' '.join(args)}): {proc.stderr.strip()[:400]}")
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError as e:
        raise OpenCliError(f"could not parse opencli output as JSON: {e}")


def search_posts(query: str, limit: int = POSTS_PER_PRODUCT) -> list[dict]:
    data = _run(["reddit", "search", query, "--limit", str(limit)])
    return data if isinstance(data, list) else data.get("items", [])


def read_post(post_id: str, limit: int = COMMENTS_PER_POST) -> list[dict]:
    """Post + its top-level comments, per `opencli reddit read`."""
    data = _run([
        "reddit", "read", post_id,
        "--limit", str(limit),
        "--depth", str(COMMENT_DEPTH),
    ])
    return data if isinstance(data, list) else data.get("items", [])


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------

def _post_timestamp(post: dict) -> Optional[datetime]:
    """The post's real created_utc, or None. NEVER datetime.now().

    It used to return now() for a post with no created_utc, which is the
    failure mode schema.py's header calls the most likely silent bug in this
    pipeline. One such post stamps itself and up to 25 comments with the
    instant of collection -- 26 arrivals in zero seconds, which f5 cannot tell
    apart from a review campaign, with nothing downstream to flag it. Returning
    None costs one post; inventing a time costs the factor's meaning.
    """
    ts = post.get("created_utc")
    if ts is None or ts == "":
        return None
    try:
        parsed = datetime.fromtimestamp(float(ts), tz=timezone.utc)
    except (TypeError, ValueError, OSError, OverflowError):
        return None
    # created_utc == 0 parses cleanly to 1970-01-01, which is why truthiness is
    # not the test here: it is a well-formed datetime and a impossible post
    # time. Reddit did not exist before 2005, and a 1970 stamp in the stream
    # would be a 20-year gap that dominates every burstiness estimate for the
    # source. Same rejection as tests/test_timestamps.py's plausible-year
    # assertion, applied at the collector where the bad value enters.
    if not (REDDIT_EPOCH_YEAR <= parsed.year <= datetime.now(timezone.utc).year + 1):
        return None
    return parsed


def _comment_timestamp(comment: dict, post_timestamp: datetime) -> tuple[datetime, bool]:
    """Returns (timestamp, inherited). `opencli reddit read` never returns a
    per-comment timestamp (verified on live output -- see module docstring),
    so this almost always falls through to the parent post's and reports
    inherited=True, which is what keeps f5 from reading a thread as a burst.
    The `.get()` is defensive, not a real branch: kept in case a future
    opencli version starts including one, in which case the timestamp is the
    comment's own and f5 may use it -- but only after clearing exactly the
    same validation, which is why this calls _post_timestamp rather than
    reparsing. A future opencli returning a junk per-comment created_utc must
    fall back to the post's time, not smuggle 1970 into the stream."""
    own = _post_timestamp(comment)
    if own is not None:
        return own, False
    return post_timestamp, True


# Words a product title shares with half the catalogue -- never enough, on
# their own, to say a Reddit thread is about THIS product.
_GENERIC_NAME_WORDS = frozenset({
    "the", "new", "pro", "plus", "max", "mini", "ultra", "lite", "wireless", "bluetooth",
    "portable", "speaker", "speakers", "headphones", "headphone", "earbuds", "earphones", "neckband",
    "phone", "smartphone", "mobile", "laptop", "watch", "smartwatch", "tws", "with", "and", "for",
    "true", "black", "white", "blue", "red", "grey", "gray", "green", "silver", "gold",
    # store-page words: a title copied from a web result can start "Buy ..."
    "buy", "shop", "order", "online", "price", "best", "offer", "sale", "original", "india", "amazon",
})


NEAR = 2  # words between a bare model number and the name it goes with


def thread_matcher(title: str, brand: Optional[str] = None):
    """
    A predicate: is this Reddit search result actually ABOUT the product?

    Reddit's own search ranks on shared words, not products. CONFIRMED LIVE
    2026-09-28: "boAt Stone 350 review" returned a Yeezy 350 haul, Bloons TD
    6 patch notes and a boot-buying guide; "Stone 350 Plus 12W review" put 93
    comments about Gamepass, Etsy and Nike into a speaker's Trust Score (54
    of them past the relevance filter, which judges a COMMENT, not whether
    its thread was about the product at all).

    A thread counts only when its title or body NAMES the product, as a
    phrase: a model CODE with letters and digits ("WH-1000XM5", "S24") on
    its own; a bare model number ("350") only within NEAR words of the brand
    or the product's own name word ("Stone 350", "boAt Stone 350"). With no
    model number, the brand and the name word within NEAR words. "Anywhere
    in the text" was not enough: a 3,000-word boot guide or a game's patch
    notes contain "boat" and "350" somewhere (seen live the same day).
    Checked BEFORE the thread is read, so an off-topic thread also costs no
    browser call.
    """
    tokens = [t for t in re.sub(r"[^\w\s-]", " ", title).split() if t]
    # The model number can sit anywhere ("Boat speaker Buy boAt Stone 350
    # ..."): the first token with a digit that isn't a spec (12W, 5000mAh).
    idx = next((i for i, t in enumerate(tokens[:12]) if any(c.isdigit() for c in t)
                and not t.lower().endswith(("w", "mah", "gb", "tb", "hz", "hrs", "h", "mm"))), None)
    model = tokens[idx].lower() if idx is not None else None
    brand_l = (brand or "").split()[0].lower() if brand else None
    names = [t.lower() for t in tokens[:12] if t.isalpha() and len(t) >= 3
             and t.lower() not in _GENERIC_NAME_WORDS and t.lower() != brand_l]
    # Prefer the word right before the model number ("Stone" in "Stone 350").
    before = tokens[idx - 1].lower() if idx else None
    name = before if before in names else (names[0] if names else None)
    # "WH-1000XM5" names one product by itself; "350" needs a name next to it.
    distinctive = bool(model) and any(c.isalpha() for c in model) and len(model) >= 3

    anchors = {w for w in (brand_l, name) if w}

    def near(words, a: str, others: set[str]) -> bool:
        spots = [i for i, w in enumerate(words) if w == a]
        return any(abs(i - j) <= NEAR for i in spots for j, w in enumerate(words) if w in others)

    def about(post: dict) -> bool:
        text = f"{post.get('title') or ''} {post.get('selftext') or ''}".lower()
        words = re.findall(r"[\w-]+", text)
        if model and distinctive:
            return model in words
        if model:
            return near(words, model, anchors)
        if brand_l and name:
            return near(words, brand_l, {name})
        return bool(anchors & set(words))

    return about


def collect_for_product(
    product_id: str, query: str, author_names: Optional[dict[str, str]] = None,
    about=None,
) -> tuple[list[OpinionUnit], Optional[str]]:
    """
    Collect opinion units for one product.

    Returns (units, error). `error` is None on a successful search and a
    message when the SEARCH itself failed -- a dead browser session, a
    disconnected extension, a timeout. Callers need that distinction and
    cannot recover it from an empty list: "this product has no discussion" and
    "this machine cannot reach Reddit" are the same `[]` otherwise, and the
    driver used to record the second as a completed attempt.

    Still never raises on a single thread's failure: one bad `read` costs that
    thread, not the product.

    `author_names`, if given, is filled IN PLACE with {author_hash: raw
    username} for every unit collected here. Transient only -- never
    persisted, never attached to a returned OpinionUnit. schema.py's own
    rule is that author_hash is stored and the raw id never is; this dict
    exists only because src/collect/author_profiles.py needs the raw
    username to look an account up (`opencli reddit user <username>`) and
    this is the one place it still exists after hashing. Callers that don't
    pass it get identical behaviour to before this parameter existed.

    `about`, if given (thread_matcher), drops a search result whose thread
    isn't about the product before it is read. The live path passes it;
    the batch/evaluation sweep does not, so the frozen corpus is unchanged.
    """
    units: list[OpinionUnit] = []
    seen_ids: set[str] = set()

    try:
        posts = search_posts(query)
    except OpenCliError as e:
        print(f"    search failed: {e}")
        return units, str(e)

    for post in posts:
        pid = post.get("id", "")
        if not pid or pid in seen_ids:
            continue
        seen_ids.add(pid)
        if about is not None and not about(post):
            print(f"    skipped post {pid}: not about this product ({(post.get('title') or '')[:60]!r})")
            continue

        post_ts = _post_timestamp(post)
        if post_ts is None:
            print(f"    skipped post {pid}: no usable created_utc")
            continue
        post_url = post.get("url") or ""

        post_author = post.get("author")
        post_author_hash = _hash_author(post_author)
        if author_names is not None and post_author:
            author_names.setdefault(post_author_hash, post_author)

        selftext = (post.get("selftext") or "").strip()
        if selftext and selftext not in ("[deleted]", "[removed]"):
            if not is_noise(selftext, post.get("score", 0)):
                units.append(OpinionUnit(
                    text=selftext,
                    source="reddit",
                    timestamp=post_ts,
                    author_hash=post_author_hash,
                    rating=None,
                    product_id=product_id,
                    source_url=post_url,
                ))

        try:
            items = read_post(pid)
        except OpenCliError as e:
            print(f"    read failed for {pid}: {e}")
            continue

        for item in items:
            # "L0" = real top-level comment. "POST" is the submission itself
            # (already handled above, from search results). "L1" is an
            # un-expanded "N more replies" stub -- empty author, empty-string
            # score, no real text -- not a comment at all. See module
            # docstring: verified against live output 2026-08-09.
            if item.get("type") != "L0":
                continue
            cid = item.get("id") or f"{pid}:{len(seen_ids)}"
            if cid in seen_ids:
                continue
            seen_ids.add(cid)

            body = (item.get("text") or "").strip()
            author = item.get("author")
            if author in DELETED_AUTHORS:
                continue
            score = item.get("score", 0)
            if is_noise(body, score):
                continue

            author_hash = _hash_author(author)
            if author_names is not None and author:
                author_names.setdefault(author_hash, author)

            comment_ts, inherited = _comment_timestamp(item, post_ts)
            units.append(OpinionUnit(
                text=body,
                source="reddit",
                timestamp=comment_ts,
                author_hash=author_hash,
                rating=None,
                product_id=product_id,
                source_url=post_url,
                timestamp_inherited=inherited,
            ))

    return units, None


# ---------------------------------------------------------------------------
# Cache / progress / provenance
# ---------------------------------------------------------------------------

def _cache_dict(u: OpinionUnit) -> dict:
    return {
        "text": u.text, "source": u.source, "timestamp": u.timestamp.isoformat(),
        "author_hash": u.author_hash, "rating": u.rating,
        "product_id": u.product_id, "source_url": u.source_url,
        # Must survive the round trip. Dropping it here would silently restore
        # the f5 burst artefact on every unit read back from cache, which is
        # the same bug one indirection away.
        "timestamp_inherited": u.timestamp_inherited,
    }


def load_from_cache() -> list[OpinionUnit]:
    if not OUT_CACHE.exists():
        return []
    out = []
    for line in OUT_CACHE.open(encoding="utf-8"):
        if not line.strip():
            continue
        d = json.loads(line)
        out.append(OpinionUnit(
            text=d["text"], source=d["source"],
            timestamp=datetime.fromisoformat(d["timestamp"]),
            author_hash=d["author_hash"], rating=d.get("rating"),
            product_id=d["product_id"], source_url=d.get("source_url"),
            # Defaults True, not False, for rows written before this field
            # existed: every comment in this corpus DID inherit its timestamp,
            # so True is the accurate reading of an older line, and the unsafe
            # direction here is the one that lets f5 use it.
            timestamp_inherited=d.get("timestamp_inherited", True),
        ))
    return out


def load_progress() -> set[str]:
    if not PROGRESS.exists():
        return set()
    try:
        return set(json.loads(PROGRESS.read_text(encoding="utf-8")).get("attempted", []))
    except (json.JSONDecodeError, AttributeError):
        return set()


def save_progress(attempted: set[str]) -> None:
    PROGRESS.parent.mkdir(parents=True, exist_ok=True)
    PROGRESS.write_text(json.dumps({"attempted": sorted(attempted)}, indent=0), encoding="utf-8")


def write_provenance() -> None:
    PROVENANCE.parent.mkdir(parents=True, exist_ok=True)
    PROVENANCE.write_text(
        "# Provenance -- Reddit OpenCLI corpus\n\n"
        f"Collected: {datetime.now(timezone.utc).date().isoformat()}\n"
        "Method: **browser-session scraper** (OpenCLI, github.com/jackwener/opencli),\n"
        "driven through the project owner's own logged-in reddit.com session.\n"
        "Reddit official API: **not used**\n\n"
        "This is NOT collected through Reddit's sanctioned research programme.\n"
        "`reddit_research_proposal.md` states to Reddit that data is used \"only\n"
        "through the officially sanctioned program and its API\"; this corpus is a\n"
        "documented departure from that, same category as `reddit_apify.py`'s\n"
        "corpus but a different mechanism (real session vs. paid third-party\n"
        "actor). Report it as browser-session-scraped wherever it appears.\n\n"
        "Unlike the Apify corpus, records here carry a real `product_id` (Amazon\n"
        "parent_asin) and are eligible for f4 cross-platform agreement. Eligible,\n"
        "not loaded: no command reads this cache into the database yet, and\n"
        "`src.db.load.row_id` must gain a per-unit component before one does --\n"
        "it hashes (product_id | author_hash | timestamp), which is identical for\n"
        "two comments by one author in one thread once they share a timestamp.\n\n"
        "## Known limitations\n\n"
        "- **Every comment carries its parent post's timestamp, not its own.**\n"
        "  Confirmed on live output 2026-08-09: `opencli reddit read` never\n"
        "  returns a per-comment `created_utc`, for any comment, ever -- not an\n"
        "  edge case. Those units set `timestamp_inherited=True` and **f5\n"
        "  (Temporal Consistency) excludes them**, which normally drops this\n"
        "  source from f5 entirely. That is deliberate: 25 comments sharing one\n"
        "  timestamp are 25 arrivals in zero seconds, which burstiness reads as a\n"
        "  review campaign. An unavailable f5 is honest; that one would not be.\n"
        "- **Posts with no `created_utc` are dropped, not stamped with the\n"
        "  collection time.** Same reason.\n"
        "- **Comment depth is 1** (top-level only), so one person's opinion is\n"
        "  counted once rather than once per reply.\n"
        "- **Collected under one personal account.** Volume and rate are bounded\n"
        "  by REQUEST_SLEEP to reduce (not eliminate) the account-flagging risk\n"
        "  OpenCLI's own docs warn about.\n",
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def collect(limit: Optional[int] = None, resume: bool = True) -> list[OpinionUnit]:
    products = load_products()
    attempted = load_progress() if resume else set()
    # The cache is read whatever `resume` says. --no-resume means "re-attempt
    # the products", not "forget what is already on disk": the file is opened
    # in append mode below, so an empty seen_text here appended a second copy
    # of every re-collected unit, and load_from_cache() then returned each one
    # twice -- double-counting evidence against the N_MIN refusal gate and
    # inflating f6. Only `attempted` is what --no-resume discards.
    existing = load_from_cache() if OUT_CACHE.exists() else []

    pending = [p for p in products if p["product_id"] not in attempted]
    # `is not None`, not truthiness: --limit 0 is the obvious dry run, and
    # `if limit:` sent it down the no-limit branch -- a full multi-hour
    # throttled run against a real logged-in account, from the flag meant to
    # collect nothing.
    todo = pending[:limit] if limit is not None else pending

    if not todo:
        # Two different states, and reporting the limit case as "all attempted"
        # would misstate how much of the corpus is actually collected.
        if pending:
            print(f"--limit {limit}: nothing collected. "
                  f"{len(pending)} of {len(products)} products still pending.")
        else:
            print(f"Nothing to do: all {len(products)} products already attempted.")
        return existing

    OUT_CACHE.parent.mkdir(parents=True, exist_ok=True)
    write_provenance()

    print(f"{len(todo)} products to collect ({len(attempted)} already done).")
    print(f"~{REQUEST_SLEEP * 2:.0f}s/thread minimum (real browser session, throttled).\n")

    seen_text = {_dedup_key(u.text) for u in existing}
    new_units: list[OpinionUnit] = []
    duplicates = 0
    failed = 0
    consecutive_failures = 0
    aborted = False

    with OUT_CACHE.open("a", encoding="utf-8") as sink:
        for i, product in enumerate(todo, 1):
            title = product.get("canonical_title") or ""
            if not title:
                continue
            query = build_query(title, product.get("brand"))
            print(f"  [{i}/{len(todo)}] {query!r}")

            units, error = collect_for_product(product["product_id"], query)
            kept = 0
            for u in units:
                key = _dedup_key(u.text)
                if key in seen_text:
                    duplicates += 1
                    continue
                seen_text.add(key)
                new_units.append(u)
                sink.write(json.dumps(_cache_dict(u)) + "\n")
                kept += 1
            sink.flush()

            # A product is "attempted" only if the search actually RAN. It used
            # to be recorded unconditionally, so an extension that disconnected
            # mid-run marked every remaining product done; the next run printed
            # "all N products already attempted", exited 0, and the operator
            # had no way to tell an empty corpus from a complete one.
            if error is None:
                attempted.add(product["product_id"])
                save_progress(attempted)
                consecutive_failures = 0
                print(f"        {kept} units")
            else:
                failed += 1
                consecutive_failures += 1
                print(f"        FAILED, not marked attempted -- will retry on re-run")
                # A dead browser session fails every remaining product
                # identically. Stop and say so rather than spending an hour
                # discovering it one product at a time.
                if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                    aborted = True
                    break

    all_units = existing + new_units
    print(f"\nCollected {len(new_units)} new units this run "
          f"({duplicates} duplicates skipped); {len(all_units)} total")
    print(f"Written to {OUT_CACHE.name}")
    if failed:
        print(f"{failed} product(s) failed and were NOT marked attempted.")
    if aborted:
        raise OpenCliError(
            f"aborted after {consecutive_failures} consecutive search failures "
            f"-- the browser session is almost certainly gone.\n"
            f"Check `opencli doctor` (Extension: connected) and that Chrome is "
            f"still logged into reddit.com, then re-run to resume."
        )
    return all_units


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--limit", type=int,
                    help="only collect the first N pending products (0 = none, a dry run)")
    ap.add_argument("--no-resume", action="store_true",
                    help="re-attempt every product; the cache is still deduplicated against")
    args = ap.parse_args(argv)

    try:
        collect(limit=args.limit, resume=not args.no_resume)
    except OpenCliError as e:
        print(f"\n{e}")
        return 1
    except KeyboardInterrupt:
        print("\nInterrupted. Progress saved -- re-run to resume.")
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
