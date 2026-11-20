"""
Reddit collector — implemented and unit-tested, LIVE COLLECTION NOT AVAILABLE.

STATUS (verified 2026-07-27): the unauthenticated `.json` endpoints this module
targets return **HTTP 403 with an HTML block page**, not JSON, for this client.
Tested directly:

    GET https://www.reddit.com/r/headphones/search.json?q=sony+wh-1000xm5
        &restrict_sr=1&limit=2
    User-Agent: truthified-ai/0.1 (academic research; non-commercial)
    -> 403, content-type: text/html

So the premise an earlier revision of this docstring rested on — that appending
`.json` is "a documented, rate-limited interface" open to unauthenticated
clients — is no longer true. Reddit closed it. The code below is correct and
tested; it simply has nothing to talk to.

TWO REASONS THIS IS NOT WORKED AROUND
    1. It does not work. A browser-spoofed User-Agent might get past the block,
       but presenting this collector as a browser is deliberate evasion of an
       access control the platform has chosen to apply.
    2. It would contradict the project's own compliance position. The SRS says
       "no unapproved/live scraping", and `reddit_research_proposal.md` states to
       Reddit in writing that "Reddit data is used only through the officially
       sanctioned program and its API". Scraping around a 403 while that Data
       Access Request is pending would misrepresent the project to the data
       provider. An earlier revision of this file claimed the SRS clause "has
       been updated to allow" the public JSON API; no such amendment was ever
       made, and the claim is withdrawn here.

THE PROJECT DOES NOT DEPEND ON THIS
    f4 (Cross-Platform Agreement) requires >= 2 sources, not specifically
    Reddit. Amazon + YouTube satisfies it. This module switches on unchanged if
    the Data Access Request is approved: point `_get` at the OAuth endpoint and
    the parsing, filtering, dedup and checkpointing below are all still valid.

    Report it as implemented-but-blocked-by-platform-policy, with the 403 above
    as evidence. That is an external constraint with a date and a reproducible
    test, not a gap in the work.

WHAT COUNTS AS AN OPINION UNIT HERE
    Comments, and submission selftext when it is substantive (a written review
    post). Not titles alone — "Anyone tried the XM5?" is a question, not an
    opinion, and would pollute the sentiment distribution.

HOW IT WORKS (once an access path exists)
    1. Search each subreddit via /r/<sub>/search.json?q=<query>&restrict_sr=1
    2. For each matching submission, fetch <permalink>.json?limit=200
    3. Walk the comment tree (depth-first, top-level only — replies are
       conversational and would double-count one person's opinion).

TIMESTAMPS
    Reddit gives `created_utc` in Unix SECONDS. Amazon gives MILLISECONDS. Do
    not add /1000 here — see tests/test_timestamps.py for the guard.

RATE LIMIT
    1 request per REQUEST_SLEEP seconds. Reddit's public API guidance is
    "no more than 1 req/sec for unauthenticated clients". We stay at 1.1s.

Run:  python -m src.collect.reddit_loader
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

import requests

from src.preprocess.schema import OpinionUnit

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
REDDIT_CACHE = DATA_DIR / "reddit_cache.jsonl"
REDDIT_PROGRESS = DATA_DIR / "reddit_progress.json"
META_CACHE = DATA_DIR / "meta_cache.jsonl"

# A full 300-product sweep is thousands of requests over several hours, and the
# most likely way it ends is Reddit cutting us off partway rather than a clean
# finish. Two consequences, both handled below:
#
#   * Results are appended per product and the set of attempted products is
#     recorded separately -- a product legitimately having zero Reddit mentions
#     is indistinguishable from one never attempted if you only look at the
#     units file, and that difference is the whole point of a coverage finding.
#   * Sustained failures raise RedditBlocked instead of grinding through 300
#     products logging errors. Being throttled is a result worth reporting, not
#     a reason to keep knocking.
MAX_CONSECUTIVE_FAILURES = 8

# Identifies the collector to Reddit's servers per their API guidelines.
USER_AGENT = "truthified-ai/0.1 (academic research; non-commercial)"

# Electronics-relevant subreddits — mix of enthusiast and general.
DEFAULT_SUBREDDITS = [
    "headphones", "audiophile", "gadgets", "electronics", "BuyItForLife",
    "techsupport", "Android", "apple", "laptops", "pcmasterrace",
    "HeadphoneAdvice", "smarthome", "GooglePixel", "Monitors",
]

MAX_SUBMISSIONS_PER_SUBREDDIT = 5   # search results per subreddit per product
MAX_COMMENTS_PER_SUBMISSION = 60    # top-level comments per thread
MIN_WORDS = 8                        # below this: no analysable opinion
MIN_SCORE = -5                       # heavily downvoted = noise
REQUEST_SLEEP = 1.1                  # seconds between requests

DELETED_AUTHORS = {"[deleted]", "[removed]", "AutoModerator", None}

NOISE_PATTERNS = [
    re.compile(r"^\s*(?:i am a bot|this is a bot|beep boop)", re.I),
    re.compile(r"your (?:post|comment) (?:has been|was) removed", re.I),
    re.compile(r"^\s*!?(?:remindme|good bot|bad bot|thanks?!?)\s*$", re.I),
    re.compile(r"amzn\.to/|amazon\.[a-z.]+/.*tag=", re.I),  # affiliate spam
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _hash_author(author: Optional[str]) -> str:
    return hashlib.sha256((author or "[deleted]").encode("utf-8")).hexdigest()


def _dedup_key(text: str) -> str:
    """Whitespace- and case-normalised hash: the same comment surfaces across
    several product searches, and should be counted once."""
    return hashlib.sha256(" ".join(text.lower().split()).encode()).hexdigest()


def _to_utc(created_utc: float) -> datetime:
    """Reddit timestamps are Unix SECONDS — not milliseconds."""
    return datetime.fromtimestamp(float(created_utc), tz=timezone.utc)


def is_noise(text: str, score: int = 0) -> bool:
    if not text:
        return True
    stripped = text.strip()
    if len(stripped.split()) < MIN_WORDS:
        return True
    if score < MIN_SCORE:
        return True
    return any(p.search(stripped) for p in NOISE_PATTERNS)


def build_query(title: str, brand: Optional[str] = None) -> str:
    """
    Distil a keyword-stuffed Amazon title into a short search query.
    Brand + model number is what people type on Reddit.

    Always ends in "review" -- a bare product name is Reddit's own general
    search over EVERY subreddit, with nothing biasing it toward people
    discussing their actual experience with the thing. Confirmed live
    2026-08-21: a plain "iphone 17" / "arctic fox mouse"-style query pulls
    in posts that only share a WORD, not a product -- Reddit's own AI
    Answers feature made exactly this mistake on "arctic fox mouse" (r/
    cornsnakes' "alternatives to arctic mice", r/UndertaleYellow's "arctic
    fox wants to eat a mouse" -- animals and a game, matched on shared
    words alone). "review" is one cheap, fixed suffix that nudges Reddit's
    own ranking toward relevant discussion without needing a second
    relevance filter here -- it does not replace matches_phone/verify_alias
    where those already run, only reduces how often they have to veto
    something this obviously off-topic in the first place.

    Appended AFTER the 6-token cap below, not counted against it: that cap
    exists to keep the PRODUCT-IDENTIFYING phrase short (guarding against a
    keyword-stuffed 40-word Amazon title), and "review" is a fixed suffix
    with a separate job, not one more keyword competing for those 6 slots.
    """
    cleaned = re.sub(r"[^\w\s-]", " ", title)
    # Store-page and category words say nothing about WHICH product:
    # "Boat speaker Buy boAt Stone 350 ..." searched as "Boat speaker Buy
    # review" (2026-09-28). Same word list as reddit_opencli.thread_matcher.
    from src.collect.reddit_opencli import _GENERIC_NAME_WORDS
    tokens = [t for t in cleaned.split() if t.strip() and t.lower() not in _GENERIC_NAME_WORDS]
    model = next((t for t in tokens
                  if any(c.isdigit() for c in t) and any(c.isalpha() for c in t)), None)
    parts: list[str] = []
    if brand:
        parts.append(brand.split()[0])
    parts.extend(tokens[: 4 if not model else 3])
    if model and model not in parts:
        parts.append(model)
    seen, out = set(), []
    for p in parts:
        low = p.lower()
        if low not in seen and len(p) > 1:
            seen.add(low)
            out.append(p)
    return " ".join(out[:6] + ["review"])


def _make_unit(text: str, created_utc: float, author: Optional[str],
               product_id: str, permalink: str) -> OpinionUnit:
    return OpinionUnit(
        text=text.strip(),
        source="reddit",
        timestamp=_to_utc(created_utc),
        author_hash=_hash_author(author),
        rating=None,
        product_id=product_id,
        source_url=f"https://reddit.com{permalink}",
    )


def _cache_dict(u: OpinionUnit) -> dict:
    return {
        "text": u.text, "source": u.source, "timestamp": u.timestamp.isoformat(),
        "author_hash": u.author_hash, "rating": u.rating,
        "product_id": u.product_id, "source_url": u.source_url,
    }


def unit_from_cache(d: dict) -> OpinionUnit:
    return OpinionUnit(
        text=d["text"], source=d["source"],
        timestamp=datetime.fromisoformat(d["timestamp"]),
        author_hash=d["author_hash"], rating=d.get("rating"),
        product_id=d["product_id"], source_url=d.get("source_url"),
    )


def load_from_cache(path: Optional[Path] = None) -> list[OpinionUnit]:
    path = path or REDDIT_CACHE  # resolved late, so tests can redirect it
    if not path.exists():
        return []
    return [unit_from_cache(json.loads(l)) for l in path.open(encoding="utf-8") if l.strip()]


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------

class RedditBlocked(RuntimeError):
    """
    Raised when Reddit has stopped serving us. Distinct from a one-off failure:
    a single 403 is noise, MAX_CONSECUTIVE_FAILURES in a row is a decision by
    the other side and the run should end so it can be reported honestly.
    """


# Consecutive-failure counter for the circuit breaker. Reset at the start of
# every collect_reddit() run so state never leaks between runs or tests.
_failures = {"consecutive": 0}


def reset_failure_counter() -> None:
    _failures["consecutive"] = 0


def _note_failure(what: str) -> None:
    _failures["consecutive"] += 1
    if _failures["consecutive"] >= MAX_CONSECUTIVE_FAILURES:
        raise RedditBlocked(
            f"{_failures['consecutive']} consecutive request failures "
            f"(last: {what}). Reddit is refusing or throttling this client. "
            "Stopping rather than continuing to hit the endpoint. Progress so "
            "far is saved -- re-run to resume from where this left off."
        )


def _get(url: str, params: dict | None = None) -> dict | list | None:
    """
    Single GET with rate-limit sleep, returning parsed JSON or None on failure.
    Always appends .json if missing (so callers can pass bare permalink paths).
    Raises RedditBlocked after MAX_CONSECUTIVE_FAILURES failures in a row.
    """
    if not url.endswith(".json"):
        url = url.rstrip("/") + ".json"
    try:
        resp = requests.get(
            url,
            params=params,
            headers={"User-Agent": USER_AGENT},
            timeout=15,
        )
        time.sleep(REQUEST_SLEEP)
        if resp.status_code == 200:
            _failures["consecutive"] = 0
            return resp.json()
        if resp.status_code == 429:
            print(f"    rate-limited, sleeping 30s…")
            time.sleep(30)
            _note_failure("HTTP 429")
        else:
            print(f"    HTTP {resp.status_code} for {url}")
            _note_failure(f"HTTP {resp.status_code}")
    except RedditBlocked:
        raise
    except Exception as e:  # noqa: BLE001
        print(f"    request error for {url}: {e}")
        _note_failure(f"{type(e).__name__}: {e}")
    return None


def search_subreddit(subreddit: str, query: str,
                     limit: int = MAX_SUBMISSIONS_PER_SUBREDDIT) -> list[dict]:
    """Return raw submission dicts from /r/<sub>/search.json."""
    data = _get(
        f"https://www.reddit.com/r/{subreddit}/search.json",
        params={"q": query, "restrict_sr": "1", "sort": "relevance",
                "t": "all", "limit": limit},
    )
    if not data:
        return []
    try:
        return [child["data"] for child in data["data"]["children"]
                if child.get("kind") == "t3"]
    except (KeyError, TypeError):
        return []


def fetch_thread_comments(permalink: str, limit: int = MAX_COMMENTS_PER_SUBMISSION) -> list[dict]:
    """
    Fetch top-level comments from a thread via <permalink>.json.
    Returns raw comment data dicts (kind=t1 only, depth=0).
    """
    data = _get(
        f"https://www.reddit.com{permalink}",
        params={"limit": limit, "depth": 1},
    )
    if not data or not isinstance(data, list) or len(data) < 2:
        return []
    try:
        return [child["data"] for child in data[1]["data"]["children"]
                if child.get("kind") == "t1"]
    except (KeyError, TypeError, IndexError):
        return []


# ---------------------------------------------------------------------------
# Collection
# ---------------------------------------------------------------------------

def collect_for_product(
    product_id: str,
    query: str,
    subreddits: Iterable[str] = DEFAULT_SUBREDDITS,
    max_submissions: int = MAX_SUBMISSIONS_PER_SUBREDDIT,
    max_comments: int = MAX_COMMENTS_PER_SUBMISSION,
) -> list[OpinionUnit]:
    """Collect opinion units for one product. Never raises on a single failure."""
    units: list[OpinionUnit] = []
    seen_ids: set[str] = set()

    for sub_name in subreddits:
        try:
            submissions = search_subreddit(sub_name, query, max_submissions)
        except RedditBlocked:
            raise  # a global stop signal, not a per-subreddit hiccup
        except Exception as e:  # noqa: BLE001
            print(f"    search failed in r/{sub_name}: {e}")
            continue

        for sub in submissions:
            try:
                sid = sub.get("id", "")
                if sid in seen_ids:
                    continue
                seen_ids.add(sid)

                # Submission selftext as an opinion unit (written review posts).
                selftext = (sub.get("selftext") or "").strip()
                if selftext and selftext not in ("[deleted]", "[removed]"):
                    if not is_noise(selftext, sub.get("score", 0)):
                        units.append(_make_unit(
                            selftext, sub["created_utc"],
                            sub.get("author"), product_id, sub["permalink"],
                        ))

                # Top-level comments.
                comments = fetch_thread_comments(sub["permalink"], max_comments)
                for c in comments:
                    cid = c.get("id", "")
                    if cid in seen_ids:
                        continue
                    seen_ids.add(cid)
                    body = (c.get("body") or "").strip()
                    author = c.get("author")
                    if author in DELETED_AUTHORS:
                        continue
                    if is_noise(body, c.get("score", 0)):
                        continue
                    units.append(_make_unit(
                        body, c["created_utc"], author, product_id, c["permalink"],
                    ))

            except RedditBlocked:
                raise
            except Exception as e:  # noqa: BLE001
                print(f"    thread failed: {e}")
                continue

    return units


def load_products() -> list[dict]:
    if not META_CACHE.exists():
        raise FileNotFoundError(
            f"No product metadata at {META_CACHE}.\n"
            "Reddit search needs a product NAME, not a parent_asin. Run:\n"
            "    python -m src.collect.amazon_meta"
        )
    return [json.loads(l) for l in META_CACHE.open(encoding="utf-8") if l.strip()]


# Path defaults are resolved at call time, not at import time. Binding
# `path=REDDIT_PROGRESS` in the signature captures the value the module had when
# it was first imported, so monkeypatching the module global has no effect and a
# test run writes into the real data/ directory.
def load_progress(path: Optional[Path] = None) -> set[str]:
    """product_ids already attempted, whether or not they yielded anything."""
    path = path or REDDIT_PROGRESS
    if not path.exists():
        return set()
    try:
        return set(json.loads(path.read_text(encoding="utf-8")).get("attempted", []))
    except (json.JSONDecodeError, AttributeError):
        return set()


def _save_progress(attempted: set[str], path: Optional[Path] = None) -> None:
    path = path or REDDIT_PROGRESS
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"attempted": sorted(attempted)}, indent=0),
                    encoding="utf-8")


def collect_reddit(
    products: Optional[list[dict]] = None,
    subreddits: Iterable[str] = DEFAULT_SUBREDDITS,
    use_cache: bool = True,
    limit_products: Optional[int] = None,
) -> list[OpinionUnit]:
    products = products or load_products()
    if limit_products:
        products = products[:limit_products]

    reset_failure_counter()

    # Resume: anything already attempted is skipped, and its units are already
    # on disk. `use_cache=False` forces a clean re-collection.
    attempted = load_progress() if use_cache else set()
    existing = load_from_cache() if (use_cache and REDDIT_CACHE.exists()) else []
    todo = [p for p in products if p["product_id"] not in attempted]

    if not todo:
        print(f"Cache hit: all {len(products)} products already attempted, "
              f"{len(existing)} units in {REDDIT_CACHE.name}")
        wanted = {p["product_id"] for p in products}
        return [u for u in existing if u.product_id in wanted]

    subreddits = list(subreddits)
    if attempted:
        print(f"Resuming: {len(attempted)} product(s) already done, "
              f"{len(todo)} to go.")
    print(f"Collecting Reddit data for {len(todo)} products across "
          f"{len(subreddits)} subreddits (no API key required).")

    # Dedup keys seeded from what is already cached, so a resumed run does not
    # re-add a comment collected before the interruption.
    seen_text = {_dedup_key(u.text) for u in existing}
    new_units: list[OpinionUnit] = []
    duplicates = 0
    blocked: RedditBlocked | None = None

    REDDIT_CACHE.parent.mkdir(parents=True, exist_ok=True)
    with REDDIT_CACHE.open("a", encoding="utf-8") as sink:
        for i, product in enumerate(todo, 1):
            title = product.get("canonical_title") or ""
            if not title:
                continue
            query = build_query(title, product.get("brand"))
            print(f"  [{i}/{len(todo)}] {query!r}")
            try:
                units = collect_for_product(product["product_id"], query, subreddits)
            except RedditBlocked as e:
                blocked = e
                break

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
            sink.flush()  # checkpoint per product, not per run

            # Recorded even when kept == 0: "asked, found nothing" is a finding.
            attempted.add(product["product_id"])
            _save_progress(attempted)
            print(f"        {kept} units")

    all_units = existing + new_units
    print(f"\nCollected {len(new_units)} new units this run "
          f"({duplicates} duplicates skipped); {len(all_units)} total")
    covered = len({u.product_id for u in all_units})
    print(f"Products with any Reddit coverage: {covered}/{len(attempted)} attempted")
    print(f"Written to {REDDIT_CACHE.name}")

    if blocked is not None:
        print(f"\n[!] STOPPED EARLY: {blocked}")

    wanted = {p["product_id"] for p in products}
    return [u for u in all_units if u.product_id in wanted]


def summarise(units: list[OpinionUnit]) -> None:
    from collections import Counter
    from src.trust.constants import N_SRC

    if not units:
        print("No Reddit units collected.")
        return
    per_product = Counter(u.product_id for u in units)
    enough = sum(1 for c in per_product.values() if c >= N_SRC)
    words = sorted(len(u.text.split()) for u in units)

    print("\n--- Reddit summary ---")
    print(f"  units                  {len(units)}")
    print(f"  products covered       {len(per_product)}")
    print(f"  distinct authors       {len({u.author_hash for u in units})}")
    print(f"  words/unit             median {words[len(words)//2]}, max {words[-1]}")
    print(f"  products with >= {N_SRC}    {enough}/{len(per_product)}")
    if enough == 0:
        print("\n  [!] No product has enough Reddit coverage yet.")
        print("      Obscure items genuinely aren't discussed much — report it as a finding.")


if __name__ == "__main__":
    try:
        summarise(collect_reddit())
    except (RuntimeError, FileNotFoundError) as e:
        print(f"\n{e}")
        raise SystemExit(1)
