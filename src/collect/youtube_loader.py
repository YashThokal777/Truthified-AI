"""
YouTube collector.

The second source (Reddit is deferred -- see NEXT_STEPS.md; their Data API now
requires either Devvit registration or a formal researcher request, with no
same-day path). YouTube's credential is a plain Google Cloud Console API key,
issued instantly with no approval step, which is why it is next in line.

WHAT COUNTS AS AN OPINION UNIT HERE
    Comments on product review/demo videos -- not the videos themselves. A
    video's title and description are the CREATOR's opinion (usually the one
    paid to make the video, hence low lambda); the comments are the audience's,
    which is what f4 needs to compare against Amazon.

QUOTA -- the real constraint on this source
    Default: 10,000 units/day.
        search.list          100 units   (find candidate videos for a product)
        videos.list             1 unit   (description + stats, batched up to 50 ids)
        commentThreads.list      1 unit   (up to 100 comments per call, paginated)
    One product costs roughly 100 (search) + 1 (videos) + a few (comments)
    = ~105-110 units, so about 90 products/day on the free tier. A 300-product
    corpus needs several days, or a quota increase request. `quota_estimate()`
    below prints the arithmetic before you spend anything.

    THERE IS A SECOND, SEPARATE CEILING (measured 2026-07-28). Search is metered
    twice: it draws on the 10,000-unit budget AND on its own per-day metric.
    Observed when the day's searches ran out:

        HTTP 429  reason: rateLimitExceeded
        "Quota exceeded for quota metric 'Search Queries' and
         limit 'Search Queries per day'"

    At that moment videos.list (1 unit) still succeeded, which is the proof the
    two are independent -- the unit budget had room and search alone was blocked.

    So `search.list` calls per day, not units per day, is what actually bounds
    a collection run, and estimate_quota() reports both. They happen to be close
    (100 searches x 100 units = the whole 10,000 budget), which is exactly why
    this went unnoticed: the unit arithmetic predicted ~98 products/day and the
    true limiter predicts a similar number for a different reason. It matters
    because the two stop being equivalent the moment anything else spends units,
    or a quota increase is granted on one metric and not the other.

    NOTE the reason string is `rateLimitExceeded`, which elsewhere means a
    SHORT-TERM limit that clears in seconds. Here it carries a per-day limit and
    does not clear until midnight Pacific. Classify on the message, not the
    reason code -- see _raise_if_quota().

TIMESTAMPS
    YouTube gives ISO 8601 strings ("2024-03-15T10:23:45Z"), not epoch numbers.
    Do not copy the /1000 or plain fromtimestamp() pattern from the other two
    collectors -- see tests/test_youtube_loader.py for the guard.

CREDENTIAL  (free, instant: https://console.cloud.google.com/apis/credentials)
    1. Create a project, enable "YouTube Data API v3"
    2. Create Credentials -> API key
    YOUTUBE_API_KEY=...

Run:  python -m src.collect.youtube_loader
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

from src.preprocess.language import looks_english
from src.preprocess.schema import OpinionUnit
from src.preprocess.textnorm import SPEC_TOKEN_RE
from src.preprocess.textnorm import squash as _shared_squash

def _console_safe(text: str, encoding: Optional[str] = None) -> str:
    """
    A video title from the API is arbitrary Unicode -- emoji included, and
    real review-video titles use them constantly. Windows' default console
    codepage (cp1252 on this machine) cannot encode most of them, and a bare
    print() crashes the whole collection run on whichever product's video
    happens to have one. Confirmed live: 50 phones queued, dead on product 1
    over a single U+1F525 in a video title. Replacing what the console can't
    show loses nothing that matters here -- this is a progress log line, not
    stored data; the real title is unaffected wherever it is actually kept.

    `encoding` is only ever overridden by tests; production always reads the
    real console's encoding.
    """
    encoding = encoding or getattr(sys.stdout, "encoding", None) or "utf-8"
    return text.encode(encoding, errors="replace").decode(encoding, errors="replace")


DATA_DIR = Path(__file__).resolve().parents[2] / "data"
YOUTUBE_CACHE = DATA_DIR / "youtube_cache.jsonl"
YOUTUBE_PROGRESS = DATA_DIR / "youtube_progress.json"
META_CACHE = DATA_DIR / "meta_cache.jsonl"
DOTENV_PATH = Path(__file__).resolve().parents[2] / ".env"

API_BASE = "https://www.googleapis.com/youtube/v3"
DAILY_QUOTA = 10_000
# The separate 'Search Queries per day' ceiling. 100 is inferred, not read from
# the API: it is the largest value consistent with 10,000 units/day at 100 units
# per search, and the console does not expose the remaining count. If a quota
# increase is granted, raise this -- and note it can move independently of
# DAILY_QUOTA, which is the whole reason it is a separate constant.
DAILY_SEARCH_QUERIES = 100
COST_SEARCH = 100
COST_VIDEOS_LIST = 1
COST_COMMENT_THREADS = 1

MAX_VIDEOS_PER_PRODUCT = 2
MAX_COMMENTS_PER_VIDEO = 100
MIN_WORDS = 6           # shorter than this carries no analysable opinion
MIN_LIKE_COUNT = -1     # YouTube comment scores are rarely negative; kept for symmetry
REQUEST_SLEEP = 0.15    # polite pacing; quota is the real limiter, not rate

REVIEW_QUERY_SUFFIX = "review"  # biases search toward opinion content, not unboxings-only

NOISE_PATTERNS = [
    re.compile(r"^\s*(?:first|second|early)\s*!*\s*$", re.I),
    re.compile(r"who('?s| is) watching (?:in|from) 20\d\d", re.I),
    re.compile(r"subscribe to my channel|check out my channel", re.I),
    re.compile(r"^\s*\d{1,2}:\d{2}\s*$"),  # bare timestamp comments
]


def _hash_author(channel_id: Optional[str]) -> str:
    return hashlib.sha256((channel_id or "unknown").encode("utf-8")).hexdigest()


def _dedup_key(text: str) -> str:
    """Whitespace- and case-normalised hash: the same comment surfaces under
    several product searches, and should be counted once."""
    return hashlib.sha256(" ".join(text.lower().split()).encode()).hexdigest()


def parse_youtube_timestamp(value: str) -> datetime:
    """
    YouTube gives ISO 8601 with a trailing 'Z', e.g. '2024-03-15T10:23:45Z'.

    Python's fromisoformat() does not accept a bare 'Z' before 3.11, and even
    where it does, being explicit here is what stops someone "simplifying" this
    into datetime.fromtimestamp(value) later, which would crash on a string.
    """
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def is_noise(text: str) -> bool:
    if not text:
        return True
    stripped = text.strip()
    if len(stripped.split()) < MIN_WORDS:
        return True
    if any(p.search(stripped) for p in NOISE_PATTERNS):
        return True
    # An English-only sentiment model fed Hinglish returns a confident-looking
    # `neutral` rather than an error, and that value is indistinguishable
    # downstream from a genuine "no strong opinion". 18.8% of the units already
    # collected are in this state (E4a). Dropping them at collection time is the
    # only place the distinction is still recoverable.
    #
    # Unless multilingual routing is on (sentiment.MULTILINGUAL_SENTIMENT):
    # then non-English comments are kept and scored by XLM-R instead.
    if looks_english(stripped):
        return False
    from src.intelligence import sentiment

    return not (sentiment.MULTILINGUAL_SENTIMENT and sentiment.multilingual_pipeline() is not None)


# A measurement is not a model number. '32-Inch', '700MB', '3ft', '3Pack' all
# mix letters and digits and would otherwise be returned as the model code --
# see _model_number for why that is worse than returning nothing.
#
# THE DEFINITION LIVES IN src/preprocess/textnorm.py, shared with
# src/resolve/matcher.py. Two copies of this test drifted: this one lacked
# l/mah/k/wh and so read '50L' and '24K' as model numbers, while matcher's
# lacked pack/pcs/oz/a/x and read '3Pack' and '2A' as models on 15 of the 329
# real titles. Each had units the other needed.
_SPEC_TOKEN_RE = SPEC_TOKEN_RE


def _squash(s: str) -> str:
    """Re-exported from src.preprocess.textnorm -- see that module for why."""
    return _shared_squash(s)


def _token_spans(text: str) -> set[str]:
    """
    Squashed forms of every run of up to 3 consecutive words.

    This is the token-boundary counterpart to _squash: 'Omni-Mount TV Wall Mount'
    yields 'omni', 'omnimount', 'omnimounttv', 'mount', ... so a brand written
    with any separator still matches, while a brand that merely happens to fall
    inside a longer word does not. Three words because that is as long as brand
    names run ('Bajaj Electricals', 'Hindware Snowcrest').
    """
    toks = re.findall(r"[a-z0-9]+", text.lower())
    spans: set[str] = set()
    for i in range(len(toks)):
        acc = ""
        for j in range(i, min(i + 3, len(toks))):
            acc += toks[j]
            spans.add(acc)
    return spans


def _model_number(title: str) -> Optional[str]:
    """
    First token mixing letters and digits, e.g. 'WH-1000XM5', 'SF-710'.

    Size and capacity specs are skipped. Measured 2026-07-28: for 'OmniMount
    OCSBA Universal Sound Bar Mount for 32-Inch or Larger' this returned
    '32-Inch', because the real code (OCSBA) is pure alpha and the heuristic
    cannot see it. Returning a measurement is strictly worse than returning
    None: None falls through to the brand and word checks, whereas a wrong
    "model number" is the strongest signal in video_is_relevant and simply
    never matches, so the product loses its entire second source.
    """
    for t in re.split(r"[\s,]+", title):
        t = t.strip("()[]")
        if len(t) < 3:
            continue
        if not (any(c.isdigit() for c in t) and any(c.isalpha() for c in t)):
            continue
        if _SPEC_TOKEN_RE.match(t):
            continue
        return t
    return None


# Catalog filler that carries no identifying power in a video title match.
#
# case/cover/cable/charger/adapter were in here until 2026-08-02 and are NOT
# filler. matcher._STOPWORDS records why with a measured incident: stripping the
# accessory nouns let "airpods pro 2" resolve at 1.000 to *'Maxjoy for AirPods
# Pro 2 Case Leather'*, because with them removed the case listing reduced to
# exactly the query. They are the word that says WHICH OBJECT this is. 99 of the
# 329 catalogue titles contain one of them, and for every one of those the
# relevance check was discarding its most identifying noun.
_GENERIC_TITLE_WORDS = frozenset("""
with for and the pack set new original genuine compatible inch black white blue
red silver gold wireless portable premium quality product item model type size
color colour
""".split())


def build_search_query(title: str, brand: Optional[str] = None) -> str:
    """
    Same reasoning as the Reddit query builder: strip a keyword-stuffed catalog
    title down to brand + model number, then bias toward review content.
    """
    cleaned = re.sub(r"[^\w\s-]", " ", title)
    # Store-page and category words say nothing about WHICH product -- see
    # reddit_loader.build_query ("Boat speaker Buy boAt Stone 350 ...").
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

    # The length guard drops stray single letters, but a lone DIGIT is a model
    # designator and dropping it searches for the wrong product. Measured
    # 2026-07-30: 'JBL Go 3 Portable Bluetooth Speaker' went out as
    # 'JBL Go Portable review' -- the generation was gone, the query matched Go
    # 2 and Go 4 videos too, and it returned the fewest units of any product in
    # the India set. Indian catalogues are full of these (Redmi Buds 5, Realme
    # Buds 3, Nord Buds 2), so the digit is kept.
    seen, out = set(), []
    for p in parts:
        low = p.lower()
        if low not in seen and (len(p) > 1 or p.isdigit()):
            seen.add(low)
            out.append(p)
    return " ".join(out[:5]) + " " + REVIEW_QUERY_SUFFIX


def estimate_quota(n_products: int, videos_per_product: int = MAX_VIDEOS_PER_PRODUCT) -> dict:
    """
    Quota arithmetic, printed BEFORE anything is spent.

    Batching videos.list up to 50 ids per call is what keeps that line cheap;
    the naive one-call-per-video approach would 50x it for no benefit.

    TWO ceilings, not one (see the module docstring). Units per day is the
    documented one; 'Search Queries per day' is the one that actually fired on
    2026-07-28, while the unit budget still had room. Since exactly one
    search.list call is made per product, searches/day IS products/day, and
    `days_needed` takes the worse of the two rather than trusting the unit
    arithmetic alone.
    """
    search_cost = n_products * COST_SEARCH
    n_videos = n_products * videos_per_product
    videos_list_cost = -(-n_videos // 50) * COST_VIDEOS_LIST  # ceil division, batched
    comments_cost = n_videos * COST_COMMENT_THREADS  # 1 page each, optimistic
    total = search_cost + videos_list_cost + comments_cost

    days_by_units = -(-total // DAILY_QUOTA)  # ceil division
    days_by_search = -(-n_products // max(1, DAILY_SEARCH_QUERIES))
    per_day_by_units = DAILY_QUOTA // max(
        1, (COST_SEARCH + COST_VIDEOS_LIST + COST_COMMENT_THREADS))

    return {
        "products": n_products, "search_units": search_cost,
        "videos_list_units": videos_list_cost, "comment_units": comments_cost,
        "total_units": total, "daily_quota": DAILY_QUOTA,
        "search_calls": n_products, "daily_search_queries": DAILY_SEARCH_QUERIES,
        "days_by_units": max(1, days_by_units),
        "days_by_search": max(1, days_by_search),
        "days_needed": max(1, days_by_units, days_by_search),
        "products_per_day": min(per_day_by_units, DAILY_SEARCH_QUERIES),
        "binding_limit": ("search_queries_per_day"
                          if days_by_search >= days_by_units else "units_per_day"),
    }


def _make_unit(text: str, published_at: str, channel_id: Optional[str],
              product_id: str, video_id: str, comment_id: str,
              like_count: Optional[int] = None) -> OpinionUnit:
    return OpinionUnit(
        text=text.strip(),
        source="youtube",
        timestamp=parse_youtube_timestamp(published_at),
        author_hash=_hash_author(channel_id),
        rating=None,  # YouTube comments carry no rating; nothing downstream may depend on one
        product_id=product_id,
        source_url=f"https://www.youtube.com/watch?v={video_id}&lc={comment_id}",
        # commentThreads already returns this; it was being fetched and dropped.
        # It is the only c(u) signal obtainable for YouTube without a further
        # channels.list call, so discarding it left f2 at the prior for the
        # entire source.
        like_count=like_count,
    )


def _cache_dict(u: OpinionUnit) -> dict:
    return {
        "text": u.text, "source": u.source, "timestamp": u.timestamp.isoformat(),
        "author_hash": u.author_hash, "rating": u.rating,
        "product_id": u.product_id, "source_url": u.source_url,
        "like_count": u.like_count,
    }


def unit_from_cache(d: dict) -> OpinionUnit:
    return OpinionUnit(
        text=d["text"], source=d["source"],
        timestamp=datetime.fromisoformat(d["timestamp"]),
        author_hash=d["author_hash"], rating=d.get("rating"),
        product_id=d["product_id"], source_url=d.get("source_url"),
        # .get(): units cached before 2026-07-28 predate this field and must
        # still load. They score at the prior, which is correct -- the signal
        # genuinely was not observed for them.
        like_count=d.get("like_count"),
    )


def load_from_cache(path: Optional[Path] = None) -> list[OpinionUnit]:
    path = path or YOUTUBE_CACHE  # resolved late, so tests can redirect it
    if not path.exists():
        return []
    return [unit_from_cache(json.loads(l)) for l in path.open(encoding="utf-8") if l.strip()]


class QuotaExceeded(RuntimeError):
    """
    Raised when the daily quota is spent. Not an error to swallow: at ~102 units
    per product against a 10,000/day ceiling, a 300-product corpus CANNOT be
    collected in one day, so hitting this is the expected path rather than an
    exceptional one, and the run must stop and resume tomorrow.

    Swallowing it (as a bare `except Exception` per product does) is the worst
    outcome: the loop grinds through every remaining product collecting nothing,
    reports "0 units" for each, and the zero-coverage result is indistinguishable
    from a product genuinely having no YouTube discussion.
    """


class RateLimited(RuntimeError):
    """
    A SHORT-TERM rate limit, which clears on its own in seconds or minutes.

    Kept distinct from QuotaExceeded because the right response is opposite:
    this one means wait a moment, that one means come back tomorrow. Conflating
    them costs a whole quota day -- the run stops, prints "re-run tomorrow", and
    the ~10,000 units still available that day go unspent.
    """


# Google reports daily exhaustion as 403 quotaExceeded / dailyLimitExceeded,
# but the per-day SEARCH ceiling arrives as 429 rateLimitExceeded -- the same
# reason code used for genuinely transient limits. The reason code alone
# therefore cannot tell "come back tomorrow" from "wait ten seconds"; only the
# message can, via the name of the limit that was hit.
_DAILY_MARKERS = ("quotaexceeded", "dailylimitexceeded")
_TRANSIENT_MARKER = "ratelimitexceeded"
_PER_DAY_PHRASES = ("per day", "perday", "daily limit")

_RESET_NOTE = ("Progress is saved -- re-run after the quota resets "
               "(midnight Pacific) to continue from here.")


def _raise_if_quota(exc: Exception) -> None:
    blob = str(exc).lower()

    if any(m in blob for m in _DAILY_MARKERS):
        raise QuotaExceeded(f"YouTube daily quota exhausted. {_RESET_NOTE}") from exc

    if _TRANSIENT_MARKER in blob:
        if any(p in blob for p in _PER_DAY_PHRASES):
            which = ("daily SEARCH allowance ('Search Queries per day')"
                     if "search queries" in blob else "a daily quota")
            raise QuotaExceeded(
                f"YouTube {which} exhausted. Note this arrived as "
                f"rateLimitExceeded, which normally means a transient limit; "
                f"the message is what identifies it as per-day. {_RESET_NOTE}"
            ) from exc
        raise RateLimited(
            "YouTube short-term rate limit hit. This is NOT the daily quota and "
            "clears within a minute -- re-run now rather than tomorrow."
        ) from exc


def load_progress(path: Optional[Path] = None) -> set[str]:
    """product_ids already attempted, whether or not they yielded anything."""
    path = path or YOUTUBE_PROGRESS
    if not path.exists():
        return set()
    try:
        return set(json.loads(path.read_text(encoding="utf-8")).get("attempted", []))
    except (json.JSONDecodeError, AttributeError):
        return set()


def _save_progress(attempted: set[str], path: Optional[Path] = None) -> None:
    path = path or YOUTUBE_PROGRESS
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"attempted": sorted(attempted)}, indent=0),
                    encoding="utf-8")


def load_env(path: Optional[Path] = None) -> None:
    """
    Populate os.environ from `.env`.

    Nothing in this project did this. python-dotenv is a declared dependency and
    `.env.example` documents the keys, but no module ever called load_dotenv(),
    so a correctly-filled `.env` still produced "Missing YOUTUBE_API_KEY".
    (DATABASE_URL is read the same way in src/db and has the same problem.)

    The path is explicit rather than left to load_dotenv()'s search, which walks
    up from *this file's* directory and therefore finds the project `.env` no
    matter what the caller passes or what the working directory is -- convenient
    in production, but it means a test cannot isolate itself from the real file.
    """
    path = path or DOTENV_PATH
    if not path.exists():
        return
    try:
        from dotenv import load_dotenv
    except ImportError:  # optional: a real environment variable still works
        return
    load_dotenv(path, override=False)  # never shadow a genuine env var


def get_youtube_client():
    """Build a googleapiclient client from YOUTUBE_API_KEY."""
    try:
        from googleapiclient.discovery import build
    except ImportError as e:
        raise ImportError(
            "google-api-python-client is not installed. Run:\n"
            "    pip install google-api-python-client==2.157.0"
        ) from e

    load_env()
    api_key = os.environ.get("YOUTUBE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Missing YOUTUBE_API_KEY.\n"
            "  1. https://console.cloud.google.com/apis/credentials\n"
            "  2. Create a project (if you don't have one), enable\n"
            "     'YouTube Data API v3', then Create Credentials -> API key\n"
            "  3. Put it in .env:  YOUTUBE_API_KEY=your_key_here\n"
            "  No approval wait -- the key works immediately."
        )
    return build("youtube", "v3", developerKey=api_key)


def search_videos(client, query: str,
                  max_results: int = MAX_VIDEOS_PER_PRODUCT) -> list[dict]:
    """
    One search.list call, cost = 100 units regardless of max_results.

    Returns dicts with `video_id` and `title`. `part="id,snippet"` costs the
    same 100 units as `part="id"` -- search.list is priced per call, not per
    part -- so the title is free, and it is what `video_is_relevant()` needs to
    avoid spending comment quota on a video about something else entirely.

    videoDuration="medium" (4-20 minutes) excludes Shorts at the search
    stage rather than only after the fact. The API's videoDuration filter is
    a one-of-three enum (short/medium/long), not a range, so there is no way
    to ask for "medium or long" in a single call without doubling search
    quota (100 units each) for every product; medium is kept as the single
    filter because it is where product review content actually concentrates
    -- the transcript pipeline's own coverage sample (youtube_transcript.py)
    found real reviews starting at 359 words (a few minutes spoken) while
    Shorts registered 18-33 words, and a >20-minute deep-dive is the rarer
    case this trades away. Unset entirely, the query returned Shorts
    indistinguishable from reviews at the API level, caught only later by
    MIN_TRANSCRIPT_WORDS after spending a fetch on them.
    """
    try:
        resp = client.search().list(
            q=query, part="id,snippet", type="video", maxResults=max_results,
            relevanceLanguage="en", order="relevance", videoDuration="medium",
        ).execute()
    except Exception as e:  # noqa: BLE001 - one bad product must not kill the run
        _raise_if_quota(e)  # ...but an exhausted quota must
        print(f"    search failed for {query!r}: {type(e).__name__}: {e}")
        return []
    out = []
    for item in resp.get("items", []):
        vid = item.get("id", {}).get("videoId")
        if vid:
            out.append({"video_id": vid,
                        "title": (item.get("snippet") or {}).get("title", "")})
    return out


def video_is_relevant(video_title: str, product_title: str,
                      brand: Optional[str] = None) -> bool:
    """
    Does this video plausibly concern this product?

    WHY: search.list returns the best matches for the query, not necessarily
    matches at all. E4a found 34.5% of collected comments do not mention the
    product -- 'AUPET Cute Wish Cat' returned cat videos, 'MarioRetro Gamecube
    Adaptor' returned tokusatsu content. The comments are real, and about
    something else.

    The check is deliberately permissive, requiring only ONE of:
      - the model number appears in the video title (strongest signal), or
      - the brand appears, or
      - two or more distinctive title words appear.

    A stricter rule would discard legitimate roundup videos ("5 best budget
    webcams") that do discuss the product. The asymmetry is intentional: a
    false accept costs one video of mixed-relevance comments, a false reject
    costs the entire product's second source and drops it out of f4 entirely.

    SEPARATORS ARE IGNORED IN THE MATCH (fixed 2026-07-28, from the first live
    run). Creators punctuate brand names however they like. The spot-check's
    single rejection was:

        product  OmniMount OCSBA Universal Sound Bar Mount for 32-Inch or Larger
        video    "Amazing Omni-Mount TV Wall Mount Full Motion Articulation"

    -- a video about exactly this brand, rejected because 'omnimount' is not a
    substring of 'omni-mount'. All three checks failed at once, and two of them
    for reasons that had nothing to do with relevance. Matching on the squashed
    form fixes brand and model; the word rule keeps its original substring test
    and merely gains the squashed form as an additional way to hit, so this
    change can only ever make the check MORE permissive -- the safe direction
    for a filter whose false rejects are the expensive ones.

    THE BRAND CHECK MATCHES TOKEN SPANS, NOT RAW SUBSTRINGS (fixed 2026-08-02).
    Searching the squashed title for a squashed brand is the same mistake
    matcher.brand_of documents and guards against, and it arrived here
    unguarded: 'Best DSLR Camera under 50000' squashes to '...dslrcamera...',
    which contains **RCA**, so every RCA product accepted camera videos. Short
    brands -- RCA, LG, TCL, Mi -- make that routine rather than exotic, and each
    false accept spends 1 unit of search quota plus a comment fetch on a video
    about something else. The span form still matches 'Omni-Mount', which is the
    case the squash was introduced for. The MODEL check keeps the plain
    substring test: _model_number only ever returns a token of 3+ characters
    mixing letters and digits, which does not collide by accident the way a
    three-letter brand does.
    """
    if not video_title:
        return False
    vt = video_title.lower()
    vt_squashed = _squash(video_title)

    model = _model_number(product_title)
    if model and _squash(model) in vt_squashed:
        return True
    if brand and _squash(brand.split()[0]) in _token_spans(video_title):
        return True

    words = {w for w in re.findall(r"[a-z0-9]+", product_title.lower())
             if len(w) >= 4 and w not in _GENERIC_TITLE_WORDS}
    return sum(1 for w in words if w in vt or w in vt_squashed) >= 2


def fetch_comments(client, video_id: str, max_comments: int = MAX_COMMENTS_PER_VIDEO) -> list[dict]:
    """
    Top-level comments only (no reply threads) -- replies are usually
    conversational, not independent opinions, and would double-count one
    commenter's view across a thread.
    """
    out: list[dict] = []
    try:
        resp = client.commentThreads().list(
            videoId=video_id, part="snippet", maxResults=min(max_comments, 100),
            order="relevance", textFormat="plainText",
        ).execute()
    except Exception as e:  # noqa: BLE001
        _raise_if_quota(e)
        msg = str(e)
        if "commentsDisabled" in msg or "disabled comments" in msg.lower():
            print(f"    comments disabled on video {video_id}")
        else:
            print(f"    comment fetch failed for {video_id}: {type(e).__name__}: {e}")
        return out

    for item in resp.get("items", []):
        top = item.get("snippet", {}).get("topLevelComment", {}).get("snippet", {})
        out.append({
            "id": item.get("id"),
            "text": top.get("textDisplay", ""),
            "author_channel_id": (top.get("authorChannelId") or {}).get("value"),
            "published_at": top.get("publishedAt"),
            "like_count": top.get("likeCount", 0),
        })
    return out


def collect_for_product(client, product_id: str, query: str,
                        max_videos: int = MAX_VIDEOS_PER_PRODUCT,
                        max_comments: int = MAX_COMMENTS_PER_VIDEO,
                        product_title: Optional[str] = None,
                        brand: Optional[str] = None,
                        author_channel_ids: Optional[dict[str, str]] = None,
                        about=None,
                        ) -> list[OpinionUnit]:
    """
    Collect opinion units for one product. Never raises on a single failure.

    `product_title` is optional so existing callers and tests keep working; when
    it is absent the relevance check is skipped rather than rejecting everything,
    because "no title to compare against" is not evidence the video is wrong.

    `author_channel_ids`, if given, is filled IN PLACE with
    {author_hash: raw channel id} for every unit collected here. Transient
    only -- never persisted, never attached to a returned OpinionUnit
    (schema.py's rule: author_hash is stored, the raw id never is). This is
    the one place the raw channel id still exists after hashing;
    src/collect/author_profiles.py needs it for a channels.list lookup, and
    nowhere else in the pipeline does. Callers that don't pass it get
    identical behaviour to before this parameter existed.

    `about` (reddit_opencli.thread_matcher, passed by the live path) is the
    stricter test: the video's TITLE must name the product ("Stone 350",
    "WH-1000XM5"). video_is_relevant accepts any video carrying the brand,
    which let a boAt Stone 1800 video and general "review this next"
    comment threads into a boAt Stone 350's evidence (2026-09-28). Roundup
    videos are lost with it; their comments were about other products
    anyway. The batch loader does not pass it, so the frozen corpus is
    unchanged.
    """
    units: list[OpinionUnit] = []
    videos = search_videos(client, query, max_videos)
    time.sleep(REQUEST_SLEEP)

    for video in videos:
        video_id = video["video_id"]
        off_topic = (not about({"title": video["title"]}) if about is not None
                     else product_title and not video_is_relevant(video["title"], product_title, brand))
        if off_topic:
            # Skipped BEFORE fetch_comments, which is the entire point: the
            # comment call is what the quota is spent on, and a video about a
            # different subject contributes only noise to f4.
            print(f"    skipped off-topic video {video_id}: "
                  f"{_console_safe(video['title'][:60])!r}")
            continue
        for c in fetch_comments(client, video_id, max_comments):
            if is_noise(c["text"]) or not c.get("published_at"):
                continue
            channel_id = c["author_channel_id"]
            if author_channel_ids is not None and channel_id:
                author_channel_ids.setdefault(_hash_author(channel_id), channel_id)
            units.append(_make_unit(c["text"], c["published_at"], channel_id,
                                    product_id, video_id, c["id"] or "",
                                    like_count=c.get("like_count")))
        time.sleep(REQUEST_SLEEP)
    return units


def load_products() -> list[dict]:
    if not META_CACHE.exists():
        raise FileNotFoundError(
            f"No product metadata at {META_CACHE}.\n"
            "YouTube search needs a product NAME, not a parent_asin. Run:\n"
            "    python -m src.collect.amazon_meta"
        )
    return [json.loads(l) for l in META_CACHE.open(encoding="utf-8") if l.strip()]


def collect_youtube(
    products: Optional[list[dict]] = None,
    use_cache: bool = True,
    limit_products: Optional[int] = None,
    max_videos_per_product: int = MAX_VIDEOS_PER_PRODUCT,
) -> list[OpinionUnit]:
    products = products or load_products()

    # Resume: quota forces this collection to span several days, so "what have I
    # already asked about" is persistent state, not per-run state.
    attempted = load_progress() if use_cache else set()
    existing = load_from_cache() if (use_cache and YOUTUBE_CACHE.exists()) else []
    # A product with no title is not searchable -- build_search_query has
    # nothing to work from -- so it is filtered out HERE rather than skipped in
    # the loop below. Skipped in the loop, it consumed one of the
    # `limit_products` slots and was never recorded as attempted, so `--limit 5`
    # could spend zero quota and the next run would do the same thing again,
    # indefinitely. This is the same failure the limit_products comment below
    # describes, reached by a different route.
    todo = [p for p in products
            if p["product_id"] not in attempted
            and (p.get("canonical_title") or "").strip()]

    # `limit_products` bounds how many NEW products this run attempts, so it is
    # applied AFTER the resume filter, not before it.
    #
    # Slicing `products` first is wrong on every run but the first, and silently:
    # with 107 products already attempted and the E5 ordering putting the same
    # ones in front, `--limit 5` sliced five already-attempted products, found
    # nothing to do, and reported "Cache hit" without touching the API. That is
    # the exact opposite of what the flag is for -- it exists to spend a SMALL
    # amount of quota, and it was spending none.
    if limit_products:
        todo = todo[:limit_products]

    if not todo:
        print(f"Cache hit: all {len(products)} products already attempted, "
              f"{len(existing)} units in {YOUTUBE_CACHE.name}")
        wanted = {p["product_id"] for p in products}
        return [u for u in existing if u.product_id in wanted]

    limited = " (limited)" if limit_products else ""

    est = estimate_quota(len(todo), max_videos_per_product)
    if attempted:
        remaining = len(products) - len(attempted)
        print(f"Resuming: {len(attempted)} product(s) already attempted, "
              f"{remaining} to go; attempting {len(todo)} this run{limited}.")
    print(f"Quota estimate: {est['total_units']} units and {est['search_calls']} "
          f"search call(s) for {len(todo)} products")
    print(f"  units/day {DAILY_QUOTA} -> {est['days_by_units']} day(s); "
          f"searches/day {DAILY_SEARCH_QUERIES} -> {est['days_by_search']} day(s); "
          f"binding: {est['binding_limit']}")
    print(f"  ~{est['products_per_day']} products/day sustainable, "
          f"~{est['days_needed']} day(s) total")

    client = get_youtube_client()
    seen_text = {_dedup_key(u.text) for u in existing}
    new_units: list[OpinionUnit] = []
    duplicates = 0
    found_for = 0
    exhausted: QuotaExceeded | RateLimited | None = None

    YOUTUBE_CACHE.parent.mkdir(parents=True, exist_ok=True)
    with YOUTUBE_CACHE.open("a", encoding="utf-8") as sink:
        for i, product in enumerate(todo, 1):
            title = product.get("canonical_title") or ""
            if not title:
                continue
            query = build_search_query(title, product.get("brand"))
            print(f"  [{i}/{len(todo)}] {query!r}")
            try:
                units = collect_for_product(client, product["product_id"], query,
                                            max_videos_per_product,
                                            product_title=title,
                                            brand=product.get("brand"))
            except (QuotaExceeded, RateLimited) as e:
                # Both stop the run, but for opposite reasons -- the closing
                # message below is what tells them apart, so a transient limit
                # does not get mistaken for a spent quota day.
                exhausted = e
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
            sink.flush()  # checkpoint per product: quota can end the run anytime

            if kept:
                found_for += 1
            # Recorded even at kept == 0, so tomorrow's resume does not re-spend
            # 100 units re-asking about a product with no YouTube discussion.
            attempted.add(product["product_id"])
            _save_progress(attempted)
            print(f"        {kept} units")

    all_units = existing + new_units
    print(f"\nCollected {len(new_units)} new units this run "
          f"({duplicates} duplicates skipped); {len(all_units)} total")
    print(f"Products with any YouTube coverage this run: {found_for}/{len(todo)}")
    print(f"Written to {YOUTUBE_CACHE.name}")

    if exhausted is not None:
        remaining = len(products) - len(attempted)
        print(f"\n[!] STOPPED: {exhausted}")
        when = ("Re-run now -- this is a transient limit, not the daily quota."
                if isinstance(exhausted, RateLimited) else "Re-run tomorrow.")
        print(f"    {remaining} product(s) still to do. {when}")

    wanted = {p["product_id"] for p in products}
    return [u for u in all_units if u.product_id in wanted]


def summarise(units: list[OpinionUnit]) -> None:
    from collections import Counter
    from src.trust.constants import N_SRC

    if not units:
        print("No YouTube units collected.")
        return
    per_product = Counter(u.product_id for u in units)
    enough = sum(1 for c in per_product.values() if c >= N_SRC)
    words = sorted(len(u.text.split()) for u in units)

    print("\n--- YouTube summary ---")
    print(f"  units                  {len(units)}")
    print(f"  products covered       {len(per_product)}")
    print(f"  distinct channels      {len({u.author_hash for u in units})}")
    print(f"  words/unit             median {words[len(words)//2]}, max {words[-1]}")
    print(f"  products with >= {N_SRC}    {enough}/{len(per_product)}")
    print(f"\n  Only those {enough} contribute to f4 -- same N_SRC gate as every")
    print("  other source, for the same reason: below it a 3-bin distribution")
    print("  is too noisy for the divergence to mean anything.")


def annotation_product_ids(out_dir: Optional[Path] = None) -> list[str]:
    """
    product_ids in the E5 annotation set, in sheet order. Empty if the set has
    not been built yet.
    """
    path = (out_dir or (DATA_DIR / "annotation")) / "annotation_a.csv"
    if not path.exists():
        return []
    import csv
    with path.open(encoding="utf-8", newline="") as f:
        return [row["product_id"] for row in csv.DictReader(f) if row.get("product_id")]


def order_products(products: list[dict], annotation_first: bool = True) -> list[dict]:
    """
    Decide what the day's quota buys.

    meta_cache order is the order products happened to appear in a 5.2 GB file --
    arbitrary. At ~102 units per product against 10,000/day, one day covers about
    98 of 300 products, so the ordering picks which two thirds go uncollected
    today. The E5 annotation products come first: they are the ones where a
    second source is actually load-bearing (f4 cannot be computed, and the
    `contradictory` stratum cannot be populated, without them).
    """
    if not annotation_first:
        return products
    priority = annotation_product_ids()
    if not priority:
        return products
    rank = {pid: i for i, pid in enumerate(priority)}
    in_set = sorted((p for p in products if p["product_id"] in rank),
                    key=lambda p: rank[p["product_id"]])
    rest = [p for p in products if p["product_id"] not in rank]
    print(f"Prioritising {len(in_set)} E5 annotation product(s) ahead of "
          f"{len(rest)} other(s).")
    return in_set + rest


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Collect YouTube comments")
    ap.add_argument("--limit", type=int, default=None,
                    help="stop after this many products (quota control)")
    ap.add_argument("--no-annotation-first", action="store_true",
                    help="do not reorder to put E5 annotation products first")
    args = ap.parse_args()

    try:
        ordered = order_products(load_products(),
                                annotation_first=not args.no_annotation_first)
        summarise(collect_youtube(ordered, limit_products=args.limit))
    except (RuntimeError, FileNotFoundError, ImportError) as e:
        print(f"\n{e}")
        raise SystemExit(1)
