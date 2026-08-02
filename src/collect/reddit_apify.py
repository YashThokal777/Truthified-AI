"""
Reddit collection via the Apify actor `automation-lab/reddit-scraper`.

READ THIS BEFORE RUNNING -- it is not the same thing as `reddit_loader.py`.

`reddit_loader.py` talks to Reddit's own API and is blocked pending the Data
Access Request. This module talks to a THIRD-PARTY SCRAPER that reaches Reddit
without an API key. Running it is a deliberate departure from the position
`reddit_research_proposal.md` states to Reddit in writing -- that data is used
"only through the officially sanctioned program and its API".

That is a decision for the project owner, not for this file to make. What this
file does insist on is that the departure is recorded rather than laundered:
every record written carries `"collection_method": "third_party_scraper"`, and
`write_provenance()` drops a PROVENANCE.md next to the data. Report this corpus
as third-party-scraped and distinct from any API-collected corpus.

WHAT THIS CORPUS IS FOR
    A standalone RAG / ChromaDB knowledge base over popular consumer
    electronics. It is NOT part of the 300-product Amazon corpus: these terms
    have no parent_asin, so nothing here joins to Amazon or YouTube units and
    none of it feeds f4 cross-platform agreement. Keeping the two apart is the
    point -- see `reddit_terms.py`.

KNOWN DATA LIMITATION -- SCORES ARE MOSTLY ZERO
    Verified 2026-07-30 on live output. The actor returns
    `score: 0` / `upvoteRatio: 0` for most posts and nearly all comments, and
    says so itself in a per-record `warnings` field:

        "Score/upvoteRatio are best-effort and may be 0 when Reddit does not
         expose vote data publicly."

    Consequences, none of them optional to think about:
      * The `MIN_SCORE` noise filter in `reddit_loader.py` is INERT here. A
        heavily-downvoted comment arrives indistinguishable from a good one.
        Text-based noise filtering does the whole job -- see `is_noise`.
      * f2 reviewer credibility gets one fewer real signal than the four the
        spec assumes for Reddit. Shrinkage handles it, but do not claim four.
      * Do not report vote-weighted anything from this corpus. A mean score of
        ~0 is a scraping artefact, not a finding about Reddit.

    `score_observed` is set per record so downstream code can tell "genuinely
    zero" from "not exposed" instead of guessing.

SELFTEXT NEEDS CLEANING
    Post bodies arrive with RSS boilerplate glued on:
        "...worth it? submitted by /u/name to r/sub [link] [comments]"
    `clean_selftext` strips it. Left in, it would put a username and subreddit
    name into every single post body and skew any tf-idf or embedding built on
    this corpus.

COST -- REAL NUMBERS, MEASURED
    Pay-per-event on the FREE tier: $0.00115/post, $0.000575/comment,
    $0.003/run. Measured 2026-07-30: one term at 70 posts / 10 comments
    yields ~400 records (~70 posts + ~330 comments) in ~4 minutes.

    Full 261-term sweep, extrapolated:
        posts     261 x  70  = 18,270  x $0.00115  = $21.01
        comments  261 x ~330 = 86,130  x $0.000575 = $49.52
        runs                                       ~ $0.10
        TOTAL                                      ~ $70

    The Apify free plan includes ~$5 of monthly usage. A full sweep WILL stop
    partway on a free plan. `--max-cost` exists so it stops where you chose
    rather than where the balance ran out; the checkpoint means you can top up
    and resume without re-paying for what you already have.

RUN IT
    export APIFY_TOKEN=...          # https://console.apify.com/account/integrations
    python -m src.collect.reddit_apify --estimate      # cost only, no spend
    python -m src.collect.reddit_apify --limit 5       # small real run first
    python -m src.collect.reddit_apify --max-cost 20   # bounded full sweep

    Resumable: completed terms are recorded in reddit_apify_progress.json and
    skipped on re-run. Interrupt freely.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Optional

import requests

from src.collect.reddit_terms import PRODUCT_TERMS, TERM_LOOKUP

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

ACTOR_ID = "automation-lab~reddit-scraper"
API_BASE = "https://api.apify.com/v2"

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
OUT_DIR = DATA_DIR / "reddit_apify"
RAW_CACHE = OUT_DIR / "reddit_apify_raw.jsonl"
PROGRESS = OUT_DIR / "reddit_apify_progress.json"

# COLLECTION PROFILES -- the cost dial.
#
# Comments dominate the bill: at "full" they are ~70% of it, because a term
# yields ~70 posts but ~317 comments. So the cheap lever is comments per post,
# not posts per term, and cutting posts first would throw away product coverage
# to save the smaller half of the cost.
#
# Costs below are per term, derived from a measured run (2026-07-30: 70 posts /
# 10 comments -> 387 records, ~4.5 comments per post before the cap bites).
#
#   profile   posts  comments  $/term   261 terms   fits $5 free tier?
#   full        70      10      $0.263    ~$71       ~18 terms
#   lean        30       5      $0.095    ~$25       ~52 terms
#   minimal     20       3      $0.055    ~$15       ~90 terms
#
# "lean" is the honest default for a corpus this wide: 30 threads per product is
# already more discussion than most of these products generate, and the tail of
# a Reddit search is padded with loosely-related hits anyway (which is why
# `filterKeywords` exists in the actor and why recall here is not the binding
# constraint). Use "full" for the products you actually intend to analyse deeply.
PROFILES: dict[str, tuple[int, int]] = {
    "full": (70, 10),      # the brief's number
    "lean": (30, 5),
    "minimal": (20, 3),
}
DEFAULT_PROFILE = "lean"

POSTS_PER_TERM, COMMENTS_PER_POST = PROFILES[DEFAULT_PROFILE]
COMMENT_DEPTH = 1            # top-level only: replies double-count one opinion
POLL_INTERVAL = 15           # seconds between status checks
RUN_TIMEOUT = 3600           # seconds before abandoning a run

# ONE TERM PER RUN. Batching several search URLs into a run is cheaper by
# $0.003 a time and was the original design, but the actor's output carries no
# field saying which query produced a record -- so attribution had to be guessed
# from the text, and on a real 3-term dump the guess put Roborock comments under
# "Apple AirPods Max". Paying $0.78 across the full sweep to know which product
# a comment is about is not a trade worth thinking about twice.
TERMS_PER_RUN = 1

# Runs are started concurrently to get the wall-clock back that one-term-per-run
# gives up. Measured: ~4.5 min per term, so 261 terms sequentially is ~20 hours;
# at 6 concurrent it is ~3.5. Raise only if your Apify plan's concurrent-run and
# memory limits allow -- exceeding them makes runs queue, not fail, so the
# symptom is mysterious slowness rather than an error.
CONCURRENCY = 6

# Measured 2026-07-30, used only for --estimate and the --max-cost guard.
PRICE_PER_POST = 0.00115
PRICE_PER_COMMENT = 0.000575
PRICE_PER_RUN = 0.003

# Measured: ~4.5 comments actually returned per post, before the per-post cap
# applies. Used only for --estimate; real spend is counted from real records.
COMMENTS_PER_POST_ACTUAL = 4.5

# Apify free plan, verified against apify.com/pricing on 2026-07-30: $5 of
# prepaid usage per billing cycle, no rollover, runs blocked (not billed) when
# it is gone. Named here so --estimate can say what it means for you.
FREE_TIER_BUDGET = 5.00

MIN_WORDS = 8                # below this there is no analysable opinion
DELETED_AUTHORS = {"[deleted]", "[removed]", "AutoModerator", None, ""}

# Reddit's RSS output appends this to every post body.
#
# The "to r/sub" half is OPTIONAL and that is not a hypothetical: search-scraped
# posts arrive as "submitted by /u/x to r/y [link] [comments]", but posts
# scraped directly by URL (see reddit_apify_urls.py) arrive as
# "submitted by /u/x [link] [comments]" with no subreddit at all. Requiring the
# subreddit meant the tail survived on every hand-picked post, leaving a
# username glued to the end of each body -- silently, because the text still
# looked fine at a glance.
_RSS_TAIL = re.compile(
    r"\s*submitted by\s*/u/\S+(?:\s*to\s*r/\S+)?\s*(?:\[link\])?\s*(?:\[comments\])?\s*$",
    re.I,
)

NOISE_PATTERNS = [
    re.compile(r"^\s*(?:i am a bot|this is a bot|beep boop)", re.I),
    re.compile(r"your (?:post|comment) (?:has been|was) removed", re.I),
    re.compile(r"^\s*!?(?:remindme|good bot|bad bot|thanks?!?)\s*$", re.I),
]


class ApifyError(RuntimeError):
    """Actor run failed, timed out, or the API refused us."""


# --------------------------------------------------------------------------
# Text hygiene
# --------------------------------------------------------------------------

def clean_selftext(text: str) -> str:
    """Strip the RSS 'submitted by /u/x to r/y [link] [comments]' tail."""
    if not text:
        return ""
    return _RSS_TAIL.sub("", text).strip()


def is_noise(text: str) -> bool:
    """
    Text-only noise test. Deliberately does NOT take a score argument: scores
    from this actor are ~always 0 (see module docstring), so a score-based
    filter here would look like it was doing something while doing nothing.
    """
    if not text:
        return True
    stripped = text.strip()
    if len(stripped.split()) < MIN_WORDS:
        return True
    return any(p.search(stripped) for p in NOISE_PATTERNS)


# --------------------------------------------------------------------------
# Apify client
# --------------------------------------------------------------------------

def _token() -> str:
    """
    APIFY_TOKEN, from a real environment variable or from `.env`.

    Reuses `youtube_loader.load_env` rather than reimplementing it -- that
    function exists precisely because a correctly-filled `.env` used to produce
    "missing key" errors across this project, and a second loader here would be
    a second place for that to go wrong.
    """
    from src.collect.youtube_loader import load_env

    load_env()
    tok = os.environ.get("APIFY_TOKEN", "").strip()
    if not tok:
        raise ApifyError(
            "APIFY_TOKEN is not set.\n\n"
            "Get one (free account, no card needed):\n"
            "  https://console.apify.com/settings/integrations\n\n"
            "Then either add it to .env, which is gitignored:\n"
            "  APIFY_TOKEN=apify_api_...\n"
            "or export it for one shell session:\n"
            "  export APIFY_TOKEN=apify_api_...        # macOS/Linux\n"
            '  $env:APIFY_TOKEN="apify_api_..."        # PowerShell\n\n'
            "Only the collector needs it. The analyser "
            "(src.intelligence.reddit_product_intel) reads from disk and needs "
            "no token at all."
        )
    return tok


def _search_url(term: str) -> str:
    from urllib.parse import quote_plus
    return f"https://www.reddit.com/search/?q={quote_plus(term)}&sort=relevance&t=all"


def start_run(terms: list[str], session: requests.Session,
              profile: str = DEFAULT_PROFILE) -> str:
    posts, comments = PROFILES[profile]
    payload = {
        "urls": [_search_url(t) for t in terms],
        "sort": "relevance",
        "timeFilter": "all",
        "maxPostsPerSource": posts,
        "includeComments": True,
        "maxCommentsPerPost": comments,
        "commentDepth": COMMENT_DEPTH,
        "deduplicatePosts": True,
        "outputFormat": "default",
    }
    resp = session.post(
        f"{API_BASE}/acts/{ACTOR_ID}/runs",
        params={"token": _token()},
        json=payload,
        timeout=60,
    )
    if resp.status_code >= 300:
        raise ApifyError(f"could not start run: HTTP {resp.status_code} {resp.text[:400]}")
    return resp.json()["data"]["id"]


def wait_for_run(run_id: str, session: requests.Session) -> dict:
    """Poll until terminal. Returns the run object."""
    deadline = time.time() + RUN_TIMEOUT
    while time.time() < deadline:
        resp = session.get(
            f"{API_BASE}/actor-runs/{run_id}", params={"token": _token()}, timeout=60
        )
        if resp.status_code >= 300:
            raise ApifyError(f"status check failed: HTTP {resp.status_code}")
        run = resp.json()["data"]
        status = run["status"]
        if status in ("SUCCEEDED", "FAILED", "ABORTED", "TIMED-OUT"):
            if status != "SUCCEEDED":
                # Partial data is still on the dataset and still paid for --
                # the caller downloads it rather than discarding it.
                print(f"    run ended {status}; keeping whatever it produced")
            return run
        time.sleep(POLL_INTERVAL)
    raise ApifyError(f"run {run_id} still going after {RUN_TIMEOUT}s")


def iter_dataset(dataset_id: str, session: requests.Session,
                 page: int = 1000) -> Iterator[dict]:
    """Stream a dataset page by page so a large run never lands in memory whole."""
    offset = 0
    while True:
        resp = session.get(
            f"{API_BASE}/datasets/{dataset_id}/items",
            params={"token": _token(), "offset": offset, "limit": page, "clean": "true"},
            timeout=180,
        )
        if resp.status_code >= 300:
            raise ApifyError(f"dataset fetch failed: HTTP {resp.status_code}")
        batch = resp.json()
        if not batch:
            return
        yield from batch
        offset += len(batch)
        if len(batch) < page:
            return


# --------------------------------------------------------------------------
# Normalisation
# --------------------------------------------------------------------------

def _iso(ts: Optional[str]) -> Optional[str]:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone(
            timezone.utc
        ).isoformat()
    except (ValueError, AttributeError):
        return ts


def normalise(record: dict, term: str) -> Optional[dict]:
    """
    Actor record -> our schema. Returns None for anything unusable.

    `score_observed` records whether Reddit actually exposed a vote count, so
    downstream code can distinguish a real zero from a withheld one instead of
    quietly averaging scraping artefacts into a statistic.
    """
    brand, category = TERM_LOOKUP.get(term, ("", ""))
    kind = record.get("type")
    warnings = record.get("warnings") or []
    score_hidden = any("best-effort" in str(w) for w in warnings)
    score = record.get("score") or 0

    if kind == "post":
        body = clean_selftext(record.get("selfText") or "")
        title = (record.get("title") or "").strip()
        # A title alone is a question, not an opinion -- keep the post as a
        # container for its comments, but only treat it as an opinion unit when
        # it has a real body. `is_opinion_unit` is what the analyser filters on.
        return {
            "kind": "post",
            "search_term": term,
            "brand": brand,
            "category": category,
            "id": record.get("id"),
            "title": title,
            "text": body,
            "is_opinion_unit": bool(body) and not is_noise(body),
            "author": record.get("author") or None,
            "subreddit": record.get("subreddit") or "",
            "score": score,
            "score_observed": not score_hidden,
            "num_comments": record.get("numComments") or 0,
            "created_at": _iso(record.get("createdAt")),
            "url": record.get("permalink") or record.get("url") or "",
            "collection_method": "third_party_scraper",
            "scraped_at": _iso(record.get("scrapedAt")),
        }

    if kind == "comment":
        body = (record.get("body") or "").strip()
        author = record.get("author")
        if author in DELETED_AUTHORS or is_noise(body):
            return None
        return {
            "kind": "comment",
            "search_term": term,
            "brand": brand,
            "category": category,
            "id": record.get("id"),
            "post_id": record.get("postId"),
            "post_title": record.get("postTitle") or "",
            "text": body,
            "is_opinion_unit": True,
            "author": author,
            "subreddit": record.get("subreddit") or "",
            "score": score,
            "score_observed": not score_hidden,
            "created_at": _iso(record.get("createdAt")),
            "url": record.get("permalink") or "",
            "collection_method": "third_party_scraper",
            "scraped_at": _iso(record.get("scrapedAt")),
        }

    return None


def term_for(record: dict, terms: list[str]) -> Optional[str]:
    """
    Guess which search term produced a record, for dumps where that was not
    recorded. Returns None when nothing matches.

    THIS IS A FALLBACK AND IT IS NOT GOOD. Measured on a real 3-term dump it
    misfiled Roborock comments under "Apple AirPods Max", because an earlier
    version resolved ties by list order and every non-matching record therefore
    collected the first term in the list. Now a term must actually appear in the
    text to win, and no match means None rather than a confident wrong answer.

    The real collector does not rely on this at all: it runs ONE term per Apify
    run, so attribution comes from the run itself. Use `--term` on the importer
    whenever the dump's origin is known. Reach for `--auto` only for a mixed
    dump you cannot otherwise split, and expect errors in the output.
    """
    if len(terms) == 1:
        return terms[0]
    haystack = " ".join(
        str(record.get(f) or "")
        for f in ("title", "postTitle", "selfText", "body", "subreddit")
    ).lower()

    best: Optional[str] = None
    best_key = (0.0, 0)
    for t in terms:
        tokens = [tok for tok in t.lower().split() if len(tok) > 2]
        if not tokens:
            continue
        hits = sum(1 for tok in tokens if tok in haystack)
        if hits == 0:
            continue                      # no evidence -> not a candidate
        # Fraction of the term actually present, then term length as a
        # tie-break, so "Roborock S8" beats a bare "Roborock" match.
        key = (hits / len(tokens), len(tokens))
        if key > best_key:
            best, best_key = t, key
    return best


# --------------------------------------------------------------------------
# Progress
# --------------------------------------------------------------------------

def load_progress() -> dict:
    if not PROGRESS.exists():
        return {"completed": [], "spend_usd": 0.0, "posts": 0, "comments": 0}
    try:
        return json.loads(PROGRESS.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {"completed": [], "spend_usd": 0.0, "posts": 0, "comments": 0}


def save_progress(state: dict) -> None:
    PROGRESS.parent.mkdir(parents=True, exist_ok=True)
    PROGRESS.write_text(json.dumps(state, indent=2), encoding="utf-8")


def write_provenance() -> None:
    """A note next to the data, so its origin survives being copied around."""
    (OUT_DIR).mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "PROVENANCE.md").write_text(
        "# Provenance -- Reddit Apify corpus\n\n"
        f"Collected: {datetime.now(timezone.utc).date().isoformat()}\n"
        "Method: **third-party scraper** (Apify actor `automation-lab/reddit-scraper`)\n"
        "Reddit official API: **not used**\n\n"
        "This corpus was NOT collected through Reddit's sanctioned research\n"
        "programme. `reddit_research_proposal.md` states to Reddit that data is\n"
        "used \"only through the officially sanctioned program and its API\";\n"
        "this corpus is a documented departure from that and must be reported\n"
        "as third-party-scraped wherever it appears.\n\n"
        "It is separate from the 300-product Amazon corpus, carries no\n"
        "`parent_asin`, and does not feed f4 cross-platform agreement.\n\n"
        "## Known limitations\n\n"
        "- **Vote scores are mostly unavailable.** The actor returns `score: 0`\n"
        "  when Reddit withholds vote data. Records carry `score_observed` so a\n"
        "  real zero is distinguishable from a withheld one. Do not report\n"
        "  vote-weighted statistics from this corpus.\n"
        "- **Comment depth is 1** (top-level only), so one person's opinion is\n"
        "  counted once rather than once per reply.\n"
        "- **Search recall is Reddit's, not ours.** A term returning few posts\n"
        "  may be genuinely undiscussed or may be a search-ranking artefact;\n"
        "  the two are not separable from this data.\n",
        encoding="utf-8",
    )


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------

def estimate(n_terms: int, profile: str = DEFAULT_PROFILE) -> float:
    posts, cap = PROFILES[profile]
    comments = posts * min(COMMENTS_PER_POST_ACTUAL, cap)
    return (
        n_terms * posts * PRICE_PER_POST
        + n_terms * comments * PRICE_PER_COMMENT
        + n_terms * PRICE_PER_RUN          # one run per term
    )


def print_estimate(n_terms: int) -> None:
    """Every profile side by side, with what the free tier actually buys."""
    print(f"{n_terms} search terms\n")
    print(f"{'profile':<10}{'posts':>7}{'comments':>10}{'$/term':>10}"
          f"{'total':>10}   free tier ($5) covers")
    for name in ("full", "lean", "minimal"):
        posts, cap = PROFILES[name]
        total = estimate(n_terms, name)
        per = total / n_terms
        covered = int(FREE_TIER_BUDGET / per)
        star = "  <- default" if name == DEFAULT_PROFILE else ""
        print(f"{name:<10}{posts:>7}{cap:>10}{per:>10.3f}{total:>10.2f}"
              f"   {min(covered, n_terms)} terms{star}")
    print(f"\nFree plan: $5 per billing cycle, no rollover, runs blocked (not")
    print(f"billed) once spent. Verified at apify.com/pricing on 2026-07-30.")
    print(f"Students get 30% off Starter/Scale -- apify.com/resources/universities")


def collect(limit: Optional[int] = None, max_cost: Optional[float] = None,
            resume: bool = True, profile: str = DEFAULT_PROFILE) -> None:
    state = load_progress() if resume else {
        "completed": [], "spend_usd": 0.0, "posts": 0, "comments": 0
    }
    done = set(state["completed"])

    terms = [t for t, _, _ in PRODUCT_TERMS]
    todo = [t for t in terms if t not in done]
    if limit:
        todo = todo[:limit]

    if not todo:
        print(f"Nothing to do: all {len(terms)} terms already collected.")
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_provenance()

    posts_n, comments_n = PROFILES[profile]
    print(f"{len(todo)} terms to collect ({len(done)} already done).")
    print(f"Profile '{profile}': {posts_n} posts/term, {comments_n} comments/post")
    print(f"Estimated additional cost: ${estimate(len(todo), profile):.2f}")
    if max_cost is not None:
        print(f"Hard stop at ${max_cost:.2f} (spent so far: ${state['spend_usd']:.2f})")
    print()

    lock = threading.Lock()
    stop = threading.Event()

    def one_term(term: str) -> None:
        """Start, wait, download, write. Runs on a worker thread."""
        if stop.is_set():
            return
        session = requests.Session()   # one per thread; Session isn't thread-safe
        try:
            run_id = start_run([term], session, profile)
            run = wait_for_run(run_id, session)
        except ApifyError as e:
            print(f"  [{term}] FAILED: {e}")
            return

        dataset_id = run.get("defaultDatasetId") or ""
        if not dataset_id:
            print(f"  [{term}] no dataset produced")
            return

        # Buffer this term's records, then take the lock once. Holding it across
        # a paginated download would serialise the very thing concurrency is for.
        rows: list[str] = []
        posts = comments = 0
        try:
            for raw in iter_dataset(dataset_id, session):
                rec = normalise(raw, term)   # term is known -- no guessing
                if rec is None:
                    continue
                rows.append(json.dumps(rec, ensure_ascii=False))
                if rec["kind"] == "post":
                    posts += 1
                else:
                    comments += 1
        except ApifyError as e:
            print(f"  [{term}] download failed: {e}")
            return

        spend = posts * PRICE_PER_POST + comments * PRICE_PER_COMMENT + PRICE_PER_RUN
        with lock:
            with RAW_CACHE.open("a", encoding="utf-8") as sink:
                sink.write("\n".join(rows) + ("\n" if rows else ""))
            state["spend_usd"] = round(state["spend_usd"] + spend, 4)
            state["posts"] += posts
            state["comments"] += comments
            state["completed"].append(term)
            save_progress(state)          # checkpoint per term
            print(f"  [{term}] {posts} posts, {comments} comments "
                  f"(+${spend:.2f}, total ${state['spend_usd']:.2f})")
            if max_cost is not None and state["spend_usd"] >= max_cost:
                if not stop.is_set():
                    print(f"\nBudget ${max_cost:.2f} reached -- no new runs will "
                          f"start. In-flight runs finish and are saved.")
                stop.set()

    with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
        futures = [pool.submit(one_term, t) for t in todo]
        try:
            for f in as_completed(futures):
                f.result()
        except KeyboardInterrupt:
            stop.set()
            for f in futures:
                f.cancel()
            raise

    print(f"\nDone. {state['posts']} posts, {state['comments']} comments, "
          f"${state['spend_usd']:.2f} spent.")
    print(f"Raw records: {RAW_CACHE}")
    print("Next: python -m src.intelligence.reddit_product_intel")


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--limit", type=int, help="only collect the first N pending terms")
    ap.add_argument("--max-cost", type=float, help="stop once estimated spend hits this")
    ap.add_argument("--no-resume", action="store_true", help="ignore existing progress")
    ap.add_argument("--estimate", action="store_true", help="print costs and exit")
    ap.add_argument("--profile", choices=sorted(PROFILES), default=DEFAULT_PROFILE,
                    help=f"depth vs cost (default: {DEFAULT_PROFILE})")
    args = ap.parse_args(argv)

    if args.estimate:
        print_estimate(args.limit or len(PRODUCT_TERMS))
        return 0

    try:
        collect(limit=args.limit, max_cost=args.max_cost,
                resume=not args.no_resume, profile=args.profile)
    except ApifyError as e:
        print(f"\n{e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nInterrupted. Progress saved -- re-run to resume.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
