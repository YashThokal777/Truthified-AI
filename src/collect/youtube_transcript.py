"""
Video transcripts: the creator's own product review, which this project
collected everything AROUND and never collected itself.

WHY THIS EXISTS
    youtube_loader.py's docstring states the original decision plainly:
    "Comments on product review/demo videos -- not the videos themselves. A
    video's title and description are the CREATOR's opinion (usually the one
    paid to make the video, hence low lambda); the comments are the
    audience's."

    That reasoning is sound about titles and descriptions, which are
    marketing copy. It does not hold for the TRANSCRIPT. A ten-minute review
    video is the single most product-focused evidence on the platform -- the
    reviewer describing battery life, heat, build quality, and what annoyed
    them -- and the project was discarding it while keeping the comment
    section underneath, which E17's error analysis then found to be full of
    "thanks for the tutorial" and giveaway chatter being scored as product
    sentiment.

    So the sponsorship concern is real and is handled (see
    src/intelligence/transcript_evidence.py and the lambda split in
    constants.py), rather than used as a reason to throw the evidence away.

TWO LAYERS, AND WHY THEY ARE SEPARATE FILES
    RAW_CACHE (this module) holds the fetched transcript verbatim: every
    segment, its start time, the language. UNIT_CACHE (built by
    transcript_evidence.py) holds the OpinionUnit-shaped rows the rest of
    the pipeline reads.

    Separate because fetching is the expensive, rate-limited, un-repeatable
    step and extraction is the cheap one that will be tuned repeatedly. A
    single file would mean re-fetching 452 videos every time a passage rule
    changes -- and this endpoint blocks IPs (see IpBlocked below), so a
    careless re-fetch loop is not merely slow, it can cost the ability to
    collect at all.

NOT THE YOUTUBE DATA API -- A DIFFERENT SERVICE WITH A DIFFERENT LIMIT
    youtube_loader.py is bounded by a 10,000-unit/day quota and a separate
    per-day search ceiling. This module touches none of that: it reads the
    timedtext endpoint, which costs no quota. It is instead bounded by IP
    rate limiting, which is why FETCH_THROTTLE_S exists and why IpBlocked /
    RequestBlocked ABORT the run rather than being recorded per-video. A
    block is a fact about our network, not about the video, and writing it
    into the cache as if it were "this video has no transcript" would
    silently and permanently mark good videos as empty.

COVERAGE IS A REAL NUMBER AND MUST TRAVEL WITH THE FEATURE
    Measured on a 16-video sample, 2026-08-29: 13 of 16 fetched (81%).
    Failures were NoTranscriptFound and TranscriptsDisabled -- both ordinary
    and both permanent for that video. Two more returned 18 and 33 words
    (YouTube Shorts), which is why MIN_TRANSCRIPT_WORDS exists: a 20-word
    auto-caption is not a product review, and admitting it would put a unit
    with almost no content on the same footing as a 2,800-word teardown.

    Run `--coverage` for the current corpus-wide figure rather than quoting
    the sample.

LANGUAGE
    The sample returned language_code "en" even for Indian products, but
    that is not guaranteed. A Hindi transcript scored by
    cardiffnlp/twitter-roberta (English-only, see sentiment.py) would
    produce confident nonsense, so non-English transcripts are EXCLUDED and
    COUNTED rather than scored. The count is the honest coverage caveat;
    silently scoring them would be the failure this project keeps
    documenting elsewhere.

Run:
    python -m src.collect.youtube_transcript --fetch
    python -m src.collect.youtube_transcript --coverage
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
YOUTUBE_CACHE = DATA_DIR / "youtube_cache.jsonl"
RAW_CACHE = DATA_DIR / "youtube_transcript_raw.jsonl"

# A transcript shorter than this is a Short or a clip, not a review. Measured:
# two of sixteen sampled videos returned 18 and 33 words. 150 is deliberately
# well above those and well below the 359-word smallest real review in the
# same sample, so it separates the two populations rather than splitting one.
MIN_TRANSCRIPT_WORDS = 150

# Only languages the sentiment/ABSA models actually handle. See LANGUAGE above.
ALLOWED_LANGUAGES = ("en",)

# Politeness delay between fetches. The endpoint rate-limits by IP and the
# library raises IpBlocked/RequestBlocked when it has had enough; this is the
# cheap insurance against provoking that across a 452-video run.
FETCH_THROTTLE_S = 0.6

_WATCH_RE = re.compile(r"watch\?v=([\w-]{11})")

# Terminal per-video outcomes. Anything here is written to the cache and never
# retried, because re-asking cannot change the answer.
PERMANENT = ("ok", "no_transcript", "disabled", "too_short", "non_english")


def video_ids_by_product(cache: Optional[Path] = None) -> dict[str, str]:
    """
    {video_id: product_id} for every video the comment collector touched.

    The video id is recovered from each comment's `source_url` rather than
    stored separately, because that is where youtube_loader already puts it
    (`watch?v=<id>&lc=<comment id>`) and adding a parallel field would give
    two places for the same fact to disagree.
    """
    cache = cache or YOUTUBE_CACHE
    out: dict[str, str] = {}
    if not cache.exists():
        return out
    with cache.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            m = _WATCH_RE.search(rec.get("source_url") or "")
            if m:
                out.setdefault(m.group(1), rec["product_id"])
    return out


def earliest_comment_per_video(cache: Optional[Path] = None) -> dict[str, str]:
    """
    {video_id: earliest comment timestamp} -- the proxy for when the video
    was published.

    The transcript endpoint returns no publication date, and OpinionUnit
    needs a timestamp for f5. The first comment under a video is a decent
    lower bound on its publication, and the schema already has the honest
    way to say so: `timestamp_inherited = True` marks a timestamp BORROWED
    from a coarser container, which is exactly this. Without it a transcript
    unit would either carry no date (losing it from f5 entirely) or carry a
    fabricated one presented as observed.
    """
    cache = cache or YOUTUBE_CACHE
    out: dict[str, str] = {}
    if not cache.exists():
        return out
    with cache.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            m = _WATCH_RE.search(rec.get("source_url") or "")
            ts = rec.get("timestamp")
            if not m or not ts:
                continue
            vid = m.group(1)
            if vid not in out or ts < out[vid]:
                out[vid] = ts
    return out


def load_raw_cache(path: Optional[Path] = None) -> dict[str, dict]:
    """{video_id: record} for everything already fetched, success or not."""
    path = path or RAW_CACHE
    out: dict[str, dict] = {}
    if not path.exists():
        return out
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rec = json.loads(line)
                out[rec["video_id"]] = rec
    return out


def _classify(exc: Exception) -> str:
    """
    Map a library exception to one of this module's statuses.

    Matched on class NAME rather than by importing each class: the library
    has moved these between modules across versions, and a hard import that
    breaks on upgrade would take the whole collector down for a taxonomy
    change. The three buckets below are all this module needs.
    """
    name = type(exc).__name__
    if name == "TranscriptsDisabled":
        return "disabled"
    if name == "NoTranscriptFound":
        return "no_transcript"
    if name in ("IpBlocked", "RequestBlocked"):
        return "blocked"
    return "error"


def fetch_one(video_id: str, product_id: str, api=None) -> dict:
    """
    Fetch one transcript and return a cache record.

    Never raises for an ordinary per-video failure -- a video with captions
    off is a normal fact about the corpus, not an error condition. `blocked`
    IS returned as a status so the caller can stop the run; see fetch_all.
    """
    if api is None:
        from youtube_transcript_api import YouTubeTranscriptApi

        api = YouTubeTranscriptApi()

    base = {"video_id": video_id, "product_id": product_id,
            "fetched_at": datetime.now(timezone.utc).isoformat()}
    try:
        fetched = api.fetch(video_id)
        segments = [{"start": round(float(s.start), 2), "text": s.text}
                    for s in fetched]
    except Exception as exc:  # classified, never blindly swallowed
        return {**base, "status": _classify(exc), "detail": type(exc).__name__}

    lang = getattr(fetched, "language_code", None)
    n_words = sum(len(s["text"].split()) for s in segments)
    rec = {**base, "language_code": lang, "n_segments": len(segments),
           "n_words": n_words, "segments": segments}

    # Order matters: report the MOST specific reason a transcript is unusable.
    # A 40-word Hindi Short is recorded as non_english, not too_short, because
    # language is the reason it could never be used even at full length.
    if lang not in ALLOWED_LANGUAGES:
        rec["status"] = "non_english"
    elif n_words < MIN_TRANSCRIPT_WORDS:
        rec["status"] = "too_short"
    else:
        rec["status"] = "ok"
    return rec


def fetch_all(limit: Optional[int] = None, throttle: float = FETCH_THROTTLE_S,
              retry_errors: bool = False, path: Optional[Path] = None) -> dict:
    """
    Fetch every not-yet-cached video, appending to RAW_CACHE as it goes.

    Appends per video rather than writing once at the end: a run over 452
    videos that is interrupted -- by a block, a network drop, or Ctrl-C --
    must not lose everything fetched so far, because refetching is exactly
    the thing this endpoint punishes.

    STOPS IMMEDIATELY on a block. See this module's docstring: a block is a
    fact about our IP, and recording it per-video would permanently poison
    good videos with a failure that was never theirs.
    """
    path = path or RAW_CACHE
    cached = load_raw_cache(path)
    wanted = video_ids_by_product()

    todo = []
    for vid, pid in sorted(wanted.items()):
        prev = cached.get(vid)
        if prev is None:
            todo.append((vid, pid))
        elif retry_errors and prev.get("status") == "error":
            todo.append((vid, pid))
    if limit:
        todo = todo[:limit]

    from youtube_transcript_api import YouTubeTranscriptApi

    api = YouTubeTranscriptApi()
    counts: Counter = Counter()
    blocked = False

    with path.open("a", encoding="utf-8") as out:
        for i, (vid, pid) in enumerate(todo, 1):
            rec = fetch_one(vid, pid, api=api)
            if rec["status"] == "blocked":
                print(f"  [!] BLOCKED after {i - 1} fetches ({rec.get('detail')}). "
                      "Stopping -- rerun later to resume where this left off.")
                blocked = True
                break
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            counts[rec["status"]] += 1
            if i % 25 == 0:
                print(f"  {i}/{len(todo)}  {dict(counts)}")
            time.sleep(throttle)

    return {"attempted": len(todo), "counts": dict(counts), "blocked": blocked}


def coverage(path: Optional[Path] = None) -> dict:
    """Corpus-wide transcript availability, by status."""
    cached = load_raw_cache(path)
    wanted = video_ids_by_product()
    counts = Counter(r.get("status", "?") for r in cached.values())
    usable = [r for r in cached.values() if r.get("status") == "ok"]
    words = sorted(r.get("n_words", 0) for r in usable)
    products_with_transcript = {r["product_id"] for r in usable}
    return {
        "videos_known": len(wanted),
        "videos_fetched": len(cached),
        "counts": dict(counts),
        "usable": len(usable),
        "products_with_usable_transcript": len(products_with_transcript),
        "median_words": words[len(words) // 2] if words else 0,
        "total_words": sum(words),
    }


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fetch", action="store_true", help="fetch uncached transcripts")
    ap.add_argument("--coverage", action="store_true", help="report availability")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--retry-errors", action="store_true",
                    help="also retry videos previously recorded as 'error' "
                         "(transient failures only; permanent ones are never retried)")
    args = ap.parse_args(argv)

    if args.fetch:
        r = fetch_all(limit=args.limit, retry_errors=args.retry_errors)
        print(f"\n  attempted {r['attempted']}   {r['counts']}")
        if r["blocked"]:
            print("  run did not finish -- rerun to resume")

    if args.coverage or not args.fetch:
        c = coverage()
        print("=" * 66)
        print("TRANSCRIPT COVERAGE")
        print("=" * 66)
        print(f"  videos known from the comment corpus : {c['videos_known']}")
        print(f"  videos fetched                       : {c['videos_fetched']}")
        for status, n in sorted(c["counts"].items(), key=lambda kv: -kv[1]):
            share = n / c["videos_fetched"] if c["videos_fetched"] else 0
            print(f"      {status:<14} {n:>4}  ({share:.1%})")
        print(f"  USABLE transcripts                   : {c['usable']}")
        print(f"  products with a usable transcript    : "
              f"{c['products_with_usable_transcript']}")
        print(f"  median words per usable transcript   : {c['median_words']:,}")
        print(f"  total transcript words               : {c['total_words']:,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
