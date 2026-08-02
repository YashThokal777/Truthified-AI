"""
Fold Reddit's own public `.json` thread exports into the hand-picked corpus,
with no Apify spend at all.

WHY THIS FILE EXISTS
    `reddit_apify_urls.py` downloads threads that were already scraped by the
    Apify actor `automation-lab/reddit-scraper` -- a paid, third-party path,
    and one that is currently blocked on this account's monthly usage hard
    limit (2026-08-01).

    Reddit serves every thread as raw JSON for free, no key or login needed:
    append `.json` to any thread URL (e.g.
    `.../comments/1s8q50j/opinions_on_lava_phones/.json`) and the browser
    returns the exact same post + comment data a logged-out visitor would see
    rendered as HTML. This module reads that export directly. No scraper,
    no Apify run, no cost.

WORKFLOW
    1. For each thread URL you already have (the ones in `link_attribution.json`
       via `src/collect/reddit_terms.py`), open `<url>.json` in a browser and
       save the page (Ctrl+S) into `data/reddit_apify_direct/manual_json/`.
       Filenames don't matter -- attribution is by the post id inside the
       file, the same lookup `reddit_apify_urls.py` uses, so nothing needs to
       be named correctly.
    2. python -m src.collect.reddit_json_direct
    3. python -m src.intelligence.reddit_product_intel

PROVENANCE -- read this before reporting on data collected this way
    This is Reddit's own server responding to an unauthenticated request, not
    a third-party scraper -- so `collection_method` is
    "reddit_public_json_export", distinct from "third_party_scraper" elsewhere
    in this corpus. Be precise about what that does and does not mean:
      * It IS first-party: no intermediary, no automation-lab actor involved.
      * It is NOT the officially sanctioned OAuth API program that
        `reddit_research_proposal.md` commits to Reddit in writing. No API key,
        no OAuth handshake -- just the same unauthenticated page a logged-out
        browser gets. Label it as a documented departure from that commitment,
        same as the rest of this corpus, just a different specific mechanism.
      * Unlike the Apify actor, real vote scores ARE present here (Reddit's own
        JSON exposes `score` and `upvote_ratio` genuinely, not the ~always-zero
        best-effort value the third-party scraper returned). `score_observed`
        is set True accordingly -- this corpus segment can support vote-aware
        statistics that the rest of the corpus cannot.

WHAT COUNTS AS A COMMENT HERE
    Only top-level comments (depth 0), same convention as
    `reddit_apify_urls.py`, capped at `MAX_COMMENTS` per thread. Reddit's
    static export truncates deep threads behind "load more" stubs (kind
    "more") -- those are skipped, not fetched, so this is not a complete
    comment tree either.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Optional

from src.collect.reddit_apify import (
    DELETED_AUTHORS,
    RAW_CACHE,
    clean_selftext,
    is_noise,
)
from src.collect.reddit_apify_urls import ATTRIBUTION, load_attribution
from src.collect.reddit_terms import TERM_LOOKUP

JSON_DIR = ATTRIBUTION.parent / "manual_json"
PROCESSED_LOG = ATTRIBUTION.parent / "processed_manual_json.txt"
MAX_COMMENTS = 30


def _load_processed(path: Path = PROCESSED_LOG) -> set[str]:
    if not path.exists():
        return set()
    return {line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def _mark_processed(post_id: str, path: Path = PROCESSED_LOG) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(post_id + "\n")


def _epoch_to_iso(ts: Optional[float]) -> Optional[str]:
    if ts is None:
        return None
    try:
        return datetime.fromtimestamp(float(ts), tz=timezone.utc).isoformat()
    except (ValueError, TypeError, OSError):
        return None


def _extract(payload: object) -> tuple[Optional[dict], list[dict]]:
    """
    Reddit's `.json` export is `[post_listing, comments_listing]`. Returns the
    post's `data` dict and a flat list of top-level comment `data` dicts.
    Tolerant of a single listing or an already-unwrapped `data` dict, since
    "save page as" through different browsers can wrap things differently.
    """
    if isinstance(payload, dict):
        payload = [payload]
    if not isinstance(payload, list) or not payload:
        return None, []

    post = None
    first = payload[0]
    children = (first.get("data") or {}).get("children") or []
    for child in children:
        if child.get("kind") == "t3":
            post = child.get("data")
            break

    comments: list[dict] = []
    if len(payload) > 1:
        second = payload[1]
        for child in (second.get("data") or {}).get("children") or []:
            if child.get("kind") == "t1":
                comments.append(child.get("data") or {})
    return post, comments


def normalise_post(data: dict, term: str) -> Optional[dict]:
    brand, category = TERM_LOOKUP.get(term, ("", ""))
    body = clean_selftext(data.get("selftext") or "")
    title = (data.get("title") or "").strip()
    subreddit = data.get("subreddit") or ""
    permalink = data.get("permalink") or ""
    return {
        "kind": "post",
        "search_term": term,
        "brand": brand,
        "category": category,
        "id": data.get("id"),
        "title": title,
        "text": body,
        "is_opinion_unit": bool(body) and not is_noise(body),
        "author": data.get("author") or None,
        "subreddit": subreddit,
        "score": data.get("score") or 0,
        "score_observed": True,
        "num_comments": data.get("num_comments") or 0,
        "created_at": _epoch_to_iso(data.get("created_utc")),
        "url": f"https://www.reddit.com{permalink}" if permalink else (data.get("url") or ""),
        "collection_method": "reddit_public_json_export",
        "scraped_at": datetime.now(timezone.utc).isoformat(),
    }


def normalise_comment(data: dict, term: str) -> Optional[dict]:
    author = data.get("author")
    body = (data.get("body") or "").strip()
    if author in DELETED_AUTHORS or is_noise(body):
        return None
    brand, category = TERM_LOOKUP.get(term, ("", ""))
    return {
        "kind": "comment",
        "search_term": term,
        "brand": brand,
        "category": category,
        "id": data.get("id"),
        "post_id": (data.get("link_id") or "").removeprefix("t3_") or None,
        "post_title": "",
        "text": body,
        "is_opinion_unit": True,
        "author": author,
        "subreddit": data.get("subreddit") or "",
        "score": data.get("score") or 0,
        "score_observed": True,
        "created_at": _epoch_to_iso(data.get("created_utc")),
        "collection_method": "reddit_public_json_export",
        "scraped_at": datetime.now(timezone.utc).isoformat(),
    }


def iter_json_files(json_dir: Path) -> Iterator[Path]:
    yield from sorted(json_dir.glob("*.json"))


def iter_concatenated_json(text: str) -> Iterator[object]:
    """
    Yield each top-level JSON value in `text`, tolerating multiple values
    back to back with nothing but whitespace between them.

    Saving several threads' `.json` exports by pasting them one after another
    into a single file (rather than one file per thread) is not valid JSON --
    `json.loads` raises "Extra data" on the second document. `raw_decode`
    parses one value and reports where it stopped, so looping it over the
    remaining whitespace-trimmed text recovers every document.
    """
    dec = json.JSONDecoder()
    idx = 0
    n = len(text)
    while idx < n:
        while idx < n and text[idx].isspace():
            idx += 1
        if idx >= n:
            return
        obj, end = dec.raw_decode(text, idx)
        yield obj
        idx = end


def existing_post_ids(out: Path) -> set[str]:
    """
    Post ids already written to `out` by ANY collection method. Without this,
    a thread scraped once via Apify and later re-supplied as a `.json` export
    (or vice versa) would be inserted a second time under a different
    `collection_method` -- same comments counted twice under one product.
    """
    ids: set[str] = set()
    if not out.exists():
        return ids
    with out.open(encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("kind") == "post" and rec.get("id"):
                ids.add(rec["id"])
    return ids


def collect(
    json_dir: Path = JSON_DIR,
    out: Path = RAW_CACHE,
    force: bool = False,
    processed_log: Path = PROCESSED_LOG,
) -> int:
    if not json_dir.exists():
        print(f"{json_dir} does not exist yet -- nothing to process.\n"
              "Save Reddit's `.json` export of each thread there first "
              "(see the module docstring).", file=sys.stderr)
        return 1

    pid_to_terms, _term_meta = load_attribution()
    processed = set() if force else _load_processed(processed_log)
    already_in_corpus = existing_post_ids(out)

    files = list(iter_json_files(json_dir))
    if not files:
        print(f"No .json files in {json_dir}.")
        return 0

    out.parent.mkdir(parents=True, exist_ok=True)
    per_term = Counter()
    posts = comments = skipped = unattributed = bad_files = already_covered = 0

    with out.open("a", encoding="utf-8") as sink:
        for path in files:
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError as e:
                print(f"  {path.name}: could not read ({e}) -- skipped")
                bad_files += 1
                continue

            try:
                payloads = list(iter_concatenated_json(text))
            except json.JSONDecodeError as e:
                print(f"  {path.name}: could not parse ({e}) -- skipped")
                bad_files += 1
                continue

            for payload in payloads:
                post_data, comment_datas = _extract(payload)
                if post_data is None:
                    bad_files += 1
                    continue

                pid = post_data.get("id")
                if not pid:
                    bad_files += 1
                    continue
                if pid in processed:
                    continue
                processed.add(pid)          # guards duplicate pids within this same run/file

                if pid in already_in_corpus:
                    already_covered += 1
                    _mark_processed(pid, processed_log)
                    continue

                terms = pid_to_terms.get(pid, [])
                if not terms:
                    unattributed += 1
                    continue

                for term in terms:
                    rec = normalise_post(post_data, term)
                    if rec is not None:
                        if len(terms) > 1:
                            rec["shared_thread"] = True
                        sink.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        per_term[term] += 1
                        posts += 1
                    for c_data in comment_datas[:MAX_COMMENTS]:
                        crec = normalise_comment(c_data, term)
                        if crec is None:
                            skipped += 1
                            continue
                        if len(terms) > 1:
                            crec["shared_thread"] = True
                        sink.write(json.dumps(crec, ensure_ascii=False) + "\n")
                        per_term[term] += 1
                        comments += 1

                already_in_corpus.add(pid)
                _mark_processed(pid, processed_log)
                print(f"  {path.name}: post {pid} -> {terms}")

    print(f"\n{posts} posts, {comments} comments -> {out}")
    print(f"{len(per_term)} products got at least one record from this batch")
    if already_covered:
        print(f"{already_covered} threads already existed in the corpus under another "
              f"collection method -- skipped rather than double-counted")
    if skipped:
        print(f"{skipped} comments dropped by the noise/deleted-author filter")
    if unattributed:
        print(f"{unattributed} files had a post id not in link_attribution.json "
              f"-- wrong thread saved, or attribution needs updating")
    if bad_files:
        print(f"{bad_files} files could not be read as a Reddit .json export")
    print("\nNext: python -m src.intelligence.reddit_product_intel")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.strip().split("\n")[0])
    ap.add_argument("--dir", type=Path, default=JSON_DIR)
    ap.add_argument("--out", type=Path, default=RAW_CACHE)
    ap.add_argument("--processed-log", type=Path, default=PROCESSED_LOG)
    ap.add_argument("--force", action="store_true",
                     help="reprocess files even if their post id is already in "
                          "processed_manual_json.txt")
    args = ap.parse_args(argv)
    return collect(json_dir=args.dir, out=args.out, force=args.force,
                    processed_log=args.processed_log)


if __name__ == "__main__":
    raise SystemExit(main())
