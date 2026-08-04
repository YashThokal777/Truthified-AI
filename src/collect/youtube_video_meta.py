"""
Video-level metadata for the YouTube corpus: description + PAID PROMOTION FLAG.

WHY THIS EXISTS -- f3 needs a unit of analysis the comment cache does not carry.

    `youtube_cache.jsonl` stores COMMENTS. A comment is written by a viewer, and
    a viewer is not sponsored. Sponsorship belongs to the CREATOR, and it is
    declared on the VIDEO. Measuring "is this evidence sponsored" on comment text
    therefore asks the wrong object about the wrong thing -- E11's affiliate
    lexicon found 19 units corpus-wide and 17 of them were the creator's own
    pinned ad, which is an advertisement sitting in the comments rather than a
    sponsored opinion.

    `source_url` already carries the video id, so the right object is reachable
    offline for everything already collected. This module fetches it.

GROUND TRUTH, NOT A LEXICON -- and this is the whole point.

    YouTube requires creators to declare paid promotion, and exposes the
    declaration as `paidProductPlacementDetails.hasPaidProductPlacement`.
    Verified 2026-08-04 that it is readable for videos WE DO NOT OWN (one
    docs source claimed owner-only; a live call disproved it), and that it is
    genuinely populated rather than defaulting False for third parties:
    10 of our 374 videos come back True.

    THE ALTERNATIVE WAS MEASURED AND IS UNUSABLE. Regexing the description for
    sponsorship language, over the 364 videos WITHOUT the flag:

        AFFILIATE_RE   171 / 364  (47%)   -- every tech channel links Amazon;
                                             near-universal boilerplate, so it
                                             fails E11's variance gate outright
        SPONSORED_RE    20 / 364          -- and they are NEGATIONS and business
                                             solicitations, not disclosures:
              "This Giveaway is conducted by TrakinTech and is NOT sponsored by YouTube"
              "I am in NO WAY affiliated or sponsored by Logitech"
              "For Sponsorship - contact@technicohimanshu.com"

    A detector that reads "I am in no way sponsored by Logitech" as sponsorship
    is worse than no detector. Do not add the description regex back as a
    "recall improvement" -- it was tried, and its hits are the opposite of its
    construct.

WHAT THE FLAG DOES NOT COVER, which must travel with any f3 built on it.
    It is SELF-DECLARED. A creator who takes money and does not tick the box is
    invisible here, so this UNDER-counts sponsorship. That is the safe direction
    for a trust score -- we never invent sponsorship that was not declared -- but
    it means a high f3 reads "no DECLARED sponsorship", never "no sponsorship".

QUOTA
    videos.list costs 1 unit and accepts 50 ids per call, so the entire corpus
    is 8 units out of 10,000/day. It also does NOT touch the `Search Queries per
    day` ceiling, which youtube_loader.py documents as the actually-binding
    limit. Refreshing this cache is therefore free in the only currency that has
    been scarce.

Run:
    python -m src.collect.youtube_video_meta            # fetch what is missing
    python -m src.collect.youtube_video_meta --refresh  # re-fetch everything
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Iterable, Optional

from src.collect.youtube_loader import YOUTUBE_CACHE, get_youtube_client

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
VIDEO_CACHE = DATA_DIR / "youtube_video_cache.jsonl"

BATCH = 50  # videos.list accepts 50 ids per call, and is priced per CALL
PARTS = "snippet,paidProductPlacementDetails"

_VIDEO_ID_RE = re.compile(r"[?&]v=([^&]+)")


def video_id_from_url(url: Optional[str]) -> Optional[str]:
    """
    The video id inside a watch URL, or None.

    Comment URLs look like `...watch?v=<video>&lc=<comment>`, so the id must be
    read from the `v` parameter specifically -- splitting on '=' or taking the
    tail would return the COMMENT id, which looks equally plausible and would
    silently join to nothing.
    """
    if not url:
        return None
    m = _VIDEO_ID_RE.search(url)
    return m.group(1) if m else None


def video_ids_in_corpus(cache: Optional[Path] = None) -> dict[str, set]:
    """{video_id: {product_id, ...}} over the collected comment cache."""
    cache = cache or YOUTUBE_CACHE
    out: dict[str, set] = {}
    if not cache.exists():
        return out
    with cache.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            vid = video_id_from_url(d.get("source_url"))
            if vid:
                out.setdefault(vid, set()).add(d.get("product_id"))
    return out


def load_video_cache(path: Optional[Path] = None) -> dict[str, dict]:
    """{video_id: record} from disk. Missing file is an empty cache, not an error."""
    path = path or VIDEO_CACHE
    out: dict[str, dict] = {}
    if not path.exists():
        return out
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("video_id"):
                out[rec["video_id"]] = rec
    return out


def save_video_cache(records: dict[str, dict], path: Optional[Path] = None) -> None:
    path = path or VIDEO_CACHE
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for vid in sorted(records):
            f.write(json.dumps(records[vid], ensure_ascii=False) + "\n")


def _record(item: dict, product_ids: Iterable) -> dict:
    sn = item.get("snippet") or {}
    ppd = item.get("paidProductPlacementDetails") or {}
    return {
        "video_id": item.get("id"),
        "title": sn.get("title", ""),
        "description": sn.get("description", ""),
        "channel_title": sn.get("channelTitle", ""),
        "published_at": sn.get("publishedAt"),
        # None (not False) when the part is absent, so "not declared" and "never
        # asked" stay distinguishable. A False that actually means "unknown" is
        # how a missing measurement turns into a finding.
        "has_paid_product_placement": ppd.get("hasPaidProductPlacement"),
        "ppd_present": bool(ppd),
        "product_ids": sorted(p for p in product_ids if p),
    }


def fetch_video_meta(video_ids: list[str], client=None,
                     owners: Optional[dict[str, set]] = None) -> dict[str, dict]:
    """Fetch metadata for `video_ids`, batched. Returns {video_id: record}."""
    if not video_ids:
        return {}
    client = client or get_youtube_client()
    owners = owners or {}
    out: dict[str, dict] = {}
    for i in range(0, len(video_ids), BATCH):
        chunk = video_ids[i:i + BATCH]
        resp = client.videos().list(id=",".join(chunk), part=PARTS).execute()
        for item in resp.get("items", []):
            vid = item.get("id")
            out[vid] = _record(item, owners.get(vid, ()))
    return out


def refresh(refresh_all: bool = False, client=None,
            comment_cache: Optional[Path] = None,
            path: Optional[Path] = None) -> dict:
    """Fetch metadata for corpus videos not already cached. Returns a summary."""
    owners = video_ids_in_corpus(comment_cache)
    cached = load_video_cache(path)
    wanted = sorted(owners)
    todo = wanted if refresh_all else [v for v in wanted if v not in cached]

    fetched = fetch_video_meta(todo, client=client, owners=owners) if todo else {}
    cached.update(fetched)
    # Keep owner lists current even for records that were already cached: a
    # video reused by a newly collected product would otherwise keep a stale
    # product list and drop out of that product's f3.
    for vid, rec in cached.items():
        if vid in owners:
            rec["product_ids"] = sorted(p for p in owners[vid] if p)
    save_video_cache(cached, path)

    declared = [r for r in cached.values() if r.get("has_paid_product_placement")]
    return {
        "videos_in_corpus": len(wanted),
        "already_cached": len(wanted) - len(todo),
        "fetched": len(fetched),
        "unavailable": len(todo) - len(fetched),
        "quota_units": -(-len(todo) // BATCH),
        "declared_paid": len(declared),
        "cache_size": len(cached),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--refresh", action="store_true",
                    help="re-fetch every video, not only uncached ones")
    args = ap.parse_args()

    s = refresh(refresh_all=args.refresh)
    print(f"  videos in corpus     {s['videos_in_corpus']}")
    print(f"  already cached       {s['already_cached']}")
    print(f"  fetched              {s['fetched']}")
    print(f"  unavailable/deleted  {s['unavailable']}")
    print(f"  quota spent          {s['quota_units']} units (videos.list, 1/call)")
    print(f"  declared paid promo  {s['declared_paid']} / {s['cache_size']}")
    print(f"\n  cache: {VIDEO_CACHE}")
    print("\n  The flag is SELF-DECLARED: it under-counts sponsorship, so a high")
    print("  f3 means 'no DECLARED sponsorship', never 'no sponsorship'.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
