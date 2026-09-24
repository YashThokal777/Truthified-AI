"""
Payload for the dashboard's Research tab: what was read about this product,
by kind of source, the way flash.co's "What Flash read" panel lays it out.

    experts  -- editorial reviews found and quoted by
                src.collect.expert_reviews (new; display-only, see that
                module's docstring on why it never feeds the Trust Score);
    youtube  -- creator reviews already collected for the score (one
                youtube_transcript unit per video), shown with the passages
                transcript_evidence kept from each;
    reddit   -- the threads the Reddit units came from, with a few of their
                posts/comments.

YouTube and Reddit are regrouped from the SAME units the score used -- no
second collection -- and each card says whether Truthified's own
credibility filter kept that source's units in the scored set, rather than
inventing a HIGH/MED/LOW badge for it.
"""

from __future__ import annotations

import re
from typing import Optional
from urllib.parse import unquote

MAX_YOUTUBE = 12
MAX_REDDIT = 12
QUOTES_PER_SOURCE = 3
MAX_QUOTE_CHARS = 280

_REDDIT_THREAD = re.compile(r"/r/([^/]+)/comments/([a-z0-9]+)(?:/([^/?#]+))?", re.I)


def _trim(text: str, limit: int = MAX_QUOTE_CHARS) -> str:
    text = " ".join((text or "").split())
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0]
    return cut + "…"


def _reddit_key(url: Optional[str]) -> Optional[tuple[str, str, str]]:
    """(subreddit, thread id, readable title from the URL slug) or None."""
    m = _REDDIT_THREAD.search(url or "")
    if not m:
        return None
    slug = unquote(m.group(3) or "").replace("_", " ").strip()
    return m.group(1), m.group(2), slug[:1].upper() + slug[1:] if slug else ""


def youtube_sources(units, credible_ids: set) -> list[dict]:
    from src.collect.youtube_video_meta import video_id_from_url

    out = []
    for u in units:
        if u.source != "youtube_transcript":
            continue
        vid = video_id_from_url(u.source_url)
        if not vid:
            continue
        passages = getattr(u, "transcript_passages", None) or []
        quotes = [{"text": _trim(p.get("text", "")), "start": p.get("start")}
                  for p in passages[:QUOTES_PER_SOURCE] if p.get("text")]
        if not quotes and u.text:
            quotes = [{"text": _trim(u.text), "start": None}]
        out.append({"video_id": vid, "url": u.source_url, "quotes": quotes,
                    "sentiment": u.sentiment_label,
                    "sponsored": getattr(u, "video_sponsored", None),
                    "in_credible_subset": id(u) in credible_ids})
    return out[:MAX_YOUTUBE]


def reddit_sources(units, credible_ids: set) -> list[dict]:
    threads: dict[str, dict] = {}
    for u in units:
        if u.source != "reddit":
            continue
        key = _reddit_key(u.source_url)
        if not key:
            continue
        sub, tid, title = key
        t = threads.setdefault(tid, {"subreddit": f"r/{sub}", "title": title, "url": u.source_url,
                                     "units": [], "n_credible": 0})
        t["units"].append(u)
        t["n_credible"] += id(u) in credible_ids
    out = []
    # Most-discussed threads first.
    for t in sorted(threads.values(), key=lambda t: -len(t["units"])):
        # The more informative posts first; within a tier, the longer one.
        rank = {"high": 0, "moderate": 1, "low": 2}
        best = sorted(t["units"], key=lambda u: (rank.get(getattr(u, "informativeness", None) or "", 3),
                                                  -len(u.text or "")))
        out.append({"subreddit": t["subreddit"], "title": t["title"], "url": t["url"],
                    "n_posts": len(t["units"]), "n_credible": t["n_credible"],
                    "quotes": [{"text": _trim(u.text), "sentiment": u.sentiment_label}
                               for u in best[:QUOTES_PER_SOURCE] if u.text]})
    return out[:MAX_REDDIT]


def build_research(product_id: str, title: str) -> dict:
    from src.api.services import _assess
    from src.collect.expert_reviews import collect_expert_reviews
    from src.trust import factors as F

    units, _result = _assess(product_id, title)
    credible_ids = set(map(id, F.credible_subset(units)))
    experts = collect_expert_reviews(title)
    youtube = youtube_sources(units, credible_ids)
    reddit = reddit_sources(units, credible_ids)
    return {
        "product_id": product_id,
        "title": title,
        "experts": experts,
        "youtube": youtube,
        "reddit": reddit,
        "counts": {"expert": len(experts.get("articles") or []), "youtube": len(youtube),
                   "reddit": len(reddit)},
        "note": ("Expert reviews are shown alongside the Trust Score, not inside it. The score "
                 "is computed only from Amazon.in, Reddit and YouTube evidence."),
    }
