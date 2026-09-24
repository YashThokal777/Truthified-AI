"""
The product page's side column, laid out like a flash.co item page:
where the product sits (category path), how it ranks among the products
checked this session, "Best for" tags, and -- through a separate, slower
call -- its photo gallery from the Amazon.in listing.

Display-only, like the Research tab: nothing here feeds the Trust Score
(the E19 held-out protocol freezes every factor, weight and threshold).

BEST FOR -- FROM THE REVIEWS, NOT INVENTED
    A tag is earned by one review aspect the evidence rates well: at least
    BEST_FOR_MIN_MENTIONS credible mentions of it, at least
    BEST_FOR_MIN_SCORE % of them positive -- the same 65 line the dashboard
    already colours green (highlightBarColor / meterColor in App.jsx). Each
    tag carries that reason, so "Content creators" always says "Camera: 82%
    of 44 mentions positive" beside it. The one tag not from reviews is
    storage ("Media hoarders"), read off the listing title, because
    reviewers rarely mention it; its reason says so.

RANK -- ONLY WHAT WAS CHECKED
    There is no catalogue to rank against (see /api/session/recent's
    docstring), so "Rank 2 of 5" is among the products of the same kind
    checked in this server session, by trust score -- and the payload says
    exactly that, for the label to repeat. Fewer than two such products: no
    rank at all.
"""

from __future__ import annotations

import re
import time
from typing import Optional

BEST_FOR_MIN_SCORE = 65
BEST_FOR_MIN_MENTIONS = 5
MAX_BEST_FOR = 4

# research_group (src.collect.expert_reviews) -> the top level above it.
_HOME_GROUPS = {"Kitchen Appliances", "Cleaning Appliances", "Laundry Appliances",
                "Cooling & Air Care", "Home Utility"}

# Taxonomy category (src.intelligence.aspect_taxonomy) -> aspect -> who a
# well-reviewed aspect makes the product a good fit for.
BEST_FOR_BY_ASPECT: dict[str, dict[str, str]] = {
    "phone": {"performance": "Heavy multitaskers", "camera": "Content creators",
              "display": "Binge-watchers", "battery": "All-day heavy use",
              "charging": "People always on the go", "software": "Long-term owners",
              "build": "Rough handlers"},
    "laptop": {"performance": "Power users", "display": "Creative work", "battery": "Working unplugged",
               "keyboard": "Writers & coders", "thermals": "Long work sessions",
               "build": "Daily commuters", "portability": "Students on the move"},
    "tablet": {"display": "Binge-watchers", "performance": "Multitaskers", "battery": "Travellers",
               "stylus": "Note-takers & artists", "speakers": "Movie nights",
               "software": "Long-term owners", "build": "Everyday carry"},
    "audio": {"sound": "Music lovers", "battery": "Long commutes", "comfort": "All-day wear",
              "call_quality": "Frequent callers", "anc": "Noisy commutes",
              "connectivity": "Multi-device users", "controls": "Hands-free control"},
    "smartwatch": {"display": "Outdoor users", "battery": "Low-maintenance users",
                   "health_tracking": "Fitness enthusiasts", "gps": "Runners & cyclists",
                   "calling": "Calls on the go", "software": "Smart-feature fans", "comfort": "All-day wear"},
    "speaker": {"sound": "Music lovers", "bass": "Bass lovers", "loudness": "House parties",
                "battery": "Long outings", "connectivity": "Multi-device users",
                "portability": "Travellers", "durability": "Outdoor trips"},
    "powerbank": {"capacity": "Multi-day trips", "charging_speed": "Quick top-ups",
                  "output": "Charging several devices", "portability": "Everyday carry",
                  "build": "Rough handlers", "price": "Value seekers"},
    "universal": {"battery": "Long use", "sound": "Music lovers", "display": "Binge-watchers",
                  "build": "Rough handlers", "price": "Value seekers", "connectivity": "Multi-device users",
                  "comfort": "All-day wear", "performance": "Heavy users"},
}

_STORAGE_RE = re.compile(r"\b(\d{1,4})\s*(GB|TB)\b", re.I)
# Storage that counts as "lots" for the category -- 256 GB is generous on a
# phone and the entry tier on a laptop.
_STORAGE_MIN_GB = {"phone": 256, "tablet": 256, "laptop": 1024}


def category_path(title: str) -> list[str]:
    """["Electronics", "Smartphones"], or [] for a product no group covers."""
    from src.collect.expert_reviews import research_group

    group = research_group(title)
    if not group:
        return []
    if group in _HOME_GROUPS:
        return ["Home Appliances", group]
    if group == "Health Devices":
        return ["Health", group]
    return ["Electronics", group]


def storage_gb(title: str) -> Optional[int]:
    """Largest storage size named in the title, in GB. RAM ("8 GB RAM") is
    skipped: storage is what a "Media hoarders" tag is about."""
    best = None
    for m in _STORAGE_RE.finditer(title or ""):
        tail = (title or "")[m.end():m.end() + 5].lower()
        if "ram" in tail:
            continue
        gb = int(m.group(1)) * (1024 if m.group(2).upper() == "TB" else 1)
        best = max(best or 0, gb)
    return best


def best_for(title: str, aspects: list[dict]) -> list[dict]:
    """[{tag, reason, aspect, score}], strongest first, at most MAX_BEST_FOR."""
    from src.intelligence.aspect_taxonomy import detect_category

    category = detect_category(title)
    table = BEST_FOR_BY_ASPECT.get(category, BEST_FOR_BY_ASPECT["universal"])
    tags: list[dict] = []
    for a in aspects or []:
        tag = table.get(a.get("aspect"))
        score, n = a.get("score"), a.get("n_units") or 0
        if not tag or score is None or score < BEST_FOR_MIN_SCORE or n < BEST_FOR_MIN_MENTIONS:
            continue
        if any(t["tag"] == tag for t in tags):
            continue
        tags.append({"tag": tag, "aspect": a["aspect"], "score": score,
                     "reason": f"{a.get('label') or a['aspect']}: {score}% of {n} mentions positive"})
    tags.sort(key=lambda t: -t["score"])
    tags = tags[:MAX_BEST_FOR]

    gb, floor = storage_gb(title), _STORAGE_MIN_GB.get(category)
    if gb and floor and gb >= floor and len(tags) < MAX_BEST_FOR:
        size = f"{gb // 1024} TB" if gb >= 1024 and gb % 1024 == 0 else f"{gb} GB"
        tags.append({"tag": "Media hoarders", "aspect": None, "score": None,
                     "reason": f"{size} of storage, from the listing title"})
    return tags


def session_rank(product_id: str, title: str) -> Optional[dict]:
    """{rank, of, group} among this session's scored products in the same
    research group, or None when there is nothing to rank against."""
    from src.api.services import _ASSESS_CACHE, _ASSESS_CACHE_TTL_S
    from src.collect.expert_reviews import research_group

    group = research_group(title)
    if not group:
        return None
    now = time.monotonic()
    scores: dict[str, float] = {}
    for (pid, t), (stamp, _units, result) in list(_ASSESS_CACHE.items()):
        if now - stamp > _ASSESS_CACHE_TTL_S or result.get("refused"):
            continue
        if result.get("trust_score") is None or not result.get("display_number", True):
            continue
        if research_group(t) != group:
            continue
        scores[pid] = max(scores.get(pid, float("-inf")), result["trust_score"])
    if product_id not in scores or len(scores) < 2:
        return None
    ordered = sorted(scores, key=lambda pid: -scores[pid])
    return {"rank": ordered.index(product_id) + 1, "of": len(ordered), "group": group}


def build_profile(product_id: str, title: str) -> dict:
    from src.api.services import _aspect_breakdown, _assess
    from src.trust import factors as F

    units, result = _assess(product_id, title)
    aspects = [] if result.get("refused") else _aspect_breakdown(units, F, title)
    return {
        "product_id": product_id,
        "title": title,
        "category": category_path(title),
        "best_for": best_for(title, aspects),
        "rank": session_rank(product_id, title),
    }


def build_images(product_id: str, title: str, asin: Optional[str] = None) -> dict:
    """The listing's photo gallery, live or from the shared 24h spec cache.
    `asin` is the listing the user picked; without one, the listing the
    review collection matched. Never raises."""
    from src.api.services import _amazon_spec_details, _assess, _matched_asin

    try:
        if not asin:
            units, _result = _assess(product_id, title)
            asin = _matched_asin(units)
        if not asin:
            return {"available": False, "images": [], "source_url": None,
                    "reason": "No Amazon.in listing was matched for this product."}
        details = _amazon_spec_details(asin)
        if "images" not in details:
            # Cached before the gallery existed (2026-09-24): fetch once more.
            from src.collect import amazon_specs_cache
            from src.collect.amazon_in_opencli import fetch_product_details

            details = fetch_product_details(asin)
            amazon_specs_cache.put_cached(asin, details)
        images = details.get("images") or []
        return {"available": bool(images), "images": images, "source_url": details.get("source_url"),
                "reason": None if images else "The Amazon.in listing had no readable photos."}
    except Exception as e:  # noqa: BLE001 -- a missing gallery never breaks the page
        return {"available": False, "images": [], "source_url": None, "reason": str(e)}
