"""
Product facts from Wikipedia + Wikidata: when it was released, who makes it,
which model came before it and which replaced it.

WHY THESE TWO, AND WHY PLAIN HTTP
    Both publish official, documented APIs meant for exactly this kind of
    scripted lookup, with no browser, login or CAPTCHA -- measured
    2026-09-24: a Wikipedia search answers in ~1 s, a Wikidata entity in
    under 1 s. So, unlike Amazon.in / Reddit / GSMArena, nothing here goes
    through the OpenCLI browser bridge, and it can run alongside anything.
    Etiquette per the Wikimedia API policy: a descriptive User-Agent with a
    contact URL, one request at a time, `maxlag` so a busy server can shed
    us, and a 30-day cache (these facts almost never change).

WHAT IS TAKEN FROM WHERE -- AND LICENCES
    Facts (release date P577, developer P178 / manufacturer P176,
    follows P155, followed by P156) and the one-line description come from
    WIKIDATA, which is CC0 -- free to show with no conditions. Wikipedia is
    used only to FIND the right item (its search, then the page's
    wikibase_item) and as the "source" link; no Wikipedia article text is
    shown, so its CC BY-SA terms don't come into play.

WHICH PAGE COUNTS AS THIS PRODUCT
    src.collect.expert_reviews._is_about, the same check the Research tab
    uses on review titles: "IPhone 17" is accepted for Apple iPhone 17 and
    "IPhone 17 Pro" is not; the "Samsung Galaxy S25" page is accepted for an
    S25 Ultra (Wikipedia covers the series on one page), and the payload
    says so (`series_page`), since its facts are the series'.

Display only, like the Research tab: nothing here feeds the Trust Score.
Never raises -- no page, a timeout, anything: {"available": False, "reason"}.
"""

from __future__ import annotations

import json
import time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[2]
CACHE_PATH = ROOT / "data" / "wiki_facts_cache.jsonl"
FOUND_TTL_S = 30 * 24 * 3600
MISS_TTL_S = 7 * 24 * 3600

WIKI_API = "https://en.wikipedia.org/w/api.php"
WIKIDATA_API = "https://www.wikidata.org/w/api.php"
UA = "TruthifiedAI/1.0 (student research project; https://github.com/YashThokal777)"
HTTP_TIMEOUT_S = 10
SEARCH_LIMIT = 5
EXACT_SIMILARITY = 0.82  # src.trust.constants.SIM_MATCH -- below it, a series page


def http_json(url: str, params: dict) -> Optional[dict]:
    """GET -> JSON, or None on any failure. The one network entry point
    (tests replace it)."""
    try:
        import requests

        r = requests.get(url, params={**params, "format": "json", "maxlag": 5},
                         headers={"User-Agent": UA}, timeout=HTTP_TIMEOUT_S)
        return r.json() if r.status_code == 200 else None
    except Exception:  # noqa: BLE001 -- a failed lookup is a miss
        return None


# ------------------------------------------------------------------ lookup

def find_page(name: str) -> Optional[dict]:
    """{title, qid, url, series_page} for the Wikipedia page about `name`,
    or None. One request: the search runs as a generator, so each hit comes
    back with its page props (wikibase_item) and URL already attached."""
    from src.collect.expert_reviews import _is_about
    from src.resolve.matcher import similarity

    data = http_json(WIKI_API, {"action": "query", "generator": "search", "gsrsearch": name,
                                "gsrlimit": SEARCH_LIMIT, "gsrnamespace": 0,
                                "prop": "pageprops|info", "inprop": "url", "ppprop": "wikibase_item"})
    pages = sorted((((data or {}).get("query") or {}).get("pages") or {}).values(),
                   key=lambda pg: pg.get("index", 99))  # search rank
    pages = [pg for pg in pages if (pg.get("pageprops") or {}).get("wikibase_item")]
    page = next((pg for pg in pages if similarity(name, pg.get("title", "")) >= EXACT_SIMILARITY), None)
    series = False
    if page is None:
        page = next((pg for pg in pages if _is_about(pg.get("title", ""), name)), None)
        series = page is not None
    if page is None:
        return None
    return {"title": page["title"], "qid": page["pageprops"]["wikibase_item"], "url": page.get("fullurl"),
            "series_page": series}


def _claims(entity: dict, prop: str) -> list:
    out = []
    for c in (entity.get("claims") or {}).get(prop) or []:
        if c.get("rank") == "deprecated":
            continue
        v = ((c.get("mainsnak") or {}).get("datavalue") or {}).get("value")
        if v is not None:
            out.append(v)
    return out


def _date(value: dict) -> Optional[tuple[str, int]]:
    """Wikidata time -> ("2025-09-19", precision). Precision 11 = day,
    10 = month, 9 = year; anything coarser is dropped."""
    t, precision = (value or {}).get("time"), (value or {}).get("precision", 0)
    if not t or precision < 9:
        return None
    y, m, d = t.lstrip("+").split("T")[0].split("-")[:3]
    parts = [y] + ([m] if precision >= 10 else []) + ([d] if precision >= 11 else [])
    return "-".join(parts), precision


def _earliest(values: list) -> Optional[tuple[str, int]]:
    dates = [d for d in (_date(v) for v in values) if d]
    return min(dates, key=lambda d: d[0]) if dates else None


def _entities(ids: list[str], props: str) -> dict:
    if not ids:
        return {}
    data = http_json(WIKIDATA_API, {"action": "wbgetentities", "ids": "|".join(ids), "props": props,
                                    "languages": "en", "languagefallback": 1})
    return (data or {}).get("entities") or {}


def _label(entity: dict) -> Optional[str]:
    return ((entity.get("labels") or {}).get("en") or {}).get("value")


def _released_by(when: Optional[str]) -> bool:
    """Has a date string ("2026", "2026-09", "2026-09-19") passed?"""
    if not when:
        return False
    parts = [int(x) for x in when.split("-")]
    y, m, d = (parts + [12, 28][len(parts) - 1:])[:3] if len(parts) < 3 else parts
    try:
        return date(y, m, d) <= datetime.now(timezone.utc).date()
    except ValueError:
        return False


def entity_facts(qid: str) -> Optional[dict]:
    entity = _entities([qid], "claims|descriptions|labels").get(qid)
    if not entity or "missing" in entity:
        return None
    # Publication date; a product LINE item (a "series" page) often has only
    # an inception date, which for a line is its launch.
    released = _earliest(_claims(entity, "P577")) or _earliest(_claims(entity, "P571"))
    maker_ids = [v.get("id") for v in _claims(entity, "P178") or _claims(entity, "P176") if isinstance(v, dict)]
    before = [v.get("id") for v in _claims(entity, "P155") if isinstance(v, dict)]
    after = [v.get("id") for v in _claims(entity, "P156") if isinstance(v, dict)]
    related = _entities(list(dict.fromkeys(maker_ids[:1] + before[:1] + after[:1])), "labels|claims")

    def named(ids, with_date=False):
        if not ids or ids[0] not in related:
            return None
        e = related[ids[0]]
        out = {"name": _label(e), "qid": ids[0]}
        if with_date:
            d = _earliest(_claims(e, "P577")) or _earliest(_claims(e, "P571"))
            out["released"] = d[0] if d else None
        return out if out["name"] else None

    successor = named(after, with_date=True)
    if successor:
        successor["is_out"] = _released_by(successor.get("released"))
    return {
        "name": _label(entity),
        "description": ((entity.get("descriptions") or {}).get("en") or {}).get("value"),
        "released": released[0] if released else None,
        "released_precision": released[1] if released else None,
        "maker": (named(maker_ids) or {}).get("name"),
        "predecessor": named(before, with_date=True),
        "successor": successor,
        "wikidata_url": f"https://www.wikidata.org/wiki/{qid}",
    }


# ------------------------------------------------------------------ cache

def _cache_load() -> dict:
    try:
        with CACHE_PATH.open("r", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        return {r["key"]: r for r in rows if isinstance(r, dict) and "key" in r}
    except (OSError, json.JSONDecodeError):
        return {}


def _cache_get(key: str) -> Optional[dict]:
    row = _cache_load().get(key)
    if not row:
        return None
    age = time.time() - row.get("at", 0)
    data = row.get("data") or {}
    return data if age <= (FOUND_TTL_S if data.get("available") else MISS_TTL_S) else None


def _cache_put(key: str, data: dict) -> None:
    try:
        rows = _cache_load()
        rows[key] = {"key": key, "at": time.time(), "data": data}
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with CACHE_PATH.open("w", encoding="utf-8") as f:
            for r in rows.values():
                f.write(json.dumps(r) + "\n")
    except OSError:
        pass


# ------------------------------------------------------------------ public

def _miss(reason: str) -> dict:
    return {"available": False, "reason": reason}


def product_facts(title: str) -> dict:
    """
    {available, name, description, released ("2025-09-19" / "2025-09" /
    "2025"), released_precision, maker, predecessor {name, released},
    successor {name, released, is_out}, series_page, wikipedia_url,
    wikidata_url, source} -- or {available: False, reason}. Cached; never
    raises.
    """
    from src.collect.web_specs import _key, short_title

    name = short_title(title or "")
    key = _key(name)
    if not key:
        return _miss("No product name to look up.")
    cached = _cache_get(key)
    if cached is not None:
        return cached
    try:
        page = find_page(name)
        facts = entity_facts(page["qid"]) if page else None
        if not page:
            data = _miss("No Wikipedia page for this product.")
        elif not facts:
            data = _miss("Wikidata had no entry for this product's page.")
        else:
            data = {"available": True, **facts, "series_page": page["series_page"],
                    "wikipedia_title": page["title"], "wikipedia_url": page["url"],
                    "source": "Wikidata (CC0), found through Wikipedia"}
    except Exception as e:  # noqa: BLE001 -- a lookup failure is a miss
        return _miss(f"Lookup failed ({type(e).__name__}).")
    _cache_put(key, data)
    return data
