import re

from fastapi import APIRouter, Query, Request
from typing import Optional
from src.api.services import _assess, _product_payload, EVIDENCE_KIND, PRIMARY_SOURCES, TAU_FAB, _KNOWN_BRANDS, _CLARIFY_CATEGORY_CHIPS, _candidate_relevance, _CANDIDATE_MIN_RELEVANCE, _RESOLVE_SEARCH_DEPTH, _RESOLVE_MAX_CANDIDATES, _candidate_variant_badge, _query_names_a_specific_model, _live_family_clarify, _family_clarify

router = APIRouter()

# How a brand is written when it is added back to a title (see /api/resolve).
_BRAND_DISPLAY = {"boat": "boAt", "oneplus": "OnePlus", "iqoo": "iQOO", "jbl": "JBL",
                  "hp": "HP", "lg": "LG", "tcl": "TCL", "realme": "realme"}

@router.get("/api/health")
def health():
    return {"ok": True}

@router.get("/api/search")
def search(q: str = Query(..., min_length=1)):
    """
    Mint an ephemeral product id for whatever was typed. There is no
    catalogue to resolve against and nothing persists to be ambiguous
    WITH, so every query becomes a fresh live assessment -- see
    demo.mint_ephemeral_product's docstring for the one accepted
    limitation this carries (two different phrasings of the same
    product mint two different ids).
    """
    import demo as D

    product_id, title = D.mint_ephemeral_product(q)
    return {"product_id": product_id, "title": title}

@router.get("/api/resolve")
def resolve(q: str = Query(..., min_length=1)):
    try:
        import traceback
        import demo as D
        from src.collect.amazon_in_opencli import OpenCliError
        from src.resolve import fast_search

        stripped = q.strip().lower()
        if stripped in _KNOWN_BRANDS:
            return {
                "candidates": [],
                "clarify": {
                    "message": f"What would you like to check from {q.strip().title()}?",
                    "chips": _CLARIFY_CATEGORY_CHIPS,
                },
            }

        try:
            # SearXNG + 24h cache, browser search as the fallback -- see
            # src.resolve.fast_search's module docstring.
            hits = fast_search.search_candidates(q)[:_RESOLVE_SEARCH_DEPTH]
        except OpenCliError:
            hits = []

        relevant = [
            (title, asin) for title, asin in hits
            if _candidate_relevance(q, title) >= _CANDIDATE_MIN_RELEVANCE
        ]

        # Phase 2 -- see _live_family_clarify's and _family_clarify's own
        # docstrings. EVERY bare product-family query ("raspberry pi",
        # "iphone") clarifies, not only a low-diversity one -- CONFIRMED
        # LIVE 2026-09-23 (direct panel feedback): a full candidate grid
        # for "iphone" was still not the wanted UX even though Amazon's own
        # ranking made it a GOOD grid. Live results are tried first (always
        # current -- see _live_family_clarify on why a static list can't
        # keep up with a catalogue that gains an iPhone 18 mid-session);
        # the curated/LLM lineup is the fallback for a live result too thin
        # to build a real choice from. Fully fail-soft: both return None
        # falls straight through to the plain candidate list below,
        # unchanged.
        if not _query_names_a_specific_model(q):
            clarify = _live_family_clarify(q, relevant, _KNOWN_BRANDS) or _family_clarify(q)
            if clarify:
                return {"candidates": [], "clarify": clarify}

        relevant = relevant[:_RESOLVE_MAX_CANDIDATES]

        # A listing title can leave the brand out ("Stone 350 Plus, 12W ..."
        # for a boAt speaker). The brand the user typed is put back, because
        # every source downstream searches by this title: without it Reddit
        # was searched for "Stone 350 Plus 12W review" (2026-09-28).
        q_brand = next((w for w in re.findall(r"[a-z0-9]+", stripped) if w in _KNOWN_BRANDS), None)

        candidates = []
        for title, asin in relevant:
            if q_brand and q_brand not in title.lower():
                title = f"{_BRAND_DISPLAY.get(q_brand, q_brand.title())} {title}"
            # check_existing=False: this title is already one specific,
            # ASIN-backed listing, not an ambiguous phrase to disambiguate --
            # see mint_ephemeral_product's own docstring for the collapsed-
            # variant bug this avoids when two candidates in this same list
            # (e.g. an 8GB and a 4GB board) differ only in a capacity number.
            product_id, mint_title = D.mint_ephemeral_product(title, check_existing=False)
            source_url = f"https://www.amazon.in/dp/{asin}"
            # No page fetch here -- see src.resolve.fast_search's module
            # docstring (point 3). A cached listing fills image+price on the
            # first paint; otherwise the image is the ASIN-keyed CDN URL and
            # the price arrives later from /api/resolve/details.
            known = fast_search.cached_listing(asin) or {}
            candidates.append({
                "product_id": product_id,
                "title": mint_title,
                "image_url": known.get("image_url") or fast_search.asin_image_url(asin),
                "price": known.get("price"),
                "in_stock": known.get("in_stock"),
                "source_url": source_url,
                # Round-tripped by the frontend into assess-stream's own
                # `asin` param -- see collect_for_query's docstring for why
                # carrying the EXACT listing through, instead of letting
                # collection re-search by title text, matters once there is
                # more than one real variant to tell apart.
                "asin": asin,
                # Display-only distinguisher (RAM/tier/kit) -- see
                # _candidate_variant_badge's own docstring.
                "variant": _candidate_variant_badge(title),
            })
        return {"candidates": candidates}
    except Exception as e:
        import traceback
        return {"error": traceback.format_exc()}

@router.get("/api/resolve/details")
def resolve_details(asins: str = Query(..., min_length=10), browser: bool = False):
    """
    {details: {asin: {image_url, price, available}}} for up to
    _RESOLVE_MAX_CANDIDATES comma-separated ASINs -- the second half of
    /api/resolve, called by the frontend once the candidate cards are
    already showing. Plain HTTP only by default (seconds); the frontend asks
    again with browser=true for just the ASINs that came back unavailable.
    See src.resolve.fast_search.listing_details.
    """
    from src.resolve import fast_search

    wanted = [a.strip().upper() for a in asins.split(",") if a.strip()]
    return {"details": fast_search.listing_details(wanted[:_RESOLVE_MAX_CANDIDATES],
                                                   browser_fallback=browser)}

@router.get("/api/resolve_link")
def resolve_link(url: str = Query(..., min_length=1)):
    """
    "Do you mean this product?" for a pasted product link, from ANY
    site -- see src.resolve.link_preview's own module docstring for why
    the same mechanism handles Amazon.in and an arbitrary page alike.

    Always returns 200. `available: false` means the page couldn't be
    fetched, OR (see link_preview.fetch_preview's own docstring)
    fetched fine but had no product image -- the strongest signal this
    is a search/category page, not one specific product. The `title`
    that ships alongside is still a best-effort fallback (may be the
    raw url), and the frontend does NOT treat it as real: a title we
    cannot back with an image never starts an assessment on its own.
    """
    import demo as D
    from src.resolve import link_preview

    preview = link_preview.fetch_preview(url)
    product_id, title = D.mint_ephemeral_product(preview["title"])
    return {
        "product_id": product_id,
        "title": title,
        "image_url": preview["image_url"],
        "price": preview.get("price"),
        "source_url": url,
        "available": preview["available"],
    }


@router.get("/api/product/{product_id}/units")
def product_units(product_id: str, title: str = Query(...),
                  asin: Optional[str] = Query(None),
                  factor: Optional[str] = None,
                  limit: int = Query(50, ge=1, le=300)):
    """
    FR36: the evidence behind a number, so every value is clickable through.

    `factor` selects the units that FACTOR actually consumed, which is not
    always the whole set -- f1 reads every unit while the others read the
    credible subset, and f3 reads only YouTube units carrying a video
    declaration. Returning the full set regardless would make the
    drill-through a lie of omission.
    """
    from src.trust import factors as F

    units, _ = _assess(product_id, title, asin=asin)
    credible = set(map(id, F.credible_subset(units)))

    chosen = units
    if factor in ("f2", "f4", "f5", "f6"):
        chosen = [u for u in units if id(u) in credible]
    elif factor == "f3":
        chosen = [u for u in units
                  if getattr(u, "video_sponsored", None) is not None]

    out = []
    for u in chosen[:limit]:
        out.append({
            "text": u.text,
            "source": u.source,
            "timestamp": u.timestamp.isoformat() if u.timestamp else None,
            "rating": u.rating,
            "verified_purchase": u.verified_purchase,
            "helpful_vote": u.helpful_vote,
            "like_count": getattr(u, "like_count", None),
            "sentiment_label": u.sentiment_label,
            "source_url": u.source_url,
            "video_sponsored": getattr(u, "video_sponsored", None),
            "in_credible_subset": id(u) in credible,
            # --- provenance and the transcript audit trail ---------------
            # `source` alone renders a creator's spoken review and a viewer
            # comment identically ("youtube"), which is precisely the
            # distinction this whole feature turns on, so the kind is
            # labelled explicitly rather than left for the frontend to
            # infer.
            "evidence_kind": EVIDENCE_KIND.get(u.source, u.source),
            "is_primary": u.source in PRIMARY_SOURCES,
            # Present only on transcripts. `dropped` is included on purpose:
            # "why these passages and not the other forty" is the question
            # a ten-minute video collapsing to one score has to answer.
            "transcript_passages": getattr(u, "transcript_passages", None),
            "transcript_dropped": getattr(u, "transcript_dropped", None),
            "sponsorship_disclosure": getattr(u, "sponsorship_disclosure", None),
        })
    return {"product_id": product_id, "factor": factor,
            "n_returned": len(out), "n_matching": len(chosen),
            "tau_fab": TAU_FAB, "units": out}


def _brief_product_score(ps):
    """{score, band, reliable, method} for list views, or None. `method`
    ("verdict" or "formula") because the two are different scales and a
    list must not rank one against the other."""
    if not ps or not ps.get("available"):
        return None
    return {"score": ps["score"], "band": ps["band"], "reliable": ps["reliable"],
            "method": ps.get("method", "formula")}


@router.get("/api/session/recent")
def recent_session_products(request: Request, exclude: Optional[str] = None):
    """
    Every product THIS BROWSER opened (the `tsid` cookie, see
    services.session_entries) that is still in _ASSESS_CACHE (last
    _ASSESS_CACHE_TTL_S) -- NOT a recommendation engine. There is no
    catalogue to search or rank a product against (see this module's own
    docstring on why), so this is the honest alternative: what this same
    user already looked up in this session, with the same real numbers
    GET /api/product/{id} would return for each, nothing ranked or
    searched. Backs the dashboard's "Compare with products you checked"
    section, not a "Better Alternatives" feature this project doesn't have.
    """
    from src.api.services import session_entries

    out = []
    for pid, title_, units, result, asin in session_entries(getattr(request.state, "sid", None)):
        if pid == exclude or result.get("refused"):
            continue
        payload = _product_payload(pid, title_, units, result)
        concerns = [f for f in payload["factors"] if f["available"] and f["value"] < 0.45]
        worst = min(concerns, key=lambda f: f["value"]) if concerns else None
        sentiment = payload["sentiment"]
        out.append({
            "product_id": pid, "title": title_, "asin": asin,
            "trust_score": payload["trust_score"], "band": payload["band"],
            "verdict": payload["verdict"],
            "dominant_sentiment": max(sentiment, key=sentiment.get) if sentiment else None,
            "main_concern": worst["name"] if worst else None,
            "product_score": _brief_product_score(payload.get("product_score")),
        })
    return {"products": out}
