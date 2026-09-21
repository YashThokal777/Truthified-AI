from fastapi import APIRouter, Query
from typing import Optional
from src.api.services import _assess, _product_payload, EVIDENCE_KIND, PRIMARY_SOURCES, TAU_FAB, _ASSESS_CACHE, _ASSESS_CACHE_TTL_S, _KNOWN_BRANDS, _CLARIFY_CATEGORY_CHIPS, _candidate_relevance, _CANDIDATE_MIN_RELEVANCE

router = APIRouter()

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
        from src.collect.amazon_in_opencli import (
            MAX_CANDIDATES, OpenCliError, search_amazon_in)
        from src.resolve import link_preview
        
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
            hits = search_amazon_in(q)[:MAX_CANDIDATES]
        except OpenCliError:
            hits = []

        relevant = [
            (title, asin) for title, asin in hits
            if _candidate_relevance(q, title) >= _CANDIDATE_MIN_RELEVANCE
        ][:3]

        candidates = []
        for title, asin in relevant:
            product_id, mint_title = D.mint_ephemeral_product(title)
            source_url = f"https://www.amazon.in/dp/{asin}"
            preview = link_preview.fetch_preview(source_url, title_fallback=title)
            candidates.append({
                "product_id": product_id,
                "title": mint_title,
                "image_url": preview["image_url"],
                "source_url": source_url,
            })
        return {"candidates": candidates}
    except Exception as e:
        import traceback
        return {"error": traceback.format_exc()}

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
        "source_url": url,
        "available": preview["available"],
    }


@router.get("/api/product/{product_id}/units")
def product_units(product_id: str, title: str = Query(...),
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

    units, _ = _assess(product_id, title)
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


@router.get("/api/session/recent")
def recent_session_products(exclude: Optional[str] = None):
    """
    Every product still in _ASSESS_CACHE for this process (last
    _ASSESS_CACHE_TTL_S) -- NOT a recommendation engine. There is no
    catalogue to search or rank a product against (see this module's own
    docstring on why), so this is the honest alternative: what this same
    user already looked up in this session, with the same real numbers
    GET /api/product/{id} would return for each, nothing ranked or
    searched. Backs the dashboard's "Compare with products you checked"
    section, not a "Better Alternatives" feature this project doesn't have.
    """
    import time

    out = []
    now = time.monotonic()
    for (pid, title_), (stamp, units, result) in list(_ASSESS_CACHE.items()):
        if now - stamp > _ASSESS_CACHE_TTL_S or pid == exclude or result.get("refused"):
            continue
        payload = _product_payload(pid, title_, units, result)
        concerns = [f for f in payload["factors"] if f["available"] and f["value"] < 0.45]
        worst = min(concerns, key=lambda f: f["value"]) if concerns else None
        sentiment = payload["sentiment"]
        out.append({
            "product_id": pid, "title": title_,
            "trust_score": payload["trust_score"], "band": payload["band"],
            "verdict": payload["verdict"],
            "dominant_sentiment": max(sentiment, key=sentiment.get) if sentiment else None,
            "main_concern": worst["name"] if worst else None,
        })
    return {"products": out}
