from typing import Optional

from fastapi import APIRouter, Query, Request

from src.api.services import _assess, _product_specs

router = APIRouter()


@router.get("/api/product/{product_id}/details")
def product_details(product_id: str, title: str = Query(...),
                    asin: Optional[str] = Query(None)):
    """
    Full product details, independent of the RAG chat's evidence-only
    contract -- see _product_specs' own docstring for the source order
    (the matched Amazon.in listing's spec table, then GSMArena / a
    web-searched spec page via src.collect.web_specs, then a labelled
    AI-general-knowledge sheet). Always attempts an answer: unlike /ask, there is no
    "insufficient evidence" outcome here, because nothing on this route is
    a claim about what reviewers said.
    """
    units, _result = _assess(product_id, title, asin=asin)
    return _product_specs(title, units)


@router.get("/api/product/{product_id}/profile")
def product_profile(request: Request, product_id: str, title: str = Query(...),
                    asin: Optional[str] = Query(None)):
    """
    The product page's side column: category path, "Best for" tags (each
    backed by a well-reviewed aspect, with its reason) and the rank among
    same-kind products checked this session. Fast -- reuses the cached
    assessment, no live fetch. See src.api.product_profile.
    """
    from src.api.product_profile import build_profile

    return build_profile(product_id, title, asin, getattr(request.state, "sid", None))


@router.get("/api/product/{product_id}/images")
def product_images(product_id: str, title: str = Query(...), asin: Optional[str] = Query(None)):
    """
    The Amazon.in listing's photo gallery -- live on first view (one page
    visit through OpenCLI, shared with the Specs tab's 24h cache), so kept
    apart from /profile. Always 200: available=false with a reason when
    there is no listing or no photos.
    """
    from src.api.product_profile import build_images

    return build_images(product_id, title, asin)


@router.get("/api/product/{product_id}/facts")
def product_facts(product_id: str, title: str = Query(...)):
    """
    Release date, maker, previous and next model -- from Wikidata, found
    through Wikipedia's search (src.collect.wiki_facts). Plain HTTP, no
    browser, cached 30 days, independent of the assessment. Always 200:
    available=false with a reason when there is no page (common for smaller
    brands).
    """
    from src.collect.wiki_facts import product_facts as facts

    return facts(title)


@router.get("/api/product/{product_id}/product-score")
def product_score(product_id: str, title: str = Query(...),
                  asin: Optional[str] = Query(None)):
    """
    The Product Score (src.intelligence.verdict, or the formula in
    src.intelligence.product_score until the verdict is ready -- see
    `verdict_status`), plus `expert_status`: "ready" once the
    background lookup (src.api.research.prefetch_experts) has finished,
    "pending" while it runs -- the dashboard asks again until it isn't.
    Reuses the cached assessment; never scrapes anything itself.
    """
    from src.api.research import expert_status, prefetch_experts
    from src.api.services import _aspect_breakdown, _product_score
    from src.trust import factors as F

    from src.collect.expert_reviews import cached_expert_reviews
    from src.api.services import _verdict_specs
    from src.intelligence import verdict as V

    units, result = _assess(product_id, title, asin=asin)
    if not result.get("refused"):
        prefetch_experts(title)  # no-op when cached or already running
    aspects = [] if result.get("refused") else _aspect_breakdown(units, F, title)
    e_status = expert_status(title)

    # The flash.co-style verdict (src.intelligence.verdict) runs in the
    # background once the expert lookup is done, so it scores with the
    # experts' findings; until then the formula score is shown.
    experts = cached_expert_reviews(title)
    from src.intelligence.gemini import any_api_key

    if result.get("refused"):
        v_status = "not_started"
    elif not any_api_key():
        # No provider to run the scoring agent: say so once, rather than
        # "failed" -> retried -> polled by the page for minutes.
        v_status = "unavailable"
    elif e_status == "pending":
        v_status = "waiting_for_experts"
    else:
        v_status = V.start_verdict(title, units, result, experts,
                                   lambda: _verdict_specs(title, units))
    return {**_product_score(units, result, aspects, title),
            "expert_status": e_status, "verdict_status": v_status}


@router.get("/api/product/{product_id}/insights")
def product_insights(product_id: str, title: str = Query(...),
                     asin: Optional[str] = Query(None)):
    """
    The ML insights panel (src.intelligence.insights): languages, discovered
    topics, unusual reviews, sarcasm flags and similar products. Display
    only; reuses the cached assessment and never changes a score. Each
    section reports `available: false` with a reason when its model is not
    installed.
    """
    from src.api.services import _aspect_breakdown
    from src.intelligence.insights import compute_insights
    from src.trust import factors as F

    units, result = _assess(product_id, title, asin=asin)
    aspects = [] if result.get("refused") else _aspect_breakdown(units, F, title)
    return compute_insights(product_id, title, units, result, aspects)


@router.get("/api/ml/status")
def ml_status():
    """Which optional local models are installed (src.intelligence.local_models)."""
    from src.intelligence.local_models import status

    return status()


@router.get("/api/validation")
def validation():
    """The human-validation status (services.VALIDATION), for the standalone
    /methodology page, which has no product payload to read it from -- so
    it shows the same result a product page's Methodology tab does."""
    from src.api.services import VALIDATION

    return VALIDATION


@router.get("/api/product/{product_id}/good-for")
def product_good_for(product_id: str, title: str = Query(...),
                     asin: Optional[str] = Query(None)):
    """
    "What it's good for" (src.intelligence.good_for): use cases the credible
    reviews and the real spec sheet support, each line citing its evidence,
    plus who should look elsewhere. Display only; never changes a score.
    Always 200: `available: false` with a reason when there is too little
    to go on.
    """
    from src.api.services import _aspect_breakdown, _verdict_specs
    from src.intelligence.good_for import good_for
    from src.trust import factors as F

    units, result = _assess(product_id, title, asin=asin)
    aspects = [] if result.get("refused") else _aspect_breakdown(units, F, title)
    return good_for(product_id, title, units, result, aspects,
                    specs_fn=lambda: _verdict_specs(title, units))


@router.get("/api/product/{product_id}/share.png", include_in_schema=False)
def product_share_image(product_id: str, title: str = Query(...)):
    """
    Link-preview image for a shared product page (src.api.share_image).
    Cache only: a crawler opening a shared link must never start a live
    scrape, so with no cached assessment this is the site-wide image.
    """
    from pathlib import Path

    from fastapi.responses import FileResponse, Response

    from src.api.services import _cache_get, _product_payload
    from src.api.share_image import render_share_png

    hit = _cache_get(product_id, title)
    if hit is None:
        root = Path(__file__).resolve().parents[3] / "frontend"
        for p in (root / "dist" / "og-image.png", root / "public" / "og-image.png"):
            if p.is_file():
                return FileResponse(p, media_type="image/png", headers={"Cache-Control": "no-cache"})
        return Response(status_code=404)
    units, result = hit
    png = render_share_png(title, _product_payload(product_id, title, units, result))
    return Response(png, media_type="image/png", headers={"Cache-Control": "public, max-age=3600"})
