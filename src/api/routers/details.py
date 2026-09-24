from typing import Optional

from fastapi import APIRouter, Query

from src.api.services import _assess, _product_specs

router = APIRouter()


@router.get("/api/product/{product_id}/details")
def product_details(product_id: str, title: str = Query(...)):
    """
    Full product details, independent of the RAG chat's evidence-only
    contract -- see _product_specs' own docstring for the source order
    (the matched Amazon.in listing's spec table, then GSMArena / a
    web-searched spec page via src.collect.web_specs, then a labelled
    AI-general-knowledge sheet). Always attempts an answer: unlike /ask, there is no
    "insufficient evidence" outcome here, because nothing on this route is
    a claim about what reviewers said.
    """
    units, _result = _assess(product_id, title)
    return _product_specs(title, units)


@router.get("/api/product/{product_id}/profile")
def product_profile(product_id: str, title: str = Query(...)):
    """
    The product page's side column: category path, "Best for" tags (each
    backed by a well-reviewed aspect, with its reason) and the rank among
    same-kind products checked this session. Fast -- reuses the cached
    assessment, no live fetch. See src.api.product_profile.
    """
    from src.api.product_profile import build_profile

    return build_profile(product_id, title)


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
