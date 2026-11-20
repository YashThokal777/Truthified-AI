from typing import Optional

from fastapi import APIRouter, Query

from src.api.research import build_research

router = APIRouter()


@router.get("/api/product/{product_id}/research")
def product_research(product_id: str, title: str = Query(...),
                     asin: Optional[str] = Query(None)):
    """
    The Research tab: expert reviews (searched, fetched and quoted live,
    cached 7 days -- see src.collect.expert_reviews) plus the YouTube
    creator reviews and Reddit threads the score was built from. Always
    200: a product with no expert coverage returns experts.available=false
    with a reason, not an error. Expert reviews never feed the score -- see
    src.api.research's docstring.
    """
    return build_research(product_id, title, asin)
