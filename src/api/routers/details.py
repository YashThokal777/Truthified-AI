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
