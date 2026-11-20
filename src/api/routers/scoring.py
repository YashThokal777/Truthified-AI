from fastapi import APIRouter, Query, Request
from typing import Optional
from src.api.services import _assess, _product_payload, _assess_events, note_view

router = APIRouter()

@router.get("/api/product/{product_id}")
def product(request: Request, product_id: str, title: str = Query(...),
            asin: Optional[str] = Query(None)):
    """FR35: score, CI, band, six contributions, sources, refusal path."""
    note_view(getattr(request.state, "sid", None), product_id, title, asin)
    units, result = _assess(product_id, title, asin=asin)
    return _product_payload(product_id, title, units, result)

@router.get("/api/product/{product_id}/assess-stream")
def assess_stream(request: Request, product_id: str, title: str = Query(...),
                   asin: Optional[str] = Query(None)):
    """
    Same result as GET /api/product/{id}, plus REAL progress events on
    the way there -- see _assess_events' docstring for what "real"
    means here. `asin` is optional -- set by the frontend only when this
    product came from a /api/resolve candidate the user picked (see that
    candidate's own `asin` field); see _assess_events' and
    collect_for_query's own docstrings for why passing it through matters.
    """
    from fastapi.responses import StreamingResponse

    note_view(getattr(request.state, "sid", None), product_id, title, asin)

    return StreamingResponse(_assess_events(product_id, title, asin),
                              media_type="text/event-stream")
