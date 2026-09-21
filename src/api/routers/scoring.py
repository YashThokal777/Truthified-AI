from fastapi import APIRouter, Query
from typing import Optional
from src.api.services import _assess, _product_payload, _assess_events

router = APIRouter()

@router.get("/api/product/{product_id}")
def product(product_id: str, title: str = Query(...)):
    """FR35: score, CI, band, six contributions, sources, refusal path."""
    units, result = _assess(product_id, title)
    return _product_payload(product_id, title, units, result)

@router.get("/api/product/{product_id}/assess-stream")
def assess_stream(product_id: str, title: str = Query(...)):
    """
    Same result as GET /api/product/{id}, plus REAL progress events on
    the way there -- see _assess_events' docstring for what "real"
    means here.
    """
    from fastapi.responses import StreamingResponse

    return StreamingResponse(_assess_events(product_id, title),
                              media_type="text/event-stream")
