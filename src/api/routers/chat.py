from fastapi import APIRouter, Query
from pydantic import BaseModel, Field
from typing import Literal, Optional
from src.api.services import (_assess, _product_payload, _amazon_spec_answer,
                              _chat_spec_sheet)

router = APIRouter()


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    text: str = Field(..., max_length=4000)


class ChatRequest(BaseModel):
    title: str = Field(..., min_length=1)
    message: str = Field(..., min_length=1, max_length=1000)
    # Oldest first, NOT including `message`. src/rag/chat.py keeps only the
    # last few turns and truncates each, so a long thread can't grow the
    # prompt without bound.
    history: list[ChatTurn] = Field(default_factory=list)
    # The Amazon.in listing the user picked, when there was one -- see
    # services._PICKED_ASIN.
    asin: Optional[str] = None


@router.post("/api/product/{product_id}/chat")
def chat(product_id: str, req: ChatRequest):
    """
    The Ask tab's chatbot (src/rag/chat.py): answers anything about the
    product from its Amazon.in listing specs, the authenticity-filtered
    reviews and Truthified's own assessment, with the conversation so far
    for follow-ups. GET .../ask below is unchanged and still the
    evidence-only, abstain-by-design endpoint the RAG evaluation measures.

    Specs come from services._chat_spec_sheet: the matched Amazon.in
    listing, else GSMArena / a web-searched spec page (src.collect.
    web_specs) -- the same cached fetches the Specs tab uses, so opening
    Specs and asking a spec question never look the same product up twice.
    Always 200 for a known product -- chat_reply never raises.
    """
    from src.rag.chat import chat_reply

    units, result = _assess(product_id, req.title, asin=req.asin)
    facts = _product_payload(product_id, req.title, units, result)
    listing = _chat_spec_sheet(req.title, units)

    history = [{"role": t.role, "text": t.text} for t in req.history]
    return chat_reply(units, facts, req.title, req.message, history, listing)

@router.get("/api/product/{product_id}/summary")
def ai_summary(product_id: str, title: str = Query(...),
               asin: Optional[str] = Query(None)):
    """
    AI-generated review summary -- the SUMMARY TEXT is regenerated on
    every call (the evidence it's built from comes from _ASSESS_CACHE
    when this call lands within the same page view, but the Gemini call
    itself is never cached: cheap relative to collection, and caching a
    model response is its own can of worms this doesn't need to open).
    src/
    intelligence/llm_summary.py's module docstring has the exact NFR11
    boundary this respects (describes the evidence, never whether the
    product is good). Always returns 200: `available: False` with a
    `reason` covers no API key configured, a refused product, and any
    model/network failure -- one shape, not a special case per cause.
    """
    from src.intelligence.llm_summary import generate_summary
    from src.trust import factors as F

    units, result = _assess(product_id, title, asin=asin)
    if result.get("refused"):
        return {"available": False,
                "reason": "No credible evidence base to summarize.",
                "summary": None, "pros": [], "cons": [], "model": None}

    payload = _product_payload(product_id, title, units, result)
    credible = F.credible_subset(units)
    # Not cherry-picked for sentiment -- just the first few credible units
    # with real text, truncated so one long review can't dominate the
    # prompt. The model is told these are a SAMPLE, not the full evidence.
    sample_quotes = [u.text[:200] for u in credible if u.text][:8]

    return generate_summary(
        payload["band"], payload["band_blurb"], payload["sentiment"],
        payload["aspects"], sample_quotes,
    )


@router.get("/api/product/{product_id}/ask")
def ask(product_id: str, title: str = Query(...),
        asin: Optional[str] = Query(None), q: str = Query(..., min_length=2)):
    """
    FR29-FR32: an answer grounded only in units that passed the filter.

    The hard pre-filter lives in `src.rag.retrieve.is_retrievable` and runs
    BEFORE similarity, so an excluded unit is never a candidate. Enforced by
    tests/test_rag_filter.py, which the SRS's definition of done names.

    Abstention is a valid response and returns 200 with `abstained: true`.

    ADDED 2026-09-05: on an abstention specifically, also offers
    `spec_answer` -- a clearly-labelled, NOT-evidence-grounded fallback
    from src.intelligence.product_specs, for exactly the case rag_answer
    just abstained on (no review mentions a spec/compatibility question
    at all). Never populated when rag_answer actually found something to
    cite -- real evidence always wins, this only fills a genuine gap.
    See product_specs.py's own docstring for the safety design; the
    `"source": "ai_generated_unverified"` tag on the object is what the
    frontend keys its distinct, non-dismissable styling on.

    ADDED 2026-09-15: on the SAME abstention, also offers
    `amazon_spec_answer` -- real spec data from the matched Amazon.in
    listing (src.api.services._amazon_spec_answer), when the question
    happens to match something in it. Deliberately alongside
    `spec_answer`, not instead of it: real retailer data is more
    trustworthy than a general-knowledge guess when it's actually on
    topic, but it doesn't cover every question the guess might, so both
    are offered and the frontend renders whichever are present. Neither
    ever replaces the evidence-grounded answer above them -- both are
    None/absent whenever rag_answer did not abstain.
    """
    from src.rag import answer as rag_answer

    units, result = _assess(product_id, title, asin=asin)
    payload = rag_answer(units, q, result)

    if payload.get("abstained"):
        from src.intelligence.product_specs import generate_spec_answer

        # Same permissive brand guess demo.collect_live_units/_assess_events
        # already make -- not a real brand lookup, and it does not need to
        # be one here either.
        parts = title.strip().split()
        brand = parts[0] if parts else None
        spec = generate_spec_answer(title, brand, q)
        payload["spec_answer"] = {**spec, "source": "ai_generated_unverified"}

        amazon_spec = _amazon_spec_answer(units, q)
        if amazon_spec is not None:
            payload["amazon_spec_answer"] = amazon_spec

    return payload
