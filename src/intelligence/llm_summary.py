"""
AI-generated review summary.

Requested directly, and explicitly chosen over the non-generative "evidence
digest" alternative that was also on offer -- so this is, deliberately, the
one place in this project that generates prose rather than only quoting
units or reporting a number. src/api/main.py's NFR11 note records the
boundary this still has to respect even here: the prompt below is given
ONLY real, already-computed aggregate numbers (sentiment, per-aspect
distributions, the band) and a small sample of real credible-unit quotes,
and is instructed to describe what reviewers said and how often -- never
whether the product is good. That instruction is the whole reason this
module is allowed to exist next to a dashboard whose entire other design is
"never imply a verdict on product quality."

CACHING (src/db/models.py's ProductSummaryRecord, "product_summaries")
    A paid external call on every dashboard view would be a real, avoidable
    cost, so this follows the exact cache-check-then-generate-then-upsert
    shape src/collect/author_profiles.py already uses for Reddit/YouTube
    author lookups: serve the cached row unless the evidence base has
    actually changed (n_credible differs from what was last summarized),
    never regenerate on a timer.

NEVER RAISES
    A missing GEMINI_API_KEY, a network failure, or a malformed model
    response all degrade to `{"available": False, "reason": ...}` -- the same
    never-crash contract every other external dependency in this project
    already has (opencli, the YouTube Data API, ...). A summary failure must
    cost one missing card, not the whole page.
"""

from __future__ import annotations

from typing import Optional, Sequence

from src.intelligence.gemini import MODEL_NAME, any_api_key, consume_model_used, generate_json

_SYSTEM_PROMPT = (
    "You summarize product reviews for a research dashboard that measures "
    "review TRUST, not product quality. Use ONLY the aggregate numbers and "
    "quotes given to you below -- never invent a claim, a spec, or a detail "
    "not present in them. Describe what reviewers said and how often, never "
    "whether the product is good or worth buying. Respond with a JSON object "
    "and nothing else, with exactly these keys: \"summary\" (2-3 sentences), "
    "\"pros\" (up to 4 short phrases grounded in the data given), \"cons\" "
    "(up to 4 short phrases grounded in the data given). If the evidence is "
    "too thin or one-sided to honestly fill one of those keys, return an "
    "empty list rather than padding it."
)


def _pool_cross_platform(aspect: dict) -> Optional[dict]:
    """
    cross_platform-mode aspects (src/api/main.py's _aspect_breakdown) carry a
    per-source distribution, not one pooled figure. Averaging across sources
    here is a simplification for the prompt only -- not a claim this project
    makes anywhere else, and not what f4's own cross-platform agreement math
    does with the same data.
    """
    dists = aspect.get("distributions")
    if not dists:
        return None
    n = len(dists)
    return {k: sum(d[k] for d in dists.values()) / n
            for k in ("positive", "neutral", "negative")}


def _build_prompt(band: Optional[str], band_blurb: Optional[str], sentiment: dict,
                   aspects: Sequence[dict], sample_quotes: Sequence[str]) -> str:
    lines = [
        f"Overall evidence band: {band or 'unknown'} ({band_blurb or 'no blurb'}).",
        f"Sentiment across all credible reviews: "
        f"{sentiment.get('positive', 0):.0%} positive, "
        f"{sentiment.get('neutral', 0):.0%} neutral, "
        f"{sentiment.get('negative', 0):.0%} negative.",
    ]
    if aspects:
        lines.append("Sentiment by feature, from real aspect-level analysis:")
        for a in aspects:
            dist = a.get("distribution") or _pool_cross_platform(a)
            if dist:
                lines.append(
                    f"  - {a['label']}: {dist['positive']:.0%} positive, "
                    f"{dist['neutral']:.0%} neutral, {dist['negative']:.0%} negative"
                )
    if sample_quotes:
        lines.append("A sample of real review quotes:")
        for q in sample_quotes:
            lines.append(f"  - \"{q}\"")
    return "\n".join(lines)


def generate_summary(band: Optional[str], band_blurb: Optional[str], sentiment: dict,
                      aspects: Sequence[dict], sample_quotes: Sequence[str]) -> dict:
    """
    Calls the Gemini API once. Returns
    {"available": bool, "reason": Optional[str], "summary": Optional[str],
     "pros": [...], "cons": [...], "model": Optional[str]} -- one shape for
    every outcome, so a caller never has to tell "nothing went wrong, there's
    just no summary" apart from a real failure.
    """
    if not any_api_key():
        return _local_or({"available": False,
                          "reason": "No AI provider key is configured (GEMINI_API_KEY, GROQ_API_KEY, ANTHROPIC_API_KEY or OPENAI_API_KEY).",
                          "summary": None, "pros": [], "cons": [], "model": None},
                         aspects, sample_quotes)

    prompt = _build_prompt(band, band_blurb, sentiment, aspects, sample_quotes)
    try:
        parsed = generate_json(_SYSTEM_PROMPT, prompt)
        return {
            "available": True, "reason": None,
            "summary": parsed.get("summary"),
            "pros": parsed.get("pros") or [],
            "cons": parsed.get("cons") or [],
            "model": consume_model_used(),
        }
    except Exception as e:  # noqa: BLE001 -- must degrade, never 500 the dashboard
        return _local_or({"available": False, "reason": f"{type(e).__name__}: {e}",
                          "summary": None, "pros": [], "cons": [], "model": None},
                         aspects, sample_quotes)


def _local_or(unavailable: dict, aspects: Sequence[dict], sample_quotes: Sequence[str]) -> dict:
    """
    The local Flan-T5 fallback (src/intelligence/local_summary.py) when it
    is installed and produces something grounded; otherwise `unavailable`
    exactly as before, so the original reason still reaches the UI.
    """
    from src.intelligence.local_summary import generate_local_summary

    local = generate_local_summary(aspects, sample_quotes)
    return local if local["available"] else unavailable


def get_or_generate_summary(session, product_id: str, n_credible: int,
                             band: Optional[str], band_blurb: Optional[str],
                             sentiment: dict, aspects: Sequence[dict],
                             sample_quotes: Sequence[str]) -> dict:
    """
    Cache-first entry point -- the one this project's API route should call.
    Serves the cached row unless `n_credible` has changed since it was
    generated (the evidence base grew or shrank), the same "recompute only
    when the underlying thing actually changed" rule author_profiles.py
    already applies to author lookups.
    """
    from src.db.models import ProductSummaryRecord

    cached = session.get(ProductSummaryRecord, product_id)
    if cached is not None and cached.n_credible_at_generation == n_credible:
        return {
            "available": cached.summary is not None,
            "reason": None if cached.summary is not None
                      else "Cached: the model produced no usable summary last time.",
            "summary": cached.summary,
            "pros": cached.pros or [], "cons": cached.cons or [],
            "model": cached.model,
            "generated_at": cached.generated_at.isoformat() if cached.generated_at else None,
            "cached": True,
        }

    result = generate_summary(band, band_blurb, sentiment, aspects, sample_quotes)
    if result["available"]:
        _upsert(session, product_id, result, n_credible)
    result["cached"] = False
    result["generated_at"] = None
    return result


def _upsert(session, product_id: str, result: dict, n_credible: int) -> None:
    from sqlalchemy import func
    from sqlalchemy.dialects.postgresql import insert as pg_insert

    from src.db.models import ProductSummaryRecord

    stmt = pg_insert(ProductSummaryRecord).values(
        product_id=product_id, summary=result["summary"],
        pros=result["pros"], cons=result["cons"], model=result["model"],
        n_credible_at_generation=n_credible,
    )
    stmt = stmt.on_conflict_do_update(
        index_elements=["product_id"],
        set_={
            "summary": stmt.excluded.summary, "pros": stmt.excluded.pros,
            "cons": stmt.excluded.cons, "model": stmt.excluded.model,
            "n_credible_at_generation": stmt.excluded.n_credible_at_generation,
            "generated_at": func.now(),
        },
    )
    session.execute(stmt)
    session.commit()
