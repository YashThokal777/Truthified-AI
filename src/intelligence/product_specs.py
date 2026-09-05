"""
Labeled, AI-generated spec/compatibility fallback -- deliberately NOT
grounded in reviews, and never presented as if it were.

WHY THIS EXISTS AND WHY IT IS SEPARATE FROM THE RAG ANSWER
    src/rag/retrieve.py::answer() is grounded ONLY in units that passed the
    authenticity filter; it abstains, honestly, when no review mentions a
    question at all -- the common case for a spec/compatibility question
    ("does this work with a MacBook"), since most reviewers never narrate
    connection types. This module is the fallback for exactly that gap:
    when there is genuinely no review evidence, offer a clearly-labeled
    answer from the model's general knowledge instead of leaving the user
    with nothing -- but never let it be mistaken for the evidence-grounded
    answer. src/api/main.py's `ask` route only calls this when rag_answer's
    own `abstained` is True.

THE LABEL IS NOT THE SAFETY MECHANISM -- THE PROMPT IS
    llm_summary.py's own prompt already forbids inventing "a claim, a spec,
    or a detail" not present in the data it is given, for the review-summary
    feature. This module's entire subject IS specs, so it cannot use that
    rule -- instead it constrains HOW a spec/compatibility claim may be
    phrased: no confident exact numbers, no bare yes/no on compatibility,
    always name the underlying mechanism so the user can verify it
    themselves, always closed with a "confirm before relying on this" line.
    This is a soft guarantee (an instruction to the model, not a hard
    constraint) and is disclosed as such via the caller attaching
    `source: "ai_generated_unverified"` to every response -- not just when
    the model happens to hedge well.

NOT CACHED, ON PURPOSE -- matching this project's ACTUAL shipped pattern
for the other Gemini feature (llm_summary.generate_summary, called
uncached, fresh, from src/api/main.py's /summary route), not the more
elaborate ProductSummaryRecord DB-cache path that module also defines but
that nothing in the live API actually calls (confirmed by reading
src/api/main.py directly: /summary calls generate_summary(), never
get_or_generate_summary()). The Gemini call is cheap relative to live
collection, and a spec question is asked once per session, not on every
dashboard view the way collection would be -- adding a DB table and a
cache-invalidation rule here would be solving a cost problem this project
already decided, for the same reason, that it does not have.

NEVER RAISES, same never-crash contract as llm_summary.py and every other
external dependency this project has: a missing key, a network failure, or
a malformed response all degrade to {"available": False, "reason": ...}.
"""

from __future__ import annotations

from typing import Optional

from src.intelligence.gemini import MODEL_NAME, api_key, generate_json

_SYSTEM_PROMPT = (
    "You answer a question about a product's technical specifications or "
    "compatibility, using your general knowledge only -- you have no live "
    "review data and no manufacturer datasheet for this specific listing. "
    "Rules, all mandatory: "
    "(1) Never state an exact numeric spec (battery capacity, weight, port "
    "count, dimensions) with confidence unless it is extremely well-known "
    "and stable across the product line -- hedge with 'typically' or "
    "'this model generally has' otherwise. "
    "(2) For a compatibility question, never answer with a bare yes or no -- "
    "explain the SPECIFIC mechanism (connection type, protocol, OS "
    "requirement) so the user can verify it themselves rather than trusting "
    "your conclusion alone. "
    "(3) Always end with one sentence telling the user to confirm against "
    "the manufacturer's page or the product box before relying on this. "
    "(4) Never comment on whether the product is good value or worth "
    "buying -- that is not this question. "
    "Respond with a JSON object and nothing else, with exactly these keys: "
    "\"answer\" (2-4 sentences, following the rules above), \"confidence\" "
    "(one of \"high\", \"medium\", \"low\" -- your own honest confidence in "
    "the answer, not a placeholder)."
)

_VALID_CONFIDENCE = ("high", "medium", "low")


def _build_prompt(product_title: str, brand: Optional[str], question: str) -> str:
    lines = [f"Product: {product_title}"]
    if brand:
        lines.append(f"Brand: {brand}")
    lines.append(f"Question: {question}")
    return "\n".join(lines)


def generate_spec_answer(product_title: str, brand: Optional[str], question: str) -> dict:
    """
    Calls Gemini once. Returns {"available", "reason", "answer",
    "confidence", "model"} -- one shape for every outcome, so a caller never
    has to tell "nothing went wrong, there's just no answer" apart from a
    real failure. Same contract as llm_summary.generate_summary.
    """
    if not api_key():
        return {"available": False,
                "reason": "GEMINI_API_KEY is not configured.",
                "answer": None, "confidence": None, "model": None}

    prompt = _build_prompt(product_title, brand, question)
    try:
        parsed = generate_json(_SYSTEM_PROMPT, prompt)
        answer = parsed.get("answer")
        confidence = parsed.get("confidence")
        if confidence not in _VALID_CONFIDENCE:
            # An unparseable or missing confidence is treated as the LEAST
            # trustworthy value, never the most -- the same "absence is not
            # evidence of the favourable case" rule this project applies to
            # every other optional signal (fabrication_prob, irrelevance_prob).
            confidence = "low"
        return {"available": bool(answer),
                "reason": None if answer else "Model returned an empty answer.",
                "answer": answer, "confidence": confidence, "model": MODEL_NAME}
    except Exception as e:  # noqa: BLE001 -- must degrade, never break /ask
        return {"available": False, "reason": f"{type(e).__name__}: {e}",
                "answer": None, "confidence": None, "model": None}
