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

from src.intelligence.gemini import MODEL_NAME, any_api_key, consume_model_used, generate_json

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
    if not any_api_key():
        return {"available": False,
                "reason": "No AI provider key is configured (GEMINI_API_KEY, GROQ_API_KEY, ANTHROPIC_API_KEY or OPENAI_API_KEY).",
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
                "answer": answer, "confidence": confidence, "model": consume_model_used()}
    except Exception as e:  # noqa: BLE001 -- must degrade, never break /ask
        return {"available": False, "reason": f"{type(e).__name__}: {e}",
                "answer": None, "confidence": None, "model": None}


# --------------------------------------------------------------- full spec sheet
#
# ADDED 2026-09-14, for the Details tab (src.api.services._product_specs),
# NOT for /ask -- that route stays evidence-only by design (see
# src/rag/retrieve.py's own docstring). Details is a separate, always-
# attempted view: live from the matched Amazon.in listing's own spec table
# when one exists (src.collect.amazon_in_opencli.fetch_product_details),
# this function otherwise -- same "labelled, never confused with the
# evidence-grounded answer" discipline as generate_spec_answer above, just
# producing a whole grouped sheet instead of one Q&A answer.

_FULL_SPEC_SYSTEM_PROMPT = (
    "You produce a general spec sheet for a product, using your general "
    "knowledge only -- you have no live review data and no manufacturer "
    "datasheet for this specific listing. "
    "Rules, all mandatory: "
    "(1) Group specs under short category names appropriate to the product "
    "(e.g. Display, Battery, Connectivity, Build) -- only categories that "
    "actually apply to this kind of product. "
    "(2) Never state an exact numeric spec (battery capacity, weight, port "
    "count, dimensions) with confidence unless it is extremely well-known "
    "and stable across the product line -- hedge with 'typically' or "
    "'this model generally has' otherwise. "
    "(3) Never comment on whether the product is good value or worth "
    "buying -- that is not this task. "
    "(4) If you do not have enough general knowledge of this specific "
    "product to say anything useful, return an empty groups list rather "
    "than inventing categories with vague filler. "
    "Respond with a JSON object and nothing else, with exactly these keys: "
    '"groups" (a list of {"name": "...", "items": [{"label": "...", '
    '"value": "..."}]}), "confidence" (one of "high", "medium", "low" -- '
    "your own honest confidence in the sheet as a whole)."
)


def _build_full_spec_prompt(product_title: str, brand: Optional[str]) -> str:
    lines = [f"Product: {product_title}"]
    if brand:
        lines.append(f"Brand: {brand}")
    return "\n".join(lines)


def _clean_spec_groups(raw) -> list[dict]:
    if not isinstance(raw, list):
        return []
    out = []
    for g in raw:
        if not isinstance(g, dict):
            continue
        name = g.get("name")
        items = g.get("items")
        if not (isinstance(name, str) and name.strip() and isinstance(items, list)):
            continue
        clean_items = [
            {"label": it["label"].strip(), "value": it["value"].strip()}
            for it in items
            if isinstance(it, dict) and isinstance(it.get("label"), str)
            and isinstance(it.get("value"), str)
            and it["label"].strip() and it["value"].strip()
        ]
        if clean_items:
            out.append({"name": name.strip(), "items": clean_items})
    return out


def generate_full_specs(product_title: str, brand: Optional[str]) -> dict:
    """
    Calls Gemini once for a whole grouped spec sheet. Returns {"available",
    "reason", "groups", "confidence", "model"} -- same one-shape-for-every-
    outcome contract as generate_spec_answer, and NEVER raises (a missing
    key, a network failure, or a malformed reply all degrade to
    {"available": False, ...}).
    """
    if not any_api_key():
        return {"available": False,
                "reason": "No AI provider key is configured (GEMINI_API_KEY, GROQ_API_KEY, ANTHROPIC_API_KEY or OPENAI_API_KEY).",
                "groups": [], "confidence": None, "model": None}

    prompt = _build_full_spec_prompt(product_title, brand)
    try:
        parsed = generate_json(_FULL_SPEC_SYSTEM_PROMPT, prompt)
        groups = _clean_spec_groups(parsed.get("groups"))
        confidence = parsed.get("confidence")
        if confidence not in _VALID_CONFIDENCE:
            confidence = "low"
        return {"available": bool(groups),
                "reason": None if groups else "Model returned no usable specs.",
                "groups": groups, "confidence": confidence, "model": consume_model_used()}
    except Exception as e:  # noqa: BLE001 -- must degrade, never break Details
        return {"available": False, "reason": f"{type(e).__name__}: {e}",
                "groups": [], "confidence": None, "model": None}
