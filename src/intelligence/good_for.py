"""
"What it's good for": who a product suits, and who should look elsewhere.

Display only -- never feeds the Review Trust or the Product Score.

HOW
    The scores say how far the reviews can be believed and how good the
    product is; neither says what it is FOR. This asks the language model
    (src.intelligence.gemini, any configured provider) to name the use cases
    the evidence supports -- "parties and outdoor use", "long commutes" --
    from two kinds of numbered evidence only:
        [Q#]  the credible reviews (factors.credible_subset: fakes, paid
              promotion and off-topic posts already set aside), short
              excerpts, ones that mention a use first
        [S#]  rows of the real spec sheet (the Amazon.in listing or a
              web-searched spec page, never the AI-generated sheet)

EVERY LINE MUST CITE, AND IS CHECKED
    Same rule as the verdict (src.intelligence.verdict): the model may only
    rephrase evidence. A "good for" line is kept only if it cites at least
    MIN_CITES items that exist, at least one of them a review -- a spec row
    alone is the seller's claim, not anyone's experience. A "not ideal for"
    line needs MIN_CITES reviews. Everything else is dropped, and the kept
    lines carry their evidence so the page can show it.

WITHOUT A LANGUAGE MODEL
    Falls back to rules: the "Best for" tags (product_profile.best_for) as
    "good for", and features reviewers rate poorly (score < WEAK_SCORE over
    WEAK_MIN_MENTIONS or more mentions) as "not ideal for". `method` says
    which ran.

Never raises; `available: False` with a `reason` when there is nothing
to say.
"""

from __future__ import annotations

import re
from typing import Optional

MAX_QUOTES = 40
QUOTE_CHARS = 220
MAX_SPECS = 25
MIN_QUOTES = 5          # below this there is too little to say who it suits
MIN_CITES = 2
MAX_GOOD, MAX_NOT = 4, 3
WEAK_SCORE, WEAK_MIN_MENTIONS = 40, 5

# A review that names a situation is the best evidence of what a product is
# for, so those are offered to the model first.
_USE_WORDS = re.compile(
    r"\b(party|parties|outdoor|trip|travel|travell?ing|commute|office|work|gym|workout|running|"
    r"hostel|room|home|kitchen|bathroom|shower|pool|beach|camping|car|bike|kids?|children|"
    r"parents|gift|gaming|games?|movies?|calls?|meetings?|classes|study|students?|music|"
    r"podcasts?|bass|loud|small|portable|carry|pocket|bag|budget|cheap|price|alarm|sleep|"
    r"night|morning|daily|everyday|beginners?|professional|photography|video|editing|coding)\b",
    re.I)

SYSTEM_PROMPT = """You tell a shopper who a product suits and who should look elsewhere.
Use ONLY the numbered evidence given: review excerpts [Q#] and spec-sheet rows [S#].
Never use outside knowledge about the product.

Return JSON:
{"good_for": [{"use": "...", "why": "...", "cites": ["Q1", "S2"]}],
 "not_ideal_for": [{"use": "...", "why": "...", "cites": ["Q4", "Q7"]}]}

Rules:
- "use" is a short situation or kind of buyer, 2 to 6 words, e.g. "Small rooms and hostels",
  "Parties and outdoor use", "Bass lovers", "Long phone calls". Not a feature name alone.
- "why" is one plain sentence with a concrete detail from the cited evidence.
- good_for: 2 to 4 items. Each cites at least 2 items, at least one of them a review [Q#].
- not_ideal_for: 0 to 3 items, only for real, repeated complaints. Each cites at least 2 reviews [Q#].
- A spec row alone is the seller's claim; back it with a review.
- If the evidence does not support an item, leave it out."""

_CACHE: dict[tuple, dict] = {}


def _clip(text: str, n: int) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def select_quotes(credible) -> list[dict]:
    """Credible reviews with real text; ones naming a use first, then the
    rest, both in collection order (deterministic for the same evidence)."""
    rows = [u for u in credible if (u.text or "").strip() and len(u.text.split()) >= 4]
    rows.sort(key=lambda u: 0 if _USE_WORDS.search(u.text) else 1)
    return [{"id": f"Q{i + 1}", "text": _clip(u.text, QUOTE_CHARS), "source": u.source,
             "sentiment": getattr(u, "sentiment_label", None), "url": u.source_url}
            for i, u in enumerate(rows[:MAX_QUOTES])]


def select_specs(specs: Optional[dict]) -> list[dict]:
    if not specs or not specs.get("available") or specs.get("source") == "ai_generated_unverified":
        return []
    out = []
    for g in specs.get("groups") or []:
        for it in g.get("items") or []:
            if it.get("value") and len(out) < MAX_SPECS:
                out.append({"id": f"S{len(out) + 1}",
                            "text": _clip(f"{it.get('label') or g.get('name') or 'Spec'}: {it['value']}", 140)})
    return out


def build_prompt(title: str, quotes: list[dict], specs: list[dict]) -> str:
    lines = [f"Product: {title}", "", "Review excerpts:"]
    lines += [f"[{q['id']}] ({q['sentiment'] or 'unrated'}) {q['text']}" for q in quotes]
    if specs:
        lines += ["", "Spec sheet:"] + [f"[{s['id']}] {s['text']}" for s in specs]
    return "\n".join(lines)


def validate(raw: dict, quotes: list[dict], specs: list[dict]) -> dict:
    """Keep only lines whose citations exist and meet MIN_CITES."""
    by_id = {q["id"]: {"kind": "review", **q} for q in quotes}
    by_id.update({s["id"]: {"kind": "spec", **s} for s in specs})

    def clean(items, need_reviews: int, cap: int) -> list[dict]:
        kept, seen = [], set()
        for it in items if isinstance(items, list) else []:
            if not isinstance(it, dict):
                continue
            use, why = _clip(str(it.get("use") or ""), 60), _clip(str(it.get("why") or ""), 240)
            cites = [c for c in dict.fromkeys(str(c).strip().upper() for c in it.get("cites") or [])
                     if c in by_id]
            n_reviews = sum(1 for c in cites if by_id[c]["kind"] == "review")
            if not use or not why or use.lower() in seen:
                continue
            if len(cites) < MIN_CITES or n_reviews < need_reviews:
                continue
            seen.add(use.lower())
            kept.append({"use": use, "why": why,
                         "evidence": [{k: by_id[c].get(k) for k in ("kind", "text", "source", "sentiment", "url")}
                                      for c in cites]})
            if len(kept) >= cap:
                break
        return kept

    return {"good_for": clean(raw.get("good_for"), 1, MAX_GOOD),
            "not_ideal_for": clean(raw.get("not_ideal_for"), MIN_CITES, MAX_NOT)}


def rules_fallback(title: str, aspects: list[dict]) -> dict:
    from src.api.product_profile import best_for

    good = [{"use": t["tag"], "why": t["reason"], "evidence": []} for t in best_for(title, aspects)]
    weak = sorted((a for a in aspects or [] if a.get("score") is not None
                   and a["score"] < WEAK_SCORE and (a.get("n_units") or 0) >= WEAK_MIN_MENTIONS),
                  key=lambda a: a["score"])
    not_ideal = [{"use": f"If {(a.get('label') or a['aspect']).lower()} matters most",
                  "why": f"{a['score']}% of {a['n_units']} mentions of {(a.get('label') or a['aspect']).lower()} "
                         f"were positive.", "evidence": []} for a in weak[:MAX_NOT]]
    return {"good_for": good, "not_ideal_for": not_ideal}


def good_for(product_id: str, title: str, units, result: dict, aspects: list[dict],
             specs_fn=None, generate=None) -> dict:
    """The section's payload. `specs_fn()` returns the real spec sheet (it may
    fetch); `generate` replaces the language model in tests."""
    from src.trust import factors as F

    base = {"available": False, "good_for": [], "not_ideal_for": [], "method": None, "model": None}
    if result.get("refused") or result.get("trust_score") is None:
        return {**base, "reason": "Not enough credible reviews to say who this suits."}

    credible = F.credible_subset(units)
    quotes = select_quotes(credible)
    if len(quotes) < MIN_QUOTES:
        return {**base, "reason": "Too few credible reviews to say who this suits."}

    key = (product_id, title, len(units), len(credible))
    if key in _CACHE and generate is None:
        return _CACHE[key]

    try:
        specs = select_specs(specs_fn() if specs_fn else None)
    except Exception:  # noqa: BLE001 -- the spec sheet is optional evidence
        specs = []

    out, method, model, reason = None, "ai", None, None
    from src.intelligence import gemini

    if generate is not None or gemini.any_api_key():
        try:
            raw = (generate or gemini.generate_json)(SYSTEM_PROMPT, build_prompt(title, quotes, specs)) or {}
            model = gemini.consume_model_used() if generate is None else "test"
            out = validate(raw, quotes, specs)
            if not out["good_for"]:
                out, reason = None, "The language model's suggestions could not be backed by the reviews."
        except Exception as e:  # noqa: BLE001 -- fall back to rules, never break the page
            out, reason = None, f"{type(e).__name__}: {e}"

    if out is None:
        out, method, model = rules_fallback(title, aspects), "rules", None
    if not out["good_for"] and not out["not_ideal_for"]:
        return {**base, "reason": reason or "The reviews don't point to any particular use."}

    payload = {**base, **out, "available": True, "method": method, "model": model,
               "n_reviews": len(quotes), "n_specs": len(specs)}
    if method == "ai":
        _CACHE[key] = payload
    return payload
