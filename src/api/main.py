"""
JSON API for the dashboard (FR35, FR36).

THIS MODULE CONTAINS NO SCORING LOGIC, AND THAT IS THE POINT.
    It calls exactly the path demo.py calls -- rebuild OpinionUnits from the
    database, apply credibility, fabrication and sponsorship as separate steps,
    then compute_trust_score -- and serialises the result. A second
    implementation of scoring in the web layer is precisely what produced the
    demo/report divergence that had to be fixed on 8 August: the demo read from
    a table missing `like_count`, so it reported 50.7 where the analysis said
    49.3 for the same product. One scoring path, or the numbers drift.

    The regression test for this decision is that /api/product/{id} and
    `python demo.py --product {id}` must return the same trust_score.

WHAT THE API DELIBERATELY EXPOSES
    A refusal is a first-class outcome, not an error. `refused: true` with a
    reason returns HTTP 200, because "there is not enough credible evidence to
    score this" IS the system working. Returning 404 or 422 would let a frontend
    treat the project's most defensible behaviour as a failure.

    Every factor carries its weight, its value and its contribution w*f, so the
    UI can show a breakdown that sums to the score (FR28) rather than a bare
    number. `factors_unavailable` is returned alongside, because which factors
    were dropped is part of the answer.

NFR11 -- the copy must never imply a verdict on product quality. The API returns
    the caveats with the factors rather than leaving the frontend to invent
    wording, so the wording lives in one place and cannot drift per-view.
"""

from __future__ import annotations

from typing import Optional

from src.trust.constants import TAU_FAB

# Static explanations, returned with every assessment so the UI cannot invent
# its own. Kept in sync with the block demo.py prints.
FACTOR_INFO = {
    "f1": {
        "name": "Authenticity",
        "status": "closed",
        "caveat": "CLOSED (E2/E9b/E14). Three separate detectors were built and "
                  "measured; none detects fabrication in electronics reviews. "
                  "The Ott-trained model scores 0.905 on hotel reviews and "
                  "0.550 on ours -- an interval containing chance.",
    },
    "f2": {
        "name": "Reviewer Credibility",
        "status": "live",
        "caveat": "Live, but structurally near-flat: it varies about 1.8 score "
                  "points across the whole corpus because every signal in its "
                  "rubric is near-constant on this data (E8).",
    },
    "f3": {
        "name": "Sponsorship Independence",
        "status": "live",
        "caveat": "Ground truth, not a classifier: YouTube's own creator-declared "
                  "paid-promotion flag. It UNDER-counts, because the flag is "
                  "self-declared -- a high value means 'no DECLARED sponsorship', "
                  "never 'no sponsorship'.",
    },
    "f4": {
        "name": "Cross-Platform Agreement",
        "status": "live",
        "caveat": "Needs at least two sources with enough directional opinion. "
                  "Neutral sentiment abstains rather than counting as "
                  "disagreement, because neutral rate is a platform property.",
    },
    "f5": {
        "name": "Temporal Consistency",
        "status": "live",
        "caveat": "A low value means arrival is CONCENTRATED, not that a campaign "
                  "is proven. Real review arrival is genuinely bursty; the zero "
                  "point is validated against a Poisson null, 'what is normal' "
                  "is not.",
    },
    "f6": {
        "name": "Evidence Sufficiency",
        "status": "live",
        "caveat": "Saturates for about 56% of products, and its ceiling is our "
                  "own collection cap rather than a property of the product.",
    },
}


# ASPECT_PATTERNS' own keys aren't reader-facing; a couple read badly title-
# cased verbatim ("comfort" is fine, "connectivity" is fine, but the raw key
# is what absa.py's regex dict is keyed on, so this is a display layer on
# top of it, not a second taxonomy).
ASPECT_LABELS = {
    "battery": "Battery", "sound": "Sound", "display": "Display",
    "build": "Build Quality", "price": "Price", "connectivity": "Connectivity",
    "comfort": "Comfort", "performance": "Performance",
}

# absa.py's own measured ceiling (see that module's docstring): the baseline
# clause-level model scores 0.506 accuracy on mixed-polarity SemEval
# sentences -- barely above the 3-class chance rate of 0.33. Attached to
# every aspect the UI shows, not left as a fact only this file's authors know.
ASPECT_CAVEAT = (
    "Clause-level baseline, not a trained aspect model: 0.506 accuracy on "
    "mixed-polarity sentences (SemEval, in-domain). This describes what the "
    "EVIDENCE says about an aspect, not a verdict on the product's quality "
    "in that aspect."
)


def _aspect_breakdown(units, F):
    """
    Per-aspect sentiment for the dashboard's Feature Sentiment Breakdown.

    Two modes, tried in order of how much the aspect earns:
      cross_platform -- F.per_aspect_divergence's two-source comparison,
                         when 2+ sources each clear N_SRC units for this
                         aspect. absa.py's own measured ceiling is 33 of 330
                         products for ANY aspect at this bar.
      aggregate       -- F.aspect_overall_distribution's single pooled
                          distribution, when the cross-platform bar isn't
                          cleared but enough total mentions exist regardless
                          of source. Available for more products, at the
                          cost of not being able to say two platforms agree.
    An aspect absent from neither means this product doesn't have enough
    credible mentions of it to say anything -- omitted, not zero-filled,
    because zero would read as "no one likes the battery" rather than
    "no one said enough about it".
    """
    from src.intelligence.absa import ASPECT_PATTERNS

    credible = F.credible_subset(units)
    rich = F.per_aspect_divergence(credible, ASPECT_PATTERNS.keys())

    out = []
    for aspect in sorted(ASPECT_PATTERNS):
        label = ASPECT_LABELS.get(aspect, aspect.title())
        hit = rich.get(aspect)
        if hit:
            out.append({
                "aspect": aspect, "label": label, "mode": "cross_platform",
                "distributions": {
                    src: {"positive": d[0], "neutral": d[1], "negative": d[2]}
                    for src, d in hit["distributions"].items()
                },
                "agreement": hit["agreement"],
            })
            continue
        agg = F.aspect_overall_distribution(credible, aspect)
        if agg:
            dist, n = agg
            out.append({
                "aspect": aspect, "label": label, "mode": "aggregate",
                "distribution": {"positive": dist[0], "neutral": dist[1],
                                  "negative": dist[2]},
                "n_units": n,
            })
    return out


def build_app():
    """
    Construct the FastAPI app.

    A factory rather than a module-level `app`, so importing this module in a
    test does not require fastapi to be installed or a database to be running.
    """
    from fastapi import FastAPI, HTTPException, Query
    from fastapi.middleware.cors import CORSMiddleware

    app = FastAPI(title="Truthified AI", version="1.0")
    # The React dev server runs on a different port. Wide-open CORS is
    # acceptable for a local single-user demo and nothing else; it is not a
    # deployment posture.
    app.add_middleware(
        CORSMiddleware, allow_origins=["*"], allow_methods=["*"],
        allow_headers=["*"])

    @app.get("/api/health")
    def health():
        return {"ok": True}

    @app.get("/api/products")
    def list_products(limit: int = Query(50, ge=1, le=500)):
        """Products with the most evidence first -- the demo's landing list."""
        from src.db.models import SessionLocal
        import demo as D

        session = SessionLocal()
        try:
            counts = D._product_counts(session)[:limit]
            titles = {p["product_id"]: p.get("canonical_title", "")
                      for p in D._load_catalogue()}
            return {"products": [
                {"product_id": pid, "n_units": n, "title": titles.get(pid, "")}
                for pid, n in counts]}
        finally:
            session.close()

    @app.get("/api/search")
    def search(q: str = Query(..., min_length=1)):
        """
        Resolve a typed name. AMBIGUITY IS NOT RESOLVED BY GUESSING.

        Mirrors demo.py's rule: showing a confident assessment of the wrong
        product is worse than showing none, so an unresolved query returns
        candidates and `resolved: false`.
        """
        from src.resolve import resolve_query
        import demo as D

        catalogue = D._load_catalogue()
        if not catalogue:
            raise HTTPException(503, "Product catalogue unavailable")
        result = resolve_query(q, catalogue)
        titles = {p["product_id"]: p.get("canonical_title", "") for p in catalogue}
        if result.resolved:
            return {"resolved": True, "product_id": result.product_id,
                    "title": titles.get(result.product_id, ""),
                    "method": result.method, "score": result.score,
                    "candidates": []}
        candidates = [{"product_id": c.product_id, "title": c.title,
                       "score": c.score, "method": c.method}
                      for c in (result.candidates or [])]

        # WHEN THE RESOLVER HAS NOTHING, FALL BACK TO A PLAIN TITLE SEARCH --
        # clearly labelled, and never presented as a resolution.
        #
        # "iphone" returns zero candidates because the 14 iPhone-ish products in
        # the catalogue are all ACCESSORIES (cases, cables), and matcher.py
        # refuses those on purpose: a query for a device must not resolve to a
        # case for that device. That is right, but "Nothing in the catalogue is
        # close to that name" is then FALSE and unhelpful -- 14 titles contain
        # the word. The fallback says what is actually there and lets the user
        # decide, which is the same principle as showing candidates rather than
        # guessing.
        if not candidates:
            needle = q.lower().strip()
            matches = [p for p in catalogue
                       if needle in (p.get("canonical_title") or "").lower()]
            candidates = [{"product_id": p["product_id"],
                           "title": p.get("canonical_title", ""),
                           "score": None, "method": "title contains"}
                          for p in matches[:12]]
        return {"resolved": False, "product_id": None, "title": None,
                "candidates": candidates}

    def _assess(product_id: str):
        """The one scoring path. Identical to demo.assess's, by construction."""
        from src.db.models import SessionLocal
        from src.intelligence import absa, credibility, fake_detect, sponsorship
        from src.intelligence import sentiment as sentiment_mod
        from src.trust.score import compute_trust_score
        import demo as D

        session = SessionLocal()
        try:
            units = D._to_opinion_units(session, product_id)
        finally:
            session.close()
        if not units:
            raise HTTPException(404, f"No evidence for product {product_id}")
        # A unit fresh from reddit_live.py's live collection has never been
        # through run_sentiment_batch.py, so it reaches here with no
        # sentiment_label. Existing labels are never overwritten (see
        # apply_sentiment's docstring), so this only ever does inference for
        # the handful of units that actually need it -- without it, demo.py
        # (whose shared _report() already calls this) and this endpoint would
        # score every product with fresh Reddit units differently, which is
        # exactly the divergence this module's docstring says must not happen.
        sentiment_mod.apply_sentiment(units)
        credibility.apply_credibility(units)
        fake_detect.apply_fabrication(units)
        sponsorship.apply_sponsorship(units)
        # Populates aspect_polarities, which per-aspect f4 (FR22) reads.
        absa.apply_absa(units)
        return units, compute_trust_score(units)

    @app.get("/api/product/{product_id}")
    def product(product_id: str):
        """FR35: score, CI, band, six contributions, sources, refusal path."""
        units, result = _assess(product_id)
        return _product_payload(product_id, units, result)

    @app.get("/api/product/{product_id}/assess-stream")
    def assess_stream(product_id: str):
        """
        Same result as GET /api/product/{id}, plus REAL progress events on
        the way there -- see _assess_events' docstring for what "real" means
        here and why the old rejection of this in the UI's own header
        comment no longer applies.
        """
        from fastapi.responses import StreamingResponse

        return StreamingResponse(_assess_events(product_id),
                                  media_type="text/event-stream")

    @app.get("/api/product/{product_id}/units")
    def product_units(product_id: str,
                      factor: Optional[str] = None,
                      limit: int = Query(50, ge=1, le=300)):
        """
        FR36: the evidence behind a number, so every value is clickable through.

        `factor` selects the units that FACTOR actually consumed, which is not
        always the whole set -- f1 reads every unit while the others read the
        credible subset, and f3 reads only YouTube units carrying a video
        declaration. Returning the full set regardless would make the
        drill-through a lie of omission.
        """
        from src.trust import factors as F

        units, _ = _assess(product_id)
        credible = set(map(id, F.credible_subset(units)))

        chosen = units
        if factor in ("f2", "f4", "f5", "f6"):
            chosen = [u for u in units if id(u) in credible]
        elif factor == "f3":
            chosen = [u for u in units
                      if getattr(u, "video_sponsored", None) is not None]

        out = []
        for u in chosen[:limit]:
            out.append({
                "text": u.text,
                "source": u.source,
                "timestamp": u.timestamp.isoformat() if u.timestamp else None,
                "rating": u.rating,
                "verified_purchase": u.verified_purchase,
                "helpful_vote": u.helpful_vote,
                "like_count": getattr(u, "like_count", None),
                "sentiment_label": u.sentiment_label,
                "source_url": u.source_url,
                "video_sponsored": getattr(u, "video_sponsored", None),
                "in_credible_subset": id(u) in credible,
            })
        return {"product_id": product_id, "factor": factor,
                "n_returned": len(out), "n_matching": len(chosen),
                "tau_fab": TAU_FAB, "units": out}

    @app.get("/api/product/{product_id}/ask")
    def ask(product_id: str, q: str = Query(..., min_length=2)):
        """
        FR29-FR32: an answer grounded only in units that passed the filter.

        The hard pre-filter lives in `src.rag.retrieve.is_retrievable` and runs
        BEFORE similarity, so an excluded unit is never a candidate. Enforced by
        tests/test_rag_filter.py, which the SRS's definition of done names.

        Abstention is a valid response and returns 200 with `abstained: true`.
        """
        from src.rag import answer as rag_answer

        units, result = _assess(product_id)
        return rag_answer(units, q, result)

    return app


def _product_payload(product_id: str, units, result: dict) -> dict:
    """
    Shapes one /api/product/{id} response. Pulled out of the route handler
    so the streaming endpoint's final event is built by the exact same code,
    not a second hand-written copy of this dict that could drift from it.
    """
    from collections import Counter

    from src.trust import factors as F
    from src.trust.weights import DEFAULT_WEIGHTS, renormalise
    import demo as D

    meta = {p["product_id"]: p for p in D._load_catalogue()}
    m = meta.get(product_id, {})
    titles = {k: v.get("canonical_title", "") for k, v in meta.items()}

    available = [k for k, v in (result.get("factors") or {}).items()
                 if v is not None]
    weights = renormalise(DEFAULT_WEIGHTS, available) if available else {}
    breakdown = []
    for key, info in FACTOR_INFO.items():
        value = (result.get("factors") or {}).get(key)
        breakdown.append({
            "key": key, "name": info["name"], "status": info["status"],
            "caveat": info["caveat"], "value": value,
            "weight": weights.get(key),
            "contribution": (weights[key] * value * 100.0
                             if value is not None and key in weights else None),
            "available": value is not None,
        })

    sentiment = Counter(u.sentiment_label for u in units if u.sentiment_label)
    total = sum(sentiment.values()) or 1
    aspects = _aspect_breakdown(units, F)
    return {
            "product_id": product_id,
            "title": titles.get(product_id, ""),
            "brand": m.get("brand"),
            "category": m.get("category"),
            # The PLATFORM's star rating, carried through so the UI can show it
            # -- explicitly labelled as not ours. E6 measured it at rho -0.208
            # against human trustworthiness judgement, i.e. it does not track
            # the thing this system measures, so presenting it as a second
            # opinion of ours would be wrong.
            "platform_rating": m.get("avg_rating"),
            "platform_rating_count": m.get("rating_number"),
            "trust_score": result["trust_score"],
            "confidence_interval": result["confidence_interval"],
            "ci_width": result.get("ci_width"),
            "display_number": result.get("display_number", True),
            "band": result.get("band"),
            "band_blurb": result.get("band_blurb"),
            "refused": result["refused"],
            "refusal_reason": result.get("refusal_reason"),
            "n_total": result.get("n_total", len(units)),
            "n_credible": result.get("n_credible"),
            "n_eff": result.get("n_eff"),
            "per_source": result.get("n_credible_per_source", {}),
            "single_source": len(result.get("n_credible_per_source", {})) < 2,
            "factors": breakdown,
            "factors_unavailable": result.get("factors_unavailable", []),
            "sentiment": {k: sentiment.get(k, 0) / total
                          for k in ("positive", "neutral", "negative")},
            "aspects": aspects,
            "aspects_caveat": ASPECT_CAVEAT,
        }


def _sse(payload: dict) -> str:
    import json

    return f"data: {json.dumps(payload)}\n\n"


def _assess_events(product_id: str):
    """
    Generator behind GET /api/product/{id}/assess-stream. Same steps
    _assess() runs, broken apart so each one can report when it starts and
    finishes -- real per-stage status, not the animated-but-invented
    percentages App.jsx's header comment records rejecting from the original
    Stitch mockup.

    WHY THIS IS HONEST WHERE THE REJECTED VERSION WAS NOT
        The mockup's bars ("YouTube Transcripts 85%") had no measurement
        behind them -- scoring took ~2s and nothing was 85% of anything.
        Every event here corresponds to a real state transition: "reddit:
        collecting" is only sent when src/collect/reddit_live.py's progress
        file shows this product has never been searched, so a live OpenCLI
        collection (15-90s) is genuinely about to run; "reddit: cached"
        means it is not, and the rest of the pipeline (sentiment through
        scoring, seconds not minutes) reports start/done around the same
        apply_* calls _assess() runs unconditionally. No percentage is
        invented where a real one is not available -- stages report
        start/done, not a fabricated 0-100.

    WHY THE FINAL EVENT REUSES _product_payload
        So a client that only reads the LAST event gets byte-identical JSON
        to a plain GET /api/product/{id} -- one response shape, whichever
        way it arrived.
    """
    from collections import Counter

    from src.db.models import SessionLocal
    from src.intelligence import absa, credibility, fake_detect, sponsorship
    from src.intelligence import sentiment as sentiment_mod
    from src.trust.score import compute_trust_score
    import demo as D

    session = SessionLocal()
    try:
        yield _sse({"stage": "evidence", "status": "running"})
        # live_reddit=False here on purpose: this stage reports what is
        # ALREADY in the database, before deciding what to do about Reddit.
        existing = D._to_opinion_units(session, product_id, live_reddit=False)
        if not existing:
            yield _sse({"stage": "error",
                        "detail": f"No evidence for product {product_id}"})
            return
        yield _sse({"stage": "evidence", "status": "done",
                    "counts": dict(Counter(u.source for u in existing))})

        from src.collect.reddit_opencli import load_progress

        if product_id in load_progress():
            yield _sse({"stage": "reddit", "status": "cached"})
        else:
            yield _sse({"stage": "reddit", "status": "collecting"})
            from src.collect.reddit_live import ensure_reddit_collected

            meta = {p["product_id"]: p for p in D._load_catalogue()}
            m = meta.get(product_id, {})
            n_new = ensure_reddit_collected(
                session, product_id, m.get("canonical_title", ""), m.get("brand"))
            yield (_sse({"stage": "reddit", "status": "done", "n": n_new}) if n_new
                   else _sse({"stage": "reddit", "status": "unavailable"}))

        # Re-read: picks up anything Reddit just added. live_reddit=False --
        # this request already resolved Reddit itself, immediately above.
        units = D._to_opinion_units(session, product_id, live_reddit=False)
    finally:
        session.close()

    yield _sse({"stage": "sentiment", "status": "running"})
    sentiment_mod.apply_sentiment(units)
    yield _sse({"stage": "sentiment", "status": "done"})

    yield _sse({"stage": "analysis", "status": "running"})
    credibility.apply_credibility(units)
    fake_detect.apply_fabrication(units)
    sponsorship.apply_sponsorship(units)
    absa.apply_absa(units)
    yield _sse({"stage": "analysis", "status": "done"})

    yield _sse({"stage": "scoring", "status": "running"})
    result = compute_trust_score(units)
    yield _sse({"stage": "scoring", "status": "done"})

    yield _sse({"stage": "complete",
                "result": _product_payload(product_id, units, result)})


app = None
try:  # pragma: no cover - import-time convenience for `uvicorn src.api.main:app`
    app = build_app()
except ImportError:
    # fastapi absent: the module still imports so tests can read FACTOR_INFO.
    pass
