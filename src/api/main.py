"""
JSON API for the dashboard (FR35, FR36).

THIS MODULE CONTAINS NO SCORING LOGIC, AND THAT IS THE POINT.
    It calls exactly the path demo.py calls -- collect Amazon.in, Reddit and
    YouTube live via demo.collect_live_units, apply credibility, fabrication
    and sponsorship as separate steps, then compute_trust_score -- and
    serialises the result. A second implementation of scoring in the web
    layer is precisely what produced the demo/report divergence that had to
    be fixed on 8 August: the demo read from a table missing `like_count`,
    so it reported 50.7 where the analysis said 49.3 for the same product.
    One scoring path, or the numbers drift. There is also exactly one
    COLLECTION path now (demo.collect_live_units) for the same reason: which
    sources a product has must not depend on whether the CLI or the API
    reached it.

    Nothing here persists ACROSS PROCESS RESTARTS -- there is no database and
    no catalogue in this pipeline. `python demo.py "<name>"` and this API
    searching the same name independently collect and score their own
    evidence; they are not expected to return identical numbers the way the
    old DB-backed `--product <id>` comparison guaranteed; they are expected
    to use the same PIPELINE, which is what the shared functions guarantee.

    WITHIN a process, `_assess`'s result for a given (product_id, title) IS
    kept -- see _ASSESS_CACHE below -- so a page view's `/assess-stream`,
    `/summary`, `/units` and `/ask` calls (four separate HTTP requests for
    one screen) collect Reddit/Amazon.in/YouTube live ONCE, not four times.
    That is what OBJECTIVES.md's "< 3 s cached, < 45 s cold" success
    criterion refers to; before this cache existed, every request WAS the
    cold path, including every single chat message.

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

    `verdict` on this endpoint labels the EVIDENCE BASE, not the product:
    "Recommended" means the evidence clears the Strong/Reasonably-
    trustworthy band, nothing about the product itself. `verdict_note`
    restates that band mapping in words. Requested directly, after the
    fact: this used to ship as ONE field (VERDICT_CAVEAT) carrying both the
    band restatement AND this project's own rho = -0.11 null validation
    result in one paragraph -- which read as the validation limit being an
    excuse tacked onto the verdict, rather than what it is: a separate,
    equally-real fact about the SCORE's own track record. They are now two
    fields, `verdict_note` and `validation` (see VALIDATION below), so a UI
    can show them as two distinct things -- still both always shown
    whenever a verdict is, never one without the other.
"""

from __future__ import annotations

import re
from typing import Optional

from src.collect.reddit_terms import BRAND_SUBREDDITS as _REDDIT_BRAND_SUBREDDITS
from src.trust.constants import FACTOR_MEANING, TAU_FAB

# Static explanations, returned with every assessment so the UI cannot invent
# its own. Kept in sync with the block demo.py prints.
FACTOR_INFO = {
    "f1": {
        "name": "Authenticity",
        "status": "live",
        "caveat": "Label-free and behavioural, not a trained classifier: a "
                  "supervised detector trained on a machine-text-generation "
                  "dataset was tried and failed to transfer to genuine "
                  "review text -- a cross-domain test against an "
                  "independent deception-detection benchmark (Ott et al.) "
                  "came back at ROC-AUC 0.52, indistinguishable from chance "
                  "(data/eval/fake_detect_eval.json, e2). This factor instead flags "
                  "cross-account near-duplicate text, extreme rating/sentiment "
                  "mismatches, templated language, new accounts with no "
                  "grounded detail, and coordinated arrival bursts -- patterns "
                  "observable directly in this corpus. Verified Amazon "
                  "purchases and established Reddit accounts (450+ karma) are "
                  "exempted from the false-positive-prone checks, but NEVER "
                  "from cross-account duplicate clustering or arrival bursts "
                  "-- both are independently gameable by real fraud, and a "
                  "blanket exemption would blind the system to exactly the "
                  "campaign type that launders itself through them. It "
                  "UNDER-counts overall: a unit touching none of these checks "
                  "is unflagged, not confirmed genuine.",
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

# Same fact as ASPECT_CAVEAT, minus the accuracy figure and "SemEval" --
# requested directly, after the fact: research vocabulary (rho, bootstrap
# interval, SemEval) doesn't belong on the consumer-facing Overview tab.
# The NFR11 half of the sentence (never a verdict on product quality) is
# the one thing that must survive on Overview; the model's own measured
# ceiling still ships in full via ASPECT_CAVEAT, just on Model Validation.
ASPECT_CAVEAT_SHORT = (
    "What the evidence says about an aspect, not a verdict on the "
    "product's quality in that aspect."
)

# Plain-language provenance. A reader has to be able to tell the creator's own
# spoken review apart from a viewer's comment underneath it -- they are
# weighted very differently (constants.LAMBDA) and they are different KINDS of
# evidence, but both arrive from "youtube" and would otherwise render
# identically in the Evidence tab.
EVIDENCE_KIND = {
    "amazon": "Amazon review",
    "flipkart": "Flipkart review",
    "reddit": "Reddit discussion",
    "youtube": "Viewer comment",
    "youtube_transcript": "Creator review (from the video)",
}

# Primary = someone reporting their own use of the product. Secondary =
# community reaction around it. The split the methodology turns on: comments
# are real evidence, but they are not the same thing as a review.
PRIMARY_SOURCES = ("amazon", "flipkart", "reddit", "youtube_transcript")

# See /api/resolve's own docstring for the measured basis of both of these --
# a 0.55 accept bar and a "before the first :/| , first few words" title
# trim, chosen against real Amazon.in search results, not guessed.
_CANDIDATE_MIN_RELEVANCE = 0.55
_CLEAN_TITLE_RE = re.compile(r"[:|]")
_TIER_WORD_RE = re.compile(r"\b(pro|max|plus|ultra|mini)\b", re.IGNORECASE)

# CONFIRMED LIVE 2026-08-31: "Samsung mobile" against the real, correct
# "Samsung Galaxy A56" scored 0.47, below _CANDIDATE_MIN_RELEVANCE -- real
# listings brand themselves ("Galaxy A56"), they do not restate the generic
# category word the user typed to describe what kind of thing they want.
# "mobile" carries no identity here, the same way matcher.py's own
# _STOPWORDS already treats "wireless"/"portable" as carrying none -- this
# is a NARROWER, LOCAL list (kept out of the shared matcher.py stopword set
# deliberately: a shared, wider blast radius is not worth it for a problem
# specific to this one query-vs-brand-plus-category use case), stripped
# from the QUERY only, before scoring.
_CATEGORY_WORD_RE = re.compile(
    r"\b(mobile|mobiles|phone|phones|smartphone|smartphones|laptop|laptops|"
    r"tv|tvs|television|televisions|tablet|tablets|headphone|headphones|"
    r"earphone|earphones|earbud|earbuds|speaker|speakers|camera|cameras|"
    r"watch|watches)\b",
    re.IGNORECASE,
)


def _clean_candidate_title(title: str, max_words: int = 8) -> str:
    """The part of a listing title that reads like a catalogue entry, not
    the SEO-stuffed spec dump after it -- see /api/resolve's docstring."""
    head = _CLEAN_TITLE_RE.split(title, maxsplit=1)[0]
    return " ".join(head.split()[:max_words])


def _candidate_relevance(query: str, title: str) -> float:
    """
    matcher.similarity(), with TWO deliberate deviations for THIS use case
    (a candidate LIST for a person to pick from, not a single authoritative
    match): a generic category word in the QUERY ("mobile", "laptop") is
    stripped before scoring, and if the query names no TIER, a listing's
    tier word is stripped too rather than left to trip similarity()'s own
    vetoes.

    CONFIRMED LIVE 2026-08-31: "boat rockerz" against the real, correct
    "Boat Rockerz 255 Pro+" scored 0.4 -- a straight TIER_CONFLICT_CEILING
    hit, frozenset() != frozenset({'pro'}) -- despite perfect trigram/token
    overlap. That veto is exactly right when resolving a SPECIFIC typed
    name to ONE catalogue entry (matcher.py's original purpose): a user who
    typed "iPhone 17" should not silently resolve to "iPhone 17 Pro Max".
    It is wrong here, where the whole point of a vague query is to SHOW the
    tiered variants as candidates so the user can pick one -- penalising a
    listing for having a tier the query didn't ask for defeats that. A
    query that DOES name a tier still gets the full, unmodified veto: "iphone
    17 pro" vs "iPhone 17 Pro Max" correctly scores low (0.4, confirmed live)
    since the user WAS specific and Max is a different, real distinction.
    """
    from src.resolve.matcher import similarity, tier_markers

    query = _CATEGORY_WORD_RE.sub("", query).strip() or query
    if not tier_markers(query):
        title = _TIER_WORD_RE.sub("", title)
    return similarity(query, _clean_candidate_title(title))


# A brand name ALONE is not a specific product -- "Samsung" could mean a
# phone, a TV, a fridge or a charger, and picking 3 of those to show as
# "candidates" would be close to arbitrary (the same complaint that made
# the "iphone" cart-widget bug look like a real answer). This is the ONE
# case /api/resolve intercepts before ever calling search_amazon_in --
# every other under-specified query ("samsung mobile", bare "laptop") still
# flows through the normal candidate search below, because that search
# already surfaces multiple real, distinct models for a person to pick
# from (see _candidate_relevance's own docstring on why a query naming no
# tier deliberately keeps every tier as a candidate).
#
# Reuses reddit_terms.BRAND_SUBREDDITS -- a real, already-vetted 91-brand
# list this project already relies on elsewhere -- rather than building a
# second one, per "don't create a duplicate matching system if one exists".
# "boAt" and "Noise" are added on top: real, prominent Indian brands this
# project's own demo targets (see this repo's memory on why) that the
# Reddit-subreddit-routing list, being more US/global-audience-skewed,
# does not carry.
_KNOWN_BRANDS = {b.lower() for b in _REDDIT_BRAND_SUBREDDITS} | {"boat", "noise"}

# A small, generic top-level set for the clarification chips -- not the
# full 56-entry reddit_terms.CATEGORY_SUBREDDITS list, which is far too
# granular ("action camera", "vr headset", "psu") for a one-tap chip menu.
# `term` is what gets appended to the brand to re-search, e.g. "samsung"
# clicking "Mobile Phones" re-runs resolve on "samsung mobile".
_CLARIFY_CATEGORY_CHIPS = [
    {"label": "Mobile Phones", "term": "mobile"},
    {"label": "Laptops", "term": "laptop"},
    {"label": "TVs", "term": "tv"},
    {"label": "Tablets", "term": "tablet"},
    {"label": "Audio", "term": "headphones"},
    {"label": "Cameras", "term": "camera"},
    {"label": "Watches", "term": "watch"},
]


def _irrelevance_breakdown(result: dict) -> list[dict]:
    """Per-reason comment-filter ledger, largest first."""
    from src.intelligence.relevance import REASON_LABELS

    counts = result.get("excluded_irrelevant_by_reason") or {}
    return [
        {"reason": r, "label": REASON_LABELS.get(r, r), "n": n}
        for r, n in sorted(counts.items(), key=lambda kv: -kv[1])
    ]


# f4's own JS-distance decay is calibrated so f4 = 0.66/0.46/0.24 at mild/
# moderate/strong disagreement (constants.D0's own comment) -- reused here
# as the bucket edges rather than inventing separate cutoffs, so "Strong
# agreement" on this panel means the same distance the factor itself was
# tuned against.
def _agreement_label(f4: Optional[float]) -> str:
    if f4 is None:
        return "Not available"
    if f4 >= 0.66:
        return "Strong"
    if f4 >= 0.46:
        return "Moderate"
    return "Weak"


def _evidence_quality_summary(units, result: dict, F, aspects: list[dict]) -> dict:
    """
    The one-panel answer to "how much of this evidence actually counts, and
    at what". Every number here is read from work already done elsewhere in
    the pipeline (credible_subset, informativeness.apply_informativeness,
    f4) -- `aspects` is _product_payload's own already-computed
    _aspect_breakdown result, passed in rather than recomputed, so this
    function costs nothing extra on top of what the payload already builds.

    DELIBERATELY DESCRIPTIVE, NOT PRESCRIPTIVE: none of these numbers feed
    the Trust Score. n_useful_evidence in particular is NOT f6 -- f6 stays
    on f6_evidence_sufficiency (baseline) until E5 validates the
    informativeness-weighted variant (factors.f6_evidence_sufficiency_
    weighted, src/eval/e18_informativeness_ablation.py). This panel explains
    the evidence; it does not yet change how it's scored.
    """
    from collections import Counter

    from src.intelligence.absa import ASPECT_PATTERNS

    credible = F.credible_subset(units)
    tiers = Counter(u.informativeness for u in credible
                    if getattr(u, "informativeness", None) is not None)
    n_useful = tiers.get("moderate", 0) + tiers.get("high", 0)
    n_low_info = tiers.get("low", 0)
    n_unscored = len(credible) - n_useful - n_low_info

    covered_aspects = {a["aspect"] for a in aspects}

    return {
        "n_relevant": len(credible),
        "n_useful_evidence": n_useful,
        "n_low_information": n_low_info,
        "n_informativeness_unscored": n_unscored,
        "aspect_coverage": len(covered_aspects),
        "aspect_coverage_total": len(ASPECT_PATTERNS),
        "n_platforms": result.get("n_platforms"),
        "cross_source_agreement": _agreement_label(
            (result.get("factors") or {}).get("f4")),
    }

# Bands that read as "worth trusting the evidence base" vs. not. Explicitly
# NOT a verdict on the product (NFR11 above still means what it says about
# product quality). THREE tiers: only "Strong" (80-100) reads as an
# unqualified Recommended -- "Reasonably trustworthy" (60-79) moved into the
# caution tier alongside "Mixed", requested directly: a 68, sitting barely
# above the Mixed boundary, is not what "Recommended" with no qualifier
# should mean, and SCORE_BANDS' OWN blurb for that band already says
# "mostly sound, with caveats worth reading" -- this mapping just stops
# contradicting that blurb with a plain, unqualified "Recommended" one
# level up. See VERDICT_NOTE and VALIDATION below for what ships alongside
# every verdict.
_RECOMMENDED_BANDS = {"Strong"}
_CAUTION_BANDS = {"Reasonably trustworthy", "Mixed"}
_NOT_RECOMMENDED_BANDS = {"Low - treat with caution"}


def _verdict_for_band(band: Optional[str]) -> Optional[str]:
    if band in _RECOMMENDED_BANDS:
        return "Recommended"
    if band in _CAUTION_BANDS:
        return "Recommended with caution"
    if band in _NOT_RECOMMENDED_BANDS:
        return "Not recommended"
    return None


# Consumer-facing, plain language -- requested directly, after the fact,
# replacing a version that literally spelled out the band-to-verdict
# mapping ("Strong or Reasonably trustworthy reads as Recommended...").
# That was an explanation of this FILE's internal rule, not something a
# shopper needs to read. One sentence per verdict, still grounded in
# nothing the payload doesn't also show (the actual reasons are `whyItems`
# on the frontend, built from real factor values, never invented here) and
# still ending the same way every time: a nudge to check the evidence
# below, never a claim that this sentence is the final word.
VERDICT_NOTE = {
    "Recommended": (
        "Most of the evidence points the same way, and nothing serious "
        "stood out. Review the evidence below before deciding."
    ),
    "Recommended with caution": (
        "Most evidence is positive, but some real concerns remain. "
        "Review the evidence below before deciding."
    ),
    "Not recommended": (
        "Several real concerns stood out in the evidence. Review the "
        "evidence below before deciding."
    ),
}

# RETRACTED 2026-08-30: E5/E6's human-vs-Trust-Score correlation (formerly
# reported here as rho = -0.11, 95% CI [-0.413, 0.221], n=50) and every
# other figure computed against that same 60-product/3-annotator annotation
# set (E15, E16, E17, and the B1 platform-star-rating baseline's rho) were
# WITHDRAWN. The annotation set's human provenance could not be
# independently established, so nothing derived from it could be presented
# as a measurement -- not softened, not re-labelled "preliminary", removed.
# Between 2026-08-30 and 2026-09-02, `validation` reported a plain PENDING
# status with no invented number in its place -- the honest state was "we
# do not yet have a validated answer", not "we have a worse one".
#
# REPEATED 2026-09-02: a second, independently-verified annotation (see
# VALIDATION below) found a real result, so `validation` now reports it
# rather than staying PENDING indefinitely -- the same standard applied to
# every other withdrawn number in this file: replace it with a real,
# checked one the moment one exists, never leave the placeholder up past
# that point out of caution. Split out from VERDICT_NOTE into its own field
# (kept from before the retraction) so the verdict's band restatement and
# the score's own validation track record stay two visibly separate facts,
# never one merged into the other.
VALIDATION = {
    # 2026-08-29: the original 60-product/3-annotator study was retracted --
    # every justification was word-for-word identical across all three
    # "independent" annotators. 2026-09-02: a second, independent study on a
    # different 60-product set was checked mechanically for that exact
    # failure BEFORE anything was computed (zero identical justifications,
    # vs. 60/60 in a first, rejected resubmission) and found a real result --
    # see docs/methodology.md sections 5-6 for the full analysis, including
    # the per-factor breakdown, the E6 star-rating baseline comparison (now
    # re-run: no difference demonstrated either way), and the E15 weight
    # refit (now re-run: PASS, beats the shipped DEFAULT_WEIGHTS on
    # held-out data -- not yet acted on in production). What is still open:
    # section 6.5's error analysis has not been re-run against this data.
    "status": "Validated (partial)",
    "note": "An independent 60-product, 3-annotator human trustworthiness "
            "study found the Trust Score correlates with blind human "
            "judgement (Spearman rho = +0.34, 95% CI [+0.09, +0.56], "
            "excluding zero) -- driven mainly by Evidence Sufficiency and "
            "Temporal Consistency; the other four factors did not "
            "individually clear significance. An earlier study was "
            "retracted on 2026-08-29 because its annotators' independence "
            "could not be verified; this repeat was checked for that exact "
            "failure before any number was computed. Also re-run: the "
            "comparison against the raw star rating a shopper already sees "
            "-- the two intervals fully overlap, so no difference is "
            "demonstrated in either direction. A separate check found that "
            "re-fitting the six factors' weights on this data beats the "
            "shipped allocation on held-out products, which the shipped "
            "score does not yet reflect. Still open: the per-product error "
            "analysis has not been re-run against this verified data.",
}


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


_ASSESS_CACHE: dict[tuple[str, str], tuple[float, list, dict]] = {}
_ASSESS_CACHE_TTL_S = 600


def _cache_get(product_id: str, title: str):
    """(units, result) from the last _assess for this product, or None if
    there isn't one or it's past _ASSESS_CACHE_TTL_S. Module-level (not a
    build_app() closure) so both _assess and the module-level _assess_events
    generator -- the two places that actually collect -- share one cache."""
    import time

    hit = _ASSESS_CACHE.get((product_id, title))
    if hit is None:
        return None
    stamp, units, result = hit
    if time.monotonic() - stamp > _ASSESS_CACHE_TTL_S:
        del _ASSESS_CACHE[(product_id, title)]
        return None
    return units, result


def _cache_put(product_id: str, title: str, units, result) -> None:
    import time

    _ASSESS_CACHE[(product_id, title)] = (time.monotonic(), units, result)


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

    @app.get("/api/search")
    def search(q: str = Query(..., min_length=1)):
        """
        Mint an ephemeral product id for whatever was typed. There is no
        catalogue to resolve against and nothing persists to be ambiguous
        WITH, so every query becomes a fresh live assessment -- see
        demo.mint_ephemeral_product's docstring for the one accepted
        limitation this carries (two different phrasings of the same
        product mint two different ids).
        """
        import demo as D

        product_id, title = D.mint_ephemeral_product(q)
        return {"product_id": product_id, "title": title}

    @app.get("/api/resolve")
    def resolve(q: str = Query(..., min_length=1)):
        """
        "Do you mean this product?" -- up to 3 real Amazon.in search
        candidates for a typed name, each with a best-effort listing image,
        so a person can confirm identity before a live assessment starts.

        Descriptive, not authoritative: there is still no catalogue, so
        confirming a candidate here only picks WHICH TITLE gets searched
        live across Amazon.in/Reddit/YouTube afterwards (same
        collect_live_units path as ever) -- it does not change how
        collection or scoring work.

        A bare brand name ("Samsung", "Apple") is intercepted BEFORE any
        search runs and returns `clarify` instead of `candidates` -- see
        _KNOWN_BRANDS' own comment for why picking 3 of everything a brand
        sells is close to arbitrary, and why every OTHER under-specified
        query ("samsung mobile", bare "laptop") does not get this
        treatment (the search below already surfaces real, distinct
        options for those).

        EVERY hit is gated by matcher.similarity() -- brand/tier/model/
        accessory-aware, not the loose trigram/token check find_listing
        uses for its own single best match. Two real, measured failure
        modes forced this:

        (1) CONFIRMED LIVE 2026-08-31: a search for "iphone" returned
        amazon.in's own shopping-cart WIDGET markup (real /gp/product/
        links, but for whatever the connected account's actual cart
        already held -- a sprouts jar, a mouse, a health supplement)
        instead of search results. A loose token-overlap check alone
        cannot tell "wrong page" from "right page, unrelated candidate";
        similarity()'s tier/model/accessory vetoes catch it anyway,
        because none of those items resemble the query at all.

        (2) CONFIRMED LIVE the same day: for a query like "apple iphone 17
        pro max", real matches sit ALONGSIDE accessories (a case, a
        charger -- similarity() correctly caps these via its own
        documented accessory-detection) and wrong variants ("iPhone 17
        Pro" without Max, older generations). A raw token/trigram check
        cannot make any of these distinctions; similarity() already can,
        it is simply built for this exact question ("does this text refer
        to the same product as that text").

        Amazon.in listing TITLES are heavily SEO-stuffed ("iPhone 17 Pro
        Max 256 GB: 17.42 cm (6.9") Display with Promotion, A19 Pro
        Chip..."), which dilutes similarity()'s base trigram/token score
        for the genuinely correct match well below its cosine-match bar --
        confirmed live, the exact right listing only reached 0.4 against
        the full title. _CLEAN_TITLE_RE trims to the part before the
        first ':'/'|' and the first few words, which is much closer to
        the clean catalogue-style title similarity() was built to compare
        against. _CANDIDATE_MIN_RELEVANCE (0.55) sits, measured, strictly
        above every accessory/wrong-variant score found (<=0.5) and
        strictly below every genuine match (>=0.744) in that same live
        test -- looser than verify_alias's own cosine-only bar on purpose,
        since showing one extra wrong candidate in a pick-one-of-3 list
        costs a single click, while hiding the real one costs the whole
        confirmation step.

        Never raises. If the search itself fails (most likely: OpenCLI's
        browser extension isn't connected -- see
        src.resolve.link_preview's own module docstring), returns an empty
        candidate list rather than an error, so the frontend can fall back
        to its old direct-search behaviour instead of blocking the user on
        a broken confirmation step. A candidate whose OWN image fetch fails
        still ships with `image_url: null` -- one missing thumbnail never
        costs the whole list.
        """
        import demo as D
        from src.collect.amazon_in_opencli import (
            MAX_CANDIDATES, OpenCliError, search_amazon_in)
        from src.resolve import link_preview

        stripped = q.strip().lower()
        if stripped in _KNOWN_BRANDS:
            return {
                "candidates": [],
                "clarify": {
                    "message": f"What would you like to check from {q.strip().title()}?",
                    "chips": _CLARIFY_CATEGORY_CHIPS,
                },
            }

        try:
            hits = search_amazon_in(q)[:MAX_CANDIDATES]
        except OpenCliError:
            hits = []

        relevant = [
            (title, asin) for title, asin in hits
            if _candidate_relevance(q, title) >= _CANDIDATE_MIN_RELEVANCE
        ][:3]

        candidates = []
        for title, asin in relevant:
            product_id, mint_title = D.mint_ephemeral_product(title)
            source_url = f"https://www.amazon.in/dp/{asin}"
            preview = link_preview.fetch_preview(source_url, title_fallback=title)
            candidates.append({
                "product_id": product_id,
                "title": mint_title,
                "image_url": preview["image_url"],
                "source_url": source_url,
            })
        return {"candidates": candidates}

    @app.get("/api/resolve_link")
    def resolve_link(url: str = Query(..., min_length=1)):
        """
        "Do you mean this product?" for a pasted product link, from ANY
        site -- see src.resolve.link_preview's own module docstring for why
        the same mechanism handles Amazon.in and an arbitrary page alike.

        Always returns 200. `available: false` means the page couldn't be
        fetched, OR (see link_preview.fetch_preview's own docstring)
        fetched fine but had no product image -- the strongest signal this
        is a search/category page, not one specific product. The `title`
        that ships alongside is still a best-effort fallback (may be the
        raw url), and the frontend does NOT treat it as real: a title we
        cannot back with an image never starts an assessment on its own.
        """
        import demo as D
        from src.resolve import link_preview

        preview = link_preview.fetch_preview(url)
        product_id, title = D.mint_ephemeral_product(preview["title"])
        return {
            "product_id": product_id,
            "title": title,
            "image_url": preview["image_url"],
            "source_url": url,
            "available": preview["available"],
        }

    def _assess(product_id: str, title: str, brand: Optional[str] = None):
        """The one scoring path. See this module's own docstring on why
        there is exactly one, for collection as well as for scoring.

        Checks _ASSESS_CACHE first -- see _cache_get's docstring -- so the
        four requests one page view makes (/assess-stream, /summary,
        /units, /ask) collect live only once between them, not four times."""
        cached = _cache_get(product_id, title)
        if cached is not None:
            return cached

        from src.intelligence import (absa, credibility, heuristic_fabrication,
                                       informativeness, relevance, sponsorship)
        from src.intelligence import sentiment as sentiment_mod
        from src.trust.score import compute_trust_score
        import demo as D

        units, video_meta = D.collect_live_units(product_id, title, brand)
        if not units:
            raise HTTPException(404, f"No evidence for product {product_id}")
        sentiment_mod.apply_sentiment(units)
        credibility.apply_credibility(units)
        heuristic_fabrication.apply_heuristic_fabrication(units)
        relevance.apply_relevance_filter(units)
        # Reporting only -- feeds the Evidence Quality panel
        # (_evidence_quality_summary), never f6 itself. See factors.
        # f6_evidence_sufficiency_weighted's own docstring for why production
        # scoring stays on baseline f6 until E5 validates the weighted one.
        informativeness.apply_informativeness(units)
        sponsorship.apply_sponsorship(units, cache=video_meta)
        # Populates aspect_polarities, which per-aspect f4 (FR22) reads.
        absa.apply_absa(units)
        result = compute_trust_score(units)
        _cache_put(product_id, title, units, result)
        return units, result

    @app.get("/api/product/{product_id}")
    def product(product_id: str, title: str = Query(...)):
        """FR35: score, CI, band, six contributions, sources, refusal path."""
        units, result = _assess(product_id, title)
        return _product_payload(product_id, title, units, result)

    @app.get("/api/product/{product_id}/assess-stream")
    def assess_stream(product_id: str, title: str = Query(...)):
        """
        Same result as GET /api/product/{id}, plus REAL progress events on
        the way there -- see _assess_events' docstring for what "real"
        means here.
        """
        from fastapi.responses import StreamingResponse

        return StreamingResponse(_assess_events(product_id, title),
                                  media_type="text/event-stream")

    @app.get("/api/product/{product_id}/summary")
    def ai_summary(product_id: str, title: str = Query(...)):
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

        units, result = _assess(product_id, title)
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

    @app.get("/api/product/{product_id}/units")
    def product_units(product_id: str, title: str = Query(...),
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

        units, _ = _assess(product_id, title)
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
                # --- provenance and the transcript audit trail ---------------
                # `source` alone renders a creator's spoken review and a viewer
                # comment identically ("youtube"), which is precisely the
                # distinction this whole feature turns on, so the kind is
                # labelled explicitly rather than left for the frontend to
                # infer.
                "evidence_kind": EVIDENCE_KIND.get(u.source, u.source),
                "is_primary": u.source in PRIMARY_SOURCES,
                # Present only on transcripts. `dropped` is included on purpose:
                # "why these passages and not the other forty" is the question
                # a ten-minute video collapsing to one score has to answer.
                "transcript_passages": getattr(u, "transcript_passages", None),
                "transcript_dropped": getattr(u, "transcript_dropped", None),
                "sponsorship_disclosure": getattr(u, "sponsorship_disclosure", None),
            })
        return {"product_id": product_id, "factor": factor,
                "n_returned": len(out), "n_matching": len(chosen),
                "tau_fab": TAU_FAB, "units": out}

    @app.get("/api/product/{product_id}/ask")
    def ask(product_id: str, title: str = Query(...), q: str = Query(..., min_length=2)):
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
        """
        from src.rag import answer as rag_answer

        units, result = _assess(product_id, title)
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

        return payload

    @app.get("/api/session/recent")
    def recent_session_products(exclude: Optional[str] = None):
        """
        Every product still in _ASSESS_CACHE for this process (last
        _ASSESS_CACHE_TTL_S) -- NOT a recommendation engine. There is no
        catalogue to search or rank a product against (see this module's own
        docstring on why), so this is the honest alternative: what this same
        user already looked up in this session, with the same real numbers
        GET /api/product/{id} would return for each, nothing ranked or
        searched. Backs the dashboard's "Compare with products you checked"
        section, not a "Better Alternatives" feature this project doesn't have.
        """
        import time

        out = []
        now = time.monotonic()
        for (pid, title_), (stamp, units, result) in list(_ASSESS_CACHE.items()):
            if now - stamp > _ASSESS_CACHE_TTL_S or pid == exclude or result.get("refused"):
                continue
            payload = _product_payload(pid, title_, units, result)
            concerns = [f for f in payload["factors"] if f["available"] and f["value"] < 0.45]
            worst = min(concerns, key=lambda f: f["value"]) if concerns else None
            sentiment = payload["sentiment"]
            out.append({
                "product_id": pid, "title": title_,
                "trust_score": payload["trust_score"], "band": payload["band"],
                "verdict": payload["verdict"],
                "dominant_sentiment": max(sentiment, key=sentiment.get) if sentiment else None,
                "main_concern": worst["name"] if worst else None,
            })
        return {"products": out}

    return app


def _product_payload(product_id: str, title: str, units, result: dict) -> dict:
    """
    Shapes one /api/product/{id} response. Pulled out of the route handler
    so the streaming endpoint's final event is built by the exact same code,
    not a second hand-written copy of this dict that could drift from it.
    """
    from collections import Counter, defaultdict

    from src.trust import factors as F
    from src.trust.weights import DEFAULT_WEIGHTS, renormalise

    available = [k for k, v in (result.get("factors") or {}).items()
                 if v is not None]
    weights = renormalise(DEFAULT_WEIGHTS, available) if available else {}
    breakdown = []
    for key, info in FACTOR_INFO.items():
        value = (result.get("factors") or {}).get(key)
        breakdown.append({
            "key": key, "name": info["name"], "status": info["status"],
            "caveat": info["caveat"], "meaning": FACTOR_MEANING.get(key),
            "value": value,
            "weight": weights.get(key),
            "contribution": (weights[key] * value * 100.0
                             if value is not None and key in weights else None),
            "available": value is not None,
        })

    verdict = None if result.get("refused") else _verdict_for_band(result.get("band"))

    sentiment = Counter(u.sentiment_label for u in units if u.sentiment_label)
    total = sum(sentiment.values()) or 1

    # Same counts as `sentiment` above, split by source -- lets the UI show
    # "Amazon skews more positive than Reddit" instead of only a pooled
    # figure. Sources with zero scored units are simply absent, not shown at
    # 0/0/0, for the same reason an aspect with no mentions is omitted rather
    # than zero-filled (see _aspect_breakdown's docstring).
    by_source: dict[str, Counter] = defaultdict(Counter)
    for u in units:
        if u.sentiment_label:
            by_source[u.source][u.sentiment_label] += 1
    sentiment_by_source = {
        src: {k: counts.get(k, 0) / (sum(counts.values()) or 1)
              for k in ("positive", "neutral", "negative")}
        for src, counts in by_source.items()
    }

    aspects = _aspect_breakdown(units, F)
    evidence_quality = _evidence_quality_summary(units, result, F, aspects)

    # Raw (pre-filter) counts per source, alongside the already-computed
    # credible (retained) counts in `per_source` below -- the Sources tab
    # needs raw vs. retained vs. excluded per platform, not just the
    # retained figure. Computed straight off `units` (every collected unit,
    # before credible_subset), so "excluded" is always raw - retained,
    # never a separately-tracked number that could drift from either.
    per_source_raw = dict(Counter(u.source for u in units))

    return {
            "product_id": product_id,
            "title": title,
            # No catalogue exists to enrich any of these from -- every
            # assessment is a fresh live query, never a stored listing. The
            # frontend already has honest "not collected"/"Not published"
            # copy for each of these, unchanged from when a live-bootstrapped
            # product could ALSO have every one of these fields null.
            "brand": None,
            "category": None,
            "price": None,
            "price_currency": None,
            "platform_rating": None,
            "platform_rating_count": None,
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
            "n_excluded_fabrication": result.get("n_excluded_fabrication"),
            "n_excluded_promotion": result.get("n_excluded_promotion"),
            "n_excluded_irrelevant": result.get("n_excluded_irrelevant"),
            # [{reason, label, n}] -- the per-reason breakdown behind that
            # count, pre-labelled here so the frontend renders wording owned by
            # the module that made the decision (relevance.REASON_LABELS)
            # rather than inventing its own.
            "excluded_irrelevant_breakdown": _irrelevance_breakdown(result),
            "per_source": result.get("n_credible_per_source", {}),
            "per_source_raw": per_source_raw,
            # Taken from the result, NOT recomputed from the per-source keys:
            # compute_trust_score counts PLATFORMS (a video and its own comment
            # section are one), and recounting raw source keys here would
            # silently disagree with the number the score itself was built on.
            "single_source": result.get("single_source", False),
            "factors": breakdown,
            "factors_unavailable": result.get("factors_unavailable", []),
            "sentiment": {k: sentiment.get(k, 0) / total
                          for k in ("positive", "neutral", "negative")},
            "sentiment_by_source": sentiment_by_source,
            "aspects": aspects,
            "aspects_caveat": ASPECT_CAVEAT,
            "aspects_caveat_short": ASPECT_CAVEAT_SHORT,
            "evidence_quality": evidence_quality,
            "verdict": verdict,
            "verdict_note": VERDICT_NOTE.get(verdict) if verdict else None,
            "validation": VALIDATION if verdict else None,
        }


def _sse(payload: dict) -> str:
    import json

    return f"data: {json.dumps(payload)}\n\n"


def _assess_events(product_id: str, title: str):
    """
    Generator behind GET /api/product/{id}/assess-stream. Same steps
    _assess() runs, broken apart so each one can report when it starts and
    finishes -- real per-stage status, not the animated-but-invented
    percentages App.jsx's header comment records rejecting from the original
    Stitch mockup.

    Every source reports "collecting" then "done"/"unavailable" -- this
    generator IS the cold path (relative to _ASSESS_CACHE's 10-minute
    in-process cache) and always ATTEMPTS collection, on the assumption
    that a client opening the stream wants to see it happen. Per source,
    that attempt now goes through src.db.collection_cache.get_or_refresh
    (added 2026-09-05), which serves already-persisted Postgres evidence
    instead of a live re-collection when a source was collected within the
    last LIVE_CACHE_TTL_S (24h) -- so "collecting" can resolve to "done"
    almost immediately on a cache hit, not just after a real 15-90s
    OpenCLI/API round trip. This generator previously called each
    ensure_*_collected function directly, bypassing demo.collect_live_units
    entirely (it needs per-source SSE events that function doesn't expose)
    -- which meant the CLI's cache and this, the actual dashboard hot path,
    could not share a caching layer. Both now call get_or_refresh directly,
    so they cannot drift on caching behaviour either.
    (It also POPULATES _ASSESS_CACHE at the end, so the /summary, /units and
    /ask calls the same page view makes right after don't collect again.)

    YOUTUBE COLLECTS CONCURRENTLY WITH REDDIT+AMAZON.IN -- see
    demo.collect_live_units' own docstring for why it's this pairing and not
    all three at once (Reddit and Amazon.in both drive OpenCLI's Browser
    Bridge, one daemon/one Chrome extension connection, and that bridge's
    own CHANGELOG documents real races around concurrent session/tab
    creation; YouTube is a separate REST API call and carries none of that
    risk). Its "collecting" event fires immediately, up front, alongside
    Reddit's; its "done"/"unavailable" event still fires in this
    generator's own reddit-then-amazon-then-youtube reporting order
    below, EVEN THOUGH it may finish first in real wall-clock time -- it is
    simply reported last, at the point this generator is ready to look at
    its result, exactly the same "collect while doing other things, check
    back on it later" pattern as any background job.

    WHY THE FINAL EVENT REUSES _product_payload
        So a client that only reads the LAST event gets byte-identical JSON
        to a plain GET /api/product/{id} -- one response shape, whichever
        way it arrived.
    """
    from concurrent.futures import ThreadPoolExecutor

    from src.collect import amazon_in_live, reddit_live, youtube_live
    from src.db.collection_cache import get_or_refresh
    from src.intelligence import (absa, credibility, heuristic_fabrication,
                                   informativeness, relevance, sponsorship)
    from src.intelligence import sentiment as sentiment_mod
    from src.trust.score import compute_trust_score
    import demo as D

    # Same permissive guess demo.collect_live_units makes internally --
    # duplicated here (not called through that function) because this
    # generator needs per-source progress events, which collect_live_units
    # deliberately doesn't expose.
    parts = title.strip().split()
    brand = parts[0] if parts else None

    # Written only inside the YouTube worker thread's thunk, read only after
    # youtube_future.result() below has returned -- see collect_live_units'
    # own docstring for why that ordering needs no separate lock.
    _youtube_video_meta: dict = {}

    def _collect_youtube():
        yt_units, yt_meta = youtube_live.ensure_youtube_collected(product_id, title, brand)
        _youtube_video_meta["value"] = yt_meta
        return yt_units

    units: list = []
    with ThreadPoolExecutor(max_workers=1) as youtube_pool:
        youtube_future = youtube_pool.submit(
            get_or_refresh, product_id, "youtube", _collect_youtube)
        yield _sse({"stage": "youtube", "status": "collecting"})

        # Sequential on purpose, same as before this generator gained
        # YouTube running alongside it -- see the docstring above. Each
        # source's live search is now wrapped by get_or_refresh, which may
        # resolve from Postgres without a live search at all -- see this
        # generator's own docstring.
        for stage, source_key, ensure_fn in (
            ("reddit", "reddit", reddit_live.ensure_reddit_collected),
            ("amazon_in", "amazon", amazon_in_live.ensure_amazon_in_collected),
        ):
            yield _sse({"stage": stage, "status": "collecting"})
            new_units = get_or_refresh(product_id, source_key,
                lambda ensure_fn=ensure_fn: ensure_fn(product_id, title, brand))
            units.extend(new_units)
            yield (_sse({"stage": stage, "status": "done", "n": len(new_units)}) if new_units
                   else _sse({"stage": stage, "status": "unavailable"}))

        youtube_units = youtube_future.result()

    video_meta = _youtube_video_meta.get("value", {})
    units.extend(youtube_units)
    yield (_sse({"stage": "youtube", "status": "done", "n": len(youtube_units)}) if youtube_units
           else _sse({"stage": "youtube", "status": "unavailable"}))

    units = D._dedup_by_text(units)
    if not units:
        yield _sse({"stage": "error",
                    "detail": f"No evidence for product {product_id}"})
        return

    yield _sse({"stage": "sentiment", "status": "running"})
    sentiment_mod.apply_sentiment(units)
    yield _sse({"stage": "sentiment", "status": "done"})

    yield _sse({"stage": "analysis", "status": "running"})
    credibility.apply_credibility(units)
    heuristic_fabrication.apply_heuristic_fabrication(units)
    relevance.apply_relevance_filter(units)
    informativeness.apply_informativeness(units)
    sponsorship.apply_sponsorship(units, cache=video_meta)
    absa.apply_absa(units)
    yield _sse({"stage": "analysis", "status": "done"})

    yield _sse({"stage": "scoring", "status": "running"})
    result = compute_trust_score(units)
    yield _sse({"stage": "scoring", "status": "done"})

    _cache_put(product_id, title, units, result)
    yield _sse({"stage": "complete",
                "result": _product_payload(product_id, title, units, result)})


app = None
try:  # pragma: no cover - import-time convenience for `uvicorn src.api.main:app`
    app = build_app()
except ImportError:
    # fastapi absent: the module still imports so tests can read FACTOR_INFO.
    pass
