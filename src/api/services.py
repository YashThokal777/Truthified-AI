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
    band restatement AND this project's own (since retracted) rho = -0.11
    validation result in one paragraph -- which read as the validation limit being an
    excuse tacked onto the verdict, rather than what it is: a separate,
    equally-real fact about the SCORE's own track record. They are now two
    fields, `verdict_note` and `validation` (see VALIDATION below), so a UI
    can show them as two distinct things -- still both always shown
    whenever a verdict is, never one without the other.
"""

from __future__ import annotations

import logging
import re
import time
from typing import Optional

from fastapi import HTTPException

from src.collect.reddit_terms import BRAND_SUBREDDITS as _REDDIT_BRAND_SUBREDDITS
from src.trust.constants import FACTOR_MEANING, TAU_FAB

# One line per assessment with how long each stage took -- the measurement
# every speed change is checked against (see _StageClock).
_TIMING_LOG = logging.getLogger("truthified.timing")


class _StageClock:
    """Seconds per pipeline stage. `lap(name)` records the time since the
    previous lap; `summary()` is the one log line per assessment."""

    def __init__(self):
        self.start = self.last = time.perf_counter()
        self.laps: dict[str, float] = {}

    def lap(self, name: str) -> float:
        now = time.perf_counter()
        self.laps[name] = round(now - self.last, 2)
        self.last = now
        return self.laps[name]

    def summary(self) -> str:
        total = round(time.perf_counter() - self.start, 2)
        return " ".join(f"{k}={v}s" for k, v in self.laps.items()) + f" total={total}s"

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


# ASPECT_PATTERNS' own keys aren't reader-facing; the display labels moved
# to src.intelligence.aspect_taxonomy 2026-09-16 alongside the category-
# specific taxonomies added then (a mouse/keyboard-shaped "Sensor & Latency
# / Click Feel & Switches" set was being shown for earbuds) -- one label
# per aspect key, defined once next to the pattern it labels, not a second
# dict here that could drift from it. Nothing else imported the old
# standalone ASPECT_LABELS (confirmed before the move).

# The ABSA model's measured accuracy (absa.py's ABSA_MODEL comment; E22,
# src/eval/e22_absa_deberta.py / data/eval/e22_absa_deberta.json, official
# SemEval-2014 laptop test gold). Attached to every aspect the UI shows, and
# picked by the model that ACTUALLY ran (absa.active_model()), so a missing
# DeBERTa download that fell back to the baseline never ships DeBERTa's
# figures.
_ASPECT_CAVEAT_TAIL = (" (SemEval-2014 laptop test set). This describes what the "
                       "EVIDENCE says about an aspect, not a verdict on the "
                       "product's quality in that aspect.")
ASPECT_CAVEATS = {
    "deberta": "Aspect model (DeBERTa-v3 ABSA): 0.818 accuracy overall and 0.680 on "
               "mixed-polarity sentences" + _ASPECT_CAVEAT_TAIL,
    "finetuned": "Aspect model (fine-tuned RoBERTa): 0.781 accuracy overall and 0.570 on "
                 "mixed-polarity sentences" + _ASPECT_CAVEAT_TAIL,
    "baseline": "Aspect model (clause-level RoBERTa sentiment): 0.784 accuracy overall and "
                "0.510 on mixed-polarity sentences" + _ASPECT_CAVEAT_TAIL,
}
ASPECT_CAVEAT = ASPECT_CAVEATS["deberta"]  # the configured default


def _aspect_caveat() -> str:
    from src.intelligence import absa

    return ASPECT_CAVEATS.get(absa.active_model() or absa.ABSA_MODEL, ASPECT_CAVEAT)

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

# How many of Amazon's own top search hits /api/resolve looks at before
# filtering by relevance. THIS IS NOT amazon_in_opencli.MAX_CANDIDATES --
# that constant gates find_listing's live-collection "how many tries before
# giving up on this exact query" budget, a different trade-off (each try is
# free here, since search_amazon_in already returns every hit from one
# already-fetched search page; this is a local list slice, not an extra
# browser round trip). Kept separate so raising this can never change
# find_listing's collection behaviour.
#
# CONFIRMED 2026-09-23 (review panel): "raspberry pi" surfaces five real
# board variants (5, 4, 400, Zero 2 W, Pico 2) PLUS several kit/accessory
# listings ahead of some of them in Amazon's own order. Reusing
# MAX_CANDIDATES (6) here meant only the first 6 hits were ever scored, and
# on a real run of this query most of those six were kit/accessory listings
# -- the panel saw one Raspberry Pi, not the product line. Raised to 20:
# still one search call, no added latency, just scoring more of a list
# already in hand.
_RESOLVE_SEARCH_DEPTH = 20

# How many candidates /api/resolve returns. Was 3 -- right-sized for "two
# real hits plus maybe a near-miss", wrong for a query that names a whole
# product family. Raised alongside _RESOLVE_SEARCH_DEPTH so scoring more
# hits actually reaches the user instead of being cut back down to 3.
# frontend/src/index.css's `.candgrid` is `auto-fill`, uncapped, so this
# needs no frontend change to render.
_RESOLVE_MAX_CANDIDATES = 8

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


_STORE_PREFIX_RE = re.compile(r"^\s*(buy|shop|order)\s+", re.IGNORECASE)
_STORE_SUFFIX_RE = re.compile(
    r"\s+(online\s+at|at\s+best\s+price|online\s+in\s+india|price\s+in\s+india)(?!\w)", re.IGNORECASE)
_DANGLING_WORDS = {"with", "for", "and", "&", "in", "of", "to", "the", "a", "-", "|"}


def _clean_candidate_title(title: str, max_words: int = 12) -> str:
    """The part of a listing title that reads like a catalogue entry, not
    the SEO-stuffed spec dump after it -- see /api/resolve's docstring.

    max_words was 8 until 2026-09-23: too tight whenever the word that
    actually identifies a listing as an ACCESSORY sits past word 8, which a
    seller's brand-first, spec-heavy title routinely does. CONFIRMED:
    "Raspberry Pi 4 Power Supply USB-C 5.1V 3A Adapter" truncated to
    "...USB-C 5.1V 3A" at 8 words -- dropping "Adapter", the one word
    similarity()'s accessory-marker check needed to cap this below
    _CANDIDATE_MIN_RELEVANCE -- and it scored a false 1.000, taking a
    candidate slot a real board variant should have had. 12 keeps that word
    in for titles like it while still trimming the trailing keyword-stuffing
    a real listing piles on beyond that.
    """
    head = _CLEAN_TITLE_RE.split(title, maxsplit=1)[0]
    # A web-search result carries the store page's <title>, not the listing
    # name: "Buy boAt Stone 350 Bluetooth Speaker Online at Best Price".
    head = _STORE_PREFIX_RE.sub("", head)
    head = _STORE_SUFFIX_RE.split(head, maxsplit=1)[0]
    # A comma after the name proper starts the spec list ("boAt Rockerz 255
    # Pro+, 60H Battery, ... IPX7 ..."). CONFIRMED LIVE 2026-09-30: keeping
    # it let matcher.model_number() read "IPX7" as the model, which
    # contradicted the typed "255" and vetoed the exact listing (0.4).
    first, sep, _ = head.partition(",")
    if sep and len(first.split()) >= 3:
        head = first
    words = head.split()[:max_words]
    # A word cut can end on a connector ("... Speaker with"): drop it.
    while len(words) > 1 and words[-1].lower() in _DANGLING_WORDS:
        words.pop()
    return " ".join(words)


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


# Phase 3 (query-resolution plan, 2026-09-23): a short label distinguishing
# ONE CARD from its siblings when a query surfaces a whole product line --
# "raspberry pi" now returns Pi 5 8GB, Pi 5 4GB, Pi 4 8GB, Pi 4 4GB side by
# side (see _RESOLVE_SEARCH_DEPTH above), and the title alone buries the one
# thing that tells two of those apart in the middle of a long product name.
# DISPLAY ONLY -- this never feeds back into scoring, filtering or grouping,
# so a wrong or missing badge can only make a card look less informative,
# never hide or merge a real candidate the way the grouping approach this
# plan explicitly deferred could have.
_CAPACITY_RE = re.compile(r"\b(\d+\s?(?:GB|TB))\b", re.IGNORECASE)
_BUNDLE_WORD_RE = re.compile(r"\b(kit|combo|bundle)\b", re.IGNORECASE)
# Same word list as matcher._TIER_MARKERS, but as an ORDERED regex rather
# than the set tier_markers() returns -- "iPhone 17 Pro Max" must read
# "Pro Max" here, not "Max Pro" (frozenset order, alphabetical once
# sorted). This is display text for a person, so word order matters even
# though it plays no role in matcher.py's own identity check.
_TIER_WORD_ORDERED_RE = re.compile(r"\b(pro|max|plus|ultra|mini)\b", re.IGNORECASE)


def _candidate_variant_badge(title: str) -> Optional[str]:
    """RAM/storage capacity, tier word(s) in the title's own order, and/or a
    kit-bundle indicator, joined with ' · ' -- whichever of these the title
    actually names. None when the title carries no such marker; never
    invented."""
    parts = []
    capacity = _CAPACITY_RE.search(title)
    if capacity:
        parts.append(capacity.group(1).upper().replace(" ", ""))
    tiers = _TIER_WORD_ORDERED_RE.findall(title)
    if tiers:
        parts.append(" ".join(t.capitalize() for t in tiers))
    if _BUNDLE_WORD_RE.search(title):
        parts.append("Kit")
    return " · ".join(parts) if parts else None


# ------------------------------------------------------- Phase 2: family clarify
#
# Query-resolution plan, 2026-09-23, REVISED TWICE same day, both times
# after a live check against real Amazon.in:
#
#   v1 tried to fill a thin candidate pool with extra background searches.
#      Run live against "raspberry pi", Amazon's own ranking returned
#      exactly TWO hits clearing _CANDIDATE_MIN_RELEVANCE at all -- one
#      real board, one accessory (a bare power-supply listing; "power
#      supply" carries no marker in matcher.py's own _ACCESSORY_MARKERS, a
#      separate, narrower gap than this fix addresses). No amount of
#      searching deeper fixes a ranking that thin; direct panel feedback on
#      that screenshot: stop trying to infer the model from search
#      results, ASK.
#
#   v2 (this version) gated the resulting clarify step on the plain
#      search's own diversity (_FAMILY_DIVERSITY_MIN, since removed) --
#      "iphone" cleared it (8+ real distinct listings) and fell through to
#      a plain candidate grid, which is what v1's own fix already produces
#      correctly. Direct feedback on THAT screenshot: clarify for every
#      bare family query, not only thin ones. Building on that feedback
#      also surfaced a real flaw v1 hadn't hit yet: "iphone"'s live results
#      included iPhone 18 Pro / 18 Pro Max -- launched after this file's
#      own curated iPhone entry (below) and this session's own model
#      cutoff were written, which NEITHER could have named correctly. A
#      static list, curated or LLM-suggested, cannot outrun a fast-moving
#      catalogue. _live_family_clarify (below) is the fix: chips are built
#      from the live search's OWN distinct results FIRST -- always
#      current, because it IS today's catalogue, not a list about it. The
#      curated/LLM lineup (_family_clarify) drops to a fallback, for
#      exactly the case it now still matters: a live result too thin to
#      build a real choice from (raspberry pi: 1 board, 1 accessory).
#
# THIS REUSES THE BRAND-CLARIFY MECHANISM, not a new one: same response
# shape ({"candidates": [], "clarify": {"message", "chips"}}), same
# frontend code path (frontend/src/Landing.jsx's `clarify` branch, chip
# click re-runs /api/resolve with the chip's `term` appended to the typed
# query) -- no frontend change needed for either revision, only what
# decides to RETURN that shape changed.
#
# NOT VERIFIED LIVE for the LLM branch specifically (no LLM key in this
# session's environment). The live-results branch (_live_family_clarify)
# WAS verified live, against the "iphone" screenshot above. The curated
# branch's "raspberry pi" entry was the direct fix for THAT query's own
# earlier live screenshot, but is now reached only when a live search is
# thin -- see _live_family_clarify's own docstring.
_FAMILY_LINEUP_SYSTEM_PROMPT = (
    "A shopper searched a product marketplace by brand or product family "
    "only (e.g. \"raspberry pi\", \"iphone\", \"boat rockerz\"), not a "
    "specific model. List the real, currently-sold distinct models in that "
    "family. Respond with a JSON object of exactly one key: "
    "{\"models\": [...]}, 2 to 6 entries. Each entry must be the FULL "
    "product name (brand + model, e.g. \"Raspberry Pi 5\", "
    "\"Raspberry Pi 400\", \"iPhone 17 Pro\") exactly as it would appear "
    "in a real product listing or search box -- not a bare number, not a "
    "description. List ONLY models you are confident are real and "
    "currently sold; if you are not sure a name is real, leave it out "
    "rather than guess -- never invent a model name or number. If the "
    "input does not clearly name a real product family, respond with "
    "{\"models\": []}."
)

# Hand-curated, checked BEFORE the LLM and for free -- this demo's own
# reliability must not depend on an LLM key being configured (see this
# repo's memory on the demo panel's known targets: boAt, Noise, JBL, Sony,
# plus Raspberry Pi -- the exact query that failed live above). Keyed by
# the bare family query text; matched via squash() so "boAt Rockerz",
# "boat rockerz" and "BOAT ROCKERZ" all hit the same entry. Deliberately
# small: a wrong or stale entry here is worse than falling through to the
# LLM or the plain candidate list, so this holds only names checked
# against real, current product lines, not every brand this project knows.
_CURATED_FAMILY_LINEUPS: dict[str, list[str]] = {
    "raspberry pi": ["Raspberry Pi 5", "Raspberry Pi 4 Model B",
                      "Raspberry Pi 400", "Raspberry Pi Zero 2 W",
                      "Raspberry Pi Pico 2"],
    "boat rockerz": ["Boat Rockerz 255 Pro+", "Boat Rockerz 235v2",
                      "Boat Rockerz 450", "Boat Rockerz 510"],
    "boat airdopes": ["Boat Airdopes 141", "Boat Airdopes 131",
                       "Boat Airdopes 311 Pro"],
    "noise colorfit": ["Noise ColorFit Pro 5", "Noise ColorFit Pulse 3",
                        "Noise ColorFit Icon 2"],
    "jbl flip": ["JBL Flip 6", "JBL Flip 5", "JBL Flip Essential 2"],
    "sony wh": ["Sony WH-1000XM5", "Sony WH-CH520"],
    "iphone": ["iPhone 17", "iPhone 17 Pro", "iPhone 16"],
}


def _query_names_a_specific_model(query: str) -> bool:
    """True once the query itself already carries a model number or tier
    word -- e.g. 'raspberry pi 5' or 'iphone 17 pro'. The family-clarify
    step is for a genuinely BARE family name only ('raspberry pi',
    'iphone'); a query this specific already names what it wants (see
    _candidate_relevance's own docstring on why a named tier still gets
    the full veto), and asking the user to re-clarify something they
    already said is the exact annoyance this feature must not add."""
    from src.resolve.matcher import model_number, tier_markers

    return bool(model_number(query)) or bool(tier_markers(query))


def _distinct_model_signature_count(titles: list[str], known_brands) -> int:
    """How many textually distinct products a set of titles represents, by
    (brand, model-number, tier) -- a DIAGNOSTIC count only, never used to
    filter, merge or hide an actual candidate (see _candidate_variant_badge's
    own comment on why display-only vs. filtering carries different risk).
    Undercounting (e.g. 'Zero 2 W' and 'Pico 2' both reducing to the same
    bare weak '2') only means the clarify step below fires a little more
    than strictly necessary; overcounting only means it's skipped when it
    might have helped. Neither can corrupt what /api/resolve actually
    returns."""
    from src.resolve.matcher import brand_of, model_number, tier_markers

    sigs = set()
    for title in titles:
        brand = brand_of(title, known_brands) or ""
        model = model_number(title)
        sigs.add((brand, model.value if model else "", "".join(sorted(tier_markers(title)))))
    return len(sigs)


# Below this many distinct real products, there is nothing to choose
# between -- clarify has nothing useful to ask.
_MIN_CHOICES_TO_CLARIFY = 2


def _group_by_signature(relevant: list[tuple[str, str]],
                         known_brands) -> list[tuple[str, str]]:
    """One representative (title, asin) per distinct (brand, model, tier)
    signature in `relevant`, first-seen order preserved -- i.e. Amazon's
    OWN relevance ranking, not re-sorted. The live-data counterpart to
    _distinct_model_signature_count, returning the representatives
    themselves (for chip labels) rather than just a count."""
    from src.resolve.matcher import brand_of, model_number, tier_markers

    seen = set()
    out = []
    for title, asin in relevant:
        brand = brand_of(title, known_brands) or ""
        model = model_number(title)
        sig = (brand, model.value if model else "", "".join(sorted(tier_markers(title))))
        if sig in seen:
            continue
        seen.add(sig)
        out.append((title, asin))
    return out


def _live_family_clarify(query: str, relevant: list[tuple[str, str]],
                          known_brands) -> Optional[dict]:
    """Clarify chips built from the LIVE search's own distinct results --
    tried BEFORE the curated/LLM lineup (_family_clarify) because it can
    never go stale the way a hand-written or model-cutoff-limited list can.

    CONFIRMED LIVE 2026-09-23: searching "iphone" returned real current
    listings for iPhone 17, 17e, 16, 16e, Air, 18 Pro and 18 Pro Max --
    several of those (the 18-series) launched AFTER this project's own
    curated iPhone entry was written from training knowledge, which is
    exactly the failure mode a static list cannot avoid. Preferring the
    live result here means the choices offered are always whatever Amazon
    actually has TODAY, not whatever a list or a model's training cutoff
    happened to know about.

    None if fewer than _MIN_CHOICES_TO_CLARIFY distinct signatures -- the
    caller then tries _family_clarify (curated/LLM) as the fallback for a
    thin live result, e.g. "raspberry pi": 1 real board + 1 accessory.
    """
    groups = _group_by_signature(relevant, known_brands)
    if len(groups) < _MIN_CHOICES_TO_CLARIFY:
        return None

    chips = []
    for title, _asin in groups[:8]:
        # Reuses the SAME "head before the spec dump" cut _candidate_
        # relevance's own scoring already applies to this title -- a chip
        # label should read like a catalogue entry for the same reason a
        # relevance score should be judged against one. .rstrip(...): the
        # word cut can land right after a hyphen/colon a real title used as
        # its own separator ("iPhone 17 Pro (256GB) - Titanium" at 6 words
        # -> "...(256GB) -"), leaving a dangling mark a person did not write.
        label = _clean_candidate_title(title, max_words=6).rstrip(" -,:|")
        # `query`: this chip already names the whole product, so it is run
        # as-is. `term` alone is appended to what the user typed (the
        # curated/category chips' contract), which here doubled the query:
        # "Boat speaker Buy boAt Stone 350 Bluetooth Speaker".
        chips.append({"label": label, "term": label, "query": label})

    return {"message": f"Which {query.strip().title()} do you have in mind?", "chips": chips}


def _family_lineup(query: str) -> list[str]:
    """Real, current model names for this bare family query -- the curated
    list first (free, and covers this demo's own known target brands), an
    LLM as a broader fallback for anything else. [] if neither has an
    answer -- never invented past that; the caller falls back to the plain
    candidate list when this is empty."""
    from src.resolve.matcher import squash

    sq = squash(query)
    for key, models in _CURATED_FAMILY_LINEUPS.items():
        skey = squash(key)
        if skey == sq or skey in sq or sq in skey:
            return models

    from src.intelligence.gemini import any_api_key, generate_json

    if not any_api_key():
        return []
    try:
        parsed = generate_json(_FAMILY_LINEUP_SYSTEM_PROMPT, f"Product family: {query}")
        models = parsed.get("models")
        if not isinstance(models, list):
            return []
        return [m.strip() for m in models if isinstance(m, str) and m.strip()][:6]
    except Exception:  # noqa: BLE001 -- a bad/unavailable LLM must never break /api/resolve
        return []


def _family_clarify(query: str) -> Optional[dict]:
    """{"message", "chips"} in the SAME shape /api/resolve's existing
    bare-brand clarify already returns, or None if _family_lineup has
    nothing to offer (curated miss AND no/failed LLM) -- the caller then
    falls back to the plain candidate list, so a family with no known
    lineup is never left with an empty response.

    Each chip's `term` is the model name with the query's own words
    stripped off the front ('Raspberry Pi 5' under query 'raspberry pi'
    becomes the chip term '5'), matching how the EXISTING bare-brand clarify
    chips work (term 'mobile' appended to 'samsung') -- the frontend appends
    `term` to whatever the user already typed, so the re-search reads
    'raspberry pi 5', not a doubled 'raspberry pi raspberry pi 5'. `label`
    keeps the full name, since that is what a person should actually read.
    """
    models = _family_lineup(query)
    if len(models) < 2:
        return None

    q_stripped = query.strip()
    chips = []
    for m in models[:6]:
        term = m[len(q_stripped):].strip() if m.lower().startswith(q_stripped.lower()) else m
        chips.append({"label": m, "term": term or m})

    return {"message": f"Which {q_stripped.title()} do you have in mind?", "chips": chips}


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
    from src.intelligence import topicality
    from src.intelligence.relevance import REASON_LABELS

    labels = {**REASON_LABELS, topicality.REASON: topicality.REASON_LABEL}
    counts = result.get("excluded_irrelevant_by_reason") or {}
    return [
        {"reason": r, "label": labels.get(r, r), "n": n}
        for r, n in sorted(counts.items(), key=lambda kv: -kv[1])
    ]


# Sponsorship transparency: the TWO independent signals behind f3, laid out
# side by side rather than collapsed into f3's single share.
#
#   video_sponsored        YouTube's creator-ticked paid-promotion flag.
#   sponsorship_disclosure what the creator actually SAID, lifted from the
#                          transcript with a quote and a timestamp.
#
# Comparing them is the point -- see transcript_evidence.py's own docstring:
# the flag under-reports, and a creator who discloses aloud is behaving more
# honestly than one who neither ticks nor says. The two disagree in both
# directions, and each direction means something different to a reader:
# ticked-but-never-said is a disclosure the viewer never hears, and
# said-but-never-ticked is one YouTube's own flag misses.
#
# GATED AT F3_SRC_MIN -- THE FACTOR'S OWN BAR, NOT A LOOSER ONE INVENTED HERE.
# f3 refuses to report a share below 10 resolved units because a share's
# resolution is 1/n (three comments under one sponsored video would read
# 0.000, the factor's most extreme value, off three units). A panel that
# announced "100% of videos sponsored" off a single video while the factor
# itself abstained would be making exactly the claim f3 declined to make.
# Individual `items` ARE still listed below that bar: a quote with a
# timestamp is a checkable fact about ONE video, not a rate.
#
# `unknown` is a real matrix cell, not padding. A video whose flag never
# resolved is not a video we know to be unsponsored, and folding the two
# together would report absence of evidence as evidence of absence -- the
# same distinction credible_subset already keeps (see its docstring).
def _sponsorship_transparency(units) -> dict:
    from src.collect.youtube_video_meta import load_video_cache, video_id_from_url
    from src.trust.constants import F3_SRC_MIN

    videos: dict[str, dict] = {}
    n_resolved = 0          # youtube comment units carrying a resolved flag
    n_comments = 0
    n_comments_sponsored = 0

    for u in units:
        src = getattr(u, "source", None)
        if src not in ("youtube", "youtube_transcript"):
            continue
        vid = video_id_from_url(getattr(u, "source_url", None))
        if not vid:
            continue
        v = videos.setdefault(vid, {"declared": None, "spoken": None, "n_comments": 0})

        flag = getattr(u, "video_sponsored", None)
        if flag is not None:
            v["declared"] = bool(flag)

        if src == "youtube":
            v["n_comments"] += 1
            n_comments += 1
            if flag is not None:
                n_resolved += 1
                if flag:
                    n_comments_sponsored += 1
        else:
            disclosure = getattr(u, "sponsorship_disclosure", None)
            if disclosure:
                v["spoken"] = disclosure

    if not videos:
        return {"status": "no_youtube", "videos_total": 0, "videos_declared": 0,
                "videos_spoken": 0, "matrix": None, "comments_total": 0,
                "comments_under_sponsored": 0, "items": []}

    # Titles, channels, and a flag fallback for videos whose units never
    # carried one -- the meta cache is the same file f3's flag came from
    # originally, so this fills gaps rather than introducing a second source.
    meta = load_video_cache()
    for vid, v in videos.items():
        rec = meta.get(vid) or {}
        v["title"] = rec.get("title")
        v["channel"] = rec.get("channel_title")
        if v["declared"] is None and rec.get("has_paid_product_placement") is not None:
            v["declared"] = bool(rec["has_paid_product_placement"])

    matrix = {"both": 0, "declared_only": 0, "spoken_only": 0,
              "neither": 0, "unknown": 0}
    for v in videos.values():
        declared, spoken = v["declared"], v["spoken"] is not None
        if declared and spoken:
            matrix["both"] += 1
        elif declared:
            matrix["declared_only"] += 1
        elif spoken:
            matrix["spoken_only"] += 1
        elif declared is False:
            matrix["neither"] += 1
        else:
            matrix["unknown"] += 1

    # Only videos carrying SOME sponsorship signal are worth listing; the
    # rest would be a directory of every video collected. Ordered by what a
    # reader most needs to see first: a disclosure they were never told
    # about, then one YouTube's flag missed, then the fully transparent case.
    rank = {"declared_only": 0, "spoken_only": 1, "both": 2}
    items = []
    for vid, v in videos.items():
        spoken = v["spoken"]
        if not v["declared"] and not spoken:
            continue
        kind = ("both" if v["declared"] and spoken
                else "declared_only" if v["declared"] else "spoken_only")
        url = f"https://www.youtube.com/watch?v={vid}"
        start = (spoken or {}).get("start")
        items.append({
            "video_id": vid,
            "title": v["title"],
            "channel": v["channel"],
            "url": url,
            "kind": kind,
            "declared": bool(v["declared"]),
            "spoken": spoken,
            # Deep-links to the second the creator says it, so the quote is
            # checkable in one click rather than taken on trust.
            "quote_url": f"{url}&t={int(start)}s" if start is not None else None,
            "n_comments": v["n_comments"],
        })
    items.sort(key=lambda i: (rank[i["kind"]], -i["n_comments"]))

    gated = n_resolved >= F3_SRC_MIN
    return {
        "status": "ok" if gated else "below_gate",
        "videos_total": len(videos),
        "videos_declared": sum(1 for v in videos.values() if v["declared"]),
        "videos_spoken": sum(1 for v in videos.values() if v["spoken"]),
        "matrix": matrix if gated else None,
        "comments_total": n_comments,
        "comments_under_sponsored": n_comments_sponsored if gated else None,
        "n_resolved_units": n_resolved,
        "min_units_for_rates": F3_SRC_MIN,
        "items": items,
    }


# Arrival over time, PER SOURCE and never pooled into one burst claim.
#
# f5's own docstring is emphatic about why (see f5_temporal_consistency):
# sources do not occupy the same window -- Amazon accumulates from launch
# over years, YouTube comments cluster around whenever a review video went
# up -- and pooling leaves a gap in the middle that burstiness reads as a
# campaign. diagnose_f5 measured pooled burstiness at 0.581 against 0.319
# (Amazon alone) and 0.396 (YouTube alone), exceeding the mean of its own
# sources in 39 of 46 products. A timeline that stacked every source into
# one series and let a reader infer a spike from it would re-manufacture
# exactly that artefact in the UI, one layer above where it was removed.
# So the per-source split is carried here and the frontend renders it as
# separate series, never as a single pooled curve.
#
# Built on the CREDIBLE subset, the same set the score and the sentiment
# panels are built on, so a reader counting bars arrives at the same
# evidence base the number came from.
def _timeline(units, F) -> dict:
    from collections import Counter, defaultdict
    from datetime import timezone

    stamped = [u for u in F.credible_subset(units)
               if getattr(u, "timestamp", None) is not None]
    if len(stamped) < 2:
        return {"available": False, "bucket": None, "buckets": [],
                "span_days": None, "n_units": len(stamped)}

    times = sorted(u.timestamp.astimezone(timezone.utc) for u in stamped)
    span_days = (times[-1] - times[0]).total_seconds() / 86400.0

    # One bucket rule, chosen off the real span rather than a fixed calendar
    # unit: a decade of Amazon reviews in weekly buckets is 500 bars of noise,
    # and three weeks of launch comments in monthly buckets is one bar.
    if span_days > 730:
        bucket = "quarter"
    elif span_days > 180:
        bucket = "month"
    else:
        bucket = "week"

    def key(ts):
        if bucket == "quarter":
            return f"{ts.year}-Q{(ts.month - 1) // 3 + 1}"
        if bucket == "month":
            return f"{ts.year}-{ts.month:02d}"
        iso = ts.isocalendar()
        return f"{iso[0]}-W{iso[1]:02d}"

    per_bucket: dict = defaultdict(
        lambda: {"total": 0, "per_source": Counter(), "sentiment": Counter()})
    for u in stamped:
        ts = u.timestamp.astimezone(timezone.utc)
        b = per_bucket[key(ts)]
        b["total"] += 1
        b["per_source"][u.source] += 1
        label = getattr(u, "sentiment_label", None)
        if label:
            b["sentiment"][label] += 1

    buckets = [
        {"start": k, "total": v["total"],
         "per_source": dict(v["per_source"]), "sentiment": dict(v["sentiment"])}
        for k, v in sorted(per_bucket.items())
    ]
    return {"available": True, "bucket": bucket, "buckets": buckets,
            "span_days": round(span_days, 1), "n_units": len(stamped)}


# The two statistics f5 is actually built from, surfaced per source instead
# of collapsed into its single combined value.
#
# EVERY NUMBER HERE COMES FROM factors.py, NOT FROM ARITHMETIC RESTATED HERE.
# f5_penalty's own docstring records what happened the last time this formula
# existed in more than one place: "when the spike denominator changed here it
# was what made two of them silently start measuring a formula that no longer
# existed". A panel is a third caller, and gets the same treatment -- it calls
# burstiness/spike_excess/f5_penalty rather than reimplementing any of them.
#
# GATED PER SOURCE AT F5_SRC_MIN, the factor's own bar. A source below it
# reports nulls, not a number the factor itself would refuse to compute.
def _burst_breakdown(units, F) -> dict:
    from collections import defaultdict

    from src.trust.constants import F5_SPIKE_WINDOW_DAYS, F5_SRC_MIN

    by_source: dict = defaultdict(list)
    for u in F.credible_subset(units):
        if getattr(u, "timestamp", None) is not None:
            by_source[u.source].append(u)

    out = []
    for source, subset in sorted(by_source.items()):
        stamps = [u.timestamp for u in subset]
        gated = len(subset) >= F5_SRC_MIN
        out.append({
            "source": source,
            "n": len(subset),
            "measured": gated,
            "burstiness": F.burstiness(stamps) if gated else None,
            "spike_excess": F.spike_excess(stamps) if gated else None,
            "penalty": F.f5_penalty(stamps) if gated else None,
        })
    return {"window_days": F5_SPIKE_WINDOW_DAYS, "min_units": F5_SRC_MIN,
            "per_source": out}


# When each source was last actually collected, read from the collection
# cache's own status table -- the same record get_or_refresh consults to
# decide whether to re-collect, so the panel cannot disagree with what the
# pipeline did.
#
# FAIL-SOFT TO available: False, NEVER TO A GUESS. The cache is Postgres and
# every read in collection_cache.py is already wrapped for the case where it
# is unreachable (see that module's docstring); a dashboard that printed
# "collected just now" because it could not reach the table would be
# inventing the one fact this panel exists to report.
def _collection_freshness(product_id: str) -> dict:
    from datetime import datetime, timezone

    from src.trust.constants import LIVE_CACHE_TTL_S

    try:
        from src.db.collection_cache import SessionLocal, init_db
        from src.db.models import CollectionStatusRecord

        init_db()
        session = SessionLocal()
        try:
            rows = (session.query(CollectionStatusRecord)
                    .filter(CollectionStatusRecord.product_id == product_id)
                    .all())
            now = datetime.now(timezone.utc)
            sources = [
                {"source": r.source,
                 "collected_at": r.collected_at.isoformat(),
                 "age_s": int((now - r.collected_at).total_seconds())}
                for r in rows
            ]
        finally:
            session.close()
    except Exception:  # noqa: BLE001 -- see this function's own docstring
        return {"available": False, "sources": [], "ttl_s": LIVE_CACHE_TTL_S}

    sources.sort(key=lambda s: s["source"])
    return {"available": bool(sources), "sources": sources,
            "ttl_s": LIVE_CACHE_TTL_S}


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


def _evidence_quality_summary(units, result: dict, F, aspects: list[dict],
                              title: str = "") -> dict:
    """
    The one-panel answer to "how much of this evidence actually counts, and
    at what". Every number here is read from work already done elsewhere in
    the pipeline (credible_subset, informativeness.apply_informativeness,
    f4) -- `aspects` is _product_payload's own already-computed
    _aspect_breakdown result, passed in rather than recomputed, so this
    function costs nothing extra on top of what the payload already builds.

    `aspect_coverage_total` is the size of THIS PRODUCT'S taxonomy
    (src.intelligence.aspect_taxonomy.detect_category(title)), not a fixed
    8 -- a phone's total is its own 7 phone aspects, not the earbuds count.

    DELIBERATELY DESCRIPTIVE, NOT PRESCRIPTIVE: none of these numbers feed
    the Trust Score. n_useful_evidence in particular is NOT f6 -- f6 stays
    on f6_evidence_sufficiency (baseline) until E5 validates the
    informativeness-weighted variant (factors.f6_evidence_sufficiency_
    weighted, src/eval/e18_informativeness_ablation.py). This panel explains
    the evidence; it does not yet change how it's scored.
    """
    from collections import Counter

    from src.intelligence.aspect_taxonomy import detect_category, taxonomy_for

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
        "aspect_coverage_total": len(taxonomy_for(detect_category(title))),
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
    # failure BEFORE anything was computed and found a real result.
    #
    # UPDATED 2026-09-27 to the CURRENT figures, which this note had not
    # followed since the 2026-09-09 weight refit and 2026-09-13 f1 fix (it
    # still said rho = +0.34). Every number below is read from, and must
    # stay in step with:
    #   data/eval/e5_annotation.json    composite + per-factor rho, alpha
    #   data/eval/e6_baselines.json     star rating / review count baselines
    #   data/eval/e17_paired_bootstrap.json  paired differences, refit vs f6
    # docs/methodology.md sections 5-6 are older than all three -- trust the
    # JSON. data/eval/e17_error_analysis.json predates the second study, so
    # the error analysis really is still open.
    "status": "Validated (partial)",
    "note": "An independent 60-product, 3-annotator human trustworthiness "
            "study (inter-rater agreement alpha = 0.89) found the Trust Score "
            "correlates with blind human judgement: Spearman rho = +0.42, "
            "95% CI [+0.18, +0.62], n = 58, excluding zero. The correlation "
            "comes mainly from Evidence Sufficiency (+0.71) and Temporal "
            "Consistency (+0.48). Authenticity correlated negatively (-0.42, "
            "interval excluding zero); the other three factors did not clear "
            "significance. Two baselines matter: the raw star rating a "
            "shopper already sees (+0.17) is not demonstrably worse, since "
            "the paired difference's interval touches zero, and the plain "
            "review count (+0.62) did at least as well as the Trust Score. "
            "Re-fitting the weights on this data scores higher on held-out "
            "products (+0.76), but mostly by moving weight onto Evidence "
            "Sufficiency, which alone reaches +0.71; because that factor "
            "measures how much evidence exists rather than whether it can "
            "be believed, the refit is not adopted. An earlier study was "
            "retracted on 2026-08-29 because its annotators' independence "
            "could not be verified; this repeat was checked for that exact "
            "failure before any number was computed. Still open: the "
            "per-product error analysis has not been re-run on this data, "
            "and a pre-registered held-out study (E19) has not been rated yet.",
}


def _aspect_breakdown(units, F, title: str = ""):
    """
    Per-aspect sentiment for the dashboard's Feature Sentiment Breakdown.

    CATEGORY-AWARE, added 2026-09-16: `title` is read through
    src.intelligence.aspect_taxonomy.detect_category to pick the aspect
    taxonomy this product's units are scored against -- a phone gets
    Display/Camera/Performance/..., a pair of earbuds gets Sound/ANC/Call
    Quality/..., anything the taxonomy module doesn't recognise gets its
    original fixed 8 (UNIVERSAL_ASPECTS, identical to the pre-2026-09-16
    behaviour). See that module's own docstring for the full design and
    the categories it covers. `units` must already have gone through
    absa.apply_absa with THIS SAME category's patterns -- see _assess and
    _assess_events, the only two callers of apply_absa, which both detect
    the category from the same title before scoring.

    Two modes, tried in order of how much the aspect earns:
      cross_platform -- F.per_aspect_divergence's two-source comparison,
                         when 2+ sources each clear N_SRC units for this
                         aspect. absa.py's own measured ceiling (over the
                         original fixed 8) is 33 of 330 products for ANY
                         aspect at this bar.
      aggregate       -- F.aspect_overall_distribution's single pooled
                          distribution, when the cross-platform bar isn't
                          cleared but enough total mentions exist regardless
                          of source. Available for more products, at the
                          cost of not being able to say two platforms agree.
    An aspect absent from neither means this product doesn't have enough
    credible mentions of it to say anything -- omitted, not zero-filled,
    because zero would read as "no one likes the battery" rather than
    "no one said enough about it".

    Returned sorted by total mention count, most-discussed first -- "rank
    by evidence, then show the top few" is the frontend's job (it slices
    this list), never a second taxonomy of "which aspects matter" invented
    on the frontend.

    `score` (added 2026-09-23, panel request for a flash.co-style per-aspect
    bar): round(100 * positive fraction) of the SAME pooled distribution
    already computed for ranking (`agg`) -- not a second, independently
    fabricated number, and not a product-quality rating. It is deliberately
    "% of credible mentions that were positive", the one aspect-level claim
    this evidence can actually support; the frontend's own copy must keep
    saying that plainly (see AspectScoreSection's own comment) rather than
    let a bare "92" read as "this camera scores 92/100", which would
    contradict NFR11 (a score describes the EVIDENCE, never the product --
    see this module's own header docstring and Landing.jsx's footer line).
    Present in BOTH modes, from the same `agg`, so cross_platform and
    aggregate aspects are comparable on this one number even though their
    distributions come from different pools.
    """
    from src.intelligence.aspect_taxonomy import detect_category, taxonomy_for

    credible = F.credible_subset(units)
    taxonomy = taxonomy_for(detect_category(title))
    rich = F.per_aspect_divergence(credible, taxonomy.keys())

    out = []
    for aspect, meta in taxonomy.items():
        label = meta["label"]
        # Computed regardless of mode -- cross_platform's own return carries
        # no unit count, and ranking needs one either way.
        agg = F.aspect_overall_distribution(credible, aspect)
        n_units = agg[1] if agg else 0
        score = round(100 * agg[0][0]) if agg else None
        hit = rich.get(aspect)
        if hit:
            out.append({
                "aspect": aspect, "label": label, "mode": "cross_platform",
                "distributions": {
                    src: {"positive": d[0], "neutral": d[1], "negative": d[2]}
                    for src, d in hit["distributions"].items()
                },
                "agreement": hit["agreement"],
                "n_units": n_units,
                "score": score,
            })
        elif agg:
            dist, n = agg
            out.append({
                "aspect": aspect, "label": label, "mode": "aggregate",
                "distribution": {"positive": dist[0], "neutral": dist[1],
                                  "negative": dist[2]},
                "n_units": n,
                "score": score,
            })
    out.sort(key=lambda a: -a["n_units"])
    return out


_ASSESS_CACHE: dict[tuple[str, str], tuple[float, list, dict]] = {}
# 6 hours (was 10 minutes until 2026-09-24). Past this, the next tab a user
# opens on a product page -- Specs, Research, Ask, the gallery -- re-runs
# the WHOLE assessment: every model again, and a live re-scrape too if the
# 24h collection cache (src.db.collection_cache) can't serve it. Ten minutes
# made that routine for anyone who read a page for a while. Memory is not
# the constraint: one product's units are a few hundred KB.
_ASSESS_CACHE_TTL_S = 6 * 60 * 60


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


# The Amazon.in listing the user picked for a product (from /api/resolve),
# remembered by the stream so a later re-collection (the assessment cache
# expired, or another endpoint got there first) scores the same listing
# instead of re-searching by title text.
_PICKED_ASIN: dict[tuple[str, str], str] = {}

# Which products each browser has opened: {session id: {(product_id,
# title): (monotonic time, asin)}}. _ASSESS_CACHE is shared by every visitor
# (one live collection per product, whoever asks), so "products you
# checked" and the session rank must be filtered through this, never read
# straight off the cache -- otherwise every visitor sees everyone's lookups.
# The id is the `tsid` cookie set in src.api.main.
_SESSION_VIEWS: dict[str, dict[tuple[str, str], tuple[float, Optional[str]]]] = {}


def note_view(sid: Optional[str], product_id: str, title: str,
              asin: Optional[str] = None) -> None:
    import time

    if sid:
        _SESSION_VIEWS.setdefault(sid, {})[(product_id, title)] = (time.monotonic(), asin)


def session_entries(sid: Optional[str]):
    """[(product_id, title, units, result, asin)] still in _ASSESS_CACHE and
    opened by this session. `sid=None` (the CLI and unit tests, which have
    no browser) means every cached product."""
    import time

    now = time.monotonic()
    views = None if sid is None else _SESSION_VIEWS.get(sid, {})
    out = []
    for (pid, title), (stamp, units, result) in list(_ASSESS_CACHE.items()):
        if now - stamp > _ASSESS_CACHE_TTL_S:
            continue
        if views is not None and (pid, title) not in views:
            continue
        asin = (views or {}).get((pid, title), (0, None))[1] or _PICKED_ASIN.get((pid, title))
        out.append((pid, title, units, result, asin))
    return out


def _assess(product_id: str, title: str, brand: Optional[str] = None,
            asin: Optional[str] = None):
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
    from src.trust import score_v2
    import demo as D

    clock = _StageClock()
    if asin:
        _PICKED_ASIN[(product_id, title)] = asin
    asin = asin or _PICKED_ASIN.get((product_id, title))
    units, video_meta = D.collect_live_units(product_id, title, brand, asin=asin)
    clock.lap("collect")
    if not units:
        raise HTTPException(404, f"No evidence for product {product_id}")
    sentiment_mod.apply_sentiment(units)
    clock.lap("sentiment")
    credibility.apply_credibility(units)
    heuristic_fabrication.apply_heuristic_fabrication(units)
    # No-op unless TRUTHIFIED_TRUST_MODEL=v2 (src/trust/score_v2.py): marks
    # off-topic threads before the relevance filter, which never overwrites.
    score_v2.prepare_units(units, title)
    relevance.apply_relevance_filter(units)
    # Reporting only -- feeds the Evidence Quality panel
    # (_evidence_quality_summary), never f6 itself. See factors.
    # f6_evidence_sufficiency_weighted's own docstring for why production
    # scoring stays on baseline f6 until E5 validates the weighted one.
    informativeness.apply_informativeness(units)
    sponsorship.apply_sponsorship(units, cache=video_meta)
    # Populates aspect_polarities, which per-aspect f4 (FR22) reads --
    # against THIS product's own category taxonomy (src.intelligence.
    # aspect_taxonomy), not a fixed set: an earbuds review is scored for
    # ANC/call quality, a phone review for camera/display, and so on.
    from src.intelligence.aspect_taxonomy import detect_category, patterns_for

    absa.apply_absa(units, patterns=patterns_for(detect_category(title)))
    clock.lap("analysis")
    result = score_v2.score_units(units)
    clock.lap("scoring")
    _cache_put(product_id, title, units, result)
    _TIMING_LOG.info("assess (non-stream) %s %r: %s", product_id, title, clock.summary())
    return units, result


_ASIN_FROM_REVIEWS_URL_RE = re.compile(r"/product-reviews/([A-Z0-9]{10})")


def _matched_asin(units) -> Optional[str]:
    """The ASIN of whichever Amazon.in listing `_assess`'s own collection
    already matched, recovered from a unit's `source_url`
    (".../product-reviews/<ASIN>") rather than searching Amazon.in again --
    shared by _product_specs (Details tab) and _amazon_spec_answer (chat's
    abstain-fallback) so neither pays for a second live search."""
    for u in units:
        if getattr(u, "source", None) == "amazon" and getattr(u, "source_url", None):
            m = _ASIN_FROM_REVIEWS_URL_RE.search(u.source_url)
            if m:
                return m.group(1)
    return None


def _amazon_spec_details(asin: str) -> dict:
    """Live-or-cached spec sheet for `asin` -- the one fetch-and-cache path
    _product_specs and _amazon_spec_answer both go through, so a Details
    tab open and a chat question about the same product never trigger two
    independent live fetches of the same listing."""
    from src.collect import amazon_specs_cache
    from src.collect.amazon_in_opencli import fetch_product_details

    details = amazon_specs_cache.get_cached(asin)
    if details is None:
        details = fetch_product_details(asin)
        amazon_specs_cache.put_cached(asin, details)
    return details


def _product_specs(title: str, units, allow_ai: bool = True) -> dict:
    """
    Full product details for the Details tab -- deliberately NOT the /ask
    RAG chat's job (that route stays evidence-only, see src/rag/retrieve.py's
    own docstring on why abstention there is a real answer, not a gap to
    paper over). This is a separate, always-attempted view: live from the
    matched Amazon.in listing's own spec table when one exists, a clearly-
    labelled Gemini general-knowledge sheet otherwise (a category Amazon.in
    doesn't carry a table for, or no Amazon.in listing matched this product
    at all). There is no "insufficient evidence" outcome here by design --
    these were never claims meant to withstand being quoted the way a chat
    answer is.

    EXTENDED 2026-09-15 with a web step between the two: when the listing
    has no spec table, src.collect.web_specs tries GSMArena's key specs (for
    a phone) and the best spec page a web search finds (for anything).
    `sources` names every site a sheet came from, with a link.

    REORDERED 2026-09-16 for phones specifically, requested directly after
    a phone still showed its Amazon.in listing instead of GSMArena: "take
    from gsm arena for all the mobile phones, use this only". For a phone,
    web_specs.fetch_fallback_specs (which now fetches GSMArena's real page,
    not just a search snippet -- see that module's docstring) runs BEFORE
    the Amazon.in listing check, not after. Amazon.in is still tried if
    GSMArena has nothing for this phone -- "use this only" is about
    preferring GSMArena, not about producing no specs at all when it's
    unavailable. Every other category is unchanged: Amazon.in first.
    """
    from src.collect.web_specs import fetch_fallback_specs, is_phone_title

    def try_amazon():
        asin = _matched_asin(units)
        if not asin:
            return None
        details = _amazon_spec_details(asin)
        if not details.get("available"):
            return None
        return {"available": True, "source": "amazon_live",
                "groups": details["groups"], "about": details.get("about") or [],
                "sources": [{"name": "Amazon.in", "url": details.get("source_url")}],
                "reason": None}

    def try_web():
        web = fetch_fallback_specs(title)
        if not web.get("available"):
            return None
        return {"available": True, "source": web["source"], "groups": web["groups"],
                "about": [], "sources": web["sources"], "reason": None}

    order = (try_web, try_amazon) if is_phone_title(title) else (try_amazon, try_web)
    for attempt in order:
        result = attempt()
        if result:
            return result

    if not allow_ai:
        return {"available": False, "source": None, "groups": [], "about": [], "sources": [],
                "reason": "No spec sheet found."}

    from src.intelligence.product_specs import generate_full_specs

    parts = title.strip().split()
    brand = parts[0] if parts else None
    spec = generate_full_specs(title, brand)
    return {"available": spec["available"], "source": "ai_generated_unverified",
            "groups": spec.get("groups") or [], "about": [], "sources": [],
            "reason": spec.get("reason")}


def _chat_spec_sheet(title: str, units) -> Optional[dict]:
    """
    The spec material the chatbot cites as [S#]: the same sources as
    _product_specs, IN THE SAME ORDER (phones try GSMArena via
    web_specs.fetch_fallback_specs before the Amazon.in listing -- see that
    function's own 2026-09-16 docstring update), minus the AI general-
    knowledge sheet -- the chat model already answers from general
    knowledge itself (and flags it), so a second model's guesses would only
    get cited as if they were a source. `label` names the source in the
    prompt, `chip` in the UI. None when neither had a sheet.
    """
    from src.collect.web_specs import fetch_fallback_specs, is_phone_title

    def try_amazon():
        asin = _matched_asin(units)
        if not asin:
            return None
        try:
            details = _amazon_spec_details(asin)
        except Exception:  # noqa: BLE001 -- no listing costs the specs, not the reply
            return None
        if not details.get("available"):
            return None
        return {**details, "source": "amazon_listing",
                "label": "the Amazon.in listing", "chip": "Amazon.in listing"}

    def try_web():
        web = fetch_fallback_specs(title)
        if not web.get("available"):
            return None
        names = [s["name"] for s in web.get("sources") or []]
        return {**web, "label": f"{' and '.join(names) or 'the web'} (found by web search)",
                "chip": " · ".join(names) or "Web search"}

    order = (try_web, try_amazon) if is_phone_title(title) else (try_amazon, try_web)
    for attempt in order:
        result = attempt()
        if result:
            return result
    return None


# Minimum length for a substring (rather than exact) token match in
# _token_match below -- long enough that "charge"/"charging" or
# "connect"/"connectivity" match, short enough to stay meaningful; shorter
# tokens ("usb", "led") only match exactly, so they don't collide with an
# unrelated token that merely contains them as a substring.
_SUBSTRING_MATCH_MIN_LEN = 4


def _token_match(a: str, b: str) -> bool:
    if a == b:
        return True
    if len(a) >= _SUBSTRING_MATCH_MIN_LEN and len(b) >= _SUBSTRING_MATCH_MIN_LEN:
        return a in b or b in a
    return False


# src.rag.retrieve.tokenise's own stopword list is tuned for REVIEW text,
# where a word like "make" can carry real meaning ("what make is this").
# Amazon spec/marketing copy is a different register -- confirmed live:
# "Will this make me more popular at parties?" matched a "Beast Mode: Make
# your mark..." bullet on the single shared word "make", a false positive
# no reasonable reading of that question intends. A small, separate
# blocklist (not a change to retrieve.tokenise's list, which real review
# retrieval already depends on) rather than a score threshold, because
# raising the threshold instead would also drop a real, correct match seen
# in the same test pass: "...does it support fast charging?" against an
# about-bullet that only shares the single word "charging".
_SPEC_MATCH_EXTRA_STOPWORDS = frozenset({
    "make", "made", "makes", "making", "get", "gets", "getting",
    "give", "gives", "keep", "keeps",
})


def _spec_tokenise(text: str) -> list[str]:
    from src.rag.retrieve import tokenise

    return [t for t in tokenise(text) if t not in _SPEC_MATCH_EXTRA_STOPWORDS]


def _amazon_spec_answer(units, question: str) -> Optional[dict]:
    """
    Best-effort answer to a CHAT question from the real Amazon.in listing
    spec table (the same one _product_specs/the Details tab use), offered
    ALONGSIDE product_specs.generate_spec_answer's Gemini guess when /ask
    abstains -- never in place of it, and never in place of the
    evidence-grounded answer above both. See src/api/routers/chat.py's own
    docstring on why /ask carries both: real retailer data when it happens
    to cover the question is more trustworthy than a general-knowledge
    guess, but it does not always cover the question, so the guess stays.

    Matching is deliberately simple and deterministic (token overlap over
    each spec label/value and each "about this item" bullet, via
    _spec_tokenise -- src.rag.retrieve.tokenise's own stopword list plus a
    small extra one tuned for marketing copy, see _spec_tokenise's own
    docstring) -- not a second embedding index for a handful of short
    strings.

    Returns None -- not an "unavailable" dict -- when there's no matched
    Amazon.in listing, its spec table isn't available, or nothing in it
    shares a real token with the question; the caller simply omits the
    field rather than rendering an empty card.
    """
    asin = _matched_asin(units)
    if not asin:
        return None
    details = _amazon_spec_details(asin)
    if not details.get("available"):
        return None

    qtokens = set(_spec_tokenise(question))
    if not qtokens:
        return None

    def score(text: str) -> int:
        ttokens = _spec_tokenise(text)
        return sum(1 for qt in qtokens for tt in ttokens if _token_match(qt, tt))

    candidates = []
    for g in details["groups"]:
        for item in g["items"]:
            s = score(item["label"])
            if s > 0:
                candidates.append((s, g["name"], item["label"], item["value"]))
    for bullet in details.get("about") or []:
        s = score(bullet)
        if s > 0:
            candidates.append((s, "About this item", None, bullet))

    if not candidates:
        return None
    candidates.sort(key=lambda c: -c[0])
    items = [{"group": g, "label": l, "value": v} for _, g, l, v in candidates[:3]]
    return {"available": True, "items": items, "source": "amazon_listing", "asin": asin}


def _product_score(units, result: dict, aspects, title: str) -> dict:
    """The Product Score -- never fetches, never calls an LLM.

    The flash.co-style verdict (src.intelligence.verdict) when one is cached
    for this evidence; otherwise the old fixed-weight formula
    (src.intelligence.product_score) with `method: "formula"`, which the
    page shows until the verdict is ready (see GET .../product-score)."""
    from src.collect.expert_reviews import cached_expert_reviews
    from src.intelligence import verdict as V
    from src.intelligence.product_score import compute_product_score

    experts = cached_expert_reviews(title)
    v = V.cached_verdict(title, units, experts)
    if v and v.get("available"):
        return v
    formula = compute_product_score(units, result, aspects, experts=experts)
    return {**formula, "method": "formula",
            "verdict_reason": (v or {}).get("reason") or V.failure_reason(title, units, experts)}


def _verdict_specs(title: str, units) -> Optional[dict]:
    """_product_specs without its last step: the verdict only scores from a
    real spec sheet, never the AI-generated one."""
    spec = _product_specs(title, units, allow_ai=False)
    return spec if spec.get("available") else None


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
    if result.get("trust_model") == "v2":
        # v2 carries its own effective weights (gate x quality weight); the
        # gate has no additive share, so f6 shows a value and no weight.
        weights = dict(result.get("weights_used") or {})
    else:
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

    aspects = _aspect_breakdown(units, F, title)
    evidence_quality = _evidence_quality_summary(units, result, F, aspects, title)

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
            # The two sponsorship signals f3 collapses into one share,
            # kept apart here -- see _sponsorship_transparency.
            "sponsorship": _sponsorship_transparency(units),
            # Arrival over time and its two f5 statistics, per source --
            # see _timeline on why neither is ever pooled into one series.
            "timeline": _timeline(units, F),
            "burst": _burst_breakdown(units, F),
            "freshness": _collection_freshness(product_id),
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
            "aspects_caveat": _aspect_caveat(),
            "aspects_caveat_short": ASPECT_CAVEAT_SHORT,
            "evidence_quality": evidence_quality,
            # EXPERIMENTAL, display-only -- "how good is it", beside the
            # Trust Score's "can the reviews be believed", never inside it.
            # Uses expert ratings only if they're already cached (no network
            # here); the background prefetch fills them in, and
            # GET /api/product/{id}/product-score recomputes once it has.
            "product_score": _product_score(units, result, aspects, title),
            "verdict": verdict,
            "verdict_note": VERDICT_NOTE.get(verdict) if verdict else None,
            "validation": VALIDATION if verdict else None,
        }


def _sample_quote(units: list) -> Optional[str]:
    """One short review from a source that just finished, for the live
    progress view's "so far" card -- the first one long enough to say
    something and short enough to read at a glance, never invented."""
    for u in units:
        text = " ".join((u.text or "").split())
        if 40 <= len(text) <= 220:
            return text if len(text) <= 140 else text[:137].rstrip() + "…"
    return None


def _sse(payload: dict) -> str:
    import json

    return f"data: {json.dumps(payload)}\n\n"


def _assess_events(product_id: str, title: str, asin: Optional[str] = None):
    """
    Generator behind GET /api/product/{id}/assess-stream. `asin` -- forwarded
    to amazon_in_live.ensure_amazon_in_collected only (see its own docstring)
    when the caller already resolved this product to one specific Amazon.in
    listing; every other source (reddit, youtube) has no such notion and is
    unaffected. Same steps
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

    CACHED RESULT FIRST (changed 2026-09-26)
        When _ASSESS_CACHE already holds this product's result (the same one
        every other endpoint serves), the stream sends it straight away as
        the "complete" event instead of re-running the pipeline. Measured
        before: every page reload, tab restore or shared link re-ran
        sentiment + analysis + scoring, ~80 s, for a result computed
        minutes earlier. The cache's own TTL (_ASSESS_CACHE_TTL_S) still
        decides when a product is checked again from scratch.
    """
    if asin:
        _PICKED_ASIN[(product_id, title)] = asin
    cached = _cache_get(product_id, title)
    if cached is not None:
        units, result = cached
        yield _sse({"stage": "complete", "cached": True,
                    "result": _product_payload(product_id, title, units, result)})
        return

    from concurrent.futures import ThreadPoolExecutor

    from src.collect import amazon_in_live, reddit_live, youtube_live
    from src.db.collection_cache import get_or_refresh
    from src.intelligence import (absa, credibility, heuristic_fabrication,
                                   informativeness, relevance, sponsorship)
    from src.intelligence import sentiment as sentiment_mod
    from src.trust import score_v2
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

    clock = _StageClock()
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
        for stage, source_key, ensure_fn, extra_kwargs in (
            ("reddit", "reddit", reddit_live.ensure_reddit_collected, {}),
            ("amazon_in", "amazon", amazon_in_live.ensure_amazon_in_collected, {"asin": asin}),
        ):
            yield _sse({"stage": stage, "status": "collecting"})
            new_units = get_or_refresh(product_id, source_key,
                lambda ensure_fn=ensure_fn, extra_kwargs=extra_kwargs:
                    ensure_fn(product_id, title, brand, **extra_kwargs))
            units.extend(new_units)
            elapsed = clock.lap(stage)
            yield (_sse({"stage": stage, "status": "done", "n": len(new_units), "elapsed_s": elapsed,
                         "sample": _sample_quote(new_units)})
                   if new_units else _sse({"stage": stage, "status": "unavailable", "elapsed_s": elapsed}))

        youtube_units = youtube_future.result()
        # Only the time YouTube kept us waiting AFTER Reddit + Amazon.in --
        # it ran alongside them.
        elapsed = clock.lap("youtube_wait")

    video_meta = _youtube_video_meta.get("value", {})
    units.extend(youtube_units)
    yield (_sse({"stage": "youtube", "status": "done", "n": len(youtube_units), "elapsed_s": elapsed,
                 "sample": _sample_quote(youtube_units)})
           if youtube_units else _sse({"stage": "youtube", "status": "unavailable", "elapsed_s": elapsed}))

    # The creators' own spoken reviews -- the same step, and the same helper,
    # demo.collect_live_units runs, so the stream and GET /api/product/{id}
    # score a product from the same sources. Its own log line only: it is
    # part of YouTube, so the progress rows don't gain a step.
    yield _sse({"stage": "transcripts", "status": "running"})
    transcript_units = D.collect_transcript_units(product_id, youtube_units, video_meta)
    units.extend(transcript_units)
    yield _sse({"stage": "transcripts", "status": "done", "n": len(transcript_units),
                "elapsed_s": clock.lap("transcripts")})

    units = D._dedup_by_text(units)
    if not units:
        yield _sse({"stage": "error",
                    "detail": f"No evidence for product {product_id}"})
        return

    yield _sse({"stage": "sentiment", "status": "running"})
    sentiment_mod.apply_sentiment(units)
    from collections import Counter

    split = Counter(u.sentiment_label for u in units if u.sentiment_label)
    yield _sse({"stage": "sentiment", "status": "done", "elapsed_s": clock.lap("sentiment"),
                "split": {k: split.get(k, 0) for k in ("positive", "neutral", "negative")}})

    yield _sse({"stage": "analysis", "status": "running"})
    credibility.apply_credibility(units)
    heuristic_fabrication.apply_heuristic_fabrication(units)
    # No-op unless TRUTHIFIED_TRUST_MODEL=v2 (src/trust/score_v2.py): marks
    # off-topic threads before the relevance filter, which never overwrites.
    score_v2.prepare_units(units, title)
    relevance.apply_relevance_filter(units)
    informativeness.apply_informativeness(units)
    sponsorship.apply_sponsorship(units, cache=video_meta)
    from src.intelligence.aspect_taxonomy import detect_category, patterns_for

    absa.apply_absa(units, patterns=patterns_for(detect_category(title)))
    from src.trust.factors import credible_subset

    yield _sse({"stage": "analysis", "status": "done", "elapsed_s": clock.lap("analysis"),
                "n_total": len(units), "n_credible": len(credible_subset(units))})

    yield _sse({"stage": "scoring", "status": "running"})
    result = score_v2.score_units(units)
    yield _sse({"stage": "scoring", "status": "done", "elapsed_s": clock.lap("scoring")})

    _cache_put(product_id, title, units, result)
    payload = _product_payload(product_id, title, units, result)
    clock.lap("payload")
    # Expert reviews for the Product Score, looked up in the background from
    # here on -- see src.api.research.prefetch_experts. Only for a scored
    # product: a refused one has no Product Score to feed.
    if not result.get("refused"):
        from src.api.research import prefetch_experts

        prefetch_experts(title)
    _TIMING_LOG.info("assess %s %r: %s", product_id, title, clock.summary())
    yield _sse({"stage": "complete", "result": payload})


