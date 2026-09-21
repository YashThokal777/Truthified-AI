"""
Heuristic, label-free fabrication signal for f1 -- built from patterns
observable directly in this corpus, with no borrowed training data and no
domain-transfer question to fail.

WHY THIS EXISTS, AND WHY NOT MORE FEATURES ON fake_detect.py's APPROACH
    fake_detect.py's supervised detector is disabled (F1_ENABLED = False):
    trained on Ott et al.'s hotel-review deception, it scores 0.905 ROC-AUC
    in-domain and did not transfer to this corpus. That finding used to rest
    on 100 LLM-produced labels, flagged there as provisional. It no longer
    does: three real human annotators finished the specified hand-check
    (data/annotation/f1_validation_{a,b,c}_updated.*, 90.7% pairwise
    agreement -- a reliable construct), and scoring against their real
    labels gives precision 0.375, recall 0.097 -- the detector misses over
    90% of what genuinely reads as fabricated. More lexical/stylometric
    features on THAT model cannot fix a training-domain mismatch this
    severe; the training signal itself (hotel-review deception) does not
    describe what a fabricated electronics review looks like.

    This module asks a different, narrower kind of question instead -- not
    "does this text READ as fake" (needs a model of what fake reads like,
    i.e. labels this project does not have), but "did something about how
    this review arrived, or what it says, look like it was NOT one
    independent customer's honest account" -- which is directly observable
    in the corpus itself, the same reasoning duplicate_signal.py already
    applies to text.

FIVE SIGNALS, MAX-COMBINED
    Each signal returns a [0, 1] suspicion score for a unit, or None when it
    does not apply. A unit that no signal touches gets fabrication_prob =
    None -- "absence of evidence of fabrication is not evidence of
    fabrication" is factors.credible_subset's own rule for the ML detector,
    and it applies identically here: a None-scored unit is KEPT, not
    treated as confirmed clean.

    Combined as max(available sub-scores), not a mean or a trained
    combiner -- a documented rule, consistent with duplicate_signal.py's
    own Cluster.severity and this project's stated preference throughout
    for a rule it can explain over a model it cannot. Max, not mean, so one
    strong signal (a confirmed cross-account duplicate) is not diluted by
    signals that simply do not apply to this unit.

WHY duplicate_signal.py IS CALLED, NOT MODIFIED
    That module's own docstring is explicit: "Not a replacement for f1, not
    wired into compute_trust_score... a standalone corpus-level report."
    That reasoning is sound on its own terms -- cluster membership alone is
    real evidence but not, by itself, a claim about ONE unit's fabrication
    probability the way this module's combined score is. Rather than
    reopen that module's contract, this one calls find_clusters() unchanged
    and treats cluster severity as ONE input among four, clearly relabelled
    as this module's own combined signal, not duplicate_signal.py's.

WHY signal (b), RATING-VS-SENTIMENT MISMATCH, IS AMAZON-ONLY
    `rating` is None for Reddit and YouTube units (schema.py's own comment).
    Only the EXTREME ends count -- a 5-star review with negative sentiment,
    or a 1-star with positive -- because a 4-star with mildly negative
    sentiment is completely ordinary and must not fire.

WHY signal (c), TEMPLATED/GENERIC LANGUAGE, IS DELIBERATELY NARROW
    The riskiest of the four. fake_detect.py's own docstring already
    documents the trap: regexing for "sponsorship language" over f3's
    corpus flagged 47% of units, because affiliate boilerplate is near-
    universal, not evidence of anything. A genuinely happy customer writing
    "Great product, fast delivery, highly recommend" is common AND honest,
    and a naive "sounds generic" classifier would condemn exactly that
    population. This signal fires only when a review clears a minimum
    length (so a short review is never penalised for being short) AND is
    built almost entirely from a small fixed set of stock phrases AND
    carries none of the grounded-detail markers (a number, a comparison, a
    named defect, a timeline) the human annotators were given as their own
    test for "reads like real use" (F1_VALIDATION_HANDOUT.md) -- reused
    here as a cheap heuristic rather than invented separately.

WHY signal (d), TIMING BURST, IS NOT factors.burstiness()
    burstiness() measures whether a WHOLE PRODUCT's arrival pattern is
    bursty, relative to a Poisson null, and f5's own docstring is explicit
    that a low value never accuses a specific unit -- "real review arrival
    is genuinely bursty." This signal is different in kind: it asks whether
    THIS UNIT sits inside an unusually dense cluster of arrivals from
    DIFFERENT accounts, for the SAME product, relative to that product's
    OWN typical pace -- a ratio against the product's own baseline, not an
    absolute threshold, so a naturally high-velocity bestseller is not
    penalised for being popular.

    AMAZON-ONLY, confirmed necessary rather than assumed: applied across
    all sources it flagged 36 of 121 units (30%) on a real product during
    this module's own manual verification pass -- every one a genuine,
    detailed YouTube comment, simply because many different viewers
    commented within hours of each other, which is what a popular VIDEO
    looks like, not a coordinated review campaign. YouTube comment arrival
    tracks when people watched, not when they bought. See
    _timing_burst_scores's own docstring for the full account.

WHY signal (e), NEW ACCOUNT + NO GROUNDED DETAIL, IS REDDIT/YOUTUBE ONLY
    AND NOT "new account" ALONE
    Added 2026-08-21 once `account_age_days` actually existed to check
    (src/collect/author_profiles.py) -- Amazon carries no account-age
    concept in this pipeline, so this signal is structurally absent there,
    the same per-source asymmetry credibility.py's own f2 rubric already
    has. It deliberately does NOT fire on "new account" by itself: most
    real accounts were new once, and condemning that population outright
    would be the exact "sounds generic, therefore suspicious" trap signal
    (c)'s own docstring already names for a cruder version of this idea.
    It fires only on the intersection of THREE things: an account younger
    than ACCOUNT_AGE_SUSPICIOUS_DAYS, a review that clears the same minimum
    length signal (c) requires (brevity alone is never penalised), and text
    carrying NONE of the grounded-detail markers _SPECIFIC_RE already
    checks for signal (c) -- reusing that one definition of "reads like
    real use" rather than inventing a second that could quietly disagree
    with the first.

TRUST EXEMPTIONS -- SCOPED TO WHICH SIGNAL, NOT A BLANKET PASS
    Added 2026-08-21. Amazon verified-purchase and Reddit accounts with
    TRUST_EXEMPT_KARMA_MIN+ karma are exempted from signals (b), (c) and
    (e) -- the ones most prone to false-positive risk and easiest for a
    genuinely honest, established reviewer to trip by accident.

    They are DELIBERATELY NOT exempted from (a) cross-account duplicate
    clustering or (d) timing burst. Both "Verified Purchase" and Reddit
    karma are themselves gameable BY DESIGN of real fraud -- buying the
    item cheaply (sometimes reimbursed off-platform) specifically to earn
    the badge before posting a scripted review, or farming/renting an aged,
    karma-heavy account specifically because karma is used downstream as a
    trust signal, are both documented patterns in exactly the population a
    blanket exemption would protect. A cluster of "verified" purchasers all
    posting near-identical text is not LESS suspicious for being verified --
    it describes a resourced campaign that bought real units specifically
    to defeat a check like this one, which is a reason to keep checking
    harder there, not to stop. See _is_trust_exempt's own docstring for the
    exact mechanics.

VALIDATION BEFORE ENABLING -- see HEURISTIC_F1_ENABLED
    --self-test: synthetic known-answer cases, one per signal, modelled on
    duplicate_signal.py's own _self_test. --validate: cross-checks against
    the real human labels in data/annotation/f1_validation_{a,b,c}.csv --
    the same 100-row study that replaced the LLM estimate for fake_detect.py.
    Only run this module against the live corpus AFTER both have been run
    and the result recorded -- see HEURISTIC_F1_ENABLED's own comment.

RUN IT
    python -m src.intelligence.heuristic_fabrication --self-test
    python -m src.intelligence.heuristic_fabrication --validate
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Optional, Sequence

import numpy as np

from src.intelligence.duplicate_signal import find_clusters
from src.intelligence.label_model import ABSTAIN, VOTE_CLEAN, VOTE_FIRED

# Switched on 2026-08-20: --self-test (9/9 synthetic known-answer checks)
# and --validate (partial real-human cross-check, signal (c) only -- see
# data/annotation/heuristic_fabrication_provenance.md for both results and
# the honest limitations) have both run and the finding is recorded. Do not
# flip this speculatively -- fabrication_prob sets credible-subset
# membership and omega for f2/f4/f5/f6, not just f1.
HEURISTIC_F1_ENABLED = True


# ---------------------------------------------------------- a. duplicate clusters

def _duplicate_cluster_scores(units: Sequence) -> dict[int, float]:
    """{id(unit): severity} for every unit duplicate_signal.find_clusters
    places in a cluster, unmodified. Keyed on id(unit) -- OpinionUnit
    carries no id field of its own, and this only needs to track membership
    across ONE in-memory list, the same pattern src/api/main.py's
    _product_payload already uses (`set(map(id, credible_subset(units)))`)."""
    rows = [{"id": id(u), "text": u.text, "author_hash": u.author_hash,
             "product_id": u.product_id, "text_hash": None} for u in units]
    clusters = find_clusters(rows)
    out: dict[int, float] = {}
    for c in clusters:
        for uid in c.unit_ids:
            out[uid] = max(out.get(uid, 0.0), c.severity)
    return out


# --------------------------------------------------- b. rating/sentiment mismatch

def _rating_sentiment_mismatch_vote(unit) -> tuple:
    """
    (vote, score). vote is one of label_model.VOTE_FIRED / VOTE_CLEAN /
    ABSTAIN (None) -- see that module's docstring on why the three-way
    distinction is load-bearing for the label-model combiner (COMBINER_
    LABEL_MODEL below): ABSTAIN means this signal could not run on this
    unit at all (no rating, or sentiment not yet scored), which is not the
    same claim as VOTE_CLEAN, "it ran and the rating/sentiment agreed."
    max() never needed this distinction -- it treats both as "contributes
    nothing" -- which is exactly why max() cannot use a clean vote as
    evidence and the label model can.
    """
    rating = getattr(unit, "rating", None)
    label = getattr(unit, "sentiment_label", None)
    if rating is None or label is None:
        return ABSTAIN, None
    if (rating >= 5.0 and label == "negative") or (rating <= 1.0 and label == "positive"):
        return VOTE_FIRED, 0.7
    return VOTE_CLEAN, None


def _rating_sentiment_mismatch(unit) -> Optional[float]:
    """Extreme rating against opposite sentiment. See module docstring on
    why this is Amazon-only and why only the extreme ends fire. Score half
    of _rating_sentiment_mismatch_vote -- kept as its own function because
    max()'s combiner (the default; see HEURISTIC_COMBINER) only ever
    wanted the score, and every existing caller of this exact name should
    keep working unchanged."""
    return _rating_sentiment_mismatch_vote(unit)[1]


# --------------------------------------------------- c. templated/generic language

# Fixed e-commerce-transaction boilerplate -- delivery, price, purchase
# satisfaction. Hand-picked, not learned.
_TRANSACTION_PHRASES = (
    "value for money", "good value", "great value", "worth the money",
    "highly recommend", "highly recommended", "would recommend",
    "fast delivery", "quick delivery", "on time delivery", "as described",
    "as expected", "five stars", "money well spent", "happy with",
    "satisfied with", "must buy", "go for it", "totally satisfied",
)

# GENERATED, not hand-picked one at a time: every {adjective} {attribute}
# pairing -- catches "amazing sound powerful bass excellent battery" as the
# stacked-attribute pattern it is, not as three phrases someone had to
# anticipate individually. Confirmed live against the real human-labelled
# "does not read like real use" rows (data/annotation/f1_validation_*):
# hand-picked transaction phrases alone flagged 0/37 of them, because the
# genuine fabrication-reading examples in that bucket are almost entirely
# THIS shape -- generic adjective stacked on a generic product attribute,
# nothing about how the reviewer actually used the thing -- not delivery/
# price boilerplate. Product/category nouns (phone, headphones, charger,
# ...) are deliberately excluded from _ATTRIBUTES: praising the PRODUCT
# generically ("great product") is covered by _TRANSACTION_PHRASES; this
# list is what an attribute-stacking review stacks, not what it's about.
_GENERIC_ADJECTIVES = ("great", "good", "nice", "amazing", "awesome",
                       "excellent", "best", "super", "powerful", "solid",
                       "perfect", "wonderful", "fantastic")
_ATTRIBUTES = ("sound", "bass", "battery", "quality", "build", "design",
              "performance", "look", "feel", "material", "price")
_ATTRIBUTE_PHRASES = tuple(f"{a} {n}" for a in _GENERIC_ADJECTIVES for n in _ATTRIBUTES)

_GENERIC_RE = re.compile("|".join(
    re.escape(p) for p in _TRANSACTION_PHRASES + _ATTRIBUTE_PHRASES))

# A number, a comparison, or a personal-experience marker -- the same "only
# someone who used it would write this" test given to the human annotators
# (F1_VALIDATION_HANDOUT.md), reused as a cheap specificity check. Any hit
# clears the review outright, regardless of how much generic phrasing it
# also contains.
_SPECIFIC_RE = re.compile(
    r"\d"
    r"|\b(than|compared|unlike|versus|vs\.?|instead of|switched from)\b"
    r"|\b(my|the) (old|previous|last) \w+"
    r"|\bafter \w+ (day|week|month|year)s?\b",
    re.IGNORECASE,
)

MIN_BOILERPLATE_CHARS = 60    # a short review is never penalised for being short
MIN_GENERIC_COVERAGE = 0.35   # generic-phrase characters / total characters


def _templated_language_vote(unit) -> tuple:
    """
    (vote, score). ABSTAIN only when the review is too short to judge
    either way (MIN_BOILERPLATE_CHARS) -- brevity alone must never be read
    as either suspicious or reassuring, same rule the score-only version
    always followed. Everything long enough to judge gets a real vote:
    VOTE_CLEAN when it carries a grounded-detail marker OR simply doesn't
    clear the generic-coverage bar (both are the signal actively looking
    and NOT finding the pattern it's built to catch), VOTE_FIRED when
    generic coverage clears MIN_GENERIC_COVERAGE.
    """
    text = (unit.text or "").strip()
    if len(text) < MIN_BOILERPLATE_CHARS:
        return ABSTAIN, None
    if _SPECIFIC_RE.search(text):
        return VOTE_CLEAN, None
    covered = sum(len(m.group(0)) for m in _GENERIC_RE.finditer(text.lower()))
    coverage = covered / len(text)
    if coverage < MIN_GENERIC_COVERAGE:
        return VOTE_CLEAN, None
    return VOTE_FIRED, round(min(0.6, 0.3 + 0.3 * coverage), 3)


def _templated_language_score(unit) -> Optional[float]:
    return _templated_language_vote(unit)[1]


# --------------------------------------------------------------- d. timing burst

BURST_WINDOW_HOURS = 24.0
MIN_BURST_AUTHORS = 3          # distinct accounts inside the window to count as coordinated
BURST_DENSITY_RATIO_MIN = 3.0  # observed density vs. the product's own average


def _timing_burst_votes(units: Sequence) -> dict:
    """
    {id(unit): (vote, score)} for units inside an unusually dense,
    cross-account arrival cluster for their own product -- see module
    docstring for why this is a ratio against the PRODUCT'S OWN pace, not
    an absolute cutoff. A unit ABSTAINS (is simply absent from the
    returned dict) unless it is Amazon-sourced, carries a real (non-
    inherited) timestamp, AND belongs to a product with at least 5 such
    eligible units to compare against -- outside that population this
    signal has no basis to say anything, clean or suspicious. Every unit
    that DOES clear that bar gets a real vote: VOTE_CLEAN when its local
    window density stays under BURST_DENSITY_RATIO_MIN, VOTE_FIRED when it
    doesn't.

    AMAZON-ONLY. Confirmed live 2026-08-20 on IN-BOAT-RKZ255PRO: applied
    across all sources, this flagged 36 of 121 units (30%) -- every single
    one a genuine, detailed YouTube comment ("I've been using this over 1.5
    years and it's really good", "I bought this at 1499 at launch"), simply
    because dozens of different viewers happened to comment within hours of
    each other. That is what a popular VIDEO looks like, not a coordinated
    review campaign -- YouTube comment arrival tracks when people watched
    the video, not when they bought the product, so it clusters constantly
    for reasons with nothing to do with fabrication. Amazon's `rating` is
    already Amazon-only for the identical reason (schema.py); this signal
    follows the same asymmetry rather than inventing a separate threshold
    per source that would need its own live check to trust. Units with no
    timestamp, or an INHERITED one (schema.py's timestamp_inherited -- e.g.
    a whole Reddit thread sharing its post's time), are excluded either way:
    an inherited timestamp is not a real arrival event and would
    manufacture a burst that is really one thread.
    """
    by_product: dict[str, list] = defaultdict(list)
    for u in units:
        if (u.source == "amazon" and u.timestamp is not None
                and not getattr(u, "timestamp_inherited", False)):
            by_product[u.product_id].append(u)

    out: dict = {}
    for prod_units in by_product.values():
        if len(prod_units) < 5:
            continue
        times = np.array([u.timestamp.timestamp() for u in prod_units], dtype=float)
        order = np.argsort(times)
        sorted_units = [prod_units[i] for i in order]
        sorted_times = times[order]
        span_hours = (sorted_times[-1] - sorted_times[0]) / 3600.0
        if span_hours <= 0:
            continue
        expected_per_window = len(prod_units) * (BURST_WINDOW_HOURS / span_hours)
        if expected_per_window <= 0:
            continue

        window_s = BURST_WINDOW_HOURS * 3600.0
        for i, u in enumerate(sorted_units):
            lo, hi = sorted_times[i] - window_s / 2, sorted_times[i] + window_s / 2
            in_window = [sorted_units[j] for j, t in enumerate(sorted_times) if lo <= t <= hi]
            if len({v.author_hash for v in in_window}) < MIN_BURST_AUTHORS:
                out[id(u)] = (VOTE_CLEAN, None)
                continue
            ratio = len(in_window) / expected_per_window
            if ratio < BURST_DENSITY_RATIO_MIN:
                out[id(u)] = (VOTE_CLEAN, None)
                continue
            # Each unit is the outer loop's `u` exactly once (one window
            # per unit, centred on its own timestamp), so there is no
            # earlier vote for this id to merge with here.
            score = round(min(0.75, 0.4 + 0.1 * (ratio - BURST_DENSITY_RATIO_MIN)), 3)
            out[id(u)] = (VOTE_FIRED, score)
    return out


def _timing_burst_scores(units: Sequence) -> dict:
    """{id(unit): score}, VOTE_FIRED units only -- the shape max()'s
    combiner (HEURISTIC_COMBINER == "max") already expects. See
    _timing_burst_votes for the full three-way version the label-model
    combiner uses."""
    return {uid: score for uid, (vote, score) in _timing_burst_votes(units).items()
            if vote == VOTE_FIRED}


# ------------------------------------------------- e. new account, no grounded detail

# First-pass estimate, not derived from a measurement -- there is no labelled
# data here to tune it against (see this signal's own note in --validate).
# Two weeks: long enough that a genuine curious first-time poster who signs
# up specifically to ask about or praise one product isn't caught on day one
# alone, short enough that it still names something distinctively different
# about a THROWAWAY account used once for a coordinated push, not "any
# account younger than a year" -- most real accounts are younger than a year
# at some point and that would flag a huge, ordinary population.
ACCOUNT_AGE_SUSPICIOUS_DAYS = 14


def _new_account_no_detail_score(unit) -> Optional[float]:
    """
    Reddit + YouTube only -- `account_age_days` is never set for Amazon
    units (schema.py; Amazon has no account-age concept here), so this
    signal simply never fires for that source, the same graceful per-source
    absence every other signal in this module already has.

    Deliberately NOT "new account" alone -- most real accounts were new
    once, and flagging that population outright would condemn ordinary
    first-time posters, exactly the trap signal (c)'s own docstring already
    names for a bare "sounds generic" rule. This fires only on the
    INTERSECTION: an account younger than ACCOUNT_AGE_SUSPICIOUS_DAYS whose
    review ALSO clears a minimum length (so brevity alone is never
    penalised, same MIN_BOILERPLATE_CHARS signal (c) uses) AND carries NONE
    of the grounded-detail markers _SPECIFIC_RE already checks for signal
    (c) -- a number, a comparison, a named defect, a timeline. Reusing that
    check rather than a second one: one definition of "reads like real use"
    in this module, not two that could quietly disagree.

    Scored lower than a confirmed cross-account duplicate (which is close to
    unambiguous) -- a brand-new account's first post genuinely lacking
    detail is real, if weaker, evidence, not proof: plenty of honest first
    reviews are short on specifics too.
    """
    return _new_account_no_detail_vote(unit)[1]


def _new_account_no_detail_vote(unit) -> tuple:
    """
    (vote, score). ABSTAIN when the precondition this signal is ABOUT
    doesn't hold at all -- no account-age concept for this source, or the
    account isn't new -- this signal has nothing to say about an
    established account, not a clean bill of health for one. Also ABSTAIN
    when the account is new but the review is too short to judge (brevity
    is never itself evidence). VOTE_CLEAN when it's new, long enough, AND
    carries a grounded-detail marker: that combination is real, if modest,
    evidence the account is genuine despite being new. VOTE_FIRED on the
    intersection this signal is built to catch.
    """
    age = getattr(unit, "account_age_days", None)
    if age is None or age >= ACCOUNT_AGE_SUSPICIOUS_DAYS:
        return ABSTAIN, None
    text = (unit.text or "").strip()
    if len(text) < MIN_BOILERPLATE_CHARS:
        return ABSTAIN, None
    if _SPECIFIC_RE.search(text):
        return VOTE_CLEAN, None
    return VOTE_FIRED, 0.5


# ---------------------------------------------------------- trust exemptions

# Meaningfully above a throwaway/new account, well below CAP_KARMA (10,000,
# credibility.py) where that signal itself saturates. A deliberate choice,
# not derived from a measurement -- there is no labelled data to tune it
# against, the same honest limitation ACCOUNT_AGE_SUSPICIOUS_DAYS already
# carries.
TRUST_EXEMPT_KARMA_MIN = 450


def _is_trust_exempt(unit) -> bool:
    """
    True when a unit carries a strong independent trust signal that exempts
    it from signals (b), (c) and (e) -- see the module docstring's TRUST
    EXEMPTIONS section for which signals this does and does not cover, and
    why (a) and (d) are never exempted regardless of this function's
    answer. YouTube carries neither an equivalent signal in this pipeline
    nor an exemption -- this only ever returns True for Amazon or Reddit.
    """
    if unit.source == "amazon" and getattr(unit, "verified_purchase", None):
        return True
    if unit.source == "reddit":
        karma = getattr(unit, "author_karma", None)
        if karma is not None and karma >= TRUST_EXEMPT_KARMA_MIN:
            return True
    return False


# ------------------------------------------------------------------ combiner

# "max" (the default and only combiner --self-test/--validate have ever
# measured against the live corpus) or "dawid_skene" (src/intelligence/
# label_model.py, opt-in). See _collect_votes and apply_heuristic_
# fabrication's own docstrings for what changes when this flips.
HEURISTIC_COMBINER = "max"

# Below this many units, EM has too little to estimate five confusion
# matrices from and the label-model path silently falls back to max()
# rather than return a fit built on noise -- the same "decline rather than
# guess" instinct compute_trust_score's own N_MIN applies to the whole
# assessment, applied here to one combiner's inputs specifically.
MIN_UNITS_FOR_LABEL_MODEL = 20


def _collect_votes(units: Sequence) -> list[tuple]:
    """
    (unit, [vote_a, vote_b, vote_c, vote_d, vote_e], [score_a, ..., score_e])
    for every unit -- the one place all five signals' votes AND scores are
    gathered together, so `apply_heuristic_fabrication` can hand the SAME
    votes to either combiner and never let them see two different views of
    the evidence. Signal (a) never abstains (duplicate clustering runs
    unconditionally over the whole batch); a trust-exempt unit (see
    _is_trust_exempt) gets ABSTAIN, not VOTE_CLEAN, for (b)/(c)/(e) --
    exemption means this signal deliberately did not look, which is not
    the same claim as looking and finding nothing.
    """
    dup_scores = _duplicate_cluster_scores(units)
    burst_votes = _timing_burst_votes(units)

    rows = []
    for u in units:
        exempt = _is_trust_exempt(u)
        a_score = dup_scores.get(id(u))
        a_vote = VOTE_FIRED if a_score is not None else VOTE_CLEAN
        b_vote, b_score = (ABSTAIN, None) if exempt else _rating_sentiment_mismatch_vote(u)
        c_vote, c_score = (ABSTAIN, None) if exempt else _templated_language_vote(u)
        d_vote, d_score = burst_votes.get(id(u), (ABSTAIN, None))
        e_vote, e_score = (ABSTAIN, None) if exempt else _new_account_no_detail_vote(u)
        rows.append((u,
                     [a_vote, b_vote, c_vote, d_vote, e_vote],
                     [a_score, b_score, c_score, d_score, e_score]))
    return rows


def apply_heuristic_fabrication(units: Sequence) -> int:
    """
    Fill fabrication_prob on units that do not already have one, from the
    five label-free signals above. Gated by HEURISTIC_F1_ENABLED.

    COMBINER IS SELECTABLE (HEURISTIC_COMBINER), NOT HARD-CODED TO max()
    ANY MORE. max() can only ever ADD suspicion: a signal that ran and
    found nothing contributes exactly as much as a signal that never ran
    at all -- nothing -- so it has no way to treat "five signals checked
    this unit and all cleared it" as better evidence than "no signal could
    examine it". "dawid_skene" (src/intelligence/label_model.py) can, by
    modelling each signal as a fallible judge and weighing a clean vote by
    how reliable that judge has shown itself to be on THIS batch. See that
    module's own docstring for the full argument and self-test.

    "dawid_skene" fits FRESH on the units passed in, every call -- there is
    no persisted, cross-assessment model, the same "nothing survives
    between requests" rule this project applies everywhere else (see
    src/api/main.py's module docstring). That is an honest trade-off, not
    a shortcut: reliability estimates are local to one product's evidence,
    not a single global constant the way DEFAULT_WEIGHTS is. Below
    MIN_UNITS_FOR_LABEL_MODEL it falls back to max() rather than fit EM on
    too little to trust.

    A trust-exempt unit (see _is_trust_exempt) is ABSTAIN on signals (b),
    (c) and (e) -- (a) and (d) still run for every unit regardless, see
    the module docstring's TRUST EXEMPTIONS section for why.

    Same contract as fake_detect.apply_fabrication: existing values are
    never overwritten, and this returns how many units were newly scored
    (only units at least one signal actually observed -- the rest are left
    at fabrication_prob=None, kept rather than assumed clean).
    """
    if not HEURISTIC_F1_ENABLED:
        return 0
    todo = [u for u in units if getattr(u, "fabrication_prob", None) is None
            and getattr(u, "text", None)]
    if not todo:
        return 0

    rows = _collect_votes(todo)

    if HEURISTIC_COMBINER == "dawid_skene" and len(todo) >= MIN_UNITS_FOR_LABEL_MODEL:
        from src.intelligence.label_model import fit as fit_label_model

        votes_matrix = [votes for _, votes, _ in rows]
        try:
            out = fit_label_model(votes_matrix)
        except RuntimeError:
            # _assert_class_orientation's refusal (see label_model.py) --
            # this batch's votes converged inverted. Fall back to max()
            # rather than ship a fabrication score that reads backwards.
            pass
        else:
            n = 0
            for (u, votes, _), p in zip(rows, out["posteriors"]):
                if any(v is not None for v in votes):
                    u.fabrication_prob = round(float(p), 4)
                    n += 1
            return n

    n = 0
    for u, votes, scores in rows:
        fired = [s for s in scores if s is not None]
        if fired:
            u.fabrication_prob = max(fired)
            n += 1
        elif any(v == VOTE_CLEAN for v in votes):
            # EXAMINED AND CLEARED -> phi = 0.0, not None. FIXED 2026-09-06.
            #
            # Until now this branch only ran when a signal FIRED, so a unit
            # every signal had looked at and cleared was left at None and
            # dropped from f1's average entirely. f1 therefore averaged phi
            # over the flagged units ALONE, which is not what it is specified
            # to compute: Eq. 5 of the paper (and this project's own
            # docs/methodology.md 3.1) define f1 over the whole examined unit
            # set. Measured effect of the old behaviour: across the 65-product
            # corpus, every product where f1 existed at all scored between
            # 0.184 and 0.416 -- no product could ever look authentic, because
            # the clean evidence was never in the denominator. That is very
            # likely what produced f1's counter-intuitive negative correlation
            # with human judgement (rho = -0.398, Table VI).
            #
            # A cleared unit is genuinely different from an unexamined one,
            # which is why only VOTE_CLEAN qualifies here: if every signal
            # ABSTAINED, phi stays None and the unit stays out of f1, since
            # "no signal could look at this" is still not evidence of
            # authenticity. That is the same distinction _collect_votes
            # already draws, now actually honoured by the max() combiner --
            # the "dawid_skene" branch above has always honoured it.
            u.fabrication_prob = 0.0
            n += 1
    return n


# ------------------------------------------------------------------- self-test

def _self_test() -> None:
    """Synthetic, known-answer check -- one planted case per signal, plus
    the specific false-positive traps each signal's own design has to
    survive. Modelled on duplicate_signal.py's own _self_test."""
    from datetime import datetime, timedelta, timezone

    from src.preprocess.schema import OpinionUnit

    def unit(text, author_hash, product_id="P1", rating=None,
             sentiment_label=None, ts=None, inherited=False, source="amazon",
             account_age_days=None, verified_purchase=None, author_karma=None):
        return OpinionUnit(
            text=text, source=source,
            timestamp=ts or datetime(2026, 1, 1, tzinfo=timezone.utc),
            author_hash=author_hash, rating=rating, product_id=product_id,
            sentiment_label=sentiment_label, timestamp_inherited=inherited,
            account_age_days=account_age_days,
            verified_purchase=verified_purchase, author_karma=author_karma,
        )

    ok = True

    def check(name, condition):
        nonlocal ok
        status = "OK" if condition else "FAIL"
        if not condition:
            ok = False
        print(f"  {status}: {name}")

    # (a) cross-account duplicate cluster -- three accounts, same product,
    # near-identical text. Also one genuine independent review that must
    # NOT be swept in.
    template = ("This charger heats up a lot during fast charging but "
                "otherwise works fine for daily use on my phone")
    dup_units = [unit(template, f"authA{i}", product_id="PDUP") for i in range(3)]
    genuine_unit = unit(
        "Screen cracked after a two-foot drop on day three, support was "
        "slow to respond but eventually replaced it under warranty.",
        "authG", product_id="PDUP")

    # (b) rating/sentiment mismatch, and the ordinary case that must NOT fire.
    mismatch_unit = unit("Terrible, broke immediately, waste of money.",
                         "authB1", rating=5.0, sentiment_label="negative")
    ordinary_unit = unit("Decent for the price, battery could be better.",
                        "authB2", rating=4.0, sentiment_label="negative")

    # (c) templated language, long and grounded-detail-free -- and the
    # short, honest, generic-SOUNDING review that must survive.
    templated_unit = unit(
        "Great product good quality works well as described highly "
        "recommend value for money fast delivery good product",
        "authC1")
    short_generic_unit = unit("Great product, fast delivery, highly recommend.",
                             "authC2")
    grounded_unit = unit(
        "Great product, way better than the 500rs one I used to own, "
        "arrived after 3 days and works well so far.",
        "authC3")

    # (d) timing burst -- 4 distinct accounts within a tight 2-hour window,
    # against a baseline of ordinary units spread across months for the
    # same product, so the product's own average pace is genuinely slow.
    # Text is deliberately VARIED (not "template + counter") across both
    # groups -- a template differing by one digit is a near-duplicate by
    # construction (confirmed live: two such strings score Jaccard 0.95),
    # which would let signal (a) fire and mask whether (d) is actually the
    # one doing the work.
    base = datetime(2026, 3, 1, tzinfo=timezone.utc)
    burst_texts = [
        "Solid build, does the job for daily commuting.",
        "Pairs quickly and the mic is clear on calls.",
        "Comfortable for long sessions, no complaints so far.",
        "Bass is punchy without drowning out the vocals.",
    ]
    burst_units = [unit(t, f"authD{i}", product_id="PBURST",
                        ts=base + timedelta(minutes=15 * i))
                   for i, t in enumerate(burst_texts)]
    baseline_texts = [
        "Still going strong after regular use, no issues yet.",
        "Battery holds up fine, a bit heavy for travel though.",
        "Works as expected, nothing special but does the job.",
        "Happy so far, replaced an older pair that stopped charging.",
    ]
    baseline_units = [
        unit(t, f"authE{i}", product_id="PBURST", ts=base + timedelta(days=20 * i))
        for i, t in enumerate(baseline_texts, start=1)
    ]

    # REGRESSION for a real false positive found live 2026-08-20: the exact
    # same tight-window, many-distinct-accounts SHAPE as the Amazon burst
    # above, but source="youtube" -- must NOT fire. Confirmed live on
    # IN-BOAT-RKZ255PRO that applying this signal to YouTube flagged 36/121
    # genuine, detailed comments simply because many viewers commented near
    # a video's popular moment. See _timing_burst_scores's own docstring.
    yt_burst_texts = [
        "I've had this for over a year and the battery still holds up great.",
        "Bought mine at launch and it's been solid through daily gym use.",
        "The mic quality on calls is way better than I expected honestly.",
        "Switched from a wired pair and this is a huge upgrade for gaming.",
    ]
    youtube_burst_units = [
        unit(t, f"authYT{i}", product_id="PYT", source="youtube",
             ts=base + timedelta(minutes=15 * i))
        for i, t in enumerate(yt_burst_texts)
    ]

    # (e) new account + no grounded detail, and the three ways it must NOT
    # fire: an old account with the identical text, a new account whose
    # text DOES carry a grounded detail, and a new account whose text is
    # too short to judge at all.
    # Deliberately DIFFERENT text between these two, not the same text under
    # two authors -- identical text under two accounts is exactly signal
    # (a)'s cross-account-duplicate case (correctly flagged regardless of
    # account age), which would confound this test rather than isolate the
    # age gate. Confirmed live: the first draft of this test reused one
    # string for both and the "old account" case failed for the RIGHT
    # reason under the WRONG signal.
    new_account_vague = unit(
        "This is such a great purchase, everything about it feels premium "
        "and I am really happy I decided to get one for myself finally",
        "authNew1", source="reddit", account_age_days=3)
    old_account_vague = unit(
        "Such a wonderful thing to own, it feels so nice in every way and "
        "I am genuinely glad I finally went ahead and bought this for me",
        "authOld1", source="reddit", account_age_days=1200)
    new_account_grounded = unit(
        "Ordered this after my 3-year-old pair finally died, arrived in 2 "
        "days and the fit is noticeably better than the old model.",
        "authNew2", source="reddit", account_age_days=3)
    new_account_short = unit("Love it so far!", "authNew3", source="youtube",
                             account_age_days=1)

    # Trust exemptions -- scoped, not blanket. A verified purchase or a
    # karma-rich Reddit account must be shielded from the false-positive-
    # prone signals (b/c/e) but MUST NOT be shielded from (a), the
    # duplicate-cluster signal -- that is the one a "buy-verified-then-post"
    # campaign specifically relies on nobody checking. See module docstring
    # TRUST EXEMPTIONS section.
    # Different wording for the two mismatch cases, AND different again
    # from mismatch_unit above -- identical text to any other unit here
    # would cluster them via (a) and confound whether (b) fired because of
    # the verified-purchase exemption or an unrelated duplicate match (this
    # bit verified_mismatch on the first attempt, reusing mismatch_unit's
    # exact string by accident).
    verified_mismatch = unit("Garbage quality, quit working within a day, "
                             "regret this purchase entirely.",
                             "authV1", rating=5.0, sentiment_label="negative",
                             verified_purchase=True)
    unverified_mismatch = unit("Awful, stopped working right away, total "
                               "waste of my cash.",
                               "authV2", rating=5.0, sentiment_label="negative",
                               verified_purchase=False)
    # Deliberately DIFFERENT vague text for the two karma cases -- identical
    # text here would itself cluster the two accounts together via signal
    # (a), confounding whether (e) fired because of karma or because of an
    # unrelated duplicate match (the exact mistake this module's own burst
    # tests already had to correct once).
    high_karma_vague = unit(
        "This is such a wonderful purchase and I am really happy I decided "
        "to get one for myself after thinking about it for a while",
        "authK1", source="reddit", account_age_days=3, author_karma=500)
    low_karma_vague = unit(
        "Honestly such a great buy, feeling quite pleased that I finally "
        "went for it after putting it off for so long",
        "authK2", source="reddit", account_age_days=3, author_karma=100)
    verified_dup_template = ("This charger heats up a lot during fast "
                             "charging but otherwise works fine for daily "
                             "use on my tablet")
    verified_dup_units = [
        unit(verified_dup_template, f"authVD{i}", product_id="PVDUP",
             verified_purchase=True)
        for i in range(3)
    ]

    all_units = (dup_units + [genuine_unit, mismatch_unit, ordinary_unit,
                 templated_unit, short_generic_unit, grounded_unit,
                 new_account_vague, old_account_vague,
                 new_account_grounded, new_account_short,
                 verified_mismatch, unverified_mismatch,
                 high_karma_vague, low_karma_vague]
                 + burst_units + baseline_units + youtube_burst_units
                 + verified_dup_units)

    global HEURISTIC_F1_ENABLED
    prior = HEURISTIC_F1_ENABLED
    HEURISTIC_F1_ENABLED = True
    try:
        apply_heuristic_fabrication(all_units)
    finally:
        HEURISTIC_F1_ENABLED = prior

    check("cross-account duplicate cluster flagged",
          all(u.fabrication_prob is not None and u.fabrication_prob >= 0.75
              for u in dup_units))
    check("independent genuine review NOT swept into the duplicate cluster",
          genuine_unit.fabrication_prob is None)

    check("rating/sentiment mismatch flagged", mismatch_unit.fabrication_prob is not None
          and mismatch_unit.fabrication_prob >= 0.6)
    check("ordinary mixed review NOT flagged", ordinary_unit.fabrication_prob is None)

    check("templated boilerplate flagged", templated_unit.fabrication_prob is not None
          and templated_unit.fabrication_prob >= 0.3)
    check("short generic-sounding review survives (too short to judge)",
          short_generic_unit.fabrication_prob is None)
    check("grounded review with generic phrasing survives (specific detail present)",
          grounded_unit.fabrication_prob is None)

    check("cross-account timing burst flagged",
          all(u.fabrication_prob is not None for u in burst_units))
    check("baseline slow-arrival units NOT flagged as a burst",
          all(u.fabrication_prob is None for u in baseline_units))
    check("REGRESSION: identical burst shape on YouTube NOT flagged (comment "
          "clustering tracks video popularity, not a coordinated campaign)",
          all(u.fabrication_prob is None for u in youtube_burst_units))

    check("new account (3 days) + no grounded detail flagged",
          new_account_vague.fabrication_prob is not None
          and new_account_vague.fabrication_prob >= 0.4)
    check("SAME vague text from an old account (1200 days) NOT flagged "
          "(age gate matters)", old_account_vague.fabrication_prob is None)
    check("new account WITH a grounded detail NOT flagged",
          new_account_grounded.fabrication_prob is None)
    check("new account, text too short to judge, NOT flagged",
          new_account_short.fabrication_prob is None)

    check("verified-purchase rating/sentiment mismatch is EXEMPT (b)",
          verified_mismatch.fabrication_prob is None)
    check("the SAME mismatch shape, unverified, is still flagged (control)",
          unverified_mismatch.fabrication_prob is not None)
    check("high-karma (500) vague new-Reddit-account text is EXEMPT (e)",
          high_karma_vague.fabrication_prob is None)
    check("the SAME shape at low karma (100) is still flagged (control)",
          low_karma_vague.fabrication_prob is not None)
    check("CRITICAL: verified purchases in a duplicate cluster are STILL "
          "flagged -- (a) is never exempt, or a 'buy-verified-then-post' "
          "campaign becomes invisible",
          all(u.fabrication_prob is not None and u.fabrication_prob >= 0.75
              for u in verified_dup_units))

    print("\nSELF-TEST", "PASSED" if ok else "FAILED")
    if not ok:
        raise SystemExit(1)


# ------------------------------------------------------------------- validate

def _validate() -> None:
    """
    Cross-check against the real human labels already collected for
    fake_detect.py's E9b replication (data/annotation/f1_validation_{a,b,c}.csv,
    90.7% inter-rater agreement -- see that study's own provenance note).

    HONEST ABOUT WHAT THIS DOES AND DOES NOT PROVE. That sheet was
    stratified on fake_detect.py's OLD phi bands, not on these four
    signals, and the annotator export carries text and a human label only
    -- no author_hash, rating or timestamp, so signals (a), (b) and (d)
    cannot be exercised on it; only (c), the text-only templated-language
    signal, can be checked directly this way. Reported as what it is -- a
    partial sanity check against real human judgement, not a substitute
    for a validation study designed around these specific signals.
    """
    import csv
    from pathlib import Path

    from src.preprocess.schema import OpinionUnit

    OUT_DIR = Path(__file__).resolve().parents[2] / "data" / "annotation"
    labels: dict[str, list[bool]] = defaultdict(list)
    texts: dict[str, str] = {}
    for who in ("a", "b", "c"):
        path = OUT_DIR / f"f1_validation_{who}.csv"
        if not path.exists():
            print(f"  missing {path.name} -- run the copy/convert step first.")
            return
        with path.open(encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                rid = row["row_id"]
                texts[rid] = row["text"]
                v = (row.get("reads_like_real_use_yes_no") or "").strip().lower()
                if v in ("y", "yes"):
                    labels[rid].append(True)
                elif v in ("n", "no"):
                    labels[rid].append(False)

    # majority vote per row_id; an evenly split row is excluded, same rule
    # build_f1_validation.majority_labels uses.
    majority: dict[str, bool] = {}
    for rid, votes in labels.items():
        if sum(votes) * 2 != len(votes):
            majority[rid] = sum(votes) * 2 > len(votes)

    reads_real = fabricated = 0
    flagged_real = flagged_fab = 0
    for rid, is_real in majority.items():
        text = texts.get(rid, "")
        u = OpinionUnit(text=text, source="amazon", timestamp=None,
                        author_hash="unknown", rating=None, product_id="VALIDATE")
        score = _templated_language_score(u)
        flagged = score is not None
        if is_real:
            reads_real += 1
            flagged_real += flagged
        else:
            fabricated += 1
            flagged_fab += flagged

    print("=" * 70)
    print("Templated-language signal (c) vs. real human labels")
    print("=" * 70)
    print(f"\n  {reads_real} rows humans judged 'reads like real use'; "
          f"{flagged_fab + flagged_real} of {reads_real + fabricated} total flagged")
    print(f"  flagged among 'reads like real use': {flagged_real}/{reads_real} "
          f"({flagged_real / reads_real:.1%})" if reads_real else "")
    print(f"  flagged among 'does not': {flagged_fab}/{fabricated} "
          f"({flagged_fab / fabricated:.1%})" if fabricated else "")
    print("\n  A useful signal flags the second group more than the first.")
    print("  Signals (a), (b), (d) are NOT exercised by this sheet -- it has")
    print("  no author_hash, rating or timestamp. See docstring.")


def main(argv: Optional[list[str]] = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--validate", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        _self_test()
        return 0
    if args.validate:
        _validate()
        return 0
    print("Pass --self-test or --validate.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
