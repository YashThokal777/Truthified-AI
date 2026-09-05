"""
Every tunable constant in the Trust Score, in one place.

Each value is either derived from a documented rubric, fitted from data, or
computed and verified numerically. The `HOW` comments are what an examiner will
ask about. Full derivations: docs/trust_score_spec.md.

Nothing in src/ may hardcode any of these numbers. Import from here.
"""

# --------------------------------------------------------------- reproducibility
SEED = 20260726  # HOW: fixed so identical evidence always gives identical output

# --------------------------------------------------------------- source weights
# HOW: raw_s = [(1 - M) + V + T] / 3, then rescaled to [0.5, 1.0].
#   M = monetary incentive to manipulate (1 = a positive review converts to revenue)
#   V = availability of verification signals (verified purchase, account age, karma)
#   T = traceability of author history
#
#   source                        | M    | V    | T    | raw    | lambda
#   amazon                        | 1.00 | 0.70 | 0.30 | 0.3333 | 0.500
#   youtube (comments)            | 0.70 | 0.40 | 0.50 | 0.4000 | 0.563
#   youtube_transcript, disclosed | 1.00 | 0.80 | 0.90 | 0.5667 | 0.719
#   youtube_transcript, clean     | 0.40 | 0.80 | 0.90 | 0.7667 | 0.906
#   reddit                        | 0.30 | 0.90 | 1.00 | 0.8667 | 1.000
#
# The [0.5, 1.0] floor is deliberate: Amazon supplies most of the volume and the
# richest text, so silencing it would be worse than the bias it carries.
# Quotable: one Reddit comment carries the weight of two Amazon reviews.
#
# WHY A TRANSCRIPT OUTRANKS BOTH AMAZON AND ITS OWN COMMENT SECTION
#   V = 0.80: the reviewer is on the record, on camera, under their own name --
#       far more verifiable than an anonymous marketplace account.
#   T = 0.90: a channel carries a full public history of prior reviews, which is
#       the strongest author traceability any source here offers short of Reddit
#       karma.
#   M = 0.40 when nothing indicates sponsorship. NOT lower: a creator still has
#       affiliate income and future deals riding on the relationship, so this is
#       "less incentive than a marketplace seller", never "no incentive".
#   M = 1.00 once sponsorship is disclosed -- the same ceiling Amazon carries,
#       because at that point the evidence IS commercially compensated. It still
#       counts, at 0.719; disclosure is handled by discounting, not deletion.
#
# THESE THREE NUMBERS ARE JUDGEMENT CALLS, exactly like every other row in this
# table, and the paper must say so. They are argued, documented and consistent
# with the existing rubric -- they are not measurements, and no experiment in
# this project has validated them.
LAMBDA = {
    "amazon": 0.500,
    "flipkart": 0.500,
    "youtube": 0.563,
    "youtube_transcript": 0.906,  # the CLEAN case; see LAMBDA_TRANSCRIPT_DISCLOSED
    "reddit": 1.000,
}

# Applied instead of LAMBDA["youtube_transcript"] when the creator disclosed a
# commercial relationship. Lives here rather than as a second LAMBDA key because
# it is the SAME source with a different property, and factors.source_weight is
# the one place that distinction is resolved.
LAMBDA_TRANSCRIPT_DISCLOSED = 0.719

SOURCE_RUBRIC = {  # kept for the report and for E7 sensitivity analysis
    "amazon": {"M": 1.00, "V": 0.70, "T": 0.30},
    # Flipkart scores identically to Amazon by construction: same marketplace
    # incentive to inflate (M), same purchase-linked review gate (V), same
    # opacity about ranking and paid placement (T). The rubric grades the
    # PLATFORM, not our snapshot of it -- our Flipkart export happens to be
    # missing author and timestamp, but that is a dataset limitation recorded
    # in registry.py, not a property of Flipkart, and must not be smuggled in
    # here as a lower weight.
    "flipkart": {"M": 1.00, "V": 0.70, "T": 0.30},
    "youtube": {"M": 0.70, "V": 0.40, "T": 0.50},
    # The clean case. The disclosed variant (M = 1.00) is not a separate source
    # and so has no row here; see LAMBDA_TRANSCRIPT_DISCLOSED.
    "youtube_transcript": {"M": 0.40, "V": 0.80, "T": 0.90},
    "reddit": {"M": 0.30, "V": 0.90, "T": 1.00},
}

# --------------------------------------------------------------- thresholds
TAU_FAB = 0.50    # HOW: F1-optimal on the calibration split. Credible-subset cut.
TAU_RET = 0.30    # HOW: smallest tau giving precision(genuine) >= 0.95 -> measured 0.9975
TAU_PROMO = 0.50  # UNFITTED. See below -- this is a nominal value, not a result.
TAU_RELEVANCE = 0.50  # UNFITTED, same status as TAU_PROMO -- see relevance.py's
                       # own module docstring for the honest precision/recall
                       # measured on its small developer-labelled dev set. Not
                       # F1-optimal on anything; a nominal midpoint, symmetric
                       # with TAU_FAB/TAU_PROMO, until a larger dev set justifies
                       # fitting it properly.

# TAU_FAB and TAU_RET differ because the costs differ. In scoring, wrongly
# dropping a genuine review and wrongly keeping a fake one are roughly equally
# bad. In retrieval, letting a fabricated review into the generation context is
# much worse than losing a genuine one, so we buy precision with recall.
#
# TAU_PROMO CARRIED A FALSE PROVENANCE NOTE until 2026-08-04. It read "F1-optimal
# on the 300-unit hand-labelled gold set". THAT GOLD SET DOES NOT EXIST -- the
# only sheets in data/annotation are the 60-product trust ratings and the f1
# validation set, neither of which labels promotional content. The threshold was
# never fitted, and describing an unfitted constant as F1-optimal is worse than
# leaving it undocumented, because it survives review by looking finished.
#
# It is also currently INERT: every consumer of it (factors.py, score.py) gates
# on `promo_prob is not None`, and nothing in the project computes promo_prob.
# It is kept, at a nominal 0.50, because E11 did not find that promotional
# content is absent -- it found the factor built on it is not worth its weight
# (see f3_sponsorship_independence). If f3 is ever revived this needs fitting,
# not inheriting.

# --------------------------------------------------------------- refusal gate
N_MIN = 20  # HOW: bootstrap CI width on f1 alone is 11.0 pts at N=20 and 21.0 at
            # N=10. Below 20, a single factor's interval exceeds half a score
            # band, so a point estimate would misrepresent what we know.
N_SRC = 10  # HOW: below this a 3-bin sentiment distribution is too noisy for JSD

F_MIN = 3   # Minimum factors that must be COMPUTABLE before a score is issued.
            #
            # WHY: unavailable factors are dropped and the remaining weights
            # renormalised, so the fewer factors survive, the more total weight
            # each carries. Taken to its limit this inverts the whole
            # instrument: measured 2026-07-30, the Hindware chimney had 402
            # Flipkart reviews, no timestamps and one platform, so f2/f3/f4/f5
            # were all unavailable, f6 alone was renormalised to w=1.0, and the
            # product scored **exactly 100.0 with a zero-width CI** -- a perfect
            # trust score that meant nothing except "there are a lot of
            # reviews". That is the metric this project exists to replace.
            #
            # Renormalisation is right for a missing factor or two and wrong as
            # a way to survive having almost none, so it needs a floor.
            #
            # HOW 3: f1 (placeholder) and f6 (monotonic in unit count) are
            # available for essentially every product, so 2 is the degenerate
            # floor and buys nothing. Requiring 3 means at least one factor that
            # actually measures the evidence -- f4's cross-platform divergence
            # or f5's arrival pattern -- must be present. Deliberately chosen so
            # the existing corpus is unaffected: an Amazon or YouTube product
            # clearing N_MIN always has f1+f5+f6, so this gate changes nothing
            # for the 254 scorable products and fires only on the genuinely
            # degenerate case it was written for.

# --------------------------------------------------------------- factor shape
D0 = 0.35     # HOW: JS-distance decay in f4. Gives f4 = 0.66 / 0.46 / 0.24 at
              # mild / moderate / strong disagreement. See WHY_NOT_1_MINUS_JSD.

# f4's baseline-calibration term -- see F4_BASELINE_PAIR_DISTANCE just below
# for what this corrects and F4_BASELINE_PROVENANCE.md-equivalent reasoning
# inline in that constant's own comment. Kept as a separate name from D0
# rather than folded into it: D0 is a chosen decay shape (WHY_NOT_1_MINUS_
# JSD), this is a MEASURED per-pair offset subtracted before that shape is
# applied, and conflating a design choice with a measurement in one number
# would make a future re-measurement of either one silently touch both.
F4_BASELINE_PAIR_DISTANCE = {
    # Measured 2026-08-27 on the 84 (of 111) f4-eligible products in the
    # historical amazon.com/flipkart/youtube research corpus (data/, loaded
    # via src.data.audit._load_corpus) that cleared source_direction_
    # distributions' own min_effective gate on 2+ sources.
    #
    # WHAT THIS IS CORRECTING. Even between two sources that agreed
    # PERFECTLY about a product, the platform-level selection effect alone
    # -- a purchase-gated, review-economy marketplace reads structurally
    # more positive than an open comment section -- produces a nonzero JS
    # distance. Uncorrected, f4 charges every product roughly this same
    # amount for existing on two different platforms, which is not a
    # property of the PRODUCT and should not read as disagreement about it.
    #
    #   amazon   corpus-wide direction dist: pos=0.768 neg=0.232 (n=74)
    #   flipkart corpus-wide direction dist: pos=0.775 neg=0.225 (n=10)
    #   youtube  corpus-wide direction dist: pos=0.668 neg=0.332 (n=84)
    #
    # NOT THE SAME FINDING AS THE NEUTRAL-RATE ONE ABOVE THIS (correlation
    # -0.032, a pure platform constant). Positive-share correlates across
    # the 74 matched amazon/youtube products at Pearson 0.365 (Spearman
    # rho 0.335, p=0.0035) -- real product-level signal survives, and this
    # constant does NOT remove that correlation. What it removes is the
    # mean ~0.10 GAP that sits on top of it (mean(amazon_pos - youtube_pos)
    # = 0.100, sd 0.180): confirmed live, subtracting it shifts every
    # product's f4 (median 0.684 -> 0.895 on this corpus) while preserving
    # rank order almost exactly (Spearman rho 0.98 against the uncorrected
    # values) -- this is a ceiling-effect correction, not a re-ranking.
    #
    # HONEST LIMIT: because it is a near-monotonic rescaling, this mostly
    # will NOT by itself move a Spearman-based validation figure computed
    # against human judgement -- it corrects f4's absolute VALIDITY (what a
    # given score level actually means), which is a real methodological
    # fix, but is a different claim from "explains the E6 null result".
    #
    # REDDIT IS NOT MEASURED. It postdates this corpus. Any pair naming
    # "reddit" is deliberately absent from this dict and gets baseline 0.0
    # (see _excess_distance) -- no correction, same as the uncalibrated
    # behaviour this replaces -- rather than assuming reddit's offset from
    # a source it was never measured against.
    frozenset({"amazon", "youtube"}): 0.0938,
    frozenset({"flipkart", "youtube"}): 0.1014,
}
KAPPA = 50.0  # HOW: f6 saturation. 35 / ln(2) = 50.49, so f6 = 0.5 at N_eff ~= 35
K_SHRINK = 5  # HOW: credibility pseudo-counts. An author with one observed
              # signal lands at 0.575, not 0.95.
CRED_PRIOR = 0.5  # neutral prior that credibility shrinks toward

F5_BURST_WEIGHT = 0.6  # HOW: rubric. Burstiness is the better-founded statistic
F5_SPIKE_WEIGHT = 0.4  # so it leads. Both are in the E7 +/-20% sweep.
F5_SPIKE_WINDOW_DAYS = 7.0
F5_SPIKE_DIVISOR = 3.0  # s = clip((excess - 1) / 3, 0, 1)

# THE WEIGHTS ABOVE WERE NEVER THE PROBLEM (E7, 2026-08-02). f5's spike term
# divided an observed MAXIMUM window count by the MEAN expected count, and a
# maximum over overlapping windows exceeds a mean by construction: a Poisson
# stream scored 7.70 on a statistic where 1.0 means "nothing unusual", the term
# saturated for 98.7% of sources, and the resulting flat 0.4 penalty capped f5
# at 0.6. That single miscomparison supplied 96.3% of the gap between a Poisson
# stream's f5 (0.594) and the ~1.0 it should score. Burstiness measured -0.0015
# over the same nulls, i.e. correct.
#
# The denominator is now the EXPECTED maximum under uniform arrival, so the
# term compares like with like. Retuning these constants was never required and
# they are unchanged. See factors.spike_excess.
#
# How many simulated streams estimate that expectation. 200 puts the sampling
# sd at ~1% of the value, and it is drawn from a FIXED seed and memoised on
# (n, window count), so a score is reproducible to the bit.
F5_NULL_SIMS = 200
F5_SRC_MIN = 10  # HOW: per-source gate, same value and same reason as N_SRC.

# --------------------------------------------------------------------- f3 gate
# HOW: same value and same reason as N_SRC and F5_SRC_MIN.
#
# f3 is a SHARE, so its resolution is 1/n. Ungated, a product whose entire
# YouTube presence is 3 comments on one sponsored video scores f3 = 0.000 --
# the most extreme value the factor can take, off three units of evidence.
# Measured 2026-08-04: 10 of 221 products are penalised without a gate, and 6 of
# those 10 have fewer than 10 YouTube units. Two score exactly 0.000 on 3 and 7
# units.
#
# That is the same defect f5 added F5_SRC_MIN for and the same one E9b's
# rate-1.000 products showed: a ratio computed over a handful of units is not a
# measurement of the product, it is a measurement of how little we collected.
# Below the gate f3 returns None and the score renormalises, which is the
# project's standard way of saying "not enough evidence" rather than guessing.
F3_SRC_MIN = 10

# ------------------------------------------- sentiment calibration uncertainty
# The shared logit offset the bootstrap applies to sentiment_scores.
#
# IT IS NOT SIGMA_CAL, AND USING SIGMA_CAL HERE WAS MEASURABLY WRONG.
# SIGMA_CAL = 0.68 was fitted on out-of-fold OTT RESIDUALS -- it is the
# FABRICATION model's calibration uncertainty. The sentiment model is a
# different model with its own measured calibration, and it is far better
# calibrated: E3a reports ECE 0.0117 over 17,466 units (renormalised over
# {positive, negative}, which is the same directional axis the bootstrap
# perturbs). Reusing phi's sigma for sentiment produced corpus CI widths of
# 8-17 points -- wider than the entire corpus spread of 7.7 -- which is the
# same class of error as f5's spike term: a quantity borrowed from one
# comparison and applied to another it does not describe.
#
# HOW: delta-method conversion of the measured ECE onto the logit scale.
#   dp = p(1-p) * d_logit  =>  d_logit = ECE / (p(1-p))
# The eval's decisions concentrate at high confidence; at p = 0.90 this gives
# 0.0117 / 0.09 = 0.130, and at p = 0.80 it gives 0.073. 0.13 is taken as the
# conservative end of that range -- it is the WIDER interval, and widening a
# confidence interval on an argued basis is the safe direction when the
# alternative is a number that claims more precision than was measured.
#
# NOT independently validated: ECE is an average miscalibration, and treating
# it as the sd of a systematic offset is an approximation. State it as such.
SIGMA_SENT = 0.13
                 # burstiness() computes from 5 timestamps (4 gaps), but the
                 # sd/mean ratio at n=5 has enormous variance even with the
                 # Kim & Jo finite-size correction. Below 10 a per-source
                 # burstiness estimate is noise, and admitting it would trade
                 # the pooling artefact for a small-sample one.

OMEGA_CAP_MULTIPLE = 5.0  # HOW: per-author weight cap = 5 x the median PER-UNIT
                          # weight, so no single author counts for more than five
                          # typical units. Deliberately measured against the
                          # per-unit median, not the per-author median: with only
                          # a few distinct authors the per-author median sits
                          # between them and the cap would never bind.

# --------------------------------------------------------------- weights
W_FLOOR = 0.10   # HOW: stops entropy weighting degenerating (raw range was 16x)
W_CEIL = 0.25
W6_FIXED = 0.12  # HOW: f6 is deliberately EXCLUDED from entropy weighting.
                 # Entropy weighting rewards spread; review counts vary by orders
                 # of magnitude, so f6 would take ~44% of the weight and the
                 # score would mostly measure how many reviews exist. f6 measures
                 # how much we know, not how believable it is.

# --------------------------------------------------------------- bootstrap
B_BOOT = 2000     # HOW: interval stable to +/-0.1 pt
# Shared calibration bias on the logit scale. This term is what makes the
# interval honest: independent per-unit error averages away across 140 units, a
# systematic bias does not.
#
# FITTED 2026-08-03 (E10), replacing the 0.35 placeholder. The instruction this
# constant carried -- "refit as the sd of the logit-scale residual across
# reliability-diagram bins once the detector is calibrated" -- became executable
# the moment f1's detector shipped, because before that phi was a hash and there
# were no residuals to take an sd of. Measured on 1,600 OUT-OF-FOLD Ott
# predictions (src/eval/calibrate_sigma.py):
#
#   count-weighted sd over bins   0.6806   <- this value
#   unweighted sd over bins       0.6015
#   mean residual                +0.0093   (weighted +0.0455)
#
# The mean sitting at ~0 is the part worth reading: the detector is not BIASED,
# isotonic removed that. What is left is genuine uncertainty about the mapping,
# which is precisely what this term is for -- and it is nearly twice the guess,
# so every interval the project previously printed was too narrow.
#
# Count-weighted rather than unweighted because a bin holding 43 units gives a
# residual as noisy as its sample, and an unweighted sd would let that noise set
# the width of every interval in the project.
#
# CAVEAT: measured on Ott (hotels) and applied to electronics reviews -- the
# same unvalidated transfer f1 itself carries. A fitted basis, not a validated
# one. src/eval/build_f1_validation.py is what would settle it.
SIGMA_CAL = 0.68

# --------------------------------------------------------------- presentation
CI_MAX = 25.0  # HOW: wider than a whole score band, so the number is hidden
SCORE_BANDS = [
    (80, 100, "Strong", "evidence looks solid and consistent"),
    (60, 79, "Reasonably trustworthy", "mostly sound, with caveats worth reading"),
    (40, 59, "Mixed", "real concerns in the evidence base"),
    (0, 39, "Low - treat with caution", "the evidence does not support confident belief"),
]

# --------------------------------------------------------------- resolution
SIM_MATCH = 0.82  # HOW: tuned for precision >= 0.85 on 200 hand-labelled pairs (E4)
SIM_GREY_LOW = 0.75  # below this, reject outright; 0.75-0.82 goes to LLM verification
SIM_DUP = 0.95    # HOW: near-duplicate cut, plus MinHash Jaccard >= 0.90

# --------------------------------------------------------------- factor names
FACTOR_KEYS = ["f1", "f2", "f3", "f4", "f5", "f6"]
FACTOR_NAMES = {
    "f1": "Authenticity",
    "f2": "Reviewer Credibility",
    "f3": "Sponsorship Independence",
    "f4": "Cross-Platform Agreement",
    "f5": "Temporal Consistency",
    "f6": "Evidence Sufficiency",
}
FACTOR_MEANING = {
    "f1": "Proportion of the evidence believed genuine",
    "f2": "Reliability of those whose opinion is counted",
    "f3": "Freedom of the evidence from commercial influence",
    "f4": "Degree to which independent sources corroborate one another",
    "f5": "Absence of coordinated review campaigns",
    "f6": "Whether sufficient evidence exists to support a judgement",
}

WHY_NOT_1_MINUS_JSD = """
The synopsis specifies f4 = 1 - JSD. Do not implement it that way.

Raw Jensen-Shannon divergence between two 3-bin sentiment distributions is
numerically tiny even for blatant disagreement. Amazon at 70% positive versus
Reddit at 40% positive gives JSD = 0.075 bits, so 1 - JSD = 0.925 -- a factor
reading "almost perfect agreement" while describing an obvious contradiction.

Worse: because the factor would barely vary across products, entropy weighting
(which rewards spread) would strip its weight to near zero, and the project's
headline signal would silently disappear.

Fix: use the Jensen-Shannon DISTANCE (the square root, a true metric on [0,1])
mapped through exponential decay, f4 = exp(-d_bar / D0). Verified:

  case         d_JS    1-JSD   linear clip   exp(-d/0.35)
  identical    0.000   1.000   1.000         1.000
  mild         0.144   0.979   0.680         0.663
  moderate     0.274   0.925   0.392         0.458
  strong       0.506   0.744   0.000  <--    0.236
  opposite     0.817   0.333   0.000  <--    0.097

Linear clipping saturates at zero, so "disagrees strongly" and "says literally
the opposite" become indistinguishable. The exponential never saturates.
"""

# --------------------------------------------------------- live collection cache
# HOW: explicit product requirement ("cache repeated searches for 24 hours;
# new discussion merges in on the next refresh"), not fitted or measured like
# every constant above. Per-(product_id, source), read from
# src.db.models.CollectionStatusRecord by src/db/collection_cache.py, which
# both demo.collect_live_units and src/api/main.py's _assess_events consult
# before deciding whether to re-run a live Amazon.in/Reddit/YouTube/
# YouTube-transcript collection for a source or serve it from Postgres.
LIVE_CACHE_TTL_S = 24 * 60 * 60
