# Truthified AI — Abstract

*Rewritten 2026-09-02, superseding the 2026-07-28 draft below. That draft
predates Reddit going live, the YouTube-transcript source, the fabrication
classifier's cross-domain failure being measured and the classifier disabled,
the f4 baseline calibration, the ABSA SemEval benchmark, and — most
importantly — the human-annotation validation study: run, retracted in full
for unverifiable annotator independence, then genuinely repeated the same
day with a second, independently-verified 60-product annotation that found
a real positive correlation with human judgement AND that the shipped
factor weights are demonstrably improvable on real data. Every number below
is sourced from `docs/methodology.md` (itself dated and versioned) or from a
`--validate`/`--self-test` command named explicitly. Structure unchanged:
Abstract → Short version → Current status notes (replacing the old draft's
"Decisions taken" / "What is deliberately NOT claimed" sections, which
described concerns since resolved and a scope that has since changed).*

---

## Abstract

**The problem.** Online opinion now shapes most consumer decisions, but every
major platform reports a single aggregate rating, and that number answers
only one question: what buyers thought. It cannot tell a shopper whether
those buyers can be believed. A 4.6-star average assembled from fabricated
reviews and an identical average built from genuine purchases are, at the
point of decision, indistinguishable. Sentiment and credibility are logically
independent quantities, and conflating them is precisely what makes
manufactured consensus effective. Existing work on review fraud largely stops
at classifying individual reviews as fake, which leaves the shopper holding a
per-review verdict and no judgement about the trustworthiness of the evidence
base as a whole.

**Proposed solution.** Truthified AI (TRF AI) is a **cross-platform review
intelligence** system that computes and reports credibility explicitly, as an
**Explainable Trust Score** on 0–100 issued with a confidence interval and a
per-factor breakdown, or a stated refusal when there is too little credible
evidence to score at all. Opinion units are collected **live, on demand**
across four sources chosen for their differing incentive to permit
manipulation: Amazon.in, a purchase-gated marketplace where a positive review
converts directly into revenue; Reddit, pseudonymous discussion where neither
applies (collected through a real logged-in browser session via OpenCLI,
a documented departure from this project's original plan to use Reddit's
sanctioned Data API — see `docs/methodology.md` §2.3 for why); and YouTube, in
two distinct forms — audience comments, and, since 2026-09-01, the creator's
own spoken review transcript, collected as primary evidence and weighted
separately from the comments beneath it. Each unit is analysed by sentiment
analysis, **aspect-based sentiment analysis** yielding per-aspect
polarity from an aspect-conditioned DeBERTa-v3 model, a label-free fabrication-suspicion detector, reviewer
credibility assessment, and sponsorship detection scoped to YouTube (Amazon's
incentivised-review population having been removed by platform policy in
2016) — compared against both the platform's own paid-promotion flag and,
for transcripts, the creator's spoken disclosure. Six interpretable factors
are then computed over the credible subset: **f1 Authenticity, f2 Reviewer
Credibility, f3 Sponsorship Independence, f4 Cross-Platform Agreement, f5
Temporal Consistency** and **f6 Evidence Sufficiency**. Factor f4 carries the
project's central claim: systematic disagreement between a high-incentive
and a low-incentive source is treated as a measurable credibility signal
rather than as noise, quantified using **Jensen–Shannon divergence** between
per-source sentiment distributions, in its metric (distance) form rather than
the conventional `1 − JSD`, and calibrated against a measured platform
baseline gap (~0.10) so that platform-selection effects are not scored as
disagreement. Factor weights are entropy-fitted on the real 72-product
evaluation set (refitted 2026-09-09; first fitted on synthetic data), a fit
that deliberately exposes and avoids an entropy-weighting failure mode
(unconstrained fitting allocates 44% of the score to evidence volume alone);
whether a real-data refit improves on them is measured and reported as a
negative result (below). Confidence intervals come from a two-level
stratified bootstrap. Below a derived evidence threshold the system returns
`INSUFFICIENT EVIDENCE` rather than an unreliable number. The same
authenticity metadata is reused by a conversational assistant based on
**Retrieval-Augmented Generation**, acting as a **hard metadata pre-filter on
the retrieval set** so that excluded or undisclosed-sponsored evidence cannot
be cited in a generated answer, and abstains explicitly when supporting
evidence is thin. The system is delivered through an **interactive web
dashboard in which every reported value is traceable to the individual
opinions supporting it** — the six factors, the raw-to-retained funnel per
source, and, for transcripts, which spoken passages were used and which were
dropped and why. It does **not** include a cross-catalogue recommendation
engine: there is no product catalogue to rank against by design (every
assessment is collected fresh, live, for one specific product), so the
dashboard's "compare" feature is scoped honestly, to products the same user
has already looked up in the current session.

**Results.** Sentiment classification achieves **0.9402 accuracy and 0.0117
expected calibration error** against weak labels (n = 17,466) — calibration
being the binding constraint because downstream factors consume
probabilities, not labels. The supervised fake-review classifier this project
originally built, trained on Ott et al.'s hotel-review deception corpus
(0.905 in-domain ROC-AUC), was evaluated for cross-domain transfer to this
project's own electronics corpus, replicated with a 100-unit human-labelled
set (3 annotators, 90.7% pairwise agreement) after an initial LLM-labelled
pass, and measured **0.508 ROC-AUC, 95% CI [0.390, 0.626]** — an interval
containing chance — and was **permanently disabled** as a result, replaced
by five label-free heuristic signals
combined by `max()`, with a Dawid–Skene label-model alternative built and
measured (AUC 0.904 vs. 0.700 on synthetic ground truth with known labels)
but not yet the default. Aspect-based sentiment uses an aspect-conditioned
DeBERTa-v3 model (`yangheng/deberta-v3-base-absa-v1.1`) that reads each
(sentence, aspect) pair, replacing the earlier clause-level baseline (the
document-sentiment model applied to a regex-cut clause). On the official
SemEval-2014 laptop test set (638 aspect terms from electronics reviews,
unseen in training by every model compared; not this project's own labels) it
scores **0.818 accuracy** against the baseline's 0.784, and **0.680 against
0.510** on the hard mixed-polarity case, a gain that clears a paired exact
sign test (31 vs. 14 wins, p = 0.016). The overall gain does not (p = 0.078).
Macro-F1 is 0.768, below the 0.81 target, and the neutral class is the weak
point (F1 0.600). A fine-tuned RoBERTa variant (0.781 / 0.570) was also measured
and not adopted. The f4 platform-baseline calibration is
shown to remove a measured ~0.10 mean gap between platforms while leaving
real product-level correlation intact (Pearson 0.365 before calibration,
Spearman ρ = 0.98 between calibrated and uncalibrated rankings). **Whether
the composite Trust Score agrees with independent human trustworthiness
judgement was answered on 2026-09-02, honestly, on the second attempt**: an
earlier validation (60 products, 3 nominally independent annotators) was
retracted in full on 2026-08-29 because the annotators' independence could
not be verified — every justification was word-for-word identical across
all three submissions. A repeated study on a new, more diverse 60-product
set, checked mechanically for the same failure before anything was computed
(zero identical justifications this time), found real agreement
(Krippendorff's α = 0.892) and **a genuine positive correlation: Spearman
ρ = +0.422, 95% CI [+0.178, +0.619], n = 58, excluding zero** (current
weights; the 2026-09-02 run reported +0.340). Two factors, Evidence
Sufficiency (ρ = +0.713) and Temporal Consistency (ρ = +0.476), carry most
of this signal; Authenticity correlates negatively (ρ = −0.421). The
weights are demonstrably improvable on this data: a grid-search refit
(out-of-fold ρ = +0.762 vs. a +0.477 baseline on the same five factors), a
nested ridge regression (ρ = +0.726 vs. +0.528), and a coarse
top-third-vs-bottom-third discrimination (p = 0.00008, correct direction)
all pass their pre-registered bars — though the refit gains only +0.049
over Evidence Sufficiency alone (CI includes zero), so it is not adopted — reversing the original study's
"the score's problem is not a tuning problem" conclusion. What remains
open is whether the score, AS CURRENTLY WEIGHTED, beats the simplest
baseline: the comparison against the raw star rating has fully overlapping
intervals, and three other simple alternatives (review count, the
Evidence Sufficiency factor alone, equal weighting) post higher point
estimates than the composite score on this sample without statistically
separating from it. The contribution claimed is a credibility measurement
that is explainable, interval-reported, traceable to source evidence,
willing to decline, positively correlated with independently verified
human judgement, and demonstrably tunable toward an even better
correlation than it currently ships with.

**Keywords:** Cross-Platform Review Intelligence, Explainable Trust Score,
Fabrication Detection, Aspect-Based Sentiment Analysis, Jensen–Shannon
Divergence, Retrieval-Augmented Generation, Selective Prediction.

---

*Word count: ~630 (main body, excluding keywords).*

---

## Short version (~280 words)

*For templates with a hard word limit.*

Online opinion shapes most consumer decisions, yet every major platform
reports a single aggregate rating that answers only what buyers thought —
never whether they can be believed. Sentiment and credibility are logically
independent, and conflating them is what makes manufactured consensus work.

Truthified AI (TRF AI) is a cross-platform review intelligence system that reports
credibility explicitly, as an Explainable Trust Score on 0–100 with a
confidence interval and per-factor breakdown, or a stated refusal below a
derived evidence floor. Opinion units are collected live, on demand, from
Amazon.in, Reddit (via a documented departure from the original sanctioned-API
plan — see methodology §2.3), and YouTube in two forms: audience comments and,
since 2026-09-01, the creator's own transcript, collected and weighted as
primary evidence separately from the comments beneath it. Six interpretable
factors are computed: Authenticity, Reviewer Credibility, Sponsorship
Independence, Cross-Platform Agreement, Temporal Consistency, and Evidence
Sufficiency. The central claim is that systematic disagreement between a
high-incentive and a low-incentive source is a credibility signal, quantified
via Jensen–Shannon distance and calibrated against a measured inter-platform
baseline. A Retrieval-Augmented conversational assistant answers questions
grounded only in evidence that passed the same authenticity filter. There is
no cross-catalogue recommendation engine, by design — every assessment is
collected fresh for one product, not ranked against a stored catalogue.

Sentiment classification achieves 0.9402 accuracy at 0.0117 calibration
error. The original supervised fake-review classifier failed cross-domain
transfer, replicated on 100 human-labelled units (ROC-AUC 0.508, CI
containing chance), and was permanently disabled
in favour of label-free heuristics. ABSA (DeBERTa-v3) reaches 0.818 accuracy
on the official SemEval-2014 laptop test set, and 0.680 on mixed-polarity
sentences against a clause-level baseline's 0.510 (p = 0.016). The f4 cross-platform baseline gap (~0.10) is measured and
calibrated out while preserving real product-level signal. An earlier
60-product, 3-annotator validation was retracted on 2026-08-29 for
unverifiable annotator independence (identical justifications across all
three); a repeated study on a new set, mechanically checked for the same
failure first, found real agreement (Krippendorff's α = 0.892) and a
genuine positive correlation between the composite score and independent
human trustworthiness judgement (Spearman ρ = +0.422, 95% CI [+0.178,
+0.619], n = 58, excluding zero) — driven mainly by two factors, Evidence
Sufficiency and Temporal Consistency. A same-day re-run of the tuning
question reverses the original study's finding too: a grid-search weight
refit, a nested ridge regression, and a coarse top/bottom-third
discrimination all now pass their pre-registered bars, showing the
shipped weights are demonstrably improvable against human judgement. Whether the
score AS CURRENTLY WEIGHTED beats the simplest baseline (raw star rating)
remains open, with fully overlapping intervals on this sample.

---

## Compact version (150–250 words, for a hard-limit submission field)

Online platforms report a single aggregate rating that reveals what buyers
thought but not whether they can be believed — sentiment and credibility
are logically independent, and conflating them is what makes manufactured
consensus effective. Truthified AI (TRF AI) is a cross-platform review intelligence
system that reports credibility explicitly, as an Explainable Trust Score
(0–100) with a confidence interval and a six-factor breakdown, or a stated
refusal when evidence is too thin to score. Opinion units are collected live
from Amazon.in, Reddit, and YouTube — audience comments and, since September
2026, the creator's own spoken transcript, weighted separately as primary
evidence. Six interpretable factors, including Cross-Platform Agreement
and Evidence Sufficiency, are combined via derived weights — the central
claim being that disagreement between a high-incentive and a low-incentive
source is a measurable credibility signal, quantified through
Jensen–Shannon distance and calibrated against a measured inter-platform
baseline. A retrieval-augmented assistant answers questions grounded only
in evidence that passed the same filter. Sentiment classification achieves
0.9402 accuracy at 0.0117 calibration error; a supervised fabrication
classifier failed cross-domain transfer (ROC-AUC 0.508, chance) and was
disabled for label-free heuristics. An earlier human-validation study was
retracted for unverifiable annotator independence; a repeated,
mechanically verified study found a genuine positive correlation with
human judgement (Spearman ρ = +0.422, 95% CI [+0.178, +0.619]) and showed
the weights are demonstrably improvable (three pre-registered
refit tests pass, reversing the original null). Whether the score, as
weighted today, beats the raw star rating remains open.

**Keywords (8):**
*Technical* — Aspect-Based Sentiment Analysis, Jensen–Shannon Divergence,
Retrieval-Augmented Generation, Confidence Calibration.
*Trending* — Explainable AI (XAI), Trustworthy AI, Large Language Models
(LLMs), AI-Generated Content Detection.

---

## Current status notes — read before submitting

**0. Update 2026-11-15: Trust Score v2 (opt-in, exploratory).** A revised
score adds a label-free topicality filter and turns Evidence Sufficiency into
a gate (`S = 100 · g · Σ w'ᵢ fᵢ`). On the same 58 rated products it agrees
with the human ratings at ρ = +0.784 [+0.654, +0.870], against +0.422 for the
shipped score (Δρ = +0.362, CI [+0.151, +0.591]), and significantly beats the
star rating and review count. It was designed on these 58 products, so quote
it as exploratory; the confirmatory test (H3, 90 held-out products) is
pre-registered in `docs/e19_amendment_2_trust_v2.md`. The shipped default is
still v1, and every abstract below still describes v1. See
`docs/trust_v2_results.md`.

*Replaces the 2026-07-28 draft's "Decisions taken" and "What is deliberately
NOT claimed" sections below, which described concerns (Reddit's access
status, f3/f4/f5 data contamination, unfitted weights) that have since been
resolved by real engineering work, not by re-wording. Those sections are kept
further down for provenance, clearly marked as historical.*

**1. Reddit is live, not pending.** The 2026-07-28 draft correctly avoided
claiming Reddit's sanctioned Data API was in use while an access request was
pending. That request path was abandoned; Reddit is collected live via
OpenCLI (a real logged-in browser session), which is a documented departure
from the project's own research proposal, not a resolution of the original
concern — see `docs/methodology.md` §2.3, which states the departure plainly
rather than describing it as the originally planned method.

**2. f3/f4/f5 are no longer "contaminated."** The 2026-07-28 draft's own
"What is deliberately NOT claimed" table listed real, then-open data-quality
problems for these three factors. Since then: a relevance filter
(`src/intelligence/relevance.py`, its own dev set) removes off-topic YouTube
comments before they count as evidence; f4 has a measured, applied baseline
calibration (§3.4.2 of methodology.md); f5 is computed strictly per-source,
never pooled, closing the specific burstiness-inflation bug the old draft
named. These are current, shipped fixes, not restated intentions.

**3. `DEFAULT_WEIGHTS` are the entropy fit on the real evaluation set
(refitted 2026-09-09, replacing the original synthetic fit) — and a refit
against the human judgements IS demonstrably better, on a re-run against
the verified data.** Three independent, pre-registered attempts to refit them
(grid search, nested ridge regression, a coarser top/bottom-third
separation test) originally all failed against the retracted annotation
set. **Repeated 2026-09-02 against the verified data, all three now
pass**: grid search out-of-fold ρ = +0.762 (vs. +0.477 baseline), ridge
regression ρ = +0.726 (vs. +0.528 baseline), coarse discrimination
p = 0.00008 correct direction (data/eval/e5_weights.json,
e16_learned_model.json) — see `docs/methodology.md` §6.2–§6.4. This
does not mean production weights have been changed; that is a separate
engineering decision from reporting that a better allocation exists. What
remains open: whether the score, AS CURRENTLY SHIPPED AND WEIGHTED, beats
the raw star rating — that specific comparison (§6.2) still has fully
overlapping intervals.

**4. Human validation: retracted, then genuinely redone.** The 2026-07-28
draft targeted Spearman ρ ≥ 0.60 against 60 products rated by 3 blind
annotators. That study was run, and its result — a null finding,
ρ = −0.201, with the refusal-gate mechanism showing a separate, significant
agreement (+1.31 points, CI excluding zero) — was **retracted in full on
2026-08-29** because the three annotators' independence could not be
verified: every justification was word-for-word identical across all three
submissions. **A second, independent 60-product annotation was completed
2026-09-02**, checked mechanically for the same failure BEFORE anything was
computed (zero identical justifications this time, vs. 60/60 in a first,
rejected resubmission attempt), and found real agreement (Krippendorff's
α = 0.892) and a genuine result: **Spearman ρ = +0.422, 95% CI [+0.178,
+0.619], n = 58 — excluding zero** (+0.3395 on the 2026-09-02 run, before
the weight refit and f1 fix). `src/api/services.py`'s `VALIDATION`
constant, shown on the dashboard's Methodology page, reports this. **Do not cite the original ρ = −0.201 or +1.31 figures as
findings** — kept in `docs/methodology.md` §5.5 only as a retracted record.
The refusal-gate question is separately still unresolved on the new
sample (only 2 of 60 products were refused — too few to test either way).
The baseline-comparison and weight-refit questions (E6/E15/E16) WERE
re-run the same day — see note 3 for the (mostly positive) result.

**5. YouTube transcripts are a new, live, but corpus-scale-unmeasured
source.** Added 2026-09-01. The extraction and sponsorship-disclosure logic
is validated against 29 real, hand-labelled passages
(`data/annotation/transcript_dev_set.csv`,
`python -m src.intelligence.transcript_evidence --validate`): passage-keep
precision 1.000 / recall 0.579, disclosure recall 0/1 on the one real
positive example in the fetched sample (a passive-voice "this was sent to
me" that the detection regex, tuned for active voice, misses). Both gaps are
documented, not hidden. No corpus-wide rescore including transcript evidence
has been produced (71 of 452 known review videos fetched as of 2026-09-04,
37 usable, rate-limit-bounded — a fetch attempt stopped on an IP block
after 31 more videos and was not forced through), so none of the
historical-corpus numbers elsewhere in this document or in methodology.md
include it.

**6. What is achieved vs. still open, precisely.** Sentiment accuracy/ECE,
the ABSA benchmark, the fabrication-classifier cross-domain failure, the f4
baseline calibration, the composite-score's positive correlation with
independent human judgement (note 4), AND the finding that real-data
weights improve on the shipped entropy fit (note 3) are all real, measured
results as of 2026-09-02. **Still open**: whether the score, as currently
weighted and shipped, beats the simplest baseline (raw star rating) — that
specific comparison has fully overlapping intervals — and §6.5's error
analysis, which has not been re-run against the new annotation set.

---

## Historical draft below (2026-07-28) — superseded, kept for provenance

*Everything from here down is the original draft. It is stale: Reddit's
status, the corpus size, the "expected results" framing (written before any
of E5/E6/E15/E16/E17/E18 ran), and the f3/f4/f5 concerns it raises have all
since changed, been resolved, or been superseded by the current-status notes
above. Kept unedited below so the project's own reasoning trail — including
the "honest framing is stronger anyway" argument in decision 1 — remains
visible, not because any number in it should be cited today.*

**The problem.** Online opinion now shapes most consumer decisions, but every
major platform reports a single aggregate rating, and that number answers only one
question: what buyers thought. It cannot tell a shopper whether those buyers can be
believed. A 4.6-star average assembled from fabricated reviews and an identical
average built from genuine purchases are, at the point of decision, indistinguishable.
Sentiment and credibility are logically independent quantities, and conflating them is
precisely what makes manufactured consensus effective. Existing work on review
fraud largely stops at classifying individual reviews as fake, which leaves the shopper
holding a per-review verdict and no judgement about the trustworthiness of the
evidence base as a whole.

**Proposed solution.** Truthified AI is a **cross-platform review intelligence** system
that computes and reports credibility explicitly, as an **Explainable Trust Score** on
0–100 issued with a confidence interval and a per-factor breakdown. Opinion units are
collected from three structurally and commercially distinct sources chosen for their
differing incentive to permit manipulation: an Amazon marketplace listing, where a
positive review converts directly into revenue; YouTube, where creator content is
monetised but audience comment is not; and pseudonymous Reddit discussion, where
neither applies. Each unit is analysed by five components — sentiment analysis,
**aspect-based sentiment analysis** yielding attribute-level polarity, **fake review
detection**, sponsorship detection scoped to YouTube creator content (Amazon's
incentivised-review population having been removed by platform policy in 2016), and
reviewer credibility assessment. Six interpretable factors are then computed over the
credible subset:
**f1 Authenticity, f2 Reviewer Credibility, f3 Sponsorship Independence,
f4 Cross-Platform Agreement, f5 Temporal Consistency** and **f6 Evidence
Sufficiency**. Factor f4 carries the project's central claim: systematic
disagreement between a high-incentive and a low-incentive source is treated as a
measurable credibility signal rather than as noise, quantified using **Jensen–Shannon
divergence** between per-source sentiment distributions. The conventional `1 − JSD`
form proves unusable — it returns 0.93 for two platforms reporting 58% and 10%
positive sentiment respectively — so the factor is computed instead from the
Jensen–Shannon *distance*, the square root of the divergence and a true metric,
mapped through `exp(−d̄/0.35)`. Factor
weights are derived by entropy weighting restricted to f1–f5 with f6 fixed by rubric,
because unrestricted entropy weighting allocates 44% of the score to evidence volume
and reduces the metric to a review counter. Confidence intervals come from a
two-level stratified bootstrap carrying a shared logit-scale calibration offset, since
independent per-unit noise averages away and understates true uncertainty. Below a
derived evidence threshold the system returns INSUFFICIENT EVIDENCE rather than an
unreliable number. The same authenticity metadata is then reused by a conversational
assistant based on **Retrieval-Augmented Generation**, acting as a **hard metadata
pre-filter on the vector store** so that probably-fabricated opinion is excluded before
generation rather than merely discouraged by prompt instruction; retrieval is
MMR-reranked for diversity and abstains explicitly when supporting evidence is thin.
A content-based recommendation component ranks alternatives by category, budget,
attribute-level sentiment and Trust Score, and the whole system is delivered through
an **interactive web dashboard in which every reported value is traceable to the
individual opinions supporting it**.

**Expected results.** The system is evaluated on a corpus of 56,689 opinion units
across 300 electronics products, presently spanning Amazon and YouTube with Reddit
collection pending platform data-access approval. Component validity: sentiment
classification
**achieves 0.9402 accuracy and 0.0117 expected calibration error** against a 0.92
target (n = 17,466), calibration being the binding constraint because downstream
factors consume probabilities rather than labels; fake-review detection targets
F1 ≥ 0.93 in-domain, with cross-domain degradation on human-authored deception
measured and reported rather than concealed; aspect-level sentiment targets F1 ≥ 0.81
(measured: 0.818 accuracy, 0.768 macro-F1 on the SemEval-2014 laptop test set) and
product identity resolution precision ≥ 0.85. Composite validity is the headline result:
Trust Scores are compared against blind trustworthiness ratings from three
independent annotators across 60 deliberately varied products, targeting
**Spearman ρ ≥ 0.60**, and benchmarked against five baselines — raw star rating,
sentiment-only, fake-detection-only, equal weights and review-count-only — where a
positive Δρ against the raw star rating is what establishes that the work was worth
doing. Ranking stability under ±20% weight perturbation targets Kendall τ ≥ 0.80.
The assistant targets ≥ 90% grounded responses with a zero-tolerance assertion that
no retrieved passage exceeds the fabrication threshold, and the dashboard is held to
sub-3-second response on cached products. The contribution is a credibility
measurement that is explainable, interval-reported, traceable to source evidence, and
willing to decline.

**Keywords:** Cross-Platform Review Intelligence, Explainable Trust Score, Fake Review
Detection, Aspect-Based Sentiment Analysis, Jensen–Shannon Divergence,
Retrieval-Augmented Generation.

---

*Word count: ~560 (main body, excluding keywords).*

---

### Historical short version (~280 words)

Online opinion shapes most consumer decisions, yet every major platform reports a
single aggregate rating that answers only what buyers thought — never whether they
can be believed. A 4.6-star average built from fabricated reviews is, to a shopper,
indistinguishable from one built on genuine experience. Sentiment and credibility are
logically independent, and conflating them is what makes manufactured consensus
work. Existing fake-review research classifies individual reviews, leaving no judgement
about the evidence base as a whole.

Truthified AI is a cross-platform review intelligence system that reports credibility
explicitly, as an Explainable Trust Score on 0–100 with a confidence interval and
per-factor breakdown. Opinion units are collected from three commercially asymmetric
sources — an Amazon listing, where positive reviews convert to revenue; YouTube,
where creator content is monetised but audience comment is not; and pseudonymous
Reddit discussion, where neither applies — and analysed by sentiment analysis,
aspect-based sentiment analysis, fake review detection, sponsorship detection and
reviewer credibility assessment. Six interpretable factors are computed:
Authenticity, Reviewer Credibility, Sponsorship Independence, Cross-Platform
Agreement, Temporal Consistency and Evidence Sufficiency. The central claim is that
systematic disagreement between a high-incentive and a low-incentive source is a
credibility signal rather than noise, quantified using Jensen–Shannon divergence —
in its metric form, the JS distance, since the conventional `1 − JSD` saturates too
early to discriminate. Weights are entropy-derived under constraints that prevent
evidence volume dominating the score; intervals come from a two-level stratified
bootstrap; below a derived evidence threshold the system declines to score. The same
authenticity metadata acts as a hard pre-filter in a conversational assistant based on
Retrieval-Augmented Generation, excluding probably-fabricated opinion before
generation rather than by prompt instruction. Results are delivered through an
interactive dashboard in which every value is traceable to its supporting evidence.

Evaluated on 55,181 opinion units across 300 products. Sentiment classification
achieves 0.9402 accuracy at 0.0117 calibration error. Trust Scores are validated
against blind human trustworthiness ratings (60 products, 3 annotators, target
Spearman ρ ≥ 0.60) and benchmarked against five baselines including the raw star
rating, with ranking stability tested under ±20% weight perturbation.

---

### Historical decisions log (2026-07-28) — for provenance only

**1. Three sources named, with Reddit's status stated once in the results paragraph.**

The approved synopsis flowchart specifies **"Reddit API"**, so the abstract names three
sources. The solution paragraph describes the *design*; the results paragraph states
that the present corpus spans Amazon and YouTube with Reddit "pending platform
data-access approval". That is accurate and matches the approved scope.

> ⚠️ **Do not write that the project extracts Reddit data via the public `.json`
> endpoints.** Three separate problems, any one of which is disqualifying:
>
> 1. **It does not work.** Verified 2026-07-27: those endpoints return **HTTP 403
>    with an HTML block page**, not JSON. An examiner who tries to reproduce it
>    gets the 403. (I could not re-verify from this environment — re-run the check
>    on your machine before relying on either answer.)
> 2. **It contradicts your own synopsis.** The approved flowchart says *"Reddit
>    API"*. Substituting undocumented endpoint scraping is a silent scope change
>    to a submitted document.
> 3. **It contradicts what you told Reddit in writing.** `reddit_research_proposal.md`
>    states that Reddit data is used "only through the officially sanctioned
>    program and its API". Publishing an abstract saying otherwise, while that Data
>    Access Request is pending, misrepresents the project to the data provider.
>
> **The honest framing is stronger anyway.** "Collector implemented and tested
> (36 offline tests), blocked by a platform policy change, access request pending"
> reads as thorough engineering plus a documented external constraint. It also
> costs you nothing: f4 requires ≥ 2 sources, not Reddit specifically, so the
> central claim stands on Amazon + YouTube today.
>
> **Resolution, 2026-09-02: this concern is closed, not open.** Reddit collection
> went live via OpenCLI on 2026-08-15 — see current-status note 1 above for the
> honest framing of *how*, which is itself a documented departure from the
> "sanctioned API" plan this note insisted on, not a return to it.

**2. Dashboard and recommendation restored.** Both are named in the solution
paragraph and the dashboard's < 3 s target appears in the results paragraph, matching
the synopsis deliverable. Identity resolution stays as a *target* (precision ≥ 0.85)
rather than a capability claim, since `src/resolve/` is still empty.

> ⚠️ **Resolution, 2026-09-02: the recommendation component described here was
> never built, and the current system explicitly does not have one by design** —
> there is no product catalogue to rank against (every assessment collects live,
> for one product). The current abstract above describes the actual shipped
> "compare with products you've already looked up this session" feature instead,
> and states plainly that it is not a recommendation engine.

**3. Sponsorship scoped to YouTube creator content.** The reasoning is sound —
sponsorship is a creator phenomenon, and Amazon's incentivised-review population was
removed by FTC-driven policy in October 2016. The abstract now says so explicitly.

> ⚠️ **But scoping f3 to YouTube does not fix it — measured on the current corpus,
> it makes it worse.**
>
> | Source | Disclosures | Rate |
> |---|---|---|
> | Amazon | 14 / 52,000 | 0.0269% |
> | **YouTube** | **1 / 4,689** | **0.0213%** |
>
> The cause is the collection target, not the platform. **The YouTube collector reads
> comments, not video descriptions.** Sponsorship is disclosed by the *creator*, in the
> description and the spoken intro — the audience underneath is not sponsored and has
> nothing to disclose. Restricting f3 to the current YouTube data leaves one
> positive example.
>
> **The fix is cheap and makes your instinct work.** `videos.list` with `part=snippet`
> returns the description at **1 quota unit per 50 video IDs**. All 202 videos already
> collected cost **5 units — 0.05% of one day's 10,000-unit budget.** Descriptions
> enter as a distinct unit type (creator content, not audience opinion), which is
> where `#ad`, `paid partnership` and affiliate links actually live.
>
> Until that runs, f3 returns `None` and FR23 renormalisation handles it — a path
> already exercised 46 times in production.
>
> **Resolution, 2026-09-02: partially closed.** Rather than descriptions, the project
> added full spoken-transcript collection and disclosure detection (current-status
> note 5 above) — a superset of what this note proposed, since a transcript carries
> the creator's full spoken disclosure, not just the description text. The disclosure
> rate is still low on the sample fetched so far (0 real positive examples among the
> naturally-segmented passages; 1 found only by hand-reconstructing text split across
> a passage boundary — see `docs/methodology.md` §2.2a), so this remains an
> **under-counting** signal by construction, exactly as this note predicted, now
> measured against transcripts as well as comments.

**4. One measured result stated, everything else framed as a target.** Sentiment
accuracy and ECE are real numbers from a real run. Nothing else is claimed as
achieved. If your template requires all-future tense, change "achieves" to "targets
≥ 0.92 accuracy, provisionally measured at 0.9402".

**5. Calibration is given a clause of its own.** ECE normally belongs in a results
table, not an abstract. It earns its place here because f1 and f4 consume
*probabilities*, not labels — a model that is 94% accurate but badly calibrated would
manufacture apparent platform disagreement in f4. Naming that reasoning
demonstrates you know why the metric was chosen.

---

### Historical "what is deliberately NOT claimed" table (2026-07-28) — for provenance only

Worth knowing before a viva, since each was a live finding rather than an omission
**at the time this was written** — see the resolution notes added under each row.

| Not claimed (2026-07-28) | Why | Resolution (2026-09-02) |
|---|---|---|
| f4 numerical results | Input contaminated — only 26% of collected YouTube units were usable opinions about the product. | **Closed.** The relevance filter (`src/intelligence/relevance.py`) now removes off-topic units before they count as evidence; f4 numerical results are reported in methodology.md §3.4. |
| f5 numerical results | Pooling two non-overlapping source time windows inflated burstiness by +0.223 in 39/46 products. | **Closed.** f5 is computed strictly per-source, never pooled (methodology.md §3.5). |
| f3 detection performance | Nothing to detect: 14/52,000 Amazon and 1/4,689 YouTube comments. | **Still an under-counting signal, now on more evidence.** Transcripts add a second, independent disclosure channel (current-status note 5); the underlying rate is still low, which is reported as the finding, not hidden. |
| Final factor weights | `DEFAULT_WEIGHTS` were entropy-fitted on synthetic data; refitting blocked on f3/f4/f5. | **Entropy-refitted on the real evaluation set (2026-09-09).** A refit against the human judgements beats it out-of-fold (ρ = +0.762 vs. +0.477) but mostly by weighting Evidence Sufficiency, which alone reaches +0.713, so it is not adopted (current-status note 3). |
| Final CI widths | `SIGMA_CAL = 0.35` was a placeholder. | Fitted value now `SIGMA_CAL = 0.68` (methodology.md §3.7), disclosed as fitted rather than independently validated. |

**The framing that turns this into a strength, then and now:** every one of these gaps
was found by running the pipeline on real data and looking hard at what came back —
not asserted, not modelled in the abstract, and not quietly dropped once inconvenient.
The 2026-09-02 status is the same discipline applied a second time: the human
validation result that *did* eventually get produced was itself retracted the moment
its provenance could not be verified, rather than kept because the number was
favourable-looking or already written into a draft.
