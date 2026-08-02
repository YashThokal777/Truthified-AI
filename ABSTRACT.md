# Truthified AI — Abstract

*Draft 2026-07-28. Structure: Problem → Proposed Solution → Expected Results.*

---

## Abstract

**The problem.** Online opinion now shapes most consumer decisions, but every major
platform reports a single aggregate rating, and that number answers only one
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
measured and reported rather than concealed; aspect extraction targets F1 ≥ 0.81 and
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

## Short version (~280 words)

*For templates with a hard word limit.*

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

## Decisions taken in this draft — confirm before submitting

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

**2. Dashboard and recommendation restored.** Both are named in the solution
paragraph and the dashboard's < 3 s target appears in the results paragraph, matching
the synopsis deliverable. Identity resolution stays as a *target* (precision ≥ 0.85)
rather than a capability claim, since `src/resolve/` is still empty.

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

## What is deliberately NOT claimed

Worth knowing before a viva, since each is a live finding rather than an omission:

| Not claimed | Why |
|---|---|
| f4 numerical results | Input is contaminated — only 26% of collected YouTube units are usable opinions about the product. Arithmetic verified correct (82 checks pass); the input is not. |
| f5 numerical results | Pooling two non-overlapping source time windows inflates burstiness by +0.223 in 39/46 products. Basis fix identified; calibration still open. |
| f3 detection performance | Nothing to detect: 14/52,000 Amazon and 1/4,689 YouTube. Needs video descriptions, not comments. |
| Final factor weights | `DEFAULT_WEIGHTS` were entropy-fitted on synthetic data. Refitting is blocked until f3/f4/f5 are resolved — entropy weighting allocates by variance, and three factors currently vary for contaminated reasons. |
| Final CI widths | `SIGMA_CAL = 0.35` is still a placeholder. |

**The framing that turns this into a strength:** three of six factors were found to have
upstream *data* problems — f3 has nothing to measure, f4 is fed unusable text, f5 pools
incompatible time windows — while the factor *arithmetic* has been correct throughout.
Every one was invisible until the pipeline ran on real data. That is a more credible
result than a clean run, because a clean run on this corpus would have meant the
diagnostics were not looking hard enough.
