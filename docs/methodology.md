# Truthified AI — Methodology

*Draft for the research paper. Every number in this document is either read
directly from a file in `data/eval/` (regenerable by running the scripts
named alongside it) or from a `--self-test`/`--validate` run named
explicitly. Nothing here is estimated or recalled from memory.*

> **⚠ RETRACTED, 2026-08-29 — §5 through §8 are invalid.** The "three
> independent human annotators" behind §5's Krippendorff's α = 0.648 and
> every number downstream of it (§6, §7, §8) were not genuinely three
> independent people rating blind. The source files have been moved to
> `data/annotation/_archived_not_human_made/` (see the README there) and
> are being redone with real annotators. Do not cite §5–§8 of this draft
> in the paper until this notice is removed. §1–§4 (problem framing, data
> collection, the six trust factors, the refusal mechanism) are unaffected
> — they don't depend on this annotation set.

---

## 1. Problem framing

A product's star rating on Amazon or Flipkart answers "what did reviewers
say," not "should this rating be believed." Two structurally different
failures hide behind an identical 4.6★: a genuinely well-reviewed product,
and one whose reviews are fabricated, promotional, or arrived in a
coordinated burst.

**What this paper claims, precisely.** Truthified AI is an **explainable
review-evidence assessment system**: it decomposes review evidence into six
independently-interpretable, independently-measurable dimensions (§3) —
authenticity, reviewer credibility, sponsorship independence, cross-platform
agreement, temporal consistency, and evidence sufficiency — collected live
across multiple platforms (§2), and combines them into a single number with
an attached explanation and a confidence interval, never a bare score. **What
this paper does *not* claim** is that this number is a validated predictor of
what a human would independently judge about a product's trustworthiness —
§5.3 measures that question directly and reports a null result. The
composite score is offered, and should be read, as **a structured summary of
the evidence a reviewer could inspect themselves** — the six factor values,
the citations behind each one, and the abstention decision — not as a
proven substitute for that inspection.

This distinction is not a retreat from the original goal; it is what the
data actually supports, checked properly (§5–§6), and it is a more
defensible claim than the one it replaces. Three results anchor it:

1. **A significant, positive, validated finding**: the system's decision to
   *decline* to score thin evidence agrees with independent human judgement
   about which products have too little credible evidence (§5.2, CI excludes
   zero). This is the one component validated as correct in the classical
   sense.
2. **A properly-controlled null result, not a hidden one**: the composite
   score does not track the fine-grained human trustworthiness rating
   (§5.3), confirmed by two further, independent, pre-registered tests that
   also failed to find a working combination (§6.3, §6.4) — ruling out "the
   weights are wrong" and "a smarter model would find it" as the explanation.
3. **A specific, evidenced diagnosis of *why*, not a shrug**: error analysis
   on the individual products where the score and human judgement disagree
   most (§6.5) surfaces a concrete, fixable pattern — a meaningful share of
   YouTube "opinion units" are comments about the tutorial video, not the
   product, and currently nothing in the pipeline distinguishes the two.

Section 6 also covers what was tried in response to the null finding,
including two further negative results (a supervised fabrication classifier
that did not transfer, §3.1; two independent weight-refit attempts that did
not clear their own pre-registered bar, §6.3–§6.4).

---

## 2. Data collection

### 2.1 Sources

| Source | Access method | Role |
|---|---|---|
| Amazon.in | Live browser automation (OpenCLI / Agent Reach) | High-incentive, purchase-gated marketplace |
| Reddit | Live, via OpenCLI's Reddit adapter (a real logged-in session, not the sanctioned Data API — see §2.3) | Low-incentive, pseudonymous discussion |
| YouTube | Google Cloud Data API (official) | Audience comments on review/demo videos, not the video itself |
| Flipkart | Historical research corpus only (`flipkart_opencli.py`), not live | Held out as a planned control condition — see §2.4 for why it could not be used as one |

Every assessment collects **live, on demand** — there is no product catalogue
and no database in the deployed system. This is a deliberate architectural
choice (`src/api/main.py`'s own module docstring): a single collection path
means the CLI, the API, and any future consumer cannot silently compute a
different answer for the same product, which is exactly the failure mode
that produced a real divergence bug (50.7 vs. 49.3 for the same product,
traced to a stale database column) earlier in the project.

### 2.2 What counts as an opinion unit

One Amazon/Flipkart review, or one top-level Reddit comment, or one
top-level YouTube comment, becomes one `OpinionUnit` — text, source,
timestamp, author (hashed, never stored raw), and source-specific fields
(star rating for marketplaces; account age and karma for Reddit; a video's
paid-promotion declaration for YouTube). A video's own title/description is
**excluded**: it is the creator's opinion, usually paid to make the video,
and would contaminate the very cross-platform-independence signal §3.4
depends on.

### 2.3 A documented departure

Reddit's officially sanctioned Data API requires either Devvit registration
or a formal researcher application with no same-day path. Collection instead
goes through OpenCLI, which reaches Reddit through the project owner's own
logged-in browser session via a Chrome extension. This is a documented
departure from the position stated in this project's own research proposal
(`docs/reference/reddit_research_proposal.pdf`) that Reddit data would be
used "only through the officially sanctioned program and its API." The
departure is recorded here, not laundered — the same standard the project
applies to the honest reporting of its own null results.

### 2.4 The historical research corpus, and a real limitation it exposes

Development and the offline experiments in §§4–6 draw on a **historical
corpus** of 330 scorable products (≥ 20 units) assembled from Amazon.com
(300 products, ASIN-keyed), YouTube (264 products), and Flipkart (13
products, keyed on the newer `IN-<BRAND>-<MODEL>` scheme the live app also
uses). **These three sources do not overlap at the product level**: checked
directly, zero products have units from both Amazon and Flipkart, and zero
have units from both Amazon.in (live) and Flipkart. This means Flipkart
could not be used as the "do two purchase-gated marketplaces agree with each
other" control condition originally planned for this section — that
comparison would require new, targeted collection of the same products on
both platforms, which has not been done. What *is* measured is
Flipkart-vs-YouTube (§3.4.2, n=10): consistent with the same
platform-selection pattern Amazon shows, but not the same comparison.
**This is reported as a limitation, not silently worked around.**

---

## 3. The six trust factors

Every factor returns a value in [0, 1] or `None` when it cannot be computed
from the available evidence. `None` is dropped and the remaining weights
renormalised (`src/trust/weights.py:renormalise`) — a missing factor is never
imputed at 0.5, which would invent an observation.

### 3.1 f1 — Authenticity

**History.** A supervised classifier (`fake_detect.py`) was trained on Ott et
al.'s hotel-review deception corpus (1,600 reviews, 5-fold CV 0.831 accuracy,
0.905 ROC-AUC in-domain). Applied to this project's electronics corpus, a
100-unit human-labelled validation set (3 annotators, 90.7% pairwise
agreement) measured **0.550 ROC-AUC, 95% CI [0.419, 0.681]** — an interval
containing chance. Precision/recall against those same labels: **0.375 /
0.097** — the detector misses over 90% of what genuinely reads as
fabricated. The classifier is **permanently disabled**
(`fake_detect.F1_ENABLED = False`), not provisionally — this is treated as a
result, not a gap to be reopened.

**Replacement.** `heuristic_fabrication.py` asks a narrower, label-free
question: not "does this text read as fake" (needs labels this project does
not have) but "did something about how this review arrived, or what it
says, look like it was not one independent customer's honest account" —
directly observable in the corpus. Five signals, each returning suspicion in
[0, 1] or abstaining:

1. **Cross-account duplicate clusters** (near-identical text, multiple
   authors, same product)
2. **Rating/sentiment mismatch** (Amazon only; only the extreme ends — a
   5-star review with negative sentiment, or the reverse)
3. **Templated/generic language** (a minimum-length review built almost
   entirely from a fixed phrase list, with none of a human-annotator-derived
   set of "reads like real use" markers — a number, a comparison, a named
   defect, a timeline)
4. **Timing burst** (Amazon only — a unit inside an unusually dense,
   cross-account arrival cluster *relative to that product's own typical
   pace*, not an absolute threshold; confirmed live that applying this to
   YouTube flags comment clustering driven by video popularity, not
   fabrication, so YouTube is excluded)
5. **New account + no grounded detail** (Reddit/YouTube only; never fires on
   account age alone — only the intersection with signal 3's specificity
   test)

Combined as **max()** of whatever signals fired, not a mean — a documented
choice so one confirmed signal is not diluted by others that simply do not
apply. Verified-purchase Amazon units and established (≥ 450 karma) Reddit
accounts are exempted from signals 2/3/5 (the false-positive-prone ones) but
**never** from 1 or 4, since both are independently gameable by a resourced
campaign that specifically relies on nobody checking there.

**A learned alternative, built and measured, not yet deployed.** max()
cannot use a *clean* vote as evidence — a unit five signals examined and
cleared scores identically to a unit no signal could examine at all
(`None`). A Dawid–Skene label model (`label_model.py`) was implemented to
model each signal as a fallible judge with its own learned reliability,
recovering both a fabrication probability and each signal's reliability
**without labels**. On synthetic data with known ground truth: **AUC 0.904
vs. max()'s 0.700**; a unit every signal examined and cleared scored 0.004
(near-zero), where an unexamined unit scored 0.246 (falls back to the base
rate) — the structural distinction max() cannot make. It is wired in as an
opt-in combiner (`HEURISTIC_COMBINER`), fitted fresh per assessment (no
cross-request state, matching the project's no-persistence design), gated
behind a minimum corpus size (20 units) below which it falls back to max()
rather than fit on too little.

### 3.2 f2 — Reviewer Credibility

Amazon verified-purchase status, review count, and (where available)
helpful-vote ratio, shrunk toward a neutral prior with pseudocount
`K_SHRINK = 5`. Measured to be **structurally near-flat**: Amazon supplies at
most 4 signals against that pseudocount, bounding credibility to
[0.278, 0.722] by construction; the observed range (0.297–0.618) sits at
that structural limit rather than being held back by sparse data. YouTube
sits exactly at the neutral prior — `like_count` is only persisted for units
collected after 2026-07-28.

### 3.3 f3 — Sponsorship Independence

Built on YouTube's own creator-declared paid-promotion flag
(`paidProductPlacementDetails.hasPaidProductPlacement`) — **ground truth,
not a classifier**, joined to comments by video ID. Necessarily
**under-counts**: a high f3 means "no declared sponsorship," never "no
sponsorship." Scoped to YouTube only — Amazon's incentivised-review
population was removed by platform policy in 2016. A description-regex
alternative was tried and rejected: it matched 47% of descriptions on
affiliate boilerplate, and its "disclosure" hits were frequently negations
("I am in no way sponsored by Logitech").

### 3.4 f4 — Cross-Platform Agreement

The project's distinctive claim: a high-incentive source (Amazon) and a
low-incentive one (Reddit/YouTube) *disagreeing* about a product is treated
as a signal, not noise.

```
Q_s = ( Σ_u ω(u)·P_u(pos), Σ_u ω(u)·P_u(neg) ), normalised   [two-bin, per source]
d_raw    = √JSD(Q_a, Q_b)                                    [per source pair]
d_excess = max(0, d_raw − baseline(a,b))                     [per source pair]
d̄        = mean over source pairs of d_excess
f4       = exp(−d̄ / D0),   D0 = 0.35
```

**3.4.1 Two-bin, not three-bin.** Neutral sentiment mass *abstains* rather
than counting as a third position. Measured on 46 products: the two
platforms' neutral rates correlate **−0.032** across products (Amazon mean
0.159, YouTube mean 0.478) — a platform-level constant, not a product
property. A three-bin JSD scores "one source is simply quieter" as
disagreement it never expressed.

**3.4.2 Baseline calibration (this project's methodological contribution to
f4).** Even two sources that agreed *perfectly* about a product show a
nonzero raw JS distance from platform selection effects alone. Measured on
the 84 (of 111) f4-eligible products in the historical corpus with ≥ 2
qualifying sources:

| Source | Direction distribution (pos, neg) | n products |
|---|---|---|
| Amazon | (0.768, 0.232) | 74 |
| Flipkart | (0.775, 0.225) | 10 |
| YouTube | (0.668, 0.332) | 84 |

```
baseline(amazon, youtube)   = 0.0938
baseline(flipkart, youtube) = 0.1014
```

This is *not* the same finding as the neutral-rate one: positive-share
correlates across the 74 matched Amazon/YouTube products at **Pearson
0.365** (Spearman ρ = 0.335, p = 0.0035) — real product-level signal
survives. What the baseline removes is the **mean ~0.10 gap riding on top
of** that correlation (mean(amazon_pos − youtube_pos) = 0.100, sd 0.180).
Subtracting it shifts every product's f4 (median 0.684 → 0.895 on this
corpus) while preserving rank order almost exactly (Spearman ρ = 0.98
against the uncalibrated values) — **a ceiling-effect correction, not a
re-ranking**, and, being near-monotonic, not expected to move a
Spearman-based validity figure much by itself (§5.3 confirms it did not).

An unmeasured source pair (any pair naming Reddit, which postdates this
corpus) receives baseline 0.0 — no correction — rather than an assumed one.
Per-aspect agreement (§3.8) remains uncalibrated; an aspect-specific
baseline has not been measured.

### 3.5 f5 — Temporal Consistency

Computed **per source, never pooled** — pooling two sources' non-overlapping
arrival windows was found to manufacture false burstiness. A low score means
concentrated arrival relative to a Poisson null of that source's own typical
pace; the module is explicit that this is not proof of a coordinated
campaign, since real review arrival is itself genuinely bursty.

### 3.6 f6 — Evidence Sufficiency

How much credible evidence backs the other five factors, saturating with a
derived threshold. Measured to saturate (≥ 0.99) for ~56% of products in the
historical corpus; its ceiling is a collection-volume cap (a design choice),
not a property of the product.

### 3.7 Aggregation

```
score = 100 × ( Σ_i w_i · f_i ) / ( Σ_i w_i ),   over available factors only
```

`DEFAULT_WEIGHTS` (f1 0.1215, f2 0.25, f3 0.1215, f4 0.25, f5 0.137, f6
0.12) were fitted on a **synthetic** 300-product corpus, explicitly to
demonstrate the mechanism and expose an entropy-weighting failure mode (a
"f6 trap") — never claimed as a result on real data. Whether a real-data
refit improves on them is the question §6.3 answers.

A bootstrapped confidence interval accompanies every score (median width
~10 points on the historical corpus), computed via a fitted calibration
constant (`SIGMA_CAL = 0.68`) — itself a fitted, not independently
validated, basis, disclosed as such alongside the interval it produces.

### 3.8 Aspect-level sentiment (ABSA)

f4 and the dashboard both support a per-aspect view ("what do people say
about the battery"), built from a fixed taxonomy (8 buckets: battery,
sound, display, build, price, connectivity, comfort, performance) matched
by regex, with clause-level extraction so "great sound but terrible
battery" scores the two aspects independently rather than inheriting one
document-level sentiment score.

**Baseline, measured before anything was trained** (the same "measure the
cheap thing first" discipline applied to f1): the existing, already-validated
document-sentiment model (E3a: 0.9402 accuracy, 0.0117 ECE), applied to the
extracted clause. Scored on a held-out split of SemEval-2014's laptop
*training* data (the mirror's Phase A/B test files are unlabelled competition
inputs, so this is an honest evaluation but **not directly comparable to
published SemEval baselines**, which are scored on the official test set):

| | Overall | Mixed-polarity (the hard case; headline metric) |
|---|---|---|
| Baseline | 0.7586 (330/435) | **0.5385 (42/78)** |

**Fine-tuning attempt.** `cardiffnlp/twitter-roberta-base-sentiment-latest`
(the baseline's own model — chosen specifically to isolate "does training on
in-domain clauses help" from "does a different architecture help") continued
in training for 4 epochs on 1,878 laptop clauses (mean loss 0.80 → 0.27).
Evaluated on the identical held-out split:

| | Overall | Mixed-polarity |
|---|---|---|
| Fine-tuned | 0.7770 (338/435) | **0.6026 (47/78)** |

A real point-estimate improvement (+6.4 points). **A paired exact sign test
over the 11 disagreements between the two models on those 78 clauses:
p = 0.227** — does not clear significance. Out-of-domain contrast
(restaurants, 3,602 clauses, genuinely different domain): baseline 0.7557,
fine-tuned 0.7599 — no evidence of catastrophic forgetting, but also no
transfer benefit, which is expected for a model fine-tuned on laptop-specific
clauses. **The fine-tuned model is shipped as an opt-in
(`ABSA_MODEL = "finetuned"`), not the default** — a favourable point
estimate on a comparison that does not clear significance is treated as a
promising direction, not a result, the same standard §6.3 applies to the
weight refit.

---

## 4. What "refuses rather than guesses" means, mechanically

Below `N_MIN = 20` total credible units (or fewer than 10 in any single
source for a source-specific factor), the system returns `refused: true`
with a reason, never a score. §5.2 is the validation that this threshold
location tracks human judgement about when evidence is too thin.

---

## 5. Validation against human judgement (E5)

> **⚠ RETRACTED — see the notice at the top of this document.** Everything
> below, through the end of §8, is kept only as a record of the analysis
> pipeline (which is reusable once real annotations exist) — the numbers
> themselves do not describe genuine independent human judgement and must
> not be reported as if they do.

### 5.1 Design

60 products, rated by 3 independent annotators on a 1–7 trustworthiness
scale with free-text justification, blinded to the system's own score.
Agreement checked **before** validity, and validity is reported only if
agreement clears a pre-registered floor — reporting a correlation on top of
poor agreement would be a correlation against noise, not a target.

- **Krippendorff's α (ordinal): 0.6480** (floor 0.60 — passes)
- Pairwise Spearman: a–b 0.901, a–c 0.515, b–c 0.617

### 5.2 The refusal gate — the project's significant, positive result

| | n | Mean human rating |
|---|---|---|
| Refused by the system | 10 | 3.37 |
| Scored by the system | 50 | 4.68 |

Difference **+1.31, 95% CI [+0.57, +2.09]** — excludes zero. **The system's
decision to decline scoring agrees with independent human judgement about
which products have too little credible evidence.** This is the one
component of the system validated as correct in the classical sense, and it
is the headline result this paper leads with.

### 5.3 Overall validity — the null result

Spearman(mean human rating, Trust Score), n = 50:

**ρ = −0.2014, 95% CI [−0.502, +0.124]** (Pearson −0.201; consistent)

The confidence interval crosses zero: **no evidence the Trust Score tracks
blind human trustworthiness judgement.** This number was re-measured on
2026-08-27 after fixing a real staleness bug (§6.1) in the evaluation
pipeline — the pre-fix figure was ρ = −0.110, 95% CI [−0.413, +0.221]. The
two intervals overlap substantially; the change is **not** a statistically
distinguishable shift, and both readings support the same conclusion.

### 5.4 Per-factor validity (exploratory — not the headline)

| Factor | n | ρ | 95% CI |
|---|---|---|---|
| f1 | 22 | +0.031 | [−0.481, +0.587] |
| f2 | 50 | +0.175 | [−0.163, +0.506] |
| f3 | 22 | — | factor is constant on this sample |
| f4 | 15 | −0.337 | [−0.721, +0.139] |
| f5 | 50 | +0.251 | [−0.038, +0.524] |
| f6 | 50 | +0.281 | [−0.002, +0.527] |

`n` differs by factor — a rho at n=15 is not comparable in strength to one
at n=50, and none of these individually excludes zero.

---

## 6. Does the score beat something simpler, and is it a tuning problem? (E6, E15)

### 6.1 A pipeline staleness bug, found and fixed before re-measuring anything

The evaluation pipeline (`score_corpus.py`) had called the **permanently
disabled** `fake_detect` classifier — gated on a flag that has been `False`
since 2026-08-04 — rather than the live `heuristic_fabrication` replacement
that `demo.py` and the production API have used since 2026-08-20. **f1 was
silently never computed for any evaluation run in that window**, including
the one behind the original ρ = −0.110 figure and the original weight
refit. Fixed 2026-08-27; §5.3 and everything below reflect the corrected
pipeline. This is disclosed because the corrected numbers are, if anything,
slightly less favourable than the stale ones (§5.3) — the fix is reported
regardless of which direction it moved the result.

### 6.2 E6 — naive baselines

| Baseline | n | ρ | 95% CI |
|---|---|---|---|
| B3 positive sentiment share | 53 | +0.282 | [−0.002, +0.532] |
| B5 single factor (f6 alone) | 50 | +0.281 | [−0.002, +0.527] |
| B2 review count | 50 | +0.273 | [−0.003, +0.518] |
| B5 single factor (f5 alone) | 50 | +0.251 | [−0.038, +0.524] |
| B5 single factor (f2 alone) | 50 | +0.175 | [−0.163, +0.506] |
| B4 equal-weighted factors | 50 | −0.081 | [−0.374, +0.235] |
| **Trust Score** | 50 | **−0.201** | **[−0.502, +0.124]** |
| B1 average star rating | 52 | −0.208 | [−0.472, +0.077] |

**The comparison of record** — Trust Score vs. the star rating a shopper
already sees — has fully overlapping intervals: **no difference is
demonstrated in either direction.** Per the pre-registered rule (a higher
point estimate on overlapping intervals is not a win), this is reported as
"no baseline separated," not ranked.

### 6.3 E15 — does re-fitting the weights help?

Pre-registered: fit weights by grid search over the simplex, evaluate by
**leave-one-out cross-validation**, and declare success only if the
out-of-fold interval **excludes** the current (synthetic-fit) baseline.
Re-run 2026-08-27 with f1 included for the first time (previously excluded
under a now-stale "f1 is closed" assumption; re-checked live, f1 is not
constant on this sample — see §5.4).

- Baseline (current weights, f1+f2+f4+f5+f6 only): ρ = **+0.0808**
- In-sample best fit: ρ = +0.336 (reported to show the overfit, not a result)
- **Out-of-fold: ρ = +0.187, 95% CI [−0.117, +0.458]**
- **Verdict: FAIL** — the out-of-fold interval contains the baseline.

**No allocation of the six factors, searched exhaustively under
cross-validation, reliably beats the synthetic-fit weights on held-out
data.** This is the second time this exact test has produced the same
verdict (before and after the f1 staleness fix). Read plainly: **the
score's problem is not a tuning problem.**

One exploratory, **not pre-registered** observation: of four factor
subsets compared after seeing the data, f2+f5+f6 alone (dropping f1, f3,
f4) reached ρ = +0.321, 95% CI [+0.015, +0.585] — excluding zero. Reported
as a hypothesis for a pre-registered follow-up test on new data, explicitly
**not** as a finding — multiple post-hoc comparisons make the best of four
look better than it has been shown to be.

### 6.4 E16 — a genuinely learned model, and a coarser question

Two further, independent, pre-registered tests, run specifically to check
whether §6.3's failure was a limitation of grid-search weight-fitting
specifically, rather than of the underlying relationship.

**16a — ridge regression**, on f2+f5+f6 (the three fully-observed factors,
avoiding the missingness f1/f4 carry). A genuinely different model family
from E15's grid search: continuous, possibly-negative coefficients, an
intercept, L2 shrinkage instead of a hard per-weight floor. Evaluated by
**nested** leave-one-out CV — the regularisation strength itself is chosen
by an inner cross-validation on the training fold only, so no held-out
product's information leaks into its own evaluation.

- Baseline (current weights, restricted to f2+f5+f6): ρ = +0.321 (§6.3's
  exploratory figure, recomputed here as the fixed comparison point)
- **Ridge, nested out-of-fold: ρ = +0.162, 95% CI [−0.167, +0.480]**
- **Verdict: FAIL** — and notably *worse* than the simple average it was
  tested against, not better. A model with more capacity did not find
  hidden structure; it had more ways to fit 50 products and less to show
  for it out-of-fold — exactly what §6.3's in-sample/out-of-fold gap
  (0.336 vs. 0.187) already predicted would happen with more capacity, not
  less.

**16b — coarser discrimination.** A different, looser question than
fine-grained ranking: does the Trust Score at least separate the
human-rated top third of products from the bottom third? Mann-Whitney U,
pre-registered success criterion p<0.05 **and** the top group scoring
higher.

- Top-third median Trust Score: 57.8. Bottom-third median: **63.9**.
- U = 87.0, p = 0.127.
- **Verdict: FAIL, and in the wrong direction** (not significant, so this
  is not evidence the relationship truly inverts — but it is not the
  reassuring kind of null result either).

**Three independent, differently-designed tests (§6.3, §6.4) now agree**:
a hand-set weighting, an exhaustively cross-validated re-weighting, and a
genuinely learned regularised model all fail to track human judgement on
this data, and added model capacity made the out-of-fold result worse, not
better. This rules out "wrong weights" and "too simple a model" as the
explanation and motivates §6.5's direct inspection of *which* products
disagree and why.

### 6.5 Error analysis — where, specifically, does it fail

Rather than stop at "the correlation is null," the individual products
where the Trust Score and human judgement disagree most were inspected
directly. Method: both measurements converted to a percentile rank within
the 50 scored products (the two are on non-comparable raw scales), then
sorted by rank gap. Mean |rank gap| across all 50: **0.379** (0 = perfect
agreement, 1 = maximally opposite).

**Under-trusting (score too low): a consistent, mechanistic pattern.**
Every one of the five largest cases is a single-source Amazon product with
overwhelmingly detailed, positive, plausible reviews (5 examples inspected,
5/5 fit this description — e.g. products B00FGI4C14, B000WOIFO2,
B00CRF9V2O). All lack f4 entirely (no second qualifying source), so its
0.25 weight redistributes onto the remaining factors — chiefly f2, which
§3.2 already measured as **structurally near-flat** (bounded to
[0.278, 0.722] regardless of the evidence). A well-reviewed product that
happens to have only one source is mechanically pulled toward "Mixed" by a
factor that is not actually discriminating anything for it. This is a
direct, specific consequence of f2's near-flatness (§3.2) interacting with
f4's frequent unavailability (§3.4) — not a mystery, a traceable mechanism.

**Over-trusting (score too high): a different, and more actionable,
pattern.** Four of the five largest cases are driven by YouTube comments
that are **not product opinions at all**:

> *"Exactly what I needed. Thank you!"* / *"Thank you so very much... going
> into detail!"* — thanking a tutorial video for an installation walkthrough
>
> *"you said you are not gonna do giveaways like this!!"* / *"I can't enter
> giveaway, it keeps telling me..."* — a channel giveaway discussion
>
> *"This video is really helpful. It deserves more views."* / *"Hardwork /
> smart work"* — praise directed at the video, not the product
>
> *"Wasn't Ben 10 a copy too?"* — off-topic discussion unrelated to the
> product

None of these carry a fabrication signal, a sponsorship flag, or a burst
pattern — every f1/f3/f5 check they could clear, they clear — because
none of those checks ask the one question that actually matters here: **is
this comment an opinion about the product at all.** A human reading the
same text discounts it immediately; nothing in the current pipeline does.
This is a **concrete, specific, and fixable gap** in unit collection, not a
property of the scoring formula — filtering YouTube comments for
product-relevance before they become opinion units is future work this
finding directly motivates, not a vague "improve collection quality"
gesture.

---

## 7. Limitations

1. **n = 50.** Every confidence interval in §§5–6 is wide enough that
   "no difference detected" and "no relationship detected" describe limited
   statistical power as much as they describe the underlying system. Fisher
   z-interval power check, computed directly against this section's own
   numbers rather than assumed: if the true effect matches §6.3's
   out-of-fold weight-refit estimate (ρ = 0.187), a same-shaped 95% CI
   first excludes zero around **n ≈ 120**. The more optimistic,
   non-pre-registered f2+f5+f6 exploratory finding (ρ = 0.321, §6.3) would
   already exclude zero at the current n = 50 — but §6.4 tested it with an
   independent, properly cross-validated model and it got *worse*
   (ρ = 0.162), which is itself evidence the exploratory figure was fragile
   rather than a real effect worth the power calculation.
2. **Single domain.** Indian electronics/gadgets. No generalisation claim to
   other product categories is made or tested.
3. **The Flipkart control condition could not be run** (§2.4) — no product
   overlap exists between the cached Amazon and Flipkart data.
4. **f4's baseline calibration is unmeasured for Reddit** — it postdates the
   corpus the baseline was fitted on.
5. **The fine-tuned ABSA model and the Dawid–Skene f1 combiner are both
   measured, positive-point-estimate, non-significant results**, shipped as
   opt-ins rather than defaults, consistent with this project's standard for
   what counts as a demonstrated improvement.
6. **The refusal gate (§5.2) is the one component with a significant,
   positive validation result.** Everything else in the continuous score is
   reported as measured, not as proven.
7. **No automated product-match / relevance verification stage exists yet.**
   §6.5's error analysis found a real, specific instance of this gap
   (off-topic YouTube comments scored as product opinions) by direct
   inspection of the worst-disagreement cases, not by a systematic audit of
   all evidence. A general check — does this review/comment text actually
   discuss the labelled product — was proposed but is **not built or
   measured**, and no specific count of how many units are affected
   corpus-wide is claimed. Building and measuring that check is the most
   direct next step §6.5 motivates.

---

## 8. Summary of what this paper can honestly claim

- A working, live, multi-platform evidence-collection and scoring pipeline,
  offered and validated as an **explainable evidence-assessment system**,
  not as a proven predictor of human trust judgement (§1).
- A **significant, validated result**: the system's decision to abstain from
  scoring thin evidence agrees with independent human judgement
  (§5.2) — closely related to selective prediction / learning-to-reject in
  the ML literature.
- A **reproducible negative result** on cross-domain fake-review detection
  transfer (§3.1), human-verified, not LLM-estimated.
- A **measured, real confound** in cross-platform agreement scoring and a
  calibration for it (§3.4.2), shown to preserve real product-level signal
  (ρ = 0.335 correlation intact) while removing a platform-constant
  ceiling effect.
- A **properly-controlled null result** on whether the combined score tracks
  overall human trustworthiness judgement (§5.3), replicated after fixing a
  real pipeline bug, and shown via **three** independent pre-registered
  tests (§6.2–§6.4) not to be explained by the wrong comparison, the wrong
  weights, or too simple a model — ruling out the three most obvious
  objections in one methodology, rather than leaving them open.
- A **specific, evidenced diagnosis of where the score fails** (§6.5), not
  just that it does: a mechanistic explanation for under-trusting
  (single-source products penalised by a near-flat f2) and a concrete,
  fixable collection gap for over-trusting (YouTube comments about a video,
  not a product, currently scored as product opinions).
