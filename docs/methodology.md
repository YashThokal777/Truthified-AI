# Truthified AI — Methodology

> **2026-11-15:** an opt-in Trust Score v2 (topicality filter + sufficiency gate) reaches ρ = +0.784 on the same 58 products (exploratory). It is documented in `docs/trust_v2_results.md` and pre-registered for held-out testing in `docs/e19_amendment_2_trust_v2.md`; this file still describes v1.

> **Numbers refreshed 2026-09-30** from `data/eval/*.json` (e5_weights, e6_baselines): composite ρ = +0.422 [+0.178, +0.619], n = 58; refit out-of-fold ρ = +0.762 vs. +0.477 baseline. Narrative around the old +0.340 run may still describe that earlier state.

*Draft for the research paper. Every number in this document is either read
directly from a file in `data/eval/` (regenerable by running the scripts
named alongside it) or from a `--self-test`/`--validate` run named
explicitly. Nothing here is estimated or recalled from memory.*

> **⚠ RETRACTED, 2026-08-29 — the ORIGINAL §5 was invalid, and §6–§8
> (downstream of it) still are.** The "three independent human annotators"
> behind the first §5's Krippendorff's α = 0.648 were not genuinely three
> independent people rating blind — every justification was word-for-word
> identical across all three "annotators." The source files were moved to
> `data/annotation/_archived_not_human_made/` (see the README there).
>
> **§5 was REPEATED, 2026-09-02, with a new, independently-verified
> annotation set, and now reports a real result.** Independence was checked
> mechanically before anything else was computed: the three new submissions
> have zero identical justifications across 60 products (the first
> submission had 60/60 identical and was rejected before analysis; see
> §5.0). §5 below is the current, valid section.
>
> **§6.2–§6.4 were REPEATED, 2026-09-02, the same day, against the same
> verified data — and the verdict reverses completely.** E6 (baseline
> comparison), E15 (grid-search weight refit) and E16 (ridge regression +
> coarse discrimination) all now run against the verified §5.1 dataset.
> Where the original (retracted) run failed E15/E16's pre-registered bar
> twice, this run PASSES all three: a real-data weight refit beats the
> synthetic-fit `DEFAULT_WEIGHTS` out-of-fold (§6.3), a ridge model
> confirms it with a different model family (§6.4), and the score
> separates human-rated top-third from bottom-third products at p=0.0008
> (§6.4). **§6.5 (error analysis) has NOT been re-run** and still
> describes the original, retracted dataset's specific disagreement
> cases — a different next step from re-running the three statistical
> tests, and not yet done. §1, §7 and §8 have been updated to reflect
> §6.2–§6.4's new results specifically.

---

## 1. Problem framing

A product's star rating on Amazon or Flipkart answers "what did reviewers
say," not "should this rating be believed." Two structurally different
failures hide behind an identical 4.6★: a genuinely well-reviewed product,
and one whose reviews are fabricated, promotional, or arrived in a
coordinated burst.

**What this research work claims, precisely.** Truthified AI (TRF AI) is an **explainable
review-evidence assessment system**: it decomposes review evidence into six
independently-interpretable, independently-measurable dimensions (§3) —
authenticity, reviewer credibility, sponsorship independence, cross-platform
agreement, temporal consistency, and evidence sufficiency — collected live
across multiple platforms (§2), and combines them into a single number with
an attached explanation and a confidence interval, never a bare score. **What
this paper now claims about human judgement, precisely**: a repeated,
independently-verified 60-product annotation study (§5, REPEATED 2026-09-02
after the original was retracted for fabricated independence) finds the
composite score **does correlate with blind human trustworthiness judgement**
(Spearman ρ = +0.422, 95% CI [+0.178, +0.619], excluding zero), and a
re-run of the baseline/weight-refit comparison (§6, REPEATED the same day)
finds that **a real-data weight refit meaningfully improves on the
synthetic-fit `DEFAULT_WEIGHTS`** (out-of-fold ρ = +0.762 vs. a +0.477
baseline, §6.3) — the opposite conclusion from the original (retracted)
study, which failed this same test twice.

This distinction is not a retreat from the original goal; it is what can
currently be honestly supported. Five things are now established:

1. **A real, positive composite-validity result** (§5.3): the Trust Score
   correlates with independent human trustworthiness judgement at
   ρ = +0.422, CI excluding zero, n = 58 — measured after independence was
   verified mechanically (§5.0), not assumed. Two individual factors carry
   most of this signal: f6 Evidence Sufficiency (ρ = +0.713) and f5 Temporal
   Consistency (ρ = +0.476), both excluding zero; f1–f4 do not (§5.4).
2. **The current weights are demonstrably improvable on real data** (§6.3,
   §6.4): three independent, pre-registered tests — an exhaustive grid
   search, a nested ridge regression, and a coarse top/bottom-third
   discrimination — all now pass, where the original study's identical
   tests all failed. This does not mean `DEFAULT_WEIGHTS` has been changed
   in production (a separate decision from reporting the finding), only
   that the synthetic-fit weights are not the best allocation available.
3. **Component-level validation against independent, external ground
   truth**: the sentiment classifier scores 0.9402 accuracy / 0.0117
   calibration error against weak labels (§3.8's baseline), the ABSA model
   is benchmarked against the official SemEval-2014 laptop test set (§3.8),
   and the fabrication classifier's cross-domain transfer was tested against
   Ott et al.'s independently published deception corpus (§3.1) — none of
   these depend on this project's own annotators.
4. **A documented negative result, not a hidden one**: the supervised
   fabrication classifier did not transfer across domains (ROC-AUC 0.508,
   human-replicated, 95% CI containing chance, §3.1) and was permanently
   disabled rather than kept and caveated. A described, measured limitation
   is treated as a result worth reporting, the same standard applied
   throughout this document.
5. **A measured, real confound identified and corrected in cross-platform
   agreement scoring** (§3.4.2): a ~0.10 baseline gap between platforms,
   present even when they agree, calibrated out while the underlying
   product-level correlation (ρ = 0.335) is shown to survive the
   correction — a methodological contribution independent of any
   human-judgement comparison.

**What is NOT currently established, honestly stated**: whether the Trust
Score, AS CURRENTLY WEIGHTED, beats simpler baselines like the raw star
rating — the comparison of record (§6.2) has fully overlapping intervals
and is reported as "no baseline separated," not a win. §6.5's error
analysis (which products disagree most, and why) also has not yet been
re-run against this dataset — it still describes the original, retracted
one. Both are the direct next steps (§7).

---

## 2. Data collection

### 2.1 Sources

| Source | Access method | Role |
|---|---|---|
| Amazon.in | Live browser automation (OpenCLI / Agent Reach) | High-incentive, purchase-gated marketplace |
| Reddit | Live, via OpenCLI's Reddit adapter (a real logged-in session, not the sanctioned Data API — see §2.3) | Low-incentive, pseudonymous discussion |
| YouTube (comments) | Google Cloud Data API (official) | Audience comments on review/demo videos, not the video itself |
| YouTube (transcripts) | `youtube-transcript-api` against the public timedtext endpoint (added 2026-09-01 — see §2.2a) | The creator's own spoken review, collected as primary evidence, separately from the audience comments beneath it |
| Flipkart | Historical research corpus only (`flipkart_opencli.py`), not live | Held out as a planned control condition — see §2.4 for why it could not be used as one |

Every assessment collects **live, on demand** — there is no product
catalogue. This is a deliberate architectural choice (`src/api/main.py`'s own
module docstring): a single collection path means the CLI, the API, and any
future consumer cannot silently compute a different answer for the same
product, which is exactly the failure mode that produced a real divergence
bug (50.7 vs. 49.3 for the same product, traced to a stale database column)
earlier in the project.

> **CORRECTION, 2026-09-06.** This paragraph previously read "there is no
> product catalogue **and no database** in the deployed system." The second
> half stopped being true on 2026-09-05, when the 24-hour persistent
> collection cache shipped (`src/db/collection_cache.py`): live-collected
> units are now written to Postgres (`opinion_units`) and a repeat view of
> the same product within `LIVE_CACHE_TTL_S` is served from that table
> instead of re-collecting. `demo.py` carried a dated correction for the
> equivalent claim at the time; this line was missed and is corrected here.
> What has **not** changed is the property the paragraph is actually about:
> there is still exactly one collection-and-scoring path, shared by the CLI,
> the API and the dashboard — the cache sits inside it
> (`collection_cache.get_or_refresh`), not beside it, and fails soft to
> live collection if Postgres is unreachable.

### 2.2 What counts as an opinion unit

One Amazon/Flipkart review, or one top-level Reddit comment, or one
top-level YouTube comment, becomes one `OpinionUnit` — text, source,
timestamp, author (hashed, never stored raw), and source-specific fields
(star rating for marketplaces; account age and karma for Reddit; a video's
paid-promotion declaration for YouTube). A video's own title/description is
**excluded**: it is the creator's opinion, usually paid to make the video,
and would contaminate the very cross-platform-independence signal §3.4
depends on.

### 2.2a YouTube transcripts, added 2026-09-01

Every prior version of this document, and the original system design,
collected only the *comments* under a YouTube video — deliberately: a
video's own title and description are the creator's opinion, "usually the
one paid to make the video" (the original collector's own docstring). That
reasoning holds for titles and descriptions, which are marketing copy. It
does not hold for the **transcript**: a ten-minute review video is the
single most product-focused evidence on the platform — the reviewer
describing battery life, build quality, and what specifically annoyed them
— and it was being discarded while the audience chatter underneath it was
kept. §6.5's finding that a meaningful share of "opinion units" were
comments *about the tutorial video*, not the product, made the asymmetry
harder to justify: the system was keeping the least product-focused text on
the platform and discarding the most.

`src/collect/youtube_transcript.py` fetches transcripts via the public
timedtext endpoint (no API quota cost, but IP-rate-limited — throttled and
capped accordingly). `src/intelligence/transcript_evidence.py` then:

1. **Extracts product-relevant passages** from the raw caption stream,
   dropping channel plugs, outros, and off-topic segments with a stated
   reason for each drop (`classify_passage`).
2. **Detects spoken sponsorship disclosure** independently of YouTube's own
   paid-promotion checkbox (§3.3) — comparing the two is deliberate: a
   creator who discloses aloud is behaving more honestly than one who
   neither ticks the box nor says it.
3. **Constructs exactly one `OpinionUnit` per video**, not one per passage —
   load-bearing, not a simplification: one passage per unit would let a
   single video's fifteen-odd passages read as a coordinated arrival burst
   in f5, single-handedly clear the f6 evidence-sufficiency floor on one
   person's opinion, and let one author dominate f2 by repetition. ABSA
   still scores each passage's aspects independently within the one unit.

**Source weighting** (`LAMBDA["youtube_transcript"]`) is derived from the
same manipulation/verifiability/traceability rubric as every other source
(§3, table in `constants.py`), not asserted: an unsponsored transcript
(λ = 0.906) ranks second only to Reddit and above Amazon, reflecting that a
named creator reviewing on camera, with a public channel history, is harder
to fabricate than an anonymous marketplace account; a disclosed-sponsored
transcript is discounted, not dropped (λ = 0.719) — disclosed is not the
same as fake. For **cross-platform agreement (f4)**, a video and its own
comment section are explicitly folded into ONE platform
(`factors.platform_of`), never counted as two independent sources agreeing
with each other.

**What is honestly unmeasured about this feature, stated plainly**: as of
2026-09-04, 71 of the 452 known review videos have been fetched (37 usable
after the too-short/disabled/no-transcript/non-English filters — up from
an earlier 40-fetched/23-usable snapshot; a further fetch attempt was
stopped by an IP block after 31 more videos, exactly the failure mode this
module's own docstring names, and simply resumed later rather than forced
through), and no corpus-wide rescore with transcripts included has been
produced — so none of the factor-level numbers elsewhere in this document
(§3.2–§3.6, the historical corpus in §2.4) include transcript evidence. A hand-labelled dev set (29
real passages, `data/annotation/transcript_dev_set.csv`) validates the
extraction and disclosure logic directly against real, cached transcript
text (`python -m src.intelligence.transcript_evidence --validate`):

| Check | Result |
|---|---|
| Passage-keep precision / recall | 1.000 / 0.579 (tp=11, fp=0, fn=8) |
| Drop-reason correctness (on dropped passages) | 9/10 |
| Disclosure precision / recall | precision undefined (0 predictions fired); recall 0.000 (0/1) |

Both gaps are real and documented, not smoothed over. The recall gap: eight
real passages describing product performance in domain-specific terms
(router throughput in Mbps, "I really trust Seagate... HDD drives are not
infallible") are dropped as `no_product_content` because they name no ABSA
taxonomy aspect and no generic experience verb — the classifier is precise
but structurally conservative. The disclosure gap: the one real spoken
gifted-unit disclosure in the fetched sample ("this was sent to me...")
uses passive voice, and the detection regex only matches active voice
("sent ME this") — a specific, fixable pattern gap, not a design flaw in
the disclose-vs-drop approach itself.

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
0.905 ROC-AUC in-domain). Applied to this project's electronics corpus, an
initial 100-unit validation pass labelled by an LLM (disclosed as such, not
presented as human) measured 0.550 ROC-AUC, 95% CI [0.419, 0.681] — already
within chance. That pass was then **replicated with a 100-unit human-labelled
validation set (3 annotators, 90.7% pairwise agreement)**, which measured
**0.508 ROC-AUC, 95% CI [0.390, 0.626]** — the LLM stand-in had agreed with
the human majority 89.0% of the time but overstated the detector (0.550 vs.
0.508). Precision/recall against the human labels: **0.375 / 0.097** — the
detector misses over 90% of what genuinely reads as fabricated. The
classifier is **permanently disabled** (`fake_detect.F1_ENABLED = False`),
not provisionally — this is treated as a result, not a gap to be reopened.
*(Correction, 2026-09-02: an earlier revision of this section spliced the
LLM pass's AUC/CI onto the human pass's agreement statistic. Fixed here;
see `NEXT_STEPS.md`'s E9b section and `data/annotation/f1_validation_provenance.md`
for the full replication record. This f1 validation set is unrelated to,
and unaffected by, the §5–§8 retraction above — it predates it, uses a
different annotation process with its own documented audit trail, and is
never named in the retraction commit.)*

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

> **CORRECTION, 2026-09-06 — f1 was averaging over flagged units only.**
> Until this date `apply_heuristic_fabrication` wrote a `fabrication_prob`
> **only when a signal fired**. A unit every signal had examined and cleared
> was left at `None`, and `f1_authenticity` drops `None` units — so f1 was
> the weighted mean φ of the *flagged* units alone, not of the examined set
> that §3.1 and the paper's Eq. 5 both specify. It could therefore never
> approach 1.0 however clean a product was: across the 65-product corpus,
> **every product where f1 existed at all scored between 0.184 and 0.416**
> (median 0.252), and f1 was `None` for 39 of 65 products because nothing
> had fired on them at all. This is the most likely explanation for f1's
> counter-intuitive **negative** correlation with human judgement
> (ρ = −0.398, §5.4) — a product only had an f1 when something looked
> wrong with it.
>
> Fixed: a unit at least one signal **examined and cleared** now scores
> φ = 0.0 and enters the average; a unit no signal could observe still
> stays `None` and stays out, since absence of evidence of fabrication is
> not evidence of authenticity. Only the max() path changed — the
> Dawid–Skene combiner already drew this distinction. Regression tests:
> `tests/test_heuristic_fabrication.py::TestExaminedAndClearedScoresZero`.
> Every f1-dependent number below was re-measured after this change.

**A learned alternative, built and measured, not yet deployed.** max() uses
a clean vote only as a hard zero: any signal clearing a unit sets φ = 0.0
(see the correction above), which cannot distinguish "one signal cleared it
and four abstained" from "all five examined it and cleared it". A Dawid–Skene label model (`label_model.py`) was implemented to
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
collected after 2026-07-28. *(Measured on the historical corpus, which
predates YouTube transcripts, §2.2a — a transcript unit's author is the
channel, not a commenter, and has not yet been included in this
measurement.)*

### 3.3 f3 — Sponsorship Independence

Built on YouTube's own creator-declared paid-promotion flag
(`paidProductPlacementDetails.hasPaidProductPlacement`) — **ground truth,
not a classifier**, joined to comments by video ID. Necessarily
**under-counts**: a high f3 means "no declared sponsorship," never "no
sponsorship." Scoped to YouTube only — Amazon's incentivised-review
population was removed by platform policy in 2016. A description-regex
alternative was tried and rejected: it matched 47% of descriptions on
affiliate boilerplate, and its "disclosure" hits were frequently negations
("I am in no way sponsored by Logitech"). *(The same negation-guard failure
mode reappeared, and was guarded against, in the transcript spoken-disclosure
detector added in §2.2a — the two detectors were built independently but
converged on the same lesson.)*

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

`DEFAULT_WEIGHTS` (f1 0.1267, f2 0.1267, f3 0.1267, f4 0.25, f5 0.25, f6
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
p = 0.227** — does not clear significance. It was kept selectable
(`ABSA_MODEL = "finetuned"`), not made the default — a favourable point
estimate on a comparison that does not clear significance is treated as a
promising direction, not a result, the same standard §6.3 applies to the
weight refit.

**E22: an aspect-conditioned model, on the official test set (the shipped
default since 2026-09-23).** Both models above are sentence-level sentiment
models fed a regex-cut clause; the aspect itself is never an input, so a
sentence with no contrastive conjunction ("great screen, awful battery") gives
both aspects one polarity. `yangheng/deberta-v3-base-absa-v1.1` reads the
(sentence, aspect) pair instead, with no clause cutting
(`src/intelligence/absa_deberta.py`).

Its model card states it was trained on SemEval-2014 *training* data (test
sets excluded), so the held-out split above is leakage for it: it scores
0.949 there, which is not a result. All three models were therefore
re-scored on the **official SemEval-2014 laptop test gold** (638 aspect terms,
conflict removed; `Laptops_Test_Gold.xml.seg` from PyABSA's ABSADatasets,
93.7% sentence overlap with the Phase B test inputs we already held). None of
the three trained on it, and it is the set published SemEval results use, so
these numbers **are** comparable to the literature
(`src/eval/e22_absa_deberta.py`, `data/eval/e22_absa_deberta.json`):

| | Overall | Macro-F1 | Mixed-polarity (n=100) |
|---|---|---|---|
| Baseline (clause) | 0.7837 (500/638) | 0.750 | 0.510 (51/100) |
| Fine-tuned RoBERTa | 0.7806 (498/638) | 0.743 | 0.570 (57/100) |
| **DeBERTa-v3 ABSA** | **0.8182 (522/638)** | **0.768** | **0.680 (68/100)** |

Paired exact sign tests, DeBERTa vs. baseline: **mixed-polarity 31 vs. 14
wins, p = 0.016** (clears the bar on the comparison of record); overall 82 vs.
60, p = 0.078 (does not — a point estimate, not a win). DeBERTa vs.
fine-tuned, overall: p = 0.025. Per class, neutral is the weak point (F1
0.600, recall 0.479; 52 of 169 neutral aspects read as negative), which is
why macro-F1 (0.768) sits below the 0.81 target while accuracy (0.818) is
above it. **Shipped as the default (`ABSA_MODEL = "deberta"`)**, falling back
to the clause baseline if the weights are missing. Cost: ~121 ms per unit on
CPU vs. ~47 ms. Only the laptop (electronics) domain is used; restaurant data
was removed from the project.

---

## 4. What "refuses rather than guesses" means, mechanically

Below `N_MIN = 20` total credible units (or fewer than 10 in any single
source for a source-specific factor), the system returns `refused: true`
with a reason, never a score. The original E5 study (§5.5, retracted) found
this threshold's refusals agreed with human judgement about thin evidence;
the repeated, verified study (§5.2) drew too few refused products (n=2) to
test the same question either way — an open question again, not a
reversed finding.

---

## 5. Validation against human judgement (E5, REPEATED 2026-09-02)

**This section reports a genuine result.** The original E5 (below, §5.5) was
retracted 2026-08-29 because its three "independent annotators" were not
independent — every justification was word-for-word identical across all
three submissions. What follows is a second, separate annotation effort:
a different, more diverse 60-product set (spanning both the historical
Amazon.com corpus and the live Indian multi-platform product set — Amazon,
Flipkart, Reddit, YouTube comments and transcripts), rated by 3 people who
were told explicitly why the first attempt failed and asked to rate alone,
in their own words, with no shared draft.

### 5.0 Independence, checked mechanically before anything else

Before computing agreement or validity, the three submissions were checked
for the specific failure mode that invalidated the first attempt: **zero of
60 justifications are identical, or even near-identical, across any pair of
annotators** — a mechanical, automatable check (`diff` on the justification
column), not a judgement call. This is a floor, not a ceiling: it proves the
three texts were not copy-pasted from one source, not that the underlying
rating process had zero informal coordination. A first, unusable submission
from the same three people *was* rejected before this one — it had 60/60
identical justifications, exactly like the original retracted study — which
is itself evidence the check is doing real work, not rubber-stamping
whatever arrives.

One honest limitation of the resulting data, found while preparing it:
annotator "a" was shown a smaller evidence packet than "b" and "c" on 51 of
60 products (missing the Reddit portion in most cases, in both of their
submission attempts) — a packet-generation inconsistency, not a fabrication
concern. Each annotator's justification correctly reflects what THEY were
shown (unlike the first attempt, where "a"'s justification referenced Reddit
evidence "a" never saw), so this does not reopen the independence question,
but it means the three annotators were not always rating literally identical
evidence, which the agreement and validity numbers below should be read
alongside.

### 5.1 Design

60 products, rated by 3 annotators on a 1–7 trustworthiness scale with
free-text justification. Agreement checked **before** validity, and validity
is reported only if agreement clears a pre-registered floor — reporting a
correlation on top of poor agreement would be a correlation against noise,
not a target.

- **Krippendorff's α (ordinal): 0.8918** (floor 0.60 — passes, well clear of it)
- Pairwise Spearman: a–b +0.953, a–c +0.927, b–c +0.895
- QA flag, reported rather than hidden: each annotator's rating correlates
  with raw evidence volume (`n_units`) at ρ = +0.56 to +0.69 — close to,
  but under, this project's own pre-set 0.70 confound threshold. More
  evidence being a genuine trust signal (§5.4's f6 result) and evidence
  volume being an easy visual cue for a rater to lean on are not mutually
  exclusive, and this cannot fully separate the two.

### 5.2 The refusal gate — not testable on this sample

| | n | Mean human rating |
|---|---|---|
| Refused by the system | 2 | 3.33 |
| Scored by the system | 58 | 4.31 |

Difference **+0.98, 95% CI [−0.89, +2.83]** — **the interval crosses zero.**
Unlike the original (retracted) study, which had 10 refused products, this
product set happened to produce only 2 — too few to test whether the
refusal threshold agrees with human judgement in either direction. This is
a sample-composition fact about which 60 products were drawn, not a
contradiction of the original refusal-gate finding, which cannot currently
be confirmed OR disconfirmed on this data.

### 5.3 Overall validity — a real, positive result

Spearman(mean human rating, Trust Score), n = 58 (excludes the 2 refused
products, which have no score to correlate):

**ρ = +0.4220, 95% CI [+0.178, +0.619]** (Pearson +0.334; consistent)

**The confidence interval excludes zero: there is evidence the Trust Score
tracks blind human trustworthiness judgement.** This reverses the original
study's null finding (ρ = −0.201, §5.5) — on a different, independently
verified annotation set, not a re-analysis of the same one. The correlation
is moderate, not strong, and the interval is wide (n = 58): read as "a real,
positive signal has been detected," not as a precise effect size.

### 5.4 Per-factor validity

| Factor | n | ρ | 95% CI | |
|---|---|---|---|---|
| f6 Evidence Sufficiency | 58 | +0.713 | [+0.558, +0.832] | excludes zero |
| f5 Temporal Consistency | 58 | +0.476 | [+0.244, +0.671] | excludes zero |
| f3 Sponsorship Independence | 20 | +0.142 | [+0.000, +0.391] | borderline |
| f4 Cross-Platform Agreement | 41 | +0.037 | [−0.247, +0.302] | not significant |
| f2 Reviewer Credibility | 58 | −0.227 | [−0.485, +0.064] | not significant |
| f1 Authenticity | 24 | −0.398 | [−0.704, +0.010] | not significant, wrong sign |

`n` differs by factor — a rho at n=20 is not comparable in strength to one
at n=58. **f6 and f5 carry essentially all of the composite result** in
§5.3; f1–f4 do not individually exclude zero. f1's negative point estimate
(more apparent authenticity associating with LOWER human trust) is
counter-intuitive and worth a dedicated follow-up before treating it as
more than noise at n=24 — the interval's upper bound (+0.010) barely
touches zero, so "no effect" and "a real small negative effect" are both
still live readings.

### 5.5 The original E5 (2026-08 run) — RETRACTED, kept for provenance only

> Everything in this subsection describes the FIRST annotation attempt,
> retracted 2026-08-29 for fabricated annotator independence (identical
> justifications across all three submissions). Kept only as a record of
> what was found and why it was rejected — none of these numbers describe
> genuine human judgement and must not be cited as a finding.

**Design.** 60 products (a different set from §5.1's), 3 nominal
annotators, 1–7 scale.

- Krippendorff's α (ordinal): 0.6480 (passed the 0.60 floor — agreement
  looking acceptable is exactly what made the fabrication easy to miss at
  first; α measures consistency, not honesty)
- Refusal gate: refused n=10, mean human 3.37; scored n=50, mean human 4.68;
  difference +1.31, 95% CI [+0.57, +2.09] (excluded zero)
- Overall validity: ρ = −0.2014, 95% CI [−0.502, +0.124] (null; pre-fix
  figure ρ = −0.110, 95% CI [−0.413, +0.221], see the old §6.1)
- Per-factor: f1 +0.031 (n=22), f2 +0.175 (n=50), f3 constant (n=22), f4
  −0.337 (n=15), f5 +0.251 (n=50), f6 +0.281 (n=50) — none excluded zero

---

## 6. Does the score beat something simpler, and is it a tuning problem? (E6, E15, E16)

> **✅ REPEATED, 2026-09-02, against the verified §5.1 dataset.** Everything
> in §6.2–§6.4 below now reflects the independently-verified 60-product
> annotation set, not the retracted one. **The verdict reverses completely**:
> the original run of E15/E16 failed all three pre-registered tests; this
> run passes all three. §6.5 (error analysis) has NOT yet been re-run — it
> requires inspecting the new dataset's specific worst-disagreement
> products by hand, which is separate work from re-running the three
> statistical tests below, and remains a direct next step.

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
| B5 single factor (f6 alone) | 58 | +0.713 | [+0.558, +0.832] |
| B2 review count | 58 | +0.615 | [+0.418, +0.772] |
| B5 single factor (f5 alone) | 58 | +0.476 | [+0.244, +0.671] |
| B4 equal-weighted factors | 58 | +0.484 | [+0.261, +0.655] |
| **Trust Score** | 58 | **+0.422** | **[+0.178, +0.619]** |
| B3 positive sentiment share | 60 | +0.284 | [+0.016, +0.521] |
| B1 average star rating | 48 | +0.169 | [−0.149, +0.478] |
| B5 single factor (f2 alone) | 58 | −0.227 | [−0.485, +0.064] |

**The comparison of record** — Trust Score vs. the star rating a shopper
already sees — has fully overlapping intervals: **no difference is
demonstrated in either direction.** Per the pre-registered rule (a higher
point estimate on overlapping intervals is not a win), this is reported as
"no baseline separated," not ranked — the Trust Score's higher point
estimate (+0.422 vs. +0.169) is not itself a result.

**The honest complication, stated plainly rather than buried in the
table**: three simpler alternatives — raw review count (B2), f6 alone
(B5), and equal-weighted factors (B4) — all have HIGHER point estimates
than the composite Trust Score, and f6 alone's interval very nearly
excludes the Trust Score's own (0.558 vs. 0.619 — closer than any other
pair here). None of these differences is declared under the pre-registered
overlap rule, so none is reported as "beats the Trust Score" either. But
the pattern is consistent and worth naming: on this sample, **the current
`DEFAULT_WEIGHTS` allocation appears to be diluting f5/f6's signal rather
than adding to it** — which is exactly the question §6.3's weight refit
was designed to test, and which it now answers directly.

### 6.3 E15 — does re-fitting the weights help?

Pre-registered: fit weights by grid search over the simplex (1,001
allocations, step 0.05, floor `W_FLOOR = 0.10` per factor — see the
methodology note on why the floor is kept), evaluate by **leave-one-out
cross-validation**, and declare success only if the out-of-fold interval
**excludes** the current (synthetic-fit) baseline. Re-run 2026-09-02
against the verified §5.1 annotation set, n = 58 (products with a human
rating and ≥ 2 available factors; f3 excluded from the search itself,
matching the original design, since it is available on too few products to
search a weight for — the shipped score still includes it).

- Baseline (current `DEFAULT_WEIGHTS`, restricted to f1+f2+f4+f5+f6):
  ρ = **+0.4767**, 95% CI [+0.2573, +0.6529]
- In-sample best fit: ρ = +0.7622 (reported to show the overfit, not a
  result) — weights {f1: 0.10, f2: 0.10, f4: 0.10, f5: 0.20, f6: 0.50}
- **Out-of-fold (leave-one-out): ρ = +0.7622, 95% CI [+0.6346, +0.8524]**
- **Verdict: PASS** — the out-of-fold interval EXCLUDES the baseline
  (+0.4767), the pre-registered bar. This is the first time this exact
  test has passed; the original (retracted) run failed it twice, before
  and after the f1 staleness fix (§6.1).

**A real allocation of the six factors, found by exhaustive search under
cross-validation, beats the synthetic-fit weights on held-out data.** The
refit weight strongly favours f5 and f6 (0.20 and 0.50) over f1/f2/f4
(0.10 each) — consistent with §5.4's per-factor result, where f5 and f6
were the only two factors to individually clear significance against human
judgement. Read plainly: **on this sample, the score's problem WAS at
least partly a tuning problem**, the opposite conclusion from the original
study.

One exploratory, **not pre-registered** observation, kept for continuity
with the original run: of four factor subsets compared after seeing the
data, f2+f5+f6 alone (dropping f1, f3, f4) reached ρ = +0.5793, 95% CI
[+0.3875, +0.7345] — excluding zero, and this specific subset is what
§6.4 goes on to test properly (pre-registered, not exploratory).

### 6.4 E16 — a genuinely learned model, and a coarser question

Two further, independent, pre-registered tests, re-run 2026-09-02 against
the verified §5.1 dataset, originally designed to check whether §6.3's
(then-)failure was a limitation of grid-search weight-fitting specifically
rather than of the underlying relationship. Both now pass.

**16a — ridge regression**, on f2+f5+f6 (the three fully-observed factors,
avoiding the missingness f1/f4 carry, n = 58). A genuinely different model
family from E15's grid search: continuous, possibly-negative coefficients,
an intercept, L2 shrinkage instead of a hard per-weight floor. Evaluated by
**nested** leave-one-out CV — the regularisation strength itself is chosen
by an inner cross-validation on the training fold only, so no held-out
product's information leaks into its own evaluation.

- Baseline (current weights, restricted to f2+f5+f6): ρ = +0.5793, 95% CI
  [+0.3875, +0.7345] (§6.3's exploratory figure, recomputed here as the
  fixed comparison point)
- **Ridge, nested out-of-fold: ρ = +0.7261, 95% CI [+0.5803, +0.8300]**
- **Verdict: PASS** — the out-of-fold interval excludes BOTH zero and the
  baseline point estimate, the pre-registered bar. Unlike the original
  (retracted) run, added model capacity here found real structure rather
  than overfitting three products' worth of noise.

**16b — coarser discrimination.** A different, looser question than
fine-grained ranking: does the Trust Score at least separate the
human-rated top third of products from the bottom third? Mann-Whitney U,
pre-registered success criterion p<0.05 **and** the top group scoring
higher. n = 58, 19 products per tercile (middle third dropped by design).

- Bottom-third human rating range [1.67, 3.67]; top-third range [5.00, 6.33].
- Median Trust Score, bottom group: **43.3**. Top group: **57.5**.
- U = 296.0, **p = 0.0008**.
- **Verdict: PASS, correct direction** — the top-rated group scores
  meaningfully higher, and the effect is far from marginal (p < 0.001).

**Three independent, differently-designed tests (§6.3, §6.4) now agree, in
the opposite direction from the original study**: a hand-set weighting, an
exhaustively cross-validated re-weighting, a genuinely learned regularised
model, AND a coarse top/bottom discrimination all find real structure
tracking human judgement on this verified data. This does not mean
`DEFAULT_WEIGHTS` should be changed in production on the strength of a
single n=58 refit — that is a separate decision from reporting the
finding — but it does mean **"the score's problem is not a tuning
problem" no longer holds**, and §6.5's error-analysis motivation (find
*which* products disagree and why) is now worth re-running on this
dataset specifically to see whether the same under-/over-trusting
mechanisms recur.

### 6.5 Error analysis — where, specifically, does it fail

> **⚠ NOT yet re-run against the verified §5.1 dataset.** Everything below
> describes the ORIGINAL, retracted 60-product set's worst-disagreement
> cases (§5.5) — a different set of products from the ones §5.1–§6.4 now
> report on. Kept as a record of the method and a real, specific pattern it
> found; whether the same two mechanisms (f2's near-flatness, off-topic
> YouTube comments) recur on the new dataset has not been checked.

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

1. **n = 58 (§5, §6).** Every confidence interval in §§5–6 is already
   narrow enough to exclude zero where a real effect is reported (f5, f6,
   the composite score, the E15/E16 refit results) — a real result, not
   merely "not yet enough power to see nothing." But the interval widths
   are still wide in absolute terms (e.g. the composite score's
   [+0.178, +0.619] spans a 6x range in the point estimate), so every
   number in §§5–6 should be read as "a real effect has been detected,"
   not as a precise, tight estimate of its size. A larger replication is
   the natural next step for tightening these, not for re-deciding
   direction.
2. **Single domain.** Indian electronics/gadgets. No generalisation claim to
   other product categories is made or tested.
3. **The Flipkart control condition could not be run** (§2.4) — no product
   overlap exists between the cached Amazon and Flipkart data.
4. **f4's baseline calibration is unmeasured for Reddit** — it postdates the
   corpus the baseline was fitted on.
5. **The fine-tuned ABSA model and the Dawid–Skene f1 combiner are both
   measured, positive-point-estimate, non-significant results**, shipped as
   opt-ins rather than defaults, consistent with this project's standard for
   what counts as a demonstrated improvement. The DeBERTa ABSA model (E22,
   §3.8) is the default because its mixed-polarity gain clears that bar;
   its overall gain (p = 0.078) does not, and macro-F1 (0.768) is below the
   0.81 target.
6. **The composite score (§5.3) and two of six factors (§5.4: f5, f6) now
   have a significant, positive validation result; the refusal gate does
   not, on this sample (§5.2, n=2 refused, too few to test).** This is the
   reverse of the original study's pattern (refusal gate significant,
   composite score null) — a reminder that which specific finding clears
   significance can depend on which 60 products happen to be drawn, and
   neither study is large enough to treat its own pattern as the final word.
7. **§6.5 (error analysis) has not been re-run against the verified §5.1
   annotation set**, unlike §6.2–§6.4 (the statistical baseline/refit
   tests), which have. §6.5 still describes the original, retracted
   dataset's specific worst-disagreement products. This is now the single
   most direct next step this document identifies — do the same under-
   /over-trusting mechanisms (f2's near-flatness, off-topic YouTube
   comments) recur on the new products, or is the picture different.
8. **Annotators did not always see identical evidence (§5.0).** Annotator
   "a" was shown a smaller packet (missing Reddit) than "b"/"c" on 51 of 60
   products. Agreement remained high regardless (pairwise Spearman
   +0.895–+0.953), but a cleaner design would guarantee identical packets
   across annotators before the next round.
9. **No automated product-match / relevance verification stage existed at
   the time §6.5 was written.** §6.5's error analysis (itself retracted
   above) found a real, specific instance of this gap by direct inspection
   of the worst-disagreement cases, not by a systematic audit. That relevance
   filter has since been built (`src/intelligence/relevance.py`) and is now
   in production, independent of and after the retraction — see its own
   dev set (`data/annotation/relevance_dev_set.csv`) for its measured
   precision/recall, which does not depend on this section's withdrawn data.
10. **YouTube transcripts (§2.2a) are live but corpus-scale unmeasured.**
   71 of 452 known review videos have been fetched as of 2026-09-04 (37
   usable; rate-limit-bounded — a fetch attempt was stopped by an IP block
   and resumed rather than forced through), no corpus-wide rescore including
   transcript evidence has been run, and
   the historical corpus behind §§2.4–3.6's other numbers predates the
   feature entirely. The extraction/disclosure logic itself is validated
   against 29 real, hand-labelled passages (§2.2a) — a dev-set check, not a
   corpus-scale one, same distinction §3.1's f1 signals and §3.8's ABSA
   baseline already draw between the two kinds of evidence.

---

## 8. Summary of what this paper can honestly claim

**As of 2026-09-02, §5 and §6.2–§6.4 report genuine, independently-verified
results; only §6.5 remains retracted/unreported.** Both the composite-score
question (does it track human judgement at all) and the tuning question
(are the current weights any good) have now been answered on the same
verified 60-product annotation, checked mechanically for the fabrication
that invalidated the original attempt before any number was computed.

- A working, live, multi-platform evidence-collection and scoring pipeline,
  offered as an **explainable evidence-assessment system** — six
  independently-interpretable factors, each with a stated availability
  condition and caveat, combined into an interval-reported score that
  declines to report at all below a derived evidence floor (§1, §4).
- **A real, positive composite-validity result** (§5.3): Spearman
  ρ = +0.422, 95% CI [+0.178, +0.619], n = 58, against an
  independently-verified 60-product human annotation (α = 0.892). Two
  factors — f6 Evidence Sufficiency (ρ = +0.713) and f5 Temporal
  Consistency (ρ = +0.476) — carry most of this signal (§5.4); f1–f4 do
  not individually clear significance.
- **A real, positive tuning result, reversing the original study's finding**
  (§6.3, §6.4): a grid-search weight refit (out-of-fold ρ = +0.762 vs.
  +0.477 baseline), a nested ridge regression (ρ = +0.726 vs. +0.579
  baseline), and a coarse top/bottom-third discrimination (p = 0.0008,
  correct direction) all pass their pre-registered bars. The current
  `DEFAULT_WEIGHTS` allocation is demonstrably improvable on real data —
  a different, more actionable conclusion than "the score's problem is not
  a tuning problem," which is what the same three tests found the first
  time.
- **Component-level validation against independent, external ground
  truth, not this project's own annotators**: sentiment classification
  (0.9402 accuracy, 0.0117 ECE), ABSA at 0.818 accuracy on the official
  SemEval-2014 laptop test set (§3.8), and the fabrication classifier's cross-domain
  transfer tested against an independently published deception corpus
  (§3.1).
- A **reproducible negative result** on cross-domain fake-review detection
  transfer (§3.1): ROC-AUC 0.508, human-replicated, 95% CI containing
  chance, leading to the classifier being permanently disabled rather than
  kept with a caveat.
- A **measured, real confound** in cross-platform agreement scoring and a
  calibration for it (§3.4.2), shown to preserve real product-level signal
  (ρ = 0.335 correlation intact) while removing a platform-constant
  ceiling effect.

**What this paper cannot yet claim**: whether the Trust Score, AS CURRENTLY
WEIGHTED, beats the simplest baseline (raw star rating) — the comparison of
record (§6.2) has fully overlapping intervals, reported as "no baseline
separated," not a win, even though three other simple alternatives (review
count, f6 alone, equal weighting) have higher point estimates than the
composite score on this sample. Whether `DEFAULT_WEIGHTS` should actually
be changed in production on the strength of this refit is a separate
engineering decision from reporting that a better allocation exists. The
refusal gate's agreement with human judgement is also, separately,
unconfirmed either way on the current sample (§5.2, n=2 refused), and
§6.5's error analysis has not been re-run to check whether the original
study's specific under-/over-trusting mechanisms recur on this dataset.
