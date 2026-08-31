# Next Steps

Generated from `python -m src.data.audit`. Re-run it any time; it reads the
filesystem, not this file. (It reads *every* source cache as of 2026-07-28 --
it previously read only the Amazon one and was reporting "single source" with
3,181 YouTube units on disk.)

> **⚠ RETRACTED, 2026-08-29.** Every E5 result logged below (Krippendorff's
> α = 0.648, the refusal-gate finding, the ρ = −0.110/−0.208 null result)
> was measured against an annotation set that was not actually produced by
> three independent human raters. Source files archived to
> `data/annotation/_archived_not_human_made/`; real annotation is being
> redone. Entries below are left as originally logged, not corrected in
> place -- do not cite these specific numbers until this notice is lifted.

## Where the project actually is (2026-07-28, 03:15)

| | |
|---|---|
| Corpus | **55,181 units, 300 products** — 52,000 Amazon + 3,181 YouTube |
| Scorable products | **254 of 300** (>= `N_MIN` = 20 units) |
| f4-eligible products | **33 of 300** (>= `N_SRC` = 10 *directional* units in 2+ sources) |
| Factors built | f2, f4, f5, f6 (+ f1 on a placeholder) |
| Factors not built | f1 detector, f3 sponsorship (and f3 has ~nothing to measure — see step 4) |
| Factors **not reportable** | **f3, f5** — f5's basis is fixed, its calibration is not |
| Models with **measured** accuracy | **sentiment (E3a, passed)** |
| Tests | 315 passing |

**Changed 2026-07-28 (later):** f5's basis and f4's neutral treatment are both
decided and implemented; see the two sections marked **RESOLVED** below. f4 is
now reportable with its caveats stated. The YouTube collector's `--limit` flag
had a bug that made every resumed run a no-op — also fixed, and it is why the
spot-check had not actually run.

Both of the blockers that dominated this file a day ago are gone. The corpus is
real, and a second source exists. Two new things replace them, one good and one
bad.

## E3a: the sentiment model passes, and the earlier failure was a bug

```
accuracy  0.9402   (target 0.92)
macro-F1  0.9402
ECE       0.0117   (limit 0.10)
n         17,466 units, weak labels from star ratings
```

The previous run reported **ECE 0.1110 and FAILED**. That was a measurement
error, not a model problem. The evaluation is two-class -- 3-star reviews are
discarded, so `neutral` is never a valid answer -- but confidence was being read
as `max()` over the **three**-class softmax. Probability mass parked on `neutral`
takes no part in the positive-vs-negative decision, so every reliability bin came
out *under*-confident, which inflated ECE almost tenfold. Renormalising over
{positive, negative} gives 0.0117.

The tell was that the error was in one direction in *every* bin. A genuinely
miscalibrated model is over-confident somewhere and under-confident elsewhere;
uniform under-confidence in all bins is a sign the confidence axis itself is
wrong. `tests/test_eval_sentiment_calibration.py` pins this so it cannot come
back, and the report now records `ece_confidence_basis` so the number is never
ambiguous again.

**Consequence: do not replace or fine-tune the sentiment model.** That branch of
work is closed. ECE 0.0117 is ~10x inside the limit, not marginally under it.

**Caveat that matters:** this was measured on *Amazon reviews*, in English, against
star-rating weak labels. It does **not** transfer to YouTube comments, and the
next section is why that distinction is now the most important thing in the
project.

## f4 computes on real data for the first time -- and mostly measures noise

`python -m src.eval.score_corpus` scores all 46 f4-eligible products.

```
f4   min 0.158   median 0.353   mean 0.400   max 0.850
```

Taken at face value this says Amazon and YouTube disagree sharply about most
products. They do not. Every high-disagreement product has the same shape:

```
B01LYC6A8M   f4=0.158    amazon  pos 0.80 / neu 0.16 / neg 0.04
                         youtube pos 0.09 / neu 0.73 / neg 0.18
B07PGL2N7J   f4=0.188    amazon  pos 0.82 / neu 0.11 / neg 0.07
                         youtube pos 0.18 / neu 0.69 / neg 0.13
B075X8471B   f4=0.194    amazon  pos 0.74 / neu 0.12 / neg 0.14
                         youtube pos 0.14 / neu 0.71 / neg 0.15
```

YouTube sits at ~70% neutral for product after product. A near-constant offset
across unrelated products is not an opinion about any of them. Amazon's own
neutral rate is 8.2%.

`python -m src.eval.diagnose_f4` sizes the causes. Of 3,181 collected YouTube
units:

| category | share | |
|---|---|---|
| `usable` | **26.0%** | survives all filters |
| `no_product_mention` | 34.5% | wrong video, or a comment about something else |
| `not_english` | 18.8% | romanised Hinglish, mostly |
| `about_the_video` | 10.2% | opinions about the creator, not the product |
| `question_only` | 9.4% | "Does it work with a Roku TV?" carries no sentiment |
| `non_latin_script` | 1.1% | Devanagari |

**Three failure modes stack, and all three push mass onto `neutral`:**

1. **Wrong video (resolution failure).** The query builder searches
   `"<brand> <model> review"` and takes the top hits. For `AUPET Cute Wish Cat`
   it returns cat videos; for `MarioRetro Gamecube Adaptor`, tokusatsu content.
   Real comments, different subject.
2. **Off-topic comment on the right video.** "Bravo for not having an intro music
   number." The collector's docstring argues comments are the audience's opinion
   while the video is the creator's -- true, but the audience talks about the
   creator too.
3. **Non-English text.** `twitter-roberta-base-sentiment-latest` is an English
   model. It does not error on Hinglish; it returns a confident-looking
   `neutral`, which nothing downstream can distinguish from a real neutral
   opinion. This is the worst of the three.

None of this appears in Amazon data, which is why it survived until now: Amazon
reviews are on-topic by construction and overwhelmingly English. **f4 compares a
clean distribution against a dirty one and reports the difference as
disagreement.**

### How much of f4 is artefact

```
f4 as computed          median 0.357    (46 products)
f4 after filtering      median 0.500    (26 products; 20 lose f4 entirely)
f4 with neutral dropped median 0.569    (46 products; +0.191 median)
```

Both corrections move f4 substantially upward, and the neutral-bin effect is the
larger of the two. Note the **spread barely changes** (0.687 three-bin vs 0.696
two-bin): the neutral bin is adding a roughly constant floor rather than
destroying discrimination between products. That is consistent with a platform
style property, not a product property.

**Do not report the current f4 numbers.** They are not wrong arithmetic --
`docs/verify_trust_math.py` still passes 82 checks -- they are arithmetic over
contaminated input.

> **Superseded 2026-07-28.** The numbers in this section are the *three-bin*
> ones and are kept because they are the evidence for the redefinition. f4 is
> now two-bin (see **RESOLVED** below) and *is* reportable, with its caveats.
> The live figures are median 0.624 over 33 products.

### The connection worth noticing

This is the *same failure shape* as the ECE bug, twice in one night: neutral
probability mass distorting a comparison it takes no real part in. But the fix
is not the same, and the difference is important.

For ECE it was unambiguous -- 3-star reviews are discarded, so `neutral` was
never a valid answer and counting it was simply wrong. For f4 it is **not**
unambiguous: "no strong opinion either way" is a real state of the evidence, and
a product where Amazon is polarised and YouTube is indifferent genuinely does
have disagreeing platforms. The problem is that neutral rate is *also* driven by
comment length, chattiness, and whether the model can read the language at all
-- platform properties, constant across products.

So `f4_two_bin` in `diagnose_f4.py` is a **diagnostic, not a proposed
redefinition**. Deciding whether f4 should be two-bin is a modelling decision,
and it is yours to make, not something to slip in because it improves the
numbers.

## RESOLVED 2026-07-28: f4 is two-bin, and neutral mass abstains

**Decision: two-bin — but implemented as marginalisation, not as dropping the
neutral units.** The deciding evidence was not that the numbers improve. It was
this, measured over the 46 then-eligible products:

```
neutral rate     amazon   mean 0.159   sd 0.044
                 youtube  mean 0.478   sd 0.140

corr(amazon neutral rate, youtube neutral rate)  =  -0.032
```

**The correlation is the finding.** If "this product provokes no strong opinion"
were a property of the *product*, both platforms would see it on the *same*
products. They see it on unrelated ones. What the neutral bin carries is a 3x
platform level offset, which adds a roughly constant divergence floor to every
score — and a constant offset that looks like signal is worse than noise.

The construct argument matters more than the correlation, though, and it is what
makes this a redefinition rather than a tuning choice. f4 asks whether
independent sources **corroborate** one another — whether they agree on the
*direction* of the verdict. **Abstention is not contradiction.** A source that
declines to take a position is not saying the opposite of one that does, and
three-bin JSD scored it as though it were. That is a category error, not a
threshold that needed moving.

**Not implemented as "drop the neutral units".** Renormalising each unit to
(pos, neg) first — which is what `f4_two_bin` in the diagnostic does — would give
a 95%-neutral unit the same vote as a confident one, trading the platform
artefact for a noise-amplification one. Aggregating first and normalising once
means each unit's neutral mass abstains *in proportion to its size*:

```
Q_s = ( sum_u omega(u) P_u(pos),  sum_u omega(u) P_u(neg) ),  normalised
```

i.e. P(valence | the unit expressed a valence). A 95%-neutral unit contributes
5% of a vote. That is the natural marginalisation, not a heuristic.

**The gate moved with the basis, and this is the part that costs something.**
`N_SRC` now counts **effective directional units**, `sum_u (pos + neg)` — "how
many units' worth of expressed valence is there", not how many units exist. A
source with 30 units that are 95% neutral supplies 1.5 units of direction and
must not clear a gate meant to guarantee 10.

```
f4-eligible products    46  ->  33      (13 lost to the directional gate)
f4  three-bin           median 0.354   mean 0.400   sd 0.150
f4  two-bin             median 0.624   mean 0.652   sd 0.192
corr(three-bin, two-bin) = +0.705       -- it re-ranks products, so this is a
                                           real redefinition, not a rescaling
```

Losing 13 products is the honest outcome: they never had ten units' worth of
directional opinion on YouTube, and the three-bin form was hiding that behind
neutral mass. Better spread (sd 0.150 -> 0.192) is a consequence, not the reason.

**The qualitative check is the one worth putting in the report.** The most
"disagreeing" product is no longer one where YouTube is 73% neutral. It is:

```
B09DRXBKVG   f4=0.274   amazon  pos 0.48 / neu 0.21 / neg 0.31
                        youtube pos 0.07 / neu 0.40 / neg 0.54
```

Amazon mildly positive, YouTube clearly negative. That is a real cross-platform
contradiction, and it is what f4 exists to find.

**CAVEAT THAT MUST TRAVEL WITH THIS.** Two-bin closes the route by which
unreadable text inflated *disagreement* — an English model returns a
confident-looking `neutral` on Hinglish. It does **not** close the off-topic
route: *"great video!"* scores **positive**, so an off-topic comment now inflates
false **agreement** instead. That is subtler and more dangerous than the failure
it replaces, because it pushes f4 up rather than down and nothing looks wrong.
**Collection quality matters more under this basis, not less.** The three-bin
distributions are still computed and still reported for exactly this reason — a
reader must be able to see the neutral rate that f4 set aside.

Pinned by `tests/test_factors.py::TestF4NeutralIsAbstention`.

## f5 pools two incompatible time windows

`python -m src.eval.diagnose_f5` (new, +14 tests).

f5 penalises bursty arrival on the theory that a sudden cluster of praise is a
review campaign. It computes burstiness over the **pooled** credible set --
every source's timestamps in one stream. But the sources do not occupy the same
window. Amazon accumulates from launch over years; YouTube comments cluster
around whenever a review video was uploaded. Pooling leaves a gap in the middle,
and burstiness reads that gap as a campaign.

```
burstiness    amazon only    0.319       youtube only   0.396
              POOLED         0.581

superadditivity (pooled - mean of its own sources)   +0.223 in 39/46 products
conservative  (pooled - worst single source)         +0.085 in 28/46 products
```

**Burstiness cannot legitimately appear from combining two streams that each
lack it.** Pooled exceeds the mean of the very sources being pooled in 85% of
products. That is arithmetic on how the corpus was collected, not a property of
any product.

The diagnostic reports both bases deliberately. The conservative one --
`pooled - max(sources)` -- reads "+0.085, no material problem" and is
**misleading**, because taking the max lets one independently bursty source mask
the effect. The superadditivity test against the mean is the one that answers the
actual question. An earlier version of the tool reported only the conservative
figure and returned the wrong verdict; `tests/test_diagnose_f5.py` now pins both,
plus a control (two co-temporal streams interleaving uniformly must **not** fire)
and a bound (phase offset must inflate far less than window separation, or the
diagnostic cannot tell them apart).

### Two problems, and the second limits the fix

**1. The basis is wrong. — RESOLVED 2026-07-28.** The fix mirrors what f4 already
does correctly: f4 never pools sources, it *compares* them. Compute f5 per
source, then combine. Implemented in `f5_temporal_consistency`.

```
f5  pooled (old)                      mean 0.252   median 0.264
f5  per-source, evidence-weighted     mean 0.354   median 0.363   max 0.532
```

The artefact was worth **+0.102** of f5.

**Combined by evidence mass, not by max or by plain mean** — this was the one
real choice inside the fix, and both alternatives are wrong in an instructive way:

- **max ("worst source wins")** would mean adding a source can only ever *lower*
  f5, so a product would score worse for being better covered. That is the same
  class of collection artefact being removed, reintroduced through the back door.
- **a plain mean** would give a barely-qualifying 10-comment stream the same say
  as 3,000 Amazon reviews — and the small stream's burstiness estimate is the far
  noisier of the two.

Weighting by `sum(omega)` — the same weight used for f2, f3 and the source
sentiment distributions — makes each source count for as much of the evidence
base as it actually is, and approximately down-weights the noisiest estimates for
free. Note this is deliberately *different* from f5's existing internal rule,
which takes the **worse** of {all units, positive-only}: those are two views of
one stream, always exactly two, so there is no source-count bias to worry about.

A new per-source gate `F5_SRC_MIN = 10` matches `N_SRC` for the same reason —
below it a per-source burstiness estimate is noise, and admitting it would trade
the pooling artefact for a small-sample one. Consequence: a product with 8 Amazon
+ 8 YouTube units now returns **None** where the pooled version returned a
number. That number was the artefact.

Pinned by `tests/test_factors.py::TestF5PerSourceBasis`, including the direct
regression: two sources each perfectly regular internally, separated by a
multi-year gap, must not read as bursty. `diagnose_f5.py` is kept and still
computes the pooled basis, so it remains the standing witness — if pooling comes
back, the gap between the diagnostic and production f5 closes.

**2. That is not sufficient — STILL OPEN.** Per-source f5 is **0.354** on
average, min 0.131, and nothing scores above **0.532**. A factor that says
"everything is suspicious" is not discriminating. Real review arrival is
genuinely bursty -- launches, sales, holiday spikes, review-solicitation emails
-- and the burstiness/spike thresholds were set on synthetic data with smooth
arrival, so they flag all of it. **This is now the only thing standing between
f5 and being reportable.**

So f5 needs a basis fix **and** a recalibration against the observed arrival
distribution. Do not report f5 until both are done. Note that recalibrating
against real data has a trap of its own: if you tune thresholds until the
distribution looks reasonable, you have defined "normal" as "whatever this corpus
does", which assumes the corpus is clean. State whatever calibration target you
choose and why.

## E4b: `no_product_mention` is 93% a measurement artefact (2026-08-02)

`python -m src.eval.diagnose_video_relevance` (new, +18 tests).

`diagnose_f4.py` reports `no_product_mention` as the largest category of
unusable YouTube units — **41.5% of 5,912**. Both `audit.py` and
`clean_youtube_cache.py` read that as the case for wiring up `src/resolve/`.
**It is not.** The number is measured by `mentions_product()`, a **per-comment**
test: a comment on exactly the right video saying *"battery lasts two days,
sound is great"* contains no product token and is counted as
`no_product_mention`. The category pools two unrelated populations, and a
per-comment test cannot separate them because it never looks at where the
comment came from.

`source_url` carries the video id, so a **per-video** test can — offline, zero
quota. One comment naming the product vouches for the whole video:

```
of the 2,453 no_product_mention units
  2,291  (93.4%)  on a video other comments vouch for   -- terse, not contaminated
    162   (6.6%)  on a video nothing vouches for
```

**A zero is not automatically evidence.** 42 videos have no comment naming the
product, but 36 carry fewer than 5 comments, where a zero is unremarkable — at
the corpus rate `p = 0.445` a 2-comment video shows zero mentions 31% of the
time by chance. Screening on the observed rate would flag mostly small videos
and call small-sample noise contamination, which is the *same error* as the
per-comment measurement, one level up. Requiring `P(0 | n, p) < 0.05` leaves:

```
5 videos, 127 units  =  2.1% of the YouTube corpus
```

and the two largest carry 107 of the 127. All five are qualitatively confirmed
wrong videos:

```
'Mugen Custom ... Resin Keycaps for Cherry MX'  -> 72 comments about an Indian TV serial
'Mount Plus MP-L28-400 TV Wall Bracket'         -> 35 comments about DJI Inspire drones
```

**Consequence for the order of work.** The ceiling on product resolution for
this problem is **~2% of the YouTube corpus, not 41%**. That does not make it
worthless — under two-bin f4 an off-topic comment scores *positive* and inflates
false **agreement**, the dangerous direction — but it is a small bounded win and
must be scheduled as one, not as the project's biggest lever. The base rate is
deliberately estimated including the contaminated videos, which biases `p` down
and makes the test **under**-flag: the safe error, since a false positive would
discard a product's only second source.

The tool reports and does not purge. Dropping 127 units changes f4 and f5
inputs, and removal decisions belong in `clean_youtube_cache.py` with their
justification stated.

## E8: f2 holds the largest weight and contributes a near-constant (2026-08-03)

`python -m src.eval.diagnose_f2` (new, +11 tests).

With f1 and f3 unavailable, f2 takes **0.345** of the score when f4 is present
and **0.568** when it is not — and f4 is uncomputable for 177 of 288 scorable
products, so for the majority of the corpus f2 *is* the majority of the score.
Measured across 288 products:

```
f2   mean 0.473   sd 0.021   min 0.377   max 0.501
```

In trust-score points that is **13.0–17.3** (with f4) or **21.4–28.5** (without),
i.e. a total spread of **4.3 / 7.1 points across the entire corpus**. The rest is
a constant offset dressed as a measurement. This is the objection that rejected
asserting `f3 = 1.0`, at four times the weight.

**Two construction faults, and the second is the worse one.**

*Shrinkage cannot be outvoted.* `c = (n·c_raw + K·0.5)/(n+K)` with `K_SHRINK=5`,
while the rubric's maximum n is 4 — so the prior holds ≥ 5/9 for every author in
the corpus and `c` is confined to `[0.278, 0.722]` by construction. Worse, n is
not variable: **amazon supplies n=4 for 100% of units**, flipkart n=2 for 100%,
youtube n=0 for 34% and n=1 for 66%. With n fixed, shrinkage is not adaptive
regularisation — it is a uniform contraction toward 0.5, and the "author we know
almost nothing about" it exists to protect against never occurs on Amazon at all.

*The ceiling is in the rubric, not the shrinkage.* Loosening K widens the band
but **max f2 stays at ~0.50 for every K**:

```
K      f2 sd    f2 min   f2 max    rho vs K=5
1      0.051    0.275    0.502     0.9869
2      0.037    0.316    0.502     0.9955
5      0.021    0.377    0.501     1.0000
8      0.015    0.408    0.501     0.9989
```

No product's author base can score above the prior, because raw credibility
itself averages 0.421. **f2 never says "credible", only "less incredible".** So
retuning `K_SHRINK` alone would widen a one-sided scale, not fix it. (Note rho
is high but not 1.0 — K does re-rank slightly, because the three sources have
different n and the transform is therefore not uniform for a mixed-source
product.)

**AND THE CAUSE IS NEITHER SHRINKAGE NOR MEDIOCRE AUTHORS — every signal in the
rubric is near-constant on this data.** The rubric is correctly normalised
(weights sum to 1.0; `raw_credibility` renormalises over the signals *present*,
so a maximally credible author scores exactly 1.0). Decomposed over 52,000
Amazon units:

```
signal                weight    mean      sd   contributes
verified_purchase       0.40   0.937   0.244        0.375
n_reviews               0.25   0.187   0.050        0.047
helpful_vote            0.20   0.046   0.122        0.009
rating_moderation       0.15   0.157   0.295        0.024
                                       c_raw        0.454
```

- `verified_purchase` is **1.0 for 94%** of units — nearly a constant, while
  carrying 40% of the rubric.
- `n_reviews` sits at its floor for **93%** of units, because an author appears
  ONCE in a 300-review-per-product sample of a 43.9M-review corpus.
  `log_scale(1, 50) = 0.176`. **It measures our sampling rate, not the author's
  history** — the same class of defect as f5 pooling two collection windows and
  spike_ratio tracking source density.
- `helpful_vote` ≈ 0 because votes are sparse in this dump.
- `rating_moderation` ≈ 0 because 62% of the corpus is 5-star, i.e. maximally
  extreme.

So f2 is not reporting that these authors are mediocre. **It is reporting that
nothing it can observe about them varies.** Retuning `K_SHRINK` cannot fix that,
and neither can dropping any one signal.

**The decision this forces.** Either f2 joins f1 and f3 as unavailable — leaving
the score on f4, f5, f6 — or it needs signals that actually vary, which for
`n_reviews` means author history from the full Amazon dump rather than our
per-product sample. Both are real costs. What is not defensible is leaving a
factor with 0.568 of the weight contributing 7 points of range and calling it a
credibility measurement.

## E8c: for most products the Trust Score is an f5 score (2026-08-03)

f6 completes the sweep, and it is bracketed by two of OUR OWN parameters rather
than by the products:

```
products at the Amazon collection cap (300)   128 / 288   44%
f6 >= 0.99, i.e. saturated                    160 / 288   55.6%

f6 at the cap    1 - exp(-300/50) = 0.9975    observed max 1.000
f6 at N_MIN      1 - exp(-20/50)  = 0.3297    observed min 0.329
```

That is honest for a factor named *Evidence Sufficiency* — saturation is
explicitly its intended shape — but it means f6 is a constant for 56% of the
corpus, and its ceiling is `MAX_REVIEWS_PER_PRODUCT`, a collection choice.

**Decomposing the score's variance over the 288 scorable products, in the common
case where f4 is unavailable (177 of them):**

```
factor  weight  pts mean  pts sd   share of VARIANCE
f2       0.568     26.8     1.20         7.9%
f5       0.312     21.3     6.18        82.2%
f6       0.120     10.6     2.15        10.3%

trust score: mean 58.7   sd 6.94   range 32.0-70.3
```

**f5 alone supplies 82% of the discrimination.** f2 holds the largest weight and
contributes 8%. So for the majority of the corpus the Trust Score is, in effect,
a temporal-burstiness score with two constants added — and f5 is the factor whose
zero point was only corrected today (E7) and whose "what counts as normal
arrival" question is still explicitly open.

*(f4 excluded from this pass: it needs the sentiment layer, which is slow to
recompute. The 3-factor case measured here IS the common one — f4 is
uncomputable for 177 of 288 products — but the 111 products that do have f4 will
be less f5-dominated.)*

**What follows from it.** Any claim that the Trust Score is a six-factor
composite is not supportable on this corpus. It is currently:

| factor | state |
|---|---|
| f1 | unavailable — detector is a machine-text detector (E2 = chance) |
| f2 | computes, 8% of variance, all four signals near-constant (E8b) |
| f3 | unavailable — nothing to measure |
| f4 | **real**, and the project's distinctive contribution — 111 of 329 products |
| f5 | **real**, 82% of variance, zero point fixed E7, upper calibration open |
| f6 | saturated for 56%, bounded by our own collection cap |

> **f1's row is doubly superseded (2026-08-04).** It was written when f1 ran on
> the placeholder phi. f1 was then switched on with the real Ott-trained
> detector (2026-08-03) — so "unavailable" stopped being true — and **E9b then
> measured that detector at AUC 0.550 on this corpus**, so the row's verdict is
> right for a reason it did not give. E2's finding is not the operative one:
> the detector was retrained on Ott (human deception) precisely to answer E2,
> and it is *that* retrained detector E9b fails. See the E9b section.

That is a defensible paper — f4 and f5 are genuine, measured, and their failure
modes are documented — but it must be *stated*, not discovered by an examiner.

### The standing pattern

Three factors, three different upstream data problems, all invisible until the
pipeline ran on real data:

| factor | problem | kind | status |
|---|---|---|---|
| f3 | target population removed by FTC policy in 2016 | nothing to measure | open (step 4) |
| f4 | 74% of YouTube units unusable | contaminated input | basis resolved; collection fixes pending live verification |
| f5 | pools two non-overlapping time windows | contaminated basis | **basis fixed**; **zero point fixed (E7)**; "what is normal" open |

**The factor arithmetic has been correct throughout** -- `verify_trust_math.py`
passes 82 checks and has never failed. Every problem is in the data reaching the
formula. That is worth a paragraph in the report: it is the honest version of
"we built it, then found out what it actually does", and it is a stronger result
than a clean run would have been, because a clean run on this corpus would have
meant the diagnostics were not looking hard enough.

## E11: f3 closes -- but E3b closed it on the wrong term (2026-08-04)

E3b measured **disclosure** and concluded "nothing to measure". f3 has two terms:

```
sigma(u) = P(promotional | text) * (1 - disclosed(u))
```

and it returns `None` because of the **first** one. `promo_prob` is declared in
the schema, the DB model and the bootstrap, and **no code in the project ever
assigns it**. Confirmed: 0 of 286 scored products carry an f3.

Note the arithmetic runs opposite to E3b's conclusion — near-zero disclosure
does not kill f3, it *simplifies* it, because `(1 - disclosed) ~ 1` leaves
`sigma ~ P(promo)`. That quantity had never been measured.
`python -m src.eval.diagnose_f3_promo` measures it, over 66,689 units.

**Gate A — does promotional register vary?** Three lexicons, three answers:

| lexicon | prevalence | per-product sd | products at zero | verdict |
|---|---|---|---|---|
| hype ("game-changer", "blown away") | 1.34% | 0.0169 | 26.2% | **varies** |
| affiliate ("use my link", promo code) | 0.03% | 0.0030 | 93.0% | near-constant |
| disclosure | 0.03% | 0.0035 | 93.7% | near-constant (confirms E3b) |

The affiliate row kills the tempting alternative — rebuild f3 on commercial
*intent*, which is closer to what "sponsorship independence" names than tone
is. There is no affiliate content in retail reviews.

**Gate B — is it just f1 again?** This was the real risk: the Ott detector
learned "written by someone who never used the product", and hype is a
plausible surface form of that. It is not:

```
product level   r(hype rate, f1)  = +0.043    n=286
unit level      r(hype flag, phi) = -0.004    n=12,000
mean phi        flagged 0.161     clean 0.169
```

**phi is blind to promotional register**, so f3-on-hype would be genuinely
independent information. That is what makes this a harder call than E3b made it.

**It is still not worth its weight.** `f3 = 1 - hype_rate` through the
production weights, all 286 products:

```
f3             mean 0.9867   sd 0.0169   range 0.862-1.000
weight taken   0.1697
contributes    16.75 points, sd 0.287
VARIANCE SHARE                   0.33%
effect on TS   +5.69 points flat, and the spread SHRINKS 13.6%
```

17% of the weight for 0.33% of the discrimination, bought by compressing every
score toward the mean. `W_FLOOR = 0.10` means entropy weighting cannot
neutralise a near-constant, only dilute into it — **and a real but tiny factor
trips that floor exactly as a fake one does.** This is the same arithmetic the
old docstring got right about `assert f3 = 1.0`.

**And it cannot be rescaled honestly.** f5 escaped this trap with an external
zero point (a Poisson null), so the obvious move is an external anchor: what
hype rate does text *written to sell* have? There is no anchor there:

```
Ott        deceptive 5.88%  vs truthful 4.25%   ratio 1.38x
Salminen   fake      1.75%  vs real     1.61%   ratio 1.09x
```

People paid to write convincing fake reviews are barely hypier than people
describing a real stay. Normalising by that would be normalising noise, and
rescaling to this corpus's own spread instead is the "define normal as whatever
this corpus does" trap `calibrate_f5` exists to refuse.

*(Salminen's disclosure rate does separate its classes, 2.64% vs 0.98%. Not
usable — Salminen's fake half is GPT-2 output, so that is a language model
reproducing disclosure boilerplate, not evidence about human sponsorship.)*

**Report it as this, not as E3b's version:** promotional register is real, is
independent of f1, and is too rare to carry a factor. Not absent. An examiner
who greps the corpus for hype language will find some, and "nothing to measure"
would look unchecked.

**Also fixed here:** `TAU_PROMO` was documented `# HOW: F1-optimal on the
300-unit hand-labelled gold set`. **That gold set does not exist.** The
threshold was never fitted, and an unfitted constant documented as F1-optimal
survives review by looking finished — the same class of defect as the old
`SIGMA_CAL` placeholder, but worse for being dressed as a result.

## E9b: phi does not transfer, and f1 is switched ON while it doesn't (2026-08-04)

`python -m src.eval.build_f1_validation --score`, 100 labelled units.

f1 was switched on 2026-08-03 on the strength of the detector's Ott numbers
(5-fold CV 0.831 accuracy, 0.905 ROC-AUC) with the transfer to electronics
recorded as unvalidated. E9b is the check that settles it. It does not clear.

```
precision 0.300   recall 0.119   F1 0.170
AUC of phi against the labels   0.550    (0.5 = chance)
```

**The band comparison is the finding, not the precision figure.**

| band | n | judged NOT real use | mean phi (real use) | mean phi (not) |
|---|---|---|---|---|
| flagged (phi >= `TAU_FAB`) | 40 | **30%** | 0.701 | 0.687 |
| borderline | 30 | 23% | 0.358 | 0.348 |
| clean (phi < 0.20) | 30 | 23% | 0.033 | 0.055 |

The three bands are cleanly separated by phi — 0.70, 0.35, 0.03 — and are
**indistinguishable on the thing phi is supposed to measure**: 30% against 23%,
on 40 and 30 units. Inside the flagged band mean phi is *fractionally higher for
the units judged genuine*. That is a detector reproducing its Ott training
distribution, not one reading deception in electronics reviews.

**The labelling did not cause it.** 10 of the 26 "not real use" labels are
off-topic YouTube comments — jokes, a college-admissions question, channel
donation spam. Those are not fabricated reviews, they are *not reviews*, and
scoring them as fabrications pools two populations under one label — the defect
E4b found in `no_product_mention`, one level up. Removing them moves AUC to
0.611 and precision **down** to 0.222:

```
                   n    AUC    95% CI (Hanley-McNeil)   precision  recall
all rows         100   0.550      [0.419, 0.681]          0.300     0.119
excl. off-topic   90   0.611      [0.452, 0.770]          0.222     0.167
amazon only       77   0.592      [0.385, 0.798]          0.133     0.145
```

**State the interval, not the point estimate.** 100 units cannot distinguish
0.55 from 0.68. What all three cuts *do* establish is the pair of statements
that matters: every interval contains 0.5, and every interval excludes the
**0.905** measured on Ott. The check cannot say phi is worthless here; it can say
phi has lost the discrimination it was switched on for, under every cut.

**WHO LABELLED THIS, AND IT MUST TRAVEL WITH THE NUMBER.** The 100 labels were
produced by an LLM (Claude Opus 5), **not by a human annotator**, and
`build_f1_validation.py`'s docstring specifies a human hand-check. Recorded in
full in `data/annotation/f1_validation_provenance.md`. Three deviations:
one rater, so inter-annotator agreement is undefined rather than small; no
domain grounding; and — the one that would matter if the result had gone the
other way — **a language model was asked to judge text for signs of having been
written without real experience of the product**, which is not a neutral
instrument. If phi and the rater share a blind spot, that bias runs toward
*clearing* a detector a human would fail. It came out negative anyway, which is
the direction the bias does not explain. Blinding held: the key was not opened
until all 100 labels were written and saved.

**This is not a clean negative and should not be reported as one.** Redo it with
the three human annotators before any claim rests on it.

**Why this reached every factor, not just f1.** phi does not only feed f1: at
`TAU_FAB = 0.50` it sets **credible-subset membership and omega for f2, f4, f5
and f6**. With it on, ~8% of units were dropped from every factor on a cut that
ranks genuine and non-genuine text about equally — and the drop is not random
with respect to writing style, which is worse than dropping 8% at random.

**Retuning `TAU_FAB` was not an option.** Moving the threshold reallocates units
between bands that are already indistinguishable on the label; no cut point
recovers discrimination the score does not have.

### RESOLVED 2026-08-04: f1 is switched OFF

`F1_ENABLED = False` (`fake_detect.py`). Same shape of decision as E11 took for
f3: the factor is not reported rather than reported with a number that does not
mean what its name says. The alternative — keep it on and print AUC 0.550
[0.419, 0.681] beside the 0.905 — is not defensible while the 100 labels behind
the 0.550 are LLM-produced.

Disabling is well-defined rather than a hole, which is why it was the cheap move:
`credible_subset` keeps units whose phi is `None` ("absence of evidence of
fabrication is not evidence of fabrication") and `effective_weight` falls back to
`source_weight`, so f2/f4/f5/f6 revert to plain `lambda_s` weighting and
`f1_authenticity` returns `None`. Verified end to end: 40 units in, 0 scored,
`factors_unavailable = ['f1', 'f3', 'f4']`, full credible subset retained.

Pinned by `test_f1_is_disabled_until_a_human_replication_clears_it`, so switching
it back on is a deliberate edit that has to confront the test rather than a flag
that drifts True again. `F1_PROVENANCE` now carries **both** numbers — 0.905 and
0.550 — and `test_provenance_names_the_measured_transfer` requires both, because
quoting the 0.905 alone is the specific misreading available here.

**`data/eval/corpus_scores.json` (289 products) was produced with f1 ON and is
now stale.** Re-run `score_corpus` before quoting any score from it. Every
factor moves, not only the one that disappears — phi was in omega for all of
them. The Trust Score now runs on **f2, f4, f5, f6**.

### The standing pattern, extended

The file already records three factors broken by upstream data problems. E9b is
a fourth entry in a *different* pattern that now has two members — **a model
measured on one population and deployed on another**:

| model | measured on | deployed on | outcome |
|---|---|---|---|
| sentiment | Amazon reviews, English, star weak labels (E3a, 0.940) | YouTube comments, 19.9% unreadable | caveat recorded, language gate added |
| f1 phi | Ott, 1,600 hotel reviews (0.905 AUC) | 66,633 electronics reviews | **AUC 0.550, E9b** |

Both were flagged as caveats *before* being measured, and in both cases the
caveat was the real finding. Worth a line in the report: the project's own
docstrings named this risk correctly each time, and the value came from spending
the day to measure it rather than from having predicted it.

## E12: f3 is REBUILT and returns a number -- on ground truth (2026-08-04)

E11 closed f3 by measuring promotional REGISTER in comment text. That is the
wrong object. Sponsorship is a property of the CREATOR and it is declared on the
VIDEO; a comment is written by a viewer, and a viewer is not sponsored. E11's
affiliate lexicon found 19 units corpus-wide and 17 of them were the creator's
own pinned ad -- an advertisement sitting in the comments, not a sponsored
opinion.

**The right object is reachable, and it carries ground truth.** YouTube requires
creators to declare paid promotion and exposes it as
`paidProductPlacementDetails.hasPaidProductPlacement`. `source_url` already
carries the video id, so the join is offline for everything already collected.

```
f3(p) = 1 - sum(omega * sigma) / sum(omega)   over p's YouTube units
sigma(u) = 1 if u's video declared paid promotion else 0
```

**No threshold, no lexicon, no calibration.** That is what escapes E11's trap,
which was fundamentally about an unfittable constant on a weak signal.

```
374 videos, 10 declared paid (2.7%)      7,480 / 7,480 units joined, zero misses
f3 computable   134 products (>= F3_SRC_MIN youtube units)
f3   mean 0.9910   sd 0.0614   min 0.4013      (VARY_SD_MIN = 0.01, clears 6x)

B07B3TX6MF            91/152 units sponsored   f3 = 0.401
IN-BOAT-RKZ255PRO     22/75                    f3 = 0.707
IN-SONY-WHCH520       17/67                    f3 = 0.746
IN-PTRON-BASSBUDSDUO   1/17                    f3 = 0.941
```

**SPARSE AND STRONG, WHERE E11'S BASIS WAS DENSE AND WEAK -- that is the
distinction that reverses the verdict, and it is not a matter of degree.** Hype
gave every product 0.986-1.000 at sd 0.017: a constant wearing a factor's name.
This gives exactly 1.0 to 130 of 134 products and then drops to 0.40, because
those four really do draw most of their second-source evidence from advertising.
A factor that is silent until it has something to say is not the same defect as
one that never has anything to say. **Note three of the four are the India demo
products**, so f3 will visibly do something in front of the panel.

**Four design decisions, each of which could have silently broken it:**

1. **A separate `video_sponsored` field, NOT `promo_prob`.** `credible_subset`
   drops units with `promo_prob > TAU_PROMO`, so routing it there would evict 91
   of B07B3TX6MF's 152 units from f2/f4/f5/f6 -- a far larger change than
   building f3 -- and would then defeat f3 by deleting exactly what it measures.
2. **Computed over ALL units, not the credible subset**, for the same reason f1
   is. Measuring the sponsored share of a set the sponsored units were already
   removed from returns 1.0 for everyone.
3. **The disclosure exemption is deliberately NOT applied.** `(1 - disclosed)`
   exempts a unit whose OWN AUTHOR disclosed; here the declaration belongs to the
   creator, not the commenter, who disclosed nothing and is still measured under
   an ad. Applying it literally is self-defeating anyway -- the declaration IS
   the detector, so `disclosed = 1` exactly when sponsorship is found and f3
   collapses to 1.0 everywhere.
4. **`F3_SRC_MIN = 10`**, same value and reason as `N_SRC` / `F5_SRC_MIN`.
   f3 is a SHARE, so its resolution is 1/n. Ungated it penalised 10 products,
   but 6 had fewer than 10 YouTube units and **two scored exactly 0.000 off 3 and
   7 units** -- the factor's most extreme value from almost no evidence.

**THE DESCRIPTION-REGEX ALTERNATIVE WAS MEASURED AND REJECTED.** Over the 364
videos WITHOUT the flag, `AFFILIATE_RE` matches 171 (47%) because every tech
channel links Amazon, and `SPONSORED_RE`'s 20 hits are negations and business
solicitations:

```
"This Giveaway is conducted by TrakinTech and is NOT sponsored by YouTube"
"I am in NO WAY affiliated or sponsored by Logitech"
"For Sponsorship - contact@technicohimanshu.com"
```

A detector that reads "I am in no way sponsored by Logitech" as sponsorship is
worse than no detector. Do not add it back as a recall improvement.

**CAVEAT THAT MUST TRAVEL WITH THE NUMBER: it UNDER-counts.** The flag is
self-declared, so a creator who takes money and does not tick the box is
invisible. A high f3 means "no DECLARED sponsorship", never "no sponsorship".
The error direction is the safe one -- sponsorship is never invented -- but the
claim must be stated in the weaker form.

**Open follow-up, deliberately not bundled:** sponsored units still feed
f4/f5/f6. Excluding them is arguably right (an audience under an ad is weaker
evidence) but would change every existing f4 number, which is a separate
decision. Quota cost of the whole thing: **8 units**, and it does not touch the
`search.list` ceiling. New: `src/collect/youtube_video_meta.py`,
`src/intelligence/sponsorship.py`, `tests/test_sponsorship.py` (+19).

## E13: what to do about f1 and f2 -- both measured, neither worth its fix

Both factors stay in the score. Neither gets the expensive repair its own
diagnosis proposed, and in both cases that is because the repair was **measured**
rather than argued about.

### f2: the E8 fix buys half a point. Do not spend the day.

E8 concluded f2 needs "author history from the full Amazon dump rather than our
per-product sample". Bounded before committing: `n_reviews` replaced by a
uniform full-range spread, which is **better than reality would supply**.

```
f2 as built             sd 0.0314   =  1.78 trust-score points of spread
f2 with n_reviews fixed sd 0.0411   =  2.33 points            (1.31x)
```

Half a trust-score point, for a pass over 43.9M reviews to look up **49,985**
distinct authors -- and the dump is not on disk (`raw_cache.jsonl` is the 45k
sample). It is small because **the ceiling is not in `n_reviews`**:
`verified_purchase` holds 0.40 of the rubric and is 1.0 for 94% of units. Fixing
one signal cannot rescue a rubric whose heaviest signal is a constant, which is
what E8 itself found and this measurement confirms.

**Decision: f2 stays, unrepaired, and its flatness is REPORTED rather than
fixed.** "f2 computes for every product and varies 1.8 points across the whole
corpus, because every signal in its rubric is near-constant on this data" is an
honest sentence. Quietly leaving it at 0.568 of the weight while it contributes
8% of the variance is not.

### f1: stop retraining. Two failures, and they are complementary.

| training set | domain | construct | result |
|---|---|---|---|
| Salminen | **right** -- Amazon product reviews | **wrong** -- GPT-2 machine text | E2: chance on human deception |
| Ott | **wrong** -- hotel reviews | **right** -- human deception | E9b: chance on electronics |

**There is no corpus that is both**, and YelpChi -- the reserve option this file
records -- is a third attempt along the same axis: cross-domain (restaurants)
with labels that are Yelp's own filter output rather than ground truth.

**WHY OTT IS HOTELS, AND WHY THAT IS THE WHOLE PROBLEM.** Ott et al. needed
reviews they *knew* were fake, so they commissioned them: MTurk workers paid ~$1
to write a convincing review of a Chicago hotel they had never visited, against
truthful TripAdvisor reviews of the same 20 hotels. (Visible in the corpus layout
itself: `deceptive_from_MTurk` / `truthful_from_Web`.) **Hotels were chosen
because anyone can fake one** -- no expertise needed, which is what made the
collection possible at all. So the cues learned are the cues of *imagined
experience in a domain requiring no knowledge*: narrative, emotion, scene-setting,
few concrete details. Electronics reviews fail in the opposite direction --
model numbers, firmware, port compatibility. **The property that made Ott
buildable is the property that makes it non-transferable.** That is a better
sentence for the report than "cross-domain degradation", and it predicts the
result rather than describing it.

### The one in-domain signal, and the test that decides it

Amazon marks `verified_purchase`, and "reviewed it without buying it" is close to
Ott's actual construct:

```
verified=True    48,700  (93.7%)   mean text 235 chars
verified=False    3,300  ( 6.3%)   mean text 566 chars
```

3,300 in-domain weak labels, free, the same device E3a validated for sentiment.

**IT IS A MUCH LOOSER PROXY THAN STARS->SENTIMENT, AND THE CONFOUND IS VISIBLE
ABOVE.** Unverified reviews are **2.4x longer**, so a classifier can reach good
accuracy by learning "long = unverified", which is not deception. `unverified`
also captures gifts, bought-elsewhere, and Amazon Vine -- free product, honest
review. So this is a *testable* plan, not a promising one.

**Pre-register the test before running it, so the result cannot be talked into
being a success:**

1. Train on verified vs unverified, in-domain, controlling for length (match on
   length, or report performance within length bands -- an uncontrolled number
   here is uninterpretable).
2. Validate against **E9b's 100 blind labels**, which are the only judgements of
   the actual construct we possess.
3. **Success = ROC-AUC on those labels clearly above 0.550**, E9b's figure, with
   an interval that excludes it. Anything else and f1 stays off.
4. If it fails, **stop**. Two negatives plus a third is a result: published
   fake-review corpora do not transfer to this domain, measured three ways.

Cost: hours, not days, and it needs no annotation budget -- which matters,
because the annotator hours are committed to E5 and E5 is the long pole.

**And the cheap thing first, regardless: the E9b human replication.** ~2 hours,
the same 100 units, 3 annotators, blind. It converts "an LLM says the detector is
at chance" into a defensible result and is the only outstanding item on f1 as it
stands. Do that before the retrain, not after -- it is also the validation set
the retrain would be scored against, and an LLM-labelled validation set cannot
settle a question about whether a model detects what humans detect.

### The risk of leaning further on f5

E8c measured f5 at 82% of the variance when f4 is absent (177 of 288 products).
f1 off and f2 flat means that share grows: for the common case the Trust Score is
close to a temporal-burstiness score with f6 added. That is not a reason to keep
a broken factor as ballast, but it does make **f5's upper calibration ("what
arrival rate is normal") more load-bearing than it was**, and that question is
still open. If there is one more modelling investment after E5, it is that one --
not f1 and not f2.

## E14: the in-domain weak label fails too. f1 is closed. (2026-08-04)

`python -m src.eval.f1_verified_purchase` (new, +11 tests). E13 pre-registered
this and it does not pass.

The last available route was a label from THIS corpus rather than a third
published one: Amazon marks `verified_purchase`, and "reviewed it without buying
it" is close to Ott's actual construct.

```
LENGTH ALONE predicts verified/unverified   ROC-AUC 0.678
in-domain CV, UNMATCHED                     ROC-AUC 0.679
in-domain CV, LENGTH-MATCHED                ROC-AUC 0.588
on E9b's 100 labels                         ROC-AUC 0.613  95% CI [0.482, 0.743]
bar to clear (E9b, the Ott detector)                0.550
```

**THE SECOND LINE IS THE RESULT.** Uncontrolled performance is 0.679 against a
length-only baseline of 0.678 — **the classifier was the confound, essentially
in its entirety.** The pre-registration named this before the run precisely
because unverified reviews are 2.24x longer (610 vs 273 chars), and an
uncontrolled number here would have looked like a working detector. Match on
length and it falls to 0.588.

**FAIL, and note exactly how it fails.** On E9b's labels the point estimate
0.613 clears 0.550, and the interval [0.482, 0.743] contains both that bar and
chance. E13 required the interval, not the point estimate, and this is why:
reading the point estimate alone is how a failed experiment gets talked into
being a success. Pinned by
`test_a_point_estimate_above_the_bar_is_not_a_pass`.

**Why unverified is a loose proxy, confirmed by the length gap itself.** It
captures gifts, bought-elsewhere, and Amazon Vine — free product, honest review,
usually a long careful one, which is very likely *why* the lengths differ. So the
label's biggest signal is a population that is not deceptive at all.

### f1 is now closed on three measured negatives

| attempt | domain | construct | result |
|---|---|---|---|
| Salminen | right | wrong (GPT-2 machine text) | E2: chance on human deception |
| Ott | wrong (hotels) | right | E9b: 0.550 [0.419, 0.681] on ours |
| verified_purchase | **right** | **weak proxy** | E14: 0.613 [0.482, 0.743], fails |

**This is a result, not a gap.** Two published fake-review corpora and one
in-domain weak label, measured three ways, none of which detects fabrication in
electronics reviews. Report it as the finding it is — with the standing caveat
that E9b's validation labels are LLM-produced, so the *strength* of all three
negatives rests on a validation set that still wants the human replication.

**Do not attempt a fourth.** YelpChi is cross-domain with algorithmic labels — a
repeat of the axis that already failed twice. The remaining honest route is
in-domain human deception labels, which is annotation, and the annotator hours
are committed to E5 (the long pole). That trade is not close.

## E5: the validation runs, and the headline is a negative (2026-08-08)

`python -m src.eval.score_annotation`. Three annotators, 60 products, blind, no
system output shown. **This is the experiment the whole project exists to
support**, and it now has a result.

### Agreement clears the floor, but only after one annotator was redone

```
Krippendorff's alpha (ordinal)   0.6480    floor 0.60 (fixed in RUBRIC.txt
                                           before any data was collected)
pairwise  a-b +0.901   a-c +0.515   b-c +0.617
```

**The first pass FAILED at alpha 0.105**, and the reason matters more than the
number. Annotator B's ratings were not made from the evidence packets: on a
product with `amazon:1, youtube:7` B wrote *"extensive reviews from verified
buyers over many years"* and rated 7; on one with **zero** Amazon units, *"strong
long-term review history with thousands of customer opinions"*, rated 7. A and C
both correctly read those as thin or contaminated.

Every QA check in place at the time PASSED for B — scale engagement, the
`n_units` confound, justification distinctness and length are all properties of
the RATINGS, and none of them looks at whether the justification describes the
packet. `unsupported_claims()` was added for exactly that and separates the
three cleanly (a: 0, b: 3, c: 1) **without the threshold being moved** — the
hits print regardless of threshold, because a lexical check should surface rows
for a human, not adjudicate an annotator.

B redid all 60 with the packets open. **CAVEAT THAT MUST BE REPORTED:** B's
second pass was not independent of the feedback, which is why a-b (+0.90) is the
outlier pair against a-c (+0.52). `RUBRIC.txt` sanctions exactly this remedy, so
it is within protocol — but an examiner will notice a-b, and the before/after
belongs in the report.

### The refusal gate is validated, and this is the strongest result

```
refused by the system   n=10   mean human 3.37   max 5.0
scored by the system    n=50   mean human 4.68
difference +1.31        95% CI [+0.57, +2.09]     excludes zero
```

Ten of the sixty products fall below `N_MIN` and get no score at all. They drop
out of every correlation, so they looked like a sample-size limitation. **They
are the cleanest validation in the project**: three independent raters judge
exactly those products less trustworthy. A refusal is a first-class output of
`compute_trust_score`, and this is the only direct test that it is a CORRECT
one.

### The Trust Score does not track human judgement

```
spearman(mean human, Trust Score)   -0.110   95% CI [-0.413, +0.221]   n=50

f6 +0.271   f5 +0.255   f2 +0.180        f4 -0.196 (n=15)
f3 -- constant over these products, no rank order to correlate
```

Not anti-correlated: no detectable relationship. Three of four available factors
lean the right way individually and the composite sits at zero. **n differs
sharply by factor** — f4 is available on 15 of the 50, f3 on 22 — which is why
every coefficient carries an interval and why comparing a rho at n=15 against
one at n=50 is the specific misreading those intervals block.

## E15: the weights are not the problem — f3 and f4 are (2026-08-08)

`python -m src.eval.e5_weights`. Alpha cleared, so the score can finally be
tested against a human target.

**Pre-registered: the refit FAILS and the current weights stand.** Grid search
over the weight simplex (455 allocations, `W_FLOOR` respected), leave-one-out CV:

```
in-sample best   +0.3851     <- printed only so the overfit is visible
out-of-fold      +0.2615     95% CI [-0.0403, +0.5244]
baseline         +0.2411
bar: the out-of-fold interval must EXCLUDE the baseline.  It does not.
```

No allocation reliably beats weights fitted on synthetic data. The 0.12 gap
between in-sample and out-of-fold is what 50 products and four free parameters
buys, and it is why the CV was fixed in advance. **The score's problem is not a
tuning problem.**

**Exploratory, and it reframes the headline.** The baseline above omits f3, so it
is not the shipped score. Reconciling that gap was the finding:

```
f2+f3+f4+f5+f6  (shipped)   -0.1096   CI [-0.4373, +0.2013]
f2+f4+f5+f6                 +0.1598   CI [-0.1767, +0.4551]
f2+f3+f5+f6                 +0.0099   CI [-0.3122, +0.3180]
f2+f5+f6                    +0.3245   CI [+0.0193, +0.5834]  *
```

f2, f5 and f6 together DO track human judgement. The composite fails because f3
and f4 pull against them — **the two factors this project is proudest of.** f4
is the distinctive contribution no published system implements; f3 was rebuilt on
ground truth four days earlier.

**FOUR SUBSETS WERE COMPARED AFTER SEEING THE DATA.** The interval on the best is
optimistic by an unquantified amount. Record it as a hypothesis, not a result;
confirming it needs a pre-registered test on products these annotators have not
rated, which do not exist. There is also an innocent explanation: f4 is present
on 15 of 50 and f3 on 22, so adding a factor to SOME products distorts
cross-product ranking regardless of that factor's quality.

## E6: nothing separates, and the star rating is bottom (2026-08-08)

`python -m src.eval.e6_baselines`. The SRS lists E6 under *"never cut"* and it
had never been run. E5 supplied the target it needed.

```
baseline                        n      rho            95% CI
B3 positive sentiment share    53   +0.282   [-0.002, +0.532]
B2 review count                50   +0.273   [-0.003, +0.518]
B5 single factor f6            50   +0.271   [-0.004, +0.515]
B5 single factor f5            50   +0.255   [-0.034, +0.530]
B5 single factor f2            50   +0.180   [-0.154, +0.508]
B4 equal-weighted factors      50   +0.109   [-0.217, +0.414]
Trust Score                    50   -0.110   [-0.413, +0.221]
B1 average star rating         52   -0.208   [-0.472, +0.077]
```

**EVERY INTERVAL OVERLAPS EVERY OTHER.** Per the pre-registration written into
the docstring before the run, that is reported as *"no baseline separated"*, not
as a ranking. On n=50 a table sorted by point estimate is a table sorted by
noise.

Three things survive that do not depend on the ordering:

- **The star rating does not track human trustworthiness judgement either
  (-0.208).** The comparison of record is a tie between two things that both
  fail, which reframes E5's negative: the finding is partly about how hard the
  construct is, not only about this score.
- **All three single factors sit above both composites.** Combining does not
  help here — the same signal E15 found from the other direction.
- **Equal weights (+0.109) beat the fitted weights (-0.110)** on point estimate.
  Overlapping, so not a finding, but a second independent hint that the
  weighting is where the composite loses.

## E9b REPLICATED: f1 is closed on human labels, not machine ones (2026-08-08)

f1's three negatives all rested on 100 validation labels produced by an LLM
rather than the humans `build_f1_validation.py` specifies. Three annotators have
now labelled the same 100 units, blind. **The finding holds, and slightly
harder.**

```
phi vs the labels                AUC     95% CI          n
LLM labels (E9b as filed)       0.550   [0.419, 0.681]   74+26
HUMAN MAJORITY (replication)    0.508   [0.390, 0.626]   63+37
  human a alone                 0.512   [0.393, 0.630]
  human b alone                 0.515   [0.400, 0.630]
  human c alone                 0.512   [0.390, 0.635]
```

0.508 is chance to three decimal places, and every individual rater lands at
0.51, so it is not an artefact of the majority vote. Pairwise human agreement is
**90.7%** — far better than E5's product-level task, as expected: "does this read
like real use" is a much narrower judgement than "how trustworthy is this
evidence base".

**The band table is the clearest form of the result:**

```
flagged (phi >= TAU_FAB)   15/40 judged NOT real use   38%
borderline                 11/30                       37%
clean   (phi < 0.20)       11/30                       37%
```

Three bands the detector separates cleanly by phi, and humans cannot tell them
apart at all.

**The LLM labels agreed with the human majority 89.0% of the time** — close, but
they OVERSTATED the detector (0.550 against 0.508). This project used a model as
a stand-in annotator and then asked what that was worth; that is the answer, and
it says the caveat attached to E9b and E14 was the right one to have written.

*(Sheets returned through Excel carried cp1252 mojibake in 18 of 100 rows. The
word sequence was verified identical to the original in all 100 rows for all
three raters before promoting, so only punctuation rendering changed.)*

## Order of work (revised)

**1. Collection-quality fixes -- DONE 2026-07-28, but unverified against the live API.**

Two fixes are implemented and tested offline. They change what
future collection puts in the cache; they do not touch f4's definition.

   - **Comment language gate.** `is_noise()` now rejects text the English
     sentiment model cannot read, via `src/preprocess/language.py`. Applied
     retroactively to the 3,181 units already collected, it drops **633 (19.9%)**
     -- units that passed the old filter and are currently feeding f4 a
     confident-looking `neutral`.
   - **Video relevance check.** `video_is_relevant()` verifies the video title
     carries the model number, the brand, or two distinctive product words
     before a `commentThreads` call is spent. `search.list` is priced per call,
     not per part, so `part="id,snippet"` returns the title at **no extra quota
     cost**. Deliberately permissive: a false accept costs one mixed video, a
     false reject costs the product its entire second source.

   **Correction to an earlier version of this file:** it recommended adding
   `relevanceLanguage=en` to the search call. That was already there
   (`youtube_loader.py:292`). It biases which *videos* come back and does
   nothing about the language of their *comments* -- Indian tech-review channels
   post English-titled videos with Hinglish comment sections, which is exactly
   the population that needed catching. The gate had to go on the comment, not
   the search.

   **VERIFIED against the live API 2026-07-28 — and it found a false reject.**
   The `--limit 5` run produced exactly one `skipped off-topic video` line, and
   the skip was wrong:

   ```
   product  OmniMount OCSBA Universal Sound Bar Mount for 32-Inch or Larger
   skipped  "Amazing Omni-Mount TV Wall Mount Full Motion Articulation (S…"
   ```

   That video is about this brand. All three checks failed at once, two of them
   for reasons with nothing to do with relevance:

   1. **The model number was a size spec.** `_model_number` returned `'32-Inch'`
      — it takes the first token mixing letters and digits, and the real code
      (`OCSBA`) is pure alpha, so the heuristic cannot see it. A wrong model
      number is worse than none: it is the *strongest* signal in the check and
      simply never matches, whereas `None` falls through to the brand and word
      tests. Spec tokens are now excluded, so this returns `None`.
   2. **`'omnimount'` is not a substring of `'omni-mount'`.** Creators punctuate
      brand names however they like. Brand and model are now matched on a
      squashed form with all non-alphanumerics removed.
   3. Only one distinctive word hit (`mount`), so the fallback could not save it.

   The word rule was deliberately **not** changed to token matching, tempting as
   it looks for the hyphen problem — that would silently start rejecting plurals
   (`webcam` no longer matching `webcams`), which is how roundup videos match. It
   keeps its substring test and merely gains the squashed form as an extra way to
   hit, so the change is **monotone more permissive** and nothing that passed
   before can now fail. That is the safe direction for a filter whose false
   rejects cost a product its entire second source.

   Pinned by `TestRelevanceIgnoresSeparators` and
   `TestModelNumber::test_size_specs_are_not_model_numbers`.

   **The other four products in the spot-check yielded 0 units for legitimate
   reasons** — comments disabled on two, no usable comments on the others. That
   is real source coverage, not a collector fault. `B00DLKE8C2` was released from
   the progress file so the fixed check gets to retry it; the rest were left
   marked, because re-running them would just re-fail at 100 quota units each.

   This is a stopgap in the right place, not a replacement for `src/resolve/`.

   **`--limit` was broken, and it is why this had not been verified.**
   `limit_products` sliced the *product* list **before** the resume filter, so on
   every run after the first it sliced products that were already attempted,
   found nothing to do, printed `Cache hit`, and spent no quota at all. With 107
   products attempted and the E5 ordering putting the same ones in front,
   `--limit 5` was a guaranteed no-op. Now applied after the resume filter.
   Pinned by `test_limit_applies_to_remaining_products_not_the_whole_list`.

   **There is a second daily quota, and it is the binding one.** Discovered
   2026-07-28 when the spot-check finally made a live call:

   ```
   HTTP 429   reason: rateLimitExceeded
   "Quota exceeded for quota metric 'Search Queries'
    and limit 'Search Queries per day'"
   ```

   At that moment `videos.list` (1 unit) still succeeded, which proves the two
   ceilings are independent — the 10,000-unit budget had room and search alone
   was blocked. Since exactly one `search.list` call is made per product,
   **searches/day is products/day**, and that is the real limiter rather than the
   unit arithmetic. The two happen to coincide at ~100 products/day (100 searches
   x 100 units = the whole budget), which is why it went unnoticed; they stop
   coinciding the moment anything else spends units or a quota increase is
   granted on one metric and not the other. `estimate_quota()` now reports both
   and names the binding one.

   Note the reason code is `rateLimitExceeded`, which elsewhere means a
   *transient* limit that clears in seconds. `_raise_if_quota` previously treated
   every `rateLimitExceeded` as a spent quota day — so a genuine transient limit
   would have stopped the run and thrown away ~10,000 unspent units. It now
   classifies on the message (which names the limit) rather than the reason code,
   and a transient limit raises `RateLimited` with "re-run now", not "re-run
   tomorrow".

**2. Decide the f4 neutral question. — DONE.** Two-bin, neutral mass abstains.
Full reasoning and evidence in the RESOLVED section above. State it in the report
with that evidence: an examiner who finds a 70% neutral rate unexplained is far
worse than one who reads that you found it, measured it, and can say why the
correlation between the two sources' neutral rates is -0.032.

**3. Resume YouTube collection. — DAY 1 DONE 2026-07-28, 93 products left.**

```
97 products attempted        1,505 new units (79 duplicates)
corpus 3,181 -> 4,689 units  products covered 77 -> 134
products with >= N_SRC       49/77 -> 80/134
25 off-topic videos skipped  (~13% of the ~194 videos considered)
```

Stopped cleanly on the **search** ceiling, and the new message named the right
limit: `daily SEARCH allowance ('Search Queries per day')`. 93 products remain =
**one more quota day**. Re-run `python -m src.collect.youtube_loader` after
midnight Pacific (12:30 IST); it resumes from the progress file.

**All 25 skips were read, not just counted.** The great majority are correct and
several are exactly the failure mode the check was built for:

```
'Love your yy 10FT'      -> "Are These Albums 10/10 #shorts #music #reaction"
'BANGTING 20 Pieces...'  -> "How to protect your Batting Gloves from damage"
'Seagate Desktop HDD'    -> "Hard Drive Brands का काला सच" (Hindi)
```

Three that *looked* like false rejects on the log line are correct on inspection,
which is worth recording so they are not "fixed" later:

- `WD 2TB My Cloud` (a NAS) vs a `WD 2TB My Passport` (portable drive) video —
  genuinely different products, zero distinctive-word hits.
- `Mount-It! MI-849` vs a `MI-4110` assembly video — different model, and the
  video title never says "Mount-It".
- `Solo New York Pro Aegis messenger bag` vs a `Re:fresh Backpack` video —
  different product, brand not in the title.

**One genuine false reject, and its cause is a single data gap.** `Road ID for
Apple Watch` has **`brand: None`** in `meta_cache.jsonl`, so the brand check —
the second-strongest signal — was simply unavailable, and `road` alone gave one
word hit against the two required. Measured across the corpus:

```
no brand in metadata            1 / 300   (0.3%)
no detectable model number    103 / 300   (34.3%)
NEITHER (word rule only)        1 / 300   (0.3%)
```

So this is **not systemic** — it is one product, and not worth engineering around.
The 34.3% with no model number are fine, because brand covers them. Worth
re-checking if the brand-missing rate ever rises.

One residual weakness, recorded but deliberately not fixed on this evidence:
brand **abbreviations** are not matched (`Western Digital` does not match a video
saying `WD`). It cost nothing here — the WD skip was correct anyway — and
matching abbreviations would risk false accepts, which are now the more dangerous
error under two-bin f4.

**Consider re-collecting the 107 products already attempted.** They were
collected under the old filters, so ~20% of their units are unreadable and an
unknown further share came from off-topic videos. Re-collection costs ~1.2
quota-days and would make the whole corpus consistent; leaving it means the
report has to explain two collection regimes. Your call -- it is a real cost
either way, and the alternative is filtering those units at read time and
saying so.

**4. ~~Decide what to do about f3~~ RESOLVED 2026-08-04 by E11 -- see below.**
f3 stays `None`, but for a different and more defensible reason than E3b gave.
Do NOT build the Gemini pipeline. Full evidence in the E11 section above and in
`f3_sponsorship_independence`'s docstring.

> **SUPERSEDED 2026-08-04 by E12.** f3 is REBUILT and returns a number. E11 is
> still right about what it measured -- promotional *register* in comment text
> cannot carry a factor -- but that was the wrong object. Sponsorship belongs to
> the creator and is declared on the video, and YouTube exposes the declaration
> as ground truth. "Do NOT build the Gemini pipeline" still stands, and more
> firmly: no classifier was needed at all. See the E12 section.

**4b. ~~Fix f5's basis~~ DONE — now decide its calibration.**

   - ~~**Basis.**~~ Done; see the RESOLVED section above. f5 mean 0.252 -> 0.354.
   - **Calibration (decide, don't default) — THE REMAINING BLOCKER.**
     **Measured 2026-07-28: `python -m src.eval.calibrate_f5` (new, +12 tests).**

     The trap was that retuning until the histogram over this corpus looks
     reasonable defines "normal" as "whatever this corpus does". The way out is a
     target from *outside* the corpus: a **Poisson null**. Burstiness is
     constructed so B = 0 *is* random arrival, so "what does f5 score a
     constant-rate stream" is a question about the statistic, not the data. Each
     simulated stream is matched to the real source's n and observed span,
     because burstiness is finite-size biased.

     ```
     354 product-sources, 400 simulated streams each

     f5 observed (real data)   mean 0.388   median 0.398
     f5 under a POISSON NULL   mean 0.595   median 0.591
     gap                       -0.208

     amazon    observed 0.393   null 0.598   (n=274)
     youtube   observed 0.369   null 0.585   (n=80)
     ```

     **Result 1 — the zero point is provably wrong.** A constant-rate arrival
     process, which by construction has nothing suspicious happening, scores
     **0.595** where it should score ~1.0. So roughly 0.40 of the penalty f5
     assigns to any product is a floor the statistic sits at, not a finding about
     that product. **This does not depend on the corpus being clean**, which is
     exactly why it is worth more than tuning by histogram.

     One identified contributor: `spike_ratio` compares a **discrete** 7-day
     window count against a **continuous** expectation, so it fires slightly even
     for a metronome (2-day spacing -> busiest window 4 vs expected 3.57 ->
     penalty 0.016). Small, but it is a floor that never goes away. Pinned by
     `test_regular_arrival_keeps_only_the_spike_discretisation_floor` so a
     recalibration has to confront it rather than absorb it into a weight.

     **Result 2 — and this is the part that limits Result 1.** 299 of 354 real
     sources (84%) are more bursty than the 5th percentile of their *own* matched
     null. Real review arrival is genuinely, systematically non-Poisson —
     launches, sales, holidays, solicitation emails are real and are not
     campaigns. So *"more bursty than random"* is the **norm** for honest
     reviews, not a red flag.

     Consequence: calibrating so Poisson scores 1.0 fixes the zero point but
     would still leave most real products bunched low, because they are
     legitimately not Poisson. **The null answers "where is zero", not "what is
     normal."** Choosing the reference for normal organic arrival remains a
     judgement with no null to appeal to — but it is now **one** decision instead
     of two, and the other is settled by arithmetic.

     The tool reads `F5_BURST_WEIGHT` / `F5_SPIKE_WEIGHT` / `F5_SPIKE_DIVISOR`
     and never writes them; picking the new values is yours.

   **RESOLVED 2026-08-02 (E7) — AND IT WAS NEVER A THRESHOLD.** The constants
   this section reserved for a modelling decision (`F5_BURST_WEIGHT`,
   `F5_SPIKE_WEIGHT`, `F5_SPIKE_DIVISOR`) are **unchanged**. Decomposing the
   null penalty by term settled it:

   ```
   mean null penalty      0.4064   -> f5 = 0.594
     burstiness term      0.0152   ( 3.7%)
     spike term           0.3912   (96.3%)

   raw B_n under the null   mean -0.0015    <- burstiness was correct all along
   raw spike_ratio          mean 10.15, median 7.70,  100% of null streams > 1.0
   ```

   `spike_ratio` divided an observed **maximum** window count by the **mean**
   expected count. A maximum over N overlapping windows exceeds a mean by
   construction, so a random stream scored 7.70 where 1.0 means "nothing
   unusual". The term is `clip((spike-1)/3, 0, 1)`, so anything >= 4 saturates:
   **98.7% of sources took the full 0.4 weight as a constant**, which is exactly
   why f5 was capped at `1 - 0.4 = 0.6` and did not discriminate. The 5 sources
   that escaped were the *densest* ones (n~300 over 360-825 d against a median
   span of 1655 d), so the term's only real variation tracked **collection
   density**, not manipulation.

   This is the same class as the ECE 3-class/2-class bug and f5's own pooling
   bug: **two quantities compared that are not comparable.** Not a threshold
   that needed moving. Fixed by dividing by the EXPECTED MAXIMUM under uniform
   arrival, estimated by simulation from a fixed seed and memoised on (n, span),
   ~2.5 ms per source.

   ```
   f5 on a POISSON null    0.594  ->  0.976     (the zero point, settled)
   f5 observed, mean       0.391  ->  0.681
   f5 observed, sd         0.144  ->  0.226     (it discriminates now)
   f5 observed, range   0.02-0.66 -> 0.05-1.00
   ```

   **Dropping the term was measured and REJECTED, and the reason is worth
   recording.** It ties on the null (0.974), and on corpus spread it looks
   *better* (sd 0.236, rho +0.997 with the old ordering). Both criteria are
   misleading: spread across a corpus of mostly-honest streams is not detection
   power, and agreeing with a metric already shown to be broken is not evidence
   of quality. Against planted campaigns (60 uniform arrivals over a year, plus
   k inside one day):

   ```
   k                        0      10      20      40      80
   spike term FIXED      0.982   0.809   0.562   0.464   0.393
   spike term DROPPED    0.961   0.928   0.872   0.780   0.654
   ```

   A +40 campaign sits **25.7 sd** below the honest mean with the term fixed and
   **2.9 sd** below it without — and at 0.780 it would land near the corpus
   *average*, i.e. invisible. The original rationale for having a spike term at
   all ("burstiness can miss a single large spike inside otherwise normal
   traffic") was right; only its denominator was wrong.

   Side effects, all deliberate: the 0.016 "discretisation floor" this file
   previously recorded is **gone entirely** rather than reduced, because a
   metronome scores excess 0.51 — less peaked than chance — once the reference is
   discretised the same way as the observation. `docs/trust_score_spec.md` and
   `docs/verify_trust_math.py` are updated (f5 poisson 0.886 -> 0.992, worked
   example 73.8 -> 75.3, small example 65.2 -> 66.7). The formula had been
   restated in THREE places, each warning about drift; production, `diagnose_f5`
   and `calibrate_f5` now share one definition, `factors.f5_penalty`.

   **STILL OPEN, and it must travel with any reported f5.** Observed mean 0.681
   against a null of 0.976, and 324 of 378 sources fall below the 5th percentile
   of their own matched null. Real review arrival is genuinely more bursty than
   random, so a low f5 is not by itself evidence of a campaign. The null settles
   where zero is; nothing settles what normal is. f5 is now **reportable with
   that caveat** rather than blocked.

**5. SemEval-2014 -- needs you, briefly. ~10 min.** Salminen and Ott are
DOWNLOADED and verified (Salminen sha256 matches OSF's published hash; Ott is
1,600 files in the expected 2x2). SemEval's splits sit on META-SHARE behind
account registration, which cannot be automated -- accepting a licence needs a
person. Verified 2026-07-28 that the gate is real, not a stale doc:
`/repository/download/<id>/` 302s to `/login/?next=...`.

**Use plain `http://`, not `https://`.** The HTTPS endpoints fail TLS (the
`elda.org` mirror negotiates an unsupported protocol; `dfki.de` serves a
self-signed chain), so any client that silently upgrades reports the site as
dead when it is alive. Over plain HTTP all three nodes return 200, and
`elda.org` redirects to `metashare.ilsp.gr:8080` anyway — the URL already in the
registry is the canonical one and did not need correcting.

1. Register at `http://metashare.ilsp.gr:8080/` and confirm the email.
2. Download **both** records (each has a Download button once logged in):
   - *SemEval-2014 ABSA Train Data v2.0 & Annotation Guidelines* — id `683b7092…f937f0`
   - *SemEval-2014 ABSA Test Data - Gold Annotations* — id `b98d11ce…fb03a155`
3. Unpack into `data/semeval2014/` (alongside `op_spam_v1.4/`).

Licence is **CC BY-NC-SA 3.0** — non-commercial, the same as Ott, and consistent
with this project's stated academic use.

**Do not substitute a GitHub re-host to skip the registration.** They exist
(`davidsbatista/Aspect-Based-Sentiment-Analysis` ships `rest.xml` / `lap.xml`),
but carry no licence or provenance statement — which is precisely the objection
already recorded against the Kaggle re-uploads, and the reason Salminen was taken
from OSF. Ten minutes of registration is the cheaper price.

Note the Ott landing page (myleott.com/op-spam.html) now 404s; the archive is
still served directly and the registry URL has been corrected.

**6. ~~Fake detector~~ BUILT and switched on 2026-08-03 — but see E9b.** The
placeholder phi is gone; `fake_detect.build_f1_detector()` (XGBoost on Ott,
human deception) supplies it — but `F1_ENABLED = False` since 2026-08-04,
because E9b measures that detector at AUC 0.550 on our own text. **This step is
not closed by the switch-off**, which is the conservative holding position, not
an answer. What remains is not more detector engineering: replicate the 100-unit
check with human annotators, then either leave f1 off for good or switch it back
on with its transfer number attached. Retraining a third time is the expensive
option and nothing yet says it would land differently; Ott was already the
retrain that answered E2.

**7. The 60-product annotation** -- 25-30 h, 3 annotators, start in parallel.
Sheets already generated in `data/annotation/`.

## Reddit deferred (July 2026) -- unchanged

Reddit's Data API now requires either Devvit registration (for apps that run
inside Reddit, not scraping) or a formal Data Access Request scoped for
moderation tooling, which can take weeks. There is no same-day path to a
read-only script app.

**Decision: two sources (Amazon + YouTube), not three.** f4 needs >= 2 sources,
not specifically Reddit. `src/collect/reddit_loader.py` stays in the repo, fully
unit-tested (36 offline tests, checkpointing, circuit breaker), and switches on
unchanged if access is granted.

Do not route around this with Reddit's unauthenticated `.json` endpoints.
**Tested 2026-07-27:**

```
GET https://www.reddit.com/r/headphones/search.json?q=sony+wh-1000xm5&restrict_sr=1&limit=2
User-Agent: truthified-ai/0.1 (academic research; non-commercial)
-> HTTP 403, content-type: text/html   (block page, not JSON)
```

So the compliance argument and the engineering reality agree. A browser-spoofed
User-Agent was **not** tried -- that is evasion of a deliberate access control,
and it would contradict `reddit_research_proposal.md`, which tells Reddit in
writing that data is used "only through the officially sanctioned program and
its API".

## Datasets: what is needed and what is not

**Required, missing:**

| Dataset | Blocks | Status |
|---|---|---|
| Fake Reviews (Salminen) | E1, f1 on real data | **present** — 40,432 rows, sha256 verified |
| Deceptive Opinion Spam (Ott) | E2 cross-domain | **present** — 1,600 files, CC BY-NC-SA 3.0 |
| SemEval-2014 Task 4 | ABSA, per-aspect f4 | MISSING — META-SHARE registration required |

`raw_meta_Electronics` is now **present** (300 products in `data/meta_cache.jsonl`).

**Deliberately NOT needed** -- recording these so the decision isn't re-made:

- **Amazon benchmark splits (0core/5core, last-out)** -- built for *recommendation*
  research. This project doesn't recommend anything. Wrong task, wrong splits.
- **The other 32 categories, image features, the 571M full dump** -- Electronics
  alone is 43.9M reviews. Volume is not the constraint.
- **Kaggle "fake review" re-uploads** -- most *are* the Salminen corpus, re-hosted
  without the CG/OR provenance note. That note is the single most important fact
  about the data. Take it from OSF so the caveat travels with it.
- **YelpChi** -- genuinely useful, but only worth adding *if* E2 shows bad
  degradation. Don't pre-emptively spend the day.

## Annotation: ~30 hours, not ~100

**Replaced:**

- **Sentiment (~40 h saved)** -- star ratings are weak labels. 4-5* positive,
  1-2* negative, **3* discarded**. Implemented in `src/eval/weak_labels.py`, and
  E3a above confirms the model agrees with them 94% of the time.
- **Fake/genuine (~30 h saved)** -- Salminen has 40,432 labelled rows.
- **Aspect polarity (~20 h saved)** -- SemEval has ~6,500 annotated sentences.
- **Promotional (~10 h saved)** -- bootstrap with the regex lexicon, then check
  only what it flags plus a random sample of what it doesn't.

**Irreducible:**

- **60-product trust validation (E5)** -- ~25-30 h, 3 annotators. No public
  dataset rates *"how trustworthy is this body of evidence"*, because that
  construct is this project's own contribution. Vary the selection deliberately:
  popular, obscure, suspicious, contradictory, thin-evidence.
- **~100-unit sentiment spot-check** -- ~2 h. Measures *weak-label* error, not
  model error. `data/eval/sentiment_disagreements.csv` is written for exactly this.

## Standing caveats for the report

- **f4's neutral bin was a platform constant, and f4 is now two-bin.** The
  neutral rates of the two sources correlate **-0.032** across products
  (amazon 0.159, youtube 0.478), so the bin carried a level offset and no shared
  product signal. Neutral mass now abstains rather than counting as a third
  position, and the gate counts effective *directional* units — which costs 13 of
  46 products their f4. Report the cost, not just the improvement.
- **f4 is now vulnerable in the opposite direction.** Unreadable text scored
  `neutral` and inflated *disagreement*; off-topic text ("great video!") scores
  *positive* and inflates *agreement*. Two-bin fixes the first and is blind to
  the second. This is why the collection-quality fixes are load-bearing rather
  than tidying.
- **f5's basis and zero point are both fixed; "what is normal" is not.** Pooling
  two non-overlapping source windows was inflating burstiness by +0.223 in 39/46
  products, worth +0.102 of f5 — fixed by computing per source. Separately, the
  spike term divided a maximum by a mean, saturated for 98.7% of sources, and
  capped f5 at 0.6; dividing by the expected maximum instead moves a Poisson
  stream from 0.594 to **0.976** and raises the observed spread from sd 0.144 to
  0.226. **f5 is now reportable**, with this caveat attached: real sources
  average 0.681 against a null of 0.976 and 324/378 fall below their own null's
  5th percentile, because genuine review arrival is bursty. A low f5 is evidence
  of concentrated arrival, not of a campaign.
- **Salminen's "fake" class is GPT-2 output, not human deception.** The detector
  may learn to spot machine-written text rather than lying. E2 exists to measure
  that gap. Report the degradation.
- **`SIGMA_CAL = 0.35` is a placeholder.** The CI widths printed by
  `score_corpus` (median 3.4 points) are therefore not final.
- **`DEFAULT_WEIGHTS` were fitted on synthetic data.** They demonstrate the
  mechanism and expose the f6 trap; they are not results. Refit on the real
  corpus — **but not yet.** Entropy weighting allocates weight by variance, and
  three of six factors currently vary for contaminated reasons (f3 has no
  signal, f4 carries platform noise, f5 carries a collection artefact).
  Refitting now would hand weight to the artefacts and produce an allocation
  that looks data-driven and means nothing. Fix the three factors first; this
  ordering is not optional.

  **Status 2026-07-28:** f4 is now clean enough to enter a refit and f5's basis
  is fixed, but **f5's thresholds are not calibrated and f3 still has no
  signal**, so the ordering still blocks. Refit after step 4 and step 4b, not
  before. Two of three are done; two of three is not enough, because entropy
  weighting allocates by *relative* variance — an uncalibrated f5 sitting in a
  compressed 0.13–0.53 band would be handed too little weight for a reason that
  is about its thresholds rather than about the products.

  **Status 2026-08-04 (E7 + E11):** the f3 leg is now cleared, though not the
  way this note anticipated — f3 does not gain signal, it is **permanently
  absent**, so it never enters the refit matrix and cannot be handed weight for
  a contaminated reason. f5's zero point is also fixed (E7), which was the
  compression this note worried about: observed spread is now sd 0.226, not the
  0.13–0.53 band. **The refit is no longer blocked on f3 or on f5's basis.**
  What remains is a judgement call rather than a blocker: f5's *upper*
  calibration ("what arrival rate is normal") is still open, and refitting now
  allocates weight using an f5 whose spread is trusted but whose zero is
  argued-for rather than externally validated. Refit over **f1, f2, f4, f5**
  (f3 absent, f6 fixed at `W6_FIXED` by rubric) and state that caveat, or wait
  for the f5 upper calibration — but do not keep describing this as blocked on
  f3.

  **Status 2026-08-04 (E9b): f1 should not enter the refit matrix as it
  stands.** This note's own rule is that a factor varying for a contaminated
  reason must not be handed weight by entropy weighting, and phi is near-chance
  on this corpus (AUC 0.550) — so f1's variance across products is not
  measurement, and a refit would allocate weight to it exactly as it would to a
  contaminated f4 or an uncalibrated f5. Either resolve f1 first (human
  replication, then on or off) or refit over **f2, f4, f5** and say why f1 is
  excluded. The ordering rule has not changed; f1 has just joined the list it
  applies to.
- **THE HEADLINE, and it must not be buried (E5/E6/E15).** The Trust Score does
  not track human judgement — spearman **-0.110**, 95% CI [-0.413, +0.221],
  n=50, against three annotators at alpha 0.648. **Neither does the average star
  rating (-0.208)**, and no baseline separated from any other: every interval in
  E6 overlaps every other. Report the composite's failure and the baselines'
  failure together, because reporting either alone misleads.
- **What DOES work, and it is not nothing.** The refusal gate is validated:
  products the system declines to score are rated **3.37 vs 4.68** by humans,
  difference +1.31, CI [+0.57, +2.09], excluding zero. And f2+f5+f6 together
  reach **+0.32** (CI excluding zero) — the composite fails because f3 and f4
  pull against them, which is exploratory and must be labelled as such.
- **f1 is closed on HUMAN labels now (E9b replication).** Three annotators,
  90.7% agreement, phi at **AUC 0.508** — chance. The detector's own bands are
  38% / 37% / 37% "not real use", i.e. indistinguishable. The LLM stand-in
  labels agreed 89.0% but overstated the detector (0.550 vs 0.508).
- **f3 is real, is ground truth, and UNDER-counts (E12).** It reads YouTube's
  creator-declared paid-promotion flag, not a classifier: 10 of 374 videos, and
  at product level mean 0.991 / sd 0.061 / min 0.401 over 134 products. Three of
  the four penalised products are the India demo products. Because the flag is
  self-declared, a high f3 means **"no DECLARED sponsorship", never "no
  sponsorship"** — state it in that weaker form. The description-regex
  alternative was measured and rejected: 47% affiliate boilerplate, and its
  disclosure hits are negations.
- **f2 is not repaired, and the repair was measured rather than assumed (E13).**
  E8's proposed fix — real author history from the full 43.9M-review dump —
  buys **sd 0.0314 → 0.0411, half a trust-score point**, because the ceiling is
  `verified_purchase` at 0.40 of the rubric and 94% constant, not `n_reviews`.
  Report f2's flatness; do not spend the day.
- **f1's detector does not transfer to this corpus (E9b).** Cross-validated at
  0.905 ROC-AUC on Ott, it scores **AUC 0.550, 95% CI [0.419, 0.681]** against
  100 blind labels of our own text — flagged units are 30% "not real use"
  against 23% for units the detector called clean. Every cut's interval contains
  0.5 and excludes 0.905. **f1 is switched off as of 2026-08-04**
  (`F1_ENABLED = False`), so the Trust Score runs on f2/f4/f5/f6. Because phi
  also set the credible subset and omega, `data/eval/corpus_scores.json` is stale
  in *every* factor and must be regenerated, not just have f1 removed from it.
  **The 100 labels are LLM-produced, not the specified human hand-check** —
  replicate with the three annotators before reporting the number, and switch f1
  back on only if that replication clears it.
- **Trust scores from `score_corpus` are pipeline evidence, not results.** f1
  runs on the real Ott-trained detector as of 2026-08-03, but E9b shows that phi
  is near-chance on this text; f2 is near-flat (E8) and f3 is permanently absent
  (E11). The score renormalises over what remains.
