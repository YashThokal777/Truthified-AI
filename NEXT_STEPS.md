# Next Steps

Generated from `python -m src.data.audit`. Re-run it any time; it reads the
filesystem, not this file. (It reads *every* source cache as of 2026-07-28 --
it previously read only the Amazon one and was reporting "single source" with
3,181 YouTube units on disk.)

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

**4. Decide what to do about f3 -- but do NOT build the Gemini pipeline first.**
`python -m src.eval.diagnose_f3` measured the prevalence f3 exists to detect:

```
explicit disclosure   14 / 52,000 Amazon = 0.027%,   0 / 3,181 YouTube
    <= 2016  0.0761%      > 2016  0.0055%      13.8x lower
    70% of the corpus is post-ban
```

Amazon banned incentivized reviews in October 2016, so f3's target population
was removed by policy before this corpus existed. Building the specified
detector (Gemini ordinal + isotonic regression on 300 hand-labels) would spend
4-5 h, an API bill, and annotation budget to measure a quantity that does not
vary. Worse, a disclosure-language detector measures *honesty*, not
sponsorship: a corpus of skilled undisclosed shills would score as maximally
independent.

Entropy weighting already neutralises a non-varying factor, so the cheap option
-- accept f3 ~ 1.0, state it in the report -- is defensible. The expensive
option is collecting video descriptions, which changes what the corpus is.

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

**6. Fake detector** -- 8-12 h. Replaces the placeholder phi.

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
- **Trust scores from `score_corpus` are pipeline evidence, not results.** f1 is
  a placeholder and f2/f3 are not built, so the score renormalises over three
  real factors.
