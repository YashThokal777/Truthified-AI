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
| f4-eligible products | **46 of 300** (>= `N_SRC` = 10 units in 2+ sources) |
| Factors built | f2, f4, f5, f6 (+ f1 on a placeholder) |
| Factors not built | f1 detector, f3 sponsorship (and f3 has ~nothing to measure — see step 4) |
| Models with **measured** accuracy | **sentiment (E3a, passed)** |
| Tests | 280 passing |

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

   **Still to verify:** the relevance check has never run against the live API.
   The 34.5% `no_product_mention` figure was measured on cached text, but the
   title filter operates on data that is not in the cache, so its real yield is
   unmeasured. Run with `--limit 5` first and read the
   `skipped off-topic video` lines before spending a full quota day.

   This is a stopgap in the right place, not a replacement for `src/resolve/`.

**2. Decide the f4 neutral question.** Two-bin, three-bin, or three-bin with a
per-source neutral-rate correction. Whichever you pick, state it in the report
with the evidence above -- an examiner who finds a 70% neutral rate unexplained
is far worse than one who reads that you found and measured it.

**3. Resume YouTube collection** once 2 is settled and 1 is spot-checked.
`python -m src.collect.youtube_loader --limit 5` first, then the full run.
193 products left, quota-bound, ~2-3 days.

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

**5. SemEval-2014 -- needs you, briefly.** Salminen and Ott are now DOWNLOADED
and verified (Salminen sha256 matches OSF's published hash; Ott is 1,600 files
in the expected 2x2). SemEval's train/test splits sit on META-SHARE behind
account registration and a licence agreement, so it cannot be fetched
unattended -- accepting a licence needs a person. ~10 min of your time.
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

- **f4 currently measures platform noise as much as disagreement.** Quantified
  above. This is the most important open issue in the project.
- **Salminen's "fake" class is GPT-2 output, not human deception.** The detector
  may learn to spot machine-written text rather than lying. E2 exists to measure
  that gap. Report the degradation.
- **`SIGMA_CAL = 0.35` is a placeholder.** The CI widths printed by
  `score_corpus` (median 3.4 points) are therefore not final.
- **`DEFAULT_WEIGHTS` were fitted on synthetic data.** They demonstrate the
  mechanism and expose the f6 trap; they are not results. Refit on the real
  corpus.
- **Trust scores from `score_corpus` are pipeline evidence, not results.** f1 is
  a placeholder and f2/f3 are not built, so the score renormalises over three
  real factors.
