# Truthified AI - Context for Claude Code

## Status (2026-07-28, 12:20)

**315 tests passing. Corpus is real. Second source exists. Both factor problems
found this morning are now FIXED: f4's neutral basis and f5's pooled basis. f4
is reportable with caveats; f5 still needs threshold calibration.**

Run `python -m src.data.audit` for live state; it reads the filesystem.
`NEXT_STEPS.md` has the full reasoning behind everything below.

### Resolved since 09:15 — read this before the sections below

Sections 2 and 3 below describe the problems **as they were found**. They are
kept because they are the evidence for the two decisions, but the "do not report"
verdicts in them are superseded.

**f4 is now two-bin: neutral mass abstains rather than counting as a third
position.** The deciding evidence was not that it improves the numbers:

```
neutral rate    amazon  mean 0.159      youtube  mean 0.478
corr(amazon neutral rate, youtube neutral rate)  =  -0.032
```

If "provokes no strong opinion" were a *product* property both platforms would
see it on the same products. They see it on unrelated ones. And the construct
argument outranks the correlation: f4 asks whether sources **corroborate** one
another, and **abstention is not contradiction**. Implemented as marginalisation
(aggregate, then normalise once) rather than "drop the neutral units", so a
95%-neutral unit contributes 5% of a vote instead of a full one. The `N_SRC` gate
now counts *effective directional units*, which costs **13 of 46 products** their
f4 — honest, because they never had ten units' worth of directional opinion.

```
f4  three-bin   median 0.354  mean 0.400  sd 0.150   46 products
f4  two-bin     median 0.624  mean 0.652  sd 0.192   33 products
```

**Caveat that must travel with it:** two-bin closes the route by which unreadable
text inflated *disagreement*, but "great video!" scores **positive** — so
off-topic text now inflates false **agreement** instead. Subtler and more
dangerous. Collection quality matters *more* under this basis, not less.

**f5's basis is fixed: per source, then combined by evidence mass.**

```
f5  pooled (old)                    mean 0.252   median 0.264
f5  per-source, evidence-weighted   mean 0.354   median 0.363   max 0.532
```

Combined by `sum(omega)`, deliberately not by max (adding a source could then
only *lower* f5 — a product scoring worse for being better covered) and not by
plain mean (a 10-comment stream would outvote 3,000 reviews at equal weight).
**f5 is still not reportable** — the thresholds were set on synthetic smooth
arrival and nothing scores above 0.532. That calibration is the last blocker.

### The three results from this session

**1. E3a passed — and the earlier failure was a measurement bug.**

```
accuracy 0.9402 (target 0.92)   macro-F1 0.9402   ECE 0.0117 (limit 0.10)
```

The previous ECE of 0.1110 came from reading confidence off the *three*-class
softmax while grading a *two*-class decision (3-star discarded, so `neutral` is
never a valid answer). Neutral mass takes no part in the positive-vs-negative
decision; counting it made every reliability bin look under-confident. The tell
was that the error was in the same direction in *every* bin — real
miscalibration is over-confident somewhere and under-confident elsewhere.

**Do not replace or fine-tune the sentiment model.** That branch is closed.

**2. f4 computes on 46 products — and mostly measures platform noise.**

```
f4   min 0.158   median 0.353   mean 0.400   max 0.850
```

Every high-disagreement product shows the same shape: Amazon ~0.78 positive,
YouTube ~0.70 **neutral**. A constant offset across unrelated products is not an
opinion about any of them. Amazon's own neutral rate is 8.2%.

`python -m src.eval.diagnose_f4` sizes it: **only 26% of collected YouTube units
are usable.** 34.5% don't mention the product (wrong video, or off-topic),
18.8% are non-English (romanised Hinglish — the English model returns a
confident-looking `neutral` rather than erroring), 10.2% are about the creator
rather than the product, 9.4% are questions.

```
f4 as computed          median 0.357
f4 after filtering      median 0.500   (20 of 46 products lose f4 entirely)
f4 with neutral dropped median 0.569   (+0.191)
```

**Do not report the current f4 numbers.** The arithmetic is correct — 
`docs/verify_trust_math.py` still passes 82 checks — the input is contaminated.

**3. f5 has the same shape of problem, from a different cause.**

`python -m src.eval.diagnose_f5` (new, +14 tests). f5 pools every source's
timestamps into one arrival stream. The two sources do not occupy the same time
window — Amazon accumulates from launch over years, YouTube comments cluster
around whenever a review video was uploaded — so pooling creates a gap that
burstiness reads as a campaign.

```
burstiness   amazon only   0.319      youtube only  0.396
             POOLED        0.581

superadditivity (pooled − mean of its own sources)  +0.223 in 39/46 products
```

**Burstiness cannot legitimately appear from combining two streams that each
lack it.** Pooled exceeds the mean of the very sources being pooled, in 85% of
products. That is a collection artefact, not a property of any product.

Two separate problems, and the second is the one that limits the fix:

1. **Pooling is superadditive.** The fix mirrors what f4 already does correctly —
   f4 never pools sources, it *compares* them. Compute f5 per source, then
   combine.
2. **That is not sufficient.** Per-source f5 is still 0.302 on average. No
   product scores above 0.51 on either basis. Real review arrival is genuinely
   bursty — launches, sales, holidays, review-solicitation emails — and
   thresholds set on synthetic smooth arrival flag all of it.

So f5 needs a basis fix *and* a recalibration against the observed arrival
distribution. Until both, f5 is not reportable either.

**Standing pattern worth noticing:** f3 had nothing to measure, f4 was fed
unusable text, f5 pools incompatible time windows. Three of six factors, three
different upstream data problems, all invisible until the pipeline ran on real
data. The factor *arithmetic* has been correct throughout. This is worth a
paragraph in the report — it is the honest version of "we built it and then found
out what it does".

### Do this next (on your machine)

**The collection-quality fixes are built (tested offline) but never run against the
live API.** `is_noise()` now rejects text the English model cannot read
(retroactively drops 633 / 19.9% of units already collected), and
`video_is_relevant()` checks the video title before a comment call is spent —
free, because `search.list` is priced per call and `part="id,snippet"` returns
the title anyway.

**DONE — and the spot-check earned its keep.** The `--limit 5` run produced one
`skipped off-topic video` line and the skip was **wrong**: `"Amazing Omni-Mount
TV Wall Mount…"` rejected for `OmniMount OCSBA Universal Sound Bar Mount`. Two
independent bugs, both now fixed and pinned:

- `_model_number` returned **`'32-Inch'`** — it takes the first letters+digits
  token, and the real code `OCSBA` is pure alpha. A wrong model number is worse
  than none, because it is the *strongest* signal in the check and never matches,
  while `None` falls through to the brand and word tests. Spec tokens excluded.
- `'omnimount'` is not a substring of `'omni-mount'`. Brand and model now match
  on a squashed form with non-alphanumerics stripped.

The word rule was deliberately **not** switched to token matching — that would
silently stop `webcam` matching `webcams`, which is how roundup videos match. It
keeps its substring test and only gains the squashed form, so the change is
monotone more permissive: nothing that passed before can now fail.

**Day 1 of collection then ran: 97 products, +1,505 units, 25 off-topic skips
(~13% of videos).** All 25 skips were read. The great majority are correct
(`'Love your yy 10FT'` → *"Are These Albums 10/10 #shorts"*). Exactly **one**
genuine false reject, and its cause is a single data gap: `Road ID for Apple
Watch` is the only product of 300 with **`brand: None`**, so the brand check was
unavailable. Not systemic, not worth engineering around. Details and the three
"looked wrong but are correct" cases are in `NEXT_STEPS.md` step 3.

**Next: re-run the collector after midnight Pacific (12:30 IST) for the last 93
products, then rescore — the corpus has grown 47% and the f4/f5 figures below
predate it.**

**`--limit` was broken and is now fixed — it is why this had never run.** The
flag sliced the *product* list **before** the resume filter, so on every run
after the first it sliced already-attempted products, printed `Cache hit`, and
spent no quota at all. With 107 attempted and the E5 ordering putting the same
ones in front, `--limit 5` was a guaranteed no-op.

**There is a second daily quota, and it is the binding one.** Found when the
spot-check finally made a live call:

```
HTTP 429  reason: rateLimitExceeded
"Quota exceeded for quota metric 'Search Queries' and limit 'Search Queries per day'"
```

`videos.list` (1 unit) still succeeded at that moment, which proves the two
ceilings are independent. One `search.list` per product means **searches/day IS
products/day** (~100), and that — not the 10,000-unit budget — is what bounds a
run. They coincide at ~100 products/day, which is why it went unnoticed. Note
the reason code says `rateLimitExceeded`, which elsewhere means a *transient*
limit; `_raise_if_quota` used to treat every one of those as a spent day and
would have thrown away ~10,000 unspent units. It now classifies on the message.

**The f4 neutral question is decided** — two-bin, neutral abstains. See the
resolved section at the top and `NEXT_STEPS.md` for the full argument.

```bash
python -m src.data.audit             # live state
python -m src.eval.score_corpus      # trust scores + f4 on real data
python -m src.eval.diagnose_f3       # does f3 have anything to measure?
python -m src.eval.diagnose_f4       # how much of f4 is artefact
python -m src.eval.diagnose_f5       # is pooling manufacturing burstiness?
python -m src.collect.youtube_loader # resume collection (quota-bound)
python -m pytest tests/ -q           # 315
```

### Corpus

| | |
|---|---|
| units | 55,181 (52,000 Amazon + 3,181 YouTube) |
| products | 300 |
| scorable (>= `N_MIN` 20) | 254 |
| f4-eligible (>= `N_SRC` 10 **directional** units in 2+ sources) | 33 as last scored (was 46 on the three-bin gate) — **rescore, the corpus grew** |
| YouTube collection | **207/300 attempted, 93 to go** — one more quota day |
| YouTube units | **4,689** (was 3,181); 134 products covered; 80 clear `N_SRC` |

YouTube coverage hit rate is ~71% (76 of 107 attempted products got any
comments). The misses are the expected shape — obscure accessories like
`DATA COMM Electronics 45-6001-WH-S` have no YouTube discussion at all. That is
a real finding about source coverage, not a collector bug.

### Components

| component | status | accuracy |
|---|---|---|
| f1 Authenticity | NOT BUILT (placeholder phi) | — |
| f2 Credibility | **BUILT** (near-flat, see below) | deterministic |
| f3 Sponsorship | NOT BUILT — **and ~nothing to measure, see below** | — |
| f4 Agreement | BUILT | deterministic, **two-bin basis; reportable with caveats** |
| f5 Temporal | BUILT | deterministic, basis fixed, **thresholds uncalibrated** |
| f6 Sufficiency | BUILT | deterministic |
| Sentiment | BUILT | **acc 0.9402, ECE 0.0117** |
| ABSA | NOT BUILT | — |
| Resolution | NOT BUILT (`src/resolve/` is empty) | — |

Resolution has moved up in priority: it is now the root cause of the largest
single f4 contaminant, not just a nice-to-have for identity matching.

**f2 is built but structurally near-flat, and this is a calibration question for
you.** `src/intelligence/credibility.py` supplies the `c(u)` that
`f2_reviewer_credibility` was missing. Adding it moved trust scores from
min 41.0 / median 55.1 / max 69.4 to **42.9 / 53.1 / 62.9**, and CI width from
3.4 to 2.5 points.

But Amazon supplies at most 4 signals per unit against `K_SHRINK = 5`, so the
prior holds >= 5/9 of the weight for *every* unit and c is bounded to
**[0.278, 0.722] by construction**. Observed range is 0.297-0.618 — f2 is
already at its structural limit, not held back by missing data. YouTube sits
exactly at the prior (0.500) because `like_count` is only persisted for units
collected after 2026-07-28.

Whether `K_SHRINK = 5` is right when a source can only ever offer 4 signals is
worth deciding deliberately. The shrinkage is what makes f2 defensible — an
unknown author must not look credible — so this is not a bug to fix by lowering
K_SHRINK until the numbers look better. It is a question about what f2 is for.

**f3 has almost nothing to measure — do not build the Gemini pipeline yet.**
`python -m src.eval.diagnose_f3` asks the cheap question before the 4–5 h of
engineering, the API bill, and the 300 hand-labels:

```
explicit disclosure   14 / 52,000 Amazon units = 0.027%
                       0 /  3,181 YouTube units
    <= 2016   0.0761%
    >  2016   0.0055%     13.8x lower;  70% of the corpus is post-ban
```

Amazon banned incentivized reviews in **October 2016**. f3's target population
was removed from the platform by policy years before this corpus was collected.
That is not a detector failure — there is genuinely almost nothing there.

Three consequences worth putting in the report:

1. Undisclosed sponsorship still exists; what vanished is people *admitting* it.
   A detector built on disclosure language would measure **honesty, not
   sponsorship**, and would score a corpus of skilled undisclosed shills as
   maximally independent — the wrong direction of error for a trust system.
2. Sponsorship lives in **creator** content, not retail reviews or the audience
   comments underneath. The YouTube collector deliberately takes comments and
   not video descriptions (the video is the creator's often-paid opinion; the
   comments are the audience's). That reasoning is sound, and its consequence is
   that f3's target population is excluded from this corpus *by design*.
3. **Entropy weighting already handles this correctly**: near-zero variance
   earns near-zero weight, so f3 stops mattering rather than silently inflating
   every score. That is a point in the design's favour, and worth saying so.

So: accept f3 ≈ 1.0 and let the weighting neutralise it (cheap, honest, needs a
paragraph), or collect video descriptions so f3 has something to bite on (real
work, changes what the corpus is). Your call.

### Reddit deferred (July 2026)

Reddit's Data API no longer has a same-day path for a read-only script app —
it requires Devvit registration (apps that run *inside* Reddit) or a formal Data
Access Request scoped for moderation tooling, which can take weeks.

**Decision: two sources (Amazon + YouTube), not three.** f4 needs >= 2 sources,
not specifically Reddit. `src/collect/reddit_loader.py` stays in the repo, fully
tested (36 offline tests), ready to switch on. Report it as
implemented-but-deferred, not dropped.

Do not route around this with the unauthenticated `.json` endpoints. Confirmed
2026-07-27: they return HTTP 403 with an HTML block page. A browser-spoofed
User-Agent was not attempted — that is evasion, and it would contradict what
`reddit_research_proposal.md` states to Reddit in writing.

### What was added this session

- `src/eval/score_corpus.py` — scores the real corpus end to end; sentiment
  cached by text hash in `data/sentiment_cache.jsonl` so an interrupted run
  resumes instead of re-spending an hour of inference (it was interrupted twice
  and cost ~6 min to finish rather than ~40)
- `src/eval/diagnose_f4.py` + 26 tests — sizes how much of f4 is artefact
- `src/eval/diagnose_f5.py` + 14 tests — superadditivity test for f5's pooled
  timestamp basis. Reports inflation against *both* the worst single source
  (conservative) and the mean of its own sources (the real superadditivity
  test); the conservative basis alone reads "no problem" and is misleading when
  one source is independently bursty
- `src/data/audit.py` fixed — it read only `raw_cache.jsonl`, so it was still
  reporting "single source, f4 uncomputable" with 3,181 YouTube units on disk,
  and still listing "build the Reddit collector" as the next step. It now reads
  every source cache, computes f4-eligibility properly, and reads the E3a result
  off disk instead of hardcoding "UNMEASURED". +15 tests.
- `tests/test_eval_sentiment_calibration.py` — pins the ECE confidence basis
- `src/preprocess/language.py` — "can the English sentiment model read this?",
  dependency-free. Shared by the collector and the diagnostic on purpose: two
  copies of a calibrated threshold drift apart.
- `src/collect/youtube_loader.py` — comment language gate + `video_is_relevant()`
  before comment quota is spent. Not yet exercised against the live API.

### Changed after 09:15 (the fixes, not the diagnostics)

- `src/trust/factors.py` — **f4** now computed on `source_direction_distributions`
  (two-bin, neutral abstains, gate on effective directional units);
  `source_sentiment_distributions` kept unchanged as the three-bin *reporting*
  view. **f5** now per-source via `_f5_penalty`, combined by evidence mass.
  Unit-filtering shared through `_scored_units` so the two f4 bases cannot drift.
- `src/trust/constants.py` — `F5_SRC_MIN = 10`, the per-source gate for f5.
- `src/eval/score_corpus.py` — `describe_disagreement` now reports **both** bases
  and measures `js_distance` on the one f4 actually uses. Previously it printed a
  three-bin divergence beside a two-bin f4, so `exp(-d/D0)` would not reconcile
  with the printed number and a careful reader would rightly distrust both.
- `src/collect/youtube_loader.py` — `--limit` applied after the resume filter
  (was a guaranteed no-op on any resumed run); `RateLimited` split from
  `QuotaExceeded`; `DAILY_SEARCH_QUERIES` and the second ceiling documented;
  `estimate_quota()` reports which limit binds.
- `src/data/registry.py` — SemEval licence confirmed **CC BY-NC-SA 3.0**, the
  registration gate verified as real, and the **use plain `http://`** caveat
  recorded (the HTTPS endpoints fail TLS and make the live host look dead).
- `tests/` — +21 (`TestF4NeutralIsAbstention`, `TestF5PerSourceBasis`,
  `TestQuotaClassification`, and the `--limit` regression). 294 → 315.

### Constants & derivations

Everything in `src/trust/constants.py`, each with a `# HOW:` comment explaining
where it came from. Nothing hardcoded elsewhere.

Two placeholder debts, both small effort and high report risk:
- **`SIGMA_CAL = 0.35`** is a placeholder, so the CI widths `score_corpus` prints
  (median 3.4 points) are guesswork. Refit from a calibration split.
- **`DEFAULT_WEIGHTS`** were entropy-fitted on *synthetic* data. They demonstrate
  the mechanism and expose the f6 trap; they are not results.

### Three formulation fixes (already in code)

1. **f4 mapping** — `1 - JSD` is too flat (0.925 for obvious disagreement). Use
   `exp(-d/0.35)` where d is JS *distance*.
2. **Weight scheme** — entropy-weight f1-f5 only, fix f6=0.12. Otherwise f6 takes
   44% of the score and turns it into a review counter.
3. **Bootstrap CI** — phi computed once (not redrawn), stratified resampling,
   shared logit offset. Widens the interval from 1.32 to 4.7 points and makes it
   honest.

### Files to know

- `NEXT_STEPS.md` — full reasoning and the revised order of work
- `src/data/audit.py` — run any time for actual state
- `docs/verify_trust_math.py` — reproduces every number (82 checks)
- `docs/trust_score_spec.md` — the coding reference
- `src/data/registry.py` — dataset manifest (what is needed, what is not)
- `data/eval/` — `sentiment_eval.json`, `corpus_scores.json`,
  `f3_diagnosis.json`, `f4_diagnosis.json`, `f5_diagnosis.json`

### Credentials

```
.env:
  DATABASE_URL     = Postgres connection string
  YOUTUBE_API_KEY  = Google Cloud Console -> YouTube Data API v3 (instant, free)
  REDDIT_*         = not needed; Reddit is deferred
```

---

**Bottom line:** Phase 2 is locked and the pipeline runs end to end on real data.
The sentiment model is measured and good. Of the three factors that were not
reportable this morning, **one is now reportable (f4) and one has had its basis
fixed but not its calibration (f5)**; f3 still has nothing to measure. Every one
of the three was an upstream *data* problem rather than an arithmetic error —
`docs/verify_trust_math.py` has passed all 82 checks throughout.

Remaining before `DEFAULT_WEIGHTS` can be refitted: **f5's thresholds** and a
decision on **f3**. Two of three resolved is not enough — entropy weighting
allocates by *relative* variance, so an uncalibrated f5 sitting in a compressed
0.13–0.53 band would be handed too little weight for a reason that is about its
thresholds rather than about the products. The ordering is still not optional.
