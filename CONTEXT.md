# Truthified AI - Context for Claude Code

## Status (2026-07-28, 03:20)

**280 tests passing. Corpus is real. Second source exists. f4 computes — and the
first thing it revealed is that it is mostly measuring noise.**

Run `python -m src.data.audit` for live state; it reads the filesystem.
`NEXT_STEPS.md` has the full reasoning behind everything below.

### The two results from this session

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

### Do this next (on your machine)

**The collection-quality fixes are built (tested offline) but never run against the
live API.** `is_noise()` now rejects text the English model cannot read
(retroactively drops 633 / 19.9% of units already collected), and
`video_is_relevant()` checks the video title before a comment call is spent —
free, because `search.list` is priced per call and `part="id,snippet"` returns
the title anyway.

Run `python -m src.collect.youtube_loader --limit 5` and read the
`skipped off-topic video` lines before committing a full quota day. The title
filter operates on data that is not in the cache, so unlike the language gate
its real yield is unmeasured.

**Then decide the f4 neutral question** — two-bin, three-bin, or three-bin with a
per-source neutral-rate correction. This is a modelling decision and it is yours;
`f4_two_bin` in `diagnose_f4.py` is a diagnostic, deliberately not a change to
production f4. Whatever you choose, state it in the report with the evidence — an
examiner who finds a 70% neutral rate unexplained is much worse than one who
reads that you found and measured it.

```bash
python -m src.data.audit             # live state
python -m src.eval.score_corpus      # trust scores + f4 on real data
python -m src.eval.diagnose_f4       # how much of f4 is artefact
python -m src.collect.youtube_loader # resume collection (quota-bound)
python -m src.eval.diagnose_f3       # does f3 have anything to measure?
python -m pytest tests/ -q           # 280
```

### Corpus

| | |
|---|---|
| units | 55,181 (52,000 Amazon + 3,181 YouTube) |
| products | 300 |
| scorable (>= `N_MIN` 20) | 254 |
| f4-eligible (>= `N_SRC` 10 in 2+ sources) | 46 |
| YouTube collection | 107/300 products attempted, 193 to go |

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
| f4 Agreement | BUILT | deterministic, **input contaminated** |
| f5 Temporal | BUILT | deterministic |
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
- `data/eval/` — `sentiment_eval.json`, `corpus_scores.json`, `f4_diagnosis.json`

### Credentials

```
.env:
  DATABASE_URL     = Postgres connection string
  YOUTUBE_API_KEY  = Google Cloud Console -> YouTube Data API v3 (instant, free)
  REDDIT_*         = not needed; Reddit is deferred
```

---

**Bottom line:** Phase 2 is locked and the pipeline now runs end to end on real
data. The sentiment model is measured and good. The open problem is that f4 —
the project's headline contribution — is being fed a source that is 74%
unusable, and fixing that upstream is worth more than any new component.
