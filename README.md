# Truthified AI (TRF AI)

Cross-platform review intelligence: an Explainable Trust Score, reported
with a confidence interval and a per-factor breakdown, computed from Amazon,
Flipkart, YouTube and (live, ad hoc) Reddit opinion for a product, plus a
retrieval-grounded evidence assistant and a React dashboard.

## Update (2026-11-15): Trust Score v2, opt-in

The breakdown of the shipped score (v1) pointed to two faults: off-topic
Reddit threads counted as evidence, and Evidence Sufficiency was only an
additive 12% term, so a product with three reviews could still score 60+.
**Trust Score v2** (`TRUTHIFIED_TRUST_MODEL=v2`, default stays v1) fixes both:

- a **topicality filter** (`src/intelligence/topicality.py`) drops off-topic
  threads and videos; its constants were calibrated without any human label
  (E28, 9,367 reviews of 173 products outside both annotation sets);
- **sufficiency becomes a gate**, `S = 100 · g · Σ w'ᵢ fᵢ`
  (`src/trust/score_v2.py`), with no new fitted constant; the score stays in
  [0, 100] and its breakdown stays exact.

On the 58 rated products, agreement with the human ratings rises from
**ρ = +0.422 to +0.784** [+0.654, +0.870] (Δρ = +0.362, CI [+0.151, +0.591]).
v2 also beats the star rating (+0.673) and review count (+0.170), but not
its own gate alone (Δρ = −0.027, n.s.), and it refuses 11 of 58 products.
**This is exploratory**: v2 was designed on these 58 products after about 81
variants. The confirmatory test is H3 on the 90 held-out products,
pre-registered in [`docs/e19_amendment_2_trust_v2.md`](docs/e19_amendment_2_trust_v2.md)
before any of them was rated, which hash-locks 19 files.

Label-free manipulation tests (E30, 75 unrated products): v2 ignores an
off-topic thread (+0.3 vs +0.7 for v1) and falls when 75% of the evidence is
removed (−21.9 vs +0.6), but a patient campaign of generic verified reviews
lifts it further than v1 (+11.5 vs +6.0) — an open weakness.

Full write-up: [`docs/trust_v2_results.md`](docs/trust_v2_results.md). Paper:
`paper/truthified_ai_paper_6p_v2.tex` (6 pages).

## Status (2026-09-02)

The pipeline runs end to end on a real historical corpus — **330 scorable
products** assembled from Amazon.com (300 products, ~52,000 units),
YouTube (264 products, ~10,800 comment units) and Flipkart (13 products,
~7,200 units) — plus Reddit as a **live, cached fourth source**: the first
time any product is viewed (CLI or dashboard), a live search runs through
Agent Reach/OpenCLI (15-90s, throttled real browser session, not the
sanctioned API — see below) and is written into the same database as the
other three, so every view after that is an ordinary fast read. Since
2026-09-01, YouTube **video transcripts** are also collected as primary
evidence, separately from and weighted differently to the comments beneath
them — see `docs/methodology.md` §2.2a; 71 of 452 known review videos have
been fetched so far (rate-limit-bounded), so this is not yet reflected
in the historical corpus's own numbers. All six factors, the FastAPI
backend, the React dashboard, and a retrieval-augmented evidence assistant.
**1293 tests pass.**

**⚠ RETRACTED, 2026-08-29, then genuinely REPEATED, 2026-09-02.** The
original human-validation numbers below (α = 0.648, the refusal-gate
finding, ρ = −0.110) were invalid — the "three independent annotators"
behind them were not genuinely independent humans rating blind. Those
source files were archived (`data/annotation/_archived_not_human_made/`).
A second, independently-verified 60-product/3-annotator study was checked
mechanically for that exact failure (zero identical justifications, versus
60/60 in a first, rejected resubmission) before any number was computed,
and found a **real, positive result**: Spearman ρ = +0.422, 95% CI
[+0.178, +0.619], n = 58, excluding zero (current weights, after the
2026-09-09 refit and 2026-09-13 f1 fix) — driven mainly by Evidence
Sufficiency (+0.713) and Temporal Consistency (+0.476); Authenticity
correlates negatively (−0.421). Against baselines: the raw star rating
(+0.169) is not demonstrably worse, and the plain review count (+0.615)
did at least as well. A weight refit scores higher out-of-fold (+0.762)
but is barely above Evidence Sufficiency alone (+0.049, CI includes zero),
so it is not adopted. The per-product error analysis (§6.5) has not yet
been re-run. Current figures live in `data/eval/e5_annotation.json`,
`e6_baselines.json` and `e17_paired_bootstrap.json` (and the paper);
`docs/methodology.md` §5–§6 still shows the older 2026-09-02 run. The original, retracted run is kept below,
struck through in spirit rather than deleted, as an honest record of what
this project claimed and then had to walk back:

~~against three blind human annotators (60 products, Krippendorff's
α = 0.648), the Trust Score does not track human trustworthiness judgement
(Spearman ρ = −0.110, 95% CI [−0.413, +0.221], n=50) — and neither does the
raw star rating (ρ = −0.208). No baseline in the comparison separates from
any other. What *is* validated: the system's refusal to score thin evidence
agrees strongly with human judgement (refused products rated 3.37/7 vs
4.68/7 by humans, CI [+0.57, +2.09], excluding zero).~~ Full experiment
log, including the honest diagnosis of *why the original numbers were
wrong*, is in [`NEXT_STEPS.md`](NEXT_STEPS.md); the examiner-facing summary
is [`PROJECT_DIARY.md`](PROJECT_DIARY.md) (not yet updated past the
original retraction — see there for its own current status).

| Component | Status |
|---|---|
| f1 Authenticity | Live — the original supervised classifier was closed (three detectors measured, none beat chance, human-verified AUC 0.508); replaced by a label-free heuristic (`heuristic_fabrication.py`) that flags duplicate text, rating/sentiment mismatches, templated language and arrival bursts instead of learning from labels that didn't transfer |
| f2 Reviewer Credibility | Live, structurally near-flat (~2 score points corpus-wide) |
| f3 Sponsorship Independence | Live — rebuilt on YouTube's creator-declared paid-promotion flag (ground truth, not a classifier); under-counts by construction |
| f4 Cross-Platform Agreement | Live — the project's distinctive contribution, 84 f4-eligible products |
| f5 Temporal Consistency | Live — per-source basis, corrected zero point |
| f6 Evidence Sufficiency | Live |
| Sentiment | Measured: 0.9402 accuracy, 0.0117 ECE (n=17,466) |
| ABSA | Aspect-conditioned DeBERTa-v3 (`yangheng/deberta-v3-base-absa-v1.1`, `src/intelligence/absa_deberta.py`), the default. Official SemEval-2014 laptop test set (638 aspects): **0.818 accuracy**, 0.768 macro-F1, **0.680 on mixed-polarity sentences** vs. 0.510 for the old clause-level baseline (paired sign test p=0.016; overall gain p=0.078, not significant). Neutral is the weak class (F1 0.600). Weights live in `data/models/deberta_absa/` (not in git); if missing, it falls back to the clause baseline. See E22, `src/eval/e22_absa_deberta.py` |
| Identity resolution | Built (`src/resolve/`) — drives name lookup in the demo and API |
| Evidence assistant (RAG) | Built — ChromaDB + hard metadata pre-filter + abstention, `src/rag/` |
| Dashboard | Built — FastAPI (`src/api/`) + React/Vite (`frontend/`) |
| CLI demo | Built — database-backed (`--product` / `--name` / `--all`) and live ad hoc query (`--live`, Reddit + YouTube only, no DB write) |
| Reddit (per-product) | Live, cached — `src/collect/reddit_live.py`, wired into every product view on both the CLI and the dashboard, first-view-pays-the-cost |

## Setup

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS/Linux

# 2. Install dependencies
pip install -r requirements.txt
```

### Database

This project uses PostgreSQL. Set the connection string via an environment
variable (or edit the default in `src/db/models.py`):

```bash
set DATABASE_URL=postgresql+psycopg2://truthified_app:<password>@localhost:5432/truthified
```

Create the database and app role once, using `psql` (as the `postgres`
superuser):

```sql
CREATE ROLE truthified_app WITH LOGIN PASSWORD '<password>';
CREATE DATABASE truthified OWNER truthified_app;
```

Tables are created automatically the first time you run `src/db/load.py`.

### `.env`

```
DATABASE_URL     = Postgres connection string, as above
YOUTUBE_API_KEY  = Google Cloud Console -> YouTube Data API v3 (instant, free)
APIFY_TOKEN      = only needed to rebuild the standalone reddit_apify.py corpus
GEMINI_API_KEY   = AI summary, evidence chat and the spec fallback. Optional and
                   one of a fallback chain: GROQ_API_KEY, ANTHROPIC_API_KEY or
                   OPENAI_API_KEY also work (src/intelligence/gemini.py). With none
                   set the score still works; the AI text features say so.
REDDIT_*         = not needed for the live path (see below); the sanctioned
                   Reddit API's read-only script access has no same-day
                   approval path (see reddit_research_proposal.md)
```

Reddit goes through [OpenCLI](https://github.com/jackwener/opencli) instead,
driven through your own logged-in browser session rather than a key — for
`demo.py --live`, and for every ordinary product view (CLI or dashboard),
the first time that product is viewed. Install OpenCLI, connect its browser
extension, and log into reddit.com, then verify with `opencli doctor`; if
it's not connected, product views just proceed without Reddit rather than
failing. This is a documented departure from `reddit_research_proposal.md`'s
stated API-only commitment — see `src/collect/reddit_opencli.py`'s docstring
for the reasoning and `data/reddit_opencli_PROVENANCE.md` for the record.

## Running it

The corpus (330 products, 66,689 units across Amazon, Flipkart and YouTube)
is already collected and loaded; the commands below are for extending it or
starting from scratch.

```bash
# Collection (each resumable; re-running only fetches what's missing)
python -m src.db.load                    # Amazon (~2-5 min first run)
python -m src.collect.flipkart_loader
python -m src.collect.youtube_loader     # quota-bound, ~100 products/day

# Analysis, over whatever has none yet
python -m src.intelligence.run_sentiment_batch

# CLI demo
python demo.py                                  # most-reviewed product
python demo.py --name "boat airdopes 141"        # resolve by typed name
python demo.py --product IN-BOAT-AIRDOPES141     # by explicit product id
python demo.py --all                             # every product, including refusals
python demo.py --live "noise buds vs202"         # live query, no DB/corpus needed (30-90s)
```

### Dashboard

```bash
python -m uvicorn src.api.main:app --port 8000   # terminal 1
npm run dev                                      # terminal 2, from project root
```

What the dashboard shows for a product, all from real collected evidence:
score with confidence interval and factor breakdown; sentiment by feature;
where sources disagree; an arrival timeline and burst statistics (each source
on its own row, never pooled); who paid for YouTube reviews (YouTube's flag vs
what creators said); how fresh the collection is; phone specs from GSMArena;
and a chat grounded in the collected reviews.

See [`RUN_DASHBOARD.md`](RUN_DASHBOARD.md) for the fallback path if the
frontend fails mid-demo (the API alone is a complete demonstration) and for
which products best show off which factors.

### Tests

```bash
python -m pytest -q          # 1293 tests
```

## What's out of scope, and why

- **Reddit is not bulk-collected through the sanctioned Data API.** That API
  has no same-day read-only script path; `src/collect/reddit_loader.py` is
  implemented and tested (36 offline tests) and ready to switch on if that
  changes. Every product still gets Reddit, though: `src/collect/reddit_live.py`
  runs a live search through Agent Reach/OpenCLI the first time a product is
  viewed (CLI or dashboard) and caches the result in Postgres from then on —
  a documented, deliberate departure from the API-only path, not a
  workaround for the same block.
- **No generative LLM in the evidence assistant** — no LLM API key. The
  assistant (`src/rag/`) is retrieval-grounded: it quotes and cites the
  credible passages it finds and abstains when there aren't enough, rather
  than generating prose.
- **No recommendation engine** — on the SRS's own "never cut" list, not
  built.
- **No scheduled/background refresh** — a "Could"-priority requirement,
  descoped.
- **`DEFAULT_WEIGHTS` are now fitted on the real evaluation set**, over the
  72 products for which all six factors are computable. They supersede the
  v1.0 placeholders, which were fitted on a synthetic corpus to demonstrate
  the mechanism and expose an entropy-weighting failure mode (unconstrained
  fitting allocates 44% of the score to evidence volume alone) rather than as
  a claimed result. The refit drops Reviewer Credibility to the weight floor,
  its spread across products being 0.021, and lifts Temporal Consistency to
  the ceiling on 0.217.
- **`SIGMA_CAL` (0.68) is still a fitted, not validated, basis** — measured on
  out-of-fold Ott residuals and applied to electronics reviews, the same
  untested transfer f1 itself carries. A pre-registered attempt to
  refit them on real data (E15, `docs/methodology.md` §6.3) was re-run on
  2026-09-02 against an independently-verified annotation set and
  **passed**: a grid-searched allocation beats the shipped weights under
  leave-one-out cross-validation. That result stands, but the shipped
  `DEFAULT_WEIGHTS` have not been updated to it — this is reported as an
  open finding, not yet an engineering decision. See
  `NEXT_STEPS.md`'s "Standing caveats" section for the fuller history.

Full reasoning behind every one of these, plus the complete experiment log
(E1 through the E5/E6/E15 validation), is in
[`NEXT_STEPS.md`](NEXT_STEPS.md). Project framing documents:
[`PROBLEM_STATEMENT.md`](PROBLEM_STATEMENT.md),
[`OBJECTIVES.md`](OBJECTIVES.md), [`ABSTRACT.md`](ABSTRACT.md).
