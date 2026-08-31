# Truthified AI

Cross-platform review intelligence: an Explainable Trust Score, reported
with a confidence interval and a per-factor breakdown, computed from Amazon,
Flipkart, YouTube and (live, ad hoc) Reddit opinion for a product, plus a
retrieval-grounded evidence assistant and a React dashboard.

## Status (2026-08-14)

The pipeline runs end to end on a real corpus — **66,689 opinion units
across 330 products** (Amazon 52,000 · Flipkart 7,209 · YouTube 7,480) — plus
Reddit as a **live, cached fourth source**: the first time any product is
viewed (CLI or dashboard), a live search runs through Agent Reach/OpenCLI
(15-90s, throttled real browser session, not the sanctioned API — see
below) and is written into the same database as the other three, so every
view after that is an ordinary fast read. All six factors, the FastAPI
backend, the React dashboard, and a retrieval-augmented evidence assistant.
**848 tests pass.**

**⚠ RETRACTED, 2026-08-29: the human-validation numbers below (α = 0.648,
the refusal-gate finding, ρ = −0.110) are invalid.** The "three independent
annotators" behind them were not genuinely independent humans rating blind.
The source files have been archived
(`data/annotation/_archived_not_human_made/`) and are being redone with
real annotators; nothing below this notice should be cited until it is
lifted. Kept here, struck through in spirit rather than deleted, as an
honest record of what this project claimed and then had to walk back:

~~against three blind human annotators (60 products, Krippendorff's
α = 0.648), the Trust Score does not track human trustworthiness judgement
(Spearman ρ = −0.110, 95% CI [−0.413, +0.221], n=50) — and neither does the
raw star rating (ρ = −0.208). No baseline in the comparison separates from
any other. What *is* validated: the system's refusal to score thin evidence
agrees strongly with human judgement (refused products rated 3.37/7 vs
4.68/7 by humans, CI [+0.57, +2.09], excluding zero).~~ Full experiment
log, including the honest diagnosis of *why the original numbers were
wrong*, is in [`NEXT_STEPS.md`](NEXT_STEPS.md); the examiner-facing summary
is [`PROJECT_DIARY.md`](PROJECT_DIARY.md).

| Component | Status |
|---|---|
| f1 Authenticity | Live — the original supervised classifier was closed (three detectors measured, none beat chance, human-verified AUC 0.508); replaced by a label-free heuristic (`heuristic_fabrication.py`) that flags duplicate text, rating/sentiment mismatches, templated language and arrival bursts instead of learning from labels that didn't transfer |
| f2 Reviewer Credibility | Live, structurally near-flat (~2 score points corpus-wide) |
| f3 Sponsorship Independence | Live — rebuilt on YouTube's creator-declared paid-promotion flag (ground truth, not a classifier); under-counts by construction |
| f4 Cross-Platform Agreement | Live — the project's distinctive contribution, 84 f4-eligible products |
| f5 Temporal Consistency | Live — per-source basis, corrected zero point |
| f6 Evidence Sufficiency | Live |
| Sentiment | Measured: 0.9402 accuracy, 0.0117 ECE (n=17,466) |
| ABSA | Built and wired; clause-level baseline (0.506 on mixed-polarity sentences, in production). A fine-tuned alternative (`src/intelligence/absa_model.py`) was trained and measured on the same held-out split — 0.603 point estimate, but a paired sign test over the 11 disagreements does not clear p<0.05 (p=0.227) at this n. Left as an opt-in (`ABSA_MODEL`), not the default: a favourable point estimate on a comparison that doesn't clear significance is not a win, the same rule E6 applies to the Trust Score itself |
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

See [`RUN_DASHBOARD.md`](RUN_DASHBOARD.md) for the fallback path if the
frontend fails mid-demo (the API alone is a complete demonstration) and for
which products best show off which factors.

### Tests

```bash
python -m pytest -q          # 848 tests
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
- **`SIGMA_CAL` and `DEFAULT_WEIGHTS` are still placeholders**, not fitted
  on this corpus. Refitting weights is deliberately blocked until the
  factors feeding it stop varying for contaminated reasons — see
  `NEXT_STEPS.md`'s "Standing caveats" section.

Full reasoning behind every one of these, plus the complete experiment log
(E1 through the E5/E6/E15 validation), is in
[`NEXT_STEPS.md`](NEXT_STEPS.md). Project framing documents:
[`PROBLEM_STATEMENT.md`](PROBLEM_STATEMENT.md),
[`OBJECTIVES.md`](OBJECTIVES.md), [`ABSTRACT.md`](ABSTRACT.md).
