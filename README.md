# Truthified AI — 20% Milestone

## What this demonstrates

This milestone shows a working, end-to-end slice of the Truthified AI
pipeline: pulling real reviews from the Amazon Reviews 2023 dataset
(Electronics category), storing them in a PostgreSQL database through a
shared data schema, running a pre-trained sentiment model over them, and
computing an early version of the "Explainable Trust Score." Only 1 of the
6 planned trust factors (Authenticity) is live right now, using a clearly
labeled placeholder input — the other 5 factors, and the Reddit/YouTube
collectors, are scoped for the next development phase. The scoring
mechanism itself (weighting, aggregation, and bootstrap confidence
intervals) is fully implemented and will extend to all 6 factors without
structural changes.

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

## Running it (in order)

```bash
# Step 1: Pull ~1000 Amazon Electronics reviews and load them into Postgres
# (~2-5 min: first run streams from HuggingFace and downloads a small
# subset; later runs reuse data/raw_cache.jsonl and are near-instant)
python -m src.db.load

# Step 2: Run sentiment analysis on everything that doesn't have it yet
# (~1-3 min on CPU for ~1000 reviews; first run also downloads the
# ~500MB sentiment model from HuggingFace)
python -m src.intelligence.run_sentiment_batch

# Step 3: Run the demo
# (instant)
python demo.py
# or target a specific product:
python demo.py --product B0XXXXXXXX
```

## What's NOT implemented yet, and why

These are scoped for the next development phase, per the project timeline
— not missing work:

- **5 of 6 Trust Score factors** (Reviewer Credibility, Sponsorship
  Independence, Cross-Platform Agreement, Temporal Consistency, Evidence
  Sufficiency) — each depends on intelligence components not yet built.
- **Authenticity factor uses a placeholder** (constant 0.15 fabrication
  probability per review) — the real value will come from a trained
  XGBoost fake-review-detection model, which requires a labeled dataset
  and evaluation we haven't done yet.
- **Reddit and YouTube collectors** — Amazon only for this milestone.
- **Aspect-based sentiment analysis, sponsorship detection, reviewer
  credibility scoring** — not started.
- **Web dashboard / API** — this milestone is CLI-only by design.
