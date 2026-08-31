# Review Guide — 2nd Review

Cheat sheet for the review: what to run if they ask, and where each thing
lives if they ask "show me the code for X." Keep this open in a split pane
in VS Code.

---

## 1. If they say "run it"

Two terminals. Start the API first — the frontend does no scoring of its
own, it only renders what the API returns.

**Terminal 1 — API**
```bash
python -m uvicorn src.api.main:app --port 8000
```
Sanity check: <http://127.0.0.1:8000/api/health> → `{"ok": true}`

**Terminal 2 — Frontend** (from the project root)
```bash
npm run dev
```
First time only, install frontend deps: `npm run install:frontend`

Open <http://localhost:5173>. Vite proxies `/api` → port 8000, so there's
no CORS setup to explain.

### If the frontend breaks mid-demo

**The API alone is a complete demonstration** — every number the dashboard
shows comes from it. Fall back to a browser tab or curl:
```bash
curl "http://127.0.0.1:8000/api/search?q=boat rockerz 255 pro"
curl  http://127.0.0.1:8000/api/product/IN-BOAT-RKZ255PRO
curl "http://127.0.0.1:8000/api/product/IN-BOAT-RKZ255PRO/units?factor=f3"
```
Or the CLI, a third independent path proven to return the same score
(asserted in `tests/test_api.py`):
```bash
python demo.py --name "boat rockerz 255 pro"
```

### Products worth searching live

| search | why it's a good demo |
|---|---|
| `boat rockerz 255 pro` | f3 (Sponsorship Independence) fires — 22 of 75 units are from declared sponsored videos |
| `B002WBX7TQ` | every factor is populated, including f4 (Cross-Platform Agreement) |
| `IN-PTRON-BASSBUDSDUO` | shows the refusal path — "Insufficient evidence" as a real, first-class outcome, not an error |

### Tests
```bash
python -m pytest -q          # 848 tests
```

---

## 2. If they say "where is X" — quick lookup

| Ask about... | Open |
|---|---|
| The API / endpoints | [`src/api/main.py`](src/api/main.py) |
| How the Trust Score is combined | [`src/trust/score.py`](src/trust/score.py) → `compute_trust_score` |
| The 6 weighted factors (definitions + math) | [`src/trust/factors.py`](src/trust/factors.py), names/weights in [`src/trust/constants.py`](src/trust/constants.py) |
| Factor weighting method (entropy weighting) | [`src/trust/weights.py`](src/trust/weights.py) |
| Confidence interval / bootstrap | [`src/trust/bootstrap.py`](src/trust/bootstrap.py) |
| Sentiment model | [`src/intelligence/sentiment.py`](src/intelligence/sentiment.py) |
| Fake / fabricated review detection | [`src/intelligence/fake_detect.py`](src/intelligence/fake_detect.py) |
| Aspect-based sentiment (ABSA) | [`src/intelligence/absa.py`](src/intelligence/absa.py) |
| Reviewer credibility scoring | [`src/intelligence/credibility.py`](src/intelligence/credibility.py) |
| Sponsored/paid-promotion detection | [`src/intelligence/sponsorship.py`](src/intelligence/sponsorship.py) |
| Data collection / scrapers (one file per source) | [`src/collect/`](src/collect/) — `amazon_loader.py`, `flipkart_loader.py`, `youtube_loader.py`, `reddit_live.py` |
| Cleaning / normalization | [`src/preprocess/`](src/preprocess/) |
| Product name → ID matching (search resolution) | [`src/resolve/matcher.py`](src/resolve/matcher.py) |
| Evidence assistant (RAG chat) | [`src/rag/retrieve.py`](src/rag/retrieve.py) |
| Database models / schema | [`src/db/models.py`](src/db/models.py), [`docs/schema.sql`](docs/schema.sql) |
| Dashboard UI (search, results, factor breakdown) | [`frontend/src/App.jsx`](frontend/src/App.jsx) |
| Landing page (corpus stats, category browse) | [`frontend/src/Landing.jsx`](frontend/src/Landing.jsx) |
| CLI demo (no browser needed) | [`demo.py`](demo.py) |
| Tests (848, one file per module) | [`tests/`](tests/) |
| Requirements / objectives (SRS-style) | [`OBJECTIVES.md`](OBJECTIVES.md), [`PROBLEM_STATEMENT.md`](PROBLEM_STATEMENT.md) |
| Trust Score math, written out | [`docs/trust_score_spec.md`](docs/trust_score_spec.md) |
| Validation results / the honest negative finding | [`README.md`](README.md) status table, full log in [`NEXT_STEPS.md`](NEXT_STEPS.md), examiner summary in [`PROJECT_DIARY.md`](PROJECT_DIARY.md) |

---

## 3. File structure (what's where, browsing)

```
Truthified AI project/
│
├─ demo.py                     ← CLI entry point (--name / --product / --all / --live)
├─ README.md                   ← project overview, status table, setup
├─ OBJECTIVES.md                PROBLEM_STATEMENT.md   ← what the project set out to do
├─ NEXT_STEPS.md                PROJECT_DIARY.md       ← full experiment log / examiner summary
├─ RUN_DASHBOARD.md            ← this file's source material — run + demo-product notes
├─ requirements.txt             package.json           ← Python deps / root npm convenience scripts
├─ pytest.ini
│
├─ src/                         ← all backend logic — nothing here is UI
│  ├─ api/
│  │  └─ main.py               ← FastAPI app: every /api/* route
│  ├─ resolve/
│  │  └─ matcher.py            ← typed name / URL → product ID
│  ├─ preprocess/               clean.py · language.py · textnorm.py · schema.py
│  │                            ← normalize raw text before analysis
│  ├─ intelligence/             ← per-review NLP signals (feed the trust factors)
│  │  ├─ sentiment.py           absa.py           credibility.py
│  │  └─ fake_detect.py         sponsorship.py    run_sentiment_batch.py (offline batch job)
│  ├─ trust/                    ← the Trust Score itself
│  │  ├─ constants.py          ← every tunable number, one place, with HOW derived
│  │  ├─ factors.py            ← f1–f6 computation
│  │  ├─ weights.py            ← entropy weighting → the 6 factor weights
│  │  ├─ score.py              ← compute_trust_score() — the one scoring path
│  │  └─ bootstrap.py          ← confidence interval
│  ├─ rag/
│  │  └─ retrieve.py           ← evidence assistant: retrieval-grounded, cites, abstains
│  ├─ collect/                  ← one loader per source (Amazon, Flipkart, YouTube, Reddit)
│  ├─ db/
│  │  └─ models.py             ← Postgres/SQLAlchemy tables
│  └─ eval/                     ← offline scoring/diagnosis scripts (E1–E15 experiment log)
│
├─ frontend/
│  └─ src/
│     ├─ App.jsx               ← the dashboard: search, Trust Score, factor breakdown
│     ├─ Landing.jsx           ← landing page: corpus stats, category browse
│     ├─ Shader.jsx            ← the shield logo (SVG)
│     ├─ motion-kit.jsx        ← shared animation helpers
│     └─ main.jsx              ← React entry point
│
├─ tests/                       ← 848 tests, one file per src/ module
│
├─ docs/
│  ├─ trust_score_spec.md      ← the math, written out
│  ├─ schema.sql               ← database schema
│  ├─ figures/                 ← architecture diagrams (incl. this session's exports)
│  └─ reference/               ← copyright doc, datasets PDF, research proposal PDF
│
└─ data/                        ← the corpus itself (330 products, 66,689 units) + eval outputs
```

**Not shown above and safe to skip while navigating live:** `.venv/`,
`node_modules/`, `__pycache__/`, `.pytest_cache/`, `.obsidian/` — tooling
and caches, nothing to show a reviewer.
