# Truthified AI - Project Diary

## Project Information
**Institution:** Graison College  
**Project:** Truthified AI - Cross-Platform Review Intelligence and Trust Assessment System  
**Team:** Yash Thokal, Sudeep Wable, Pranjal Shinde  
**Guide:** Mr. Goutham Elumalai  

---

## Project Evaluation Records

### Entry 1 - July 2024

| Aspect | Details |
|--------|---------|
| Month | July 2024 |
| Project Status | Initial Phase - Design & Planning |
| Key Activities | - Architecture design review<br>- Defined trust score factors (f1-f6)<br>- Set up data collection pipeline<br>- Initial corpus collection (Amazon + YouTube) |
| Milestones Achieved | - Problem statement finalized<br>- Project objectives defined<br>- Database schema created (PostgreSQL)<br>- Sentiment model integrated |
| Next Steps | - Complete YouTube data collection<br>- Implement fake review detector (XGBoost)<br>- Begin Reddit API integration<br>- Start manual annotation for E5 validation |
| Challenges | - Reddit API approval pending<br>- ABSA dataset (SemEval-2014) not yet downloaded<br>- Limited sponsor detection signal |
| Signature | _________________ |
| Date | July 2024 |

---

### Entry 2 - August 2024

| Aspect | Details |
|--------|---------|
| Month | August 2024 |
| Project Status | Implementation Phase - Core Components |
| Key Activities | - Simplified architecture diagrams (3 versions)<br>- Fixed abstract and problem statement<br>- Updated docx to exactly 5 pages<br>- Scoped f3 (sponsorship) to YouTube-only<br>- Added Indian-market products to corpus<br>- Identified Kaggle datasets for India expansion<br>- Wrote input cleaning module (clean.py) |
| Milestones Achieved | - 685 unit tests passing<br>- Sentiment model accuracy: 94.02%<br>- f1 (fake detector) trained & deployed<br>- 66,689 opinion units collected<br>- 330 products in evaluation corpus |
| Current Metrics | - Scorable products: 289/330<br>- f4-eligible products: 111/330<br>- Sources: Amazon (52K), Flipkart (7.2K), YouTube (7.5K)<br>- Test coverage: 685 tests |
| Next Steps | - Download SemEval-2014 ABSA dataset<br>- Train identity resolution module<br>- Complete 60-product E5 annotation (25-30 hours)<br>- Collect YouTube descriptions for improved f3<br>- Deploy RAG + FastAPI dashboard |
| Risks & Issues | - f1 transfer failure (50% on Ott dataset)<br>- ABSA not yet built<br>- Resolution module (src/resolve/) empty<br>- Reddit collection still pending API approval |
| Decisions Made | - f3 scoped to YouTube only<br>- Use weak labels (Amazon ratings) for sentiment validation<br>- Manual 5-product Reddit sample as stopgap<br>- Postgres database confirmed working |
| Signature | _________________ |
| Date | August 6, 2024 |

---

## Technical Stack Summary

| Layer | Component | Status |
|-------|-----------|--------|
| Language | Python 3.10 | ✓ Active |
| Database | PostgreSQL + SQLAlchemy ORM | ✓ Active |
| ML - Sentiment | RoBERTa (twitter-roberta-base-sentiment) | ✓ Built (94.02% acc) |
| ML - Fake Detection | XGBoost | ✓ Built (94.6% on Salminen) |
| ML - Identity Resolution | sentence-transformers | ⧗ Planned |
| ML - ABSA | DeBERTa | ⧗ Planned |
| Vector Store | ChromaDB | ⧗ Planned |
| API/Dashboard | FastAPI + Uvicorn | ⧗ Planned |
| Testing | pytest (685 tests) | ✓ Active |

---

## Corpus Statistics

- **Total Units:** 66,689
- **Total Products:** 330
- **Scorable Products:** 289/330 (need ≥20 units per product)
- **f4-Eligible Products:** 111/330 (need ≥10 units in 2+ sources)
- **Sources:** Amazon (52,000), Flipkart (7,209), YouTube (7,480), Reddit (0 - pending)

---

## Key Objectives Status

| Objective | Description | Status |
|-----------|-------------|--------|
| O1 | Authenticity: Detect fake reviews across platforms | In Progress (f1 built, transfer issue noted) |
| O2 | Credibility: Assess reviewer reliability | Completed (f2 deterministic) |
| O3 | Sponsorship: Detect undisclosed promotion | On Hold (YouTube-only scoped) |
| O4 | Cross-Platform Agreement: Compare sentiment across sources | Completed (f4 built) |
| O5 | Temporal Consistency: Detect review bursts | Completed (f5 built) |
| O6 | Evidence Sufficiency: Validate corpus size | Completed (f6 built) |

---

## Remaining Work

### High Priority
1. **SemEval-2014 Dataset** - Download and integrate for ABSA training
2. **60-Product Annotation (E5)** - Human validation of trust scores (25-30 hours, 3 annotators)
3. **F1 Transfer Issue** - Investigate why fake detector fails on Ott dataset (50% accuracy)

### Medium Priority
1. **Identity Resolution** - Build product-matching module (src/resolve/)
2. **RAG Integration** - Wire up ChromaDB + LLM for chat assistant
3. **Dashboard** - Deploy FastAPI/Uvicorn interface

### Low Priority (Data Expansion)
1. **YouTube Descriptions** - Collect for improved f3 sponsorship detection (~5 quota units)
2. **Reddit API** - Follow up on Data Access Request
3. **Indian Market Data** - Integrate Kaggle Flipkart/Amazon India datasets

---

## Demo Readiness

- ✓ Sentiment analysis (live)
- ✓ Trust Score computation (all 6 factors)
- ✓ Confidence intervals & uncertainty quantification
- ✓ Simplified flow diagram (8-step visual)
- ✓ Architecture diagram
- ⧗ Web dashboard (not yet built)
- ⧗ Interactive queries (planned)

---

*Last Updated: August 6, 2024*
