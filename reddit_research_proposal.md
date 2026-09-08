# Reddit for Researchers Program — Data Access Request

## Project title
Truthified AI (TRF AI): Cross-Platform Review Intelligence and Trust Assessment System

## Applicant
Yash Thokal — Final-year undergraduate research project (academic, non-commercial)

## Research purpose

This project studies whether a product's trustworthiness — as distinct from
its star rating — can be estimated by comparing how independent review
platforms describe the same product. The central hypothesis is that
platforms differ systematically in their exposure to review manipulation
because they differ in commercial incentive: a retailer's review section can
be seeded by sellers seeking sales, while a discussion forum where nobody
profits from a positive mention is comparatively resistant to that pressure.

Reddit is used as the **low-commercial-incentive comparison source** against
Amazon product reviews. The research question is whether measurable
disagreement between what a product's Amazon reviews say and what
independent Reddit discussion says about the same product is a useful signal
of review-base trustworthiness — not whether the product itself is good.

This is not a sentiment-mining or ad-targeting project. It does not profile
individual Redditors. It does not train a foundation or general-purpose AI
model on Reddit data. The only model trained in this project is a
supervised classifier for fabricated-review detection, trained on an
existing public benchmark dataset (Salminen et al., 2022), not on Reddit
text. Reddit data is used solely as a text corpus for measuring aggregate,
product-level sentiment agreement — the analysis operates on distributions of
opinion (e.g. "62% of comments about this product were positive"), not on
individual users or their inferred traits.

## Specific data requirements

**Scope**
- Public comments and, where substantive, public self-text posts from a
  fixed list of ~15 electronics-focused subreddits (e.g. r/headphones,
  r/gadgets, r/BuyItForLife, r/Android, r/laptops — full list available on
  request).
- Retrieved via keyword search matching a closed list of ~300 specific
  consumer electronics product names drawn from the Amazon Reviews 2023
  academic dataset (McAuley Lab).
- Fields needed per comment: comment body text, UTC creation timestamp,
  comment score, parent submission id. No profile data, no message data, no
  private data of any kind.

**Volume and duration**
- Approximately 10–60 comments per product, ~300 products, so on the order
  of 3,000–18,000 comments total.
- One-time collection window of approximately 2–4 weeks (project deadline
  bound), not an ongoing stream.

**Access pattern**
- Read-only. No posting, voting, following, or messaging capability is
  requested or required.
- Rate-limited client (PRAW) respecting Reddit's standard request limits,
  with deliberate pacing beyond the minimum required.

## Ethical considerations

**No re-identification.** Every author identifier is cryptographically
hashed (SHA-256) at the point of collection and the raw username is never
written to disk or retained in any form. The hash allows within-dataset
grouping (e.g. "did the same commenter post repeatedly") without permitting
recovery of who that person is.

**No inference of sensitive characteristics.** The pipeline extracts only
product-sentiment signals (positive/neutral/negative opinion about a named
consumer electronics product). It does not attempt to infer or store health,
political, religious, or other sensitive attributes about any Redditor, and
the schema has no field capable of holding such an inference.

**No commercialization.** This is an unfunded academic project submitted for
degree evaluation. No revenue is generated from this work, no data is sold,
shared with third parties, or used for advertising or ad-targeting purposes.

**No AI/foundation-model training on Reddit text.** Reddit comments are
consumed only as inputs to a pre-existing, pre-trained sentiment-analysis
model (a published HuggingFace checkpoint) at inference time, and as
descriptive statistics (aggregate sentiment distributions) at the product
level. No model's weights are updated using Reddit text at any stage.

**Data minimization and retention.** Only the fields listed above are
retained. Full Reddit API responses (which include additional metadata not
needed here) are discarded on ingestion, not stored. Retained comment text
and hashed identifiers are kept only for the duration of the academic
project and will be deleted upon final submission and grading, unless the
program's terms require a different retention/deletion procedure, which will
be followed instead.

**Transparency.** The application name (`truthified-ai`) and user agent
string identify the collector as an academic research tool
(`truthified-ai/0.1 by u/<username>`) in every request, per Reddit's App
Transparency requirements. The project's own design documentation states
this data source and its limitations explicitly (including that Reddit
coverage will be sparse for less-discussed products, which is treated as a
finding, not suppressed).

**Compliance.** This request is submitted precisely because the project's
own requirements documentation states a "no unapproved/live scraping"
policy. Systematic Reddit data collection is used only through the
officially sanctioned program and its API, in accordance with the
Responsible Builder Policy, Reddit's Developer Terms, and Data API Terms.
While this request is under review, a small supplementary sample (five
products) is gathered manually — a person reading public threads and
recording opinions by hand, not an automated or scraped process — and is
disclosed in the project's own methodology as a manually-curated sample
distinct from the systematic, API-collected corpus.

## Point of contact
grasstyash5@gmail.com

## Requested duration
3 months from approval (covers the collection window plus buffer for
re-runs against updated data as required by the program's data-freshness
requirement).
