# Truthified AI — Dashboard Design Brief

This file exists so you can design a new dashboard against what the system **actually is and actually returns** — not a guess. It has three parts: what the system is, every real field the backend can give a UI, and the rules a new design has to respect regardless of visual style. For the full technical deep-dive (AI/ML internals, data pipeline, everything), see [HOW_IT_WORKS.md](HOW_IT_WORKS.md) — this file is the shorter, UI-focused version of that.

When you're ready, describe your new design screen by screen (what's on it, in what order) and hand it back — I'll map it onto the real fields below and build it.

---

## 1. What this system is

You're about to buy something. Amazon shows 4.6 stars. A YouTube review is glowing (and undisclosed-sponsored). A Reddit thread says the battery dies after two months. Truthified AI (TRF AI) collects real opinions about a product from **Amazon.in, Reddit, and YouTube** at the moment you ask, screens out noise (fake reviews, off-topic comments, undisclosed sponsorship), and produces a **Trust Score** — a number describing *how much you should believe the available evidence*, not whether the product itself is good.

**Core rule that shapes every screen**: the system never says "this product is good/bad." It only ever says "this evidence is strong/weak/mixed." That distinction has to survive redesign.

**Who uses it**: someone about to buy a specific product, typing a name or pasting a link, wanting a fast, honest read on whether the reviews about it can be trusted.

---

## 2. How it works, in one page

- **No product catalogue exists.** Every search is a fresh, live collection — nothing is pre-loaded or cached between different users' requests. This means: no persistent product database, no "browse all products," no stored ratings from a catalogue.
- **Three live sources**: Amazon.in reviews, Reddit discussions, YouTube (both viewer comments *and* the creator's own spoken video transcript, which counts as stronger evidence than comments).
- **A live search takes 30–90 seconds** (real collection, not instant) — the UI needs a genuine progress state for this, not a spinner that lies about what's happening.
- **Pipeline**: collect evidence → filter out fabricated/off-topic/low-value units → compute six factors → combine into one weighted Trust Score → compute a statistical confidence interval → assign a qualitative band (Strong / Reasonably trustworthy / Mixed / Low).
- **The system can refuse to score** a product if there isn't enough credible evidence (under 20 credible units, or no single source with 10+). This is a normal, correct outcome — not an error — and needs its own clear UI state, not a blank screen.
- **Query resolution happens before analysis starts**: typing a name or pasting a link goes through a confirmation step (with a real product image) before the 30–90s analysis begins, so the user can catch a wrong match early. A bare brand name ("Samsung") asks a clarifying question instead of guessing a product.

---

## 3. The six factors (context only — see §5 for where these may/may not appear)

| Key | Name | Plain meaning |
|---|---|---|
| f1 | Authenticity | How much of the evidence looks genuine vs. fabricated |
| f2 | Reviewer Credibility | How reliable the people behind the evidence are |
| f3 | Sponsorship Independence | How much of the YouTube evidence is undisclosed paid content |
| f4 | Cross-Platform Agreement | Whether Amazon/Reddit/YouTube actually agree with each other |
| f5 | Temporal Consistency | Whether reviews arrived naturally or in a suspicious coordinated burst |
| f6 | Evidence Sufficiency | Whether there's simply enough independent evidence to trust a number |

---

## 4. Every real field available to a UI

Everything below is a real key the backend returns today. If your design needs something not listed here, say so explicitly when you hand back the design — it either already exists under a different name, or it's new work.

### 4.1 `GET /api/product/{id}?title=...` — the main assessment payload

This is the one payload that backs almost the whole dashboard (Overview, Evidence, Recommendations, Sources, Model Validation all read from this same object).

```
product_id, title              — string identifiers
brand, category, price,
price_currency, platform_rating,
platform_rating_count          — ALWAYS null (no catalogue exists to source these from)

trust_score                    — number 0-100, or null if refused
confidence_interval             — [low, high] or null
ci_width                        — number or null
display_number                  — bool; if false, the UI should show ONLY the band, hide the number (interval too wide to trust a precise digit)
band                            — "Strong" | "Reasonably trustworthy" | "Mixed" | "Low - treat with caution"
band_blurb                      — one-line human description of the band

refused                         — bool
refusal_reason                  — string, only when refused (e.g. "only 12 credible units, need 20")

n_total                         — raw units collected (before any filtering)
n_credible                      — units that survived filtering (relevant + not fabricated/promotional)
n_eff                           — "effective" evidence count (down-weighted by source trust + fabrication risk)
n_excluded_fabrication           — count excluded as likely fake
n_excluded_promotion             — count excluded as promotional (currently always 0 — not yet implemented)
n_excluded_irrelevant             — count excluded as off-topic
excluded_irrelevant_breakdown      — [{reason, label, n}, ...] — WHY things were excluded, largest first
                                      reasons include: "about_the_video", "promotion_or_giveaway",
                                      "question_not_opinion", "off_topic"

per_source                      — {"amazon": 42, "reddit": 18, "youtube": 12, ...} — RETAINED (credible) counts
per_source_raw                  — same shape, RAW counts before filtering
                                   (excluded per source = per_source_raw[x] - per_source[x])
single_source                   — bool: true if all evidence effectively comes from one platform

factors                         — array of 6 objects (see below)
factors_unavailable              — array of factor keys that couldn't be computed

sentiment                       — {"positive": 0.41, "neutral": 0.31, "negative": 0.28} — always sums to 1
sentiment_by_source              — {"amazon": {positive,neutral,negative}, ...} — only sources with data appear

aspects                         — array of per-feature sentiment (battery, sound, display, price, etc.)
aspects_caveat                   — long-form caveat text for Model Validation
aspects_caveat_short              — short version for Overview

evidence_quality                — {see §4.1a below}

verdict                         — "Recommended" | "Recommended with caution" | "Not recommended" | null
verdict_note                     — one sentence explaining the verdict, or null
validation                      — {"status": "Pending", "note": "..."} or null — see §4.1b, human validation status
```

**One factor object** (each of the 6 entries in `factors`):
```
key                — "f1".."f6"
name                — "Authenticity", "Reviewer Credibility", etc.
status              — "live" (all 6 currently live)
caveat              — full technical limitation text (Model Validation only)
meaning             — one-line plain description (e.g. "Proportion of the evidence believed genuine")
value               — 0.0-1.0, or null if not computable
weight              — 0.0-1.0, the renormalised weight this factor got for THIS product
contribution         — weight × value × 100 (these sum to trust_score across available factors)
available           — bool
```

**One aspect object** (each entry in `aspects` — only aspects with enough evidence appear, never zero-filled):
```
aspect              — internal key ("battery", "sound", "display", "build", "price", "connectivity", "comfort", "performance")
label               — display name ("Battery", "Sound", ...)
mode                — "cross_platform" (2+ sources have enough data) or "aggregate" (pooled, single number)

# if mode == "aggregate":
distribution         — {positive, neutral, negative}
n_units              — mention count

# if mode == "cross_platform":
distributions         — {"amazon": {positive,neutral,negative}, "youtube": {...}, ...}
agreement            — 0.0-1.0, how much the sources agree on this specific aspect
```

#### 4.1a `evidence_quality` object
```
n_relevant                       — credible unit count
n_useful_evidence                 — units with specific, checkable detail (not just "Five Stars, great!")
n_low_information                 — units that are genuine but say nothing checkable
n_informativeness_unscored          — units not yet classified
aspect_coverage                   — how many of 8 possible aspects have real data
aspect_coverage_total              — always 8
n_platforms                       — distinct platform count (a video + its own comments = 1 platform)
cross_source_agreement             — "Strong" | "Moderate" | "Weak" | "Not available"
```
Explicitly descriptive — none of this changes the Trust Score. Good candidate for its own dedicated card.

#### 4.1b `validation` object
```
status  — currently always "Pending"
note    — "Human validation is currently pending. Previous annotation results
           were withdrawn because their human provenance could not be
           independently established. A fresh independent annotation study
           will be used for final validation."
```
**Important**: there is currently no numeric human-validation figure to show (rho, correlation, etc.) — a prior claim of this kind was retracted. Any new design must not imply a number exists here.

### 4.2 `GET /api/product/{id}/assess-stream?title=...` — live progress (Server-Sent Events)

While collection is running (30–90s), the stream sends one event per stage:
```
{"stage": "reddit" | "amazon_in" | "youtube", "status": "collecting" | "done" | "unavailable", "n": <count if done>}
{"stage": "sentiment" | "analysis" | "scoring", "status": "running" | "done"}
{"stage": "complete", "result": <the full /api/product/{id} payload above>}
{"stage": "error", "detail": "<message>"}
```
This is real per-stage status, not a fake animated percentage — worth preserving as a design principle even if the visuals change.

### 4.3 `GET /api/product/{id}/summary?title=...` — AI review summary
```
available   — bool (false if no LLM configured or the call failed)
reason      — string, only when unavailable
summary     — 2-3 sentence paragraph, grounded only in retained evidence
pros        — array of up to 4 short phrases
cons        — array of up to 4 short phrases
model       — which model generated it
```

### 4.4 `GET /api/product/{id}/units?title=&factor=&limit=` — evidence drill-through
```
n_returned, n_matching   — counts
tau_fab                   — the fabrication threshold used for filtering (technical, Model Validation only)
units                    — array of individual evidence items:
  text                    — the actual review/comment/transcript passage text
  source                  — raw source key ("amazon", "reddit", "youtube", "youtube_transcript")
  evidence_kind            — display label ("Amazon review", "Reddit discussion", "Viewer comment", "Creator review (from the video)")
  is_primary              — bool (creator review/direct review = true, viewer comment = false)
  timestamp               — ISO date or null
  rating                  — 1-5 or null (Reddit/YouTube have no star rating)
  verified_purchase        — bool or null
  helpful_vote, like_count  — engagement numbers or null
  sentiment_label          — "positive" | "neutral" | "negative" or null
  source_url               — link to the original, or null
  video_sponsored          — bool or null (YouTube only)
  in_credible_subset        — bool: did this unit count toward the score
  transcript_passages       — (transcripts only) array of {start, text} that were KEPT
  transcript_dropped        — (transcripts only) array of {start, text, reason} that were DROPPED
  sponsorship_disclosure     — (transcripts only) {kind, quote, start} if the creator verbally disclosed sponsorship
```

### 4.5 `GET /api/product/{id}/ask?title=&q=` — RAG chat
```
question           — echoed back
factor              — which of f1-f6 this question relates to, or null
direct_answer        — the actual answer text (always present, even on abstain)
key_findings          — array of 2-4 short bullet points
confidence          — "strong" | "moderate" | "limited" | "insufficient"
confidence_reason     — why that confidence level, in words
abstained           — bool: true if there wasn't enough evidence to answer
limitation           — caveat text or null
evidence_caveat       — standing disclaimer ("this describes the evidence, not the product")
passages            — array of {text, source, timestamp, similarity, unit_id} — the cited evidence
n_searched, n_excluded_by_filter — counts
generated           — bool: was an LLM used, or is this a template answer
note                — attribution text when LLM-generated
```
**Never fabricates**: if `abstained: true`, there is genuinely not enough evidence — the UI should show that plainly, not hide it or retry silently.

### 4.6 `GET /api/session/recent?exclude=` — "compare with products you checked"
```
products — array of:
  product_id, title, trust_score, band, verdict
  dominant_sentiment    — "positive" | "neutral" | "negative"
  main_concern          — name of the weakest factor, or null
```
Explicitly **not** a recommendation engine — only products this same user already looked up this session. No "best products" or "market-wide" list exists.

### 4.7 Query resolution flow (before analysis starts)

**`GET /api/search?q=`** — plain fallback (no confirmation), returns `{product_id, title}`.

**`GET /api/resolve?q=`** — the "do you mean this?" step for a typed name:
```
candidates    — array of up to 3: {product_id, title, image_url, source_url}
                (image_url can be null — show a placeholder, never break)
```
OR, if the query is just a bare brand name ("Samsung", "Apple") with nothing else:
```
candidates: []
clarify: {
  message: "What would you like to check from Samsung?",
  chips: [{label: "Mobile Phones", term: "mobile"}, {label: "Laptops", term: "laptop"}, ...]
}
```
Clicking a chip re-submits the query with the term appended (e.g. "Samsung" + "Mobile Phones" → re-searches "Samsung mobile", which then returns real candidates).

**`GET /api/resolve_link?url=`** — pasting a product link (any site, not just Amazon):
```
product_id, title, image_url, source_url, available
```
`available: false` means the link didn't resolve to one specific product (e.g. it was a search/category page, not a product page) — the UI must show an error and let the user try again, never proceed to analysis on an unconfirmed guess.

---

## 5. Current UI structure — exactly what exists today, tab by tab

Everything below is the **real, current** dashboard content, in the actual order it appears, with the actual wording. You can keep, replace, reorganize, or delete any of it — this section exists so you know the starting point precisely, not approximately.

### 5.0 Landing page (before any product is picked)

A single scroll-driven narrative page (not a form), in this order:
1. **Hero** — "You're about to spend ₹70,000." → "You check the reviews." → an illustrative example product card (4.6★, 12,482 reviews) → "Looks perfect. Right?" → scroll-down prompt. A pill at the top says "Illustrative example — walked through below, not live data."
2. **The doubt** — three cards side by side: Amazon.in (★4.6, "Excellent value..."), YouTube ("Amazing laptop, must buy!" — sponsored unboxing), Reddit ("Battery life is honestly terrible after 6 months" — 340 upvotes). Ends: "So… which one do you believe?"
3. **The hidden problem** — two fake-looking 5-star reviews tagged with warning chips ("promotional language", "similar to other reviews", "low reviewer history", "templated phrasing").
4. **Truthified enters** — logo + "We don't just count reviews. We analyze the evidence behind them."
5. **Six things we actually check** — one card per factor (f1–f6), each showing its key, a "live" status tag, name, and a real explanatory blurb (the same real limitations that appear on Model Validation, not marketing copy). Currently a "sticky scroll cards" effect — cards stack and cover each other as you scroll.
6. **The investigation** — a flow diagram: "2,847 opinion units collected" → "AI analysis" → three parallel steps (Sentiment / Fabrication screening / Reviewer credibility) → "Cross-platform agreement check" → "Trust Score".
7. **The moment of truth** — an animated count-up to a score (74), band tag ("Reasonably trustworthy"), then 6 factor-reading cards (5 real illustrative values + Authenticity shown as "not available here" — an honest example of a factor not always firing).
8. **Show the conflict** — three mini sentiment bars for Amazon.in/YouTube/Reddit on the same illustrative product, showing real disagreement.
9. **The AI summary** — a static example "what people like / what people dislike" card.
10. **Let the user ask** — one static example chat exchange.
11. **The verdict** — example verdict card + the honest pending-validation block (see §5.6 wording).
12. **The decision, again** — closing CTA, then the real search box.

Marquees (looping text banners) appear once right after the hero and once before the final CTA.

### 5.1 Query resolution flow (before the dashboard appears)

1. User types a name or pastes a URL into one search box (placeholder: *"Try 'boat rockerz 255 pro' or paste a product link…"*).
2. **If it's a bare brand name** ("Samsung"): shows *"What would you like to check from Samsung?"* + clickable category chips (Mobile Phones, Laptops, TVs, Tablets, Audio, Cameras, Watches) + *"Or just type the specific model you mean above."* Clicking a chip re-searches automatically.
3. **If it's a name with enough signal**: shows *"Do you mean one of these?"* + up to 3 cards, each with a product image (or a "No image" placeholder box), and the full title below it. A *"None of these — search again"* link underneath.
4. **If it's a pasted link**: shows *"Is this the product?"* + one card (image + title) + two buttons: *"Yes, assess this"* / *"Try a different link"*. If the link couldn't be resolved to one specific product, shows an inline error instead: *"Couldn't identify a specific product on that link — make sure it's a direct product page, not a search or category page."*
5. Confirming any of the above starts live collection.

### 5.2 Live progress screen (30–90 seconds)

One card, "Assessing the evidence", with a sub-line explaining why it takes this long, then six rows in fixed order, each with a label and a live-updating status + progress bar:
```
Reddit, live via Agent Reach        → Searching live — up to 90s… / "N units found" / Not reachable this time
Amazon.in, live via Agent Reach     → (same three states)
YouTube, live                       → (same three states)
Sentiment analysis                  → Queued / Running… / Complete
Credibility, fabrication & sponsorship checks → Queued / Running… / Complete
Computing Trust Score               → Queued / Running… / Complete
```

### 5.3 Dashboard header (shown above all tabs, once a product is loaded)

- Back button
- Category/brand/price tags (currently always empty — no catalogue) if present
- Product title (large heading)
- "Evidence collected:" + three tags: `{n_total} raw units`, `{n_credible} relevant units`, `{n} sources`, plus a "single source" warning tag if applicable
- Six tab buttons: **Overview | Evidence | Chat | Recommendations | Sources | Model Validation**

**If the product was refused** (not enough evidence), Overview shows only: a muted heading "Insufficient evidence", the exact refusal reason sentence, and one explanatory paragraph — no other tabs have meaningful content in this state today (Evidence/Chat/Recommendations all show short "no evidence" messages instead of their normal content).

### 5.4 Tab: Overview

In order, top to bottom:

1. **Evidence assessment card** — label "EVIDENCE ASSESSMENT", the score large (or "—" if the interval was too wide to show a number), "/ 100", a band tag (e.g. "Reasonably trustworthy"), then one sentence: *"The available review evidence is {reasonably strong / strong / mixed / weak}."* Then a "Why?" heading with up to 4 plain-language bullet points (✓ for strengths, ⚠ for concerns — plain sentences like "Strong cross-platform agreement", never a factor code or number), then a link "See the full evidence breakdown →" (jumps to Evidence tab).

2. **Evidence quality card** — heading "Evidence quality", then four lines: `Useful evidence: X / Y`, `Aspect coverage: X / 8`, `Sources: X`, `Low-information content: X units`, `Cross-source agreement: {Strong/Moderate/Weak}`. Then a caveat paragraph explaining "useful" means checkable detail, not a bare rating. Then a link "See the underlying evidence →".

3. **Three cards side by side**:
   - **Evidence trust** — the same score again as a circular ring gauge, band phrase below it in bold uppercase (e.g. "REASONABLY STRONG EVIDENCE"), a caveat paragraph ("This score summarizes... does not predict product quality"), and a small line of credible/excluded unit counts with the exclusion reasons spelled out.
   - **Platform star rating** — shows the retailer's own star rating if available, or *"Not published for this product."* (currently ALWAYS this, since there's no catalogue) + a link "how this compares to our score →" (jumps to Model Validation).
   - **How certain is this?** — shows `±X` and `Range: low–high`, or "Not computed." + a link "what this range means →" (jumps to Model Validation).

4. **AI review summary card** (only if available) — heading "AI review summary", two columns "What people like" (✓ bullets) / "What people dislike" (⚠ bullets), then "Common themes" with a paragraph, then a caveat: *"Generated only from retained product-related evidence — see the Evidence tab..."*. If unavailable: *"Not available: {reason}"*.

5. **Overall sentiment card** — a 3-segment bar (positive/neutral/negative), the exact percentages spelled out, then a small grid of aspect chips (e.g. "Battery — Mixed", "Sound — Positive") under a "By feature" label — only aspects with real data appear.

6. **Ask Truthified AI card** — heading, one explanatory line, 4 suggested-question chips, and a free-text input + send button that jumps to the Chat tab with that question pre-sent.

### 5.5 Tab: Evidence (the technical/detailed view)

1. **"Why this score"** — one auto-generated sentence naming the top factor and its value, the weakest factor and its value, and whether multiple sources back the score.
2. **Two columns**: "Strongest factors" (✓, name + value 0.00–1.00 + one-line meaning) / "Areas of concern" (✕, same shape) — thresholds: strong ≥0.65, concern <0.45.
3. **Factor breakdown table** — every available factor as a row: key badge (f1–f6) + name + meaning, a bar sized to its contribution, `value × weight`, the contribution number, and a link "evidence →" that filters the evidence list below to just that factor's units. Unavailable factors listed at the bottom as small tags ("dropped here, weights renormalised").
4. **Sentiment by feature (detailed)** — the full per-aspect view: either a single pooled bar + mention count, or (when 2+ sources have enough data) a bar per source with an agreement percentage, plus a note on which aspect has the biggest cross-platform disagreement.
5. **Evidence list** — heading "Evidence" (or "Evidence behind {factor}" when filtered, with a "show all" button), then every individual unit: date, source tag, "community" tag (non-primary), star rating, "verified" tag, "sponsored video" tag, sentiment tag, the actual text, and — for transcripts — an expandable "Show what was used from this video" trail (kept passages with ✓ and timestamps linking into the video, dropped passages with ✕ and a reason), and — when present — a highlighted sponsorship-disclosure block with the exact quote and a "Hear them say it →" timestamp link.

### 5.6 Tab: Chat

- One explanatory line about grounding.
- If no messages yet: 4 suggested-question chips.
- Each exchange: the user's message right-aligned; the assistant's reply left-aligned with an avatar, showing (in order) the direct answer text, a confidence badge (Strong/Moderate/Limited/Insufficient evidence coverage) with its reason, up to 4 key-finding bullets, a "evidence behind this →" link if the answer relates to a specific factor, any limitation/caveat text, a "Sources: X · Y · Z" line, and a collapsible "View supporting evidence (N) →" list of the actual cited quotes with date/source/similarity score and a link to the original where available.
- Free-text input at the bottom.

### 5.7 Tab: Recommendations

1. **Recommendation card** — heading "Recommendation", subtitle "Based on the available evidence", the verdict (✓ Recommended / ⚠ Recommended with caution / ✕ Not recommended) with its note sentence, then "Main reasons" — the same plain-language bullets as Overview's "Why?".
2. **Compare with products you checked** — a list of every OTHER product this same browser session has assessed, each row clickable (re-opens that assessment), showing its verdict icon, title, score, and main concern if any. Explicitly captioned "not a search across the market."

### 5.8 Tab: Sources

1. Heading "Where the evidence came from", then one row per platform: name, raw count, retained count, excluded count.
2. A paragraph explaining Reddit is collected via a browser-automation bridge (not Reddit's official API, which blocked the research user-agent), and that every assessment collects fresh — nothing reused from a prior view.

### 5.9 Tab: Model Validation (the research page)

In order:
1. Intro line: this is the detail behind the plain-language Overview, optional to read.
2. **"1. Component validation"** — one row per component (Sentiment classifier, ABSA, Relevance filter, Informativeness classifier, Fabrication/suspicion detector), each with a name, a status tag (**Validated** / **Experimental** / **Descriptive** / **Pending validation**, color-coded), and a real paragraph with actual measured numbers (e.g. "94.0% accuracy... weak-label check, not human-annotated"). The Informativeness row instead shows a small 3-tier explainer (High/Moderate/Low definitions) + its own dev-set precision/recall/F1 numbers, explicitly labeled "Development-set evaluation."
3. **"2. System design checks"** — same row shape, covering Refusal gates, Product matching, Cross-platform calibration, RAG evidence filtering — all tagged "Descriptive."
4. **Source-weighting table** — collapsed by default ("Show how much each kind of evidence counts →"); when open, a table of source type → weight (0.500–1.000) → why, plus a caveat that these are "reasoned judgements, not measurements."
5. **"3. Human validation"** — a dashed-border block, tag "Pending validation", with the exact retraction/pending note (see §4.1b above).
6. **"4. Future validation plan"** — a numbered list of 6 concrete steps for the eventual real human study (3 annotators, blinded, inter-rater agreement first, etc.).
7. Three standing caveats: on the platform star rating (no correlation claimed), on the ± range (bootstrap interval, not a confidence percentage), and on sentiment-by-feature (the SemEval accuracy ceiling).
8. **"What each factor means — and its limits"** — every factor's key, name, availability tag, and its full technical caveat text.

---

## 6. Rules a new design must respect (regardless of visual style)

These come from the project's own integrity commitments — breaking them isn't just a style choice, it re-introduces problems that were deliberately fixed:

1. **Never say the product is good/bad.** Only ever describe the evidence ("the available evidence is reasonably strong"), never the product itself.
2. **Never expose raw factor math (f1-f6 codes, weight × value arithmetic, confidence-interval formulas) on consumer-facing screens.** That belongs on a clearly-separated technical/research page only.
3. **Missing data is "not available," never zero or invented.** An aspect with no evidence is omitted, not shown as 0%. A null `platform_rating` shows "Not published," not a fake number.
4. **A refusal is a normal outcome, not an error.** Needs its own clear, calm UI state — not a blank page or a scary error banner.
5. **Live collection takes real time (30-90s).** Show genuine per-stage progress (the SSE stages above), not a fake progress bar.
6. **No fabricated confidence.** The chat's `confidence` field is computed from real evidence coverage — never invent a number like "94% confident" that isn't one of the four real levels.
7. **No product catalogue, no market-wide recommendations.** "Compare with products you checked" (this session only) — never "best products" or "similar products across the market."
8. **Every number should be explainable by clicking through to real evidence**, not just asserted.

---

## 7. Current visual system (for reference — entirely replaceable)

The current look is a dark "Kinetic Typography" style (near-black background, one acid-yellow accent, sharp corners, uppercase display type, Space Grotesk font). This is not sacred — if your new design has a different visual identity, that's fine; the fields and rules above are what matters. Just note in your handoff whether you're proposing a new visual system too, or only a new layout/structure within the current one.

---

## 8. How to hand this back to me

Describe your design screen by screen: what's on each screen, in what order, and what triggers moving between them. For each piece of content you show, either point at the real field it maps to (from §4 above) or flag it as new — I'll tell you if it already exists under a different name or if it's genuinely new backend work. Screenshots, a Figma link, or just a written description are all fine.
