# Project Evaluation Record — Truthified AI

Semester: I · Group No.: ____
C55 Yash Thokal · C29 Sudeep Wable · C65 Pranjal Shinde

---

## Entry 1 — Month/Year: June 2026 · Guide sign date: 09/07/26

**Work carried out:**
- Worked on the problem statement and objectives of the project.
- Studied research papers on fake review detection, sentiment analysis and opinion spam (Ott et al., Salminen et al.).
- Prepared the literature survey in tabular form.
- Fixed the scope: reviews from Amazon, Flipkart, YouTube and Reddit for electronics products.
- Prepared the SRS with functional and non-functional requirements and got ready for the implementation.

---

## Entry 2 — Month/Year: July 2026 · Guide sign date: 16/07/26

**Work carried out:**
Designed the system architecture. Prepared a layered architecture diagram with a Collection layer, Analysis layer, Scoring layer and Presentation layer. Defined the six trust factors (f1–f6): authenticity, reviewer credibility, sponsorship, cross-platform agreement, temporal consistency and evidence sufficiency. Decided the tech stack — Python, PostgreSQL with SQLAlchemy, FastAPI backend, React frontend. Also drew the use case diagram, data flow diagram and ER diagram for the database.

---

## Entry 3 — Month/Year: July 2026 · Guide sign date: 23/07/26

**Work carried out:**
Implemented the initial setup required for our system. Created the project repository and a common OpinionUnit schema so that reviews from every platform are stored in one format. Created the PostgreSQL database tables using SQLAlchemy models. Wrote the Amazon review loader and tested it on a sample dataset. Database credentials and API keys were stored in a .env file instead of hardcoding them, and the code was managed on Git.

---

## Entry 4 — Month/Year: July 2026 · Guide sign date: 30/07/26

**Work carried out:**
Built the data collection pipeline for Amazon, Flipkart and YouTube comments. Added a language filter and video relevance check for YouTube. Integrated the RoBERTa sentiment model and measured it — 94.02% accuracy. Collected a corpus of 66,689 reviews across 330 products. Implemented product identity resolution using character n-grams so that the same product listed under different names on each platform is matched as one.

---

## Entry 5 — Month/Year: August 2026 · Guide sign date: 06/08/26

**Work carried out:**
Implemented the fake review detection module (f1) using an XGBoost classifier trained on the Ott dataset. It gave 0.905 accuracy on hotel reviews but only 0.508 on product reviews, so it was replaced with label-free heuristic signals. Implemented the sponsorship factor (f3) using YouTube's paid-promotion flag. Also implemented reviewer credibility (f2) from reviewer history, and cross-platform agreement (f4), which checks whether sentiment on one platform matches the others.

---

## Entry 6 — Month/Year: August 2026 · Guide sign date: 13/08/26

**Work carried out:**
Implemented the Trust Score module. It combines the six factor scores using weights and gives a final score out of 100 with a confidence interval. Added a refusal gate so that products with too few reviews are not scored. Fixed the timing factor (f5) and calibrated the score. Wrote unit tests for every factor. Implemented evidence sufficiency (f6), and compared the Trust Score against simple baselines such as the average star rating.

---

## Entry 7 — Month/Year: August 2026 · Guide sign date: 20/08/26

**Work carried out:**
Developed the FastAPI backend that returns the score and evidence as JSON. Built the React dashboard showing the Trust Score, per-factor breakdown and review evidence. Implemented the evidence assistant using ChromaDB — it answers user questions only from genuine reviews and gives citations. Added aspect-based sentiment analysis (battery, sound, display, etc.) so users can see which features reviewers liked or disliked.

---

## Entry 8 — Month/Year: August 2026 · Guide sign date: 27/08/26

**Work carried out:**
Added live mode so any product name can be searched and assessed without being in the database. Added Reddit as a fourth source. Added Indian products like boAt and Noise, and a 50-phone corpus. Fixed bugs found during testing. 839 unit tests passing. Users can also paste an Amazon or Flipkart product link directly, and a GitHub Actions workflow runs all tests automatically on every change.

---

## Entry 9 — Month/Year: September 2026 · Guide sign date: 03/09/26

**Work carried out:**
Carried out the human validation study. Three annotators independently rated 60 products and their agreement was 0.892. Compared their ratings with our Trust Score — correlation of +0.422, which shows the score follows human judgement. Re-tuned the factor weights on this data, which improved the correlation to +0.762. For comparison, the plain star rating gave only +0.169, and ridge regression confirmed the improved weights (+0.726).

---

## Entry 10 — Month/Year: September 2026 · Guide sign date: 10/09/26

**Work carried out:**
Made Reddit and YouTube comments live sources and added YouTube video transcripts as a fifth source. Added a 24-hour cache in PostgreSQL so a product viewed again loads fast instead of collecting again. Added a Gemini review summary, and an AI answer for spec questions when the reviews have no answer. Improved the YouTube search to pick real review videos and skip Shorts, and newly found reviews are merged into the cache.

---

## Entry 11 — Month/Year: September 2026 · Guide sign date: 17/09/26

**Work carried out:**
Implemented the Specs tab. For phones the full spec sheet is fetched live from GSMArena, and for other products from the Amazon.in listing or a web search. Implemented reviewer profiles — Reddit account age and karma, and YouTube channel age — which feed the reviewer credibility factor (f2). Added a link preview that shows the product title and image so the user can confirm the product before the assessment starts. Redesigned the UI in Figma before building it.

---

## Entry 12 — Month/Year: September 2026 · Guide sign date: 24/09/26

**Work carried out:**
Added ML insights shown on a separate Insights tab. Sarcasm detection flags reviews like "Great, died in 2 days" using a RoBERTa irony model, only when a low star rating or complaint words also agree. Added Isolation Forest to find unusual reviews, HDBSCAN topic discovery, multilingual sentiment (XLM-R) for Hindi and Hinglish reviews, similar-product suggestions using k-NN, and a local Flan-T5 summary when Gemini is not available. These insights do not change the Trust Score.

---

## Entry 13 — Month/Year: October 2026 · Guide sign date: 01/10/26

**Work carried out:**
Implemented the Product Score — a final verdict on whether the product is worth buying, shown next to the Trust Score. Added a compare feature to compare products looked up in the same session. Ran a fake review detection experiment on electronics reviews: DeBERTa reached AUC 0.994 against 0.975 for XGBoost, and 0.644 on 100 human-labelled reviews. Also tested a Reddit baseline for cross-platform agreement (f4), which did not improve results.

---

## Entry 14 — Month/Year: October 2026 · Guide sign date: 08/10/26

**Work carried out:**
Improved search accuracy. Product search first uses SearXNG and falls back to a browser search when the results are not relevant. The listing matcher now rejects a different model or tier (for example Pro vs non-Pro) instead of taking the top result. Added step-by-step search status messages so the user knows what is happening during live collection. Fixed layout problems on mobile screens.

---

## Entry 15 — Month/Year: October 2026 · Guide sign date: 15/10/26

**Work carried out:**
Wrote the IEEE research paper in the 6-page conference format, with figures such as the system pipeline, score breakdown and score flow generated from our actual results. Prepared the blackbook, the project report as per college guidelines, and the presentation slides for the final review. All numbers were checked against the saved evaluation results.

---

## Entry 16 — Month/Year: October 2026 · Guide sign date: 21/10/26

**Work carried out:**
Final UI improvements — dark mode, privacy and terms pages and a cleaner landing page. Tested the system live on Indian products like boAt, Noise, JBL and Sony. Made an explainer video showing how the system works. Final testing done with 1,164 unit tests passing, and the demo was rehearsed for the final evaluation.

---

## Entry 17 — Month/Year: November 2026 · Guide sign date: ____

**Work carried out:**
Improved the Trust Score using its own breakdown. Reading the annotators' reasons next to each factor showed two problems: off-topic Reddit threads were being counted as evidence, and evidence sufficiency was only a small added term. Built Trust Score v2 with a topic filter (calibrated without any human labels) and sufficiency as a gate. Agreement with the human ratings rose from ρ = 0.422 to 0.784, and v2 now beats the star rating and review count. Tested the score against four kinds of manipulation on 75 unrated products. Registered the held-out test on 90 new products before rating them, and updated the IEEE paper.
