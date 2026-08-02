"""
Dataset registry: what this project needs, what it does NOT, and why.

The Amazon Reviews 2023 site offers far more than this project needs, and pulling
the wrong parts wastes days. Every entry below carries an explicit verdict so the
decision is recorded rather than re-litigated.

Run `python -m src.data.audit` to see what is present on this machine.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

DATA_ROOT = Path(__file__).resolve().parents[2] / "data"


@dataclass
class Dataset:
    key: str
    name: str
    verdict: str  # REQUIRED | OPTIONAL | NOT_NEEDED
    purpose: str
    url: str
    size: str
    local_path: Optional[str] = None  # relative to data/
    hf_id: Optional[str] = None
    hf_config: Optional[str] = None
    rows: Optional[str] = None
    fields: list[str] = field(default_factory=list)
    licence: str = ""
    notes: str = ""
    blocks: list[str] = field(default_factory=list)  # evaluations blocked without it

    def exists(self) -> bool:
        if not self.local_path:
            return False
        return (DATA_ROOT / self.local_path).exists()


# ===========================================================================
# REQUIRED
# ===========================================================================

AMAZON_REVIEWS = Dataset(
    key="amazon_reviews",
    name="Amazon Reviews 2023 - raw_review_Electronics",
    verdict="REQUIRED",
    purpose="The primary corpus. Review text, rating, author, timestamp.",
    url="https://amazon-reviews-2023.github.io/",
    hf_id="McAuley-Lab/Amazon-Reviews-2023",
    hf_config="raw_review_Electronics",
    size="43.9M reviews in category; we stream ~45k",
    local_path="raw_cache.jsonl",
    rows="43,886,944 (Electronics)",
    fields=["rating", "title", "text", "asin", "parent_asin", "user_id",
            "timestamp", "verified_purchase", "helpful_vote"],
    licence="Research use; cite McAuley Lab",
    notes="STREAM IT. Do not download the category. `parent_asin` is the join "
          "key, not `asin` (asin varies by colour/size variant). `timestamp` "
          "is Unix MILLISECONDS.",
    blocks=["everything"],
)

AMAZON_META = Dataset(
    key="amazon_meta",
    name="Amazon Reviews 2023 - raw_meta_Electronics",
    verdict="REQUIRED",
    purpose="Product titles, brand, price, average rating. Populates `products`.",
    url="https://amazon-reviews-2023.github.io/",
    hf_id="McAuley-Lab/Amazon-Reviews-2023",
    hf_config="raw_meta_Electronics",
    size="1.6M products",
    local_path="meta_cache.jsonl",
    rows="1,610,012",
    fields=["main_category", "title", "average_rating", "rating_number",
            "features", "description", "price", "store", "categories",
            "details", "parent_asin"],
    licence="Research use; cite McAuley Lab",
    notes="CURRENTLY MISSING AND IT IS A REAL GAP. Without product titles you "
          "cannot resolve 'Sony WH-1000XM5' on Reddit to a parent_asin, so f4 "
          "can never be computed on real data. `average_rating` is also "
          "baseline B1 for E6.",
    blocks=["E4 identity resolution", "f4 on real data", "E6 baseline B1", "dashboard"],
)

FAKE_REVIEWS = Dataset(
    key="fake_reviews",
    name="Fake Reviews Dataset (Salminen et al. 2022)",
    verdict="REQUIRED",
    purpose="Training labels for the fake-review detector (f1).",
    url="https://osf.io/tyue9/",
    size="~18 MB",
    local_path="fake_reviews_dataset.csv",
    rows="40,432 (50/50 balanced)",
    fields=["category", "rating", "label", "text_"],
    licence="CC-BY 4.0",
    notes="CRITICAL CAVEAT: label CG = 'computer generated' means GPT-2 output, "
          "not human deception. A model trained here may learn to detect "
          "machine-written text rather than lying. This is why E2 exists and "
          "why the limitation must be stated in the report.",
    blocks=["E1 fake detection", "f1 on real data"],
)

DECEPTIVE_SPAM = Dataset(
    key="deceptive_spam",
    name="Deceptive Opinion Spam Corpus (Ott et al. 2011/2013)",
    verdict="REQUIRED",
    purpose="Cross-domain test set: HUMAN-written deception, different domain.",
    # The landing page myleott.com/op-spam.html now 404s; the archive itself is
    # still served at this direct URL (verified 2026-07-28).
    url="https://myleott.com/op_spam_v1.4.zip",
    size="1.1 MB zipped",
    local_path="op_spam_v1.4",
    rows="1,600 hotel reviews (800 deceptive / 800 truthful)",
    fields=["deceptive", "hotel", "polarity", "source", "text"],
    licence="CC BY-NC-SA 3.0 (see op_spam_v1.4/LICENSE); cite Ott et al.",
    notes="This is the honesty check on the whole f1 pipeline. Train on "
          "Salminen (machine-generated), test here (human deception, hotels "
          "not electronics). Expect a large drop. REPORT THE DROP -- an "
          "examiner who spots it unreported is far worse than declaring it. "
          "Layout is a 2x2: {positive,negative}_polarity x "
          "{deceptive_from_MTurk, truthful_from_Web|TripAdvisor}, 400 files "
          "each, 5 folds. The licence is NON-COMMERCIAL, which is consistent "
          "with this project's stated academic use -- but it must stay that way.",
    blocks=["E2 cross-domain"],
)

SEMEVAL_ABSA = Dataset(
    key="semeval_absa",
    name="SemEval-2014 Task 4 (Laptops + Restaurants)",
    verdict="REQUIRED",
    purpose="Aspect-based sentiment training, for per-aspect f4 breakdowns.",
    url="https://alt.qcri.org/semeval2014/task4/",
    size="~2 MB",
    local_path="semeval2014",
    rows="~6,500 annotated sentences",
    fields=["sentence", "aspectTerm", "polarity", "from", "to"],
    licence="CC BY-NC-SA 3.0 (verified on the META-SHARE record 2026-07-28); "
            "cite Pontiki et al. Non-commercial, same as Ott -- consistent with "
            "this project's stated academic use, and it must stay that way.",
    notes="NEEDS A HUMAN: the train/test splits are hosted on META-SHARE "
          "(metashare.ilsp.gr:8080) behind account registration and a licence "
          "agreement, so this one cannot be fetched unattended -- accepting a "
          "licence requires a person. Only laptops-trial.xml and "
          "restaurants-trial.xml are directly downloadable, and they are trial "
          "sets, not the ~6,500-sentence training data. "
          "VERIFIED 2026-07-28: the host is alive and the registration gate is "
          "real -- /repository/download/<id>/ 302s to /login/?next=... . USE "
          "PLAIN http:// . The HTTPS endpoint fails TLS (elda.org mirror: "
          "unsupported protocol; dfki.de mirror: self-signed chain), so a "
          "client that silently upgrades to HTTPS reports the site as dead when "
          "it is not. Two records are needed, both reachable: "
          "train -> /repository/browse/semeval-2014-absa-train-data-v20-"
          "annotation-guidelines/683b709298b811e3a0e2842b2b6a04d7c7a19307f18a"
          "4940beef6a6143f937f0/ ; test gold -> /repository/browse/semeval-2014"
          "-absa-test-data-gold-annotations/b98d11cec18211e38229842b2b6a04d7759"
          "1d40acd7542b7af823a54fb03a155/ . Unpack both into data/semeval2014/. "
          "Do NOT substitute a GitHub re-host: the ones that exist (e.g. "
          "davidsbatista/Aspect-Based-Sentiment-Analysis) ship rest.xml/lap.xml "
          "with no licence or provenance statement at all, which is the same "
          "objection already recorded against the Kaggle re-uploads. "
          "Then: use the LAPTOP split -- restaurants transfer poorly to "
          "electronics. The `conflict` polarity class will break naive 3-class "
          "code: decide explicitly to drop it or map it to neutral, and say which.",
    blocks=["ABSA", "per-aspect f4"],
)


# ===========================================================================
# OPTIONAL
# ===========================================================================

AMAZON_BENCHMARK = Dataset(
    key="amazon_benchmark",
    name="Amazon Reviews 2023 - benchmark splits (0core/5core, last-out)",
    verdict="NOT_NEEDED",
    purpose="Recommender-system benchmarks: rating prediction, item retrieval.",
    url="https://amazon-reviews-2023.github.io/",
    size="varies",
    notes="These exist for RECOMMENDATION research -- predicting what a user "
          "will buy next. This project does not recommend anything; it assesses "
          "whether an evidence base is trustworthy. Different task, different "
          "splits. Skip entirely. Also skip: image features, the other 32 "
          "categories, and the 571M-review full dump.",
)

KAGGLE_ALTERNATIVES = Dataset(
    key="kaggle_alternatives",
    name="Kaggle 'Amazon fake review' datasets",
    verdict="NOT_NEEDED",
    purpose="Various re-uploads of fake-review data.",
    url="https://www.kaggle.com/datasets?search=amazon+fake+reviews",
    size="varies",
    notes="Most popular Kaggle 'fake review' sets ARE the Salminen corpus "
          "re-uploaded, often without the CG/OR provenance note -- which is the "
          "single most important fact about that data. Take it from OSF instead "
          "so the caveat travels with it. Unlabelled Kaggle review dumps add "
          "volume but no supervision, and volume is not the constraint here.",
)

YELP_CHI = Dataset(
    key="yelp_chi",
    name="YelpChi / YelpNYC filtered-review datasets",
    verdict="OPTIONAL",
    purpose="Real platform-filtered reviews -- the closest public proxy for "
            "genuine commercial fake reviews.",
    url="https://odds.cs.stonybrook.edu/yelpchi-dataset/",
    size="~10 MB",
    local_path="yelpchi",
    rows="~67k reviews with filtered/unfiltered labels",
    notes="STRONGEST OPTIONAL ADDITION. Labels are Yelp's own filter decisions "
          "-- noisy and not ground truth, but they are REAL commercial "
          "manipulation rather than GPT-2 text. If E2 shows bad degradation on "
          "Ott, adding this to training is the most likely fix. Costs about a "
          "day. Do it only after E2 tells you whether you need it.",
)

FLIPKART_REVIEWS = Dataset(
    key="flipkart_reviews",
    name="Flipkart product reviews (ml-hub/flipkart-reviews)",
    verdict="REQUIRED",
    purpose="The INDIAN marketplace source. Gives the India demo products a "
            "second platform, which is what f4 needs; without it every Indian "
            "product is YouTube-only and f4 is uncomputable.",
    url="https://huggingface.co/datasets/ml-hub/flipkart-reviews",
    hf_id="ml-hub/flipkart-reviews",
    size="~5 MB",
    local_path="flipkart_cache.jsonl",
    rows="40,000 total (30k train + 10k test) over 150 products; "
         "13 products map to our India set, yielding ~7.2k units",
    fields=["product_name", "product_price", "Rate", "Review", "text",
            "labels", "sentiment_code"],
    licence="Research use; scraped mirror redistributed on HuggingFace",
    notes="WHY NOT AMAZON INDIA: searched 2026-07-30, no open dataset of "
          "amazon.in review TEXT exists. `pgurazada1/amazon_india_products` is "
          "Amazon India but listings only -- no reviews, so no opinion units. "
          "The Amazon Reviews 2023 corpus is amazon.COM/US and contains none of "
          "the Indian brands. Flipkart is the other half of the Indian duopoly "
          "and structurally the same object.\n"
          "TWO FIELDS ARE ABSENT and each costs a factor. No `timestamp`: f5 "
          "skips timestamp-less units, so Flipkart contributes nothing to it "
          "(it does not corrupt f5, it is invisible to it). No author: every "
          "review gets a distinct synthetic author_hash, which is the "
          "conservative encoding of 'we do not know who wrote this'.\n"
          "It is labelled source='flipkart', NEVER 'amazon' -- the corpus is "
          "amazon.COM, and collapsing the two labels would both misreport the "
          "market and make f4 uncomputable.\n"
          "`labels`/`sentiment_code` are the uploader's own sentiment "
          "annotations. DO NOT train or evaluate on them: provenance is "
          "undocumented, and E3a already measures our sentiment model against "
          "star ratings. Use `text` and `Rate` only.\n"
          "It is a SNAPSHOT, not an API. No scraping is performed by this "
          "project -- same posture as the McAuley corpus.",
    blocks=["f4 on all India products"],
)

ALL: list[Dataset] = [
    AMAZON_REVIEWS, AMAZON_META, FLIPKART_REVIEWS, FAKE_REVIEWS, DECEPTIVE_SPAM,
    SEMEVAL_ABSA, YELP_CHI, AMAZON_BENCHMARK, KAGGLE_ALTERNATIVES,
]

BY_KEY = {d.key: d for d in ALL}
REQUIRED = [d for d in ALL if d.verdict == "REQUIRED"]


# ===========================================================================
# What still genuinely needs human labelling, and what does not
# ===========================================================================

ANNOTATION_PLAN = """
Human annotation is expensive, so spend it only where no dataset can substitute.

NOT NEEDED -- covered by existing data or free weak labels
---------------------------------------------------------
  Sentiment (~40 h saved)
      Amazon star ratings are free weak labels: 4-5 -> positive, 1-2 ->
      negative, 3 -> DISCARD (genuinely mixed, and including them poisons the
      set). Gives thousands of silver-labelled units at zero cost.
      See src/eval/weak_labels.py.
      Keep a ~100-unit hand-check ONLY to measure how far the silver labels
      themselves are off. That is 2 hours, not 40.

  Fake / genuine (~30 h saved)
      Salminen supplies 40,432 labelled rows. Never hand-label these.

  Aspect polarity (~20 h saved)
      SemEval-2014 supplies ~6,500 annotated sentences.

  Promotional language (~10 h saved)
      Bootstrap with the regex lexicon, then hand-check only the units the
      regex flags plus a random sample of those it does not. Reviewing 150
      candidates is far cheaper than labelling 300 blind.

STILL REQUIRED -- irreducible
-----------------------------
  60-product trust validation (E5)          ~25-30 hours, 3 annotators
      No public dataset rates "how trustworthy is this body of evidence",
      because that construct is this project's own contribution. Validating it
      against human judgement is the single most important experiment here, and
      it cannot be outsourced to a dataset.

      Deliberately vary selection: popular, obscure, suspicious, contradictory,
      thin-evidence. A uniform sample produces a uniform rating and a
      meaningless correlation.

  ~100-unit sentiment spot-check            ~2 hours
      Measures weak-label error, not the model.

REVISED TOTAL: about 30 hours, down from roughly 100.
"""
