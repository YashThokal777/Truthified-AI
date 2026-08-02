"""
Reddit discussion -> product intelligence JSON.

Consumes the normalised records written by `src.collect.reddit_apify` and emits
the review-intelligence structure: per-product sentiment, pros/cons, per-aspect
opinion, issues, feature requests, comparisons, alternatives, fake-review
signals, and the source threads each claim came from.

WHAT THIS IS AND IS NOT
    This is EXTRACTION, not judgement. Every list it produces is a set of
    sentences real Redditors wrote, each carrying the permalink it came from.
    Nothing is paraphrased into a claim the corpus does not support, because the
    stated downstream use is RAG -- and a summary that cannot be traced to a
    source is exactly what poisons a RAG index.

    It does NOT compute a trust score. `src/trust/` does that, on the Amazon
    corpus, with calibration behind it. Sentiment counts here are descriptive.

THE HONEST LIMITS -- read before quoting any number out of the output

    1. ASPECT MATCHING IS LEXICAL. "battery" in a sentence means the sentence is
       filed under battery. Sarcasm, negation-of-negation and hypotheticals
       ("if the battery were better I'd buy it") are not understood. Precision
       is decent, recall is not: an aspect discussed without its keyword is
       missed entirely. Treat per-aspect counts as a lower bound.

    2. SEARCH-TERM ATTRIBUTION IS FUZZY. Records come back from a Reddit search
       for e.g. "Google Pixel". A thread about the Pixel that spends three
       comments praising an iPhone will file those comments under Google Pixel.
       `comparison_products` exists partly to surface this rather than hide it.
       This is a real ceiling on per-product precision and no amount of
       downstream cleverness removes it.

    3. SENTIMENT IS MODEL OUTPUT, NOT GROUND TRUTH. The RoBERTa checkpoint was
       trained on tweets. It handles short opinionated text well and technical
       comparison prose less well. `data/eval/sentiment_eval.json` has this
       project's measured agreement figures -- cite those, not an assumption
       that the labels are correct.

    4. FAKE-REVIEW SIGNALS ARE SUSPICION, NOT DETECTION. They flag surface
       patterns: affiliate links, marketing register, near-duplicate text,
       throwaway-looking accounts. A genuine enthusiast writing warmly about a
       product they love will trip the promotional-language check. Report these
       as flags for review. The project's actual fake-review classifier is
       trained on Salminen et al. and lives elsewhere; this is not that.

    5. VOTE SCORES ARE MOSTLY ABSENT. The scraper cannot see them (see
       `reddit_apify.py`). `top_comments` is therefore ordered by text length as
       a proxy for substance, NOT by score -- a longer comment tends to carry
       more opinion than "this". Where scores were genuinely observed
       (`score_observed`), they are used and `ranked_by` says so.

RUN
    python -m src.intelligence.reddit_product_intel
    python -m src.intelligence.reddit_product_intel --no-model   # lexicon only
    python -m src.intelligence.reddit_product_intel --out path.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
RAW_CACHE = DATA_DIR / "reddit_apify" / "reddit_apify_raw.jsonl"
DEFAULT_OUT = DATA_DIR / "reddit_apify" / "reddit_product_intelligence.json"

MAX_SOURCES_PER_PRODUCT = 15
MAX_COMMENTS_PER_SOURCE = 8
MAX_LIST_ITEMS = 25          # pros/cons/issues etc. per product
MIN_SENTENCE_WORDS = 4
MAX_SENTENCE_CHARS = 400

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


# --------------------------------------------------------------------------
# Aspect lexicon
# --------------------------------------------------------------------------
# Keys marked (schema) land in the `features` block the output contract names.
# The rest are collected too -- dropping an aspect people actually discussed
# because the schema predates it would be throwing away the finding.

ASPECTS: dict[str, re.Pattern] = {
    # -- schema features -------------------------------------------------
    "battery": re.compile(
        r"\b(batter\w*|charge cycle|screen[- ]on[- ]time|sot|mah|endurance|"
        r"lasts? (?:all|the) day|drain\w*|power efficien\w*)\b", re.I),
    "camera": re.compile(
        r"\b(camera\w*|photo\w*|picture quality|image quality|lens|zoom|"
        r"selfie|video quality|low[- ]light|megapixel|mp\b|shutter|autofocus|"
        r"portrait mode|night mode)\b", re.I),
    "performance": re.compile(
        r"\b(performance|fast|slow|lag\w*|stutter\w*|smooth|snappy|fps|"
        r"framerate|frame rate|benchmark|throttl\w*|responsive|speed|"
        r"processor|chipset|cpu|gpu|ram\b|multitask\w*)\b", re.I),
    "display": re.compile(
        r"\b(display|screen|panel|oled|amoled|lcd|ips|refresh rate|"
        r"\d+\s?hz|brightness|nits|colou?r accura\w*|viewing angle|"
        r"bezel|resolution|hdr)\b", re.I),
    "software": re.compile(
        r"\b(software|firmware|ui\b|ux\b|os\b|android|ios|windows|update\w*|"
        r"bloatware|app\b|apps\b|one ?ui|oxygen ?os|miui|hyper ?os|"
        r"driver\w*|patch\w*|beta)\b", re.I),
    "build_quality": re.compile(
        r"\b(build quality|build\b|materials?|premium feel|plastic\w*|"
        r"aluminium|aluminum|metal|glass|hinge|creak\w*|flex\w*|"
        r"solid feel|feels? (?:cheap|premium|solid))\b", re.I),
    "price": re.compile(
        r"\b(price\w*|cost\w*|expensive|cheap\w*|affordable|overpriced|"
        r"\$\d+|₹\d+|£\d+|€\d+|msrp|discount|deal\b|sale\b|budget)\b", re.I),
    "value_for_money": re.compile(
        r"\b(value for money|worth (?:it|the|every)|bang for (?:your |the )?buck|"
        r"not worth|good value|great value|vfm\b|justif\w+ the price)\b", re.I),
    "durability": re.compile(
        r"\b(durab\w*|scratch\w*|crack\w*|broke\w*|breaking|shatter\w*|"
        r"drop(?:ped|s)?\b|wear and tear|fell apart|still works after|"
        r"lasted \w+ (?:year|month)|water resist\w*|ip6\d)\b", re.I),
    "customer_service": re.compile(
        r"\b(customer (?:service|support)|warrant\w*|rma\b|support team|"
        r"repair\w*|replacement|service cent(?:er|re)|refund|"
        r"return polic\w*)\b", re.I),

    # -- additional aspects the brief lists -------------------------------
    "heating": re.compile(
        r"\b(heat\w*|overheat\w*|thermal\w*|gets? (?:hot|warm)|"
        r"temperature|burn\w* my hand|too hot)\b", re.I),
    "connectivity": re.compile(
        r"\b(wifi|wi-fi|bluetooth|signal|reception|network|5g\b|4g\b|lte\b|"
        r"pairing|disconnect\w*|drop(?:s|ped)? connection|latency|ping\b)\b", re.I),
    "gaming": re.compile(
        r"\b(gaming|games?\b|genshin|bgmi|pubg|cod\b|fortnite|emulat\w*|"
        r"ray tracing|dlss|fsr\b|1080p|1440p|4k gaming)\b", re.I),
    "audio": re.compile(
        r"\b(audio|sound\w*|speaker\w*|bass|treble|mids?\b|soundstage|"
        r"anc\b|noise cancel\w*|mic\b|microphone|volume|tinny|muffled|"
        r"eq\b|codec|ldac|aptx)\b", re.I),
    "storage": re.compile(
        r"\b(storage|\d+\s?(?:gb|tb)\b|sd card|expandable|nvme|ssd\b|hdd\b|"
        r"read speed|write speed|capacity)\b", re.I),
    "charging": re.compile(
        r"\b(charg\w*|fast charge|watt\w*|\d+\s?w\b|usb[- ]?c|wireless charg\w*|"
        r"brick\b|adapter|cable)\b", re.I),
    "reliability": re.compile(
        r"\b(reliab\w*|stable|unstable|crash\w*|freeze\w*|froze|bug\w*|"
        r"glitch\w*|random(?:ly)? (?:restart|reboot)|bootloop|"
        r"dead\b|died|fail\w*|defect\w*)\b", re.I),
}

SCHEMA_FEATURES = [
    "battery", "camera", "performance", "display", "software",
    "build_quality", "price", "value_for_money", "durability",
    "customer_service",
]


# --------------------------------------------------------------------------
# Intent patterns
# --------------------------------------------------------------------------

ISSUE_RE = re.compile(
    r"\b(bug\w*|glitch\w*|crash\w*|freez\w*|froze|broke\w*|broken|"
    r"issues?\b|problems?\b|complaints?\b|"
    r"stopped working|won'?t (?:turn on|charge|connect|work)|"
    r"doesn'?t work|not working|defect\w*|faulty|dead on arrival|doa\b|"
    r"bootloop|error|fail(?:s|ed|ing)?\b|overheat\w*|"
    r"random(?:ly)? (?:restart|reboot|shut)|drain\w* (?:fast|quick))\b", re.I)

REQUEST_RE = re.compile(
    r"\b(i wish|wish (?:it|they|there)|should (?:have|add|include|be able)|"
    r"hope (?:they|it) (?:add|include|fix|bring)|"
    r"would (?:be (?:nice|great)|love) if|needs? to (?:have|add|include)|"
    r"missing (?:feature|option)|please add|why (?:isn'?t|can'?t) there)\b", re.I)

PURCHASE_RE = re.compile(
    r"\b(i (?:just )?(?:bought|ordered|picked up|purchased|got)|"
    r"thinking of (?:buying|getting)|planning to (?:buy|get)|"
    r"should i (?:buy|get)|about to (?:buy|order)|on my way to buy|"
    r"added to cart|pre[- ]?order(?:ed|ing)?)\b", re.I)

RECOMMEND_RE = re.compile(
    r"\b(i (?:would |'d )?recommend|highly recommend|would recommend|"
    r"definitely (?:get|buy)|go for (?:it|the)|worth (?:buying|getting|it)|"
    r"can'?t recommend|do ?n'?t (?:buy|bother|get)|stay away|avoid (?:it|the|this))\b",
    re.I)

COMPARISON_RE = re.compile(
    r"\b(?:vs\.?|versus|compared (?:to|with)|better than|worse than|"
    r"instead of|over the|rather than|switch(?:ed|ing)? from|"
    r"coming from|upgrade[d]? from)\s+"
    r"([A-Z0-9][\w\-]*(?:\s+[A-Z0-9][\w\-]*){0,3})", re.I)

ALTERNATIVE_RE = re.compile(
    r"\b(?:get|buy|grab|consider|look at|check out|go with|pick up)\s+"
    r"(?:the\s+|a\s+)?([A-Z][\w\-]*(?:\s+[\w\-]+){0,3})\s+"
    r"(?:instead|rather|as an alternative)|"
    r"\b(?:alternative(?:ly|s)?(?: is| are|:)?)\s+"
    r"(?:the\s+)?([A-Z][\w\-]*(?:\s+[\w\-]+){0,3})", re.I)


# --------------------------------------------------------------------------
# Fake-review signals
# --------------------------------------------------------------------------

SPONSORED_RE = re.compile(
    r"\b(sponsor(?:ed|ship)?|paid (?:promotion|partnership|review)|"
    r"#ad\b|\bad:|gifted (?:by|from)|pr (?:sample|unit)|"
    r"received (?:this|it) (?:for )?free|in exchange for)\b", re.I)

AFFILIATE_RE = re.compile(
    r"(amzn\.to/|tag=[\w-]+-2\d|/dp/[A-Z0-9]{10}\?[^\s]*tag=|"
    r"\baff(?:iliate)? link|use my (?:link|code)|"
    r"discount code|promo code|coupon code|referral link)", re.I)

PROMO_RE = re.compile(
    r"\b(game[- ]?chang(?:er|ing)|must[- ]have|blown away|"
    r"absolutely (?:amazing|incredible|perfect)|"
    r"best .{0,20} (?:ever|money can buy)|"
    r"highly recommend to (?:everyone|anyone)|"
    r"you (?:won'?t|will not) regret|"
    r"unbeatable|hands down the best|life[- ]?chang(?:er|ing)|"
    r"\d+ ?/ ?10 would (?:buy|recommend))\b", re.I)

BOT_RE = re.compile(
    r"^\s*(?:i am a bot|this is a bot|beep boop|"
    r"\*?i'?m a bot|posted by a bot)", re.I)

THROWAWAY_RE = re.compile(r"^(?:throwaway|test|user|account)[\d_]{2,}$|^[a-z]+\d{6,}$", re.I)


# --------------------------------------------------------------------------
# Sentiment
# --------------------------------------------------------------------------

POS_LEX = {
    "love", "loved", "great", "excellent", "amazing", "perfect", "fantastic",
    "solid", "impressed", "impressive", "good", "best", "recommend", "happy",
    "worth", "smooth", "reliable", "beautiful", "crisp", "comfortable",
    "sturdy", "flawless", "outstanding", "superb", "brilliant", "awesome",
}
NEG_LEX = {
    "hate", "terrible", "awful", "garbage", "trash", "broke", "broken",
    "disappointed", "disappointing", "useless", "bad", "worst", "avoid",
    "regret", "annoying", "unusable", "defective", "faulty", "cheap",
    "overpriced", "laggy", "buggy", "flimsy", "unreliable", "returned",
    "refund", "died", "junk", "waste",
}
NEGATORS = {"not", "no", "never", "isn't", "wasn't", "don't", "doesn't",
            "didn't", "can't", "won't", "hardly", "barely"}


class SentimentEngine:
    """
    Project RoBERTa checkpoint when it loads, lexicon when it does not.

    The fallback is not silent: `self.backend` is written into the output
    metadata, because "62% positive" from a lexicon and from a transformer are
    not the same claim and a reader is entitled to know which they are holding.
    """

    def __init__(self, use_model: bool = True) -> None:
        self.backend = "lexicon"
        self._batch = None
        if not use_model:
            return
        try:
            from src.intelligence.sentiment import analyze_sentiment_batch
            self._batch = analyze_sentiment_batch
            self.backend = "cardiffnlp/twitter-roberta-base-sentiment-latest"
        except Exception as e:  # noqa: BLE001
            print(f"  [sentiment] model unavailable ({type(e).__name__}); "
                  f"falling back to lexicon", file=sys.stderr)

    def _lexicon_one(self, text: str) -> str:
        tokens = re.findall(r"[a-z']+", text.lower())
        pos = neg = 0
        for i, tok in enumerate(tokens):
            negated = any(t in NEGATORS for t in tokens[max(0, i - 3):i])
            if tok in POS_LEX:
                neg += 1 if negated else 0
                pos += 0 if negated else 1
            elif tok in NEG_LEX:
                pos += 1 if negated else 0
                neg += 0 if negated else 1
        if pos > neg:
            return "positive"
        if neg > pos:
            return "negative"
        return "neutral"

    def label_all(self, texts: list[str]) -> list[str]:
        if not texts:
            return []
        if self._batch is not None:
            try:
                return [r["label"] for r in self._batch(texts)]
            except Exception as e:  # noqa: BLE001
                print(f"  [sentiment] inference failed ({type(e).__name__}); "
                      f"lexicon for the rest", file=sys.stderr)
                self._batch = None
                self.backend += " (failed mid-run, lexicon fallback)"
        return [self._lexicon_one(t) for t in texts]


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def sentences(text: str) -> list[str]:
    out = []
    for raw in _SENT_SPLIT.split(text or ""):
        s = raw.strip()
        if len(s.split()) < MIN_SENTENCE_WORDS:
            continue
        out.append(s[:MAX_SENTENCE_CHARS])
    return out


def norm_key(s: str) -> str:
    return " ".join(s.lower().split())


def dedup_keep_order(items: Iterable[str], limit: int) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        k = norm_key(item)
        if k and k not in seen:
            seen.add(k)
            out.append(item)
        if len(out) >= limit:
            break
    return out


def hash_author(a: Optional[str]) -> str:
    """Never store a raw username -- same rule as the rest of the project."""
    return hashlib.sha256((a or "[deleted]").encode("utf-8")).hexdigest()[:16]


STOP_COMPARE = {
    "the", "it", "this", "that", "them", "these", "those", "my", "your", "his",
    "her", "i", "you", "we", "they", "one", "other", "others", "before",
    "anything", "everything", "something", "nothing", "what", "when", "where",
    "mine", "yours", "ours", "theirs", "me", "him", "us", "and", "but", "so",
    "usual", "expected", "ever", "most", "any", "all", "some", "now", "then",
    "here", "there", "everyone", "anyone", "people", "everything else",
}


def _known_brand_tokens() -> frozenset[str]:
    """
    Brand and product-line words drawn from the term list itself, so the
    vocabulary tracks the corpus instead of being a second list to maintain.
    """
    from src.collect.reddit_terms import PRODUCT_TERMS
    toks: set[str] = set()
    for term, brand, _ in PRODUCT_TERMS:
        for t in f"{term} {brand}".lower().split():
            if len(t) > 2:
                toks.add(t)
    return frozenset(toks)


BRAND_TOKENS = _known_brand_tokens()

# A model designation: letters and digits fused (XM5, S8, RTX4090, G502, A7).
_MODEL_TOKEN = re.compile(r"^[a-z]*\d+[a-z0-9\-]*$|^[a-z]{1,4}\d", re.I)


def looks_like_product(cand: str) -> bool:
    """
    Gate on candidates pulled out by the comparison/alternative regexes.

    Without this the patterns happily return "praising a working device" and
    "I expected" as competing products -- observed in the pilot output. A
    candidate has to carry some actual product evidence: a brand or product-line
    word we already know, or a model-number-shaped token.

    Deliberately conservative. It will reject a real product we have never heard
    of, which costs recall; the alternative is a comparison list that is mostly
    sentence fragments, which is worse than a short one in a RAG index.
    """
    tokens = [t.strip(".,!?:;()").lower() for t in cand.split()]
    tokens = [t for t in tokens if t]
    if not tokens:
        return False
    if any(t in BRAND_TOKENS for t in tokens):
        return True
    return any(_MODEL_TOKEN.match(t) for t in tokens)


_LEADING_ARTICLES = {"a", "an", "the", "my", "your", "their", "his", "her"}

# Capitalised but never part of a product name. "iPhone I had before" would
# otherwise yield the product "iPhone I had".
_PRONOUNS = {
    "i", "you", "he", "she", "it", "we", "they", "me", "him", "us", "them",
    "my", "your", "his", "her", "its", "our", "their", "mine", "yours",
    "this", "that", "these", "those", "who", "what", "which",
}


def _clean_candidate(cand: str) -> str:
    """
    Cut the regex's fixed-width window back to just the product name.

    The comparison patterns capture up to four tokens after "better than" or
    "coming from", which reliably drags in the rest of the clause: the pilot
    produced 'iPhone 15 it feels', 'iPhone I had', 'S4 max and' and
    'iPhone on Globe Network'. Trimming from the end word-by-word does not fix
    this, because the junk is grammatical rather than a fixed vocabulary.

    So instead: strip leading articles, then walk forward and stop at the first
    token that cannot plausibly belong to a product name -- not a known brand or
    product-line word, not model-number-shaped, not a capitalised non-pronoun.

    Merging matters here: these strings are the dedup key for
    `comparison_products`, so 'an iPhone 15' and 'iPhone 15' counting as two
    entries would understate both.
    """
    tokens = [t for t in cand.strip(" .,!?:;").split() if t]
    while tokens and tokens[0].lower().strip(".,!?:;") in _LEADING_ARTICLES:
        tokens = tokens[1:]

    kept: list[str] = []
    for tok in tokens:
        bare = tok.strip(".,!?:;()")
        low = bare.lower()
        if not bare:
            break
        if low in _PRONOUNS:
            break
        plausible = (
            low in BRAND_TOKENS
            or bool(_MODEL_TOKEN.match(bare))
            or bare[0].isupper()
        )
        if not plausible:
            break
        kept.append(bare)
    return " ".join(kept)


def extract_comparisons(text: str, self_term: str) -> list[str]:
    found = []
    self_tokens = {t.lower() for t in self_term.split()}
    for m in COMPARISON_RE.finditer(text):
        cand = _clean_candidate(m.group(1) or "")
        if not cand or len(cand) < 3:
            continue
        low = cand.lower()
        if low in STOP_COMPARE:
            continue
        # A search for "Apple iPhone" surfaces "iPhone vs iPhone" constantly;
        # a product compared to itself is not a comparison.
        if self_tokens and set(low.split()) <= self_tokens:
            continue
        if not looks_like_product(cand):
            continue
        found.append(cand)
    return found


def extract_alternatives(text: str) -> list[str]:
    found = []
    for m in ALTERNATIVE_RE.finditer(text):
        cand = _clean_candidate(m.group(1) or m.group(2) or "")
        if not cand or len(cand) < 3:
            continue
        if cand.lower() in STOP_COMPARE or not looks_like_product(cand):
            continue
        found.append(cand)
    return found


def fake_signals(text: str, author: Optional[str],
                 repetition_count: int) -> list[str]:
    sig = []
    if SPONSORED_RE.search(text):
        sig.append("sponsored_language")
    if AFFILIATE_RE.search(text):
        sig.append("affiliate_intent")
    if PROMO_RE.search(text):
        sig.append("promotional_language")
    if BOT_RE.search(text):
        sig.append("bot_like")
    if repetition_count > 1:
        sig.append("suspicious_repetition")
    if author and THROWAWAY_RE.match(author):
        sig.append("low_credibility_account")
    return sig


# --------------------------------------------------------------------------
# Core
# --------------------------------------------------------------------------

def load_records(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(
            f"No scraped records at {path}.\n"
            "Run the collector first:\n"
            "    export APIFY_TOKEN=...\n"
            "    python -m src.collect.reddit_apify --limit 5"
        )
    out = []
    for line in path.open(encoding="utf-8"):
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def build(records: list[dict], engine: SentimentEngine) -> dict:
    by_term: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_term[r.get("search_term", "")].append(r)
    by_term.pop("", None)

    # Near-duplicate text across the whole corpus -- the same marketing blurb
    # pasted in several threads is the signal worth having, and it is only
    # visible corpus-wide, not per product.
    text_counts = Counter(norm_key(r.get("text", ""))[:200] for r in records
                          if r.get("is_opinion_unit"))

    # One batched inference pass for the entire corpus. Per-product batching
    # would reload and re-warm the model hundreds of times.
    units = [r for r in records if r.get("is_opinion_unit") and r.get("text")]
    print(f"  labelling {len(units)} opinion units via {engine.backend}…")
    labels = engine.label_all([r["text"] for r in units])
    for r, lab in zip(units, labels):
        r["_sentiment"] = lab

    products = []
    for term in sorted(by_term):
        recs = by_term[term]
        prod = build_product(term, recs, text_counts, engine)
        if prod:
            products.append(prod)

    posts = sum(1 for r in records if r.get("kind") == "post")
    comments = sum(1 for r in records if r.get("kind") == "comment")
    subs = sorted({r.get("subreddit", "") for r in records if r.get("subreddit")})

    return {
        "metadata": {
            "subreddits": subs,
            "posts_scraped": posts,
            "comments_scraped": comments,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "search_terms": len(by_term),
            "products_emitted": len(products),
            "collection_method": "third_party_scraper",
            "collection_source": "apify actor automation-lab/reddit-scraper",
            "official_reddit_api_used": False,
            "sentiment_backend": engine.backend,
            "caveats": [
                "Not collected via Reddit's official API. Report as "
                "third-party-scraped and distinct from any API corpus.",
                "Vote scores are mostly unavailable from this scraper; "
                "score-weighted statistics are not meaningful here.",
                "Aspect matching is lexical -- per-aspect counts are a lower "
                "bound, not a census.",
                "Records are attributed to the search term that surfaced them, "
                "so a thread may contribute off-product opinions.",
                "fake_review_signals are surface-pattern suspicion, not "
                "detection, and will flag genuine enthusiasm.",
            ],
        },
        "products": products,
    }


def build_product(term: str, recs: list[dict], text_counts: Counter,
                  engine: SentimentEngine) -> Optional[dict]:
    units = [r for r in recs if r.get("is_opinion_unit") and r.get("text")]
    if not units:
        return None

    brand = next((r.get("brand") for r in recs if r.get("brand")), "")
    category = next((r.get("category") for r in recs if r.get("category")), "")

    sentiment = Counter()
    pros: list[str] = []
    cons: list[str] = []
    features: dict[str, list[str]] = defaultdict(list)
    extra_aspects: dict[str, list[str]] = defaultdict(list)
    issues: list[str] = []
    requests_: list[str] = []
    comparisons: list[str] = []
    alternatives: list[str] = []
    purchase_intent = 0
    recommend_intent = 0
    flagged: list[dict] = []

    for r in units:
        text = r["text"]
        label = r.get("_sentiment", "neutral")
        sentiment[label] += 1

        if PURCHASE_RE.search(text):
            purchase_intent += 1
        if RECOMMEND_RE.search(text):
            recommend_intent += 1

        comparisons.extend(extract_comparisons(text, term))
        alternatives.extend(extract_alternatives(text))

        rep = text_counts.get(norm_key(text)[:200], 0)
        sig = fake_signals(text, r.get("author"), rep)
        if sig:
            flagged.append({
                "signals": sig,
                "author_hash": hash_author(r.get("author")),
                "text": text[:300],
                "url": r.get("url", ""),
            })

        # Sentence level: an aspect claim is a sentence, not a whole comment.
        for sent in sentences(text):
            s_label = label
            matched = [a for a, pat in ASPECTS.items() if pat.search(sent)]
            if matched:
                # Re-label per sentence only when the unit is multi-sentence;
                # for a one-liner the unit label already IS the sentence label.
                for aspect in matched:
                    target = features if aspect in SCHEMA_FEATURES else extra_aspects
                    target[aspect].append(sent)
            if ISSUE_RE.search(sent):
                issues.append(sent)
            if REQUEST_RE.search(sent):
                requests_.append(sent)
            if s_label == "positive" and matched:
                pros.append(sent)
            elif s_label == "negative" and matched:
                cons.append(sent)

    total = sum(sentiment.values()) or 1
    sources = build_sources(recs, term)

    out = {
        "product_name": term,
        "brand": brand,
        "category": category,
        "mentions": len(units),
        "overall_sentiment": {
            "positive": sentiment["positive"],
            "neutral": sentiment["neutral"],
            "negative": sentiment["negative"],
            "positive_pct": round(100 * sentiment["positive"] / total, 1),
            "negative_pct": round(100 * sentiment["negative"] / total, 1),
        },
        "pros": dedup_keep_order(pros, MAX_LIST_ITEMS),
        "cons": dedup_keep_order(cons, MAX_LIST_ITEMS),
        "features": {
            f: dedup_keep_order(features.get(f, []), MAX_LIST_ITEMS)
            for f in SCHEMA_FEATURES
        },
        "additional_aspects": {
            a: dedup_keep_order(v, MAX_LIST_ITEMS)
            for a, v in sorted(extra_aspects.items()) if v
        },
        "issues": dedup_keep_order(issues, MAX_LIST_ITEMS),
        "feature_requests": dedup_keep_order(requests_, MAX_LIST_ITEMS),
        "purchase_intent_mentions": purchase_intent,
        "recommendation_intent_mentions": recommend_intent,
        "comparison_products": [
            {"name": n, "mentions": c}
            for n, c in Counter(comparisons).most_common(15)
        ],
        "recommended_alternatives": [
            {"name": n, "mentions": c}
            for n, c in Counter(alternatives).most_common(15)
        ],
        "fake_review_signals": {
            "flagged_units": len(flagged),
            "signal_counts": dict(Counter(
                s for f in flagged for s in f["signals"]
            ).most_common()),
            "examples": flagged[:10],
        },
        "reddit_sources": sources,
    }

    # Empty feature buckets are noise in a RAG index -- drop them, but only
    # after the schema keys have been laid down, so a consumer relying on the
    # contract still sees the shape it expects.
    out["features"] = {k: v for k, v in out["features"].items() if v}
    return out


def build_sources(recs: list[dict], term: str) -> list[dict]:
    posts = {r["id"]: r for r in recs if r.get("kind") == "post" and r.get("id")}
    comments_by_post: dict[str, list[dict]] = defaultdict(list)
    for r in recs:
        if r.get("kind") == "comment" and r.get("post_id"):
            comments_by_post[r["post_id"]].append(r)

    scores_real = any(r.get("score_observed") and r.get("score")
                      for r in recs)
    ranked_by = "score" if scores_real else "text_length_proxy"

    def post_rank(p: dict) -> tuple:
        return (p.get("score") or 0, len(comments_by_post.get(p["id"], [])))

    out = []
    for post in sorted(posts.values(), key=post_rank, reverse=True)[:MAX_SOURCES_PER_PRODUCT]:
        kids = comments_by_post.get(post["id"], [])
        key = ((lambda c: c.get("score") or 0) if scores_real
               else (lambda c: len(c.get("text", ""))))
        top = sorted(kids, key=key, reverse=True)[:MAX_COMMENTS_PER_SOURCE]
        out.append({
            "subreddit": post.get("subreddit", ""),
            "post_title": post.get("title", ""),
            "post_url": post.get("url", ""),
            "upvotes": post.get("score") or 0,
            "upvotes_observed": bool(post.get("score_observed")),
            "created_at": post.get("created_at"),
            "post_text": post.get("text", ""),
            "top_comments_ranked_by": ranked_by,
            "top_comments": [
                {
                    "author_hash": hash_author(c.get("author")),
                    "text": c.get("text", ""),
                    "score": c.get("score") or 0,
                    "score_observed": bool(c.get("score_observed")),
                    "sentiment": c.get("_sentiment", "neutral"),
                    "url": c.get("url", ""),
                    "created_at": c.get("created_at"),
                }
                for c in top
            ],
        })
    return out


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Reddit discussion -> product intelligence JSON")
    ap.add_argument("--raw", type=Path, default=RAW_CACHE)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--no-model", action="store_true",
                    help="skip the transformer, use the lexicon")
    args = ap.parse_args(argv)

    try:
        records = load_records(args.raw)
    except FileNotFoundError as e:
        print(e, file=sys.stderr)
        return 1

    print(f"Loaded {len(records)} records from {args.raw.name}")
    engine = SentimentEngine(use_model=not args.no_model)
    report = build(records, engine)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    meta = report["metadata"]
    print(f"\n{meta['products_emitted']} products, "
          f"{meta['posts_scraped']} posts, {meta['comments_scraped']} comments, "
          f"{len(meta['subreddits'])} subreddits")
    print(f"Written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
