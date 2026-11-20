"""
The evidence assistant: answers grounded ONLY in units that passed the
authenticity filter (FR29-FR32).

THE ONE REQUIREMENT THAT MATTERS IS THE HARD PRE-FILTER (FR30)
    Exclusion happens in code, BEFORE similarity is computed, and a unit that
    fails it is never in the candidate set at all. It is not a prompt
    instruction, not a re-ranking penalty, and not a post-hoc drop.

    The distinction is the whole point of the requirement. A model told "please
    ignore suspicious reviews" will sometimes not, and the failure is invisible
    in the output. A unit that was never retrieved cannot be cited, and
    `tests/test_rag_filter.py` can assert that mechanically -- which is why the
    SRS's definition of done names that test file specifically.

    Note the threshold is TAU_RET (0.30), NOT TAU_FAB (0.50). constants.py
    explains why they differ: in scoring, wrongly excluding a real opinion is
    the expensive error; in retrieval, letting a fabricated one into a
    generated claim is. Retrieval is deliberately the stricter of the two.

CHROMADB IS THE STORE (FR29), WITH PRECOMPUTED EMBEDDINGS
    Units are indexed in ChromaDB carrying their authenticity metadata, and the
    metadata filter is ChromaDB's own `where` clause -- which is literally what
    FR30 describes.

    THE EMBEDDINGS ARE COMPUTED HERE, NOT BY CHROMADB, AND THAT IS DELIBERATE.
    Chroma's default embedder downloads an 80 MB ONNX model on first use. On
    this machine that ran at ~250 kB/s and timed out twice. A first-run network
    download sitting inside the demo path is exactly the dependency that fails
    in front of a panel, so vectors are supplied via `embeddings=` instead.

    They are HASHED TF-IDF: term frequencies weighted by inverse document
    frequency, hashed into a fixed 512-dimensional space and L2-normalised, so
    Chroma's cosine distance is the cosine similarity we want. The lexical
    choice follows the same argument matcher.py and language.py make -- on short
    review text the informative differences are lexical ("battery", "bass",
    "screen"), and retrieval only has to be roughly right because every result
    is shown to the reader with its own text.

    If sentence embeddings are ever wanted, only `_embed` changes.

THE ANSWER: TEMPLATE BY DEFAULT, GENERATED WHEN A KEY IS CONFIGURED
    Retrieval -- the testable half, and the half the definition of done names
    -- never changes: `retrieve()` below is the same hard pre-filter plus
    similarity search regardless of whether a model is available. What
    `answer()` does with the passages it gets back does change: with no
    GEMINI_API_KEY configured, the "answer" is assembled from the factor
    breakdown plus the retrieved units, so every sentence is traceable to a
    number or a quoted unit by construction. With a key configured, those
    SAME already-filtered passages are handed to Gemini to write a real
    answer from -- generation is strictly additive on top of retrieval, never
    a second path that could see anything the filter excluded, and an
    abstained question is never sent to the model at all (there is nothing
    grounded to generate from). See `_try_generate` below.
"""

from __future__ import annotations

import hashlib
import math
import re
import uuid
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

from src.trust.constants import TAU_PROMO, TAU_RET

# Below this cosine the passage is not about the question. Abstention (FR31) is
# a real answer: "the evidence does not address that" beats a confident
# paragraph assembled from the three least-irrelevant reviews.
MIN_SIMILARITY = 0.05
MIN_PASSAGES = 1

_TOKEN = re.compile(r"[a-z0-9']+")

# FUNCTION WORDS, dropped before scoring.
#
# NOT src.resolve.matcher._STOPWORDS, and the difference matters. That list is
# built for product TITLES and strips words like "wireless", "quality" and
# "premium" as uninformative there -- but in a review query those are exactly
# what the user is asking about. Two different jobs, two different lists.
#
# Needed because IDF cannot do this job on a small index: a product with one
# retrievable unit gives every term idf = 1.0, so "is" and "the" carry the same
# weight as "battery", and a query about cameras matched a review about cables
# at similarity 0.35. On the full corpus IDF would handle it; per-product
# indexes are small by construction, so the stopwords are load-bearing.
_FUNCTION_WORDS = frozenset("""
a an the this that these those i me my we our you your it its is am are was
were be been being do does did doing have has had having will would shall
should can could may might must of in on at to for from by with about into
over after before between under above and or but if then than so as not no
there here what which who whom how why when where all any both each more most
other some such only own same too very just also
""".split())


def tokenise(text: str) -> list[str]:
    return [t for t in _TOKEN.findall((text or "").lower())
            if t not in _FUNCTION_WORDS]


@dataclass(frozen=True)
class Passage:
    """A retrieved unit and why it was returned."""
    unit_id: str
    text: str
    source: str
    similarity: float
    fabrication_prob: Optional[float]
    timestamp: Optional[str]
    # How it was found: "keyword" (query(), verbatim term overlap),
    # "semantic" (query_semantic(), sentence-embedding similarity) or
    # "sentiment" (query_by_sentiment()). Shown so a reader can tell a
    # paraphrase match from a word match.
    match: str = "keyword"


def is_retrievable(unit) -> bool:
    """
    THE HARD PRE-FILTER (FR30). Applied before similarity, never after.

    A unit is retrievable only if nothing known about it disqualifies it:
      - fabrication probability at or above TAU_RET  -> excluded
      - promotional above TAU_PROMO                  -> excluded, disclosed or not
      - declared sponsored video                     -> excluded

    Units with NO fabrication estimate are ADMITTED, matching
    factors.credible_subset: absence of evidence of fabrication is not evidence
    of fabrication. f1 is live (src/intelligence/heuristic_fabrication.py), but
    label-free by design: a unit that no signal touches gets phi = None rather
    than a guessed-clean score, so None is still the common case even with f1
    on, and this clause still carries real weight on live data -- which is
    exactly why the promotional and sponsorship clauses matter too, and why the
    test suite exercises the phi path with explicit values rather than relying
    on which units happen to trip a signal on any given live corpus.
    """
    phi = getattr(unit, "fabrication_prob", None)
    if phi is not None and phi >= TAU_RET:
        return False
    promo = getattr(unit, "promo_prob", None)
    if promo is not None and promo > TAU_PROMO:
        return False
    if getattr(unit, "video_sponsored", None) is True:
        # DISCLOSURE EARNS ADMISSION, and only for the creator's own words.
        #
        # A sponsored creator who SAYS SO is giving the reader exactly what
        # they need to discount the review themselves, and answering "what did
        # reviewers say about the battery" by silently withholding the one
        # detailed review that exists serves nobody. It is admitted at a
        # reduced weight (constants.LAMBDA_TRANSCRIPT_DISCLOSED) and must be
        # surfaced with its disclosure quote attached -- sponsored is not fake,
        # but it is not free of interest either.
        #
        # An UNDISCLOSED sponsored transcript stays excluded: the creator was
        # paid and chose not to say so, which is the case the reader cannot
        # discount for themselves.
        #
        # Comments are unaffected. A viewer under a sponsored video disclosed
        # nothing and is not the sponsored party -- what is compromised there
        # is the sampling frame, which is f3's job, not retrieval's (see
        # sponsorship.py's own docstring on that distinction).
        if (getattr(unit, "source", None) == "youtube_transcript"
                and getattr(unit, "sponsorship_disclosure", None)):
            return True
        return False
    return True


EMBED_DIM = 512

# ONE Chroma client for the process, created on first use, and collection
# deletion DEFERRED until no index is live.
#
# THE LEAK. Until 2026-09-09 this module called chromadb.EphemeralClient() per
# EvidenceIndex and never dropped the collection, and retrieve() builds an
# EvidenceIndex per question. Collections accumulated for the life of the
# process: a full evaluation run passed 2.4 GB and slowed as it went, and
# src/api/main.py reaches the same path once per question asked of the
# deployed assistant, so it grew with traffic there too.
#
# WHY DELETION IS DEFERRED RATHER THAN IMMEDIATE. Deleting a collection while
# another one is live corrupts chromadb 1.5.9: a later query on the collection
# that was never touched fails with
#
#     InternalError: Error executing plan: Internal error: Error finding id
#
# It does not reproduce on two small collections, only once enough of them
# have been created, which is why an immediate delete looked correct at first.
# Queueing the name and draining only when the live count is zero means a
# delete can never run while a query might be in flight. Production is
# unaffected either way -- retrieve() holds exactly one index, so the count
# reaches zero at its close() and the collection goes at once.
_CHROMA_CLIENT = None
_LIVE_INDEXES = 0
_PENDING_DROPS: list = []


def _client():
    global _CHROMA_CLIENT
    if _CHROMA_CLIENT is None:
        import chromadb

        _CHROMA_CLIENT = chromadb.EphemeralClient()
    return _CHROMA_CLIENT


def _drain_pending() -> None:
    """
    Drop every queued collection. Only safe to call with no index live, which
    is the caller's responsibility and is why this is not called from __del__.
    """
    global _PENDING_DROPS
    if not _PENDING_DROPS or _CHROMA_CLIENT is None:
        return
    names, _PENDING_DROPS = _PENDING_DROPS, []
    for name in names:
        try:
            _CHROMA_CLIENT.delete_collection(name)
        except Exception:  # noqa: BLE001
            # A collection we cannot drop is a leak, not a failed answer.
            pass



class EvidenceIndex:
    """
    A ChromaDB collection over the retrievable units of one product.

    EXCLUDED UNITS ARE NEVER ADDED TO THE COLLECTION. They are not stored with a
    flag and filtered at query time -- they are absent, so no code path can
    reach them and a later change to ranking cannot resurrect one. Authenticity
    metadata IS stored on the units that are indexed, and the `where` clause is
    applied at query time as well, so the filter holds under both readings of
    FR30.
    """

    def __init__(self, units: Sequence, exclude_reasons: Optional[dict] = None):
        self.units = [u for u in units if is_retrievable(u)]
        self.n_excluded = len(units) - len(self.units)
        self._docs = [tokenise(getattr(u, "text", "")) for u in self.units]

        df: dict[str, int] = {}
        for doc in self._docs:
            for term in set(doc):
                df[term] = df.get(term, 0) + 1
        n = max(len(self._docs), 1)
        self._idf = {t: math.log((n + 1) / (c + 1)) + 1.0 for t, c in df.items()}

        global _LIVE_INDEXES
        self._col = None
        self._col_name = None
        self._closed = False
        if _LIVE_INDEXES == 0:
            _drain_pending()
        _LIVE_INDEXES += 1
        if not self.units:
            return
        try:
            client = _client()
            self._col_name = "evidence_" + uuid.uuid4().hex[:16]
            self._col = client.create_collection(
                name=self._col_name,
                metadata={"hnsw:space": "cosine"})
            self._col.add(
                ids=[str(i) for i in range(len(self.units))],
                embeddings=[self._embed(d) for d in self._docs],
                documents=[getattr(u, "text", "") for u in self.units],
                metadatas=[{
                    "source": str(getattr(u, "source", "")),
                    "retrievable": True,
                    "fabrication_prob": float(getattr(u, "fabrication_prob", None) or -1.0),
                    "video_sponsored": bool(getattr(u, "video_sponsored", False)),
                } for u in self.units])
        except Exception:  # noqa: BLE001
            # Chroma unavailable or misbehaving: fall back to in-process cosine.
            # Retrieval quality degrading is acceptable; the FILTER degrading is
            # not, and it was already applied above.
            self._col = None
            self._col_name = None

    def close(self) -> None:
        """
        Release this index: queue its collection for deletion and stop using it.

        NOT optional housekeeping. One EvidenceIndex is built per question and
        a collection left behind keeps its segments alive for the life of the
        process. See the comment on _PENDING_DROPS for the measurement and for
        why the actual delete waits until no index is live.

        Safe to call twice, and safe on an index that never got a collection.
        """
        global _LIVE_INDEXES
        if self._closed:
            return
        self._closed = True
        _LIVE_INDEXES = max(0, _LIVE_INDEXES - 1)
        if self._col_name is not None:
            _PENDING_DROPS.append(self._col_name)
        self._col_name = None
        self._col = None
        if _LIVE_INDEXES == 0:
            _drain_pending()

    def __del__(self):
        # Backstop for a caller that does not use the context manager. It only
        # ever QUEUES: __del__ runs at arbitrary points, including inside
        # another chromadb call, and deleting a collection there is exactly the
        # corruption _PENDING_DROPS exists to avoid. The queue is drained by
        # the next close() or __init__ that finds nothing live.
        global _LIVE_INDEXES
        try:
            if getattr(self, "_closed", True):
                return
            self._closed = True
            _LIVE_INDEXES = max(0, _LIVE_INDEXES - 1)
            if getattr(self, "_col_name", None) is not None:
                _PENDING_DROPS.append(self._col_name)
            self._col_name = None
            self._col = None
        except Exception:  # noqa: BLE001
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def _embed(self, doc: Sequence[str]) -> list:
        """Hashed TF-IDF, L2-normalised, so cosine distance is cosine similarity."""
        vec = [0.0] * EMBED_DIM
        tf: dict[str, float] = {}
        for term in doc:
            tf[term] = tf.get(term, 0.0) + 1.0
        for term, c in tf.items():
            w = (1.0 + math.log(c)) * self._idf.get(term, 1.0)
            # blake2b, not hash(): Python's hash is salted per process, so the
            # same text would embed differently across runs and NFR2 requires
            # identical evidence to reproduce identical output.
            h = int(hashlib.blake2b(term.encode("utf-8"), digest_size=4).hexdigest(), 16)
            vec[h % EMBED_DIM] += w
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def query(self, text: str, k: int = 5,
              min_similarity: float = MIN_SIMILARITY) -> list[Passage]:
        doc = tokenise(text)
        if not doc or not self.units:
            return []
        qvec = self._embed(doc)
        qterms = set(doc)

        scored = []
        if self._col is not None:
            res = self._col.query(
                query_embeddings=[qvec],
                n_results=min(max(k * 3, k), len(self.units)),
                # FR30 in Chroma's own terms. Redundant with the
                # construction-time exclusion by design: the filter should hold
                # even if someone later indexes everything.
                where={"retrievable": True})
            for idx, dist in zip(res["ids"][0], res["distances"][0]):
                i = int(idx)
                scored.append((1.0 - float(dist), self.units[i], self._docs[i]))
        else:
            for u, d in zip(self.units, self._docs):
                v = self._embed(d)
                scored.append((sum(a * b for a, b in zip(qvec, v)), u, d))

        # LEXICAL COROBORATION, not cosine alone. EMBED_DIM is 512 -- a sparse
        # query (one or two terms) occupies very few of those buckets, and a
        # totally unrelated document can collide into the SAME bucket via one
        # of ITS terms and score a high cosine with zero real relevance.
        # Verified live: the query "xyzabc123" (not a real word) scored a
        # PERFECT 1.0 against "very satisfied for me", and "hi" outranked a
        # unit that literally contains the word "hi" with an unrelated one.
        # Requiring at least one query token to appear verbatim in the
        # passage is a guarantee cosine cannot make and real overlap always
        # can; every genuine match already observed on this corpus clears it,
        # so this filters collision artefacts, not real answers.
        scored = [(sim, u) for sim, u, d in scored
                  if sim >= min_similarity and qterms & set(d)]
        scored.sort(key=lambda p: -p[0])
        out = []
        for sim, u in scored[:k]:
            ts = getattr(u, "timestamp", None)
            out.append(Passage(
                unit_id=getattr(u, "source_url", None) or f"{u.source}:{u.author_hash[:12]}",
                text=u.text, source=u.source, similarity=round(sim, 4),
                fabrication_prob=getattr(u, "fabrication_prob", None),
                timestamp=ts.isoformat() if ts is not None else None))
        return out

    def query_by_sentiment(self, text: str, label: str, k: int = 5) -> list[Passage]:
        """
        Fallback for `retrieve()` below: units already scored `label` by
        sentiment.py's own pipeline, ranked by cosine similarity to `text`
        for ORDER only -- NOT gated by query()'s lexical-corroboration
        requirement (every query token must appear verbatim in the
        passage).

        Exists because that gate, correctly, makes "what do people complain
        about" abstain against a unit reading "the battery drains within a
        day" -- neither "complain" nor "about" appears in it, so query()
        cannot tell that passage from an unrelated one sharing no real
        content. But this project already computed a real, honest answer
        to "which units are negative": sentiment_label. This is not a
        second, looser retrieval path standing beside the first -- see
        retrieve()'s docstring for the one restriction that keeps it from
        being that.
        """
        doc = tokenise(text)
        qvec = self._embed(doc) if doc else None
        scored = []
        for u, d in zip(self.units, self._docs):
            if getattr(u, "sentiment_label", None) != label:
                continue
            sim = sum(a * b for a, b in zip(qvec, self._embed(d))) if qvec else 0.0
            scored.append((sim, u))
        scored.sort(key=lambda p: -p[0])
        out = []
        for sim, u in scored[:k]:
            ts = getattr(u, "timestamp", None)
            out.append(Passage(
                unit_id=getattr(u, "source_url", None) or f"{u.source}:{u.author_hash[:12]}",
                text=u.text, source=u.source, similarity=round(sim, 4),
                fabrication_prob=getattr(u, "fabrication_prob", None),
                timestamp=ts.isoformat() if ts is not None else None,
                match="sentiment"))
        return out

    def query_semantic(self, text: str, k: int = 5, embed=None,
                       exclude_texts: frozenset = frozenset(),
                       min_similarity: Optional[float] = None) -> list[Passage]:
        """
        Sentence-embedding retrieval (src/intelligence/embeddings.py) over the
        SAME already-filtered units: self.units never contains an excluded
        unit, so FR30 holds here exactly as it does for query().

        Finds paraphrases the lexical path cannot: "how long does the
        backup last" against "battery dies by evening". Returns [] when no
        embedder is available -- the lexical path is then the only one, as
        before this method existed.

        The bar is a fixed cosine (DENSE_MIN_SIMILARITY), not "top k
        whatever": a bare top-k always returns something, which is the
        confident-paragraph-from-irrelevant-reviews failure FR31 exists to
        prevent.
        """
        embed = embed if embed is not None else _default_embed
        if not (text or "").strip() or not self.units:
            return []
        bar = DENSE_MIN_SIMILARITY if min_similarity is None else min_similarity
        texts = [getattr(u, "text", "") or "" for u in self.units]
        try:
            qvec = embed([text], "query")
            if not qvec:
                return []
            pvecs = _embed_passages(texts, embed)
        except Exception:  # noqa: BLE001 -- semantic path is optional
            return []
        if pvecs is None:
            return []
        q = qvec[0]
        scored = []
        for u, t, v in zip(self.units, texts, pvecs):
            if t in exclude_texts:
                continue
            sim = sum(a * b for a, b in zip(q, v))
            if sim >= bar:
                scored.append((sim, u))
        scored.sort(key=lambda p: -p[0])
        out = []
        for sim, u in scored[:k]:
            ts = getattr(u, "timestamp", None)
            out.append(Passage(
                unit_id=getattr(u, "source_url", None) or f"{u.source}:{u.author_hash[:12]}",
                text=u.text, source=u.source, similarity=round(sim, 4),
                fabrication_prob=getattr(u, "fabrication_prob", None),
                timestamp=ts.isoformat() if ts is not None else None,
                match="semantic"))
        return out


# Chosen on 18 hand-labelled question/review pairs with
# paraphrase-multilingual-MiniLM-L12-v2 (embeddings.py): related pairs
# 0.27-0.86 (7 of 9 above the bar), unrelated at most 0.22. Then checked,
# unchanged, on 14 pairs written before it was run: 4 of 4 matches correct,
# 4 of 8 paraphrases missed. Deliberately strict -- a missed paraphrase
# costs an abstention, a false match puts an irrelevant quote in an answer,
# and the keyword path still runs first.
DENSE_MIN_SIMILARITY = 0.25

# Passage vectors by text, so asking five questions about one product embeds
# its reviews once, not five times. Bounded: a long-running server must not
# grow this without limit.
_PASSAGE_CACHE: dict[str, list[float]] = {}
_PASSAGE_CACHE_MAX = 20000


def _default_embed(texts, role):
    from src.intelligence.embeddings import embedder

    model = embedder()
    if model is None:
        return None
    return model.embed(texts, role)


def _embed_passages(texts: list[str], embed) -> Optional[list[list[float]]]:
    found = {t: _PASSAGE_CACHE[t] for t in dict.fromkeys(texts) if t in _PASSAGE_CACHE}
    missing = [t for t in dict.fromkeys(texts) if t not in found]
    if missing:
        vecs = embed(missing, "passage")
        if vecs is None or len(vecs) != len(missing):
            return None
        new = dict(zip(missing, vecs))
        found.update(new)
        if len(_PASSAGE_CACHE) + len(new) > _PASSAGE_CACHE_MAX:
            _PASSAGE_CACHE.clear()
        _PASSAGE_CACHE.update(new)
    return [found[t] for t in texts]


# Word-boundary matched against tokenise(question), never substring-matched
# against raw text -- "con" must not fire on "connect" or "convenient". Two
# directions because the SAME lexical gap query_by_sentiment fixes for
# "what do people complain about" (a shipped suggestion chip -- verified
# live, it abstained on real complaint content phrased without the word
# "complain") applies just as much to "what do people like about it".
_NEGATIVE_INTENT_WORDS = frozenset({
    "complain", "complains", "complaint", "complaints", "problem", "problems",
    "issue", "issues", "downside", "downsides", "dislike", "dislikes",
    "con", "cons", "wrong", "bad", "worst", "hate", "hated", "annoying",
    "negative", "negatives", "gripe", "gripes", "flaw", "flaws",
})
_POSITIVE_INTENT_WORDS = frozenset({
    "like", "likes", "liked", "love", "loves", "loved", "praise", "praised",
    "pro", "pros", "best", "good", "positive", "positives", "highlight",
    "highlights", "strength", "strengths",
})


def retrieve(units: Sequence, question: str, k: int = 5, embed=None) -> dict:
    """
    Retrieve with the filter applied, or abstain. Never both.

    Tries the lexical path (query()) first, always -- it is strictly the
    more trustworthy one: real term overlap, not a sentiment label standing
    in for relevance. query_by_sentiment() only runs as a FALLBACK, and
    only when the lexical path found NOTHING and the question's own words
    say it's asking for a sentiment category ("complain", "like", ...).
    A question with real content words that just happens to also abstain
    on the lexical path (e.g. asking about a feature no unit discusses)
    does NOT get this fallback -- "negative"/"positive" sentiment is a
    real, computed fact about units, but it is not evidence that a unit
    answers an unrelated question.

    SEMANTIC FILL (2026-09-26). When the lexical path returns fewer than k
    passages and an embedder is available, query_semantic() tops the list
    up with paraphrase matches above DENSE_MIN_SIMILARITY. Lexical matches
    always come first -- verbatim overlap is the stronger evidence -- and
    the sentiment fallback still runs only when both found nothing. With no
    embedder, behaviour is identical to before.
    """
    with EvidenceIndex(units) as index:
        passages = index.query(question, k=k)
        if len(passages) < k:
            seen = frozenset(p.text for p in passages)
            passages = passages + index.query_semantic(
                question, k=k - len(passages), embed=embed, exclude_texts=seen)
        if len(passages) < MIN_PASSAGES:
            words = set(tokenise(question))
            if words & _NEGATIVE_INTENT_WORDS:
                passages = index.query_by_sentiment(question, "negative", k=k)
            elif words & _POSITIVE_INTENT_WORDS:
                passages = index.query_by_sentiment(question, "positive", k=k)
        if len(passages) < MIN_PASSAGES:
            return {"abstained": True,
                    "reason": "No unit in the credible evidence base is close enough "
                              "to this question to answer it.",
                    "passages": [], "n_searched": len(index.units),
                    "n_excluded_by_filter": index.n_excluded}
        return {"abstained": False, "reason": None,
                "passages": [p.__dict__ for p in passages],
                "n_searched": len(index.units),
                "n_excluded_by_filter": index.n_excluded}


# What each factor is actually saying, in the second person. Used to build the
# explanation; each line is a statement about the EVIDENCE, never about the
# product (NFR11).
_FACTOR_SENTENCE = {
    "f2": "how much is known about the people who wrote these reviews",
    "f3": "whether the YouTube evidence comes from videos declared as paid promotions",
    "f4": "whether the platforms agree with each other about this product",
    "f5": "whether the reviews arrived steadily or in concentrated bursts",
    "f6": "how much evidence there is to go on",
}


# The exact NFR11 reminder, shared by the template string built inside
# answer() and the standalone `evidence_caveat` field the structured
# response carries for a UI that renders sections separately from prose.
EVIDENCE_CAVEAT = "This describes the EVIDENCE, not the product."


def _try_generate(question: str, factor_key: Optional[str], factor_value: Optional[float],
                   passages: Sequence[dict]) -> Optional[dict]:
    """
    Best-effort generation ON TOP OF passages `retrieve()` already returned --
    never a second retrieval path, and never able to see anything the hard
    pre-filter (FR30) excluded, since it only ever receives what's already in
    `passages`. Returns None on ANY failure (no key, network, malformed
    reply, an empty/missing `answer`), matching the never-crash contract
    every external call in this project has -- the caller's template answer
    is the guaranteed fallback.

    Returns {"answer": str, "key_findings": list[str]} on success, not a
    bare string -- `key_findings` is optional in the model's own reply (an
    older or malformed response with just `answer` still works, findings
    just come back empty) so this never depends on the model doing more
    than the one thing `_try_generate` already required.
    """
    from src.intelligence.gemini import any_api_key, generate_json

    if not any_api_key():
        return None

    quotes = "\n".join(f'- ({p["source"]}) "{p["text"]}"' for p in passages)
    factor_line = ""
    if factor_key and factor_value is not None:
        factor_line = (f"The {factor_key} factor scores {factor_value:.2f} out of "
                        f"1.00, measuring {_FACTOR_SENTENCE[factor_key]}.\n")
    user_prompt = (f"Question: {question}\n\n{factor_line}"
                   f"Quoted reviews (the ONLY evidence you may use):\n{quotes}")
    system_prompt = (
        "You answer a question about product reviews using ONLY the quotes "
        "given below -- never outside knowledge, never a claim not present "
        "in them. Give a direct one-to-two sentence answer, then up to four "
        "short key findings (each a standalone fact from the quotes, not a "
        "sentence fragment) -- an empty list if the quotes don't support "
        "distinct findings. You are describing what the EVIDENCE says, "
        "never whether the product is good or worth buying -- that "
        "judgement is out of scope by design. If the quotes don't actually "
        "address the question, say so plainly in the answer and return no "
        "key findings, instead of guessing. Respond with a JSON object and "
        'nothing else: {"answer": "...", "key_findings": ["...", "..."]}'
    )
    try:
        parsed = generate_json(system_prompt, user_prompt)
        text = parsed.get("answer")
        if not (isinstance(text, str) and text.strip()):
            return None
        raw_findings = parsed.get("key_findings")
        findings = ([f.strip() for f in raw_findings if isinstance(f, str) and f.strip()]
                    if isinstance(raw_findings, list) else [])
        return {"answer": text.strip(), "key_findings": findings[:4]}
    except Exception:  # noqa: BLE001 -- a generation failure costs one card, not the endpoint
        return None


def _confidence(found: dict) -> dict:
    """
    A COMPUTED evidence-coverage signal, never a model-guessed one.

    App.jsx's own header comment records why: the Stitch mockups this UI is
    drawn from included an "AI Confidence 91%" dial with no real quantity
    behind it, and it was rejected for exactly that reason. This is
    different in kind, not just in degree -- it is a bucketed reading of
    numbers retrieve() already computed (how many credible units matched
    this question and how strongly), always returned alongside the real
    numbers in `reason` so nothing here is asserted without also being
    shown. It says how well the EVIDENCE covers this question, never
    anything about the product (NFR11) -- an "insufficient" reading means
    the question wasn't answerable from what's available, not that the
    product scored badly.

    Thresholds are a legibility choice, not a measured boundary -- picked so
    "strong" requires more than a single thin match. They are not a
    contract: nothing downstream depends on the exact cutoffs, only on the
    reason string carrying the real n/similarity a reader can judge for
    themselves.
    """
    if found["abstained"]:
        return {"level": "insufficient",
                "reason": "No credible unit matched this question closely "
                          "enough to answer from."}
    passages = found["passages"]
    n = len(passages)
    # Semantic matches carry a sentence-embedding cosine, not the lexical
    # TF-IDF cosine the thresholds below were chosen for -- mixing the two
    # scales would call every paraphrase match "strong". Levels are read off
    # the lexical matches; paraphrase-only answers top out at "moderate".
    lexical = [p for p in passages if p.get("match", "keyword") != "semantic"]
    n_semantic = n - len(lexical)
    top_sim = max((p["similarity"] for p in lexical), default=0.0)
    if not lexical:
        level = "moderate" if n >= 2 else "limited"
        return {"level": level,
                "reason": f"{n} of {found['n_searched']} credible units matched "
                          f"by meaning rather than shared words."}
    if n >= 3 and top_sim >= 0.30:
        level = "strong"
    elif n >= 2 and top_sim >= 0.15:
        level = "moderate"
    else:
        level = "limited"
    extra = f", {n_semantic} by meaning" if n_semantic else ""
    return {"level": level,
            "reason": f"{n} of {found['n_searched']} credible units matched "
                      f"(top similarity {top_sim:.2f}{extra})."}


def answer(units: Sequence, question: str, assessment: dict, k: int = 4) -> dict:
    """
    A grounded response: the relevant factor, the retrieved units, the citations.

    The template lines below are ALWAYS built and ALWAYS appended after
    anything Gemini generates -- so even a generated answer still carries the
    filter-exclusion count and the NFR11 reminder verbatim, rather than
    trusting the model to have included them. `assessment` is the dict from
    compute_trust_score.

    Returns BOTH a flat `summary` string (the original shape -- template
    text with anything generated prepended, still exactly what it was) AND
    the same content split into `direct_answer` / `key_findings` /
    `confidence` / `confidence_reason` / `limitation` / `evidence_caveat`
    fields, for a UI that renders those as separate sections instead of one
    paragraph. Splitting it is additive, not a second answer -- both shapes
    are built from the same `found`/`generated` values, so they cannot
    disagree with each other.
    """
    found = retrieve(units, question, k=k)
    factors = assessment.get("factors") or {}

    # Which factor is the question about? Keyword match, and NOT guessed when
    # nothing matches -- a wrong factor attached to real quotes would be more
    # misleading than no factor at all.
    cues = {
        "f5": ("burst", "when", "date", "timing", "campaign", "sudden", "spike"),
        "f4": ("agree", "disagree", "platform", "youtube", "amazon", "differ"),
        "f3": ("sponsor", "paid", "promotion", "ad", "advert"),
        "f6": ("how many", "enough", "count", "sample"),
        "f2": ("who", "reviewer", "author", "credib", "verified"),
    }
    q = (question or "").lower()
    key = next((f for f, words in cues.items()
                if any(w in q for w in words) and factors.get(f) is not None), None)

    limitation = (f"{found['n_excluded_by_filter']} unit(s) were excluded from "
                  f"retrieval by the authenticity filter and cannot be cited."
                  if found["n_excluded_by_filter"] else None)

    # This one line is BOTH the no-generation `direct_answer` AND the second
    # sentence of the flat `template` -- built once so the two response
    # shapes can never drift into two different phrasings of the same fact.
    coverage_line = (found["reason"] if found["abstained"] else
                      f"{len(found['passages'])} of {found['n_searched']} credible "
                      f"units are relevant; they are quoted below.")

    lines = []
    if key:
        lines.append(f"{key} is {factors[key]:.2f} out of 1.00 — this measures "
                     f"{_FACTOR_SENTENCE[key]}.")
    lines.append(coverage_line)
    if limitation:
        lines.append(limitation)
    lines.append(EVIDENCE_CAVEAT)
    template = " ".join(lines)

    generated = None
    if not found["abstained"] and found["passages"]:
        generated = _try_generate(question, key, factors.get(key), found["passages"])
    generated_prose = generated["answer"] if generated else None

    direct_answer = generated_prose if generated_prose else coverage_line

    confidence = _confidence(found)

    return {"question": question, "factor": key,
            "summary": f"{generated_prose} {template}" if generated_prose else template,
            "direct_answer": direct_answer,
            "key_findings": generated["key_findings"] if generated else [],
            "confidence": confidence["level"],
            "confidence_reason": confidence["reason"],
            "limitation": limitation,
            "evidence_caveat": EVIDENCE_CAVEAT,
            "abstained": found["abstained"], "passages": found["passages"],
            "n_searched": found["n_searched"],
            "n_excluded_by_filter": found["n_excluded_by_filter"],
            "generated": generated is not None,
            "note": (
                "Generated by an AI model from the quotes cited below -- every "
                "quote it saw already passed the authenticity filter, and it was "
                "instructed never to comment on product quality. (Not necessarily "
                "Gemini: src/intelligence/gemini.py falls back to other providers "
                "when Gemini is unavailable.)"
                if generated_prose else
                "Retrieval-grounded, not generated: no language model is "
                "configured. Every sentence above is a number from the "
                "scorer or a quotation from a cited unit."
            )}
