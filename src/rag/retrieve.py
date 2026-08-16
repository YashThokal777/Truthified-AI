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

WHY THE ANSWER IS A TEMPLATE, NOT GENERATED PROSE
    No LLM API key is configured for this project. Rather than skip FR29-FR32,
    the retrieval half -- which is the testable half, and the half the
    definition of done names -- is built, and the "answer" is assembled from the
    factor breakdown plus the retrieved units. Every sentence is therefore
    traceable to a number or a quoted unit by construction.

    A generative layer drops in at `answer()` without touching retrieval. That
    it is absent is a stated limitation, not a hidden one.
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


def is_retrievable(unit) -> bool:
    """
    THE HARD PRE-FILTER (FR30). Applied before similarity, never after.

    A unit is retrievable only if nothing known about it disqualifies it:
      - fabrication probability at or above TAU_RET  -> excluded
      - promotional above TAU_PROMO                  -> excluded, disclosed or not
      - declared sponsored video                     -> excluded

    Units with NO fabrication estimate are ADMITTED, matching
    factors.credible_subset: absence of evidence of fabrication is not evidence
    of fabrication. f1 is currently closed, so in practice phi is None
    everywhere and this clause carries the whole corpus -- which is exactly why
    the promotional and sponsorship clauses matter, and why the test suite must
    exercise the phi path with explicit values rather than relying on live data.
    """
    phi = getattr(unit, "fabrication_prob", None)
    if phi is not None and phi >= TAU_RET:
        return False
    promo = getattr(unit, "promo_prob", None)
    if promo is not None and promo > TAU_PROMO:
        return False
    if getattr(unit, "video_sponsored", None) is True:
        return False
    return True


EMBED_DIM = 512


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

        self._col = None
        if not self.units:
            return
        try:
            import chromadb

            client = chromadb.EphemeralClient()
            self._col = client.create_collection(
                name="evidence_" + uuid.uuid4().hex[:16],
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


def retrieve(units: Sequence, question: str, k: int = 5) -> dict:
    """Retrieve with the filter applied, or abstain. Never both."""
    index = EvidenceIndex(units)
    passages = index.query(question, k=k)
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


def answer(units: Sequence, question: str, assessment: dict, k: int = 4) -> dict:
    """
    A grounded response: the relevant factor, the retrieved units, the citations.

    Assembled from numbers and quotes rather than generated, so every claim is
    traceable (FR32). `assessment` is the dict from compute_trust_score.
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

    lines = []
    if key:
        lines.append(f"{key} is {factors[key]:.2f} out of 1.00 — this measures "
                     f"{_FACTOR_SENTENCE[key]}.")
    if found["abstained"]:
        lines.append(found["reason"])
    else:
        lines.append(f"{len(found['passages'])} of {found['n_searched']} credible "
                     f"units are relevant; they are quoted below.")
    if found["n_excluded_by_filter"]:
        lines.append(f"{found['n_excluded_by_filter']} unit(s) were excluded from "
                     f"retrieval by the authenticity filter and cannot be cited.")
    lines.append("This describes the EVIDENCE, not the product.")

    return {"question": question, "factor": key, "summary": " ".join(lines),
            "abstained": found["abstained"], "passages": found["passages"],
            "n_searched": found["n_searched"],
            "n_excluded_by_filter": found["n_excluded_by_filter"],
            "generated": False,
            "note": "Retrieval-grounded, not generated: no language model is "
                    "configured. Every sentence above is a number from the "
                    "scorer or a quotation from a cited unit."}
