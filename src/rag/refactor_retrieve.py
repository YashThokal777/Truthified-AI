import os

path = r"c:\Users\Yash Thokal\OneDrive\Desktop\Truthified AI project\src\rag\retrieve.py"

with open(path, "r", encoding="utf-8") as f:
    content = f.read()

# Replace EMBED_DIM = 512
old_embed_dim = "EMBED_DIM = 512"
new_embedder = """_EMBEDDER = None
def _get_embedder():
    global _EMBEDDER
    if _EMBEDDER is None:
        from sentence_transformers import SentenceTransformer
        _EMBEDDER = SentenceTransformer('all-MiniLM-L6-v2')
    return _EMBEDDER"""
content = content.replace(old_embed_dim, new_embedder)

# Replace __init__ TF-IDF logic
old_init = """    def __init__(self, units: Sequence, exclude_reasons: Optional[dict] = None):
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
                documents=[getattr(u, "text", "") for u in self.units],"""

new_init = """    def __init__(self, units: Sequence, exclude_reasons: Optional[dict] = None):
        self.units = [u for u in units if is_retrievable(u)]
        self.n_excluded = len(units) - len(self.units)
        self._raw_docs = [getattr(u, "text", "") for u in self.units]
        self._docs = [tokenise(doc) for doc in self._raw_docs]

        global _LIVE_INDEXES
        self._col = None
        self._col_name = None
        self._closed = False
        if _LIVE_INDEXES == 0:
            _drain_pending()
        _LIVE_INDEXES += 1
        if not self.units:
            return
            
        embedder = _get_embedder()
        self._embeddings = embedder.encode(self._raw_docs).tolist()
        
        try:
            client = _client()
            self._col_name = "evidence_" + uuid.uuid4().hex[:16]
            self._col = client.create_collection(
                name=self._col_name,
                metadata={"hnsw:space": "cosine"})
            self._col.add(
                ids=[str(i) for i in range(len(self.units))],
                embeddings=self._embeddings,
                documents=self._raw_docs,"""
content = content.replace(old_init, new_init)

# Remove _embed
old_embed_func = """    def _embed(self, doc: Sequence[str]) -> list:
        \"\"\"Hashed TF-IDF, L2-normalised, so cosine distance is cosine similarity.\"\"\"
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
        return [v / norm for v in vec]"""
content = content.replace(old_embed_func, "")

# Replace query
old_query = """    def query(self, text: str, k: int = 5,
              min_similarity: float = MIN_SIMILARITY) -> list[Passage]:
        doc = tokenise(text)
        if not doc or not self.units:
            return []
        qvec = self._embed(doc)"""

new_query = """    def query(self, text: str, k: int = 5,
              min_similarity: float = MIN_SIMILARITY) -> list[Passage]:
        doc = tokenise(text)
        if not doc or not self.units:
            return []
        qvec = _get_embedder().encode([text])[0].tolist()"""
content = content.replace(old_query, new_query)

# Replace fallback cosine
old_fallback = """        else:
            for u, d in zip(self.units, self._docs):
                v = self._embed(d)
                scored.append((sum(a * b for a, b in zip(qvec, v)), u, d))"""
new_fallback = """        else:
            for u, d, v in zip(self.units, self._docs, self._embeddings):
                scored.append((sum(a * b for a, b in zip(qvec, v)), u, d))"""
content = content.replace(old_fallback, new_fallback)

# Replace query_by_sentiment
old_sentiment = """    def query_by_sentiment(self, text: str, label: str, k: int = 5) -> list[Passage]:
        \"\"\"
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
        \"\"\"
        doc = tokenise(text)
        qvec = self._embed(doc) if doc else None
        scored = []
        for u, d in zip(self.units, self._docs):
            if getattr(u, "sentiment_label", None) != label:
                continue
            sim = sum(a * b for a, b in zip(qvec, self._embed(d))) if qvec else 0.0
            scored.append((sim, u))"""

new_sentiment = """    def query_by_sentiment(self, text: str, label: str, k: int = 5) -> list[Passage]:
        \"\"\"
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
        \"\"\"
        doc = tokenise(text)
        qvec = _get_embedder().encode([text])[0].tolist() if text.strip() else None
        scored = []
        for u, d, v in zip(self.units, self._docs, self._embeddings):
            if getattr(u, "sentiment_label", None) != label:
                continue
            sim = sum(a * b for a, b in zip(qvec, v)) if qvec else 0.0
            scored.append((sim, u))"""
content = content.replace(old_sentiment, new_sentiment)

with open(path, "w", encoding="utf-8") as f:
    f.write(content)

print("Replaced TF-IDF with neural embeddings.")
