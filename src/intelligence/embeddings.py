"""
Sentence embeddings: sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2,
mean-pooled, L2-normalised.

Used by semantic chat retrieval (src/rag/retrieve.py) and topic discovery
(src/intelligence/aspect_discovery.py).

WHY THIS MODEL (measured 2026-09-26, not assumed)
    Trained on paraphrase pairs in 50+ languages, including Hindi, so a
    Hinglish or Devanagari review lands near its English paraphrase; 118M
    parameters, a few hundred reviews embed in seconds on CPU.

    Chosen over two alternatives on 18 hand-labelled question/review pairs:
      intfloat/multilingual-e5-small   related 0.75-0.88, unrelated 0.72-0.80:
                                       no cut-off separates them
      mmarco mMiniLMv2 cross-encoder   ranked 3 unrelated pairs above 6
                                       related ones
      this model                       related 0.27-0.86 (7 of 9),
                                       unrelated at most 0.22
    retrieve.DENSE_MIN_SIMILARITY comes from that measurement, checked on a
    second set of pairs written before it was run (see that constant).

WHY NOT sentence-transformers
    It is not in this venv, and the model needs nothing it provides beyond
    mean pooling, which is four lines below. One less dependency.

NEVER RAISES ON A MISSING MODEL
    `embedder()` is None when the weights are not in data/models (or
    TRUTHIFIED_LOCAL_ML=off). Every caller keeps its non-embedding path.
"""

from __future__ import annotations

from typing import Optional, Protocol, Sequence

from src.intelligence import local_models

MAX_TOKENS = 128  # the checkpoint's own max_seq_length
BATCH = 32


class Embedder(Protocol):
    def embed(self, texts: Sequence[str], role: str = "passage") -> list[list[float]]: ...


class MeanPoolEmbedder:
    def __init__(self, path):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModel.from_pretrained(path).eval()

    def embed(self, texts: Sequence[str], role: str = "passage") -> list[list[float]]:
        """`role` ("query" or "passage") is accepted for callers written
        against role-prefixed models; this model is symmetric and ignores it."""
        if role not in ("query", "passage"):
            raise ValueError(f"role must be 'query' or 'passage', got {role!r}")
        torch = self._torch
        out: list[list[float]] = []
        for i in range(0, len(texts), BATCH):
            batch = [t or "" for t in texts[i:i + BATCH]]
            enc = self.tokenizer(batch, padding=True, truncation=True,
                                 max_length=MAX_TOKENS, return_tensors="pt")
            with torch.inference_mode():
                hidden = self.model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
            out.extend(pooled.tolist())
        return out


def embedder() -> Optional[Embedder]:
    return local_models.get("embedder", MeanPoolEmbedder)


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """Dot product; inputs are already unit length."""
    return float(sum(x * y for x, y in zip(a, b)))
