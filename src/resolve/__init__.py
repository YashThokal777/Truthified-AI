"""Product identity resolution. See matcher.py for the reasoning."""

from src.resolve.matcher import (
    Candidate,
    Resolution,
    brand_of,
    model_number,
    resolve_query,
    similarity,
    squash,
    token_overlap,
    trigram_containment,
    trigram_cosine,
    verify_alias,
)

__all__ = [
    "Candidate",
    "Resolution",
    "brand_of",
    "model_number",
    "resolve_query",
    "similarity",
    "squash",
    "token_overlap",
    "trigram_containment",
    "trigram_cosine",
    "verify_alias",
]
