"""
Shared data contract for Truthified AI.

Every collector (Amazon today; Reddit/YouTube later) must normalize its raw
source data into an OpinionUnit before anything downstream touches it. No
other module should invent its own review representation.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional


@dataclass
class OpinionUnit:
    text: str
    source: str  # e.g. "amazon"
    timestamp: datetime
    author_hash: str  # SHA-256 hash of the original author ID; never store the raw ID
    rating: Optional[float]
    product_id: str

    # Filled in later by Task 5 (sentiment analysis)
    sentiment_label: Optional[str] = None
    sentiment_scores: Optional[dict] = None

    # Filled in later by Task 6 (trust score / authenticity)
    authenticity_score: Optional[float] = None
