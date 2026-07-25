"""
Database models for Truthified AI.

We use PostgreSQL for this milestone, connected via SQLAlchemy's ORM
(not raw SQL), so switching hosts/credentials later only means changing
DATABASE_URL in the environment -- no query code changes.
"""

import os

from sqlalchemy import Column, DateTime, Float, String, UniqueConstraint, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

DATABASE_URL = os.environ.get(
    "DATABASE_URL",
    "postgresql+psycopg2://truthified_app:changeme@localhost:5432/truthified",
)

engine = create_engine(DATABASE_URL, future=True)
SessionLocal = sessionmaker(bind=engine, future=True)
Base = declarative_base()


class OpinionUnitRecord(Base):
    __tablename__ = "opinion_units"
    __table_args__ = (
        UniqueConstraint(
            "product_id", "author_hash", "timestamp", name="uq_opinion_unit_identity"
        ),
    )

    id = Column(String, primary_key=True)  # sha256(product_id + author_hash + timestamp)
    text = Column(String, nullable=False)
    source = Column(String, nullable=False)
    timestamp = Column(DateTime(timezone=True), nullable=False)
    author_hash = Column(String, nullable=False)
    rating = Column(Float, nullable=True)
    product_id = Column(String, nullable=False, index=True)

    sentiment_label = Column(String, nullable=True)
    sentiment_scores = Column(String, nullable=True)  # JSON-encoded dict
    authenticity_score = Column(Float, nullable=True)


def init_db():
    Base.metadata.create_all(engine)
