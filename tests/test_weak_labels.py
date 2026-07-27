"""
Tests for rating-derived weak sentiment labels.

The decisions worth protecting: 3-star must be discarded, the set must be
balanced, and short text must be dropped.
"""

import json
from pathlib import Path

import pytest

from src.eval import metrics
from src.eval.weak_labels import build_weak_label_set, rating_to_sentiment


class TestRatingMapping:
    def test_high_ratings_are_positive(self):
        assert rating_to_sentiment(5.0) == "positive"
        assert rating_to_sentiment(4.0) == "positive"

    def test_low_ratings_are_negative(self):
        assert rating_to_sentiment(1.0) == "negative"
        assert rating_to_sentiment(2.0) == "negative"

    def test_three_star_is_discarded(self):
        """
        The decision that matters. 3-star reviews are genuinely mixed; forcing
        them to `neutral` would teach the evaluation that mixed text is neutral
        text -- the exact confusion f4 exists to detect.
        """
        assert rating_to_sentiment(3.0) is None

    def test_missing_rating_is_discarded(self):
        assert rating_to_sentiment(None) is None


@pytest.fixture
def corpus(tmp_path) -> Path:
    rows = []
    for i in range(30):
        rows.append({"text": " ".join(["excellent" ] * 20), "source": "amazon",
                     "timestamp": "2024-01-01T00:00:00+00:00", "author_hash": f"a{i}",
                     "rating": 5.0, "product_id": "P1"})
    for i in range(10):
        rows.append({"text": " ".join(["terrible"] * 20), "source": "amazon",
                     "timestamp": "2024-01-01T00:00:00+00:00", "author_hash": f"b{i}",
                     "rating": 1.0, "product_id": "P1"})
    for i in range(15):
        rows.append({"text": " ".join(["mixed"] * 20), "source": "amazon",
                     "timestamp": "2024-01-01T00:00:00+00:00", "author_hash": f"c{i}",
                     "rating": 3.0, "product_id": "P1"})
    rows.append({"text": "ok", "source": "amazon", "rating": 5.0,
                 "timestamp": "2024-01-01T00:00:00+00:00", "author_hash": "short",
                 "product_id": "P1"})
    p = tmp_path / "cache.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return p


class TestBuildSet:
    def test_excludes_three_star(self, corpus):
        rows = build_weak_label_set(corpus, balance=False)
        assert all(r["rating"] != 3.0 for r in rows)

    def test_excludes_short_text(self, corpus):
        rows = build_weak_label_set(corpus, balance=False)
        assert all(len(r["text"].split()) >= 5 for r in rows)

    def test_balancing_equalises_classes(self, corpus):
        rows = build_weak_label_set(corpus, balance=True)
        pos = sum(1 for r in rows if r["weak_label"] == "positive")
        neg = sum(1 for r in rows if r["weak_label"] == "negative")
        assert pos == neg == 10  # capped by the smaller class

    def test_deterministic(self, corpus):
        a = build_weak_label_set(corpus)
        b = build_weak_label_set(corpus)
        assert [r["text"] for r in a] == [r["text"] for r in b]

    def test_missing_corpus_raises_clearly(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="amazon_loader"):
            build_weak_label_set(tmp_path / "nope.jsonl")


class TestMetrics:
    def test_accuracy(self):
        assert metrics.accuracy(["a", "a", "b"], ["a", "b", "b"]) == pytest.approx(2 / 3)

    def test_balanced_accuracy_exposes_majority_guessing(self):
        """Raw accuracy flatters a model that always guesses the majority class."""
        y_true = ["positive"] * 90 + ["negative"] * 10
        y_pred = ["positive"] * 100
        assert metrics.accuracy(y_true, y_pred) == pytest.approx(0.90)
        assert metrics.balanced_accuracy(y_true, y_pred, ["positive", "negative"]) \
            == pytest.approx(0.50)

    def test_majority_baseline(self):
        label, acc = metrics.majority_baseline(["a"] * 7 + ["b"] * 3)
        assert label == "a" and acc == pytest.approx(0.7)

    def test_ece_zero_when_perfectly_calibrated(self):
        conf = [0.95] * 100
        correct = [True] * 95 + [False] * 5
        ece, _ = metrics.expected_calibration_error(conf, correct)
        assert ece == pytest.approx(0.0, abs=1e-9)

    def test_ece_detects_overconfidence(self):
        conf = [0.99] * 100
        correct = [True] * 60 + [False] * 40
        ece, _ = metrics.expected_calibration_error(conf, correct)
        assert ece > 0.35

    def test_confusion_matrix_shape(self):
        M = metrics.confusion_matrix(["a", "b"], ["a", "a"], ["a", "b"])
        assert M.tolist() == [[1, 0], [1, 0]]
