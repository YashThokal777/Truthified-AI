"""
absa_model.py's split, evaluation, and significance-test machinery.

Deliberately does NOT load a real transformer or the full SemEval corpus --
every `analyse` here is a fake dict lookup, and the split/mixed-polarity
tests use a handful of synthetic sentences. What's pinned is the logic a
real training run depends on being correct: no leakage across the split,
the exact "mixed-polarity" definition this project's own documented 0.506
figure means, and that "beats the baseline" requires clearing a real
significance bar (E6's own rule) rather than a raw point-estimate delta.
"""

import pytest

from src.intelligence.absa_model import (
    evaluate,
    paired_significance,
    split_mixed_polarity,
    train_test_split_by_sentence,
)
from src.trust.constants import SEED


def fake_analyse(label_by_text: dict):
    """An `analyse(list[str]) -> list[{"scores": {...}}]` that returns a
    confident, correct-by-construction score for whatever label the test
    wired up -- no model, no network, deterministic."""
    def analyse(texts):
        out = []
        for t in texts:
            label = label_by_text.get(t, "neutral")
            scores = {"positive": 0.1, "negative": 0.1, "neutral": 0.1}
            scores[label] = 0.8
            out.append({"scores": scores})
        return out
    return analyse


class TestTrainTestSplitBySentence:
    def _by_sentence(self):
        return {
            f"sentence {i}": [(f"clause {i}a", "positive"), (f"clause {i}b", "negative")]
            for i in range(20)
        }

    def test_deterministic_given_the_same_seed(self):
        by_sentence = self._by_sentence()
        a = train_test_split_by_sentence(by_sentence, seed=SEED)
        b = train_test_split_by_sentence(by_sentence, seed=SEED)
        assert a == b

    def test_no_sentence_appears_on_both_sides(self):
        """THE load-bearing property. A sentence's clauses must go
        together -- splitting by example instead would let one clause
        train while its sibling clause (same sentence) is evaluated,
        which is leakage."""
        by_sentence = self._by_sentence()
        train, held_out, held_out_sentences = train_test_split_by_sentence(
            by_sentence, test_frac=0.3, seed=SEED)
        train_clauses = {c for c, _ in train}
        held_out_clauses = {c for c, _ in held_out}
        assert train_clauses.isdisjoint(held_out_clauses)
        # Every clause from a held-out sentence lands in `held_out`, none
        # of that sentence's clauses land in `train`.
        for sentence in held_out_sentences:
            for clause, _ in by_sentence[sentence]:
                assert clause in held_out_clauses
                assert clause not in train_clauses

    def test_every_example_is_accounted_for_exactly_once(self):
        by_sentence = self._by_sentence()
        train, held_out, _ = train_test_split_by_sentence(by_sentence, seed=SEED)
        total_in = sum(len(v) for v in by_sentence.values())
        assert len(train) + len(held_out) == total_in

    def test_test_frac_is_approximately_respected(self):
        by_sentence = self._by_sentence()
        _, held_out, held_out_sentences = train_test_split_by_sentence(
            by_sentence, test_frac=0.2, seed=SEED)
        assert len(held_out_sentences) == round(20 * 0.2)


class TestSplitMixedPolarity:
    def test_a_sentence_with_two_different_polarities_is_mixed(self):
        by_sentence = {"s1": [("great sound", "positive"), ("bad battery", "negative")]}
        mixed, rest = split_mixed_polarity(by_sentence)
        assert len(mixed) == 2 and len(rest) == 0

    def test_a_sentence_with_one_aspect_is_not_mixed(self):
        by_sentence = {"s1": [("great sound", "positive")]}
        mixed, rest = split_mixed_polarity(by_sentence)
        assert len(mixed) == 0 and len(rest) == 1

    def test_a_sentence_with_two_aspects_agreeing_is_not_mixed(self):
        """Two mentions, SAME polarity -- reinforcement, not contrast."""
        by_sentence = {"s1": [("great sound", "positive"), ("great battery", "positive")]}
        mixed, rest = split_mixed_polarity(by_sentence)
        assert len(mixed) == 0 and len(rest) == 2

    def test_restricted_to_a_sentence_subset_when_given(self):
        by_sentence = {
            "mixed_sentence": [("a", "positive"), ("b", "negative")],
            "excluded_sentence": [("c", "positive"), ("d", "negative")],
        }
        mixed, rest = split_mixed_polarity(by_sentence, sentences={"mixed_sentence"})
        assert len(mixed) == 2
        assert all(clause in ("a", "b") for clause, _ in mixed)


class TestEvaluate:
    def test_accuracy_on_a_perfect_analyser(self):
        examples = [("good", "positive"), ("bad", "negative"), ("meh", "neutral")]
        analyse = fake_analyse({"good": "positive", "bad": "negative", "meh": "neutral"})
        result = evaluate(examples, analyse)
        assert result == {"n": 3, "accuracy": 1.0, "correct": 3,
                          "is_correct": [True, True, True]}

    def test_accuracy_on_a_wrong_analyser(self):
        examples = [("good", "positive"), ("bad", "negative")]
        analyse = fake_analyse({"good": "negative", "bad": "negative"})
        result = evaluate(examples, analyse)
        assert result["accuracy"] == 0.5
        assert result["is_correct"] == [False, True]

    def test_empty_examples_returns_none_accuracy_not_a_crash(self):
        result = evaluate([], fake_analyse({}))
        assert result["accuracy"] is None
        assert result["n"] == 0


class TestPairedSignificance:
    def test_identical_predictions_have_no_disagreements_and_p_is_one(self):
        a = evaluate([("x", "positive")], fake_analyse({"x": "positive"}))
        b = evaluate([("x", "positive")], fake_analyse({"x": "positive"}))
        sig = paired_significance(a, b)
        assert sig["n_disagreements"] == 0
        assert sig["p_value"] == 1.0

    def test_a_large_consistent_advantage_is_significant(self):
        """b right, a wrong, on 20 of 20 disagreements -- an unambiguous
        win must clear p<0.05."""
        examples = [(f"t{i}", "positive") for i in range(20)]
        a_result = evaluate(examples, fake_analyse({}))  # always predicts neutral -> all wrong
        b_result = evaluate(examples, fake_analyse({f"t{i}": "positive" for i in range(20)}))
        sig = paired_significance(a_result, b_result)
        assert sig["b_wins"] == 20 and sig["a_wins"] == 0
        assert sig["p_value"] < 0.05

    def test_a_small_disagreement_count_is_not_significant(self):
        """This project's own actual result, reproduced as a unit test:
        8 wins vs 3 losses over 11 disagreements must NOT clear p<0.05 --
        exactly the case E6's rule exists to stop being called a win."""
        examples = [(f"t{i}", "positive") for i in range(11)]
        # 8 examples where b is right and a is wrong, 3 the reverse.
        a_labels = {f"t{i}": "positive" for i in range(8, 11)}
        b_labels = {f"t{i}": "positive" for i in range(8)}
        a_result = evaluate(examples, fake_analyse(a_labels))
        b_result = evaluate(examples, fake_analyse(b_labels))
        sig = paired_significance(a_result, b_result)
        assert sig["b_wins"] == 8 and sig["a_wins"] == 3
        assert sig["p_value"] > 0.05

    def test_mismatched_lengths_raise_rather_than_silently_miscompare(self):
        a = evaluate([("x", "positive")], fake_analyse({"x": "positive"}))
        b = evaluate([("x", "positive"), ("y", "negative")],
                     fake_analyse({"x": "positive", "y": "negative"}))
        with pytest.raises(ValueError):
            paired_significance(a, b)
