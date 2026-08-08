"""
E14's design, not its verdict.

The verdict is a measurement and will move if the corpus does. What must NOT
move is the property that makes the measurement interpretable: after matching,
length must carry no information about the label. If that breaks, E14 silently
becomes the length classifier it was built to rule out -- and it would still
print a number that looks like a result.
"""

import numpy as np
import pytest

from src.eval.f1_verified_purchase import (
    TARGET_AUC,
    hanley_ci,
    length_matched,
)
from src.intelligence.fake_detect import roc_auc


def _skewed(n_pos=300, n_neg=3000, seed=0):
    """Unverified units systematically longer, as they are in the real cache."""
    rng = np.random.default_rng(seed)
    pos = ["x " * int(l) for l in rng.normal(600, 150, n_pos).clip(30, 4000)]
    neg = ["x " * int(l) for l in rng.normal(250, 100, n_neg).clip(30, 4000)]
    texts = pos + neg
    y = np.array([1] * n_pos + [0] * n_neg)
    return texts, y


class TestLengthMatching:
    def test_the_confound_exists_before_matching(self):
        """Precondition: without matching, length alone separates the classes."""
        texts, y = _skewed()
        lens = np.array([len(t) for t in texts], dtype=float)
        assert roc_auc(lens, y) > 0.85

    def test_matching_removes_the_length_signal(self):
        """
        THE LOAD-BEARING PROPERTY. After matching, a length-only classifier must
        be at chance -- otherwise any AUC the model reports is partly length,
        and E14 cannot tell "detects deception" from "detects long reviews".
        """
        texts, y = _skewed()
        idx, _ = length_matched(texts, y)
        ml = np.array([len(texts[i]) for i in idx], dtype=float)
        my = y[idx]
        assert roc_auc(ml, my) == pytest.approx(0.5, abs=0.06)

    def test_matching_is_balanced(self):
        texts, y = _skewed()
        idx, _ = length_matched(texts, y)
        assert y[idx].sum() * 2 == len(idx)

    def test_keeps_the_whole_minority_class_where_the_majority_has_support(self):
        """
        On the real cache all 3,051 unverified units survive matching, because
        verified reviews exist at every length the unverified ones occupy.
        """
        rng = np.random.default_rng(1)
        pos = ["x " * int(l) for l in rng.normal(400, 120, 200).clip(30, 2000)]
        neg = ["x " * int(l) for l in rng.normal(400, 180, 4000).clip(30, 2000)]
        y = np.array([1] * 200 + [0] * 4000)
        idx, _ = length_matched(pos + neg, y)
        assert y[idx].sum() >= 190

    def test_minority_units_are_dropped_where_the_majority_has_no_support(self):
        """
        THE LIMITATION, pinned so it is not mistaken for a bug later. Matching
        cannot pair an unverified 900-character review if no verified review is
        that long -- those units leave the sample. That biases the matched set
        toward the overlap region, which is the price of removing the confound.

        It did not bite on the real corpus (all 3,051 minority units retained),
        so this is a property to watch rather than a defect to fix -- but if the
        length distributions ever separate, E14's sample stops representing the
        corpus and the AUC stops being about all of it.
        """
        texts, y = _skewed(n_pos=200, n_neg=5000)
        idx, _ = length_matched(texts, y)
        assert 0 < y[idx].sum() < 200

    def test_matching_is_deterministic(self):
        texts, y = _skewed()
        a, _ = length_matched(texts, y)
        b, _ = length_matched(texts, y)
        assert np.array_equal(a, b)


class TestHanleyCI:
    def test_matches_the_e9b_figure(self):
        """The published E9b interval, recomputed: AUC 0.550 on 26 vs 74."""
        lo, hi = hanley_ci(0.550, 26, 74)
        assert lo == pytest.approx(0.419, abs=0.005)
        assert hi == pytest.approx(0.681, abs=0.005)

    def test_narrows_as_n_grows(self):
        lo_s, hi_s = hanley_ci(0.70, 26, 74)
        lo_l, hi_l = hanley_ci(0.70, 260, 740)
        assert (hi_l - lo_l) < (hi_s - lo_s)

    def test_degenerate_input_is_nan_not_a_crash(self):
        lo, hi = hanley_ci(0.7, 0, 50)
        assert lo != lo and hi != hi  # NaN


class TestPreRegistration:
    def test_the_bar_is_e9bs_own_figure(self):
        """
        E14 has to beat the detector it replaces, not chance. Moving this
        constant is how a failed experiment becomes a passing one, so it is
        pinned rather than left as a literal in main().
        """
        assert TARGET_AUC == 0.550

    def test_a_point_estimate_above_the_bar_is_not_a_pass(self):
        """
        E14's actual result: AUC 0.613, CI [0.482, 0.743]. The point estimate
        clears 0.550 and the interval does not -- and the pre-registration
        requires the interval. This pins the rule, because reading the point
        estimate alone is exactly how this experiment would be talked into
        having succeeded.
        """
        lo, _ = hanley_ci(0.613, 26, 74)
        assert 0.613 > TARGET_AUC
        assert lo < TARGET_AUC


class TestE9bHumanReplication:
    """
    E9b's weakness is that its 100 labels were produced by a model, not the
    humans build_f1_validation.py specifies. The replication reads three human
    sheets and keeps the model's as a COMPARISON, never as a vote.
    """

    def test_majority_vote_over_three_raters(self):
        from src.eval.build_f1_validation import majority_labels

        labels, split = majority_labels({
            "a": {1: True, 2: True}, "b": {1: True, 2: False},
            "c": {1: False, 2: False}})
        assert labels == {1: True, 2: False}
        assert split == 0

    def test_an_even_split_is_excluded_not_tie_broken(self):
        """
        Breaking a tie with one rater's answer -- or the model's -- would decide
        the contested rows using exactly the judgement under test.
        """
        from src.eval.build_f1_validation import majority_labels

        labels, split = majority_labels({"a": {1: True}, "b": {1: False}})
        assert labels == {}
        assert split == 1

    def test_agreement_needs_two_raters(self):
        from src.eval.build_f1_validation import human_agreement

        assert human_agreement({"a": {1: True}}) is None
        assert human_agreement({"a": {1: True, 2: False},
                                "b": {1: True, 2: True}}) == pytest.approx(0.5)

    def test_blank_and_missing_sheets_are_safe(self, tmp_path):
        from src.eval.build_f1_validation import read_labels

        assert read_labels(tmp_path / "absent.csv") == {}
        p = tmp_path / "blank.csv"
        p.write_text("row_id,text,reads_like_real_use_yes_no\n1,some text,\n",
                     encoding="utf-8")
        assert read_labels(p) == {}

    def test_label_spellings(self, tmp_path):
        from src.eval.build_f1_validation import read_labels

        p = tmp_path / "s.csv"
        p.write_text("row_id,reads_like_real_use_yes_no\n"
                     "1,Y\n2,no\n3,TRUE\n4,0\n5,maybe\n", encoding="utf-8")
        assert read_labels(p) == {1: True, 2: False, 3: True, 4: False}
