"""
Tests for f1's fabrication detector.

The detector's headline number is an in-domain 0.95, and the whole point of this
module's design is that the 0.95 is NOT the interesting number -- E2 and the
stylometric confound are. So these pin the machinery that produces the
comparisons, not the accuracy itself, which depends on a 40k-row download.
"""

import collections

import numpy as np
import pytest

from src.intelligence.fake_detect import (
    SPLIT,
    roc_auc,
    stratified_split,
    stylometric_features,
)


class TestRocAuc:
    """
    REGRESSION. The first version summed, for each positive, the negatives
    ranked ABOVE it -- which counts DISCORDANT pairs and returns 1 - AUC. It
    reported 0.0100 next to 0.9461 accuracy, and those cannot both describe one
    model: an AUC that far below 0.5 means the scores are almost perfectly
    ANTI-correlated with the label, which a 94.6%-accurate threshold on those
    same scores rules out. Two numbers from the same run disagreeing is the
    cheapest bug signal there is, and it nearly shipped.
    """

    def test_perfect_separation_is_one(self):
        y = np.array([0, 0, 0, 1, 1, 1])
        assert roc_auc(np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9]), y) == pytest.approx(1.0)

    def test_perfectly_inverted_is_zero(self):
        """The value the bug produced. It must be reachable only by a model that
        genuinely ranks backwards."""
        y = np.array([0, 0, 0, 1, 1, 1])
        assert roc_auc(np.array([0.9, 0.8, 0.7, 0.3, 0.2, 0.1]), y) == pytest.approx(0.0)

    def test_all_ties_is_one_half(self):
        y = np.array([0, 1, 0, 1])
        assert roc_auc(np.full(4, 0.5), y) == pytest.approx(0.5)

    def test_agrees_with_the_pairwise_definition(self):
        """AUC is P(positive scores above negative), ties counted as half."""
        rng = np.random.default_rng(0)
        y = rng.integers(0, 2, 60)
        s = rng.random(60)
        pos, neg = s[y == 1], s[y == 0]
        brute = np.mean([(1.0 if p > n else 0.5 if p == n else 0.0)
                         for p in pos for n in neg])
        assert roc_auc(s, y) == pytest.approx(brute, abs=1e-9)

    def test_a_good_classifier_scores_above_half(self):
        rng = np.random.default_rng(1)
        y = np.concatenate([np.zeros(200, int), np.ones(200, int)])
        s = np.concatenate([rng.normal(0.3, 0.1, 200), rng.normal(0.7, 0.1, 200)])
        assert roc_auc(s, y) > 0.9

    def test_single_class_is_undefined(self):
        assert np.isnan(roc_auc(np.array([0.1, 0.9]), np.array([1, 1])))


class TestStylometricFeatures:
    """
    The confound experiment only means something if this block genuinely carries
    no lexical content. If a product word leaked in, "style alone scores 0.93"
    would not be evidence that the model is a machine-text detector.
    """

    def test_shape_and_determinism(self):
        X1, names = stylometric_features(["a great pillow", "terrible, broke fast"])
        X2, _ = stylometric_features(["a great pillow", "terrible, broke fast"])
        assert X1.shape == (2, len(names))
        assert np.array_equal(X1, X2)

    def test_carries_no_content_words(self):
        """Every feature is a length, a rate, or a FUNCTION word -- never a noun
        that says what the review is about."""
        _, names = stylometric_features(["x"])
        content = [n for n in names
                   if not n.startswith(("fw_", "punct_", "n_"))
                   and n not in {"words_per_sent", "word_len_mean", "word_len_sd",
                                 "type_token_ratio", "capitalised_word_rate",
                                 "upper_char_rate", "digit_char_rate",
                                 "long_word_rate"}]
        assert content == []

    def test_is_blind_to_topic(self):
        """
        Two texts differing ONLY in which content word they use must give
        identical style vectors.

        The nouns have to be the same length. Word length is a genuine style
        feature, so 'pillow' (6) vs 'blender' (7) legitimately moves n_chars and
        word_len_mean -- an earlier version of this test used that pair and
        failed for a reason that was about the fixture, not the code.
        """
        a, _ = stylometric_features(["I love this pillow. It is very soft."])
        b, _ = stylometric_features(["I love this webcam. It is very soft."])
        assert np.allclose(a, b)

    def test_separates_texts_that_differ_only_in_style(self):
        a, _ = stylometric_features(["Great!!! Love it!!! Best ever!!!"])
        b, _ = stylometric_features(
            ["The item arrived promptly and has performed adequately since."])
        assert not np.allclose(a, b)

    def test_empty_text_does_not_divide_by_zero(self):
        X, _ = stylometric_features(["", "   "])
        assert np.isfinite(X).all()


class TestStratifiedSplit:
    def test_partitions_without_overlap_or_loss(self):
        y = np.array([0] * 500 + [1] * 500)
        tr, ca, te = stratified_split(y)
        assert len(tr) + len(ca) + len(te) == len(y)
        assert set(tr) & set(ca) == set()
        assert set(tr) & set(te) == set()
        assert set(ca) & set(te) == set()

    def test_preserves_class_balance_in_every_split(self):
        y = np.array([0] * 500 + [1] * 500)
        for part in stratified_split(y):
            assert y[part].mean() == pytest.approx(0.5, abs=0.02)

    def test_respects_the_declared_fractions(self):
        y = np.array([0] * 500 + [1] * 500)
        tr, ca, te = stratified_split(y)
        for part, frac in zip((tr, ca, te), SPLIT):
            assert len(part) / len(y) == pytest.approx(frac, abs=0.02)

    def test_is_deterministic_for_a_seed(self):
        y = np.array([0] * 100 + [1] * 100)
        assert np.array_equal(stratified_split(y, seed=7)[0],
                              stratified_split(y, seed=7)[0])

    def test_a_calibration_split_actually_exists(self):
        """Isotonic must be fitted on data held out from BOTH training and test;
        a zero-length calibration split would silently mean fitting on train."""
        y = np.array([0] * 500 + [1] * 500)
        assert len(stratified_split(y)[1]) > 0


class TestOttFolds:
    """
    Ott ships a 5-fold split and the published protocol is cross-validation over
    it. load_ott must carry the fold, or cross_validate_ott silently degrades
    into a random split and the number stops being comparable to the literature.
    """

    def test_folds_are_carried_and_balanced(self):
        from src.intelligence.fake_detect import load_ott

        c = load_ott()
        folds = collections.Counter(c.group.tolist())
        assert len(folds) == 5, f"expected Ott's 5 folds, got {sorted(folds)}"
        assert set(folds.values()) == {320}, "Ott's folds are 320 each"

    def test_positive_class_is_human_deception(self):
        """The whole reason Ott matters: its positive class is people paid to
        lie, not a language model."""
        from src.intelligence.fake_detect import load_ott

        c = load_ott()
        assert int(c.y.sum()) == 800
        assert int((1 - c.y).sum()) == 800

    def test_a_fold_holdout_leaves_no_overlap(self):
        """Pinned because a leak here would inflate the only human-deception
        number the project has."""
        from src.intelligence.fake_detect import load_ott

        c = load_ott()
        import numpy as np

        for held in sorted(set(c.group)):
            test = set(np.where(c.group == held)[0].tolist())
            rest = set(np.where(c.group != held)[0].tolist())
            assert test and rest and not (test & rest)


class TestProductionWiring:
    """
    f1 is applied as a PIPELINE STEP, not from inside compute_trust_score.
    Same shape as credibility.apply_credibility, and for two reasons: the model
    is a heavy import and a ~10s train that several hundred unit tests must not
    trigger, and keeping it a step makes "was a real phi used?" answerable by
    reading the pipeline rather than by trusting a default.
    """

    def test_scoring_does_not_import_the_detector(self):
        """If compute_trust_score ever pulls this in, every test pays for it."""
        import inspect

        import src.trust.score as S

        src = inspect.getsource(S)
        assert "build_f1_detector" not in src
        assert "apply_fabrication" not in src

    def test_existing_phi_is_never_overwritten(self):
        """A phi from elsewhere -- a fixture, a future detector, a stored
        analysis -- is not this function's to replace."""
        from src.intelligence.fake_detect import apply_fabrication
        from src.preprocess.schema import OpinionUnit

        u = OpinionUnit(text="a review about the battery life", source="amazon",
                        timestamp=None, author_hash="a", rating=4.0,
                        product_id="p")
        u.fabrication_prob = 0.123
        apply_fabrication([u])
        assert u.fabrication_prob == 0.123

    def test_disabling_the_flag_scores_nothing(self):
        from src.preprocess.schema import OpinionUnit
        import src.intelligence.fake_detect as FD

        u = OpinionUnit(text="a review about the battery life", source="amazon",
                        timestamp=None, author_hash="a", rating=4.0,
                        product_id="p")
        old = FD.F1_ENABLED
        FD.F1_ENABLED = False
        try:
            assert FD.apply_fabrication([u]) == 0
            assert u.fabrication_prob is None
        finally:
            FD.F1_ENABLED = old

    def test_provenance_names_the_measured_transfer(self):
        """
        The caveat must travel with the number, not live only in a commit.

        Strengthened 2026-08-04: the transfer is no longer merely unvalidated,
        it is MEASURED AND FAILED (E9b, AUC 0.550). Quoting the 0.905 without
        the 0.550 beside it is the specific misreading this pins against, so
        both numbers are required.

        Strengthened again 2026-08-20: the LLM-based E9b finding this test
        used to flag as "UNVALIDATED" has since been replicated by three real
        human annotators (data/annotation/f1_validation_provenance.md) and
        confirmed, not overturned -- precision 0.375, recall 0.097. The
        provenance string must carry THAT number now, not the stale
        "awaits human replication" wording.
        """
        from src.intelligence.fake_detect import F1_PROVENANCE

        assert "Ott" in F1_PROVENANCE
        assert "0.905" in F1_PROVENANCE
        assert "0.550" in F1_PROVENANCE
        assert "0.375" in F1_PROVENANCE  # human-confirmed precision, not the LLM estimate
        assert "heuristic_fabrication" in F1_PROVENANCE  # names what replaced it

    def test_f1_is_disabled_until_a_human_replication_clears_it(self):
        """
        E9b: phi is near-chance on this corpus and phi is not confined to f1 --
        it sets the credible subset and omega for f2/f4/f5/f6. This pins the
        DEFAULT so switching f1 back on has to be a deliberate edit that
        confronts this test, rather than a flag that drifts True again.
        """
        import src.intelligence.fake_detect as FD

        assert FD.F1_ENABLED is False

    def test_empty_input_is_safe(self):
        from src.intelligence.fake_detect import apply_fabrication

        assert apply_fabrication([]) == 0


class TestDetectorCache:
    """
    Training costs 97 seconds, measured. That is irrelevant to a batch score and
    fatal to the demo, which is a fresh process per query -- a panel typing a
    product name would wait a minute and a half. The cache brings that to ~4s.

    The risk it introduces is a stale model producing a wrong phi that looks
    exactly like a right one, so the key is version + seed and a mismatch
    retrains rather than loading.

    EVERY TEST HERE STUBS build_f1_detector. An earlier version did not, and the
    three miss-paths each fell through to a real 97-second train -- five minutes
    to test a dictionary lookup, in a suite that runs in seven seconds.
    """

    @staticmethod
    def _write(cache, version, seed, payload="STALE"):
        import pickle

        with cache.open("wb") as f:
            pickle.dump({"version": version, "seed": seed, "detector": payload}, f)

    @staticmethod
    def _stub(monkeypatch):
        """Replace training with a sentinel, so a miss is instant and visible."""
        import src.intelligence.fake_detect as FD

        monkeypatch.setattr(FD, "build_f1_detector", lambda *a, **k: "TRAINED")
        monkeypatch.setattr(FD, "_DETECTOR", None)
        return FD

    def test_a_version_mismatch_retrains(self, tmp_path, monkeypatch):
        FD = self._stub(monkeypatch)
        cache = tmp_path / "d.pkl"
        self._write(cache, FD.DETECTOR_VERSION + 1, FD.SEED)
        assert FD.get_detector(cache=cache) == "TRAINED"

    def test_a_seed_mismatch_retrains(self, tmp_path, monkeypatch):
        FD = self._stub(monkeypatch)
        cache = tmp_path / "d.pkl"
        self._write(cache, FD.DETECTOR_VERSION, FD.SEED + 1)
        assert FD.get_detector(cache=cache) == "TRAINED"

    def test_a_corrupt_cache_retrains_instead_of_crashing(self, tmp_path, monkeypatch):
        """A truncated pickle must not end a live demo."""
        FD = self._stub(monkeypatch)
        cache = tmp_path / "d.pkl"
        cache.write_bytes(b"not a pickle")
        assert FD.get_detector(cache=cache) == "TRAINED"

    def test_a_matching_cache_is_used(self, tmp_path, monkeypatch):
        FD = self._stub(monkeypatch)
        cache = tmp_path / "d.pkl"
        self._write(cache, FD.DETECTOR_VERSION, FD.SEED, payload="CACHED")
        assert FD.get_detector(cache=cache) == "CACHED"

    def test_a_miss_writes_the_cache_for_next_time(self, tmp_path, monkeypatch):
        FD = self._stub(monkeypatch)
        cache = tmp_path / "sub" / "d.pkl"
        assert FD.get_detector(cache=cache) == "TRAINED"
        assert cache.exists(), "the whole point is that the next process is fast"

    def test_cache_none_disables_persistence(self, tmp_path, monkeypatch):
        FD = self._stub(monkeypatch)
        assert FD.get_detector(cache=None) == "TRAINED"
        assert not list(tmp_path.iterdir())
