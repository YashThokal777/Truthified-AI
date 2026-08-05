"""
The SemEval verifier's job is to separate four things a mirror can hand you
that all look alike from a directory listing: real training data, a trial set,
an unlabelled competition input, and a lossy conversion.

Written against synthetic XML rather than the real files, so the tests run
without the corpus present and keep working if it moves.
"""

import pytest

from src.data.verify_semeval import classify, parse_xml, verify

TRAIN = """<sentences>{rows}</sentences>"""
ROW = """<sentence id="{i}"><text>the {t} is good</text>
<aspectTerms><aspectTerm term="{t}" polarity="{p}" from="4" to="8"/></aspectTerms>
</sentence>"""
ROW_NO_OFFSET = """<sentence id="{i}"><text>the {t} is good</text>
<aspectTerms><aspectTerm term="{t}" polarity="{p}"/></aspectTerms></sentence>"""
ROW_NO_POLARITY = """<sentence id="{i}"><text>the {t} is good</text>
<aspectTerms><aspectTerm term="{t}" from="4" to="8"/></aspectTerms></sentence>"""
ROW_BARE = """<sentence id="{i}"><text>the {t} is good</text></sentence>"""


def write(tmp_path, name, n, row=ROW, polarity="positive"):
    rows = "".join(row.format(i=i, t="battery", p=polarity) for i in range(n))
    p = tmp_path / name
    p.write_text(TRAIN.format(rows=rows), encoding="utf-8")
    return p


class TestClassify:
    def test_a_real_training_file(self, tmp_path):
        s = parse_xml(write(tmp_path, "Laptop_Train_v2.xml", 3000))
        v, probs = classify(s)
        assert v == "TRAIN"
        assert probs == []

    def test_a_trial_set_is_caught(self, tmp_path):
        """100 sentences against a 3,000-sentence train set: a 30x gap."""
        s = parse_xml(write(tmp_path, "laptops-trial.xml", 100))
        v, probs = classify(s)
        assert v == "TRIAL"
        assert any("TRIAL" in p for p in probs)

    def test_missing_offsets_are_caught(self, tmp_path):
        """
        The failure that stays invisible longest: category polarity still
        works, so nothing looks broken until aspect-TERM extraction is built.
        """
        s = parse_xml(write(tmp_path, "Laptop_Train_v2.xml", 3000,
                            row=ROW_NO_OFFSET))
        _, probs = classify(s)
        assert any("NO from/to offsets" in p for p in probs)

    def test_unlabelled_training_data_is_fatal(self, tmp_path):
        s = parse_xml(write(tmp_path, "Laptop_Train_v2.xml", 3000,
                            row=ROW_NO_POLARITY))
        v, probs = classify(s)
        assert v == "TRAIN"
        assert any("training data must be labelled" in p.lower() or
                   "TRAINING annotations have no polarity" in p for p in probs)

    def test_phase_a_without_annotations_is_expected_not_broken(self, tmp_path):
        """
        Phase A's task IS finding the terms, so its input carries none. A naive
        check calls this corrupt; it is the competition input, working as
        designed.
        """
        s = parse_xml(write(tmp_path, "Laptops_Test_Data_PhaseA.xml", 800,
                            row=ROW_BARE))
        v, probs = classify(s)
        assert v == "TEST-PHASE-A"
        assert any("EXPECTED for a Phase A" in p for p in probs)

    def test_phase_b_without_polarity_is_expected_not_broken(self, tmp_path):
        s = parse_xml(write(tmp_path, "Laptops_Test_Data_phaseB.xml", 800,
                            row=ROW_NO_POLARITY))
        v, probs = classify(s)
        assert v == "TEST-PHASE-B"
        assert any("EXPECTED for a Phase B" in p for p in probs)

    def test_unexpected_polarity_labels(self, tmp_path):
        s = parse_xml(write(tmp_path, "Laptop_Train_v2.xml", 3000,
                            polarity="mildly_annoyed"))
        _, probs = classify(s)
        assert any("unexpected polarity labels" in p for p in probs)


class TestVerdict:
    def test_train_present_but_no_gold_test(self, tmp_path):
        """
        The real Kaggle mirror's shape. A binary pass/fail called this
        unusable, which is wrong and was actively misleading -- the training
        data is complete; only the benchmark is missing.
        """
        write(tmp_path, "Laptop_Train_v2.xml", 3000)
        write(tmp_path, "Laptops_Test_Data_phaseB.xml", 800, row=ROW_NO_POLARITY)
        r = verify(tmp_path)
        assert r["trainable"] is True
        assert r["has_gold_test"] is False

    def test_duplicate_training_releases_are_flagged(self, tmp_path):
        """v1 and v2 differ by three sentences; using both double-counts."""
        write(tmp_path, "Restaurants_Train.xml", 3044)
        write(tmp_path, "Restaurants_Train_v2.xml", 3041)
        r = verify(tmp_path)
        assert r["duplicate_train_releases"]
        assert r["duplicate_train_releases"][0][0] == "restaurant"

    def test_only_trial_sets_is_not_trainable(self, tmp_path):
        write(tmp_path, "laptops-trial.xml", 100)
        write(tmp_path, "restaurants-trial.xml", 100)
        assert verify(tmp_path)["trainable"] is False

    def test_missing_directory(self, tmp_path):
        r = verify(tmp_path / "nope")
        assert r["files"] == []

    def test_directory_with_no_xml(self, tmp_path):
        """A CSV-only mirror: the conversion is where offsets get dropped."""
        (tmp_path / "Laptop_Train_v2.csv").write_text("a,b\n1,2\n", encoding="utf-8")
        r = verify(tmp_path)
        assert r["files"] == []
        assert "no .xml files" in r["reason"]
