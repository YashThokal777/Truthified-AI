"""
E5's two tools: the evidence packets annotators read, and the agreement
statistic that decides whether their ratings mean anything.

What is pinned here is what would silently invalidate the study: annotators
seeing different units, the packets leaking the system's own output, and an
alpha that does not behave like an agreement coefficient.
"""

import csv
from datetime import datetime, timedelta, timezone

import pytest

from src.eval.build_annotation_packets import (
    build_html,
    sample_across_time,
)
from src.eval.score_annotation import (
    ALPHA_FLOOR,
    analyse,
    annotator_qa,
    krippendorff_alpha_ordinal,
    load_ratings,
    per_factor_correlations,
    refusal_gate_analysis,
    unsupported_claims,
)

BASE = datetime(2020, 1, 1, tzinfo=timezone.utc)


class U:
    def __init__(self, day=None, text="a review of the product", source="amazon",
                 rating=4.0, author="a1"):
        self.timestamp = None if day is None else BASE + timedelta(days=day)
        self.text = text
        self.source = source
        self.rating = rating
        self.author_hash = author
        self.verified_purchase = True
        self.helpful_vote = 0


class TestSampling:
    def test_all_annotators_get_identical_units(self):
        """
        THE PROPERTY THE STUDY RESTS ON. If each annotator saw a different
        sample, alpha would count sampling variation as disagreement and a low
        value could not be distinguished from an unclear rubric.
        """
        units = [U(day=d) for d in range(200)]
        assert [id(u) for u in sample_across_time(units, 20)] == \
               [id(u) for u in sample_across_time(units, 20)]

    def test_spans_the_whole_date_range(self):
        """
        Taking the first or top-voted N would hide clustering -- the exact cue
        the rubric asks annotators to judge ("many reviews within a few days").
        """
        units = [U(day=d) for d in range(365)]
        got = sample_across_time(units, 20)
        days = [(u.timestamp - BASE).days for u in got]
        assert min(days) < 30 and max(days) > 330

    def test_returns_everything_when_below_the_cap(self):
        units = [U(day=d) for d in range(5)]
        assert len(sample_across_time(units, 20)) == 5

    def test_undated_units_are_kept_not_dropped(self):
        """
        Flipkart supplies no timestamps. Dropping them would remove a whole
        source from what the annotator rates, misrepresenting the evidence base.
        """
        units = [U(day=d) for d in range(100)] + [U(day=None) for _ in range(10)]
        got = sample_across_time(units, 20)
        assert any(u.timestamp is None for u in got)

    def test_respects_the_cap(self):
        units = [U(day=d) for d in range(500)]
        assert len(sample_across_time(units, 20)) <= 20

    def test_empty_input(self):
        assert sample_across_time([], 20) == []


class TestPacketBlinding:
    def test_packet_contains_no_system_output(self):
        """
        E5 tests whether the score agrees with human judgement. A human who has
        seen the score is no longer independent of it.
        """
        products = [{"product_id": "P1", "title": "A Thing", "n_units": "40",
                     "sources": "amazon:40"}]
        html = build_html(products, {"P1": [U(day=1)]}).lower()
        for leak in ("trust score", "trust_score", "f1=", "f5=", "fabrication_prob",
                     "sentiment_label", "confidence interval"):
            assert leak not in html, leak

    def test_packet_shows_the_rubric_cues(self):
        """Ratings, dates and an author tag are all named cues in RUBRIC.txt."""
        products = [{"product_id": "P1", "title": "A Thing", "n_units": "2",
                     "sources": "amazon:2"}]
        html = build_html(products, {"P1": [U(day=1, rating=5.0)]})
        assert "2020-01-02" in html
        assert "★" in html
        assert "A1" in html

    def test_same_author_gets_one_tag_across_their_units(self):
        products = [{"product_id": "P1", "title": "T", "n_units": "3",
                     "sources": "amazon:3"}]
        units = [U(day=1, author="x"), U(day=2, author="x"), U(day=3, author="y")]
        html = build_html(products, {"P1": units})
        assert html.count("A1") == 2 and html.count("A2") == 1

    def test_text_is_escaped(self):
        products = [{"product_id": "P1", "title": "T", "n_units": "1",
                     "sources": "amazon:1"}]
        html = build_html(products, {"P1": [U(day=1, text="<script>bad()</script>")]})
        assert "<script>" not in html


def spread(mapping):
    return {"a": dict(mapping), "b": dict(mapping), "c": dict(mapping)}


class TestKrippendorff:
    def test_perfect_agreement_is_one(self):
        assert krippendorff_alpha_ordinal(
            spread({f"p{i}": (i % 7) + 1 for i in range(30)})) == pytest.approx(1.0)

    def test_random_ratings_are_near_zero(self):
        import random
        random.seed(0)
        r = {k: {f"p{i}": random.randint(1, 7) for i in range(60)} for k in "abc"}
        assert abs(krippendorff_alpha_ordinal(r)) < 0.25

    def test_systematic_disagreement_is_negative(self):
        r = {"a": {f"p{i}": (i % 7) + 1 for i in range(30)},
             "b": {f"p{i}": 7 - (i % 7) for i in range(30)}}
        assert krippendorff_alpha_ordinal(r) < 0

    def test_ordinal_metric_beats_nominal_on_near_misses(self):
        """
        Off-by-one on a 7-point scale is near-agreement. A nominal metric would
        score it as total disagreement and could send a perfectly usable
        annotation back for a re-rate it did not need.
        """
        near = {"a": {f"p{i}": (i % 7) + 1 for i in range(40)},
                "b": {f"p{i}": min(7, (i % 7) + 1 + (i % 2)) for i in range(40)}}
        assert krippendorff_alpha_ordinal(near) > 0.7

    def test_no_pairable_units(self):
        a = krippendorff_alpha_ordinal({"a": {"p1": 5}})
        assert a != a  # NaN


class TestAnalyse:
    def test_alpha_gates_the_validity_claim(self):
        """
        The rubric fixes the floor in advance. `alpha_passes` is what the report
        must consult before quoting a correlation.
        """
        import random
        random.seed(1)
        r = {k: {f"p{i}": random.randint(1, 7) for i in range(40)} for k in "abc"}
        out = analyse(r, {f"p{i}": 50 + i for i in range(40)})
        assert out["alpha_passes"] is False
        assert out["alpha_floor"] == ALPHA_FLOOR

    def test_reports_correlation_when_agreement_is_good(self):
        r = spread({f"p{i}": (i % 7) + 1 for i in range(40)})
        out = analyse(r, {f"p{i}": 10 * ((i % 7) + 1) for i in range(40)})
        assert out["alpha_passes"] is True
        assert out["spearman_human_vs_score"] > 0.95


def write_sheet(tmp_path, name, rows):
    p = tmp_path / name
    with p.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, ["product_id", "title", "n_units", "sources",
                               "trust_rating_1_7", "justification", "notes"])
        w.writeheader()
        w.writerows(rows)
    return p


def sheet_rows(ratings, units=None, just=None):
    out = []
    for i, r in enumerate(ratings):
        out.append({"product_id": f"p{i}", "title": f"T{i}",
                    "n_units": (units[i] if units else 50 + i),
                    "sources": "amazon:50",
                    "trust_rating_1_7": r,
                    "justification": (just[i] if just else f"reason number {i} here"),
                    "notes": ""})
    return out


class TestAnnotatorQA:
    """
    QA runs BEFORE agreement. Catching a misread rubric at that point is the
    difference between a fixable problem and a contaminated study -- and with a
    fixed deadline it is also the difference between re-rating and not shipping.
    """

    def test_a_good_annotator_passes(self, tmp_path):
        write_sheet(tmp_path, "annotation_a.csv",
                    sheet_rows([(i % 7) + 1 for i in range(40)]))
        q = annotator_qa(tmp_path, sheets=("annotation_a.csv",))["a"]
        assert q["passes"]
        assert q["scale_points_used"] == 7

    def test_rating_evidence_volume_is_caught(self, tmp_path):
        """
        THE CLASSIC FAILURE of this construct, and it cannot be caught by eye
        because it correlates with the real thing -- more evidence genuinely IS
        more trustworthy. Annotator A measured +0.38, the right magnitude.
        """
        ratings = [(i % 7) + 1 for i in range(40)]
        units = [r * 100 for r in ratings]  # rating IS volume
        write_sheet(tmp_path, "annotation_a.csv", sheet_rows(ratings, units=units))
        q = annotator_qa(tmp_path, sheets=("annotation_a.csv",))["a"]
        assert not q["passes"]
        assert any("n_units" in p for p in q["problems"])

    def test_an_unengaged_scale_is_caught(self, tmp_path):
        write_sheet(tmp_path, "annotation_a.csv",
                    sheet_rows([4, 4, 4, 5, 4, 5] * 6))
        q = annotator_qa(tmp_path, sheets=("annotation_a.csv",))["a"]
        assert not q["passes"]
        assert any("scale points" in p for p in q["problems"])

    def test_templated_justifications_are_caught(self, tmp_path):
        write_sheet(tmp_path, "annotation_a.csv",
                    sheet_rows([(i % 7) + 1 for i in range(40)],
                               just=["looks fine to me"] * 40))
        q = annotator_qa(tmp_path, sheets=("annotation_a.csv",))["a"]
        assert not q["passes"]
        assert any("distinct justifications" in p for p in q["problems"])

    def test_missing_justifications_are_caught(self, tmp_path):
        write_sheet(tmp_path, "annotation_a.csv",
                    sheet_rows([(i % 7) + 1 for i in range(40)],
                               just=[""] * 40))
        q = annotator_qa(tmp_path, sheets=("annotation_a.csv",))["a"]
        assert any("no justification" in p for p in q["problems"])

    def test_an_unstarted_sheet_is_not_a_failure(self, tmp_path):
        write_sheet(tmp_path, "annotation_a.csv", sheet_rows([""] * 20))
        q = annotator_qa(tmp_path, sheets=("annotation_a.csv",))["a"]
        assert q["n_rated"] == 0


class TestRefusalGate:
    """
    The 10 products with no trust score are not lost data. A refusal is a
    first-class output of compute_trust_score, and this is the only direct test
    of whether it is a CORRECT one.
    """

    def test_detects_that_refusals_are_rated_lower(self):
        human = {f"r{i}": 2.0 + (i % 3) * 0.5 for i in range(10)}
        human.update({f"s{i}": 4.0 + (i % 3) * 0.5 for i in range(50)})
        trust = {f"s{i}": 60.0 for i in range(50)}
        g = refusal_gate_analysis(human, trust)
        assert g["testable"]
        assert g["difference"] > 0
        assert g["gate_agrees_with_humans"]
        assert g["difference_ci"][0] > 0

    def test_reports_no_agreement_when_ratings_do_not_differ(self):
        human = {f"r{i}": 4.0 for i in range(10)}
        human.update({f"s{i}": 4.0 for i in range(50)})
        g = refusal_gate_analysis(human, {f"s{i}": 60.0 for i in range(50)})
        assert not g["gate_agrees_with_humans"]

    def test_not_testable_without_refusals(self):
        human = {f"s{i}": 4.0 for i in range(50)}
        assert refusal_gate_analysis(human, {f"s{i}": 60.0 for i in range(50)})[
            "testable"] is False


class TestPerFactorCorrelations:
    def test_reports_n_and_an_interval_per_factor(self):
        human = {f"p{i}": (i % 7) + 1.0 for i in range(50)}
        factors = {f"p{i}": {"f2": (i % 7) / 7.0,
                             "f5": 1.0 - (i % 7) / 7.0,
                             # f4 present on only a few, as in the real sample
                             "f4": 0.5 if i < 15 else None}
                   for i in range(50)}
        out = per_factor_correlations(human, factors)
        assert out["f2"]["n"] == 50 and out["f2"]["rho"] > 0.9
        assert out["f5"]["rho"] < -0.9
        assert out["f2"]["ci"][0] <= out["f2"]["rho"] <= out["f2"]["ci"][1]

    def test_a_constant_factor_is_named_not_reported_as_nan(self):
        """
        f3 is 1.0 for every product without a declared sponsored video, so on a
        60-product sample it is very nearly constant. Spearman is UNDEFINED
        there, not zero, and a bare NaN hides the reason.
        """
        human = {f"p{i}": (i % 7) + 1.0 for i in range(30)}
        factors = {f"p{i}": {"f3": 1.0} for i in range(30)}
        out = per_factor_correlations(human, factors)
        assert out["f3"]["testable"] is False
        assert "constant" in out["f3"]["reason"]

    def test_small_n_yields_a_wide_interval(self):
        """
        f4 is available on ~15 of the annotated products. The interval has to
        make that visible -- this is the E9b/E14 lesson applied to E5.
        """
        import random
        random.seed(0)
        human = {f"p{i}": float(random.randint(1, 7)) for i in range(15)}
        factors = {f"p{i}": {"f4": random.random()} for i in range(15)}
        out = per_factor_correlations(human, factors)
        assert out["f4"]["n"] == 15
        assert (out["f4"]["ci"][1] - out["f4"]["ci"][0]) > 0.5


class TestLoadRatings:
    def test_skips_blanks_and_out_of_range(self, tmp_path):
        p = tmp_path / "annotation_a.csv"
        with p.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, ["product_id", "trust_rating_1_7"])
            w.writeheader()
            for pid, v in (("p1", "5"), ("p2", ""), ("p3", "9"), ("p4", "x"),
                           ("p5", "1")):
                w.writerow({"product_id": pid, "trust_rating_1_7": v})
        got = load_ratings(tmp_path, sheets=("annotation_a.csv",))
        assert got["a"] == {"p1": 5.0, "p5": 1.0}

    def test_missing_sheet_is_not_an_error(self, tmp_path):
        assert load_ratings(tmp_path, sheets=("annotation_a.csv",)) == {}


class TestSheetIO:
    """
    B and C came back as .xlsx because annotators open the sheets in Excel.
    Converting once to CSV would create a second copy that goes stale the
    moment anyone re-opens the original -- so the loader reads the real file.
    """

    def test_reads_an_xlsx_sheet(self, tmp_path):
        import zipfile

        ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
        shared = ('<?xml version="1.0"?><sst xmlns="%s" count="4" uniqueCount="4">'
                  "<si><t>product_id</t></si><si><t>trust_rating_1_7</t></si>"
                  "<si><t>P1</t></si><si><t>5</t></si></sst>" % ns)
        sheet = ('<?xml version="1.0"?><worksheet xmlns="%s"><sheetData>'
                 '<row r="1"><c r="A1" t="s"><v>0</v></c>'
                 '<c r="B1" t="s"><v>1</v></c></row>'
                 '<row r="2"><c r="A2" t="s"><v>2</v></c>'
                 '<c r="B2"><v>5</v></c></row>'
                 "</sheetData></worksheet>" % ns)
        p = tmp_path / "annotation_a.xlsx"
        with zipfile.ZipFile(p, "w") as z:
            z.writestr("xl/sharedStrings.xml", shared)
            z.writestr("xl/worksheets/sheet1.xml", sheet)
        got = load_ratings(tmp_path, sheets=("annotation_a",))
        assert got["a"] == {"P1": 5.0}

    def test_csv_wins_when_both_formats_exist(self, tmp_path):
        from src.eval.sheet_io import find_sheet

        (tmp_path / "annotation_a.csv").write_text("x", encoding="utf-8")
        (tmp_path / "annotation_a.xlsx").write_text("y", encoding="utf-8")
        assert find_sheet(tmp_path, "annotation_a").suffix == ".csv"

    def test_both_formats_present_is_reported_not_resolved_silently(self, tmp_path):
        from src.eval.sheet_io import sheet_conflicts

        (tmp_path / "annotation_b.csv").write_text("x", encoding="utf-8")
        (tmp_path / "annotation_b.xlsx").write_text("y", encoding="utf-8")
        assert sheet_conflicts(tmp_path, ("annotation_a", "annotation_b")) == ["annotation_b"]


class TestUnsupportedClaims:
    """
    Every other QA check passed for an annotator whose ratings were unusable,
    because they all look at the RATINGS. This one asks whether the
    justification describes the evidence the annotator was given.
    """

    def test_flags_verified_buyers_where_there_are_none(self):
        rows = [{"product_id": "P1", "sources": "amazon:1,youtube:72",
                 "n_units": "73", "trust_rating_1_7": "6",
                 "justification": "Reviews come from many verified buyers over a "
                                  "good time span."}]
        assert len(unsupported_claims(rows)) == 1

    def test_scarcity_language_is_not_a_claim(self):
        """'only one verified Amazon review' is a correct observation."""
        rows = [{"product_id": "P1", "sources": "amazon:1,youtube:72",
                 "n_units": "73", "trust_rating_1_7": "2",
                 "justification": "Only one verified Amazon review; the rest is "
                                  "unrelated YouTube discussion."}]
        assert unsupported_claims(rows) == []

    def test_scarcity_is_scoped_to_the_sentence(self):
        """
        A hedge in a LATER sentence must not excuse an abundance claim in an
        earlier one -- vetoing on the whole justification let exactly this
        case through.
        """
        rows = [{"product_id": "P1", "sources": "amazon:1,youtube:72",
                 "n_units": "73", "trust_rating_1_7": "6",
                 "justification": "Reviews come from many verified buyers. "
                                  "A few mention durability concerns."}]
        assert len(unsupported_claims(rows)) == 1

    def test_a_well_supported_claim_is_not_flagged(self):
        rows = [{"product_id": "P1", "sources": "amazon:300", "n_units": "300",
                 "trust_rating_1_7": "6",
                 "justification": "Many verified buyers across several years, "
                                  "with specific and consistent detail."}]
        assert unsupported_claims(rows) == []
