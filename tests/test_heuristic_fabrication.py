"""
heuristic_fabrication's vote semantics and combiner selection.

This module previously had zero pytest coverage -- only its own
`--self-test` script, which pytest never runs -- and its score-only
functions gave no way to check the ABSTAIN/CLEAN/FIRED distinction the
label-model combiner (HEURISTIC_COMBINER == "dawid_skene") depends on.
That distinction is the whole point: max() cannot tell "this signal
checked and found nothing" from "this signal never ran", and these tests
pin that the vote functions CAN, for every one of the five signals.
"""

from datetime import datetime, timedelta, timezone

import pytest

from src.intelligence import heuristic_fabrication as HF
from src.intelligence.label_model import ABSTAIN, VOTE_CLEAN, VOTE_FIRED
from src.preprocess.schema import OpinionUnit

BASE = datetime(2026, 1, 1, tzinfo=timezone.utc)


def unit(text, author_hash="auth0000", product_id="P1", rating=None,
         sentiment_label=None, ts=None, inherited=False, source="amazon",
         account_age_days=None, verified_purchase=None, author_karma=None,
         phi=None):
    return OpinionUnit(
        text=text, source=source, timestamp=ts or BASE,
        author_hash=author_hash, rating=rating, product_id=product_id,
        sentiment_label=sentiment_label, timestamp_inherited=inherited,
        account_age_days=account_age_days, verified_purchase=verified_purchase,
        author_karma=author_karma, fabrication_prob=phi,
    )


GROUNDED = "arrived after 3 days and works better than the old one I had"
GENERIC = ("Great product good quality works well as described highly "
           "recommend value for money fast delivery good product")
SHORT = "Nice one."


class TestRatingSentimentMismatchVote:
    def test_abstains_without_a_rating(self):
        assert HF._rating_sentiment_mismatch_vote(
            unit("fine", sentiment_label="negative")) == (ABSTAIN, None)

    def test_abstains_without_a_sentiment_label(self):
        assert HF._rating_sentiment_mismatch_vote(unit("fine", rating=5.0)) == (ABSTAIN, None)

    def test_clean_when_rating_and_sentiment_are_ordinary(self):
        vote, score = HF._rating_sentiment_mismatch_vote(
            unit("decent", rating=4.0, sentiment_label="negative"))
        assert vote == VOTE_CLEAN and score is None

    def test_fires_on_five_star_negative(self):
        vote, score = HF._rating_sentiment_mismatch_vote(
            unit("terrible", rating=5.0, sentiment_label="negative"))
        assert vote == VOTE_FIRED and score == 0.7

    def test_score_function_matches_the_vote_functions_score(self):
        u = unit("terrible", rating=5.0, sentiment_label="negative")
        assert HF._rating_sentiment_mismatch(u) == HF._rating_sentiment_mismatch_vote(u)[1]


class TestTemplatedLanguageVote:
    def test_abstains_when_too_short_to_judge(self):
        assert HF._templated_language_vote(unit(SHORT)) == (ABSTAIN, None)

    def test_clean_when_grounded_detail_present(self):
        text = GENERIC + " " + GROUNDED
        vote, score = HF._templated_language_vote(unit(text))
        assert vote == VOTE_CLEAN and score is None

    def test_clean_when_long_but_not_generic_enough(self):
        text = ("The build feels sturdy and the buttons click satisfyingly "
                "when pressed during normal daily handling around the house")
        vote, score = HF._templated_language_vote(unit(text))
        assert vote == VOTE_CLEAN and score is None

    def test_fires_on_boilerplate_with_no_grounded_detail(self):
        vote, score = HF._templated_language_vote(unit(GENERIC))
        assert vote == VOTE_FIRED and score is not None

    def test_score_function_matches_the_vote_functions_score(self):
        u = unit(GENERIC)
        assert HF._templated_language_score(u) == HF._templated_language_vote(u)[1]


class TestTimingBurstVotes:
    def test_units_outside_the_eligible_population_abstain(self):
        """Non-Amazon, no timestamp, inherited timestamp, or a product with
        under 5 eligible units all fall outside this signal's scope
        entirely -- absent from the returned dict, i.e. ABSTAIN."""
        yt_unit = unit("fine", source="youtube", ts=BASE)
        votes = HF._timing_burst_votes([yt_unit])
        assert id(yt_unit) not in votes

        too_few = [unit(f"text {i}", author_hash=f"a{i}", ts=BASE + timedelta(days=i))
                   for i in range(3)]
        votes = HF._timing_burst_votes(too_few)
        assert all(id(u) not in votes for u in too_few)

    def test_eligible_slow_arrival_units_are_clean_not_absent(self):
        """Amazon units, real timestamps, enough of them, but spread out --
        this signal DID look and found no burst, which must be a real
        VOTE_CLEAN, not silence."""
        slow = [unit(f"review number {i} with some ordinary detail",
                     author_hash=f"a{i}", ts=BASE + timedelta(days=20 * i))
                for i in range(5)]
        votes = HF._timing_burst_votes(slow)
        assert all(votes.get(id(u)) == (VOTE_CLEAN, None) for u in slow)

    def test_a_genuine_tight_window_burst_fires(self):
        burst = [unit(f"burst text {i}", author_hash=f"b{i}",
                      ts=BASE + timedelta(minutes=10 * i)) for i in range(4)]
        baseline = [unit(f"baseline text {i}", author_hash=f"c{i}",
                         ts=BASE + timedelta(days=30 * i)) for i in range(1, 4)]
        votes = HF._timing_burst_votes(burst + baseline)
        assert all(votes[id(u)][0] == VOTE_FIRED for u in burst)

    def test_scores_dict_is_a_strict_subset_matching_max_combiner_shape(self):
        """_timing_burst_scores (the max()-combiner-facing function) must
        contain exactly the VOTE_FIRED units from _timing_burst_votes --
        the two must never disagree on which units fired."""
        burst = [unit(f"burst text {i}", author_hash=f"b{i}",
                      ts=BASE + timedelta(minutes=10 * i)) for i in range(4)]
        slow = [unit(f"slow text {i}", author_hash=f"a{i}",
                     ts=BASE + timedelta(days=20 * i)) for i in range(4)]
        all_units = burst + slow
        votes = HF._timing_burst_votes(all_units)
        scores = HF._timing_burst_scores(all_units)
        fired_ids = {uid for uid, (v, _) in votes.items() if v == VOTE_FIRED}
        assert set(scores.keys()) == fired_ids


class TestNewAccountVote:
    def test_abstains_with_no_account_age_concept(self):
        assert HF._new_account_no_detail_vote(unit(GENERIC, source="amazon")) == (ABSTAIN, None)

    def test_abstains_for_an_established_account(self):
        assert HF._new_account_no_detail_vote(
            unit(GENERIC, source="reddit", account_age_days=1200)) == (ABSTAIN, None)

    def test_abstains_when_new_but_too_short_to_judge(self):
        assert HF._new_account_no_detail_vote(
            unit(SHORT, source="reddit", account_age_days=2)) == (ABSTAIN, None)

    def test_clean_when_new_and_long_but_grounded(self):
        text = GENERIC + " " + GROUNDED
        vote, score = HF._new_account_no_detail_vote(
            unit(text, source="reddit", account_age_days=2))
        assert vote == VOTE_CLEAN and score is None

    def test_fires_on_new_account_vague_and_long(self):
        vote, score = HF._new_account_no_detail_vote(
            unit(GENERIC, source="reddit", account_age_days=2))
        assert vote == VOTE_FIRED and score == 0.5


class TestCollectVotes:
    def test_duplicate_signal_never_abstains(self):
        """Signal (a) runs unconditionally on every unit in the batch --
        every row's first vote must be FIRED or CLEAN, never ABSTAIN."""
        units = [unit(f"unique independent text about the product, item {i}",
                      author_hash=f"a{i}") for i in range(6)]
        rows = HF._collect_votes(units)
        assert all(votes[0] in (VOTE_FIRED, VOTE_CLEAN) for _, votes, _ in rows)

    def test_trust_exemption_is_abstain_not_clean(self):
        """A verified-purchase unit that WOULD have fired signal (b) must
        show ABSTAIN there, not VOTE_CLEAN -- exemption means the signal
        deliberately did not look, which is not "looked and found
        nothing"."""
        exempt = unit("terrible, broke immediately", rating=5.0,
                      sentiment_label="negative", verified_purchase=True)
        rows = HF._collect_votes([exempt])
        _, votes, _ = rows[0]
        _, b_vote, c_vote, _, e_vote = votes
        assert b_vote is ABSTAIN

    def test_non_exempt_unit_with_the_same_shape_still_fires(self):
        control = unit("terrible, broke immediately", rating=5.0,
                       sentiment_label="negative", verified_purchase=False)
        rows = HF._collect_votes([control])
        _, votes, _ = rows[0]
        assert votes[1] == VOTE_FIRED


class TestCombinerSelection:
    """apply_heuristic_fabrication's choice of combiner. HEURISTIC_COMBINER
    is a module global -- every test restores it, since it's meant to be
    an operator's deliberate choice, not something one test can leak into
    the next."""

    @pytest.fixture(autouse=True)
    def _restore_combiner(self):
        prior = HF.HEURISTIC_COMBINER
        yield
        HF.HEURISTIC_COMBINER = prior

    def test_default_combiner_is_max(self):
        assert HF.HEURISTIC_COMBINER == "max"

    def test_max_is_used_when_selected_regardless_of_corpus_size(self):
        HF.HEURISTIC_COMBINER = "max"
        units = [unit(GENERIC, author_hash="only")]
        n = HF.apply_heuristic_fabrication(units)
        assert n == 1
        assert units[0].fabrication_prob == HF._templated_language_score(units[0])

    def test_dawid_skene_falls_back_to_max_below_the_minimum_corpus_size(self):
        """Too few units to fit five confusion matrices from -- must
        degrade to max(), not crash and not fit on noise."""
        HF.HEURISTIC_COMBINER = "dawid_skene"
        assert HF.MIN_UNITS_FOR_LABEL_MODEL > 1
        units = [unit(GENERIC, author_hash="only")]
        n = HF.apply_heuristic_fabrication(units)
        assert n == 1
        assert units[0].fabrication_prob == HF._templated_language_score(units[0])

    def test_dawid_skene_runs_above_the_minimum_and_scores_the_clear_case_low(self):
        """Above the size floor, a unit every signal actually examined and
        cleared should score LOW under the label model -- the structural
        claim label_model.py's own docstring makes, exercised here through
        the real signal functions rather than synthetic votes."""
        HF.HEURISTIC_COMBINER = "dawid_skene"
        rng_units = []
        for i in range(HF.MIN_UNITS_FOR_LABEL_MODEL + 10):
            text = f"the build quality feels solid after {i + 1} weeks of daily use so far"
            rng_units.append(unit(text, author_hash=f"a{i}",
                                  ts=BASE + timedelta(days=3 * i),
                                  rating=4.0, sentiment_label="positive"))
        # One unit every signal actually clears: real rating/sentiment
        # agreement, grounded detail, no cluster, no burst, no new-account
        # flag (Amazon has none).
        clean_unit = rng_units[0]

        n = HF.apply_heuristic_fabrication(rng_units)
        assert n >= 1
        assert clean_unit.fabrication_prob is not None
        assert clean_unit.fabrication_prob < 0.3

    def test_never_overwrites_an_existing_fabrication_prob(self):
        """Same contract as fake_detect.apply_fabrication, unchanged by
        which combiner is selected."""
        for combiner in ("max", "dawid_skene"):
            HF.HEURISTIC_COMBINER = combiner
            pre_scored = unit(GENERIC, phi=0.01)
            n = HF.apply_heuristic_fabrication([pre_scored])
            assert n == 0
            assert pre_scored.fabrication_prob == 0.01


class TestExaminedAndClearedScoresZero:
    """
    REGRESSION, 2026-09-06. The max() combiner used to write a
    fabrication_prob ONLY when a signal fired, so a unit every signal had
    examined and cleared was left at None and dropped from f1's average
    entirely -- making f1 the mean phi of the FLAGGED units alone, not of
    the examined set Eq. 5 (and docs/methodology.md 3.1) specify. Measured
    consequence on the real corpus: f1 never exceeded 0.416 on any product.

    The distinction that must survive: cleared (phi = 0.0) is not the same
    as unexamined (phi stays None).
    """

    @pytest.fixture(autouse=True)
    def _restore_combiner(self):
        prior = HF.HEURISTIC_COMBINER
        HF.HEURISTIC_COMBINER = "max"
        yield
        HF.HEURISTIC_COMBINER = prior

    def test_a_cleared_unit_scores_zero_not_none(self):
        u = unit(GROUNDED, author_hash="solo", rating=4.0,
                 sentiment_label="positive")
        votes = HF._collect_votes([u])[0][1]
        assert VOTE_FIRED not in votes, "fixture must not trip any signal"
        assert VOTE_CLEAN in votes, "at least one signal must actually examine it"

        n = HF.apply_heuristic_fabrication([u])
        assert n == 1
        assert u.fabrication_prob == 0.0

    def test_a_unit_no_signal_could_examine_stays_none(self):
        """
        Absence of evidence is still not evidence of authenticity, so the
        phi = 0.0 branch must not reach a unit nothing looked at.

        The only such unit is one with no text: signal (a) never abstains
        (it clusters the whole batch unconditionally), so any unit carrying
        text is examined by at least one signal by construction. A
        text-less unit never enters `todo` at all and keeps phi = None,
        which keeps it out of f1's average.
        """
        u = unit("", author_hash="solo", rating=4.0, sentiment_label="positive")
        n = HF.apply_heuristic_fabrication([u])
        assert n == 0
        assert u.fabrication_prob is None

    def test_every_unit_carrying_text_is_examined_by_at_least_one_signal(self):
        """States the property the test above depends on, so that a future
        change making signal (a) abstain fails HERE with a clear reason
        rather than silently turning phi = 0.0 into an assumption."""
        for u in (unit(SHORT, author_hash="s1"),
                  unit(GROUNDED, author_hash="s2"),
                  unit(GENERIC, author_hash="s3")):
            votes = HF._collect_votes([u])[0][1]
            assert any(v is not ABSTAIN for v in votes)

    def test_f1_reaches_one_when_every_unit_is_cleared(self):
        """The end-to-end point of the fix: a product whose evidence no
        signal objects to must be able to report full authenticity. Before
        this change f1 returned None here."""
        from src.trust.factors import f1_authenticity

        # Texts must be genuinely DISSIMILAR: near-identical strings across
        # accounts are exactly what signal (a) exists to catch, and a
        # templated fixture would fire it (measured: dup score 0.961).
        texts = [
            "battery still holds a full day after three weeks of daily use",
            "the hinge creaks a little when opening but nothing has loosened",
            "screen is dimmer outdoors than I hoped, fine indoors though",
            "shipped in two days, packaging was dented but contents were okay",
            "paired with my old headset on the first try, no driver needed",
            "fan noise picks up under load, quiet the rest of the time",
            "keyboard travel feels shallow compared to the model it replaced",
            "ran a week of video calls on it without a single dropout",
            "the finish picks up fingerprints, a cloth sorts it out",
            "weight is noticeable in a backpack on a long commute",
            "setup took about ten minutes including the account step",
            "port placement on the left edge is awkward for my desk layout",
        ]
        units = [unit(t, author_hash=f"a{i}", ts=BASE + timedelta(days=3 * i),
                      rating=4.0, sentiment_label="positive")
                 for i, t in enumerate(texts)]
        HF.apply_heuristic_fabrication(units)
        assert all(u.fabrication_prob == 0.0 for u in units)
        assert f1_authenticity(units) == 1.0

    def test_a_fired_unit_still_wins_over_a_cleared_one(self):
        """phi = 0.0 must not mask real suspicion: the flagged unit keeps
        its score and f1 falls below 1.0."""
        from src.trust.factors import f1_authenticity

        units = [unit(GROUNDED, author_hash=f"a{i}", rating=4.0,
                      sentiment_label="positive") for i in range(6)]
        units.append(unit(GENERIC, author_hash="spam", rating=5.0,
                          sentiment_label="positive"))
        HF.apply_heuristic_fabrication(units)
        assert units[-1].fabrication_prob > 0.0
        f1 = f1_authenticity(units)
        assert f1 is not None and 0.0 < f1 < 1.0
