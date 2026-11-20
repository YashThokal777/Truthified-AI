"""
ABSA's clause logic and the pipeline step, without loading a transformer.

`analyse` is injected everywhere, so these tests pin the part that is ours --
which clause a given aspect is scored on, and how several mentions of one
aspect combine -- rather than the sentiment model, which E3a already measured.
"""

import pytest

from src.intelligence.absa import (
    apply_absa,
    aspect_spans,
    aspects_in,
    clause_for,
    load_semeval,
    polarities_for_unit,
)


def fake_analyse(scores_by_substring):
    """analyse() that keys off a substring, so tests state intent directly."""
    def analyse(texts):
        out = []
        for t in texts:
            hit = next((s for sub, s in scores_by_substring.items() if sub in t.lower()),
                       {"positive": 0.1, "neutral": 0.8, "negative": 0.1})
            out.append({"scores": hit})
        return out
    return analyse


POS = {"positive": 0.9, "neutral": 0.07, "negative": 0.03}
NEG = {"positive": 0.03, "neutral": 0.07, "negative": 0.9}


class TestClauseFor:
    def test_splits_on_a_contrastive_conjunction(self):
        """
        The case ABSA exists for: one sentence, two aspects, opposite
        polarities. Any method handing the whole sentence to a document-level
        classifier gets both wrong in the same direction.
        """
        t = "The sound is great but the battery life is terrible"
        assert clause_for(t, 4, 9) == "The sound is great"
        assert clause_for(t, 26, 38) == "the battery life is terrible"

    def test_strips_the_trailing_conjunction(self):
        """
        Boundaries are taken at match END, so the left clause keeps the 'but'
        that belongs to the next one -- and a trailing 'but' drags a positive
        clause toward neutral in exactly the sentences that matter most.
        """
        assert not clause_for("Sound is great but battery dies", 0, 5).endswith("but")

    def test_splits_on_terminators(self):
        t = "Battery is awful. The screen is lovely."
        assert "screen" in clause_for(t, 22, 28)
        assert "awful" not in clause_for(t, 22, 28)

    def test_falls_back_to_full_text_on_a_bad_span(self):
        t = "some review text"
        assert clause_for(t, 500, 600) == t
        assert clause_for(t, -5, 2) == t

    def test_empty_text(self):
        assert clause_for("", 0, 1) == ""

    def test_single_clause_returns_the_sentence(self):
        t = "the battery life is good"
        assert clause_for(t, 4, 16) == t


class TestAspectMatching:
    def test_finds_taxonomy_aspects(self):
        assert "battery" in aspects_in("the battery lasts two days")
        assert "sound" in aspects_in("bass is punchy")
        assert "price" in aspects_in("great value for money")

    def test_no_aspects_in_unrelated_text(self):
        assert aspects_in("arrived on time, thanks") == set()

    def test_spans_are_ordered_by_position(self):
        spans = aspect_spans("the sound is great but the battery is weak")
        assert [a for a, _, _ in spans] == ["sound", "battery"]


class TestPolaritiesForUnit:
    def test_two_aspects_get_opposite_polarities(self):
        """The end-to-end version of the clause test."""
        analyse = fake_analyse({"great": POS, "terrible": NEG})
        got = polarities_for_unit(
            "The sound is great but the battery is terrible", analyse)
        assert got == {"sound": "positive", "battery": "negative"}

    def test_no_aspects_yields_nothing(self):
        assert polarities_for_unit("arrived quickly", fake_analyse({})) == {}

    def test_a_confident_polarity_beats_a_later_neutral(self):
        """
        'battery died in a week' plus a bland later mention is not neutral
        about the battery. Neutral is halved so it never outranks a confident
        verdict.
        """
        analyse = fake_analyse({"died": NEG})
        got = polarities_for_unit(
            "The battery died in a week. Battery compartment is at the back.",
            analyse)
        assert got["battery"] == "negative"

    def test_empty_text(self):
        assert polarities_for_unit("", fake_analyse({})) == {}


class TestApplyAbsa:
    class Unit:
        def __init__(self, text, source="amazon"):
            self.text = text
            self.source = source
            self.aspect_polarities = None

    def test_fills_units_and_counts_them(self):
        us = [self.Unit("the sound is great"), self.Unit("no opinion here")]
        analyse = fake_analyse({"great": POS})
        assert apply_absa(us, analyse=analyse) == 1
        assert us[0].aspect_polarities == {"sound": "positive"}
        assert us[1].aspect_polarities is None

    def test_existing_values_are_never_overwritten(self):
        u = self.Unit("the sound is great")
        u.aspect_polarities = {"sound": "negative"}
        assert apply_absa([u], analyse=fake_analyse({"great": POS})) == 0
        assert u.aspect_polarities == {"sound": "negative"}

    def test_empty_input_is_safe(self):
        assert apply_absa([], analyse=fake_analyse({})) == 0


class TestAbsaModelFlag:
    """
    ABSA_MODEL selects the default `analyse` when none is injected -- see
    that constant's own comment for why it is "deberta" (E22, official
    SemEval-2014 test gold).
    These test the SWITCH itself, not either model: `apply_absa`'s own
    `analyse=` parameter always overrides ABSA_MODEL regardless of its
    value, which the tests above already establish; what's new here is
    that _default_analyse degrades to baseline when "finetuned" is
    selected but nothing has been trained.
    """

    def test_default_is_deberta(self):
        import src.intelligence.absa as absa_module

        assert absa_module.ABSA_MODEL == "deberta"

    def test_deberta_missing_degrades_to_baseline(self, monkeypatch):
        import src.intelligence.absa as absa_module

        monkeypatch.setattr(absa_module, "ABSA_MODEL", "deberta")
        monkeypatch.setattr(absa_module, "_DEBERTA_CACHE", [None])
        analyse = absa_module._default_analyse(batch=8)
        assert callable(analyse) and not getattr(analyse, "pairwise", False)

    def test_pairwise_analyse_gets_sentence_and_whole_word(self):
        import src.intelligence.absa as absa_module

        seen = []

        def analyse(pairs):
            seen.extend(pairs)
            return [{"scores": {"negative": 0.9, "positive": 0.05, "neutral": 0.05}}
                    for _ in pairs]

        analyse.pairwise = True
        got = absa_module.polarities_for_unit(
            "Arrived late. Great screen, awful battery life", analyse)
        assert got == {"display": "negative", "battery": "negative"}
        assert ("Great screen, awful battery life", "battery") in seen
        assert ("Great screen, awful battery life", "screen") in seen

    def test_finetuned_with_no_saved_model_degrades_to_baseline(self, monkeypatch):
        import src.intelligence.absa as absa_module

        monkeypatch.setattr(absa_module, "ABSA_MODEL", "finetuned")
        monkeypatch.setattr("src.intelligence.absa_model.load_finetuned", lambda: None)
        # Must not raise, and must return something callable in the same
        # analyse(list[str]) -> list[dict] shape the baseline uses.
        analyse = absa_module._default_analyse(batch=8)
        assert callable(analyse)

    def test_finetuned_with_a_saved_model_uses_make_analyse(self, monkeypatch):
        import src.intelligence.absa as absa_module

        sentinel = object()
        monkeypatch.setattr(absa_module, "ABSA_MODEL", "finetuned")
        monkeypatch.setattr("src.intelligence.absa_model.load_finetuned",
                            lambda: ("fake-model", "fake-tokenizer"))
        monkeypatch.setattr("src.intelligence.absa_model.make_analyse",
                            lambda model, tokenizer, batch_size: sentinel)
        assert absa_module._default_analyse(batch=8) is sentinel


class TestSemEvalLoader:
    def test_missing_directory_is_empty_not_an_error(self, tmp_path):
        assert load_semeval(tmp_path, domains=("laptops",)) == []

    def test_unknown_domain_raises(self):
        with pytest.raises(ValueError, match="unknown domain"):
            load_semeval(domains=("hotels",))
