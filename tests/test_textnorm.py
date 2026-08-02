"""
Shared text normalisation, and the drift it exists to prevent.

THE PATTERN THIS MODULE ANSWERS. Three times in this project a definition has
been written twice and the copies have diverged:

  the f5 penalty       restated in factors, diagnose_f5 and calibrate_f5, and
                       two of them silently kept measuring a formula that no
                       longer existed once the spike denominator was corrected
  the E5 source list   build_annotation_set carried its own CACHES and never
                       learned about Flipkart, so the sampler was blind to
                       7,209 units and mis-stratified the Indian products
  squash + spec-token  matcher and youtube_loader each had their own, and the
                       two disagreed on 9 of 15 probe tokens

So these tests pin BEHAVIOUR, not just the helper: the last class assert that
both call sites give the same answer, which is the property that actually broke.
"""

import pytest

from src.preprocess.textnorm import SPEC_UNITS, is_spec_token, squash


class TestSquash:
    def test_strips_separators_and_case(self):
        assert squash("WH-CH520") == squash("whch520") == "whch520"
        assert squash("Zeb-Vita") == squash("ZebVita") == "zebvita"

    def test_drops_every_non_alphanumeric(self):
        assert squash("Omni-Mount / TV!") == "omnimounttv"

    def test_empty_and_punctuation_only(self):
        assert squash("") == ""
        assert squash("--- ///") == ""


class TestSpecTokens:
    """
    Each of these was a real miss in one of the two old copies, and each turned
    a measurement into a "model number" on a real catalogue title.
    """

    @pytest.mark.parametrize("token", [
        "3Pack", "2-Pack", "40Pcs", "16oz", "2A", "50X",   # matcher missed these
        "50L", "24K", "5000mAh", "1.5L", "12Wh",           # youtube missed these
        "32-Inch", "32 inch", "1200mm", "700MB", "3ft", "65W", "12V",
    ])
    def test_recognised_as_a_measurement(self, token):
        assert is_spec_token(token)

    @pytest.mark.parametrize("token", [
        "WHCH520", "SRSXB13", "VS104", "Z40", "OCSBA", "3000D", "XM5",
    ])
    def test_real_model_codes_are_not_measurements(self, token):
        assert not is_spec_token(token)

    def test_spaced_form_needs_the_next_token(self):
        """'1200' alone is not a spec; '1200' followed by 'mm' is."""
        assert not is_spec_token("1200")
        assert is_spec_token("1200", "mm")

    def test_units_cover_both_old_lists(self):
        for u in ("pack", "pcs", "oz", "a", "x", "l", "mah", "k", "wh"):
            assert u in SPEC_UNITS


class TestCallSitesAgree:
    """
    The regression that matters. Two implementations answering the same question
    about the same catalogue must not disagree -- and these two did, on 9 of 15
    probes, until they were unified.
    """

    PROBES = ["32-inch", "1200mm", "10A", "65W", "12V", "3ft", "700MB", "3Pack",
              "50X", "1.5L", "5000mAh", "4K", "16oz", "40Pcs", "WHCH520", "Z40"]

    def test_spec_test_is_the_same_object_in_both_modules(self):
        import src.collect.youtube_loader as Y
        import src.resolve.matcher as M
        from src.preprocess.textnorm import SPEC_TOKEN_RE

        assert M._SPEC_TOKEN is SPEC_TOKEN_RE
        assert Y._SPEC_TOKEN_RE is SPEC_TOKEN_RE

    @pytest.mark.parametrize("token", PROBES)
    def test_both_modules_classify_a_token_identically(self, token):
        import src.collect.youtube_loader as Y
        import src.resolve.matcher as M

        assert bool(M._SPEC_TOKEN.match(token)) == bool(Y._SPEC_TOKEN_RE.match(token))

    @pytest.mark.parametrize("text", ["WH-CH520", "Omni-Mount", "boAt Rockerz",
                                      "Zeb-Vita", "18-55 mm", "RCA/TCL"])
    def test_both_modules_squash_identically(self, text):
        import src.collect.youtube_loader as Y
        import src.resolve.matcher as M

        assert M.squash(text) == Y._squash(text)


class TestAccessoryWordsAreNotFiller:
    """
    REGRESSION. youtube_loader's _GENERIC_TITLE_WORDS listed case, cover, cable,
    charger and adapter as filler -- the exact words matcher._STOPWORDS
    documents as load-bearing, with a measured incident: stripping them let
    "airpods pro 2" resolve at 1.000 to a CASE for it. 99 of the 329 catalogue
    titles contain one, and for each the relevance check was discarding the noun
    that says which object it is.
    """

    def test_youtube_filler_excludes_every_accessory_marker(self):
        import src.collect.youtube_loader as Y
        from src.resolve.matcher import _ACCESSORY_MARKERS

        overlap = set(_ACCESSORY_MARKERS) & set(Y._GENERIC_TITLE_WORDS)
        assert overlap == set(), f"accessory nouns treated as filler: {sorted(overlap)}"

    def test_matcher_stopwords_also_exclude_them(self):
        from src.resolve.matcher import _ACCESSORY_MARKERS, _STOPWORDS

        assert set(_ACCESSORY_MARKERS) & set(_STOPWORDS) == set()
