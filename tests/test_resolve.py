"""
Product identity resolution.

Most of these are regressions. The resolver was built against the real 329-product
catalogue and every failure it produced there is pinned here, because each one
was a case where it returned a CONFIDENT WRONG ANSWER rather than nothing -- the
failure mode that matters when a live audience is driving.
"""

import pytest

from src.resolve.matcher import (
    ACCESSORY_CEILING,
    MODEL_CONFLICT_CEILING,
    TIER_CONFLICT_CEILING,
    accessory_markers,
    brand_of,
    model_number,
    names_target_of,
    resolve_query,
    similarity,
    squash,
    tier_markers,
    token_overlap,
    trigram_containment,
    trigram_cosine,
    verify_alias,
)
from src.trust.constants import SIM_GREY_LOW, SIM_MATCH

BRANDS = ["boAt", "JBL", "Sony", "Samsung", "OnePlus", "Realme", "Redmi", "Noise",
          "Boult", "Mivi", "pTron", "Zebronics", "Canon", "Google", "RCA", "Maxjoy",
          "Pigeon", "Bajaj", "Crompton", "Atomberg", "Hindware", "OmniMount", "Apple"]

CATALOGUE = [
    {"product_id": "IN-BOAT-AIRDOPES141", "brand": "boAt",
     "canonical_title": "boAt Airdopes 141 True Wireless Earbuds"},
    {"product_id": "IN-BOAT-RKZ450", "brand": "boAt",
     "canonical_title": "boAt Rockerz 450 Bluetooth On-Ear Headphones"},
    {"product_id": "IN-BOAT-RKZ510", "brand": "boAt",
     "canonical_title": "boAt Rockerz 510 Bluetooth On-Ear Headphones"},
    {"product_id": "IN-SONY-WHCH520", "brand": "Sony",
     "canonical_title": "Sony WH-CH520 Wireless Headphones"},
    {"product_id": "IN-SONY-SRSXB13", "brand": "Sony",
     "canonical_title": "Sony SRS-XB13 Extra Bass Portable Bluetooth Speaker"},
    {"product_id": "IN-JBL-GO3", "brand": "JBL",
     "canonical_title": "JBL Go 3 Portable Bluetooth Speaker"},
    {"product_id": "IN-CANON-EOS3000D", "brand": "Canon",
     "canonical_title": "Canon EOS 3000D DSLR Camera 18-55 mm Lens"},
    {"product_id": "IN-GOOGLE-NESTMINI2", "brand": "Google",
     "canonical_title": "Google Nest Mini 2nd Gen Smart Speaker"},
    {"product_id": "IN-BAJAJ-CRESTNEO", "brand": "Bajaj",
     "canonical_title": "Bajaj Crest Neo 1200 mm Ceiling Fan"},
    {"product_id": "IN-ATOMBERG-RENESA", "brand": "Atomberg",
     "canonical_title": "Atomberg Renesa 1200 mm BLDC Ceiling Fan"},
    {"product_id": "US-CASE-AIRPODS", "brand": "Maxjoy",
     "canonical_title": "Maxjoy for AirPods Pro 2 Case Leather, Airpods Pro Leather "
                        "Case Cover with Keychain Compatible with Apple Airpods Pro"},
    # A product whose own head noun is an accessory marker. The catalogue is full
    # of these -- mounts, stands, docks -- and they are the product, not an
    # accessory for one.
    {"product_id": "US-OMNIMOUNT-OCSBA", "brand": "OmniMount",
     "canonical_title": "OmniMount OCSBA Universal Sound Bar Mount for 32-Inch "
                        "or Larger"},
]


class TestNormalisation:
    def test_squash_ignores_punctuation_and_case(self):
        assert squash("WH-CH520") == squash("whch520") == "whch520"

    def test_squash_handles_brand_spelling(self):
        assert squash("Zeb-Vita") == squash("ZebVita")


class TestModelNumber:
    def test_alphanumeric_model_is_strong(self):
        m = model_number("Noise Buds VS104 True Wireless")
        assert m.value == "vs104" and m.strong

    def test_bare_generation_number_is_weak(self):
        m = model_number("JBL Go 3 Portable Bluetooth Speaker")
        assert m.value == "3" and not m.strong

    def test_hyphenated_model_survives_tokenisation(self):
        """REGRESSION. `[a-z0-9]+` split 'WH-CH520' into 'wh' and 'ch520', and the
        resulting 'ch520' conflicted with the 'whch520' of an unhyphenated
        spelling -- turning the veto against a correct match."""
        assert model_number("Sony WH-CH520 Wireless Headphones").value == "whch520"

    def test_measurements_are_not_models(self):
        """'1200 mm' is a blade span every competing fan shares."""
        m = model_number("Bajaj Crest Neo 1200 mm Ceiling Fan")
        assert m is None or m.value != "1200"

    def test_ordinals_are_not_models(self):
        m = model_number("Google Nest Mini 2nd Gen Smart Speaker")
        assert m is None or m.value != "2nd"

    def test_absent_model_returns_none(self):
        assert model_number("Portable Bluetooth Speaker") is None


class TestBrandDetection:
    def test_finds_brand(self):
        assert brand_of("boAt Airdopes 141", BRANDS) == "boat"

    def test_does_not_match_across_token_boundaries(self):
        """REGRESSION. Substring search found brand **RCA** inside
        'DSLR Camera' ('ds|lrca|mera'), so a Canon query and its own Canon
        catalogue entry were judged different brands and rejected."""
        assert brand_of("Canon EOS 3000D DSLR Camera 18-55 mm Lens", BRANDS) == "canon"

    def test_matches_split_brand_spelling(self):
        assert brand_of("one plus bullets z2", ["OnePlus"]) == "oneplus"

    def test_longest_brand_wins(self):
        assert brand_of("boAt Airdopes", ["boAt", "bo"]) == "boat"


class TestSimilarity:
    def test_identical_names_score_one(self):
        assert similarity("JBL Go 3", "jbl go 3") == 1.0

    def test_containment_beats_cosine_on_length_asymmetry(self):
        """A short query fully inside a verbose title is a complete match on
        everything the user said; cosine reads the extra words as difference."""
        q, t = "nest mini", "Google Nest Mini 2nd Gen Smart Speaker"
        assert trigram_containment(q, t) > trigram_cosine(q, t)

    def test_conflicting_model_vetoes_high_surface_similarity(self):
        """Rockerz 450 and 510 differ in one character and nothing else."""
        s = similarity("boAt Rockerz 450 Bluetooth On-Ear Headphones",
                       "boAt Rockerz 510 Bluetooth On-Ear Headphones", BRANDS)
        assert s <= MODEL_CONFLICT_CEILING

    def test_partial_model_quote_still_agrees(self):
        """REGRESSION. People drop the series prefix -- 'srs xb13' for SRS-XB13."""
        assert similarity("srs xb13", "Sony SRS-XB13 Extra Bass Speaker", BRANDS) >= SIM_MATCH

    def test_spaced_generation_matches_joined_spelling(self):
        """REGRESSION. The catalogue writes 'Galaxy Buds2'; users type
        'galaxy buds 2'. The space split a strong token into a bare digit and
        the veto rejected it."""
        s = similarity("samsung galaxy buds 2",
                       "Samsung Galaxy Buds2 True Wireless Earbuds", BRANDS)
        assert s >= SIM_MATCH

    def test_spaced_generation_still_discriminates_generations(self):
        """The reconciliation must not make every generation match every other."""
        s = similarity("samsung galaxy buds 3",
                       "Samsung Galaxy Buds2 True Wireless Earbuds", BRANDS)
        assert s <= MODEL_CONFLICT_CEILING

    def test_bare_digit_does_not_match_a_longer_number(self):
        """'2' must not agree with '512' just because the digits end the same."""
        s = similarity("widget 2", "widget x512 edition", [])
        assert s <= MODEL_CONFLICT_CEILING

    def test_short_partial_model_does_not_agree(self):
        """'z2' as a suffix of 'xz2' is coincidence, not abbreviation."""
        assert similarity("phone z2", "phone xz2", []) < SIM_MATCH

    def test_run_together_words_still_agree_on_a_short_model(self):
        """REGRESSION. 'oneplus bulletsz2 bluetoothwireless' -- a query typed
        with no spaces between words -- read 'bulletsz2' as one strong model
        token. Against the catalogue's 'z2' the short-fragment guard vetoed it,
        even though 'bulletsz2' is just 'bullets' + 'z2' with the space lost,
        and 'bullets' is right there in the title."""
        s = similarity("earphones oneplus bulletsz2 bluetoothwireless",
                       "OnePlus Bullets Z2 Bluetooth Wireless Earphones", BRANDS)
        assert s >= SIM_MATCH

    def test_bare_number_agreement_is_not_evidence_alone(self):
        """REGRESSION. Treating a shared bare digit as a strong model match
        resolved 'jbl go 3' to an unrelated US product containing a 3."""
        assert similarity("jbl go 3", "Random Widget 3 Piece Set", BRANDS) < SIM_GREY_LOW

    def test_brand_conflict_caps_score(self):
        s = similarity("Realme Buds Wireless 3", "Redmi Buds Wireless 3", BRANDS)
        assert s < SIM_MATCH

    def test_named_generation_vetoes_a_listing_with_no_generation_at_all(self):
        """
        REGRESSION, CONFIRMED LIVE 2026-09-23: /api/resolve searched
        "iphone 15" and returned exactly one candidate -- 'iPhone Air 256
        GB: Thinnest iPhone Ever...' -- an unrelated product line, not
        iPhone 15. model_number('iphone 15') finds '15'; model_number on
        the (cleaned) title finds NOTHING at all ('Air' is a name, not a
        digit; '256' is correctly read as a capacity spec) -- so the
        EXISTING `if ma and mb` veto never ran (it needs a value on BOTH
        sides), and raw trigram/token overlap (0.6, mostly the word
        'iphone' itself) sailed past _CANDIDATE_MIN_RELEVANCE (0.55)
        unchallenged.
        """
        s = similarity("iphone 15", "iPhone Air 256 GB", BRANDS)
        assert s <= MODEL_CONFLICT_CEILING

    def test_named_generation_still_matches_the_same_generation(self):
        """The fix above must not veto a listing that DOES name the same
        generation. (Not tier-suffixed: 'iphone 15' vs 'iPhone 15 Pro Max'
        is a SEPARATE, pre-existing, intentional veto -- tier_markers()
        disagree ({} vs {'pro','max'}) -- unrelated to this fix and not
        what it's testing; see TestTierRule for that behaviour.)"""
        s = similarity("iphone 15", "Apple iPhone 15 (128 GB) - Blue", BRANDS)
        assert s >= SIM_MATCH

    def test_unnamed_generation_query_still_matches_every_tier(self):
        """The fix must NOT apply in reverse -- a query naming no
        generation at all must keep matching whichever generation a
        listing names ('boat rockerz' -> 'Boat Rockerz 450'), which is
        this module's whole reason for existing."""
        s = similarity("boat rockerz", "Boat Rockerz 450 Bluetooth Headphones", BRANDS)
        assert s >= SIM_MATCH


class TestTierRule:
    """
    REGRESSION, found live 2026-08-21. A bootstrapped catalogue entry titled
    just "iphone 17" matched a search for "iphone 17 pro max" at similarity
    1.0000 -- every trigram and every token of the shorter name sits inside
    the longer one, and the bare model number '17' plus the brand both
    "agree", which is exactly what MODEL_AGREE_FLOOR (0.90) boosts. 'iPhone
    17' and 'iPhone 17 Pro Max' are different, separately-priced,
    separately-reviewed products -- this is the exact "confidently returns
    one for the other" failure this module's own header names as the worst
    outcome, not a milder cousin of a correct match.
    """

    def test_tier_markers_detected(self):
        assert tier_markers("iPhone 17 Pro Max") == {"pro", "max"}
        assert tier_markers("iPhone 17") == set()

    def test_bare_model_vs_pro_max_is_capped(self):
        s = similarity("iphone 17 pro max", "iphone 17", BRANDS)
        assert s <= TIER_CONFLICT_CEILING
        assert s < SIM_MATCH

    def test_pro_vs_pro_max_is_also_capped(self):
        """Sharing ONE tier word is not sharing the tier -- 'Pro' and 'Pro
        Max' are still two different products."""
        s = similarity("iPhone 16 Pro", "iPhone 16 Pro Max", BRANDS)
        assert s <= TIER_CONFLICT_CEILING

    def test_same_tier_on_both_sides_is_unaffected(self):
        """The rule fires on DISAGREEMENT, not on a tier word's mere
        presence -- extra descriptive words after a shared tier must not be
        newly penalised by this rule."""
        s = similarity("Samsung Galaxy S24 Ultra",
                       "Samsung Galaxy S24 Ultra 256GB Titanium Black", BRANDS)
        assert s >= SIM_MATCH

    def test_neither_side_naming_a_tier_is_unaffected(self):
        """The ordinary case -- no tier word anywhere -- must resolve
        exactly as it did before this rule existed.

        NOTE: deliberately avoids the word "noise" in the long title --
        "Noise" is also a real brand in BRANDS, and brand_of's longest-match
        rule picks it over "Sony" in a title containing "Noise Canceling",
        capping the score via BRAND_CONFLICT_CEILING for a reason that has
        nothing to do with tiers. That is a real, separate, pre-existing
        gap in brand_of (a generic feature word colliding with an actual
        brand name), found while writing this test -- not introduced or
        fixed here."""
        s = similarity("sony wh-1000xm5",
                       "Sony WH-1000XM5 Wireless Bluetooth Over-Ear "
                       "Headphones with Auto Optimizer", BRANDS)
        assert s >= SIM_MATCH


class TestAccessoryRule:
    def test_accessory_markers_detected(self):
        assert "case" in accessory_markers("Maxjoy for AirPods Pro 2 Case Leather")

    def test_case_for_a_device_is_not_that_device(self):
        """REGRESSION. 'case'/'cover' were in the stopword list, so the case
        listing reduced to exactly the query and scored 1.000."""
        s = similarity("airpods pro 2",
                       "Maxjoy for AirPods Pro 2 Case Leather with Keychain", BRANDS)
        assert s <= ACCESSORY_CEILING

    def test_rule_is_asymmetric(self):
        """Someone who asks for a case should still be able to find one."""
        s = similarity("airpods pro 2 case",
                       "Maxjoy for AirPods Pro 2 Case Leather with Keychain", BRANDS)
        assert s > ACCESSORY_CEILING

    def test_a_product_that_is_itself_a_mount_still_resolves(self):
        """REGRESSION. The cap ran before brand and model, so nothing could
        overturn it, and 'mount'/'stand'/'dock' are head nouns of real products.
        Naming the exact brand and product code scored 0.50 and returned no
        candidates at all -- the item was reachable only by typing its category
        noun."""
        s = similarity("omnimount ocsba",
                       "OmniMount OCSBA Universal Sound Bar Mount for 32-Inch "
                       "or Larger", BRANDS)
        assert s >= SIM_MATCH

    def test_exemption_does_not_cover_a_same_brand_accessory(self):
        """The exemption turns on the query naming the LISTING's brand, and a
        shared bare generation number is not enough to overturn the cap: a boAt
        carry case for the boAt Rockerz 510 is still not the headphones."""
        s = similarity("boat rockerz 510", "boAt Rockerz 510 Carry Case Pouch",
                       BRANDS)
        assert s <= ACCESSORY_CEILING

    def test_an_accessory_naming_the_device_brand_is_still_capped(self):
        """
        REGRESSION, introduced 2026-08-02 by the exemption above and found
        2026-08-03. The exemption assumed an accessory listing carries the
        ACCESSORY MAKER's brand, so naming that brand means asking for the
        accessory. Accessory listings name the DEVICE's brand constantly, for
        searchability:

            'Road ID for Apple Watch Sport - Apple Watch ID, Apple Watch
             Accessory, Apple Watch Band'

        brand_of reads 'apple' from both sides though the maker is Road ID,
        neither side has a model token, so the exemption fired and a query for
        'Apple Watch' resolved to a wristband ID tag at 1.000.
        """
        s = similarity("Apple Watch",
                       "Road ID for Apple Watch Sport - Apple Watch ID, "
                       "Apple Watch Accessory, Apple Watch Band", BRANDS)
        assert s <= ACCESSORY_CEILING

    def test_for_clause_distinguishes_accessory_from_product(self):
        """An accessory names its target after 'for'; a mount that IS the
        product puts a size there instead."""
        assert names_target_of("apple watch", "Road ID for Apple Watch Sport")
        assert names_target_of("airpods pro 2", "Maxjoy for AirPods Pro 2 Case")
        assert not names_target_of(
            "omnimount ocsba",
            "OmniMount OCSBA Universal Sound Bar Mount for 32-Inch or Larger")

    def test_for_clause_needs_a_majority_of_the_query(self):
        """One incidental shared word after 'for' must not condemn a listing."""
        assert not names_target_of("sony wh-ch520",
                                   "Generic Stand for Sony Speakers")

    def test_measurement_with_a_hyphen_is_not_a_model_number(self):
        """'32-Inch' is a size range every mount shares. model_number tokenises
        on whitespace, so the hyphen survived into the token and the spec test
        -- which only allowed a space before the unit -- missed it."""
        m = model_number("OmniMount OCSBA Universal Sound Bar Mount for 32-Inch "
                         "or Larger")
        assert m is None or m.value != "32inch"


class TestResolveQuery:
    @pytest.mark.parametrize("query,expected", [
        ("boat airdopes 141", "IN-BOAT-AIRDOPES141"),
        ("boAt Rockerz 450", "IN-BOAT-RKZ450"),
        ("rockerz 510", "IN-BOAT-RKZ510"),
        ("sony whch520", "IN-SONY-WHCH520"),
        ("srs xb13", "IN-SONY-SRSXB13"),
        ("jbl go 3", "IN-JBL-GO3"),
        ("canon eos 3000d", "IN-CANON-EOS3000D"),
        ("nest mini", "IN-GOOGLE-NESTMINI2"),
        ("omnimount ocsba", "US-OMNIMOUNT-OCSBA"),
    ])
    def test_resolves_typed_names(self, query, expected):
        assert resolve_query(query, CATALOGUE, BRANDS).product_id == expected

    def test_absent_product_is_refused(self):
        r = resolve_query("dyson v15 vacuum", CATALOGUE, BRANDS)
        assert not r.resolved

    def test_device_query_does_not_return_a_case(self):
        r = resolve_query("airpods pro 2", CATALOGUE, BRANDS)
        assert r.product_id != "US-CASE-AIRPODS"

    def test_generic_query_reports_candidates_without_guessing(self):
        """Ambiguity must surface, not be broken arbitrarily."""
        r = resolve_query("bluetooth speaker", CATALOGUE, BRANDS)
        assert not r.resolved

    def test_empty_query_is_safe(self):
        assert not resolve_query("", CATALOGUE, BRANDS).resolved
        assert not resolve_query("   ", CATALOGUE, BRANDS).resolved

    def test_grey_candidate_never_sets_product_id(self):
        """The field a caller checks must never be populated by an unaccepted match."""
        for q in ["dyson v15 vacuum", "bluetooth speaker", "airpods pro 2"]:
            r = resolve_query(q, CATALOGUE, BRANDS)
            assert r.resolved == (r.product_id is not None)
            if not r.resolved:
                assert r.product_id is None

    def test_brands_are_read_from_catalogue_when_not_supplied(self):
        assert resolve_query("canon eos 3000d", CATALOGUE).product_id == "IN-CANON-EOS3000D"


class TestVerifyAlias:
    def test_accepts_a_matching_video_title(self):
        ok, score, method = verify_alias(
            "boAt Rockerz 450 Review - Best Budget Headphones?",
            "boAt Rockerz 450 Bluetooth On-Ear Headphones", "boAt", BRANDS)
        assert ok and method in ("exact", "cosine")

    def test_rejects_the_wrong_generation(self):
        ok, _, _ = verify_alias("boAt Rockerz 510 Unboxing",
                                "boAt Rockerz 450 Bluetooth On-Ear Headphones",
                                "boAt", BRANDS)
        assert not ok

    def test_rejects_an_unrelated_video(self):
        """diagnose_f4 failure mode 1: 'AUPET Cute Wish Cat' returned cat videos."""
        ok, _, _ = verify_alias("Funny Cats Compilation 2024",
                                "AUPET Cute Wish Cat Ceramic Bowl", "AUPET", BRANDS)
        assert not ok

    def test_grey_is_not_accepted_for_collection(self):
        """A wrong video costs a whole product's units; a rejected borderline one
        costs only that video."""
        ok, _, method = verify_alias("some marginal title about audio gear",
                                     "boAt Rockerz 450 Bluetooth On-Ear Headphones",
                                     "boAt", BRANDS)
        assert not (method == "grey" and ok)
