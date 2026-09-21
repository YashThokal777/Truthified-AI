"""
src/intelligence/aspect_taxonomy.py -- category detection and the
per-category aspect taxonomies it hands to absa.py.
"""

import re

from src.intelligence import absa
from src.intelligence import aspect_taxonomy as T


class TestDetectCategory:
    def test_earbuds_and_headphones_are_audio(self):
        for title in ("boAt Airdopes 141 Gen 2, 4 Mics ENx Tech, 48 Hrs Playback",
                     "Sony WH-1000XM5 Wireless Noise Cancelling Headphones",
                     "Noise Buds VS104 TWS Earbuds"):
            assert T.detect_category(title) == "audio", title

    def test_phones_fall_through_to_is_phone_title(self):
        assert T.detect_category("OnePlus 13s (Black Velvet, 12GB RAM, 256GB Storage)") == "phone"
        assert T.detect_category("Samsung Galaxy S24 5G AI Smartphone") == "phone"

    def test_laptops(self):
        assert T.detect_category("Lenovo ThinkPad E14 Laptop, Intel i5") == "laptop"
        assert T.detect_category("Apple MacBook Air M3") == "laptop"

    def test_tablets_are_not_phones(self):
        assert T.detect_category("Apple iPad (10th Gen)") == "tablet"
        assert T.detect_category("Samsung Galaxy Tab S9") == "tablet"

    def test_smartwatches(self):
        assert T.detect_category("Noise ColorFit Pro 4 Smartwatch") == "smartwatch"

    def test_bluetooth_speakers_are_not_audio_earbuds(self):
        assert T.detect_category("JBL Flip 6 Portable Bluetooth Speaker") == "speaker"

    def test_power_banks(self):
        assert T.detect_category("Mi 20000mAh Power Bank") == "powerbank"

    def test_a_mouse_falls_back_to_universal_not_a_wrong_category(self):
        """The worked example that prompted this feature: a mouse/keyboard
        title must not resolve to any of the covered categories -- it
        should fall back to the original fixed 8, never something wrong."""
        assert T.detect_category("Logitech G502 Hero Gaming Mouse") == "universal"

    def test_empty_or_none_title_is_universal(self):
        assert T.detect_category("") == "universal"
        assert T.detect_category(None) == "universal"

    def test_tablet_is_checked_before_phone(self):
        """A title with both a tablet and a phone-ish word (rare, but a
        7-inch "phone tablet" exists) resolves via the DETECTOR order, not
        whichever regex happens to match first in an unordered structure."""
        assert T.detect_category("Samsung Galaxy Tab A9 with 5G Smartphone-like Calling") == "tablet"


class TestTaxonomyShape:
    def test_every_category_has_a_pattern_and_label_per_aspect(self):
        for cat, taxonomy in T.CATEGORIES.items():
            assert 5 <= len(taxonomy) <= 9, cat
            for key, meta in taxonomy.items():
                assert meta["label"], (cat, key)
                re.compile(meta["pattern"])  # must compile

    def test_universal_is_identical_to_absas_own_default(self):
        """The whole safety net: a product this module can't categorise
        gets EXACTLY today's behaviour, not a different fixed set."""
        assert set(T.UNIVERSAL_ASPECTS) == set(absa.ASPECT_PATTERNS)
        for key, pattern in absa.ASPECT_PATTERNS.items():
            assert T.UNIVERSAL_ASPECTS[key]["pattern"] == pattern

    def test_taxonomy_for_unknown_category_is_universal(self):
        assert T.taxonomy_for("nonexistent-category") == T.UNIVERSAL_ASPECTS

    def test_patterns_for_matches_taxonomy_for(self):
        for cat in (*T.CATEGORIES, "universal"):
            patterns = T.patterns_for(cat)
            taxonomy = T.taxonomy_for(cat)
            assert set(patterns) == set(taxonomy)
            assert all(patterns[k] == v["pattern"] for k, v in taxonomy.items())


class TestAudioAspectsMatchRealAirdopesLanguage:
    """The concrete complaint this feature answers: an earbuds review
    should route to ANC/call-quality/controls, not display/build."""

    def _aspects_in(self, text):
        return absa.aspects_in(text, patterns=T.patterns_for("audio"))

    def test_anc_and_call_quality_are_real_aspects_now(self):
        assert "anc" in self._aspects_in("the ANC is decent but not class-leading")
        assert "call_quality" in self._aspects_in("call quality is clear, no complaints")

    def test_touch_controls_are_recognised(self):
        assert "controls" in self._aspects_in("touch controls are too sensitive")

    def test_battery_and_comfort_still_work(self):
        aspects = self._aspects_in("battery lasts all day and they're comfortable to wear")
        assert {"battery", "comfort"} <= aspects
