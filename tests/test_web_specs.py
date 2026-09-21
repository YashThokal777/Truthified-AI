"""
src/collect/web_specs.py -- the spec fallback after Amazon.in: GSMArena
(through Google's result snippet) for phones, a web-searched spec page for
anything -- and services._product_specs' source order around it.

Offline: google_search and _fetch_page are always patched, and the cache
points at tmp_path. The two page samples below are trimmed from real pages
fetched live on 2026-09-15 (oneplus.in/13s/specs and boat-lifestyle.com's
Airdopes 141 Gen 2 page), so the parser is tested on the layouts it was
written against, not on invented ones.
"""

from unittest.mock import MagicMock, patch

import pytest

from src.collect import web_specs as W

ONEPLUS_PAGE = """# OnePlus 13s Specs

1.  OnePlus 13s

2.  Specs

OnePlus 13s

![product image](/content/dam/oneplus/13s.png)

Dimensions

Height:

15.08 cm

Weight:

185 g

Display

Parameters

Size: 16.05 cm (6.32 inches, measured diagonally from corner to corner)

Refresh Rate: 1-120 Hz dynamic

Features

Nature tone display

Eye comfort

Performance

Platform: Snapdragon® 8 Elite Mobile Platform

Battery: 5,850 mAh

Camera

Main Camera

Sensor: Sony LYT-700

Aperture: ƒ/1.8
"""

BOAT_PAGE = """specificationsReviews (2)

## Product **Specifications**

Name boAt Airdopes 141 Gen 2

Category Wireless Earbuds

Product Dimensions 47.82mm x 57.63mm x 27.03mm

Marketed By Imagine Marketing Limited, Unit No. 204 & 205, 2nd floor, D-Wing & E- wing, Corporate Avenue, Andheri Ghatkopar Link Road, Andheri East, Mumbai - 400093

IPX IPX4

Driver Size 10mm\\*2

Bluetooth V5.4

Beast Mode Yes

ASAP Charge Yes; 10mins = 180mins

## Verified Reviews:

Based on 2 reviews
"""

# Trimmed from the real Xiaomi Poco X5 Pro page, fetched live 2026-09-16
# via the session-based _fetch_page -- confirming GSMArena's real page IS
# reachable that way even though `opencli web read` hits its Turnstile
# challenge (see web_specs.py's own docstring). Keeps the tricky real
# shapes: multi-lens camera entries separated by "* * *" with no label of
# their own, a bonus fact appended after the SIM value with no label
# either, and the "Our Tests" / "Disclaimer" / opinions feed that must be
# excluded from a spec sheet.
POCO_PAGE = """# Xiaomi Poco X5 Pro

Released 2023, February 07
181g, 7.9mm thickness

Network

[Technology](network-bands.php3)

[GSM / HSPA / LTE / 5G](#)

[2G bands](network-bands.php3)

GSM 850 / 900 / 1800 / 1900

[5G bands](network-bands.php3)

1, 3, 5, 7, 8, 20, 28, 38, 40, 41, 77, 78 SA/NSA/Sub6 - International

Launch

[Announced](glossary.php3?term=phone-life-cycle)

2023, February 06

[Status](glossary.php3?term=phone-life-cycle)

Available. Released 2023, February 07

Body

[Dimensions](#)

162.9 x 76 x 7.9 mm (6.41 x 2.99 x 0.31 in)

[Weight](#)

181 g (6.38 oz)

[Build](glossary.php3?term=build)

Glass front (Gorilla Glass 5), plastic back, plastic frame

[SIM](glossary.php3?term=sim)

Nano-SIM + Nano-SIM



IP53 dust protected and water resistant

* * *

(vertical water sprays)

Display

[Type](glossary.php3?term=display-type)

AMOLED, 1B colors, 120Hz, Dolby Vision, HDR10+, 500 nits (typ), 900 nits (HBM)

[Size](#)

6.67 inches, 107.4 cm2 (~86.8% screen-to-body ratio)

[Resolution](glossary.php3?term=resolution)

1080 x 2400 pixels, 20:9 ratio (~395 ppi density)

Platform

[OS](glossary.php3?term=os)

Android 12, upgradable to Android 13, MIUI 14 for POCO

[Chipset](glossary.php3?term=chipset)

Qualcomm SM7325 Snapdragon 778G 5G (6 nm)

[CPU](glossary.php3?term=cpu)

Octa-core (1x2.5 GHz Kryo 670 & 3x2.4 GHz Kryo 670 & 4x1.9 GHz Kryo 670)

[GPU](glossary.php3?term=gpu)

Adreno 642L

Main Camera

[Triple](glossary.php3?term=camera)

108 MP, f/1.9, (wide), 1/1.52", 0.7µm, PDAF

* * *

8 MP, f/2.2, 120˚ (ultrawide), 1/4.0", 1.12µm

* * *

2 MP (macro)

[Features](glossary.php3?term=camera)

LED flash, HDR, panorama

[Video](glossary.php3?term=camera)

4K@30fps, 1080p@30/60/120fps, gyro-EIS

Selfie camera

[Single](glossary.php3?term=secondary-camera)

16 MP, f/2.4, (wide), 1/3.06" 1.0µm

Sound

[Loudspeaker](glossary.php3?term=loudspeaker)

Yes, with stereo speakers

[3.5mm jack](glossary.php3?term=audio-jack)

Yes

Comms

[WLAN](glossary.php3?term=wi-fi)

Wi-Fi 802.11 a/b/g/n/ac/6, dual-band, Wi-Fi Direct

[Bluetooth](glossary.php3?term=bluetooth)

5.2 (Intl), 5.1 (India), A2DP, LE

[USB](glossary.php3?term=usb)

USB Type-C 2.0, OTG

Features

[Sensors](glossary.php3?term=sensors)

Fingerprint (side-mounted), accelerometer, gyro, proximity, compass

Battery

[Type](glossary.php3?term=rechargeable-battery-types)

Li-Po 5000 mAh

[Charging](glossary.php3?term=battery-charging)

67W wired, PD3.0, QC4, 100% in 45 min

* * *

5W reverse wired

Misc

[Colors](glossary.php3?term=build)

Astral Black, Horizon Blue, Poco Yellow

[Price](glossary.php3?term=price)

[₹ 24,499 / $ 515.00 / € 137.31](xiaomi_poco_x5_pro-price-12094.php)

Our Tests

[Performance](glossary.php3?term=benchmarking)

AnTuTu: 531398 (v9)

**Disclaimer.** We can not guarantee that the information on this page is 100% correct.

## Xiaomi Poco X5 Pro - user opinions and reviews

Can it still play old 32bit games on android 14?
"""

GSMA_FEATURES = ("OnePlus 13S 5G Android smartphone. Announced Jun 2025. Features 6.32″ "
                 "display, Snapdragon 8 Elite chipset, 5850 mAh battery, 512 GB storage, "
                 "12 GB RAM, ...")
GSMA_DOTS = ('OnePlus 13s · 6.32" 1216x2640 pixels · 50MP 2160p · 12GB RAM Snapdragon 8 '
             "Elite · 5850mAh 80W. Released 2025, June 12 185g, 8.2mm thickness Android 15 ...")


def _flat(groups):
    return {it["label"]: it["value"] for g in groups for it in g["items"]}


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setattr(W, "CACHE_PATH", tmp_path / "web_specs_cache.jsonl")


class TestParseSpecPage:
    def test_label_value_lines_under_group_headings(self):
        groups = W.parse_spec_page(ONEPLUS_PAGE, "OnePlus 13s")
        names = [g["name"] for g in groups]
        assert {"Dimensions", "Display", "Performance", "Main Camera"} <= set(names)
        flat = _flat(groups)
        assert flat["Height"] == "15.08 cm"
        assert flat["Weight"] == "185 g"
        assert flat["Size"].startswith("16.05 cm")
        assert flat["Battery"] == "5,850 mAh"
        assert flat["Sensor"] == "Sony LYT-700"
        values = [it["value"] for g in groups for it in g["items"]]
        assert "Nature tone display" not in values
        assert "13s" not in values and "OnePlus 13s" not in values

    def test_colon_less_label_value_rows(self):
        flat = _flat(W.parse_spec_page(BOAT_PAGE, "boAt Airdopes 141 Gen 2"))
        assert flat["Name"] == "boAt Airdopes 141 Gen 2"
        assert flat["Category"] == "Wireless Earbuds"
        assert flat["IPX"] == "IPX4"
        assert flat["Driver Size"] == "10mm*2"
        assert flat["Bluetooth"] == "V5.4"
        assert flat["Beast Mode"] == "Yes"
        assert flat["ASAP Charge"] == "Yes; 10mins = 180mins"
        assert not any(k and k.startswith("Marketed") for k in flat)
        assert not any("Based on" in v for v in flat.values())

    def test_wrapped_image_links_and_footnotes_are_not_specs(self):
        """Both seen live on oneplus.in: an image URL wrapping onto the next
        line, and a '9.The highest reported SAR value' footnote."""
        page = ("# Phone X Specs\n\nDimensions\n\nHeight:\n\n15 cm\n\n"
                "![product image](/a.png\n)![](/content/b.jpg\n)\n\n"
                "Weight:\n\n185 g\n\n9.The highest reported SAR value: Head SAR 1.1 W/Kg\n")
        assert _flat(W.parse_spec_page(page, "Phone X")) == {"Height": "15 cm", "Weight": "185 g"}

    def test_markdown_tables(self):
        page = "## Specifications\n\n| Spec | Value |\n|---|---|\n| Weight | 4.5 g |\n| Range | 10 m |\n"
        assert _flat(W.parse_spec_page(page)) == {"Spec": "Value", "Weight": "4.5 g",
                                                  "Range": "10 m"}


class TestGsmarenaSnippet:
    def test_features_style(self):
        flat = {i["label"]: i["value"] for i in W.parse_gsmarena_snippet(GSMA_FEATURES)}
        assert flat == {"Announced": "Jun 2025", "Display": '6.32"',
                        "Chipset": "Snapdragon 8 Elite", "Battery": "5850 mAh",
                        "Storage": "512 GB", "RAM": "12 GB"}

    def test_dotted_style(self):
        flat = {i["label"]: i["value"] for i in W.parse_gsmarena_snippet(GSMA_DOTS)}
        assert "1216x2640" in flat["Display"]
        assert flat["Camera"] == "50MP 2160p"
        assert flat["Battery"] == "5850mAh 80W"
        assert flat["Released"] == "2025, June 12"
        assert flat["Weight"] == "185g"
        assert flat["Thickness"] == "8.2mm"
        assert flat["OS"] == "Android 15"


class TestNames:
    @pytest.mark.parametrize("title", [
        "OnePlus 13s (Black Velvet, 12GB RAM, 256GB Storage) | Snapdragon 8 Elite",
        "Samsung Galaxy S24 5G AI Smartphone",
        "Redmi Note 13 Pro 5G",
        "Nothing Phone (2)",
        "Apple iPhone 15 (128 GB) - Black",
        # No "smartphone" to lean on -- the model number itself has to match.
        "Samsung Galaxy S24 (Onyx Black, 8GB, 128GB)",
        "Moto G84 5G",
        "Samsung Galaxy Z Fold5",
    ])
    def test_phones_are_recognised(self, title):
        assert W.is_phone_title(title)

    @pytest.mark.parametrize("title", [
        "OnePlus Nord Buds 3", "Redmi Pad SE", "Samsung Galaxy Watch 6",
        "boAt Airdopes 141 Gen 2", "Spigen case for iPhone 15",
    ])
    def test_non_phones_are_not(self, title):
        assert not W.is_phone_title(title)

    def test_short_title_drops_the_variant_but_keeps_the_name(self):
        assert W.short_title("OnePlus 13s (Black Velvet, 12GB RAM, 256GB Storage) | Snapdragon") == "OnePlus 13s"
        assert W.short_title("Nothing Phone (2)") == "Nothing Phone (2)"
        assert W.short_title("Airdopes 141 Gen 2, 4 Mics ENx Tech, 48 Hrs Playback") == "Airdopes 141 Gen 2"


class TestParseGsmarenaPage:
    def test_the_standard_sections_and_labels_parse(self):
        flat = _flat(W.parse_gsmarena_page(POCO_PAGE))
        assert flat["Technology"] == "GSM / HSPA / LTE / 5G"
        assert flat["2G bands"] == "GSM 850 / 900 / 1800 / 1900"
        assert flat["Announced"] == "2023, February 06"
        assert flat["Dimensions"].startswith("162.9 x 76 x 7.9 mm")
        assert flat["Chipset"] == "Qualcomm SM7325 Snapdragon 778G 5G (6 nm)"
        assert flat["Loudspeaker"] == "Yes, with stereo speakers"
        assert flat["Colors"] == "Astral Black, Horizon Blue, Poco Yellow"
        assert flat["Price"] == "₹ 24,499 / $ 515.00 / € 137.31"

    def test_groups_are_named_after_the_real_sections(self):
        names = [g["name"] for g in W.parse_gsmarena_page(POCO_PAGE)]
        assert names == ["Network", "Launch", "Body", "Display", "Platform",
                         "Main Camera", "Selfie Camera", "Sound", "Comms",
                         "Features", "Battery", "Misc"]

    def test_multi_lens_camera_entries_fold_into_the_lens_count_label(self):
        """'Triple' is the real GSMArena label for a 3-lens setup; the
        '* * *'-separated per-lens facts that follow it (no label of their
        own) join its value rather than being dropped or misattributed."""
        flat = _flat(W.parse_gsmarena_page(POCO_PAGE))
        assert flat["Triple"].startswith("108 MP")
        assert "ultrawide" in flat["Triple"]
        assert "macro" in flat["Triple"]

    def test_features_inside_a_camera_group_is_a_field_not_a_new_section(self):
        """GSMArena reuses 'Features' as both a top-level section name and
        a Main/Selfie Camera field -- the one collision in its vocabulary."""
        groups = {g["name"]: g for g in W.parse_gsmarena_page(POCO_PAGE)}
        cam_items = {it["label"]: it["value"] for it in groups["Main Camera"]["items"]}
        assert cam_items["Features"] == "LED flash, HDR, panorama"
        assert cam_items["Video"] == "4K@30fps, 1080p@30/60/120fps, gyro-EIS"

    def test_an_unlabelled_bonus_fact_is_folded_into_the_prior_field(self):
        """'IP53 dust protected...' has no label of its own -- GSMArena just
        appends it after SIM's value. Folded in rather than dropped."""
        flat = _flat(W.parse_gsmarena_page(POCO_PAGE))
        assert "IP53" in flat["SIM"]

    def test_stops_before_tests_disclaimer_and_opinions(self):
        groups = W.parse_gsmarena_page(POCO_PAGE)
        values = [it["value"] for g in groups for it in g["items"]]
        assert not any("AnTuTu" in v for v in values)
        assert not any("100%" in v and "correct" in v for v in values)
        assert not any("32bit games" in v for v in values)


class TestGsmarenaFullSpecs:
    def _hit(self, slug, name):
        return {"url": f"https://www.gsmarena.com/{slug}-12094.php",
                "title": f"{name} - Full phone specifications", "snippet": ""}

    def test_the_real_page_is_fetched_and_parsed(self, monkeypatch):
        monkeypatch.setattr(W, "google_search", lambda q, **k: [
            self._hit("xiaomi_poco_x5_pro", "Xiaomi Poco X5 Pro")])
        monkeypatch.setattr(W, "_fetch_page", lambda url: POCO_PAGE)
        out = W.gsmarena_full_specs("Xiaomi Poco X5 Pro")
        assert out["source"] == {"name": "GSMArena",
                                 "url": "https://www.gsmarena.com/xiaomi_poco_x5_pro-12094.php"}
        assert all(g["source"] == out["source"] for g in out["groups"])
        assert _flat(out["groups"])["Chipset"].startswith("Qualcomm")

    def test_a_different_tier_is_rejected(self, monkeypatch):
        monkeypatch.setattr(W, "google_search", lambda q, **k: [
            self._hit("samsung_galaxy_s24_ultra", "Samsung Galaxy S24 Ultra")])
        assert W.gsmarena_full_specs("Samsung Galaxy S24") is None

    def test_an_unfetchable_page_returns_none_not_an_error(self, monkeypatch):
        monkeypatch.setattr(W, "google_search", lambda q, **k: [
            self._hit("xiaomi_poco_x5_pro", "Xiaomi Poco X5 Pro")])
        monkeypatch.setattr(W, "_fetch_page", lambda url: "")  # Turnstile / network failure
        assert W.gsmarena_full_specs("Xiaomi Poco X5 Pro") is None


class TestGsmarenaKeySpecs:
    def _result(self, slug, name, snippet=GSMA_FEATURES):
        return {"url": f"https://www.gsmarena.com/{slug}-12771.php",
                "title": f"{name} - Full phone specifications", "snippet": snippet}

    def test_a_different_tier_is_rejected(self, monkeypatch):
        monkeypatch.setattr(W, "google_search", lambda q, **k: [
            self._result("samsung_galaxy_s24_ultra", "Samsung Galaxy S24 Ultra")])
        assert W.gsmarena_key_specs("Samsung Galaxy S24") is None

    def test_the_same_phone_is_accepted_and_cited(self, monkeypatch):
        monkeypatch.setattr(W, "google_search", lambda q, **k: [
            {"url": "https://www.gsmarena.com/oneplus_13s_5g-reviews-13818p8.php",
             "title": "OnePlus 13s - User opinions and reviews", "snippet": GSMA_FEATURES},
            self._result("oneplus_13s_5g", "OnePlus 13s")])
        out = W.gsmarena_key_specs("OnePlus 13s")
        assert out["source"] == {"name": "GSMArena",
                                 "url": "https://www.gsmarena.com/oneplus_13s_5g-12771.php"}
        assert {"label": "Battery", "value": "5850 mAh"} in out["items"]

    def test_candidates_skip_marketplaces_and_bot_walled_sites(self):
        urls = W._page_candidates([
            {"url": "https://www.amazon.in/dp/B0F8BVSK21"},
            {"url": "https://www.flipkart.com/x/p/itm1"},
            {"url": "https://www.gsmarena.com/oneplus_13s_5g-13818.php"},
            {"url": "https://www.youtube.com/watch?v=abc"},
            {"url": "https://www.boat-lifestyle.com/products/airdopes?srsltid=AU7"},
        ])
        assert urls == ["https://www.boat-lifestyle.com/products/airdopes"]


class TestFetchFallbackSpecs:
    def test_a_phone_uses_gsmarenas_real_page_alone(self, cache, monkeypatch):
        """'use this only': when GSMArena's own page has the specs, the
        generic web search never runs on top of it, even though a maker
        page (oneplus.in here) is available too -- only ONE source."""
        def search(q, **k):
            if q.startswith("site:gsmarena.com"):
                return [{"url": "https://www.gsmarena.com/oneplus_13s_5g-13818.php",
                         "title": "OnePlus 13s - Full phone specifications", "snippet": ""}]
            return [{"url": "https://www.oneplus.in/13s/specs", "title": "OnePlus 13s Specs"}]

        def fetch(url):
            return POCO_PAGE if "gsmarena" in url else ONEPLUS_PAGE
        monkeypatch.setattr(W, "google_search", search)
        monkeypatch.setattr(W, "_fetch_page", fetch)

        out = W.fetch_fallback_specs("OnePlus 13s (Black Velvet, 12GB RAM, 256GB Storage)")
        assert out["available"] is True and out["source"] == "gsmarena"
        assert [s["name"] for s in out["sources"]] == ["GSMArena"]
        assert all(g["source"]["name"] == "GSMArena" for g in out["groups"])

    def test_a_phone_falls_back_to_the_snippet_then_the_web_when_gsmarena_has_nothing(self, cache, monkeypatch):
        """Only when GSMArena's full page can't be fetched/parsed at all
        does the generic web search step in for a phone."""
        def search(q, **k):
            if q.startswith("site:gsmarena.com"):
                return [{"url": "https://www.gsmarena.com/oneplus_13s_5g-13818.php",
                         "title": "OnePlus 13s - Full phone specifications", "snippet": ""}]
            return [{"url": "https://www.oneplus.in/13s/specs", "title": "OnePlus 13s Specs"}]

        def fetch(url):
            return "" if "gsmarena" in url else ONEPLUS_PAGE  # Turnstile/network failure
        monkeypatch.setattr(W, "google_search", search)
        monkeypatch.setattr(W, "_fetch_page", fetch)

        out = W.fetch_fallback_specs("OnePlus 13s (Black Velvet, 12GB RAM, 256GB Storage)")
        assert out["available"] is True and out["source"] == "web_search"
        assert [s["name"] for s in out["sources"]] == ["oneplus.in"]

    def test_other_products_use_the_web_page_and_never_gsmarena(self, cache, monkeypatch):
        queries = []

        def search(q, **k):
            queries.append(q)
            return [{"url": "https://www.boat-lifestyle.com/products/airdopes-141-gen2"}]
        monkeypatch.setattr(W, "google_search", search)
        monkeypatch.setattr(W, "_fetch_page", lambda url: BOAT_PAGE)

        out = W.fetch_fallback_specs("boAt Airdopes 141 Gen 2, 4 Mics ENx Tech")
        assert out["source"] == "web_search"
        assert out["sources"] == [{"name": "boat-lifestyle.com",
                                   "url": "https://www.boat-lifestyle.com/products/airdopes-141-gen2"}]
        assert not any("gsmarena" in q for q in queries)

    def test_a_page_that_does_not_name_the_product_is_rejected(self, cache, monkeypatch):
        monkeypatch.setattr(W, "google_search",
                            lambda q, **k: [{"url": "https://www.oneplus.in/13s/specs"}])
        monkeypatch.setattr(W, "_fetch_page", lambda url: ONEPLUS_PAGE)
        assert W.fetch_fallback_specs("boAt Airdopes 141 Gen 2")["available"] is False

    def test_results_and_misses_are_cached(self, cache, monkeypatch):
        search = MagicMock(return_value=[])
        monkeypatch.setattr(W, "google_search", search)
        W.fetch_fallback_specs("boAt Airdopes 141 Gen 2")
        W.fetch_fallback_specs("boAt Airdopes 141 Gen 2")
        assert search.call_count == 1

    def test_never_raises(self, cache, monkeypatch):
        monkeypatch.setattr(W, "google_search", MagicMock(side_effect=RuntimeError("boom")))
        out = W.fetch_fallback_specs("OnePlus 13s")
        assert out["available"] is False and "boom" in out["reason"]


class TestProductSpecsOrder:
    """services._product_specs: Amazon.in listing, then the web chain, then
    AI -- EXCEPT for a phone, where the web chain (GSMArena) goes first
    (2026-09-16: "take from gsm arena for all the mobile phones, use this
    only")."""

    WEB = {"available": True, "reason": None, "source": "web_search",
           "groups": [{"name": "Specifications", "items": [{"label": "Weight", "value": "4 g"}],
                       "source": {"name": "maker.test", "url": "https://maker.test/p"}}],
           "about": [], "sources": [{"name": "maker.test", "url": "https://maker.test/p"}]}
    GSMA_WEB = {"available": True, "reason": None, "source": "gsmarena",
               "groups": [{"name": "Platform", "items": [{"label": "Chipset", "value": "Snapdragon 778G"}],
                           "source": {"name": "GSMArena", "url": "https://gsmarena.com/x-1.php"}}],
               "about": [], "sources": [{"name": "GSMArena", "url": "https://gsmarena.com/x-1.php"}]}
    AMAZON_LISTING = {"available": True, "groups": [{"name": "Item details", "items": []}],
                      "about": [], "source_url": "https://www.amazon.in/dp/B0TEST0000"}

    def test_a_phone_prefers_gsmarena_over_a_matched_amazon_listing(self):
        from src.api import services as S
        with patch.object(S, "_matched_asin", return_value="B0TEST0000"), \
             patch.object(S, "_amazon_spec_details", return_value=self.AMAZON_LISTING), \
             patch("src.collect.web_specs.fetch_fallback_specs", return_value=self.GSMA_WEB) as web:
            out = S._product_specs("Xiaomi Poco X5 Pro", [])
        assert out["source"] == "gsmarena"
        web.assert_called_once()

    def test_a_phone_falls_back_to_amazon_when_gsmarena_has_nothing(self):
        from src.api import services as S
        miss = {"available": False, "reason": "x", "source": None, "groups": [],
                "about": [], "sources": []}
        with patch.object(S, "_matched_asin", return_value="B0TEST0000"), \
             patch.object(S, "_amazon_spec_details", return_value=self.AMAZON_LISTING), \
             patch("src.collect.web_specs.fetch_fallback_specs", return_value=miss):
            out = S._product_specs("Xiaomi Poco X5 Pro", [])
        assert out["source"] == "amazon_live"

    def test_a_non_phone_still_prefers_its_own_amazon_listing_over_the_web(self):
        from src.api import services as S
        with patch.object(S, "_matched_asin", return_value="B0TEST0000"), \
             patch.object(S, "_amazon_spec_details", return_value=self.AMAZON_LISTING), \
             patch("src.collect.web_specs.fetch_fallback_specs", return_value=self.GSMA_WEB) as web:
            out = S._product_specs("boAt Airdopes 141 Gen 2", [])
        assert out["source"] == "amazon_live"
        web.assert_not_called()

    def test_the_chatbot_prefers_gsmarena_for_a_phone_too(self):
        from src.api import services as S
        with patch.object(S, "_matched_asin", return_value="B0TEST0000"), \
             patch.object(S, "_amazon_spec_details", return_value=self.AMAZON_LISTING), \
             patch("src.collect.web_specs.fetch_fallback_specs", return_value=self.GSMA_WEB):
            sheet = S._chat_spec_sheet("Xiaomi Poco X5 Pro", [])
        assert sheet["source"] == "gsmarena"

    def test_the_amazon_listing_wins_and_the_web_is_never_searched(self):
        from src.api import services as S
        listing = {"available": True, "groups": [{"name": "Battery", "items": []}],
                   "about": [], "source_url": "https://www.amazon.in/dp/B0TEST0000"}
        with patch.object(S, "_matched_asin", return_value="B0TEST0000"), \
             patch.object(S, "_amazon_spec_details", return_value=listing), \
             patch("src.collect.web_specs.fetch_fallback_specs") as web:
            out = S._product_specs("Test Earbuds", [])
        assert out["source"] == "amazon_live"
        web.assert_not_called()

    def test_the_web_is_used_when_amazon_has_no_table(self):
        from src.api import services as S
        with patch.object(S, "_matched_asin", return_value=None), \
             patch("src.collect.web_specs.fetch_fallback_specs", return_value=self.WEB), \
             patch("src.intelligence.product_specs.generate_full_specs") as ai:
            out = S._product_specs("Test Earbuds", [])
        assert out["source"] == "web_search"
        assert out["sources"] == self.WEB["sources"]
        ai.assert_not_called()

    def test_ai_is_the_last_resort(self):
        from src.api import services as S
        miss = {"available": False, "reason": "none", "source": None, "groups": [],
                "about": [], "sources": []}
        ai_sheet = {"available": True, "reason": None, "confidence": "low", "model": "m",
                    "groups": [{"name": "Audio", "items": [{"label": "Driver", "value": "10 mm"}]}]}
        with patch.object(S, "_matched_asin", return_value=None), \
             patch("src.collect.web_specs.fetch_fallback_specs", return_value=miss), \
             patch("src.intelligence.product_specs.generate_full_specs", return_value=ai_sheet):
            out = S._product_specs("Test Earbuds", [])
        assert out["source"] == "ai_generated_unverified"

    def test_the_chatbot_gets_the_web_sheet_with_its_source_named(self):
        from src.api import services as S
        with patch.object(S, "_matched_asin", return_value=None), \
             patch("src.collect.web_specs.fetch_fallback_specs", return_value=self.WEB):
            sheet = S._chat_spec_sheet("Test Earbuds", [])
        assert sheet["label"] == "maker.test (found by web search)"
        assert sheet["chip"] == "maker.test"
