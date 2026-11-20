"""
src/api/product_profile.py and the gallery reader in amazon_in_opencli --
the product page's side column (category, gallery, rank, Best for).
Offline: the listing page and the assessment cache are faked.
"""

import time
from unittest.mock import patch

import pytest

from src.api import product_profile as PP
from src.collect import amazon_in_opencli as A


def _aspect(key, label, score, n):
    return {"aspect": key, "label": label, "score": score, "n_units": n}


class TestCategoryPath:
    @pytest.mark.parametrize("title,expected", [
        ("Apple iPhone 17 (256 GB) - Black", ["Electronics", "Smartphones"]),
        ("boAt Airdopes 141 TWS Earbuds", ["Electronics", "Audio"]),
        ("Philips Air Fryer HD9200", ["Home Appliances", "Kitchen Appliances"]),
        ("Dr Trust Smart BP Monitor", ["Health", "Health Devices"]),
        ("Plain Cotton T-Shirt", []),
    ])
    def test_cases(self, title, expected):
        assert PP.category_path(title) == expected


class TestBestFor:
    def test_only_well_reviewed_aspects_with_enough_mentions(self):
        aspects = [_aspect("camera", "Camera", 82, 44), _aspect("performance", "Performance", 90, 12),
                   _aspect("battery", "Battery", 50, 30),   # mixed: no tag
                   _aspect("display", "Display", 95, 3)]    # too few mentions: no tag
        tags = PP.best_for("Apple iPhone 17 (128 GB)", aspects)
        assert [t["tag"] for t in tags] == ["Heavy multitaskers", "Content creators"]
        assert tags[1]["reason"] == "Camera: 82% of 44 mentions positive"

    def test_storage_from_title_and_ram_ignored(self):
        assert PP.storage_gb("Samsung Galaxy S25 (12 GB RAM, 256 GB Storage)") == 256
        assert PP.storage_gb("Redmi 13 (8GB RAM, 128GB)") == 128
        tags = PP.best_for("Apple iPhone 17 (256 GB) - Black", [])
        assert tags == [{"tag": "Media hoarders", "aspect": None, "score": None,
                         "reason": "256 GB of storage, from the listing title"}]
        # 256 GB is small for a laptop.
        # (16GB RAM earns its own spec tag since 2026-09-26 -- see TestSpecTags.)
        small = PP.best_for("ASUS Vivobook 15 Laptop (16GB RAM, 512GB SSD)", [])
        assert "Media hoarders" not in [t["tag"] for t in small]
        assert PP.best_for("ASUS Vivobook 15 Laptop (16GB RAM, 1TB SSD)", [])[0]["reason"].startswith("1 TB")

    def test_category_specific_names_and_cap(self):
        aspects = [_aspect(k, k, 90 - i, 20) for i, k in
                   enumerate(["sound", "anc", "comfort", "call_quality", "battery"])]
        tags = PP.best_for("Sony WH-1000XM5 Wireless Headphones", aspects)
        assert [t["tag"] for t in tags] == ["Music lovers", "Noisy commutes", "All-day wear", "Frequent callers"]


class TestSessionRank:
    """Ranked by Product Score (src.intelligence.product_score), among the
    same research group, reliable scores only."""

    def _seed(self, rows):
        from src.api import services
        from tests.conftest import fake_units

        now = time.monotonic()
        for pid, title, n_pos, band in rows:
            units = fake_units("reddit", 20, product_id=pid)
            for i, u in enumerate(units):
                u.sentiment_label = "positive" if i < n_pos else "negative"
            services._ASSESS_CACHE[(pid, title)] = (now, units, {
                "trust_score": 70.0, "band": band, "refused": False, "display_number": True})

    def test_ranks_within_the_same_group_by_product_score(self):
        self._seed([("P1", "Apple iPhone 17", 12, "Strong"), ("P2", "Samsung Galaxy S25 5G", 18, "Strong"),
                    ("P3", "boAt Airdopes 141 Earbuds", 20, "Strong")])
        assert PP.session_rank("P1", "Apple iPhone 17") == {
            "rank": 2, "of": 2, "group": "Smartphones", "by": "product score"}

    def test_untrustworthy_reviews_never_rank(self):
        self._seed([("P1", "Apple iPhone 17", 12, "Strong"),
                    ("P2", "Samsung Galaxy S25 5G", 20, "Low - treat with caution")])
        assert PP.session_rank("P1", "Apple iPhone 17") is None  # alone once P2 is excluded

    def test_alone_or_refused_means_no_rank(self):
        from src.api import services
        self._seed([("P1", "Apple iPhone 17", 12, "Strong")])
        services._ASSESS_CACHE[("P9", "Nothing Phone 3")] = (time.monotonic(), [], {"trust_score": None,
                                                                                    "refused": True})
        assert PP.session_rank("P1", "Apple iPhone 17") is None


class TestGalleryParsing:
    def test_resized_deduped_and_non_product_images_dropped(self):
        raw = {"images": [
            "https://m.media-amazon.com/images/I/61HZLDc2ykL._SX679_.jpg",
            "https://m.media-amazon.com/images/I/61HZLDc2ykL._AC_US40_.jpg",   # same photo, thumb size
            "https://m.media-amazon.com/images/I/71abcDEFghL.jpg",
            "https://m.media-amazon.com/images/G/31/nav-sprite.png",           # site chrome
            "https://example.com/x.jpg", None,
        ]}
        assert A.parse_gallery(raw) == ["https://m.media-amazon.com/images/I/61HZLDc2ykL._SL800_.jpg",
                                        "https://m.media-amazon.com/images/I/71abcDEFghL._SL800_.jpg"]

    def test_capped(self):
        raw = {"images": [f"https://m.media-amazon.com/images/I/img{i:03d}X.jpg" for i in range(30)]}
        assert len(A.parse_gallery(raw)) == A.MAX_GALLERY_IMAGES

    def test_details_carry_images_even_without_a_spec_table(self):
        with patch.object(A, "_fetch_listing_page", return_value=("no table here", ["https://x/img.jpg"])):
            d = A.fetch_product_details("B0FQFYXCC4")
        assert d["available"] is False and d["images"] == ["https://x/img.jpg"]

    def test_a_failed_page_open_degrades(self):
        d = A.fetch_product_details("B0FQFYXCC4")  # OpenCLI refused by conftest
        assert d["available"] is False and d["images"] == []


class TestEndpoints:
    @pytest.fixture(scope="class")
    def client(self):
        from fastapi.testclient import TestClient

        from src.api.main import build_app
        return TestClient(build_app())

    def test_profile_shape(self, client):
        r = client.get("/api/product/LIVE-profile-shape/profile", params={"title": "Apple iPhone 17 (256 GB)"})
        body = r.json()
        assert r.status_code == 200
        assert body["category"] == ["Electronics", "Smartphones"]
        assert any(t["tag"] == "Media hoarders" for t in body["best_for"])
        assert body["rank"] is None  # the only phone checked

    def test_images_from_the_picked_listing(self, client):
        listing = {"available": True, "images": ["https://m.media-amazon.com/images/I/a._SL800_.jpg"],
                   "source_url": "https://www.amazon.in/dp/B0FQFYXCC4"}
        with patch("src.api.services._amazon_spec_details", return_value=listing) as spec:
            r = client.get("/api/product/LIVE-img/images",
                           params={"title": "Apple iPhone 17", "asin": "B0FQFYXCC4"})
        spec.assert_called_once_with("B0FQFYXCC4")
        assert r.json()["images"] == listing["images"] and r.json()["available"] is True

    def test_images_without_a_listing_degrade(self, client):
        r = client.get("/api/product/LIVE-img-none/images", params={"title": "Some Gadget"})
        assert r.status_code == 200 and r.json()["available"] is False and r.json()["images"] == []


class TestSpecTags:
    """Best-for tags from the listing title fill in when reviews earn too few."""

    def test_laptop_title_with_no_review_tags_still_gets_spec_tags(self):
        from src.api.product_profile import best_for
        title = ('Galaxy Book4 (Gray, 16GB RAM, 512GB SSD)| 15.6" Full HD Screen| '
                 'Windows 11 Home| MS Office 2021| RJ45 LAN Port')
        tags = best_for(title, [])
        assert [t["tag"] for t in tags] == [
            "Office multitasking", "Peripheral-heavy setups", "Students & office work"]
        assert all(t["reason"].endswith("from the listing title") for t in tags)
        assert tags[0]["reason"].startswith("16 GB RAM")

    def test_review_tags_come_first_and_cap_is_kept(self):
        from src.api.product_profile import MAX_BEST_FOR, best_for
        title = "Samsung Galaxy M35 5G 6000mAh Battery, 120Hz sAMOLED Display, 25W fast charging"
        aspects = [{"aspect": "camera", "label": "Camera", "score": 80, "n_units": 20}]
        tags = best_for(title, aspects)
        assert tags[0]["tag"] == "Content creators"
        assert len(tags) == MAX_BEST_FOR

    def test_8gb_ram_is_not_multitasking(self):
        from src.api.product_profile import best_for
        assert best_for("Lenovo IdeaPad Slim 3 Laptop 8GB RAM 512GB SSD", []) == []
