"""
The API's contract with the frontend.

What is pinned here is what would let the dashboard drift away from the
analysis: a second scoring path, a refusal rendered as an error, or a
drill-through that shows units the factor never consumed.

Nothing in this file needs a database or the network any more: every
assessment collects live, and tests/conftest.py's autouse fixture supplies
canned units for all three sources so the real pipeline runs end to end
without ever leaving this machine.

CORRECTION, 2026-09-05: live collection now goes through a persistent
Postgres cache (src/db/collection_cache.py::get_or_refresh) that
_assess_events/_assess/collect_live_units all call. This file still needs
no real database: tests/conftest.py's `_no_live_collection_cache_in_tests`
autouse fixture forces get_or_refresh to always miss and never touch
Postgres, so every test here still exercises collection+scoring exactly as
before -- see that fixture's own docstring.
"""

from unittest.mock import patch

import pytest

fastapi = pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from src.api.main import build_app  # noqa: E402
from src.api.services import FACTOR_INFO, VALIDATION, _verdict_for_band  # noqa: E402
from tests.conftest import fake_units  # noqa: E402


@pytest.fixture(scope="module")
def client():
    return TestClient(build_app())


class TestFactorInfo:
    def test_every_factor_is_described(self):
        assert set(FACTOR_INFO) == {"f1", "f2", "f3", "f4", "f5", "f6"}

    def test_the_caveats_live_in_one_place(self):
        """
        NFR11: the copy must never imply a verdict on product quality. Keeping
        the wording in the API stops each view inventing its own -- and a
        hand-written caveat block has already gone stale twice in this project
        (score_corpus, then demo.py claiming f3 unavailable while printing it).
        """
        # f1 moved from "closed" (no working detector) to "live" on
        # 2026-08-20, when src.intelligence.heuristic_fabrication -- a
        # label-free alternative to the disabled supervised classifier --
        # started filling fabrication_prob. See that module's own
        # provenance record for the validation this rests on.
        assert FACTOR_INFO["f1"]["status"] == "live"
        assert "UNDER-counts" in FACTOR_INFO["f1"]["caveat"]
        assert "UNDER-counts" in FACTOR_INFO["f3"]["caveat"]
        assert "not that a campaign" in FACTOR_INFO["f5"]["caveat"]

    def test_f5_caveat_does_not_claim_a_campaign(self):
        assert "proven" in FACTOR_INFO["f5"]["caveat"].lower()


class TestHealth:
    def test_health(self, client):
        assert client.get("/api/health").json() == {"ok": True}


class TestResolve:
    """
    /api/resolve and /api/resolve_link -- the "do you mean this product?"
    confirmation step. Neither may ever touch a real opencli subprocess in
    tests (no network, no browser bridge here), so search_amazon_in and
    link_preview.fetch_preview are monkeypatched the same way conftest.py's
    autouse fixture already fakes the three live collectors.
    """

    def test_resolve_asks_for_a_category_on_a_bare_brand_name(self, client, monkeypatch):
        """"Samsung" alone must never silently resolve to an arbitrary
        Samsung product -- it should ask what category, not search at all."""
        def must_not_be_called(q):
            raise AssertionError("search_amazon_in must not run for a bare brand")
        monkeypatch.setattr("src.collect.amazon_in_opencli.search_amazon_in", must_not_be_called)

        r = client.get("/api/resolve", params={"q": "Samsung"})
        body = r.json()
        assert body["candidates"] == []
        assert "clarify" in body
        assert "Samsung" in body["clarify"]["message"]
        assert len(body["clarify"]["chips"]) > 0
        assert {"label": "Mobile Phones", "term": "mobile"} in body["clarify"]["chips"]

    def test_resolve_does_not_clarify_brand_plus_category(self, client, monkeypatch):
        """"Samsung mobile" already carries enough signal -- it should
        search normally, not ask a clarifying question."""
        monkeypatch.setattr(
            "src.collect.amazon_in_opencli.search_amazon_in",
            lambda q: [("Samsung Galaxy A56", "B0H1X5XP25")])
        monkeypatch.setattr(
            "src.resolve.link_preview.fetch_preview",
            lambda url, title_fallback=None: {
                "available": True, "title": title_fallback,
                "image_url": None, "source_url": url})

        r = client.get("/api/resolve", params={"q": "Samsung mobile"})
        body = r.json()
        assert "clarify" not in body
        assert len(body["candidates"]) == 1

    def test_resolve_returns_a_candidate_per_search_hit_with_its_own_image(self, client, monkeypatch):
        monkeypatch.setattr(
            "src.collect.amazon_in_opencli.search_amazon_in",
            lambda q: [("Boat Rockerz 255 Pro+", "B0CKRC958Z"),
                       ("Boat Rockerz 235v2", "B08L5WVXCT")])
        monkeypatch.setattr(
            "src.resolve.link_preview.fetch_preview",
            lambda url, title_fallback=None: {
                "available": True, "title": title_fallback,
                "image_url": f"https://m.media-amazon.com/{url.rsplit('/', 1)[-1]}.jpg",
                "source_url": url})

        r = client.get("/api/resolve", params={"q": "boat rockerz"})
        body = r.json()
        assert len(body["candidates"]) == 2
        first = body["candidates"][0]
        assert first["title"] == "Boat Rockerz 255 Pro+"
        assert first["image_url"] == "https://m.media-amazon.com/B0CKRC958Z.jpg"
        assert first["source_url"] == "https://www.amazon.in/dp/B0CKRC958Z"
        assert first["product_id"]  # minted, never blank

    def test_resolve_filters_out_irrelevant_hits(self, client, monkeypatch):
        """
        CONFIRMED LIVE 2026-08-31: searching "iphone" returned amazon.in's
        own shopping-cart widget markup instead of search results -- real
        /gp/product/ links, but for whatever the connected account's actual
        cart already held (a sprouts jar, a wireless mouse, a health
        supplement). search_amazon_in's own parser has no way to tell that
        apart from real search hits; the relevance gate (the same one
        find_listing already applies to its own best match) does, by
        checking the RESULT against the QUERY rather than trusting the page
        it came from.
        """
        monkeypatch.setattr(
            "src.collect.amazon_in_opencli.search_amazon_in",
            lambda q: [("Apritex 500ML Sprouts Maker Jar", "B0H5KN8T4X"),
                       ("Arctic Fox Pureview Wireless Mouse", "B0CP9L78N1"),
                       ("Supply6 360 Ultimate Health Powder", "B0BRJG8X3F")])
        monkeypatch.setattr(
            "src.resolve.link_preview.fetch_preview",
            lambda url, title_fallback=None: {
                "available": True, "title": title_fallback,
                "image_url": None, "source_url": url})

        r = client.get("/api/resolve", params={"q": "iphone"})
        assert r.json() == {"candidates": []}

    def test_resolve_degrades_to_empty_list_when_search_fails(self, client, monkeypatch):
        """The frontend's job on an empty list is to fall back to the old
        direct-search flow -- this endpoint must never turn a broken
        confirmation step into a 500 or a blocked user."""
        from src.collect.amazon_in_opencli import OpenCliError

        def boom(q):
            raise OpenCliError("browser extension not connected")
        monkeypatch.setattr("src.collect.amazon_in_opencli.search_amazon_in", boom)

        r = client.get("/api/resolve", params={"q": "anything"})
        assert r.status_code == 200
        assert r.json() == {"candidates": []}

    def test_resolve_link_always_returns_200_even_when_unavailable(self, client, monkeypatch):
        monkeypatch.setattr(
            "src.resolve.link_preview.fetch_preview",
            lambda url, title_fallback=None: {
                "available": False, "reason": "opencli timed out",
                "title": url, "image_url": None, "source_url": url})

        r = client.get("/api/resolve_link", params={"url": "https://example.com/some-product"})
        body = r.json()
        assert r.status_code == 200
        assert body["available"] is False
        assert body["image_url"] is None
        assert body["product_id"]  # still minted from the fallback title
        assert body["source_url"] == "https://example.com/some-product"

    def test_resolve_link_uses_the_fetched_title_and_image_on_success(self, client, monkeypatch):
        monkeypatch.setattr(
            "src.resolve.link_preview.fetch_preview",
            lambda url, title_fallback=None: {
                "available": True, "title": "Noise Buds VS202",
                "image_url": "https://example.com/img.jpg", "source_url": url})

        r = client.get("/api/resolve_link", params={"url": "https://example.com/p/123"})
        body = r.json()
        assert body["title"] == "Noise Buds VS202"
        assert body["image_url"] == "https://example.com/img.jpg"
        assert body["available"] is True


class TestAssessStreamUsesTheCollectionCache:
    """
    Regression test for the 2026-09-05 fix (Critical Finding while planning
    the persistent collection cache): _assess_events used to call each
    ensure_*_collected function DIRECTLY, bypassing demo.collect_live_units
    entirely (it needs per-source SSE events that function doesn't expose).
    That meant a caching layer wired only into collect_live_units would
    have benefited the CLI while leaving GET /api/product/{id}/assess-stream
    -- the actual dashboard hot path -- permanently uncached. Both now call
    src.db.collection_cache.get_or_refresh directly, so this overrides the
    suite's own always-miss autouse fixture with a stateful fake that
    behaves like a real cache (miss once per source, hit from then on) to
    prove the wiring reaches this endpoint specifically, not just the CLI.
    """

    def test_second_assess_stream_call_does_not_recollect_any_source(self, client, monkeypatch):
        pid, title = "LIVE-cache-wiring-check", "Cache Wiring Check Product"
        cached_by_source: dict = {}
        call_counts = {"reddit": 0, "amazon": 0, "youtube": 0}

        def fake_get_or_refresh(product_id, source, collect_fn):
            if source in cached_by_source:
                return cached_by_source[source]
            call_counts[source] += 1
            units = collect_fn()
            cached_by_source[source] = units
            return units

        monkeypatch.setattr("src.db.collection_cache.get_or_refresh", fake_get_or_refresh)
        monkeypatch.setattr("src.collect.reddit_live.ensure_reddit_collected",
                            lambda *a, **k: fake_units("reddit"))
        monkeypatch.setattr("src.collect.amazon_in_live.ensure_amazon_in_collected",
                            lambda *a, **k: fake_units("amazon"))
        monkeypatch.setattr("src.collect.youtube_live.ensure_youtube_collected",
                            lambda *a, **k: (fake_units("youtube"), {}))

        r1 = client.get(f"/api/product/{pid}/assess-stream", params={"title": title})
        r2 = client.get(f"/api/product/{pid}/assess-stream", params={"title": title})

        assert r1.status_code == 200
        assert r2.status_code == 200
        assert call_counts == {"reddit": 1, "amazon": 1, "youtube": 1}


class TestAskSpecFallback:
    """
    GET /api/product/{id}/ask -- src.intelligence.product_specs' labeled,
    AI-generated fallback (added 2026-09-05), which must appear ONLY when
    the evidence-grounded rag_answer itself abstains, and never otherwise.
    Mocks src.rag.answer directly (the name the route imports fresh from
    src.rag each call) so both branches are exercised without depending on
    real retrieval internals -- tests/test_rag_filter.py already covers
    those.
    """

    PID = "LIVE-test-wireless-earbuds"
    TITLE = "Test Wireless Earbuds"

    def test_no_spec_answer_when_rag_answer_does_not_abstain(self, client):
        grounded = {"question": "q", "abstained": False, "passages": ["a real quote"]}
        with patch("src.rag.answer", return_value=grounded), \
             patch("src.intelligence.product_specs.generate_spec_answer") as mock_spec:
            r = client.get(f"/api/product/{self.PID}/ask",
                           params={"title": self.TITLE, "q": "is this compatible with a MacBook?"})
        assert r.status_code == 200
        mock_spec.assert_not_called()
        assert "spec_answer" not in r.json()

    def test_spec_answer_appears_only_on_abstention_and_is_labeled(self, client):
        abstained = {"question": "q", "abstained": True, "passages": []}
        spec_result = {"available": True, "reason": None,
                       "answer": "It uses Bluetooth, which macOS supports natively -- "
                                 "confirm the exact version against the box.",
                       "confidence": "medium", "model": "gemini-3.5-flash-lite"}
        with patch("src.rag.answer", return_value=abstained), \
             patch("src.intelligence.product_specs.generate_spec_answer",
                   return_value=spec_result) as mock_spec:
            r = client.get(f"/api/product/{self.PID}/ask",
                           params={"title": self.TITLE, "q": "is this compatible with a MacBook?"})
        assert r.status_code == 200
        body = r.json()
        mock_spec.assert_called_once()
        assert body["spec_answer"]["available"] is True
        assert body["spec_answer"]["answer"] == spec_result["answer"]
        assert body["spec_answer"]["source"] == "ai_generated_unverified"

    def test_spec_answer_failure_does_not_break_the_endpoint(self, client):
        """The one contract that matters most: a broken Gemini call must
        cost one missing fallback field, never a 500 on /ask."""
        abstained = {"question": "q", "abstained": True, "passages": []}
        unavailable = {"available": False, "reason": "RuntimeError: boom",
                       "answer": None, "confidence": None, "model": None}
        with patch("src.rag.answer", return_value=abstained), \
             patch("src.intelligence.product_specs.generate_spec_answer",
                   return_value=unavailable):
            r = client.get(f"/api/product/{self.PID}/ask",
                           params={"title": self.TITLE, "q": "is this compatible with a MacBook?"})
        assert r.status_code == 200
        assert r.json()["spec_answer"]["available"] is False


class TestProduct:
    """
    The regression tests for the decision that the API reuses demo.py's
    collection and scoring path rather than reimplementing either. The
    autouse conftest fixture supplies canned units for reddit/amazon_in/
    youtube, so these exercise the real pipeline without touching a network.
    """

    PID = "LIVE-test-wireless-earbuds"
    TITLE = "Test Wireless Earbuds"

    def test_the_payload_carries_the_sponsorship_panel(self, client):
        """
        The panel is derived, not collected, so it must ship on every
        assessment -- including one whose units carry no sponsorship signal
        at all, where its own honest answer is a status rather than silence.
        See services._sponsorship_transparency for the gating rules.
        """
        r = client.get(f"/api/product/{self.PID}", params={"title": self.TITLE})
        assert r.status_code == 200
        s = r.json()["sponsorship"]
        assert s["status"] in {"ok", "below_gate", "no_youtube"}
        assert isinstance(s["items"], list)
        # Rates are the factor's to withhold; the block never invents one.
        if s["status"] != "ok":
            assert s["matrix"] is None

    def test_contributions_sum_to_the_score(self, client):
        """
        FR28. If this drifts, the breakdown shown to an examiner does not add
        up to the headline number, which is the most visible possible defect.
        """
        r = client.get(f"/api/product/{self.PID}", params={"title": self.TITLE})
        p = r.json()
        total = sum(f["contribution"] for f in p["factors"] if f["available"])
        assert total == pytest.approx(p["trust_score"], abs=0.01)

    def test_matches_the_demo_cli_exactly(self, client):
        """
        THE REASON THE API HAS NO SCORING LOGIC. A second implementation is
        what produced the 50.7-vs-49.3 divergence between demo.py and the
        analysis on 8 August, caused by the database lacking like_count --
        now there is exactly one COLLECTION path as well as one scoring path
        (demo.collect_live_units), so this compares the API's answer against
        that same shared function called directly.
        """
        from src.intelligence import credibility, heuristic_fabrication, sponsorship
        from src.intelligence import sentiment as sentiment_mod
        from src.trust.score import compute_trust_score
        import demo as D

        r = client.get(f"/api/product/{self.PID}", params={"title": self.TITLE})
        units, video_meta = D.collect_live_units(self.PID, self.TITLE)
        sentiment_mod.apply_sentiment(units)
        credibility.apply_credibility(units)
        heuristic_fabrication.apply_heuristic_fabrication(units)
        sponsorship.apply_sponsorship(units, cache=video_meta)
        expected = compute_trust_score(units)["trust_score"]
        assert r.json()["trust_score"] == pytest.approx(expected, abs=1e-6)

    def test_a_refusal_is_200_not_an_error(self, client, monkeypatch):
        """
        A refusal is the system working, not failing. Returning 4xx would let
        a frontend render the project's most defensible behaviour as a crash.
        Forces thin evidence (well under N_MIN=20) for this one test only.
        """
        monkeypatch.setattr("src.collect.reddit_live.ensure_reddit_collected",
                            lambda *a, **k: fake_units("reddit", 2))
        monkeypatch.setattr("src.collect.amazon_in_live.ensure_amazon_in_collected",
                            lambda *a, **k: fake_units("amazon", 2))
        monkeypatch.setattr("src.collect.youtube_live.ensure_youtube_collected",
                            lambda *a, **k: (fake_units("youtube", 2), {}))

        r = client.get("/api/product/LIVE-thin-evidence",
                       params={"title": "Thin Evidence Product"})
        assert r.status_code == 200
        body = r.json()
        assert body["refused"] is True
        assert body["refusal_reason"]
        assert body["trust_score"] is None

    def test_no_evidence_anywhere_is_404(self, client, monkeypatch):
        """The one genuinely-empty case -- all three sources reachable but
        none has any discussion of the query at all."""
        monkeypatch.setattr("src.collect.reddit_live.ensure_reddit_collected",
                            lambda *a, **k: [])
        monkeypatch.setattr("src.collect.amazon_in_live.ensure_amazon_in_collected",
                            lambda *a, **k: [])
        monkeypatch.setattr("src.collect.youtube_live.ensure_youtube_collected",
                            lambda *a, **k: ([], {}))

        r = client.get("/api/product/LIVE-nothing-at-all",
                       params={"title": "Nothing At All Product"})
        assert r.status_code == 404

    def test_units_drill_through_respects_the_factor(self, client, monkeypatch):
        """
        FR36. f3 reads only units carrying a video declaration; returning the
        whole set for every factor would make the drill-through a lie of
        omission. video_sponsored is pre-set on the canned units here (rather
        than relying on a real cache match) so the filter has something real
        to select between -- src/intelligence/sponsorship.py's own tests
        cover the cache-matching logic itself.
        """
        youtube_units = fake_units("youtube", 6)
        youtube_units[0].video_sponsored = True
        youtube_units[1].video_sponsored = False
        # The rest stay None -- "never asked", and must be excluded.
        monkeypatch.setattr("src.collect.youtube_live.ensure_youtube_collected",
                            lambda *a, **k: (youtube_units, {}))

        r = client.get(f"/api/product/{self.PID}/units",
                       params={"title": self.TITLE, "factor": "f3", "limit": 5})
        body = r.json()
        assert 0 < body["n_returned"] <= 5
        assert all(u["video_sponsored"] is not None for u in body["units"])


class TestEvidenceQuality:
    """
    The "evidence quality" panel: not a bare unit count, but relevant ->
    useful -> aspect-covered -> cross-source-agreeing, all read from work the
    pipeline already does. See _evidence_quality_summary's own docstring in
    main.py -- these numbers are explanatory and must never move the score.
    """

    PID = "LIVE-test-wireless-earbuds"
    TITLE = "Test Wireless Earbuds"

    def test_present_on_a_real_response_with_the_expected_shape(self, client):
        r = client.get(f"/api/product/{self.PID}", params={"title": self.TITLE})
        eq = r.json()["evidence_quality"]
        for key in ("n_relevant", "n_useful_evidence", "n_low_information",
                    "n_informativeness_unscored", "aspect_coverage",
                    "aspect_coverage_total", "n_platforms",
                    "cross_source_agreement"):
            assert key in eq, key

    def test_useful_plus_low_plus_unscored_equals_relevant(self, client):
        r = client.get(f"/api/product/{self.PID}", params={"title": self.TITLE})
        eq = r.json()["evidence_quality"]
        assert (eq["n_useful_evidence"] + eq["n_low_information"]
                + eq["n_informativeness_unscored"]) == eq["n_relevant"]

    def test_aspect_coverage_never_exceeds_the_taxonomy_size(self, client):
        r = client.get(f"/api/product/{self.PID}", params={"title": self.TITLE})
        eq = r.json()["evidence_quality"]
        assert 0 <= eq["aspect_coverage"] <= eq["aspect_coverage_total"]

    def test_does_not_change_the_trust_score(self, client):
        # The whole point: this panel is descriptive. Two identical requests
        # (cache hit) must score identically regardless of evidence_quality
        # being computed at all.
        r1 = client.get(f"/api/product/{self.PID}", params={"title": self.TITLE})
        r2 = client.get(f"/api/product/{self.PID}", params={"title": self.TITLE})
        assert r1.json()["trust_score"] == r2.json()["trust_score"]


class TestAgreementLabel:
    """_agreement_label's bucket edges -- reused directly from constants.D0's
    own documented calibration (f4 = 0.66/0.46/0.24 at mild/moderate/strong
    disagreement), not invented separately."""

    def test_none_is_not_available(self):
        from src.api.services import _agreement_label

        assert _agreement_label(None) == "Not available"

    def test_at_or_above_mild_disagreement_threshold_is_strong(self):
        from src.api.services import _agreement_label

        assert _agreement_label(0.66) == "Strong"
        assert _agreement_label(1.0) == "Strong"

    def test_between_moderate_and_mild_is_moderate(self):
        from src.api.services import _agreement_label

        assert _agreement_label(0.46) == "Moderate"
        assert _agreement_label(0.60) == "Moderate"

    def test_below_moderate_threshold_is_weak(self):
        from src.api.services import _agreement_label

        assert _agreement_label(0.45) == "Weak"
        assert _agreement_label(0.0) == "Weak"


class TestVerdict:
    """
    Three tiers, not two -- requested directly, after the fact: "Mixed" is
    its own middle ground rather than being folded into "Not recommended",
    since a borderline evidence base and a genuinely thin one are not the
    same thing to tell a reader. Pure function, tested directly rather than
    through a live assessment whose band the canned fixture data doesn't
    pin down deterministically.

    Only "Strong" (80-100) is an unqualified Recommended -- "Reasonably
    trustworthy" (60-79) moved into the caution tier, requested directly:
    a 68, barely above the Mixed boundary, should not read the same as an
    85. SCORE_BANDS' own blurb for that band ("mostly sound, with caveats
    worth reading") already said as much; the verdict just stopped
    contradicting it with an unqualified "Recommended" one tier up.
    """

    def test_only_strong_is_an_unqualified_recommended(self):
        assert _verdict_for_band("Strong") == "Recommended"

    def test_reasonably_trustworthy_is_caution_not_recommended(self):
        assert _verdict_for_band("Reasonably trustworthy") == "Recommended with caution"

    def test_mixed_is_also_the_caution_tier(self):
        assert _verdict_for_band("Mixed") == "Recommended with caution"

    def test_low_band_is_not_recommended(self):
        assert _verdict_for_band("Low - treat with caution") == "Not recommended"

    def test_unknown_or_missing_band_has_no_verdict(self):
        assert _verdict_for_band(None) is None
        assert _verdict_for_band("some future band name") is None


class TestValidationDisclosure:
    """
    RETRACTED 2026-08-30: the old E6 rho=-0.11 null-result numbers this class
    used to pin were withdrawn -- their annotation dataset's human provenance
    could not be established. `validation` reported a plain PENDING status
    with no numeric claim at all until 2026-09-02, when a second,
    independently-verified study found a real result (see VALIDATION in
    src/api/main.py and docs/methodology.md section 5). What must still
    hold, retraction or not: `validation` ships alongside every verdict, and
    it is always exactly the one shared VALIDATION constant -- never a
    per-request or invented value.
    """

    def test_ships_alongside_verdict_whenever_one_exists(self, client):
        r = client.get(f"/api/product/{TestProduct.PID}",
                       params={"title": TestProduct.TITLE})
        body = r.json()
        if body["verdict"] is not None:
            assert body["verdict_note"] is not None
            assert body["validation"] is not None
        else:
            assert body["verdict_note"] is None
            assert body["validation"] is None

    def test_validation_is_always_the_one_shared_constant(self, client):
        """Whatever VALIDATION currently says, every response must carry
        that exact object -- never a per-request or fabricated variant."""
        r = client.get(f"/api/product/{TestProduct.PID}",
                       params={"title": TestProduct.TITLE})
        body = r.json()
        if body["validation"] is not None:
            assert body["validation"] == VALIDATION


class TestSessionRecent:
    """
    GET /api/session/recent -- backs "Compare with products you checked".
    Deliberately NOT a recommendation engine: reads only _ASSESS_CACHE,
    which conftest.py's _clear_assess_cache fixture resets before every
    test, so each test here controls exactly what's "in session" without
    leaking between tests.
    """

    def test_a_just_assessed_product_appears(self, client):
        client.get(f"/api/product/{TestProduct.PID}", params={"title": TestProduct.TITLE})
        r = client.get("/api/session/recent")
        assert r.status_code == 200
        ids = [p["product_id"] for p in r.json()["products"]]
        assert TestProduct.PID in ids

    def test_excludes_the_given_product_id(self, client):
        client.get(f"/api/product/{TestProduct.PID}", params={"title": TestProduct.TITLE})
        r = client.get("/api/session/recent", params={"exclude": TestProduct.PID})
        ids = [p["product_id"] for p in r.json()["products"]]
        assert TestProduct.PID not in ids

    def test_a_refused_product_never_appears(self, client, monkeypatch):
        """A refusal is still cached (it's a valid, 200 outcome -- see
        _assess's own docstring) but must never be offered as a
        'comparison,' which would misrepresent 'not enough evidence to
        score' as a real result."""
        monkeypatch.setattr("src.collect.reddit_live.ensure_reddit_collected",
                            lambda *a, **k: fake_units("reddit", 2))
        monkeypatch.setattr("src.collect.amazon_in_live.ensure_amazon_in_collected",
                            lambda *a, **k: fake_units("amazon", 2))
        monkeypatch.setattr("src.collect.youtube_live.ensure_youtube_collected",
                            lambda *a, **k: (fake_units("youtube", 2), {}))
        pid = "LIVE-recent-refused"
        client.get(f"/api/product/{pid}", params={"title": "Refused Product"})
        r = client.get("/api/session/recent")
        ids = [p["product_id"] for p in r.json()["products"]]
        assert pid not in ids

    def test_carries_the_same_real_numbers_the_product_endpoint_would(self, client):
        """Not a second, drifting summary of the product -- the exact same
        trust_score/band/verdict GET /api/product/{id} itself returns."""
        product_body = client.get(f"/api/product/{TestProduct.PID}",
                                  params={"title": TestProduct.TITLE}).json()
        recent = client.get("/api/session/recent").json()["products"]
        entry = next(p for p in recent if p["product_id"] == TestProduct.PID)
        assert entry["trust_score"] == product_body["trust_score"]
        assert entry["band"] == product_body["band"]
        assert entry["verdict"] == product_body["verdict"]


class TestSearch:
    def test_returns_a_minted_product_id_and_title(self, client):
        """No catalogue to resolve against any more -- every query mints an
        ephemeral id and is treated as a fresh live assessment."""
        r = client.get("/api/search", params={"q": "some brand new gadget"})
        assert r.status_code == 200
        body = r.json()
        assert body["product_id"].startswith("LIVE-")
        assert body["title"] == "some brand new gadget"

    def test_the_same_query_mints_the_same_id(self):
        """An exact repeat always mints the same id -- trivially true via
        the slug fallback even before identity_cache's fuzzy match runs."""
        import demo as D

        first = D.mint_ephemeral_product("repeat query")
        second = D.mint_ephemeral_product("repeat query")
        assert first == second

    def test_a_differently_phrased_repeat_reuses_the_first_id(self):
        """The real case this was built for (2026-09-16): a second, more
        specific search for the same product must not mint a second,
        unrelated id -- see src.resolve.identity_cache's own docstring for
        the live-measured similarity numbers behind the 0.82 bar."""
        import demo as D

        first = D.mint_ephemeral_product("poco x5 pro")
        second = D.mint_ephemeral_product("X5 Pro 5G (Horizon Blue, 256 GB) (8 GB RAM)")
        assert second == first

    def test_an_unrelated_query_still_mints_its_own_id(self):
        import demo as D

        first = D.mint_ephemeral_product("poco x5 pro")
        other = D.mint_ephemeral_product("Sony WH-1000XM5")
        assert other[0] != first[0]


class TestAiSummary:
    """
    GET /api/product/{id}/summary. Forces the no-key path explicitly (rather
    than relying on the environment happening to have none configured) so
    these stay offline checks of the graceful-degradation path specifically,
    not a live call to Gemini -- see tests/test_llm_summary.py for the mocked
    coverage of what happens once a key exists.
    """

    PID = "LIVE-test-ai-summary"
    TITLE = "Test AI Summary Product"

    @pytest.fixture(autouse=True)
    def no_real_gemini_calls(self, monkeypatch):
        # delenv alone isn't enough: src.intelligence.gemini.api_key() calls
        # load_env() internally, which would just repopulate GEMINI_API_KEY
        # from the real .env this project keeps it in. Same fix
        # test_youtube_loader.py already applies to get_youtube_client().
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        monkeypatch.setattr("src.intelligence.gemini.load_env", lambda: None)

    def test_always_returns_200_with_one_consistent_shape(self, client):
        r = client.get(f"/api/product/{self.PID}/summary", params={"title": self.TITLE})
        assert r.status_code == 200
        body = r.json()
        assert set(body) >= {"available", "reason", "summary", "pros", "cons", "model"}

    def test_no_api_key_degrades_rather_than_erroring(self, client):
        r = client.get(f"/api/product/{self.PID}/summary", params={"title": self.TITLE})
        body = r.json()
        assert body["available"] is False
        assert body["reason"]
        assert body["summary"] is None
