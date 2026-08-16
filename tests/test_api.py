"""
The API's contract with the frontend.

What is pinned here is what would let the dashboard drift away from the
analysis: a second scoring path, a refusal rendered as an error, or a
drill-through that shows units the factor never consumed.
"""

import pytest

fastapi = pytest.importorskip("fastapi")
pytest.importorskip("httpx2")
from fastapi.testclient import TestClient  # noqa: E402

from src.api.main import FACTOR_INFO, build_app  # noqa: E402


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
        assert FACTOR_INFO["f1"]["status"] == "closed"
        assert "UNDER-counts" in FACTOR_INFO["f3"]["caveat"]
        assert "not that a campaign" in FACTOR_INFO["f5"]["caveat"]

    def test_f5_caveat_does_not_claim_a_campaign(self):
        assert "proven" in FACTOR_INFO["f5"]["caveat"].lower()


class TestHealth:
    def test_health(self, client):
        assert client.get("/api/health").json() == {"ok": True}


@pytest.mark.slow
class TestProduct:
    """
    These need the database. They are the regression tests for the decision
    that the API reuses demo.py's scoring path rather than reimplementing it.
    """

    PID = "IN-BOAT-RKZ255PRO"

    def test_contributions_sum_to_the_score(self, client):
        """
        FR28. If this drifts, the breakdown shown to an examiner does not add
        up to the headline number, which is the most visible possible defect.
        """
        r = client.get(f"/api/product/{self.PID}")
        if r.status_code == 404:
            pytest.skip("product not in database")
        p = r.json()
        total = sum(f["contribution"] for f in p["factors"] if f["available"])
        assert total == pytest.approx(p["trust_score"], abs=0.01)

    def test_matches_the_cli_demo_exactly(self, client):
        """
        THE REASON THE API HAS NO SCORING LOGIC. A second implementation is what
        produced the 50.7-vs-49.3 divergence between demo.py and the analysis on
        8 August, caused by the database lacking like_count.
        """
        from src.db.models import SessionLocal
        from src.intelligence import credibility, fake_detect, sponsorship
        from src.trust.score import compute_trust_score
        import demo as D

        r = client.get(f"/api/product/{self.PID}")
        if r.status_code == 404:
            pytest.skip("product not in database")
        session = SessionLocal()
        try:
            # live_reddit=False: this test must stay hermetic -- no network,
            # no dependency on a real OpenCLI session.
            units = D._to_opinion_units(session, self.PID, live_reddit=False)
        finally:
            session.close()
        from src.intelligence import sentiment as sentiment_mod

        sentiment_mod.apply_sentiment(units)
        credibility.apply_credibility(units)
        fake_detect.apply_fabrication(units)
        sponsorship.apply_sponsorship(units)
        expected = compute_trust_score(units)["trust_score"]
        assert r.json()["trust_score"] == pytest.approx(expected, abs=1e-6)

    def test_a_refusal_is_200_not_an_error(self, client):
        """
        A refusal is the system working, not failing. Returning 4xx would let a
        frontend render the project's most defensible behaviour as a crash.

        Finds a currently-refused product at run time rather than hardcoding
        one -- a hardcoded id is exactly the kind of thing live Reddit
        collection (src/collect/reddit_live.py) invalidates by design: a
        product refused today can clear N_MIN the next time anyone views it.
        This test broke that way once already (IN-PTRON-BASSBUDSDUO, 17 -> 26
        units after a Reddit backfill) and should not be able to again.
        """
        from src.db.models import SessionLocal
        import demo as D

        session = SessionLocal()
        try:
            counts = D._product_counts(session)
        finally:
            session.close()
        refused_pid = next((pid for pid, n in counts if n < 20), None)
        if refused_pid is None:
            pytest.skip("no refused product in the current corpus")

        r = client.get(f"/api/product/{refused_pid}")
        if r.status_code == 404:
            pytest.skip("product not in database")
        assert r.status_code == 200
        body = r.json()
        assert body["refused"] is True
        assert body["refusal_reason"]
        assert body["trust_score"] is None

    def test_unknown_product_is_404(self, client):
        assert client.get("/api/product/NOT-A-PRODUCT").status_code == 404

    def test_units_drill_through_respects_the_factor(self, client):
        """
        FR36. f3 reads only units carrying a video declaration; returning the
        whole set for every factor would make the drill-through a lie of
        omission.
        """
        r = client.get(f"/api/product/{self.PID}/units",
                       params={"factor": "f3", "limit": 5})
        if r.status_code == 404:
            pytest.skip("product not in database")
        body = r.json()
        assert body["n_returned"] <= 5
        assert all(u["video_sponsored"] is not None for u in body["units"])


@pytest.mark.slow
class TestSearch:
    def test_resolves_a_known_name(self, client):
        r = client.get("/api/search", params={"q": "boat rockerz 255 pro"})
        if r.status_code == 503:
            pytest.skip("catalogue unavailable")
        assert r.json()["resolved"] is True

    def test_ambiguity_returns_candidates_not_a_guess(self, client):
        """
        demo.py's rule, carried into the API: a confident assessment of the
        WRONG product is worse than none.
        """
        r = client.get("/api/search", params={"q": "zzzz not a real product"})
        if r.status_code == 503:
            pytest.skip("catalogue unavailable")
        body = r.json()
        assert body["resolved"] is False
        assert body["product_id"] is None
