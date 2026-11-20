"""
Trust Score v2 (src/trust/score_v2.py) and topicality
(src/intelligence/topicality.py).

Pins the properties the paper states about v2 -- bounded, exactly
decomposable, identical to v1's f6 when nothing is down-weighted -- and the
one property the E19 freeze depends on: under the default model nothing in
the v1 path changes.
"""

from datetime import datetime, timedelta, timezone

import pytest

from src.intelligence import topicality as T
from src.preprocess.schema import OpinionUnit
from src.trust import factors as F
from src.trust import score_v2 as V2
from src.trust.score import compute_trust_score

BASE = datetime(2026, 1, 1, tzinfo=timezone.utc)


def unit(text, source="reddit", url="https://www.reddit.com/r/a/comments/t1/x/", i=0,
         **kw):
    return OpinionUnit(text=text, source=source, timestamp=BASE + timedelta(days=i),
                       author_hash=f"a{i}-{source}", rating=None, product_id="P",
                       source_url=url, **kw)


def fake_embed(texts):
    """'camera' texts point one way, everything else the other."""
    return [[1.0, 0.0] if "camera" in t.lower() else [0.0, 1.0] for t in texts]


TITLE = "Acme camera"


class TestTopicality:
    def test_off_topic_thread_is_marked(self):
        units = [unit(f"sunscreen is great {i}", i=i) for i in range(6)]
        ledger = T.apply_topicality(units, TITLE, embed=fake_embed)
        assert ledger["n_off_topic_groups"] == 1
        assert all(u.irrelevance_prob == 1.0 for u in units)
        assert all(u.irrelevance_reason == T.REASON for u in units)
        assert F.credible_subset(units) == []

    def test_on_topic_thread_is_kept_and_weighted(self):
        units = [unit(f"this camera focuses fast {i}", i=i) for i in range(6)]
        T.apply_topicality(units, TITLE, embed=fake_embed)
        assert all(u.irrelevance_prob is None for u in units)
        assert all(0.5 < u.relevance_weight <= 1.0 for u in units)

    def test_small_group_is_never_hard_filtered(self):
        units = [unit(f"sunscreen {i}", i=i) for i in range(T.GROUP_MIN - 1)]
        ledger = T.apply_topicality(units, TITLE, embed=fake_embed)
        assert ledger["n_off_topic_groups"] == 0
        assert all(u.irrelevance_prob is None for u in units)
        assert all(u.relevance_weight < 0.5 for u in units)  # soft weight still applies

    def test_marketplace_reviews_keep_full_weight(self):
        units = [unit(f"sunscreen {i}", source="amazon", url=None, i=i) for i in range(8)]
        T.apply_topicality(units, TITLE, embed=fake_embed)
        assert all(u.relevance_weight == 1.0 and u.irrelevance_prob is None for u in units)

    def test_groups_are_per_thread(self):
        on = [unit(f"camera works {i}", url="https://www.reddit.com/r/a/comments/on/x/", i=i)
              for i in range(6)]
        off = [unit(f"sunscreen {i}", url="https://www.reddit.com/r/a/comments/off/x/", i=i)
               for i in range(6)]
        T.apply_topicality(on + off, TITLE, embed=fake_embed)
        assert all(u.irrelevance_prob is None for u in on)
        assert all(u.irrelevance_prob == 1.0 for u in off)

    def test_youtube_groups_by_video_id(self):
        a = unit("x", source="youtube", url="https://www.youtube.com/watch?v=VID1&lc=c1")
        b = unit("y", source="youtube", url="https://www.youtube.com/watch?v=VID1&lc=c2")
        c = unit("z", source="youtube", url="https://www.youtube.com/watch?v=VID2&lc=c3")
        assert T.group_key(a) == T.group_key(b) != T.group_key(c)

    def test_existing_estimate_is_not_overwritten(self):
        units = [unit(f"sunscreen {i}", i=i, irrelevance_prob=0.0) for i in range(6)]
        T.apply_topicality(units, TITLE, embed=fake_embed)
        assert all(u.irrelevance_prob == 0.0 for u in units)

    def test_no_title_is_a_no_op(self):
        units = [unit(f"sunscreen {i}", i=i) for i in range(6)]
        ledger = T.apply_topicality(units, "", embed=fake_embed)
        assert ledger["applied"] is False
        assert all(u.relevance_weight == 1.0 and u.irrelevance_prob is None for u in units)

    def test_calibration_is_label_free_and_disjoint(self):
        import json

        cal = json.loads(T.CALIBRATION_PATH.read_text(encoding="utf-8"))
        assert 0.0 < cal["tau_group"] < 0.5 and cal["b"] > 0
        assert "no human label" in cal["provenance"]["labels"]
        assert cal["provenance"]["products_excluded_as_human_rated"] >= 150


def product(n_amazon=40, n_reddit=0, reddit_weight=None):
    units = [unit(f"the camera battery lasted {i} hours and focus is sharp", source="amazon",
                  url=None, i=i, verified_purchase=True, fabrication_prob=0.05,
                  author_credibility=0.6) for i in range(n_amazon)]
    for i in range(n_reddit):
        u = unit(f"camera autofocus hunts in low light {i}", i=i + 100,
                 fabrication_prob=0.05, author_credibility=0.5)
        if reddit_weight is not None:
            u.relevance_weight = reddit_weight
        units.append(u)
    return units


class TestScoreV2:
    def test_gate_equals_v1_f6_without_relevance_weights(self):
        units = product(40, 20)
        credible = F.credible_subset(units)
        assert V2.f6_usable_evidence(credible) == pytest.approx(
            F.f6_evidence_sufficiency(credible))

    def test_doubtful_units_lower_the_gate(self):
        sure = F.credible_subset(product(10, 30, reddit_weight=1.0))
        doubt = F.credible_subset(product(10, 30, reddit_weight=0.2))
        assert V2.f6_usable_evidence(doubt) < V2.f6_usable_evidence(sure)

    def test_empty_gate_is_zero(self):
        assert V2.f6_usable_evidence([]) == 0.0

    def test_quality_weights_sum_to_one_over_available(self):
        w = V2.quality_weights(["f1", "f2", "f5", "f6"])
        assert set(w) == {"f1", "f2", "f5"}
        assert sum(w.values()) == pytest.approx(1.0)

    def test_gated_score_is_bounded_and_monotone_in_gate(self):
        fv = {"f1": 1.0, "f2": 1.0, "f3": None, "f4": 1.0, "f5": 1.0}
        assert V2.gated_score(fv, 1.0)[0] == pytest.approx(100.0)
        assert V2.gated_score(fv, 0.0)[0] == 0.0
        lo, hi = V2.gated_score(fv, 0.3)[0], V2.gated_score(fv, 0.6)[0]
        assert 0.0 <= lo < hi <= 100.0

    def test_contributions_sum_exactly_to_the_score(self):
        r = V2.compute_trust_score_v2(product(60, 0), n_iterations=0)
        assert not r["refused"] and r["trust_model"] == "v2"
        total = 100.0 * sum(c["contribution"] for c in r["contributions"].values())
        assert total == pytest.approx(r["trust_score"])
        assert 0.0 <= r["trust_score"] <= 100.0
        assert r["trust_score"] == pytest.approx(100.0 * r["gate"] * r["quality"])
        assert "f6" not in r["contributions"]  # the gate has no additive share

    def test_thin_evidence_scores_low_not_middling(self):
        thin = V2.compute_trust_score_v2(product(22, 0), n_iterations=0)
        rich = V2.compute_trust_score_v2(product(300, 0), n_iterations=0)
        assert thin["raw_score"] < rich["raw_score"]
        assert thin["raw_score"] < 50.0

    def test_refusal_is_preserved_and_raw_score_still_reported(self):
        r = V2.compute_trust_score_v2(product(5, 0), n_iterations=0)
        assert r["refused"] and r["trust_score"] is None
        assert r["raw_score"] is not None

    def test_interval_brackets_the_score(self):
        r = V2.compute_trust_score_v2(product(80, 0), n_iterations=60)
        lo, hi = r["confidence_interval"]
        assert lo <= hi and 0.0 <= lo and hi <= 100.0


class TestOptIn:
    def test_default_model_is_v1(self, monkeypatch):
        monkeypatch.delenv("TRUTHIFIED_TRUST_MODEL", raising=False)
        assert V2.trust_model() == "v1"

    def test_v1_path_is_untouched_by_default(self, monkeypatch):
        monkeypatch.delenv("TRUTHIFIED_TRUST_MODEL", raising=False)
        units = product(40, 10)
        assert V2.prepare_units(units, TITLE) is None
        assert not any(hasattr(u, "relevance_weight") for u in units)
        a = V2.score_units(units, n_iterations=0)
        b = compute_trust_score(product(40, 10), n_iterations=0)
        assert "trust_model" not in a
        assert a["trust_score"] == pytest.approx(b["trust_score"])

    def test_env_var_selects_v2(self, monkeypatch):
        monkeypatch.setenv("TRUTHIFIED_TRUST_MODEL", "v2")
        assert V2.trust_model() == "v2"
        r = V2.score_units(product(60, 0), n_iterations=0)
        assert r["trust_model"] == "v2"

    def test_prepare_units_restores_the_credibility_model(self, monkeypatch):
        from src.intelligence import credibility

        monkeypatch.setenv("TRUTHIFIED_TRUST_MODEL", "v2")
        before = credibility.CREDIBILITY_MODEL
        V2.prepare_units(product(30, 6), TITLE)  # embedder is off in the suite
        assert credibility.CREDIBILITY_MODEL == before
