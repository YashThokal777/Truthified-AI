"""verdict.evidence_basis: what the Product Score actually rests on."""

from src.intelligence.verdict import evidence_basis

KEPT = [
    {"id": "e1", "kind": "expert", "source": "What Hi-Fi?"},
    {"id": "e2", "kind": "expert", "source": "PCMag"},
    {"id": "y3", "kind": "youtube", "source": "vid1"},
    {"id": "b4", "kind": "buyers", "source": "trusted buyers"},
]


def test_two_cited_outlets_make_it_expert_led():
    out = {"categories": [{"claim_ids": ["e1", "b4"]}], "found": [{"claim_ids": ["e2"]}], "watch_out": []}
    b = evidence_basis(KEPT, out)
    assert b["lead"] == "experts" and b["expert_outlets"] == ["PCMag", "What Hi-Fi?"]
    assert b["text"].startswith("Scored mainly from 2 expert reviews")


def test_only_cited_claims_count():
    """An expert claim the agent was shown but never cited doesn't make
    the score expert-led."""
    out = {"categories": [{"claim_ids": ["b4", "y3"]}], "found": [], "watch_out": []}
    b = evidence_basis(KEPT, out)
    assert b["lead"] == "buyers"
    assert "No expert review" in b["text"]


class TestBuyerLed:
    """No expert review: a well-covered buyer pool may stand alone."""

    def _claims(self, n_mentions, with_expert=False):
        cs = [{"id": "b1", "kind": "buyers", "source": "trusted buyers", "category": "Sound", "stance": "pos",
               "n_mentions": n_mentions},
              {"id": "b2", "kind": "buyers", "source": "trusted buyers", "category": "Sound", "stance": "neg"}]
        if with_expert:
            cs.append({"id": "e3", "kind": "expert", "source": "What Hi-Fi?", "category": "Battery", "stance": "pos"})
        return cs

    def test_well_covered_pool_is_kept_without_experts(self):
        from src.intelligence.verdict import BUYER_LED_MIN_MENTIONS, fact_check

        kept, stats = fact_check(self._claims(BUYER_LED_MIN_MENTIONS))
        assert {c["id"] for c in kept} == {"b1", "b2"}
        assert stats["buyer_led_categories"] == ["Sound"]

    def test_thin_pool_or_any_expert_keeps_the_two_source_rule(self):
        from src.intelligence.verdict import BUYER_LED_MIN_MENTIONS, fact_check

        assert fact_check(self._claims(BUYER_LED_MIN_MENTIONS - 1))[0] == []
        kept, _ = fact_check(self._claims(50, with_expert=True))
        assert not [c for c in kept if c["kind"] == "buyers"]
