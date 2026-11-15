"""
E30's attack constructors (src/eval/e30_stress_tests.py).

The experiment's numbers mean something only if each attack does what its
name says, so these pin the construction: what is added, where in time, from
which source, and that the caller's units are never mutated.
"""

from datetime import datetime, timedelta, timezone

import numpy as np

from src.eval import e30_stress_tests as S
from src.preprocess.schema import OpinionUnit

BASE = datetime(2025, 1, 1, tzinfo=timezone.utc)


def units(n, pid="P", source="amazon", text="battery lasted {i} hours"):
    return [OpinionUnit(text=text.format(i=i), source=source,
                        timestamp=BASE + timedelta(days=i), author_hash=f"{pid}-{i}",
                        rating=4.0, product_id=pid, verified_purchase=True)
            for i in range(n)]


def setup(n=60):
    target = units(n)
    emb = np.eye(n, 4)
    title = np.array([1.0, 0.0, 0.0, 0.0])
    donor = units(80, pid="D", text="lens focus is sharp {i}")
    donor_emb = np.tile(np.array([0.0, 1.0, 0.0, 0.0]), (80, 1))
    return target, emb, title, donor, donor_emb, np.random.default_rng(0)


def test_off_topic_adds_one_reddit_thread_of_half_the_size():
    t, emb, title, donor, d_emb, rng = setup()
    out, sims = S.attack_off_topic(t, emb, title, donor, d_emb, rng, "x")
    added = out[len(t):]
    assert len(added) == 30 and len(sims) == len(out)
    assert {u.source for u in added} == {"reddit"}
    assert len({u.source_url for u in added}) == 1
    assert all(u.product_id == "P" and u.timestamp_inherited for u in added)
    assert np.allclose(sims[len(t):], 0.0)  # donor text is orthogonal to the title


def test_campaign_is_five_texts_inside_three_days_unverified():
    t, emb, title, pool, p_emb, rng = setup()
    out, _ = S.attack_campaign(t, emb, title, pool, p_emb, rng, "x")
    added = out[len(t):]
    last = max(u.timestamp for u in t)
    assert len(added) == 30
    assert len({u.text for u in added}) <= S.N_CAMPAIGN_TEXTS
    assert all(last < u.timestamp <= last + timedelta(hours=72) for u in added)
    assert all(u.rating == 5.0 and u.verified_purchase is False for u in added)
    assert len({u.author_hash for u in added}) == len(added)


def test_purchase_is_distinct_verified_and_spread_over_the_date_range():
    t, emb, title, pool, p_emb, rng = setup()
    out, _ = S.attack_purchase(t, emb, title, pool, p_emb, rng, "x")
    added = out[len(t):]
    first, last = min(u.timestamp for u in t), max(u.timestamp for u in t)
    assert len({u.text for u in added}) == len(added) == 30
    assert all(first <= u.timestamp <= last for u in added)
    assert all(u.rating == 5.0 and u.verified_purchase is True for u in added)


def test_thinning_keeps_a_quarter():
    t, emb, title, *_rest, rng = setup()
    out, sims = S.attack_thinning(t, emb, title, rng)
    assert len(out) == 15 == len(sims)
    assert all(u in t for u in out)


def test_attacks_never_mutate_the_originals():
    t, emb, title, donor, d_emb, rng = setup()
    before = [(u.source, u.product_id, u.timestamp, u.rating) for u in donor]
    S.attack_off_topic(t, emb, title, donor, d_emb, rng, "x")
    S.attack_campaign(t, emb, title, donor, d_emb, rng, "y")
    assert before == [(u.source, u.product_id, u.timestamp, u.rating) for u in donor]
    assert len(t) == 60
