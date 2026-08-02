"""
Tests for the Apify Reddit corpus: collection normalisation and the
product-intelligence extraction built on top of it.

Offline. Nothing here touches the network or spends money -- the fixtures are
trimmed copies of records the actor really returned on 2026-07-30, so the shapes
being asserted are the shapes that actually arrive rather than the ones the
input schema promises.

The regressions worth naming, because each is a bug this suite caught in the
pilot rather than a hypothetical:

  * `test_term_for_refuses_to_guess` -- `term_for` used to resolve ties by list
    order, so any record matching nothing was filed under whichever term came
    first. In the pilot that put Roborock comments under "Apple AirPods Max".

  * `test_comparisons_reject_sentence_fragments` -- the comparison regex
    returned "praising a working device" and "I expected" as competing products.

  * `test_rss_tail_is_stripped` -- every scraped post body ends with
    "submitted by /u/x to r/y [link] [comments]"; left in, a username and a
    subreddit name go into every embedding built on this corpus.

  * `test_score_not_observed_is_recorded` -- the scraper returns score 0 when
    Reddit withholds votes. A real zero and a withheld one must stay
    distinguishable or every vote statistic is quietly an artefact.
"""

from __future__ import annotations

import json

import pytest

from src.collect.reddit_apify import (
    clean_selftext,
    is_noise,
    normalise,
    term_for,
)
from src.collect.reddit_terms import PRODUCT_TERMS, TERM_LOOKUP
from src.intelligence.reddit_product_intel import (
    SentimentEngine,
    build,
    extract_alternatives,
    extract_comparisons,
    looks_like_product,
    sentences,
)

ALL_TERMS = [t for t, _, _ in PRODUCT_TERMS]

# A real post record, trimmed. Note score 0 plus the best-effort warning --
# that pairing is the normal case, not an edge case.
POST = {
    "type": "post",
    "id": "1ux7bol",
    "title": "Nothing Phone (3) - 4 Days In",
    "author": "Professional_Fan8006",
    "subreddit": "NothingTech",
    "score": 0,
    "numComments": 4,
    "createdAt": "2026-07-15T14:23:05.000Z",
    "permalink": "https://www.reddit.com/r/NothingTech/comments/1ux7bol/x/",
    "selfText": (
        "The camera is much better than I expected. Battery easily lasts me a "
        "full day with my usage. submitted by /u/Professional_Fan8006 to "
        "r/NothingTech [link] [comments]"
    ),
    "warnings": ["Score/upvoteRatio are best-effort and may be 0 when Reddit "
                 "does not expose vote data publicly."],
}

COMMENT = {
    "type": "comment",
    "id": "oxore8a",
    "author": "fakuryu",
    "subreddit": "NothingTech",
    "score": 0,
    "createdAt": "2026-07-15T14:29:27.000Z",
    "permalink": "https://www.reddit.com/r/NothingTech/comments/1ux7bol/x/oxore8a/",
    "postId": "1ux7bol",
    "postTitle": "Nothing Phone (3) - 4 Days In",
    "body": "The battery on this thing easily lasts a full day of heavy use.",
    "warnings": ["Score/upvoteRatio are best-effort and may be 0."],
}


# ---------------------------------------------------------------------------
# Text hygiene
# ---------------------------------------------------------------------------

def test_rss_tail_is_stripped():
    cleaned = clean_selftext(POST["selfText"])
    assert "submitted by" not in cleaned
    assert "[link]" not in cleaned
    assert "/u/" not in cleaned
    assert "r/NothingTech" not in cleaned
    assert cleaned.startswith("The camera is much better")


def test_clean_selftext_leaves_normal_text_alone():
    body = "Battery lasts all day. Camera is great."
    assert clean_selftext(body) == body


def test_rss_tail_stripped_when_subreddit_is_absent():
    """
    Posts scraped directly by URL (reddit_apify_urls.py) end with
    "submitted by /u/name [link] [comments]" -- no "to r/sub". The original
    pattern required the subreddit, so the tail survived and left a username
    glued to the end of every hand-picked post body. Caught on real data.
    """
    body = (
        "So how does sony phones holds up today? "
        "submitted by /u/Electrical_Buy6380 [link] [comments]"
    )
    cleaned = clean_selftext(body)
    assert cleaned == "So how does sony phones holds up today?"
    assert "/u/" not in cleaned


def test_rss_tail_stripped_with_and_without_subreddit_agree():
    """Both variants reduce to the same text -- the subreddit half is optional."""
    stem = "Worth it in 2026?"
    with_sub = clean_selftext(f"{stem} submitted by /u/x to r/gadgets [link] [comments]")
    without_sub = clean_selftext(f"{stem} submitted by /u/x [link] [comments]")
    assert with_sub == without_sub == stem


@pytest.mark.parametrize("text", ["", "   ", "nice", "good bot", "I am a bot, beep boop"])
def test_is_noise_rejects(text):
    assert is_noise(text)


def test_is_noise_keeps_a_real_opinion():
    assert not is_noise("The battery on this thing easily lasts a full day of heavy use.")


def test_is_noise_takes_no_score_argument():
    """
    Scores from this scraper are ~always 0. A score-based filter here would look
    like it was working while doing nothing, so the signature must not offer one.
    """
    with pytest.raises(TypeError):
        is_noise("some text here that is long enough", 5)  # type: ignore[call-arg]


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------

def test_post_normalises():
    rec = normalise(POST, "Nothing Phone")
    assert rec is not None
    assert rec["kind"] == "post"
    assert rec["search_term"] == "Nothing Phone"
    assert rec["brand"] == "Nothing"
    assert rec["category"] == "smartphone"
    assert rec["is_opinion_unit"] is True
    assert rec["collection_method"] == "third_party_scraper"
    assert "submitted by" not in rec["text"]


def test_score_not_observed_is_recorded():
    """A withheld zero must not be indistinguishable from a real zero."""
    assert normalise(POST, "Nothing Phone")["score_observed"] is False
    assert normalise(COMMENT, "Nothing Phone")["score_observed"] is False

    real = dict(POST, score=42, warnings=[])
    assert normalise(real, "Nothing Phone")["score_observed"] is True


def test_titleless_post_is_not_an_opinion_unit():
    """
    'Anyone tried the XM5?' is a question. Many scraped posts also come back
    with an empty selfText entirely. Either way the post is a container for its
    comments, not an opinion, and must not enter the sentiment distribution.
    """
    empty = dict(POST, selfText="")
    rec = normalise(empty, "Nothing Phone")
    assert rec is not None                 # still kept, for its comments
    assert rec["is_opinion_unit"] is False


def test_deleted_comment_authors_are_dropped():
    for author in ("[deleted]", "[removed]", "AutoModerator"):
        assert normalise(dict(COMMENT, author=author), "Nothing Phone") is None


def test_unknown_type_is_dropped():
    assert normalise({"type": "profile", "id": "x"}, "Nothing Phone") is None


# ---------------------------------------------------------------------------
# Term attribution
# ---------------------------------------------------------------------------

def test_term_for_single_term_is_exact():
    assert term_for(COMMENT, ["Nothing Phone"]) == "Nothing Phone"


def test_term_for_refuses_to_guess():
    """
    REGRESSION. Tie-breaking by list order filed every unmatched record under
    the first term, which put Roborock comments under 'Apple AirPods Max'.
    No evidence must mean None, not the head of the list.
    """
    unrelated = {"type": "comment", "body": "thanks for the maths class friend",
                 "subreddit": "AskReddit"}
    assert term_for(unrelated, ALL_TERMS) is None


def test_term_for_prefers_the_more_specific_term():
    rec = {"type": "comment", "body": "my Roborock S8 still runs fine",
           "subreddit": "Roborock"}
    assert term_for(rec, ["Roborock S8", "Xiaomi Robot Vacuum"]) == "Roborock S8"


# ---------------------------------------------------------------------------
# Term list integrity
# ---------------------------------------------------------------------------

def test_terms_are_unique():
    """Terms are the dedup key downstream; a duplicate doubles a mention count."""
    terms = [t.lower() for t, _, _ in PRODUCT_TERMS]
    assert len(terms) == len(set(terms))


def test_every_term_has_brand_and_category():
    for term, brand, category in PRODUCT_TERMS:
        assert brand, f"{term} has no brand"
        assert category, f"{term} has no category"
        assert TERM_LOOKUP[term] == (brand, category)


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

def test_sentences_drops_fragments():
    out = sentences("Battery lasts all day. Ok. The camera is genuinely good here.")
    assert "Ok." not in out
    assert len(out) == 2


def test_comparisons_reject_sentence_fragments():
    """
    REGRESSION. These exact strings were emitted as 'competing products' by the
    pilot run before `looks_like_product` gated the output.
    """
    text = ("Always easier to complain rather than praising a working device. "
            "The camera is much better than I expected.")
    assert extract_comparisons(text, "Nothing Phone") == []


def test_comparisons_find_a_real_product():
    text = "I switched from an iPhone 15 and honestly it feels lighter."
    assert "iPhone 15" in extract_comparisons(text, "Nothing Phone")


def test_comparison_strips_leading_article_so_counts_merge():
    a = extract_comparisons("coming from an iPhone 15 it feels light", "Nothing Phone")
    b = extract_comparisons("coming from iPhone 15 it feels light", "Nothing Phone")
    assert a == b == ["iPhone 15"]


def test_comparison_ignores_the_product_compared_to_itself():
    text = "This iPhone is better than the iPhone I had before."
    assert extract_comparisons(text, "Apple iPhone") == []


@pytest.mark.parametrize("cand,expected", [
    ("iPhone 15", True),
    ("Roborock S8", True),
    ("RTX 4090", True),
    ("a working device", False),
    ("I expected", False),
    ("everything else", False),
])
def test_looks_like_product(cand, expected):
    assert looks_like_product(cand) is expected


def test_alternatives_need_product_evidence():
    assert extract_alternatives("just get a fix instead") == []
    assert "Pixel" in " ".join(
        extract_alternatives("honestly just get the Pixel instead")
    )


# ---------------------------------------------------------------------------
# End to end
# ---------------------------------------------------------------------------

def test_build_produces_the_output_contract():
    records = [normalise(POST, "Nothing Phone"), normalise(COMMENT, "Nothing Phone")]
    report = build([r for r in records if r], SentimentEngine(use_model=False))

    meta = report["metadata"]
    for key in ("subreddits", "posts_scraped", "comments_scraped", "generated_at"):
        assert key in meta
    assert meta["official_reddit_api_used"] is False
    assert meta["collection_method"] == "third_party_scraper"
    assert meta["caveats"], "output must carry its own limitations"

    assert len(report["products"]) == 1
    prod = report["products"][0]
    for key in ("product_name", "brand", "category", "mentions",
                "overall_sentiment", "pros", "cons", "features", "issues",
                "feature_requests", "comparison_products",
                "recommended_alternatives", "reddit_sources"):
        assert key in prod, f"missing contract key {key}"

    assert prod["product_name"] == "Nothing Phone"
    assert prod["brand"] == "Nothing"
    assert prod["mentions"] == 2
    s = prod["overall_sentiment"]
    assert s["positive"] + s["neutral"] + s["negative"] == prod["mentions"]


def test_battery_comment_lands_in_the_battery_aspect():
    records = [normalise(COMMENT, "Nothing Phone")]
    report = build([r for r in records if r], SentimentEngine(use_model=False))
    assert "battery" in report["products"][0]["features"]


def test_usernames_never_reach_the_output():
    """Same rule as the rest of the project: hash at the boundary, never store raw."""
    records = [normalise(POST, "Nothing Phone"), normalise(COMMENT, "Nothing Phone")]
    report = build([r for r in records if r], SentimentEngine(use_model=False))
    blob = json.dumps(report)
    assert "fakuryu" not in blob
    assert "Professional_Fan8006" not in blob


def test_sources_say_how_comments_were_ranked():
    """
    Without observed scores, top_comments is ordered by a length proxy. A reader
    must be able to tell that from the output rather than assuming it is score.
    """
    records = [normalise(POST, "Nothing Phone"), normalise(COMMENT, "Nothing Phone")]
    report = build([r for r in records if r], SentimentEngine(use_model=False))
    src = report["products"][0]["reddit_sources"][0]
    assert src["top_comments_ranked_by"] == "text_length_proxy"
    assert src["upvotes_observed"] is False


def test_output_is_json_serialisable():
    records = [normalise(POST, "Nothing Phone"), normalise(COMMENT, "Nothing Phone")]
    report = build([r for r in records if r], SentimentEngine(use_model=False))
    json.loads(json.dumps(report))   # raises if anything non-serialisable crept in


# ---------------------------------------------------------------------------
# Arctic Shift collector
# ---------------------------------------------------------------------------
# These do not hit the network. They pin the parsing and, above all, the schema
# parity that lets one analyser consume both collectors.

import time  # noqa: E402

from src.collect.reddit_arctic import (  # noqa: E402
    flatten_tree,
    normalise_comment as arctic_comment,
    normalise_post as arctic_post,
)

_OLD = time.time() - 10 * 86400      # safely past the 36h backfill window
_RECENT = time.time() - 3600         # inside it: score is a placeholder

ARCTIC_POST = {
    "id": "abc123",
    "title": "Roborock S8 after a year",
    "selftext": "The mopping is genuinely good and it has never got stuck once.",
    "subreddit": "Roborock",
    "score": 247,
    "num_comments": 30,
    "created_utc": _OLD,
    "author": "someone",
    "permalink": "/r/Roborock/comments/abc123/x/",
}


class FakeResponse:
    """Minimal stand-in for requests.Response -- just what `_get` reads."""

    def __init__(self, status_code=200, payload=None, text=""):
        self.status_code = status_code
        self._payload = payload
        self.text = text or json.dumps(payload) if payload is not None else text
        self.headers = {}

    def json(self):
        if self._payload is None:
            raise ValueError("no payload")
        return self._payload


class FakeSession:
    """Queue of canned responses, one per call to .get(), in order."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def get(self, url, params=None, timeout=None):
        self.calls.append(dict(params or {}))
        if not self._responses:
            raise AssertionError("FakeSession ran out of canned responses")
        return self._responses.pop(0)


@pytest.fixture(autouse=True)
def _fast_sleep(monkeypatch):
    """No real waiting in these tests -- `_get`'s backoffs would make the suite slow."""
    import src.collect.reddit_arctic as arctic
    monkeypatch.setattr(arctic.time, "sleep", lambda *_: None)


@pytest.fixture(autouse=True)
def _reset_failure_counter():
    """
    `_failures['consecutive']` is module-level. Without a reset, a test that
    intentionally ends in a failure (the give-up tests below) leaves count > 0
    for whatever test runs next -- harmless today only because the current
    test order happens to keep the running total under MAX_CONSECUTIVE_FAILURES.
    That is order-dependent and would fail mysteriously (an ArcticError raised
    mid-test, not a clean assertion failure) the moment tests are reordered or
    a new failing case is added. Reset the counter directly rather than going
    through `reset_failures()`, which also touches `_UNSUPPORTED_PARAMS` --
    that is `_reset_learned_params`'s job, not this fixture's.
    """
    import src.collect.reddit_arctic as arctic
    arctic._failures["consecutive"] = 0
    yield
    arctic._failures["consecutive"] = 0


@pytest.fixture(autouse=True)
def _reset_learned_params():
    """`_UNSUPPORTED_PARAMS` is module-level and must not leak between tests."""
    import src.collect.reddit_arctic as arctic
    before = set(arctic._UNSUPPORTED_PARAMS)
    yield
    arctic._UNSUPPORTED_PARAMS.clear()
    arctic._UNSUPPORTED_PARAMS.update(before)


def test_fields_is_seeded_as_permanently_unsupported():
    """
    `fields` worked in manual testing, then failed on every request in a real
    collection run minutes later -- the API's own docs warn search parameters
    "might change and are not guaranteed". Rather than rediscover this every
    run, it is pre-emptively excluded.
    """
    import src.collect.reddit_arctic as arctic
    assert "fields" in arctic._UNSUPPORTED_PARAMS


def test_get_drops_a_newly_unsupported_parameter_and_retries():
    """
    REGRESSION. A real run hit repeated
        HTTP 400 {"error": "Unknown query parameter: 'fields'"}
    which the previous `_get` treated as a hard failure every time, tripping
    the circuit breaker after 8 in a row instead of adapting once.
    """
    import src.collect.reddit_arctic as arctic

    session = FakeSession([
        FakeResponse(400, text='{"data":null,"error":"Unknown query parameter: \'sort\'"}'),
        FakeResponse(200, {"data": [{"id": "abc"}]}),
    ])
    result = arctic._get("/posts/search", {"subreddit": "x", "sort": "desc"}, session)

    assert result == [{"id": "abc"}]
    assert "sort" in arctic._UNSUPPORTED_PARAMS
    # The retry must not have re-sent the rejected parameter.
    assert "sort" not in session.calls[-1]


def test_get_retries_the_same_request_on_422_and_recovers():
    """
    REGRESSION. A real run showed 422 hitting three DIFFERENT subreddit
    searches in a row -- the throttle is not tied to one query, so moving to a
    different request does not help. `_get` must retry the SAME params rather
    than giving up and leaving the caller to try something else that will just
    get throttled too.
    """
    import src.collect.reddit_arctic as arctic

    session = FakeSession([
        FakeResponse(422, text='{"error":"Timeout. Maybe slow down a bit"}'),
        FakeResponse(200, {"data": [{"id": "recovered"}]}),
    ])
    result = arctic._get("/posts/search", {"subreddit": "x", "query": "y"}, session)

    assert result == [{"id": "recovered"}]
    # Both calls used the identical params -- nothing was dropped or altered
    # just because the first attempt was rate-limited.
    assert session.calls[0] == session.calls[1]


def test_get_backoff_escalates_and_does_not_repeat_flat_30s():
    """
    REGRESSION. The previous version slept a flat 30s on every 422/429, which
    means a throttle lasting longer than 30s gets re-triggered on almost every
    retry -- observed in a real run: three 422s roughly 30s apart, still
    throttled each time. Backoff must escalate (30, 60, 120...), not repeat.
    """
    import src.collect.reddit_arctic as arctic

    sleeps = []
    orig_sleep = arctic.time.sleep
    arctic.time.sleep = lambda s: sleeps.append(s)
    try:
        session = FakeSession([
            FakeResponse(422, text='{"error":"slow down"}'),
            FakeResponse(422, text='{"error":"slow down"}'),
            FakeResponse(200, {"data": [{"id": "ok"}]}),
        ])
        result = arctic._get("/posts/search", {"subreddit": "x"}, session)
    finally:
        arctic.time.sleep = orig_sleep

    assert result == [{"id": "ok"}]
    backoff_sleeps = [s for s in sleeps if s >= 10]
    assert backoff_sleeps == [30, 60], (
        f"expected escalating backoffs [30, 60], got {backoff_sleeps}"
    )


def test_get_gives_up_after_exhausting_rate_limit_backoffs():
    """
    A throttle that never clears must eventually surface as a failure rather
    than retry forever -- but only after genuinely waiting through the full
    escalation, not after a handful of quick attempts.
    """
    import src.collect.reddit_arctic as arctic

    sleeps = []
    orig_sleep = arctic.time.sleep
    arctic.time.sleep = lambda s: sleeps.append(s)
    try:
        # One more 422 than there are backoff steps -- exhausts every wait.
        responses = [FakeResponse(422, text='{"error":"slow down"}')
                     for _ in range(len(arctic.RATE_LIMIT_BACKOFFS) + 1)]
        session = FakeSession(responses)
        before = arctic._failures["consecutive"]
        result = arctic._get("/posts/search", {"subreddit": "x"}, session)
    finally:
        arctic.time.sleep = orig_sleep

    assert result is None
    backoff_sleeps = [s for s in sleeps if s >= 10]
    assert backoff_sleeps == list(arctic.RATE_LIMIT_BACKOFFS)
    # Exhausting the escalation counts as exactly ONE hard failure, not one
    # per attempt -- patient waiting should not burn through the 8-failure
    # circuit breaker meant for genuinely different, unrecoverable errors.
    assert arctic._failures["consecutive"] == before + 1


def test_get_gives_up_after_bounded_retries_not_forever():
    """
    A server that always claims a fresh unknown parameter must not hang the
    run. The loop's total bound covers both retry kinds (unknown-param and
    rate-limit), so this checks against that combined bound rather than a
    number that would silently go stale if either changed.
    """
    import src.collect.reddit_arctic as arctic

    loop_bound = 4 + len(arctic.RATE_LIMIT_BACKOFFS)
    responses = [FakeResponse(400, text=f'{{"error":"Unknown query parameter: \'p{i}\'"}}')
                 for i in range(loop_bound + 5)]
    session = FakeSession(responses)
    result = arctic._get("/posts/search", {f"p{i}": 1 for i in range(loop_bound + 5)}, session)
    assert result is None
    assert len(session.calls) <= loop_bound


def test_search_posts_does_not_send_fields():
    """
    The actual collection call sites must not send `fields` at all -- leaving it
    in and relying on `_get` to silently strip it is how a stale assumption
    (that fields is supported) survives in the code after the evidence says
    otherwise.
    """
    import src.collect.reddit_arctic as arctic

    session = FakeSession([FakeResponse(200, {"data": []})])
    arctic.search_posts("Roborock S8", session, limit=10, max_subs=1)
    assert "fields" not in session.calls[0]


def test_every_term_routes_to_at_least_one_subreddit():
    """
    Arctic Shift rejects unscoped keyword search:
        "'query' query parameter requires one of: author, subreddit"
    A term with no subreddits is therefore uncollectable, silently.
    """
    from src.collect.reddit_terms import subreddits_for

    unroutable = [t for t, _, _ in PRODUCT_TERMS if not subreddits_for(t)]
    assert not unroutable, f"no subreddits mapped for: {unroutable}"


def test_routing_puts_the_product_community_first():
    """
    REGRESSION. Brand-first ordering sent "Sony WH-1000XM5" to r/SonyAlpha and
    r/Xperia -- cameras and phones -- which filled the six-subreddit budget
    before any headphone community was reached.
    """
    from src.collect.reddit_terms import subreddits_for

    sony = subreddits_for("Sony WH-1000XM5")
    assert sony[0] == "SonyHeadphones"
    assert "headphones" in sony
    assert sony.index("headphones") < sony.index("SonyAlpha")

    iphone = subreddits_for("Apple iPhone")
    assert iphone[0] == "iphone"
    assert "Android" in iphone
    assert iphone.index("Android") < iphone.index("ipad")

    ps5 = subreddits_for("PlayStation 5")
    assert ps5[0] == "PS5"
    assert "SonyHeadphones" not in ps5[:4]


def test_routing_respects_the_budget():
    from src.collect.reddit_terms import subreddits_for

    for term, _, _ in PRODUCT_TERMS:
        subs = subreddits_for(term, max_subs=6)
        assert len(subs) <= 6
        assert len(subs) == len({s.lower() for s in subs}), f"dupes for {term}"


def test_arctic_requests_only_documented_fields():
    """
    REGRESSION. `permalink` looks like a post field -- it appears in unfiltered
    responses -- but it is not in the API's selectable-fields list, and asking
    for it returns HTTP 400. Cost a round trip on 2026-07-30.

    Allow-list transcribed from the API reference "Selectable fields" section.
    """
    from src.collect.reddit_arctic import COMMENT_FIELDS, POST_FIELDS

    common = {"author", "author_fullname", "author_flair_text", "created_utc",
              "distinguished", "id", "retrieved_on", "subreddit",
              "subreddit_id", "score"}
    posts_only = {"crosspost_parent", "link_flair_text", "num_comments",
                  "over_18", "post_hint", "selftext", "spoiler", "title", "url"}
    comments_only = {"body", "link_id", "parent_id"}

    assert set(POST_FIELDS.split(",")) <= common | posts_only
    assert set(COMMENT_FIELDS.split(",")) <= common | comments_only
    assert "permalink" not in POST_FIELDS


def test_arctic_post_normalises_with_a_real_score():
    rec = arctic_post(ARCTIC_POST, "Roborock S8")
    assert rec["kind"] == "post"
    assert rec["brand"] == "Roborock"
    assert rec["score"] == 247
    assert rec["score_observed"] is True
    assert rec["collection_method"] == "arctic_shift_archive"
    assert rec["url"] == "https://www.reddit.com/r/Roborock/comments/abc123/x/"


def test_arctic_recent_score_is_a_placeholder_not_data():
    """
    Arctic Shift backfills scores ~36h after archiving. Before that, `score` is
    1 and indistinguishable from a genuine score of 1. Age is the only
    discriminator, and getting this wrong would quietly turn placeholders into
    statistics.
    """
    fresh = dict(ARCTIC_POST, created_utc=_RECENT, score=1)
    assert arctic_post(fresh, "Roborock S8")["score_observed"] is False


def test_arctic_and_apify_records_share_one_schema():
    """
    The two collectors feed the same analyser and the same cache file. If their
    keys drift, the analyser silently loses fields for one source -- so parity
    is asserted rather than assumed.
    """
    a_post = arctic_post(ARCTIC_POST, "Roborock S8")
    p_post = normalise(POST, "Nothing Phone")
    assert set(a_post) == set(p_post)

    tree = [{"kind": "t1", "id": "c1", "author": "u1", "score": 42,
             "created_utc": _OLD,
             "body": "Mine has run flawlessly for two years now, no complaints."}]
    a_comment = arctic_comment(flatten_tree(tree)[0], "Roborock S8", ARCTIC_POST)
    p_comment = normalise(COMMENT, "Nothing Phone")
    assert set(a_comment) == set(p_comment)


def test_flatten_tree_skips_collapsed_stubs():
    """
    'more' nodes carry child IDs, not text. Following them would multiply
    requests against a free volunteer service for the least-voted tail.
    """
    tree = [
        {"kind": "t1", "id": "c1", "body": "top level comment with enough words here",
         "author": "u1", "score": 5, "created_utc": _OLD,
         "replies": [{"kind": "t1", "id": "c2", "author": "u2", "score": 1,
                      "created_utc": _OLD,
                      "body": "a nested reply that also has enough words"}]},
        {"kind": "more", "children": ["x", "y", "z"]},
    ]
    flat = flatten_tree(tree)
    assert len(flat) == 2
    assert {n["id"] for n in flat} == {"c1", "c2"}


def test_arctic_comment_url_points_at_the_comment():
    tree = [{"kind": "t1", "id": "c9", "author": "u1", "score": 3,
             "created_utc": _OLD,
             "body": "this comment is long enough to survive the noise filter"}]
    rec = arctic_comment(flatten_tree(tree)[0], "Roborock S8", ARCTIC_POST)
    assert rec["url"].endswith("/c9/")
    assert rec["url"].startswith("https://www.reddit.com/r/Roborock/")


def test_arctic_records_flow_through_the_analyser():
    tree = [{"kind": "t1", "id": "c1", "author": "u1", "score": 88,
             "created_utc": _OLD,
             "body": "The battery lasts far longer than I expected it to."}]
    records = [
        arctic_post(ARCTIC_POST, "Roborock S8"),
        arctic_comment(flatten_tree(tree)[0], "Roborock S8", ARCTIC_POST),
    ]
    report = build(records, SentimentEngine(use_model=False))
    prod = report["products"][0]
    assert prod["product_name"] == "Roborock S8"
    assert "battery" in prod["features"]
    # Scores are real here, so ranking must use them rather than the proxy.
    assert prod["reddit_sources"][0]["top_comments_ranked_by"] == "score"
    assert prod["reddit_sources"][0]["upvotes"] == 247
