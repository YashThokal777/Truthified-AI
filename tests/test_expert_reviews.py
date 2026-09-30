"""
src/collect/expert_reviews.py and src/api/research.py -- the Research tab.

Everything offline: search, fetch and sentiment are passed in as fakes. The
page fixtures below copy the real markup patterns found on 2026-09-23 (What
Hi-Fi?'s "For"/"Against" lists, PCMag's single "Pros & Cons" heading over
two lists, WIRED's "WIRED"/"TIRED" blocks with no list markup).
"""

from datetime import datetime, timezone

import pytest

from src.collect import expert_reviews as E
from src.preprocess.schema import OpinionUnit

IPHONE = "Apple iPhone 17"
PHONE_PATTERNS = {"display": r"\b(display|screen|120hz|refresh)", "camera": r"\b(camera|telephoto|zoom|photo)",
                  "battery": r"\b(batter|all day)"}
PHONE_LABELS = {"display": "Display", "camera": "Camera", "battery": "Battery"}


def _page(body: str, title: str = "Apple iPhone 17 review", site: str = "What Hi-Fi?") -> str:
    return (f'<html><head><title>{title}</title><meta property="og:site_name" content="{site}">'
            f'</head><body><nav><p>Home Phones Deals</p></nav><h1>{title}</h1>{body}'
            f'<footer><p>Subscribe to our newsletter for the latest deals and more.</p></footer></body></html>')


LONG = ("The iPhone 17 has an excellent 120Hz display that is bright enough to read in direct sunlight. " * 20)


class TestPageShape:
    def test_review_vs_listicle(self):
        assert E.looks_like_review("Apple iPhone 17 review", "https://x.com/iphone-17-review")
        assert E.looks_like_review("I spent a week with the iPhone 17", "https://x.com/reviews/iphone-17")
        assert not E.looks_like_review("Best phones under 80000 (2026)", "https://x.com/best-phones")
        assert not E.looks_like_review("iPhone 17 vs Pixel 10 review", "https://x.com/iphone-17-vs-pixel")
        assert not E.looks_like_review("Apple iPhone 17", "https://x.com/iphone-17")  # no review signal

    def test_domain_and_tier(self):
        assert E.domain_of("https://www.whathifi.com/reviews/x") == "whathifi.com"
        assert E.domain_of("https://m.gsmarena.com/x") == "gsmarena.com"
        assert E.tier_of("whathifi.com") == "HIGH"
        assert E.tier_of("91mobiles.com") == "MED"   # Indian review outlet, overridden from LOW
        assert E.tier_of("flipkart.com") is None     # retailer, never a review source
        assert E.tier_of("amazon.in") is None

    def test_research_group_routing(self):
        assert E.research_group("Sony WH-1000XM5 Wireless Headphones") == "Audio"
        assert E.research_group("boAt Airdopes 141 TWS Earbuds") == "Audio"
        assert E.research_group("Logitech G502 Gaming Mouse") == "Gaming"
        assert E.research_group("Qubo Smart Security Camera") == "Home Utility"
        assert E.research_group("Philips Air Fryer HD9200") == "Kitchen Appliances"
        assert E.research_group("Apple iPhone 17 (256 GB)") == "Smartphones"


class TestArticleParsing:
    def test_for_against_lists_and_verdict(self):
        html = _page("<article><p>" + LONG + "</p><h3>For</h3><ul><li>Balanced yet rich colours</li>"
                     "<li>120Hz display finally</li></ul><h3>Against</h3><ul><li>AI features half-baked</li></ul>"
                     "<h2>Verdict</h2><p>The iPhone 17 is the easiest base-level iPhone to recommend in years, "
                     "with big upgrades to its display and battery.</p></article>")
        a = E.parse_article(html)
        assert a["site_name"] == "What Hi-Fi?"
        assert a["pros"] == ["Balanced yet rich colours", "120Hz display finally"]
        assert a["cons"] == ["AI features half-baked"]
        assert a["verdict"].startswith("The iPhone 17 is the easiest")
        assert not any("newsletter" in p for p in a["paragraphs"])  # footer chrome skipped

    def test_single_pros_and_cons_heading_over_two_lists(self):
        """PCMag: one heading, pros list then cons list -- told apart by list boundaries,
        and found even though it sits outside the <article> element."""
        html = _page("<h2>Pros &amp; Cons</h2><ul><li>Fast performance</li><li>Pro-level display</li></ul>"
                     "<ul><li>No telephoto camera</li></ul><article><p>" + LONG + "</p></article>")
        a = E.parse_article(html)
        assert a["pros"] == ["Fast performance", "Pro-level display"]
        assert a["cons"] == ["No telephoto camera"]

    def test_wired_style_blocks_without_list_markup(self):
        html = _page("<div><div>WIRED</div><div>Great performance. Bright, smooth 120-Hz display. "
                     "Excellent battery life.</div></div><div><div>TIRED</div><div>USB2 data speeds. "
                     "No telephoto camera.</div></div><article><p>" + LONG + "</p></article>")
        a = E.parse_article(html)
        assert a["pros"] == ["Great performance", "Bright, smooth 120-Hz display", "Excellent battery life"]
        assert a["cons"] == ["USB2 data speeds", "No telephoto camera"]

    def test_quotes_come_from_the_main_article_not_sidebars(self):
        html = _page("<article><p>" + LONG + "</p></article>"
                     "<article><p>Related: our Galaxy S25 review says its camera is wonderful.</p></article>")
        a = E.parse_article(html)
        assert all("Related" not in p for p in a["paragraphs"])

    def test_markdown_fallback(self):
        md = "# Apple iPhone 17 review\n\nPros\n- Great screen\n- Long battery life\n\nCons\n- No zoom\n\n" + LONG
        a = E.parse_markdown_article(md)
        assert a["title"] == "Apple iPhone 17 review"
        assert a["pros"] == ["Great screen", "Long battery life"]
        assert a["cons"] == ["No zoom"]


class TestExpertRating:
    """schema.org JSON-LD reviewRating -- the shapes seen on real review
    pages on 2026-09-24 (string or number values, @graph arrays, missing
    worstRating)."""

    def _html(self, *blocks):
        return "".join(f'<script type="application/ld+json">{b}</script>' for b in blocks)

    def test_string_values_and_graph(self):
        html = self._html('{"@context":"https://schema.org","@graph":[{"@type":"NewsArticle"},'
                          '{"@type":"Review","reviewRating":{"@type":"Rating","ratingValue":"8.3",'
                          '"bestRating":"10","worstRating":"0"},"itemReviewed":{"@type":"Product",'
                          '"name":"Apple iPhone 17"}}]}')
        assert E.extract_rating(html) == {"value": 8.3, "best": 10.0, "score": 83, "item": "Apple iPhone 17"}

    def test_scale_floor_is_not_subtracted(self):
        """The Verge: 8 on a 1-10 scale reads as 80, the way a reader takes it."""
        html = self._html('{"@type":"Review","reviewRating":{"ratingValue":8,"bestRating":10,"worstRating":1}}')
        assert E.extract_rating(html)["score"] == 80

    def test_missing_scale_is_inferred(self):
        assert E.extract_rating(self._html('{"@type":"Review","reviewRating":{"ratingValue":4.5}}'))["best"] == 5
        assert E.extract_rating(self._html('{"@type":"Review","reviewRating":{"ratingValue":7}}'))["best"] == 10

    def test_readers_average_is_never_taken(self):
        html = self._html('{"@type":"Product","aggregateRating":{"ratingValue":4.9,"bestRating":5,'
                          '"reviewRating":{"ratingValue":5,"bestRating":5}}}')
        assert E.extract_rating(html) is None

    def test_broken_or_out_of_range_is_skipped(self):
        assert E.extract_rating(self._html("{not json")) is None
        assert E.extract_rating(self._html('{"@type":"Review","reviewRating":{"ratingValue":12,"bestRating":10}}')) is None
        assert E.extract_rating("<p>no markup</p>") is None

    def test_rating_of_another_product_is_dropped(self):
        hits = [{"url": "https://a.com/1", "domain": "pcmag.com", "tier": "HIGH", "search_title": ""}]
        page = _page("<article><p>" + LONG + "</p></article>") + self._html(
            '{"@type":"Review","reviewRating":{"ratingValue":4,"bestRating":5},"itemReviewed":{"name":"Apple iPhone 16"}}')
        arts = E.fetch_articles(IPHONE, hits, fetch=lambda u: page, browser_fetch=lambda u: "")
        assert arts and arts[0]["rating"] is None

    def test_summary_in_the_payload(self):
        art = {**E.parse_article(_page("<article><p>" + LONG + "</p></article>") + self._html(
            '{"@type":"Review","reviewRating":{"ratingValue":4.5,"bestRating":5}}')),
               "url": "https://www.pcmag.com/x", "domain": "pcmag.com", "tier": "HIGH", "search_title": ""}
        data = E.assemble(IPHONE, [art], sentiment=lambda ts: ["positive"] * len(ts))
        assert data["articles"][0]["rating"] == {"value": 4.5, "best": 5.0, "score": 90}
        assert data["ratings"] == {"n": 1, "mean": 90, "items": [
            {"outlet": "What Hi-Fi?", "value": 4.5, "best": 5.0, "score": 90}]}


class TestIsAboutThisProduct:
    def test_real_titles_with_their_own_numbers(self):
        """Titles the matcher alone rejected, 2026-09-23 ('4', '91mobiles' read as models)."""
        assert E._is_about("After Testing All 4 Models, I Can Say the iPhone 17 Is the One to Buy", IPHONE)
        assert E._is_about("Apple iPhone 17 Review - Pros and cons, Verdict | 91Mobiles", IPHONE)
        assert E._is_about("You Probably Should Just Buy the iPhone 17", IPHONE)

    def test_a_different_tier_or_generation_is_rejected(self):
        assert not E._is_about("iPhone 17 Pro review: still fresh after months of use", IPHONE)
        assert not E._is_about("Apple iPhone 16 review", IPHONE)
        assert not E._is_about("Samsung Galaxy S25 review", IPHONE)


class TestOtherProductMentions:
    @pytest.mark.parametrize("name,sentence,expected", [
        (IPHONE, "The iPhone 17 buries the Pixel 10's Tensor G5 processor in testing.", True),
        (IPHONE, "For an Android alternative, the Samsung Galaxy S25 Plus is your best bet.", True),
        (IPHONE, "It easily bests the iPhone Air battery life.", True),
        (IPHONE, "The iPhone 17 Pro has a telephoto lens.", True),
        (IPHONE, "The A19 chip powering the iPhone 17 is an excellent performer.", False),
        (IPHONE, "iOS 26 on the iPhone 17 runs smoothly with Ceramic Shield 2 on top.", False),
        ("Sony WH-1000XM5 Wireless Headphones", "The XM5 sound superb with punchy bass.", False),
        ("Sony WH-1000XM5 Wireless Headphones", "The XM6 offer the same codec support.", True),
        ("Sony WH-1000XM5 Wireless Headphones", "They fold away completely (unlike XM5).", True),
        ("Sony WH-1000XM5 Wireless Headphones", "Sennheiser's over-ears undercut the Sonys on price.", True),
        ("Sony WH-1000XM5 Wireless Headphones", "Noise cancellation on the XM5 is class-leading.", False),
        ("ASUS Zenbook 14 OLED", "Windows 11 runs well on the Intel Core Ultra 7 with 16GB of RAM.", False),
        ("Raspberry Pi 5", "The Pi 5 is twice as fast as the Raspberry Pi 4.", True),
    ])
    def test_cases(self, name, sentence, expected):
        assert E.mentions_other_model(sentence, name) is expected


class TestQuoteSelection:
    def test_aspect_sentences_picked_other_models_skipped(self):
        paras = ["The iPhone 17 has an excellent 120Hz display that looks superb in sunlight. "
                 "It easily lasts all day, with 19 hours of video playback in our battery test. "
                 "The Pixel 10 camera is better at zoom than anything Apple sells right now. "
                 "Subscribe to our newsletter to get the best camera deals every week, for free."]
        q = E.select_quotes(paras, PHONE_PATTERNS, PHONE_LABELS, name=IPHONE)
        texts = " ".join(x["text"] for x in q)
        assert "120Hz display" in texts and "19 hours" in texts
        assert "Pixel 10" not in texts and "newsletter" not in texts
        assert {x["aspect_label"] for x in q} == {"Display", "Battery"}


class TestTagAspect:
    PAT = {"display": r"\b(display|screen)", "camera": r"\b(camera|photo)",
           "performance": r"\b(perform|fast|slow|smooth)", "charging": r"\b(charg)"}
    LAB = {k: k.title() for k in PAT}

    @pytest.mark.parametrize("text,expected", [
        ("Slow 25W charging", "charging"),             # adjective of another aspect before the head noun
        ("Bright, smooth 120-Hz display", "display"),
        ("Fast performance", "performance"),
        ("The camera is slow to focus in dim rooms, which gets annoying fast", "camera"),  # sentence: order
        ("USB2 data speeds", None),
    ])
    def test_cases(self, text, expected):
        assert E.tag_aspect(text, self.PAT, self.LAB)[0] == expected


class TestHighlights:
    def _articles(self):
        return [
            {"outlet": "PCMag", "site_name": "PCMag", "domain": "pcmag.com", "pros": ["Pro-level display"],
             "cons": ["No telephoto camera"], "quotes": []},
            {"outlet": "WIRED", "site_name": "WIRED", "domain": "wired.com",
             "pros": ["Bright, smooth 120-Hz display", "Excellent battery life"],
             "cons": ["No telephoto camera", "USB2 data speeds"], "quotes": []},
            {"outlet": "The Verge", "site_name": "The Verge", "domain": "theverge.com",
             "pros": ["Always-on display makes it vastly more useful"], "cons": ["Zoom is weak"],
             "quotes": [{"text": "The Pixel 10 display is dimmer.", "sentiment": "negative"}]},
        ]

    def test_text_is_one_outlets_words_count_is_all_outlets(self):
        h = E.build_highlights(self._articles(), PHONE_PATTERNS, PHONE_LABELS)
        top = h["liked"][0]
        assert top["aspect_label"] == "Display"
        assert top["text"] == "Pro-level display" and top["text_outlet"] == "PCMag"
        assert top["n_outlets"] == 3
        cam = next(x for x in h["disliked"] if x["aspect"] == "camera")
        assert cam["n_outlets"] == 3  # "No telephoto" x2 + "Zoom is weak"
        assert h["from_lists"] is True and h["n_reviews"] == 3

    def test_lists_preferred_over_lifted_sentences(self):
        h = E.build_highlights(self._articles(), PHONE_PATTERNS, PHONE_LABELS)
        assert all("Pixel 10" not in x["text"] for x in h["disliked"])

    def test_quotes_stand_in_when_no_site_has_lists(self):
        arts = [{"site_name": "X", "domain": "x.com", "pros": [], "cons": [],
                 "quotes": [{"text": "The display is superb.", "sentiment": "positive"}]}]
        h = E.build_highlights(arts, PHONE_PATTERNS, PHONE_LABELS)
        assert h["from_lists"] is False
        assert h["liked"][0]["text"] == "The display is superb."


class TestPipeline:
    def _search(self, results):
        return lambda q: results

    def test_find_review_urls_filters_and_orders(self):
        results = [
            {"url": "https://www.flipkart.com/apple-iphone-17-review", "title": "iPhone 17 review"},
            {"url": "https://www.91mobiles.com/reviews/apple-iphone-17-review", "title": "iPhone 17 review"},
            {"url": "https://www.whathifi.com/best-phones", "title": "Best phones 2026"},
            {"url": "https://www.whathifi.com/smartphones-tablets/apple-iphone-17", "title": "Apple iPhone 17 review"},
            {"url": "https://www.whathifi.com/other/iphone-17-review", "title": "iPhone 17 review again"},
            {"url": "https://randomblog.example/iphone-17-review", "title": "iPhone 17 review"},
        ]
        hits = E.find_review_urls(IPHONE, None, search=self._search(results))
        assert [h["domain"] for h in hits] == ["whathifi.com", "91mobiles.com"]  # HIGH first, one per site

    def test_fetch_articles_falls_back_and_rejects_wrong_product(self):
        hits = [{"url": "https://a.com/1", "domain": "whathifi.com", "tier": "HIGH", "search_title": ""},
                {"url": "https://b.com/2", "domain": "theverge.com", "tier": "HIGH", "search_title": ""},
                {"url": "https://c.com/3", "domain": "pcmag.com", "tier": "HIGH", "search_title": ""}]
        pages = {"https://a.com/1": _page("<article><p>" + LONG + "</p></article>"),
                 "https://b.com/2": "",  # blocked over HTTP -> browser fallback
                 "https://c.com/3": _page("<article><p>" + LONG + "</p></article>", title="Apple iPhone 16 review")}
        browser = {"https://b.com/2": "# Apple iPhone 17 review\n\n" + LONG}
        arts = E.fetch_articles(IPHONE, hits, fetch=pages.get, browser_fetch=lambda u: browser.get(u, ""))
        assert [a["domain"] for a in arts] == ["whathifi.com", "theverge.com"]  # iPhone 16 page rejected

    def test_assemble_labels_quotes_and_builds_highlights(self):
        art = {**E.parse_article(_page("<article><p>" + LONG + "</p><h3>Pros</h3><ul><li>Great 120Hz display</li>"
                                       "</ul></article>")),
               "url": "https://www.whathifi.com/x", "domain": "whathifi.com", "tier": "HIGH", "search_title": ""}
        data = E.assemble("Apple iPhone 17 (256 GB) - Black", [art], sentiment=lambda ts: ["positive"] * len(ts))
        assert data["available"] is True
        a = data["articles"][0]
        assert a["outlet"] == "What Hi-Fi?" and a["quotes"] and a["quotes"][0]["sentiment"] == "positive"
        assert data["highlights"]["liked"][0]["text"] == "Great 120Hz display"

    def test_verdict_is_not_quoted_again(self):
        verdict = "The iPhone 17 has the best 120Hz display Apple has put on a base model, and it shows."
        art = {**E.parse_article(_page(f"<article><p>{LONG}</p><h2>Verdict</h2><p>{verdict}</p></article>")),
               "url": "https://www.pcmag.com/x", "domain": "pcmag.com", "tier": "HIGH", "search_title": ""}
        a = E.assemble(IPHONE, [art], sentiment=lambda ts: ["positive"] * len(ts))["articles"][0]
        assert a["verdict"] == verdict
        assert a["quotes"] and all(q["text"] != verdict for q in a["quotes"])

    def test_collect_never_raises_and_caches(self, monkeypatch):
        calls = {"n": 0}

        def boom(name, group):
            calls["n"] += 1
            raise RuntimeError("search broke")
        monkeypatch.setattr(E, "find_review_urls", boom)
        out = E.collect_expert_reviews("Some Brand Widget 9 review target")
        assert out["available"] is False and "failed" in out["reason"]

        monkeypatch.setattr(E, "find_review_urls", lambda name, group: [])
        first = E.collect_expert_reviews("Another Widget 3")
        second = E.collect_expert_reviews("Another Widget 3")
        assert first["available"] is False and second == first


def _unit(source, text, url, **kw):
    return OpinionUnit(text=text, source=source, timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
                       author_hash="a" * 64, rating=None, product_id="P", source_url=url, **kw)


class TestResearchPayload:
    def test_youtube_and_reddit_regrouped_from_scored_units(self):
        from src.api.research import reddit_sources, youtube_sources

        yt = _unit("youtube_transcript", "the display is great", "https://www.youtube.com/watch?v=abcdefghijk",
                   transcript_passages=[{"start": 12.0, "text": "the display is great"}], sentiment_label="positive")
        r1 = _unit("reddit", "Battery lasts two days for me.", "https://www.reddit.com/r/apple/comments/x1y2z3/iphone_17_battery_life/")
        r2 = _unit("reddit", "Mine gets warm while gaming.", "https://www.reddit.com/r/apple/comments/x1y2z3/iphone_17_battery_life/")
        credible = {id(yt), id(r1)}
        ys = youtube_sources([yt, r1], credible)
        assert ys[0]["video_id"] == "abcdefghijk" and ys[0]["quotes"][0]["start"] == 12.0
        assert ys[0]["in_credible_subset"] is True
        rs = reddit_sources([yt, r1, r2], credible)
        assert len(rs) == 1 and rs[0]["subreddit"] == "r/apple"
        assert rs[0]["title"] == "Iphone 17 battery life" and rs[0]["n_posts"] == 2 and rs[0]["n_credible"] == 1

    def test_endpoint_shape(self, client, monkeypatch):
        monkeypatch.setattr("src.collect.expert_reviews.collect_expert_reviews", lambda title: {
            "available": True, "reason": None, "highlights": {"liked": [], "disliked": []},
            "articles": [{"outlet": "WIRED", "domain": "wired.com", "url": "https://wired.com/x", "title": "t",
                          "tier": "HIGH", "verdict": "", "pros": [], "cons": [], "quotes": []}]})
        r = client.get("/api/product/LIVE-research-shape/research", params={"title": "Research Shape Product"})
        body = r.json()
        assert r.status_code == 200
        assert body["counts"]["expert"] == 1
        assert set(body) >= {"experts", "youtube", "reddit", "counts", "note"}


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from src.api.main import build_app
    return TestClient(build_app())


class TestSearxSearch:
    """2026-09-28: SearXNG first, the browser's Google search only when it
    returns nothing; both queries at once; dead sites never accepted."""

    def test_searxng_answer_is_used_without_the_browser(self, monkeypatch):
        monkeypatch.setattr(E, "searx_search", lambda q: [{"title": "Sony WH-1000XM5 review", "url": "https://www.whathifi.com/reviews/sony-wh-1000xm5"}])
        monkeypatch.setattr("src.collect.web_specs.google_search", lambda q: (_ for _ in ()).throw(AssertionError("browser used")))
        assert E.default_search("sony wh-1000xm5 review")[0]["url"].startswith("https://www.whathifi.com")

    def test_browser_is_the_fallback_when_searxng_is_empty(self, monkeypatch):
        monkeypatch.setattr(E, "searx_search", lambda q: [])
        monkeypatch.setattr("src.collect.web_specs.google_search", lambda q: [{"title": "t", "url": "u"}])
        assert E.default_search("x") == [{"title": "t", "url": "u"}]

    def test_dead_sites_are_never_accepted(self, monkeypatch):
        monkeypatch.setattr(E, "load_sources", lambda: {"tiers": {"deadsite.com": "HIGH", "whathifi.com": "HIGH"},
                                                         "reachability": {"sites": {"deadsite.com": "dead"}}})
        assert E.tier_of("deadsite.com") is None
        assert E.tier_of("whathifi.com") == "HIGH"


class TestTavily:
    def test_tavily_first_restricted_to_the_allowlist(self, monkeypatch):
        seen = {}

        def fake_tavily(query, include_domains=None):
            seen["q"], seen["domains"] = query, include_domains
            return [{"title": "Sony WH-1000XM5 review", "url": "https://www.whathifi.com/reviews/sony-wh-1000xm5"}]

        monkeypatch.setattr(E, "tavily_search", fake_tavily)
        monkeypatch.setattr(E, "default_search", lambda q: (_ for _ in ()).throw(AssertionError("fell back")))
        hits = E.find_review_urls("Sony WH-1000XM5 Wireless Headphones", "Audio")
        assert seen["q"] == "Sony WH-1000XM5 review"
        assert seen["domains"][0] == "whathifi.com" and len(seen["domains"]) <= E.TAVILY_MAX_DOMAINS
        assert hits and hits[0]["domain"] == "whathifi.com"

    def test_no_key_means_no_call(self, monkeypatch):
        monkeypatch.setattr(E, "_tavily_key", lambda: None)
        assert E.tavily_search("x") == []
