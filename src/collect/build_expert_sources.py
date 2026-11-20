"""
Builds src/collect/expert_sources.json -- the editorial-site allowlist the Research
tab (src/collect/expert_reviews.py) reads -- from the flash.co crawl in
docs/flash_research_sources.json (see docs/flash_research_sources.md for how
that crawl was taken and what it does and does not cover).

WHAT COMES OUT
    tiers        {domain: "HIGH" | "MED"} -- every site flash.co cited on 2+
                 sampled products in any Electronics group, at the badge it
                 gave that site most often (weighted by product count),
                 minus retailers, marketplaces and manufacturers. LOW sites
                 are dropped: in that data LOW is overwhelmingly retail
                 listings and SEO "top 10" pages, not reviews.
    specialists  {research group: [domains]} -- the few HIGH sites each
                 Electronics group leans on that are NOT the everywhere-sites
                 (TechRadar, PCMag, ...), used for one targeted search per
                 product so a pair of earbuds is looked up on SoundGuys and
                 What Hi-Fi?, not only on generic tech news.

WHY INDIAN OUTLETS ARE OVERRIDDEN TO MED
    flash.co's badge is per ARTICLE, not per site. Gadgets 360 and 91mobiles
    come out LOW by majority because flash.co also cites their listicles --
    yet their single-product reviews got HIGH on the same crawl (the iPhone
    17 page in docs/flash_research_sources.md). The Research tab only ever
    accepts single-product review pages (expert_reviews.looks_like_review),
    so for these outlets the listicle-driven LOW is the wrong signal. They
    are the main reviewers of the Indian brands this demo is searched for
    (boAt, Noise -- see this repo's memory), so dropping them would leave
    those products with almost no expert coverage.

Run:  python -m src.collect.build_expert_sources
"""

from __future__ import annotations

import collections
import json
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# Both tracked in git (data/ is not): the Research tab needs the allowlist
# at runtime, so a fresh clone must have it.
SRC = ROOT / "docs" / "flash_research_sources.json"
OUT = Path(__file__).resolve().parent / "expert_sources.json"

# Never an independent review: storefronts, price-comparison and B2B
# listings, and the manufacturers' own pages.
EXCLUDED = frozenset("""
amazon.in amazon.com amazon.co.uk amazon.co.jp amazon.ae amzn.to flipkart.com croma.com
reliancedigital.in vijaysales.com moglix.com indiamart.com m.indiamart.com aajjo.com
bajajfinserv.in kissht.com smartprix.com pricehistory.app pricee.com versus.com
electronics.alibaba.com newegg.com bestbuy.com bhphotovideo.com sweetwater.com
scan.co.uk currys.co.uk productreview.com.au mouthshut.com e-catalog.com geizhals.de
geizhals.at myntra.com shop.ttkprestige.com rasoishop.com coffeeplus.in neverowned.in
electronicparadise.in computechstore.in mdcomputers.in themaczone.in logitechgindia.com
elitehubs.com greenapplecompunet.com mahajanelectronics.com homeshop18.in topprice.in
ankurelectricals.com valueplusretail.com desiutility.com cheapestinindia.com
elsirashop.in horeka.co nobroker.in vadiraja.com fatafatservice.com jamesandco.in
himalayastraders.com celluramart.com avstore.in ooberpad.com prohifi.in avcore.in
tvcmall.com retinapix.com justcanon.in everse.in procam.com spencerstv.com pickaboo.com
tamkeenstores.com.sa allware.com abt.com vplak.com skroutz.mt gogi.in
apple.com samsung.com lg.com dell.com msi.com corsair.com amd.com logitechg.com
gskill.com xbox.com microsoft.com netgear.com asus.com dyson.com racold.com havells.com
atomberg.com onida.com intex.in philips.co.in domesticappliances.philips.co.in
braunhousehold.com bosch-home.in bosch-home.com instantpot.com hurom.co.in
omronhealthcare-ap.com shop.onetouch.com professional.onetouch.com nikon.co.in
in.jbl.com electronics.sony.com in.yamaha.com genelec.com yalehome.com yaleonline.in
yalesmart.com tp-link.com tapo.com exidecare.com designinfo.in
linkedin.com github.com en.wikipedia.org grokipedia.com medium.com xander51.medium.com
prnewswire.com usermanuals.au cdn6.f-cdn.com mytour.vn tumgik.com data2.giants-live.com
""".split())

INDIAN_EDITORIAL = frozenset("""
gadgets360.com 91mobiles.com techpp.com beebom.com digit.in livemint.com
indianexpress.com hindustantimes.com timesofindia.indiatimes.com
gadgetsnow.indiatimes.com fonearena.com mysmartprice.com techlusive.in
business-standard.com economictimes.indiatimes.com
""".split())

# A site used by this many of the 15 groups is a generalist -- it will come
# back from the plain "<product> review" search anyway, so it is not spent
# on the targeted specialist query.
GENERALIST_MIN_GROUPS = 8
SPECIALISTS_PER_GROUP = 4

# The Smartphones group sampled only 3 products, so its own recurring list
# yields a single specialist. These three were HIGH on the fuller iPhone 17
# page (docs/flash_research_sources.md, worked example) and are the phone
# reviewers everywhere else in that crawl.
SPECIALIST_EXTRA = {"Smartphones": ["gsmarena.com", "phonearena.com", "notebookcheck.net"]}


def build() -> dict:
    data = json.loads(SRC.read_text(encoding="utf-8"))
    groups = data["groups"]

    weight = collections.defaultdict(collections.Counter)
    groups_of = collections.defaultdict(set)
    for gname, g in groups.items():
        for s in g["sites_recurring"]:
            weight[s["site"]][s["tier"]] += s["products"]
            groups_of[s["site"]].add(gname)

    tiers = {}
    for site, c in weight.items():
        if site in EXCLUDED:
            continue
        tier = c.most_common(1)[0][0]
        if tier in ("HIGH", "MED"):
            tiers[site] = tier
    for site in INDIAN_EDITORIAL:
        tiers.setdefault(site, "MED")

    specialists = {}
    for gname, g in groups.items():
        picks = [s["site"] for s in g["sites_recurring"]
                 if s["tier"] == "HIGH" and tiers.get(s["site"]) == "HIGH"
                 and len(groups_of[s["site"]]) < GENERALIST_MIN_GROUPS]
        for extra in SPECIALIST_EXTRA.get(gname, []):
            tiers[extra] = "HIGH"
            if extra not in picks:
                picks.append(extra)
        specialists[gname] = picks[:SPECIALISTS_PER_GROUP]

    return {
        "generated": date.today().isoformat(),
        "from": "docs/flash_research_sources.json (docs/flash_research_sources.md)",
        "tiers": dict(sorted(tiers.items())),
        "specialists": specialists,
    }


if __name__ == "__main__":
    out = build()
    # Keep the measured reachability (added by hand from a crawl test,
    # 2026-09-28) -- it is not derived from the flash.co data.
    try:
        out["reachability"] = json.loads(OUT.read_text(encoding="utf-8")).get("reachability")
    except (OSError, json.JSONDecodeError):
        pass
    if out.get("reachability") is None:
        out.pop("reachability", None)
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    c = collections.Counter(out["tiers"].values())
    print(f"{len(out['tiers'])} sites ({dict(c)}) -> {OUT}")
    for g, s in out["specialists"].items():
        print(f"  {g}: {', '.join(s)}")
