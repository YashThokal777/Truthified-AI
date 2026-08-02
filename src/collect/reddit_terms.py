"""
Product search terms for the Apify Reddit corpus.

SCOPE NOTE -- read before using this anywhere near the trust pipeline.

This is a SEPARATE corpus from the 300-product Amazon corpus in
`data/meta_cache.jsonl`. These terms have no `parent_asin`, so nothing here
joins to Amazon or YouTube units and none of it feeds f4 cross-platform
agreement. It exists to back a standalone RAG / ChromaDB knowledge base of
consumer-electronics discussion.

PROVENANCE -- this matters for the methodology section.

Collected via a third-party Apify actor (`automation-lab/reddit-scraper`),
NOT via Reddit's official API. That is a deliberate, documented departure from
`reddit_research_proposal.md`, which states to Reddit that data is used "only
through the officially sanctioned program and its API". Anywhere this corpus is
reported it must be labelled as third-party-scraped and held distinct from the
API corpus that the pending Data Access Request would supply.

Each entry is (term, brand, category). `term` is what actually gets typed into
Reddit search -- brand + line name, the way people write it in a thread title.
"""

from __future__ import annotations

# (search term, brand, category)
PRODUCT_TERMS: list[tuple[str, str, str]] = [
    # --- Apple ---------------------------------------------------------
    ("Apple iPhone", "Apple", "smartphone"),
    ("Apple iPad", "Apple", "tablet"),
    ("Apple MacBook Air", "Apple", "laptop"),
    ("Apple MacBook Pro", "Apple", "laptop"),
    ("Apple Watch", "Apple", "smartwatch"),
    ("Apple AirPods", "Apple", "earbuds"),
    ("Apple AirPods Pro", "Apple", "earbuds"),
    ("Apple AirPods Max", "Apple", "headphones"),
    ("Apple TV", "Apple", "streaming device"),
    ("Apple HomePod", "Apple", "smart speaker"),
    ("Apple Studio Display", "Apple", "monitor"),
    ("Apple Magic Keyboard", "Apple", "keyboard"),
    ("Apple Magic Mouse", "Apple", "mouse"),
    ("Apple Pencil", "Apple", "stylus"),

    # --- Samsung -------------------------------------------------------
    ("Samsung Galaxy S", "Samsung", "smartphone"),
    ("Samsung Galaxy A", "Samsung", "smartphone"),
    ("Samsung Galaxy M", "Samsung", "smartphone"),
    ("Samsung Galaxy F", "Samsung", "smartphone"),
    ("Samsung Galaxy Z Fold", "Samsung", "foldable smartphone"),
    ("Samsung Galaxy Z Flip", "Samsung", "foldable smartphone"),
    ("Samsung Galaxy Tab", "Samsung", "tablet"),
    ("Samsung Galaxy Watch", "Samsung", "smartwatch"),
    ("Samsung Galaxy Buds", "Samsung", "earbuds"),
    ("Samsung Smart Monitor", "Samsung", "monitor"),
    ("Samsung Odyssey Monitor", "Samsung", "monitor"),
    ("Samsung Smart TV", "Samsung", "tv"),
    ("Samsung SSD", "Samsung", "ssd"),
    ("Samsung T7 SSD", "Samsung", "ssd"),

    # --- Google --------------------------------------------------------
    ("Google Pixel", "Google", "smartphone"),
    ("Google Pixel Fold", "Google", "foldable smartphone"),
    ("Google Pixel Tablet", "Google", "tablet"),
    ("Google Pixel Buds", "Google", "earbuds"),
    ("Google Pixel Watch", "Google", "smartwatch"),
    ("Google Nest Hub", "Google", "smart display"),
    ("Google Nest Mini", "Google", "smart speaker"),
    ("Google Chromecast", "Google", "streaming device"),

    # --- OnePlus -------------------------------------------------------
    ("OnePlus", "OnePlus", "smartphone"),
    ("OnePlus Nord", "OnePlus", "smartphone"),
    ("OnePlus Pad", "OnePlus", "tablet"),
    ("OnePlus Watch", "OnePlus", "smartwatch"),
    ("OnePlus Buds", "OnePlus", "earbuds"),

    # --- Nothing -------------------------------------------------------
    ("Nothing Phone", "Nothing", "smartphone"),
    ("Nothing Ear", "Nothing", "earbuds"),
    ("Nothing CMF Phone", "Nothing", "smartphone"),
    ("Nothing CMF Buds", "Nothing", "earbuds"),
    ("Nothing CMF Watch", "Nothing", "smartwatch"),

    # --- Xiaomi --------------------------------------------------------
    ("Xiaomi Redmi Note", "Xiaomi", "smartphone"),
    ("Xiaomi Redmi", "Xiaomi", "smartphone"),
    ("Xiaomi Poco", "Xiaomi", "smartphone"),
    ("Xiaomi Mi", "Xiaomi", "smartphone"),
    ("Xiaomi Pad", "Xiaomi", "tablet"),
    ("Xiaomi Smart Band", "Xiaomi", "fitness tracker"),
    ("Xiaomi Robot Vacuum", "Xiaomi", "robot vacuum"),
    ("Xiaomi TV", "Xiaomi", "tv"),
    ("Xiaomi Smart Camera", "Xiaomi", "security camera"),

    # --- POCO ----------------------------------------------------------
    ("POCO X", "POCO", "smartphone"),
    ("POCO F", "POCO", "smartphone"),
    ("POCO M", "POCO", "smartphone"),

    # --- Realme --------------------------------------------------------
    ("Realme GT", "Realme", "smartphone"),
    ("Realme Narzo", "Realme", "smartphone"),
    ("Realme P", "Realme", "smartphone"),
    ("Realme Buds", "Realme", "earbuds"),
    ("Realme Watch", "Realme", "smartwatch"),
    ("Realme Pad", "Realme", "tablet"),

    # --- Motorola ------------------------------------------------------
    ("Motorola Edge", "Motorola", "smartphone"),
    ("Motorola G", "Motorola", "smartphone"),
    ("Motorola Razr", "Motorola", "foldable smartphone"),

    # --- Oppo ----------------------------------------------------------
    ("Oppo Find X", "Oppo", "smartphone"),
    ("Oppo Reno", "Oppo", "smartphone"),
    ("Oppo A Series", "Oppo", "smartphone"),
    ("Oppo Enco", "Oppo", "earbuds"),
    ("Oppo Pad", "Oppo", "tablet"),

    # --- Vivo ----------------------------------------------------------
    ("Vivo X", "Vivo", "smartphone"),
    ("Vivo V", "Vivo", "smartphone"),
    ("Vivo T", "Vivo", "smartphone"),
    ("Vivo Pad", "Vivo", "tablet"),

    # --- Honor / Huawei ------------------------------------------------
    ("Honor Magic", "Honor", "smartphone"),
    ("Honor X", "Honor", "smartphone"),
    ("Huawei P Series", "Huawei", "smartphone"),
    ("Huawei Mate Series", "Huawei", "smartphone"),
    ("Huawei Watch", "Huawei", "smartwatch"),
    ("Huawei FreeBuds", "Huawei", "earbuds"),

    # --- Asus ----------------------------------------------------------
    ("Asus ROG Phone", "Asus", "smartphone"),
    ("Asus Zenfone", "Asus", "smartphone"),
    ("Asus ROG Laptop", "Asus", "laptop"),
    ("Asus TUF", "Asus", "laptop"),
    ("Asus Zenbook", "Asus", "laptop"),
    ("Asus Vivobook", "Asus", "laptop"),
    ("Asus Monitor", "Asus", "monitor"),
    ("Asus Router", "Asus", "router"),

    # --- Lenovo --------------------------------------------------------
    ("Lenovo Legion", "Lenovo", "laptop"),
    ("Lenovo ThinkPad", "Lenovo", "laptop"),
    ("Lenovo Yoga", "Lenovo", "laptop"),
    ("Lenovo IdeaPad", "Lenovo", "laptop"),
    ("Lenovo LOQ", "Lenovo", "laptop"),
    ("Lenovo Tab", "Lenovo", "tablet"),

    # --- Dell ----------------------------------------------------------
    ("Dell XPS", "Dell", "laptop"),
    ("Dell Inspiron", "Dell", "laptop"),
    ("Dell Latitude", "Dell", "laptop"),
    ("Dell Precision", "Dell", "laptop"),
    ("Dell Alienware", "Dell", "laptop"),
    ("Dell Monitor", "Dell", "monitor"),

    # --- HP ------------------------------------------------------------
    ("HP Victus", "HP", "laptop"),
    ("HP Omen", "HP", "laptop"),
    ("HP Pavilion", "HP", "laptop"),
    ("HP Envy", "HP", "laptop"),
    ("HP Spectre", "HP", "laptop"),
    ("HP Printer", "HP", "printer"),

    # --- Acer / MSI / Gigabyte / Razer ----------------------------------
    ("Acer Nitro", "Acer", "laptop"),
    ("Acer Predator", "Acer", "laptop"),
    ("Acer Aspire", "Acer", "laptop"),
    ("Acer Swift", "Acer", "laptop"),
    ("MSI Gaming Laptop", "MSI", "laptop"),
    ("MSI Monitor", "MSI", "monitor"),
    ("MSI Motherboard", "MSI", "motherboard"),
    ("Gigabyte Aorus", "Gigabyte", "motherboard"),
    ("Gigabyte Motherboard", "Gigabyte", "motherboard"),
    ("Razer Blade", "Razer", "laptop"),
    ("Razer Keyboard", "Razer", "keyboard"),
    ("Razer Mouse", "Razer", "mouse"),
    ("Razer Headset", "Razer", "headset"),

    # --- Peripherals ----------------------------------------------------
    ("Logitech MX Master", "Logitech", "mouse"),
    ("Logitech MX Keys", "Logitech", "keyboard"),
    ("Logitech G502", "Logitech", "mouse"),
    ("Logitech G Pro", "Logitech", "mouse"),
    ("Logitech Webcam", "Logitech", "webcam"),
    ("Logitech StreamCam", "Logitech", "webcam"),
    ("Corsair Keyboard", "Corsair", "keyboard"),
    ("Corsair Mouse", "Corsair", "mouse"),
    ("Corsair RAM", "Corsair", "ram"),
    ("Corsair PSU", "Corsair", "psu"),
    ("Corsair SSD", "Corsair", "ssd"),
    ("SteelSeries Arctis", "SteelSeries", "headset"),
    ("SteelSeries Apex", "SteelSeries", "keyboard"),
    ("HyperX Cloud", "HyperX", "headset"),
    ("HyperX Alloy", "HyperX", "keyboard"),
    ("Keychron Keyboard", "Keychron", "keyboard"),
    ("Redragon Keyboard", "Redragon", "keyboard"),

    # --- Audio ----------------------------------------------------------
    ("Sony WH-1000XM5", "Sony", "headphones"),
    ("Sony WH-1000XM6", "Sony", "headphones"),
    ("Sony WF-1000XM5", "Sony", "earbuds"),
    ("Sony Xperia", "Sony", "smartphone"),
    ("Sony Alpha", "Sony", "camera"),
    ("Sony Bravia", "Sony", "tv"),
    ("Bose QuietComfort", "Bose", "headphones"),
    ("Bose SoundLink", "Bose", "speaker"),
    ("JBL Flip", "JBL", "speaker"),
    ("JBL Charge", "JBL", "speaker"),
    ("JBL PartyBox", "JBL", "speaker"),
    ("JBL Tune", "JBL", "headphones"),
    ("JBL Live", "JBL", "headphones"),
    ("Marshall Speaker", "Marshall", "speaker"),
    ("Beats Studio Pro", "Beats", "headphones"),
    ("Sennheiser Momentum", "Sennheiser", "headphones"),
    ("Sennheiser HD560S", "Sennheiser", "headphones"),

    # --- Charging / accessories -----------------------------------------
    ("Anker Soundcore", "Anker", "earbuds"),
    ("Anker Charger", "Anker", "charger"),
    ("Anker Power Bank", "Anker", "power bank"),
    ("Anker Dock", "Anker", "dock"),
    ("UGREEN Charger", "UGREEN", "charger"),
    ("UGREEN Hub", "UGREEN", "hub"),
    ("UGREEN Dock", "UGREEN", "dock"),
    ("Belkin Charger", "Belkin", "charger"),
    ("Spigen Case", "Spigen", "case"),
    ("ESR Case", "ESR", "case"),
    ("OtterBox Case", "OtterBox", "case"),

    # --- Networking ------------------------------------------------------
    ("TP-Link Router", "TP-Link", "router"),
    ("Netgear Router", "Netgear", "router"),
    ("D-Link Router", "D-Link", "router"),

    # --- Cameras / drones -------------------------------------------------
    ("Canon EOS", "Canon", "camera"),
    ("Canon R Series", "Canon", "camera"),
    ("Nikon Z", "Nikon", "camera"),
    ("Sony Alpha A7", "Sony", "camera"),
    ("Sony ZV-E10", "Sony", "camera"),
    ("Fujifilm X100", "Fujifilm", "camera"),
    ("Fujifilm XT", "Fujifilm", "camera"),
    ("GoPro Hero", "GoPro", "action camera"),
    ("Insta360 X", "Insta360", "action camera"),
    ("Insta360 Ace", "Insta360", "action camera"),
    ("DJI Osmo Pocket", "DJI", "action camera"),
    ("DJI Mini", "DJI", "drone"),
    ("DJI Air", "DJI", "drone"),
    ("DJI Mavic", "DJI", "drone"),

    # --- Gaming ------------------------------------------------------------
    ("PlayStation 5", "Sony", "console"),
    ("PlayStation Portal", "Sony", "handheld console"),
    ("DualSense Controller", "Sony", "controller"),
    ("Xbox Series X", "Microsoft", "console"),
    ("Xbox Series S", "Microsoft", "console"),
    ("Nintendo Switch", "Nintendo", "console"),
    ("Nintendo Switch OLED", "Nintendo", "console"),
    ("Nintendo Switch 2", "Nintendo", "console"),
    ("Steam Deck", "Valve", "handheld console"),
    ("Meta Quest 3", "Meta", "vr headset"),
    ("Valve Index", "Valve", "vr headset"),

    # --- PC components ------------------------------------------------------
    ("NVIDIA RTX 4060", "NVIDIA", "gpu"),
    ("NVIDIA RTX 4070", "NVIDIA", "gpu"),
    ("NVIDIA RTX 4080", "NVIDIA", "gpu"),
    ("NVIDIA RTX 4090", "NVIDIA", "gpu"),
    ("NVIDIA RTX 5060", "NVIDIA", "gpu"),
    ("NVIDIA RTX 5070", "NVIDIA", "gpu"),
    ("NVIDIA RTX 5080", "NVIDIA", "gpu"),
    ("NVIDIA RTX 5090", "NVIDIA", "gpu"),
    ("AMD Ryzen", "AMD", "cpu"),
    ("AMD Radeon RX", "AMD", "gpu"),
    ("Intel Core Ultra", "Intel", "cpu"),
    ("Intel Arc", "Intel", "gpu"),

    # --- Storage --------------------------------------------------------------
    ("WD SSD", "Western Digital", "ssd"),
    ("Samsung 990 Pro", "Samsung", "ssd"),
    ("Crucial SSD", "Crucial", "ssd"),
    ("Kingston SSD", "Kingston", "ssd"),
    ("Seagate HDD", "Seagate", "hdd"),
    ("SanDisk SSD", "SanDisk", "ssd"),
    ("Lexar SSD", "Lexar", "ssd"),

    # --- TVs / displays --------------------------------------------------------
    ("LG OLED TV", "LG", "tv"),
    ("LG Monitor", "LG", "monitor"),
    ("LG Gram", "LG", "laptop"),
    ("Hisense TV", "Hisense", "tv"),
    ("TCL TV", "TCL", "tv"),
    ("Panasonic TV", "Panasonic", "tv"),

    # --- Large appliances --------------------------------------------------------
    ("Haier Refrigerator", "Haier", "refrigerator"),
    ("LG Refrigerator", "LG", "refrigerator"),
    ("Samsung Refrigerator", "Samsung", "refrigerator"),
    ("Bosch Refrigerator", "Bosch", "refrigerator"),
    ("LG Washing Machine", "LG", "washing machine"),
    ("Samsung Washing Machine", "Samsung", "washing machine"),
    ("Bosch Washing Machine", "Bosch", "washing machine"),
    ("IFB Washing Machine", "IFB", "washing machine"),
    ("Whirlpool Washing Machine", "Whirlpool", "washing machine"),
    ("Daikin Air Conditioner", "Daikin", "air conditioner"),
    ("Voltas Air Conditioner", "Voltas", "air conditioner"),
    ("Blue Star Air Conditioner", "Blue Star", "air conditioner"),
    ("LG Air Conditioner", "LG", "air conditioner"),
    ("Samsung Air Conditioner", "Samsung", "air conditioner"),

    # --- Home / cleaning --------------------------------------------------------
    ("Dyson Vacuum", "Dyson", "vacuum"),
    ("Dyson Air Purifier", "Dyson", "air purifier"),
    ("Dyson Hair Dryer", "Dyson", "hair dryer"),
    ("Roborock S8", "Roborock", "robot vacuum"),
    ("Roborock Q Revo", "Roborock", "robot vacuum"),
    ("iRobot Roomba", "iRobot", "robot vacuum"),
    ("Eureka Vacuum", "Eureka", "vacuum"),

    # --- Kitchen / personal care -------------------------------------------------
    ("Philips Air Fryer", "Philips", "air fryer"),
    ("Philips Trimmer", "Philips", "trimmer"),
    ("Philips Sonicare", "Philips", "electric toothbrush"),
    ("Instant Pot", "Instant Brands", "pressure cooker"),
    ("Prestige Induction Cooktop", "Prestige", "induction cooktop"),
    ("Prestige Pressure Cooker", "Prestige", "pressure cooker"),
    ("Pigeon Induction Cooktop", "Pigeon", "induction cooktop"),
    ("Nespresso Machine", "Nespresso", "coffee maker"),
    ("Keurig Coffee Maker", "Keurig", "coffee maker"),

    # --- Printers -------------------------------------------------------------
    ("Brother Printer", "Brother", "printer"),
    ("Epson Printer", "Epson", "printer"),
    ("Canon Printer", "Canon", "printer"),

    # --- Amazon devices --------------------------------------------------------
    ("Amazon Echo", "Amazon", "smart speaker"),
    ("Amazon Fire TV Stick", "Amazon", "streaming device"),
    ("Amazon Kindle", "Amazon", "e-reader"),

    # --- Smart home / security --------------------------------------------------
    ("Ring Doorbell", "Ring", "video doorbell"),
    ("Blink Camera", "Blink", "security camera"),
    ("Eufy Camera", "Eufy", "security camera"),
    ("Arlo Camera", "Arlo", "security camera"),
    ("Tapo Camera", "Tapo", "security camera"),
    ("Reolink Camera", "Reolink", "security camera"),

    # --- Indian budget/regional phone brands ----------------------------
    # Added 2026-08-01 for the hand-picked-thread corpus. Not part of the
    # original 261-term list; brand new to this file, so no BRAND_SUBREDDITS
    # entry either -- these products are only ever collected by direct URL via
    # `reddit_apify_urls.py`, never by search, so subreddit routing is unused.
    ("Lava Blaze", "Lava", "smartphone"),
    ("Lava Agni", "Lava", "smartphone"),
    ("Lava Storm", "Lava", "smartphone"),
    ("Infinix Note", "Infinix", "smartphone"),
    ("Infinix GT", "Infinix", "smartphone"),
    ("Infinix Zero", "Infinix", "smartphone"),
    ("Tecno Camon", "Tecno", "smartphone"),
    ("Tecno Phantom", "Tecno", "foldable smartphone"),
    ("Tecno Spark", "Tecno", "smartphone"),
    ("itel A Series", "itel", "smartphone"),
    ("itel S Series", "itel", "smartphone"),
    ("Honor 200", "Honor", "smartphone"),
    ("Micromax", "Micromax", "smartphone"),

    # --- Indian audio brands (earbuds/headphones) -----------------------
    ("boAt Airdopes", "boAt", "earbuds"),
    ("Noise Buds", "Noise", "earbuds"),
    ("Boult Audio", "Boult", "earbuds"),
    ("Mivi DuoPods", "Mivi", "earbuds"),
    ("Wings Phantom", "Wings", "earbuds"),
    ("Crossbeats", "Crossbeats", "earbuds"),
    ("Crossbeats Ignite", "Crossbeats", "earbuds"),
    ("pTron Bassbuds", "pTron", "earbuds"),
    ("Portronics Harmonics", "Portronics", "earbuds"),
    ("Skullcandy", "Skullcandy", "earbuds"),
    ("boAt Rockerz", "boAt", "headphones"),
    ("Noise Headphones", "Noise", "headphones"),
    ("Boult Headphones", "Boult", "headphones"),
    ("JBL Quantum", "JBL", "headset"),
    ("Sennheiser Headphones", "Sennheiser", "headphones"),

    # --- Fitness wearables (smartwatch/tracker brands) ------------------
    ("Noise ColorFit", "Noise", "smartwatch"),
    ("boAt Wave", "boAt", "smartwatch"),
    ("boAt Xtend", "boAt", "smartwatch"),
    ("Fire-Boltt Ninja", "Fire-Boltt", "smartwatch"),
    ("Fire-Boltt Visionary", "Fire-Boltt", "smartwatch"),
    ("Amazfit Bip", "Amazfit", "smartwatch"),
    ("Amazfit GTR", "Amazfit", "smartwatch"),
    ("Amazfit GTS", "Amazfit", "smartwatch"),
    ("Suunto Watch", "Suunto", "smartwatch"),
    ("Polar Watch", "Polar", "smartwatch"),
    ("COROS Pace", "COROS", "smartwatch"),
    ("Whoop Band", "Whoop", "fitness tracker"),
    ("Oura Ring", "Oura", "fitness tracker"),

    # --- More tablets --------------------------------------------------
    # Added 2026-08-01 for the hand-picked-thread corpus, batch 3. "Redmi Pad"
    # gets its own term rather than folding into "Xiaomi Pad" for the same
    # reason "Xiaomi Redmi" is separate from "Xiaomi Mi" above: Redmi is
    # marketed and discussed as its own line, not as a variant of the parent.
    ("Xiaomi Redmi Pad", "Xiaomi", "tablet"),
    ("Honor Pad", "Honor", "tablet"),
    ("Nokia Tablet", "Nokia", "tablet"),
    ("Huawei MatePad", "Huawei", "tablet"),
    ("Amazon Fire Tablet", "Amazon", "tablet"),

    # --- Power banks / chargers ------------------------------------------
    ("Ambrane Power Bank", "Ambrane", "power bank"),
    ("URBN Power Bank", "URBN", "power bank"),
    ("Xiaomi Power Bank", "Xiaomi", "power bank"),
    ("Stuffcool Power Bank", "Stuffcool", "power bank"),
    ("Portronics Charger", "Portronics", "charger"),
    ("Baseus Charger", "Baseus", "charger"),
    ("Spigen Charger", "Spigen", "charger"),

    # --- More TV brands --------------------------------------------------
    ("OnePlus TV", "OnePlus", "tv"),
    ("Vu TV", "Vu", "tv"),
    ("Thomson TV", "Thomson", "tv"),
    ("Acer TV", "Acer", "tv"),
    ("Toshiba TV", "Toshiba", "tv"),

    # --- Handheld gaming PCs / accessories ---------------------------------
    ("Asus ROG Ally", "Asus", "handheld console"),
    ("Lenovo Legion Go", "Lenovo", "handheld console"),
    ("MSI Claw", "MSI", "handheld console"),
    ("Backbone One", "Backbone", "controller"),

    # --- Misc electronics brand (broad, no single flagship line) ---------
    ("Zebronics", "Zebronics", "speaker"),
    ("Blaupunkt", "Blaupunkt", "speaker"),
]


# ---------------------------------------------------------------------------
# Subreddit routing
# ---------------------------------------------------------------------------
# Arctic Shift's keyword search REQUIRES a scope: `query` alone returns
#     HTTP 400 {"error": "'query' query parameter requires one of: author, subreddit"}
# (observed 2026-07-30). There is no search-all-of-Reddit endpoint. So every
# product search must name the subreddits to look in, and this is that map.
#
# It turns out to be an improvement rather than a workaround. Searching
# r/Roborock for "Roborock S8" returns discussion of that product; searching all
# of Reddit returns anything containing the word. Scoping raises precision,
# which is the metric this corpus is weakest on.
#
# NOT ALL OF THESE ARE VERIFIED TO EXIST. They are the conventional names for
# each community, but a wrong guess is cheap: the API returns zero records for a
# subreddit that does not exist, so a bad entry costs one request and no data.
# `--report-empty` on the collector lists which ones never returned anything, so
# the map can be pruned against evidence instead of guesswork.

BRAND_SUBREDDITS: dict[str, list[str]] = {
    "Apple": ["apple", "iphone", "ipad", "mac", "AppleWatch", "airpods"],
    "Samsung": ["samsung", "GalaxyS24", "samsunggalaxy"],
    "Google": ["GooglePixel", "madeby.google"],
    "OnePlus": ["oneplus"],
    "Nothing": ["NothingTech"],
    "Xiaomi": ["Xiaomi", "Xiaomi_Redmi"],
    "POCO": ["PocoPhones", "Xiaomi"],
    "Realme": ["realme"],
    "Motorola": ["Motorola", "MotoG"],
    "Oppo": ["oppo"],
    "Vivo": ["vivo"],
    "Honor": ["Honor"],
    "Huawei": ["Huawei"],
    "Asus": ["ASUS", "ZenBook", "ASUSROG"],
    "Lenovo": ["Lenovo", "thinkpad", "LenovoLegion"],
    "Dell": ["Dell", "Alienware"],
    "HP": ["HPOmen", "pcmasterrace"],
    "Acer": ["acer"],
    "MSI": ["MSI_Gaming"],
    "Gigabyte": ["gigabyte"],
    "Razer": ["razer"],
    "Logitech": ["logitech"],
    "Corsair": ["Corsair"],
    "SteelSeries": ["steelseries"],
    "HyperX": ["HyperX"],
    "Keychron": ["Keychron", "MechanicalKeyboards"],
    "Redragon": ["MechanicalKeyboards"],
    "Sony": ["sony", "SonyHeadphones", "SonyAlpha", "Xperia"],
    "Bose": ["bose"],
    "JBL": ["JBL"],
    "Marshall": ["headphones"],
    "Beats": ["headphones"],
    "Sennheiser": ["sennheiser"],
    "Anker": ["anker", "Soundcore"],
    "UGREEN": ["UGREEN"],
    "Belkin": ["gadgets"],
    "Spigen": ["iphone"],
    "ESR": ["iphone"],
    "OtterBox": ["iphone"],
    "TP-Link": ["TPLink", "HomeNetworking"],
    "Netgear": ["NETGEAR", "HomeNetworking"],
    "D-Link": ["HomeNetworking"],
    "Canon": ["canon"],
    "Nikon": ["Nikon"],
    "Fujifilm": ["fujifilm"],
    "GoPro": ["gopro"],
    "Insta360": ["Insta360"],
    "DJI": ["dji", "drones"],
    "Microsoft": ["XboxSeriesX", "xbox"],
    "Nintendo": ["NintendoSwitch"],
    "Valve": ["SteamDeck", "ValveIndex"],
    "Meta": ["OculusQuest", "virtualreality"],
    "NVIDIA": ["nvidia", "buildapc"],
    "AMD": ["Amd", "buildapc"],
    "Intel": ["intel", "buildapc"],
    "Western Digital": ["DataHoarder", "buildapc"],
    "Crucial": ["buildapc"],
    "Kingston": ["buildapc"],
    "Seagate": ["DataHoarder"],
    "SanDisk": ["DataHoarder"],
    "Lexar": ["buildapc"],
    "LG": ["LGOLED", "LGwashers"],
    "Hisense": ["4kTV"],
    "TCL": ["4kTV"],
    "Panasonic": ["4kTV"],
    "Haier": ["appliances"],
    "Bosch": ["appliances"],
    "IFB": ["appliances"],
    "Whirlpool": ["appliances"],
    "Daikin": ["hvacadvice"],
    "Voltas": ["india"],
    "Blue Star": ["india"],
    "Dyson": ["dyson"],
    "Roborock": ["Roborock", "RobotVacuums"],
    "iRobot": ["roomba", "RobotVacuums"],
    "Eureka": ["VacuumCleaners"],
    "Philips": ["appliances"],
    "Instant Brands": ["instantpot"],
    "Prestige": ["india"],
    "Pigeon": ["india"],
    "Nespresso": ["nespresso"],
    "Keurig": ["keurig", "coffee"],
    "Brother": ["printers"],
    "Epson": ["printers"],
    "Amazon": ["amazonecho", "kindle", "fireTV"],
    "Ring": ["Ring"],
    "Blink": ["homesecurity"],
    "Eufy": ["eufy"],
    "Arlo": ["arlo"],
    "Tapo": ["TPLink"],
    "Reolink": ["reolink"],
}

CATEGORY_SUBREDDITS: dict[str, list[str]] = {
    "smartphone": ["Android", "smartphones", "PickAnAndroidForMe"],
    "foldable smartphone": ["Android", "foldablephones"],
    "tablet": ["tablets", "Android"],
    "laptop": ["laptops", "SuggestALaptop", "GamingLaptops"],
    "monitor": ["Monitors", "ultrawidemasterrace"],
    "tv": ["4kTV", "hometheater"],
    "headphones": ["headphones", "HeadphoneAdvice", "audiophile"],
    "earbuds": ["headphones", "HeadphoneAdvice", "Earbuds"],
    "headset": ["HeadphoneAdvice", "pcgaming"],
    "speaker": ["Speakers", "audiophile"],
    "smart speaker": ["smarthome", "amazonecho"],
    "smart display": ["smarthome", "googlehome"],
    "smartwatch": ["smartwatch", "AppleWatch"],
    "fitness tracker": ["smartwatch", "fitbit"],
    "keyboard": ["MechanicalKeyboards", "keyboards"],
    "mouse": ["MouseReview", "pcmasterrace"],
    "webcam": ["pcmasterrace", "Twitch"],
    "gpu": ["buildapc", "pcmasterrace", "nvidia"],
    "cpu": ["buildapc", "pcmasterrace"],
    "motherboard": ["buildapc"],
    "ram": ["buildapc"],
    "psu": ["buildapc"],
    "ssd": ["buildapc", "DataHoarder"],
    "hdd": ["DataHoarder"],
    "console": ["gaming", "consoles"],
    "handheld console": ["SteamDeck", "SBCGaming"],
    "controller": ["gaming"],
    "vr headset": ["virtualreality", "OculusQuest"],
    "camera": ["cameras", "photography", "AskPhotography"],
    "action camera": ["gopro", "ActionCam"],
    "drone": ["drones", "dji"],
    "router": ["HomeNetworking"],
    "security camera": ["homesecurity", "smarthome"],
    "video doorbell": ["homesecurity", "smarthome"],
    "streaming device": ["cordcutters"],
    "e-reader": ["kindle", "ereader"],
    "charger": ["UsbCHardware", "gadgets"],
    "power bank": ["UsbCHardware", "gadgets"],
    "dock": ["UsbCHardware"],
    "hub": ["UsbCHardware"],
    "case": ["iphone", "Android"],
    "stylus": ["ipad"],
    "printer": ["printers"],
    "refrigerator": ["appliances"],
    "washing machine": ["appliances", "laundry"],
    "air conditioner": ["hvacadvice"],
    "vacuum": ["VacuumCleaners"],
    "robot vacuum": ["RobotVacuums"],
    "air purifier": ["AirPurifiers"],
    "hair dryer": ["HaircareScience"],
    "air fryer": ["airfryer"],
    "pressure cooker": ["instantpot", "Cooking"],
    "induction cooktop": ["Cooking", "india"],
    "coffee maker": ["coffee"],
    "electric toothbrush": ["electricbrushes", "askdentists"],
    "trimmer": ["wicked_edge"],
}

# Searched for every term, after the specific ones. Broad consumer-tech
# communities where anything might be discussed.
GENERAL_SUBREDDITS: list[str] = ["gadgets", "BuyItForLife", "techsupport"]


# Brands selling across many categories need routing by (brand, category), not
# by brand alone. Without this, "Sony WH-1000XM5" was sent to r/SonyAlpha and
# r/Xperia -- cameras and phones -- which then crowded the headphone communities
# out of the six-subreddit budget entirely. Same failure for Apple, where every
# product routed to the same six Apple subs regardless of what it was.
#
# Only brands where it actually matters are listed. Everything else falls
# through to BRAND_SUBREDDITS, which is correct for single-line brands.
BRAND_CATEGORY_SUBREDDITS: dict[tuple[str, str], list[str]] = {
    ("Apple", "smartphone"): ["iphone", "apple"],
    ("Apple", "tablet"): ["ipad", "apple"],
    ("Apple", "laptop"): ["mac", "macbook", "apple"],
    ("Apple", "smartwatch"): ["AppleWatch", "apple"],
    ("Apple", "earbuds"): ["airpods", "apple"],
    ("Apple", "headphones"): ["airpods", "headphones"],
    ("Apple", "monitor"): ["mac", "apple"],
    ("Apple", "keyboard"): ["mac", "apple"],
    ("Apple", "mouse"): ["mac", "apple"],
    ("Apple", "stylus"): ["ipad", "apple"],
    ("Apple", "streaming device"): ["appletv", "cordcutters"],
    ("Apple", "smart speaker"): ["HomePod", "smarthome"],

    ("Sony", "headphones"): ["SonyHeadphones", "headphones", "HeadphoneAdvice"],
    ("Sony", "earbuds"): ["SonyHeadphones", "headphones", "Earbuds"],
    ("Sony", "camera"): ["SonyAlpha", "photography"],
    ("Sony", "smartphone"): ["Xperia", "Android"],
    ("Sony", "tv"): ["bravia", "4kTV"],
    ("Sony", "console"): ["PS5", "playstation"],
    ("Sony", "handheld console"): ["PS5", "playstation"],
    ("Sony", "controller"): ["PS5", "playstation"],

    ("Samsung", "smartphone"): ["samsung", "GalaxyS24", "Android"],
    ("Samsung", "foldable smartphone"): ["GalaxyFold", "samsung"],
    ("Samsung", "tablet"): ["GalaxyTab", "samsung"],
    ("Samsung", "smartwatch"): ["GalaxyWatch", "samsung"],
    ("Samsung", "earbuds"): ["galaxybuds", "headphones"],
    ("Samsung", "monitor"): ["Monitors", "ultrawidemasterrace"],
    ("Samsung", "tv"): ["4kTV", "hometheater"],
    ("Samsung", "ssd"): ["buildapc", "DataHoarder"],
    ("Samsung", "refrigerator"): ["appliances"],
    ("Samsung", "washing machine"): ["appliances"],
    ("Samsung", "air conditioner"): ["hvacadvice"],

    ("Google", "smart speaker"): ["googlehome", "smarthome"],
    ("Google", "smart display"): ["googlehome", "smarthome"],
    ("Google", "streaming device"): ["Chromecast", "cordcutters"],
    ("Google", "smartwatch"): ["PixelWatch", "GooglePixel"],
    ("Google", "earbuds"): ["GooglePixel", "headphones"],

    ("Amazon", "e-reader"): ["kindle", "ereader"],
    ("Amazon", "streaming device"): ["fireTV", "cordcutters"],
    ("Amazon", "smart speaker"): ["amazonecho", "smarthome"],

    ("LG", "tv"): ["LGOLED", "4kTV"],
    ("LG", "monitor"): ["Monitors", "ultrawidemasterrace"],
    ("LG", "laptop"): ["laptops", "SuggestALaptop"],
    ("LG", "washing machine"): ["LGwashers", "appliances"],
    ("LG", "refrigerator"): ["appliances"],
    ("LG", "air conditioner"): ["hvacadvice"],

    ("Xiaomi", "robot vacuum"): ["RobotVacuums", "Xiaomi"],
    ("Xiaomi", "tv"): ["4kTV", "Xiaomi"],
    ("Xiaomi", "security camera"): ["homesecurity", "Xiaomi"],
    ("Xiaomi", "fitness tracker"): ["miband", "Xiaomi"],

    ("Philips", "air fryer"): ["airfryer"],
    ("Philips", "electric toothbrush"): ["electricbrushes"],
    ("Philips", "trimmer"): ["wicked_edge"],

    ("Asus", "router"): ["HomeNetworking", "ASUS"],
    ("Asus", "monitor"): ["Monitors", "ASUS"],
    ("Asus", "smartphone"): ["Zenfone", "Android"],

    ("Canon", "printer"): ["printers"],
    ("Canon", "camera"): ["canon", "photography"],
}


def subreddits_for(term: str, max_subs: int = 6) -> list[str]:
    """
    Subreddits to search for one product, most specific first.

    Order matters because `max_subs` truncates from the tail:
        1. (brand, category) -- where this exact product is discussed
        2. brand             -- the rest of the brand's communities
        3. category          -- product-type communities
        4. general           -- thin backstop

    So truncation drops the least relevant first. Before step 1 existed, every
    Apple product searched the same six Apple subreddits and no Android or
    smartphone community at all.
    """
    brand, category = TERM_LOOKUP.get(term, ("", ""))
    exact = BRAND_CATEGORY_SUBREDDITS.get((brand, category), [])
    brand_subs = BRAND_SUBREDDITS.get(brand, [])
    cat_subs = CATEGORY_SUBREDDITS.get(category, [])

    # When the exact product community is known, the brand's OTHER product
    # communities are demoted below the category ones. r/ipad and r/mac are
    # worse places to look for iPhone discussion than r/Android is, but the
    # brand-first ordering put them ahead and they ate the whole budget.
    groups = ([exact, cat_subs, brand_subs, GENERAL_SUBREDDITS] if exact
              else [brand_subs, cat_subs, GENERAL_SUBREDDITS])

    out: list[str] = []
    seen: set[str] = set()
    for group in groups:
        for sub in group:
            low = sub.lower()
            if low not in seen:
                seen.add(low)
                out.append(sub)
    return out[:max_subs]


def _check_unique() -> None:
    """`Asus Router` appears twice in the source brief (once under Asus, once
    under networking). Terms are the dedup key downstream, so a duplicate would
    silently double a product's mention count -- fail loudly instead."""
    seen: set[str] = set()
    dupes: list[str] = []
    for term, _, _ in PRODUCT_TERMS:
        key = term.lower()
        if key in seen:
            dupes.append(term)
        seen.add(key)
    if dupes:
        raise ValueError(f"duplicate search terms: {dupes}")


_check_unique()

TERM_LOOKUP: dict[str, tuple[str, str]] = {
    term: (brand, category) for term, brand, category in PRODUCT_TERMS
}


if __name__ == "__main__":
    from collections import Counter

    print(f"{len(PRODUCT_TERMS)} search terms")
    print(f"{len({b for _, b, _ in PRODUCT_TERMS})} brands")
    print(f"{len({c for _, _, c in PRODUCT_TERMS})} categories")
    print("\ntop categories:")
    for cat, n in Counter(c for _, _, c in PRODUCT_TERMS).most_common(10):
        print(f"  {n:3d}  {cat}")
