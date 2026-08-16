"""
The 50 phone models this corpus is being expanded with, and the keywords
used to match them against Amazon's Cell_Phones_and_Accessories metadata.

Kept as data, not inline in the collector script, so amazon_phone_loader.py,
the catalogue-entry step, and any later re-run all read the same list rather
than three hand-typed copies drifting apart.

Each entry: (brand, model, [title-match keywords], [exclude keywords]).
Keywords are matched case-insensitively as substrings against Amazon's
product title. This is deliberately stricter than it looks: "iPhone 15"
alone would match "iPhone 15 Case", "iPhone 15 Screen Protector", and every
other accessory that mentions the phone it fits -- which is exactly the
accessory-contamination problem this whole collector exists to filter out
(ACCESSORY_EXCLUDE below is the general-purpose version of that filter).

The per-entry EXCLUDE list solves a narrower, sharper version of the same
problem: a keyword that is a plain substring of a SIBLING entry's keyword.
"galaxy s23" matches "Samsung Galaxy S23 ULTRA..." just as validly as it
matches the base S23 -- confirmed live, both "Galaxy S23" and "Galaxy S23
Ultra" resolved to the identical ASIN on the first run, which would have
written two catalogue entries sharing one product_id. Every base-model entry
below that has a same-generation Pro/Ultra/FE sibling elsewhere in this list
excludes that sibling's distinguishing word.
"""

PHONES: list[tuple[str, str, list[str], list[str]]] = [
    ("Apple", "iPhone 15", ["iphone 15"], ["pro"]),
    ("Apple", "iPhone 15 Pro", ["iphone 15 pro"], []),
    ("Apple", "iPhone 14", ["iphone 14"], []),
    ("Apple", "iPhone 13", ["iphone 13"], []),
    ("Apple", "iPhone SE (2022)", ["iphone se"], []),
    ("Apple", "iPhone 12", ["iphone 12"], []),
    ("Samsung", "Galaxy S24", ["galaxy s24"], []),
    ("Samsung", "Galaxy S23", ["galaxy s23"], ["ultra", "fe"]),
    ("Samsung", "Galaxy S23 Ultra", ["galaxy s23 ultra"], []),
    ("Samsung", "Galaxy S23 FE", ["galaxy s23 fe"], []),
    ("Samsung", "Galaxy A54", ["galaxy a54"], []),
    ("Samsung", "Galaxy A34", ["galaxy a34"], []),
    ("Samsung", "Galaxy A14", ["galaxy a14"], []),
    ("Samsung", "Galaxy Z Flip 5", ["galaxy z flip5", "galaxy z flip 5"], []),
    ("Samsung", "Galaxy Z Fold 5", ["galaxy z fold5", "galaxy z fold 5"], []),
    ("Google", "Pixel 8", ["pixel 8"], ["pro"]),
    ("Google", "Pixel 8 Pro", ["pixel 8 pro"], []),
    ("Google", "Pixel 7a", ["pixel 7a"], []),
    ("Google", "Pixel 7", ["pixel 7"], ["pro", "7a"]),
    ("Google", "Pixel 6a", ["pixel 6a"], []),
    ("OnePlus", "OnePlus 12", ["oneplus 12"], []),
    ("OnePlus", "OnePlus 11", ["oneplus 11"], []),
    ("OnePlus", "OnePlus Nord 3", ["oneplus nord 3"], ["ce"]),
    ("OnePlus", "OnePlus Nord CE 3", ["oneplus nord ce 3"], []),
    ("OnePlus", "OnePlus 10T", ["oneplus 10t"], []),
    ("Xiaomi", "Redmi Note 13 Pro", ["redmi note 13 pro"], []),
    ("Xiaomi", "Redmi Note 12", ["redmi note 12"], []),
    ("Xiaomi", "Xiaomi 13", ["xiaomi 13"], ["pro", "ultra"]),
    ("Xiaomi", "Redmi 12", ["redmi 12"], []),
    ("Xiaomi", "Poco X6", ["poco x6"], []),
    ("Xiaomi", "Poco F5", ["poco f5"], []),
    ("Motorola", "Moto G Power", ["moto g power"], []),
    ("Motorola", "Moto Edge 40", ["moto edge 40"], []),
    ("Motorola", "Moto G84", ["moto g84"], []),
    ("Motorola", "Moto G54", ["moto g54"], []),
    ("Nothing", "Nothing Phone 2", ["nothing phone 2", "nothing phone (2)"], []),
    ("Nothing", "Nothing Phone 1", ["nothing phone 1", "nothing phone (1)"], []),
    ("Vivo", "Vivo V29", ["vivo v29"], []),
    ("Vivo", "Vivo Y100", ["vivo y100"], []),
    ("Vivo", "Vivo V27", ["vivo v27"], []),
    ("Oppo", "Oppo Reno 10", ["oppo reno 10"], []),
    ("Oppo", "Oppo A78", ["oppo a78"], []),
    ("Realme", "Realme 11 Pro", ["realme 11 pro"], []),
    ("Realme", "Realme Narzo 60", ["realme narzo 60"], []),
    ("Realme", "Realme C55", ["realme c55"], []),
    ("Asus", "Zenfone 10", ["zenfone 10"], []),
    ("Sony", "Xperia 10 V", ["xperia 10 v"], []),
    ("Nokia", "Nokia G42", ["nokia g42"], []),
    ("Infinix", "Infinix Zero 30", ["infinix zero 30"], []),
    ("Honor", "Honor 90", ["honor 90"], []),
]

assert len(PHONES) == 50, f"expected 50 phones, got {len(PHONES)}"

# Amazon product TITLES that match a phone's keywords but are not the phone --
# a case, a screen protector, a charger, a replacement part. This is what
# actually separates "iPhone 15" the device from the 40 "iPhone 15 Case"
# listings that all legitimately contain the string "iphone 15". Matched
# case-insensitively as a substring anywhere in the title.
ACCESSORY_EXCLUDE = [
    "case", "cover", "screen protector", "tempered glass", "charger",
    "charging cable", "charging cord", "charging station", "cable",
    "adapter", "holster", "wallet", "pouch", "skin", "sticker", "decal",
    "stand", "mount", "holder", "strap", "band", "lens protector",
    "camera protector", "replacement battery", "replacement screen",
    "housing", "back cover", "flip cover", "bumper", "belt clip",
    "car mount", "dock", "screen guard", "privacy screen", "tempered",
    "protective film", "gimbal", "stabilizer", "selfie stick", "tripod",
    "sim card tray", "sim tray", "removal tool", "eject pin", "ejector",
    "s pen", "stylus pen", "opening tool", "outlet plug", "wall plug",
    "power strip", "power bank", "power adapter",
]

# This is the second, narrower defense in matches_phone -- see the module
# docstring on why a keyword substring alone conflates a base model with its
# same-generation Pro/Ultra/FE sibling ("galaxy s23" matches "Galaxy S23
# Ultra" too, confirmed live: both resolved to one ASIN on the first run).
# `record_categories` is the stronger, primary defense (see
# amazon_phone_loader._is_real_phone_listing) and lives in that module
# because it needs the raw metadata record, not just a title string.


def is_accessory_title(title: str) -> bool:
    t = title.lower()
    return any(kw in t for kw in ACCESSORY_EXCLUDE)


def matches_phone(title: str, keywords: list[str], exclude: list[str] = ()) -> bool:
    t = title.lower()
    if not any(kw in t for kw in keywords):
        return False
    if is_accessory_title(title):
        return False
    return not any(ex in t for ex in exclude)
