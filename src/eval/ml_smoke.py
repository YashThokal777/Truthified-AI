"""
Smoke check for the optional local models (src/intelligence/local_models.py)
on fixed examples, with the real weights. The test suite runs with
TRUTHIFIED_LOCAL_ML=off and fakes; this is where the real models are seen
working.

    python -m src.eval.ml_smoke

Prints each model's output next to what it should say and writes
data/eval/ml_smoke.json. Needs the weights downloaded first:
    python -m src.intelligence.local_models --download
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "data" / "eval" / "ml_smoke.json"

# (text, language, sentiment) -- the expected labels are the obvious reading
# of each sentence, written before running any model.
LANGUAGE_SENTIMENT = [
    ("The battery lasts two full days and the sound is clear", "en", "positive"),
    ("paisa vasool product, bass ekdum mast hai", "hinglish", "positive"),
    ("bakwas product hai, 2 din me kharab ho gaya", "hinglish", "negative"),
    ("आवाज़ बहुत अच्छी है और बैटरी भी ठीक है", "hi", "positive"),
    ("बेकार है, पैसे बर्बाद", "hi", "negative"),
    ("Muy buen sonido, la batería dura mucho", "es", "positive"),
]
# (text, rating, should be flagged as sarcastic)
SARCASM = [
    ("Wow, amazing, the left earbud stopped working after a week. Love it.", None, True),
    ("Great sound, just perfect, returned it after it died on day three", 1.0, True),
    ("Best purchase ever!! Sound is superb", 5.0, False),
    ("Excellent product, very happy with the bass", 5.0, False),
    # Added 2026-10-11 with the rule route, labels written before running.
    ("Superb quality... lasted exactly 2 days. Totally worth the money!", None, True),
    ("Oh great, another charger that broke in a week. Thanks boAt.", None, True),
    ("Great sound but battery died after a month, otherwise good", None, False),
    ("Amazing earphones, works perfectly fine", 5.0, False),
]


def main() -> int:
    os.environ.setdefault("TRUTHIFIED_LOCAL_ML", "on")
    from datetime import datetime, timezone

    from src.intelligence import local_models, sentiment
    from src.intelligence.sarcasm import flag_sarcasm
    from src.preprocess.langid import detect_language
    from src.preprocess.schema import OpinionUnit

    report: dict = {"models": local_models.status()}
    t = time.time()

    texts = [x for x, _, _ in LANGUAGE_SENTIMENT]
    langs = [detect_language(x) for x in texts]
    english = sentiment.analyze_sentiment_batch(texts)
    multi = sentiment.analyze_sentiment_multilingual(texts)
    rows = []
    for (x, lang, want), got_lang, en, ml in zip(LANGUAGE_SENTIMENT, langs, english,
                                                  multi or [None] * len(texts)):
        rows.append({"text": x, "language": got_lang, "language_ok": got_lang == lang,
                     "english_model": en["label"],
                     "multilingual_model": ml["label"] if ml else None,
                     "expected": want})
        print(f"{got_lang:9s} en={en['label']:8s} xlmr={(ml or {}).get('label', '-'):8s} "
              f"want={want:8s} {x[:50]}")
    report["language_sentiment"] = rows

    ts = datetime(2026, 1, 1, tzinfo=timezone.utc)
    units = [OpinionUnit(text=x, source="amazon", timestamp=ts, author_hash="a" * 64,
                         rating=r, product_id="SMOKE", sentiment_label="positive")
             for x, r, _ in SARCASM]
    flags = flag_sarcasm(units)
    flagged = {f["text"] for f in flags["flagged"]}
    report["sarcasm"] = [{"text": x, "flagged": x in flagged, "expected": want}
                         for x, _, want in SARCASM]
    for r in report["sarcasm"]:
        print(f"sarcasm flagged={r['flagged']!s:5s} want={r['expected']!s:5s} {r['text'][:50]}")

    report["seconds"] = round(time.time() - t, 1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"written to {OUT.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
