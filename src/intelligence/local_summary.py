"""
Local review summary: the fallback when no LLM API key is configured, or
every provider in gemini.py's chain failed.

Runs google/flan-t5-base (250M parameters, instruction-tuned T5) on CPU.
Before this, the same situation showed "Review summary not available".

TIED TO SOURCES
    A small model paraphrases loosely and sometimes invents. So nothing it
    writes is shown on trust: each generated sentence is split into claims
    ("great sound" / "good battery life"), and every claim must have at
    least SUPPORT_MIN of its content words in one review sentence it was
    given. The kept sentence carries those review sentences as its sources.
    A sentence with any unsupported claim is dropped, not shown with a
    warning.

    Pros and cons are not generated at all. They are read straight off the
    aspect analysis (DeBERTa ABSA): features with enough credible mentions
    and a clear positive or negative majority, each with its real share and
    count. So they can never disagree with the Feature Sentiment panel.

SAME CONTRACT AS llm_summary.generate_summary
    One dict shape for every outcome, never raises.
"""

from __future__ import annotations

import re
from typing import Optional, Sequence

from src.intelligence import local_models

MODEL_NAME = "google/flan-t5-base"
SUPPORT_MIN = 0.6
PRO_MIN, CON_MAX = 65, 40   # aspect "% positive" cut-offs
MIN_MENTIONS = 3
MAX_CLAUSES = 30
MAX_NEW_TOKENS = 120

_TOKEN = re.compile(r"[a-z0-9']+")
_SENT = re.compile(r"(?<=[.!?])\s+")
_STOP = frozenset("""a an the this that it its is are was were be been of in on
at to for from by with and or but so as not no they them their people
reviewers users customers some many most say says said find found product""".split())


class _T5:
    def __init__(self, path):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(path).eval()

    def __call__(self, prompt: str) -> str:
        enc = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        with self._torch.inference_mode():
            ids = self.model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, num_beams=4,
                                      no_repeat_ngram_size=3, early_stopping=True)
        return self.tokenizer.decode(ids[0], skip_special_tokens=True)


def _content(text: str) -> set[str]:
    return {t for t in _TOKEN.findall(text.lower()) if t not in _STOP and len(t) > 2}


_CLAIM_SPLIT = re.compile(r"\s+(?:and|but|while|whereas)\s+|,\s*|;\s*", re.IGNORECASE)


def ground(sentences: Sequence[str], clauses: Sequence[str]) -> list[dict]:
    """
    Keep only sentences whose every claim a review sentence supports.

    A summary sentence usually joins several reviews ("great sound quality
    and good battery life"), so it is split into claims at "and", "but" and
    commas, and EACH claim must reach SUPPORT_MIN against some single review
    sentence. The kept sentence carries one supporting review sentence per
    claim. One unsupported claim drops the whole sentence.
    """
    csets = [_content(c) for c in clauses]
    kept = []
    for s in sentences:
        s = s.strip()
        claims = [c for c in _CLAIM_SPLIT.split(s) if _content(c)]
        if not claims:
            continue
        sources, supports = [], []
        for claim in claims:
            words = _content(claim)
            best, best_i = 0.0, None
            for i, cs in enumerate(csets):
                share = len(words & cs) / len(words)
                if share > best:
                    best, best_i = share, i
            if best_i is None or best < SUPPORT_MIN:
                break
            supports.append(best)
            if clauses[best_i] not in sources:
                sources.append(clauses[best_i])
        else:
            kept.append({"text": s, "sources": sources, "support": round(min(supports), 2)})
    return kept


def _share(a: dict) -> Optional[float]:
    if a.get("score") is not None:
        return float(a["score"])
    return None


def pros_cons(aspects: Sequence[dict]) -> tuple[list[str], list[str]]:
    pros, cons = [], []
    for a in aspects:
        s, n = _share(a), a.get("n_units", 0)
        if s is None or n < MIN_MENTIONS:
            continue
        if s >= PRO_MIN:
            pros.append(f"{a['label']}: {s:.0f}% of {n} mentions positive")
        elif s <= CON_MAX:
            cons.append(f"{a['label']}: only {s:.0f}% of {n} mentions positive")
    return pros[:4], cons[:4]


def generate_local_summary(aspects: Sequence[dict], sample_quotes: Sequence[str],
                           model=None) -> dict:
    """
    {"available", "reason", "summary", "summary_sources", "pros", "cons",
     "model", "generated_locally"}
    """
    model = model if model is not None else local_models.get("summarizer", _T5)
    base = {"summary": None, "summary_sources": [], "pros": [], "cons": [],
            "model": None, "generated_locally": True}
    if model is None:
        return {**base, "available": False,
                "reason": "No language model is configured and the local summary model is not installed."}
    from src.intelligence.aspect_discovery import split_clauses

    # One review sentence per line. Measured on real Flipkart text: given
    # whole reviews, Flan-T5 copied one review out verbatim; given a list of
    # short sentences it wrote an actual summary ("great sound quality and
    # good battery life").
    clauses = [c for q in sample_quotes if q and q.strip()
               for c in split_clauses(q)][:MAX_CLAUSES]
    pros, cons = pros_cons(aspects)
    kept: list[dict] = []
    if clauses:
        prompt = ("Summarize the main points customers make in these product reviews "
                  "in two sentences.\n\n" + "\n".join(f"- {c}" for c in clauses))
        try:
            text = model(prompt)
            kept = ground(_SENT.split(text or ""), clauses)
        except Exception:  # noqa: BLE001 -- pros/cons still stand without it
            kept = []
    if not kept and not pros and not cons:
        return {**base, "available": False,
                "reason": "The local model's summary could not be matched to any review, "
                          "and no feature had a clear majority."}
    return {**base, "available": True, "reason": None,
            "summary": " ".join(k["text"] for k in kept) or None,
            "summary_sources": kept, "pros": pros, "cons": cons,
            "model": f"{MODEL_NAME} (local)"}
