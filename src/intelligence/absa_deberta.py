"""
A dedicated, aspect-conditioned ABSA model: yangheng/deberta-v3-base-absa-v1.1.

WHY THIS EXISTS
    absa.py's baseline (and absa_model.py's fine-tuned variant) are
    sentence-level sentiment models fed one CLAUSE at a time -- the aspect
    itself is never an input, only a regex clause cut around it. When the cut
    fails ("great screen, awful battery" has no contrastive conjunction), both
    aspects inherit one polarity. That is the measured mixed-polarity ceiling
    (0.5385 baseline, 0.6026 fine-tuned).

    This model takes the aspect as a SECOND SEQUENCE -- (sentence, aspect) --
    so attention can tie "awful" to "battery" rather than scoring the clause.
    No clause splitting is needed at all.

TRAINING DATA, AND WHAT IT MEANS FOR EVALUATION
    The model card states it was trained on SemEval-2014/2016, MAMS and more,
    with "the standard test sets excluded". So:
      * absa_model.py's held-out split is carved from SemEval-2014 TRAIN --
        this model has seen those sentences. Scoring it there is leakage.
      * The official SemEval-2014 laptop test gold (Laptops_Test_Gold.xml.seg,
        from PyABSA's ABSADatasets) is the clean comparison, and is the one src/eval/e22_absa_deberta.py reports
        as the result of record.

LOCAL COPY
    Weights live in data/models/deberta_absa (downloaded once from the Hub;
    the network here is unreliable, so nothing loads from the Hub at runtime).
    A missing or partial copy returns None and absa.py degrades to the
    baseline -- a missing artifact costs a feature, not the pipeline.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

MODEL_ID = "yangheng/deberta-v3-base-absa-v1.1"
MODEL_DIR = Path(__file__).resolve().parents[2] / "data" / "models" / "deberta_absa"
MAX_LENGTH = 256


def load_deberta(directory: Optional[Path] = None):
    """(model, tokenizer) from the local copy, or None -- never raises."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    directory = directory or MODEL_DIR
    if not (directory / "config.json").exists():
        return None
    try:
        tokenizer = AutoTokenizer.from_pretrained(directory)
        model = AutoModelForSequenceClassification.from_pretrained(directory)
    except Exception:  # noqa: BLE001 -- a partial download must not crash the pipeline
        return None
    return model, tokenizer


def make_pair_analyse(model, tokenizer, batch_size: int = 16):
    """
    `analyse(list[(text, aspect)]) -> list[{"scores": {...}}]`, scores keyed by
    absa.SCORABLE (positive/negative/neutral). Tagged `pairwise = True` so
    absa.polarities_for_unit knows to pass (sentence, aspect) pairs rather
    than cut clauses.
    """
    import torch

    model.eval()
    id2label = {int(i): str(l).lower() for i, l in model.config.id2label.items()}

    def analyse(pairs: Sequence[tuple[str, str]]) -> list[dict]:
        out = []
        with torch.no_grad():
            for i in range(0, len(pairs), batch_size):
                chunk = pairs[i:i + batch_size]
                enc = tokenizer([t for t, _ in chunk], [a for _, a in chunk],
                                truncation="only_first", max_length=MAX_LENGTH,
                                padding=True, return_tensors="pt")
                probs = torch.softmax(model(**enc).logits, dim=-1)
                for row in probs:
                    out.append({"scores": {id2label[j]: float(row[j])
                                           for j in range(row.shape[0])}})
        return out

    analyse.pairwise = True
    return analyse
