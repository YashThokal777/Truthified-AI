"""
One-off script that wrote data/annotation/transcript_dev_set.csv from real
cached transcript passages, hand-labelled by reading each one against the
rules documented in src/intelligence/transcript_evidence.py (classify_passage,
detect_disclosure). Not part of any pipeline -- kept for provenance, so a
future maintainer can see exactly how each row was chosen rather than finding
an unexplained CSV. Re-running it does nothing new: data/youtube_transcript_
raw.jsonl has only 71 of 452 known videos fetched (as of 2026-09-04, up
from an earlier 40), so extending this dev set after a fuller fetch means
extending LABELS below by hand the same way, not regenerating this file
blindly.

Run: python -m src.eval.build_transcript_dev_set
"""

from pathlib import Path

from src.collect.youtube_transcript import load_raw_cache
from src.intelligence.transcript_evidence import segments_to_passages

OUT = Path(__file__).resolve().parents[2] / "data" / "annotation" / "transcript_dev_set.csv"

# (video_id, passage_index, expected_keep, expected_reason, expected_disclosure, note)
# expected_reason is only meaningful when expected_keep == 0.
# expected_disclosure is "none" | "paid" | "gifted" | "affiliate".
LABELS = [
    # --- KEEP: clean product opinion (aspect/experience regex fires) --------
    ("-3uvPJ27nQM", 1, 1, "", "none",
     "price + 'provided by TP link' -- also the disclosure true-negative below"),
    ("-5I3aQ15i1k", 0, 1, "", "none", ""),
    ("-Ca5D2ATgwI", 0, 1, "", "none", ""),
    ("07W44IdgLcg", 0, 1, "", "none", ""),
    ("0L22Y62Vxw4", 0, 1, "", "none", ""),
    ("0zMB2y31Cmg", 0, 1, "", "none", ""),
    ("0hdrZHba5Ls", 0, 1, "", "none", ""),
    ("41wExk73cT8", 0, 1, "", "none", ""),
    ("3iFm6vbxFCc", 1, 1, "", "none", ""),
    ("1FGkAHZ5Abc", 0, 1, "", "none", ""),
    ("3RmwVB0f5rg", 0, 1, "", "none", ""),

    # --- channel_plug: real self-promotion / outro passages -----------------
    ("07W44IdgLcg", 33, 0, "channel_plug", "none", ""),
    ("0hOtXFIUETw", 27, 0, "channel_plug", "none", ""),
    ("0hdrZHba5Ls", 25, 0, "channel_plug", "none", ""),
    ("2Hwta8hdTls", 1, 0, "channel_plug", "none", ""),
    ("2Hwta8hdTls", 74, 0, "channel_plug", "none", ""),
    ("3qUY3KxN89c", 22, 0, "channel_plug", "none", ""),
    ("3tCmUZBbBIE", 38, 0, "channel_plug", "none", ""),
    ("41wExk73cT8", 13, 0, "channel_plug", "none", ""),

    # --- RECALL GAP: real product content the classifier currently drops as
    # no_product_content, because it names no ABSA aspect and no _EXPERIENCE_RE
    # verb ("antenna", "throughput", "Mbps", "trust" are not in either list).
    # expected_keep=1 on purpose -- these rows are meant to fail against the
    # current classifier and be counted as false negatives by --validate.
    ("-3uvPJ27nQM", 3, 1, "", "none",
     "GAP: physical description (antenna) -- no aspect/experience match"),
    ("-3uvPJ27nQM", 12, 1, "", "none",
     "GAP: throughput benchmark narration -- the review's actual core content"),
    ("-3uvPJ27nQM", 17, 1, "", "none",
     "GAP: throughput numbers by zone -- same as above"),
    ("-5I3aQ15i1k", 2, 1, "", "none",
     "GAP: unboxing/build description -- no aspect/experience match"),
    ("-5I3aQ15i1k", 6, 1, "", "none",
     "GAP: usage + latency ('not really much delay') -- no aspect/experience match"),
    ("-Ca5D2ATgwI", 7, 1, "", "none",
     "GAP: physical design description (stands up, rubber feet)"),
    ("-Ca5D2ATgwI", 13, 1, "", "none",
     "GAP: reliability opinion ('I really trust Seagate...not infallible') -- "
     "'trust' is not in _EXPERIENCE_RE"),

    # --- genuine true negatives: no extractable product opinion -------------
    ("0e5hju_Jbxk", 0, 0, "no_product_content", "none",
     "garbled ASR, likely non-English source audio -- no coherent content at all"),
    ("0CBgQqWBTuE", 4, 0, "channel_plug", "none",
     "GAP (reason, not keep/drop): 'check description box / like my facebook "
     "page' is self-promotion but names neither 'this video' nor 'subscribe', "
     "so _VIDEO_ADDRESS_RE misses it and it's dropped as no_product_content "
     "instead of channel_plug -- still correctly dropped, wrong reason"),
]

# The one row synthesised rather than taken verbatim from one passage: the
# real sentence spans passage 1 and 2 of 2Me1Acf93zk, split by
# PASSAGE_TARGET_WORDS windowing. Concatenated here to test the regexes
# against the complete sentence, isolating that gap from the windowing one.
_MERGED_VIDEO_ID = "2Me1Acf93zk"
_MERGED_TEXT = (
    "put it down kind of hard the padding in here is just really thick and "
    "the fabric in here is nice and smooth too so there's no friction going "
    "against my computer as I put it in just a really nice design now this "
    "was sent to me so I could make this video and test it out and use it"
)
_MERGED_NOTE = (
    "GAP (both dimensions): real product opinion (padding/fabric/design) "
    "currently dropped as channel_plug because _VIDEO_ADDRESS_RE's bare "
    "'this video' match fires on 'so I could make this video', reused "
    "unmodified from a viewer-comment context where that phrase is reliably "
    "self-referential. AND: 'this was sent to me' is a real gifted-unit "
    "disclosure that _GIFTED_RE misses because it only matches active voice "
    "('sent ME this'), not passive ('sent to me'). Two independent, real "
    "gaps in one sentence."
)


def _product_id_for(raw: dict, video_id: str) -> str:
    for rec in raw.values():
        if rec.get("video_id") == video_id:
            return rec["product_id"]
    raise KeyError(f"{video_id} not found in the raw transcript cache")


def build_rows() -> list[dict]:
    raw = load_raw_cache()
    passages_by_video = {
        rec["video_id"]: segments_to_passages(rec["segments"])
        for rec in raw.values() if rec.get("status") == "ok"
    }

    rows = []
    for vid, idx, keep, reason, disclosure, note in LABELS:
        p = passages_by_video[vid][idx]
        rows.append({
            "video_id": vid, "product_id": _product_id_for(raw, vid), "start": p["start"],
            "text": p["text"], "expected_keep": keep, "expected_reason": reason,
            "expected_disclosure": disclosure, "note": note,
        })

    rows.append({
        "video_id": _MERGED_VIDEO_ID, "product_id": _product_id_for(raw, _MERGED_VIDEO_ID),
        "start": 13.08, "text": _MERGED_TEXT, "expected_keep": 1, "expected_reason": "",
        "expected_disclosure": "gifted", "note": _MERGED_NOTE,
    })
    return rows


def main() -> None:
    import csv

    rows = build_rows()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["video_id", "product_id", "start", "text",
                                          "expected_keep", "expected_reason",
                                          "expected_disclosure", "note"])
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows -> {OUT}")


if __name__ == "__main__":
    main()
