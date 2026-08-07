"""
Read an annotation sheet whether it comes back as .csv or .xlsx.

WHY THIS EXISTS
    The sheets go out as CSV. Annotators open them in Excel and send back
    .xlsx, which is what happened with B and C. The obvious fix -- convert once
    to CSV and carry on -- creates a silent failure mode this project has been
    bitten by repeatedly: the converted copy goes stale the moment anyone
    re-opens the original, and the analysis then reports ratings nobody gave
    while looking completely normal.

    So the loader reads the real file instead. No conversion step to forget, no
    second copy to drift.

WHY NOT openpyxl
    It is not installed, and .xlsx is a zip of XML -- roughly forty lines to
    read the parts we need. The same argument language.py and matcher.py make:
    a dependency earns its place by doing something hard, and this is not hard.
    pandas IS installed but delegates .xlsx to openpyxl, so it does not help.

WHAT IT DOES NOT DO
    Formulas, multiple sheets, dates, styling. Annotation sheets are a header
    row and text cells. If a sheet ever needs more than that, install openpyxl
    rather than growing this.
"""

from __future__ import annotations

import csv
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Optional

_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_COL_RE = re.compile(r"([A-Z]+)")


def _col_index(ref: str) -> Optional[int]:
    """'C7' -> 2. Column letters are base-26 with no zero digit."""
    m = _COL_RE.match(ref or "")
    if not m:
        return None
    n = 0
    for ch in m.group(1):
        n = n * 26 + (ord(ch) - 64)
    return n - 1


def read_xlsx_rows(path: Path) -> list[list[str]]:
    """Rows of cell strings from the first worksheet."""
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        shared: list[str] = []
        if "xl/sharedStrings.xml" in names:
            root = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in root.findall(f"{_NS}si"):
                shared.append("".join(t.text or "" for t in si.iter(f"{_NS}t")))
        sheet_part = next((n for n in names
                           if n.startswith("xl/worksheets/") and n.endswith(".xml")), None)
        if sheet_part is None:
            return []
        sheet = ET.fromstring(z.read(sheet_part))

    rows: list[list[str]] = []
    for row in sheet.iter(f"{_NS}row"):
        cells: dict[int, str] = {}
        for c in row.findall(f"{_NS}c"):
            idx = _col_index(c.get("r", ""))
            if idx is None:
                continue
            kind = c.get("t")
            if kind == "inlineStr":
                is_el = c.find(f"{_NS}is")
                val = "".join(x.text or "" for x in is_el.iter(f"{_NS}t")) if is_el is not None else ""
            else:
                v = c.find(f"{_NS}v")
                val = (v.text or "") if v is not None else ""
                # Shared-string cells hold an INDEX, not the text. Reading it as
                # the value would silently turn every justification into a number.
                if kind == "s" and val != "":
                    try:
                        val = shared[int(val)]
                    except (ValueError, IndexError):
                        val = ""
            cells[idx] = val
        width = max(cells) + 1 if cells else 0
        rows.append([cells.get(i, "") for i in range(width)])
    return rows


def _rows_to_dicts(rows: list[list[str]]) -> list[dict]:
    if not rows:
        return []
    header = [str(h).strip() for h in rows[0]]
    out = []
    for r in rows[1:]:
        if not any(str(x).strip() for x in r):
            continue  # trailing blank rows Excel likes to add
        padded = list(r) + [""] * (len(header) - len(r))
        out.append({h: (padded[i] if i < len(padded) else "")
                    for i, h in enumerate(header) if h})
    return out


def find_sheet(directory: Path, stem: str) -> Optional[Path]:
    """
    The annotator's sheet, whichever format came back.

    .csv wins when both exist, because that is the file the pipeline wrote and
    a stray .xlsx export sitting beside it is more likely a copy than the
    source of truth. Ambiguity is reported by `sheet_conflicts`, not resolved
    silently.
    """
    for ext in (".csv", ".xlsx"):
        p = directory / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def sheet_conflicts(directory: Path, stems) -> list[str]:
    """Stems that exist as BOTH .csv and .xlsx -- one of them is stale."""
    return [s for s in stems
            if (directory / f"{s}.csv").exists() and (directory / f"{s}.xlsx").exists()]


def read_sheet(path: Path) -> list[dict]:
    """Rows as dicts from a .csv or .xlsx annotation sheet."""
    if path.suffix.lower() == ".xlsx":
        return _rows_to_dicts(read_xlsx_rows(path))
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))
