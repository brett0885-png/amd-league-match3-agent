"""Per-format document parsers for the Match 3 corpus.

Every parser returns a list of chunk strings for one file. Design rules
from the official brief:

- EVERY listed type holds graded answers; skipping a format silently
  loses those questions.
- A file that cannot be read (permissions, encryption, unknown type,
  parser failure) must be RECORDED and SKIPPED, never raised — one bad
  file must not cost the rest of the corpus.
- .py files are read as TEXT (they are documents here: the answer may
  be a constant). They are never imported or executed.
- Images (.png/.jpg) yield no text chunks in this module; they are
  reported as vision-pending and filled at index time by the vision
  extractor (container path) so their content becomes searchable text
  passages sourced to the image file.

Chunking is format-aware: spreadsheet/CSV rows are facts, so a row is a
chunk; prose is chunked by paragraph groups (~700 chars, as in Match 4);
logs are chunked in line blocks with the timestamped event lines intact.
"""
from __future__ import annotations

import csv
import io
import os
import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

CHUNK_CHARS = 700

TEXT_EXTS = {".txt", ".log", ".py", ".md"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg"}


def _prose_chunks(text: str) -> list[str]:
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if not paras:
        paras = [ln.strip() for ln in text.splitlines() if ln.strip()]
    chunks, cur = [], ""
    for p in paras:
        p = re.sub(r"[ \t]+", " ", p)
        if len(cur) + len(p) + 1 > CHUNK_CHARS and cur:
            chunks.append(cur)
            cur = p
        else:
            cur = f"{cur}\n{p}" if cur else p
    if cur:
        chunks.append(cur)
    return chunks


def _parse_text(path: Path) -> list[str]:
    raw = path.read_bytes()
    text = raw.decode("utf-8", errors="replace")
    if path.suffix.lower() == ".log":
        lines = [ln for ln in text.splitlines() if ln.strip()]
        chunks, cur = [], ""
        for ln in lines:
            if len(cur) + len(ln) + 1 > CHUNK_CHARS and cur:
                chunks.append(cur)
                cur = ln
            else:
                cur = f"{cur}\n{ln}" if cur else ln
        if cur:
            chunks.append(cur)
        return chunks
    return _prose_chunks(text)


def _parse_csv(path: Path) -> list[str]:
    text = path.read_bytes().decode("utf-8", errors="replace")
    rows = list(csv.reader(io.StringIO(text)))
    if not rows:
        return []
    header = [h.strip() for h in rows[0]]
    chunks = []
    for row in rows[1:]:
        if not any(c.strip() for c in row):
            continue
        pairs = "; ".join(
            f"{header[i] if i < len(header) else f'col{i+1}'}={c.strip()}"
            for i, c in enumerate(row)
        )
        chunks.append(f"CSV row ({', '.join(header)}): {pairs}")
    return chunks


def _parse_pdf(path: Path) -> list[str]:
    from pypdf import PdfReader  # vendored locally; pinned in the image

    reader = PdfReader(str(path))
    if reader.is_encrypted:
        raise ValueError("encrypted PDF (no password available)")
    chunks = []
    for page in reader.pages:
        text = page.extract_text() or ""
        chunks.extend(_prose_chunks(text))
    return chunks


_NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}


def _parse_docx(path: Path) -> list[str]:
    with zipfile.ZipFile(path) as zf:
        xml = zf.read("word/document.xml")
    root = ET.fromstring(xml)
    blocks: list[str] = []
    for elem in root.iter():
        if elem.tag == f"{{{_NS['w']}}}p":
            text = "".join(
                t.text or "" for t in elem.iter(f"{{{_NS['w']}}}t"))
            if text.strip():
                blocks.append(text.strip())
        elif elem.tag == f"{{{_NS['w']}}}tr":
            cells = []
            for tc in elem.iter(f"{{{_NS['w']}}}tc"):
                cell = "".join(
                    t.text or "" for t in tc.iter(f"{{{_NS['w']}}}t"))
                cells.append(cell.strip())
            if any(cells):
                blocks.append(" | ".join(cells))
    return _prose_chunks("\n\n".join(blocks))


def _parse_xlsx(path: Path) -> list[str]:
    with zipfile.ZipFile(path) as zf:
        names = set(zf.namelist())
        shared: list[str] = []
        if "xl/sharedStrings.xml" in names:
            sroot = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
            for si in sroot.findall("m:si", ns):
                shared.append("".join(
                    t.text or "" for t in si.iter(
                        "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t")))
        else:
            ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
        chunks = []
        sheet_names = sorted(
            n for n in names
            if re.match(r"xl/worksheets/sheet\d+\.xml$", n))
        for sheet in sheet_names:
            sroot = ET.fromstring(zf.read(sheet))
            rows = []
            for row in sroot.iter(
                    "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}row"):
                vals = []
                for c in row.iter(
                        "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}c"):
                    t = c.get("t")
                    v = c.find(
                        "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}v")
                    is_elem = c.find(
                        "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}is")
                    if t == "s" and v is not None:
                        idx = int(v.text)
                        vals.append(shared[idx] if idx < len(shared) else "")
                    elif is_elem is not None:
                        vals.append("".join(
                            x.text or "" for x in is_elem.iter(
                                "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t")))
                    elif v is not None:
                        vals.append(v.text or "")
                    else:
                        vals.append("")
                if any(x.strip() for x in vals):
                    rows.append(vals)
            if not rows:
                continue
            header = rows[0]
            label = os.path.basename(sheet).replace(".xml", "")
            for vals in rows[1:]:
                pairs = "; ".join(
                    f"{header[i] if i < len(header) and header[i] else f'col{i+1}'}={vals[i]}"
                    for i in range(len(vals)))
                chunks.append(f"Spreadsheet {label} row: {pairs}")
            if len(rows) == 1:
                chunks.append(
                    f"Spreadsheet {label}: " + " | ".join(rows[0]))
    return chunks


PARSERS = {
    ".pdf": _parse_pdf,
    ".docx": _parse_docx,
    ".xlsx": _parse_xlsx,
    ".csv": _parse_csv,
}


def extract_chunks(path: Path) -> list[str]:
    """Chunks for one file. Raises on unreadable/unparseable files —
    the caller (indexer) catches per file and keeps walking."""
    ext = path.suffix.lower()
    if ext in TEXT_EXTS:
        return _parse_text(path)
    if ext in PARSERS:
        return PARSERS[ext](path)
    raise ValueError(f"no parser for extension {ext!r}")
