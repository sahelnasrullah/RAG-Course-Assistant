"""PDF -> sections -> chunks -> embeddings -> Chroma.

Chunking strategy: split the PDF at headings (bold lines larger than the body
font), so each chunk belongs to one section such as "Assessment and grading".
Long sections are split further on paragraph boundaries with overlap.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import NamedTuple

import pymupdf

from . import config


@dataclass
class Chunk:
    id: str
    text: str
    source: str
    section: str
    page: int  # 1-based


# ---------------------------------------------------------------- parsing
def _is_bold(span: dict) -> bool:
    return bool(span["flags"] & 16) or "bold" in span["font"].lower()


class Line(NamedTuple):
    page: int    # 1-based
    text: str
    size: float  # largest font size on the line
    bold: bool   # every span is bold
    block: tuple  # (page, block_no): lines of one wrapped heading share a block


GRADE_SCALE = {"AF": "A-F", "GU": "G-U"}  # the hyphen is missing in syllabi printed from bth.se


def _table_rows(page: pymupdf.Page, table) -> list[str]:
    """Turn a table into one text line per data row that repeats the column headers.

    "Code | Module | Credit | Grade" + "2520 | Course Project | 3 credits | G-U"
    becomes "Code: 2520 | Module: Course Project | Credit: 3 credits | Grade: G-U".
    Cell text is read through the cell bounding boxes, so words keep their spaces
    and cells that wrap over several lines stay in one row.
    """
    grid = []
    for row in table.rows:
        cells = []
        for bbox in row.cells:
            text = " ".join(page.get_text("text", clip=pymupdf.Rect(bbox)).split()) if bbox else ""
            cells.append(GRADE_SCALE.get(text, text))
        if any(cells):
            grid.append(cells)
    if len(grid) < 2:
        return [" | ".join(r) for r in grid]
    header, body = grid[0], grid[1:]
    if not all(header):  # no usable header row: keep the plain cells
        return [" | ".join(r) for r in grid]
    return [" | ".join(f"{h}: {c}" for h, c in zip(header, r) if c) for r in body]


def _lines(doc: pymupdf.Document):
    """Yield a Line for every text line in the doc.

    Every table is replaced by one line per row ("Header: value | Header: value"),
    so a table row stays together in a single chunk line.
    """
    for page in doc:
        tables = page.find_tables().tables
        # find_tables() can report a bbox smaller than its cells, so test against the cells.
        cells = [[pymupdf.Rect(c) for r in t.rows for c in r.cells if c] for t in tables]
        emitted: set[int] = set()
        pno = page.number + 1

        for b_no, block in enumerate(page.get_text("dict")["blocks"]):
            for line in block.get("lines", []):
                spans = [s for s in line["spans"] if s["text"].strip()]
                if not spans:
                    continue
                text = "".join(s["text"] for s in line["spans"]).strip()
                size = max(s["size"] for s in spans)
                bold = all(_is_bold(s) for s in spans)
                bbox = pymupdf.Rect(line["bbox"])
                centre = pymupdf.Point((bbox.x0 + bbox.x1) / 2, (bbox.y0 + bbox.y1) / 2)
                t_idx = next((i for i, rs in enumerate(cells) if any(centre in r for r in rs)), None)
                if t_idx is None:
                    yield Line(pno, text, size, bold, (pno, b_no))
                elif t_idx not in emitted:
                    emitted.add(t_idx)  # emit the whole table where its first line appears
                    for r_no, row in enumerate(_table_rows(page, tables[t_idx])):
                        yield Line(pno, row, size, False, (pno, "table", t_idx, r_no))


PAGE_NO = re.compile(r"^(page\s*)?\d+\s*(\(\d+\)|/\s*\d+|of\s+\d+)?$", re.I)
TOC_LINE = re.compile(r"\.{5,}\s*\d*\s*$")  # "Introduction ........ 3"
TOC_TITLE = re.compile(r"^ta\w* of contents$", re.I)  # also matches the "Tabel" typo
# Footer of syllabi printed from bth.se: "DV2618 - Applied Artificial Intelligence - Blekinge Institute of Technology"
# Browser print artefacts: truncated title "... - Blekinge Institut...", source URL, print timestamp.
SYLLABUS_FOOTER = re.compile(
    r"^(.+ - Blekinge Inst.*"
    r"|https?://\S*\.\.\.|https?://bth\.azure-api\.net\S*"
    r"|\d{1,2}/\d{1,2}/\d{2,4}, \d{1,2}:\d{2}( [AP]M)?)$"
)
# Heading of a syllabus without bold fonts: "4. Learning outcomes", "4.2. Competence and skills"
NUMBERED_HEADING = re.compile(r"^(\d+(?:\.\d+)*)\.?\s+([A-Z].*)$")


def _boilerplate(lines: list[Line], n_pages: int) -> set[str]:
    """Lines repeated on most pages are running headers/footers."""
    if n_pages < 3:
        return set()
    pages_per_line: dict[str, set[int]] = {}
    for ln in lines:
        pages_per_line.setdefault(ln.text, set()).add(ln.page)
    return {t for t, pages in pages_per_line.items() if len(pages) >= n_pages / 2}


def parse_sections(pdf_path: Path) -> list[dict]:
    """Split a PDF into [{section, page, text}] using bold headings."""
    doc = pymupdf.open(pdf_path)
    lines = list(_lines(doc))
    if not lines:
        return []

    repeated = _boilerplate(lines, len(doc))
    lines = [
        ln for ln in lines
        if ln.text not in repeated
        and not PAGE_NO.match(ln.text)
        and not TOC_LINE.search(ln.text)
        and not SYLLABUS_FOOTER.match(ln.text)
    ]

    # Most common font size = body text.
    body_size = Counter(round(ln.size, 1) for ln in lines).most_common(1)[0][0]

    sections = _split_sections(lines, body_size, numbered=False)
    if len(sections) < 3:
        # No bold headings (e.g. syllabi printed from bth.se): fall back to numbered headings.
        sections = _split_sections(lines, body_size, numbered=True)

    return [
        {"section": s["section"], "page": s["page"], "text": "\n".join(s["lines"])}
        for s in sections
        if not TOC_TITLE.match(s["section"])
    ]


def _split_sections(lines: list[Line], body_size: float, numbered: bool) -> list[dict]:
    """Group lines under headings.

    numbered=False: a heading is a short bold line (the layout of the DV2658 syllabus
    and the regulations). numbered=True: a heading is a short line that starts with a
    section number such as "4. Learning outcomes" or "4.2 Competence and skills".
    """
    sections, current = [], {"section": "Header", "page": 1, "lines": []}
    parent = None
    prev_block = None  # block of the previous line if it was a heading
    for page, text, size, bold, block in lines:
        if numbered:
            m = NUMBERED_HEADING.match(text)
            is_heading = bool(m) and len(text) < 100 and not text.endswith((".", ",", ":", ";"))
        else:
            # A heading is a short, fully bold line at least as large as body text.
            # Bold "Label:" lines (e.g. "Course code:") are field labels, not headings.
            is_heading = (
                bold and size >= body_size - 0.1 and len(text) < 100 and not text.endswith(":")
            )
        if is_heading:
            title = re.sub(r"\s+", " ", text)
            if numbered:
                number, rest = m.group(1), m.group(2)
                if "." in number:  # "3.1 Objective" belongs to the last top-level heading
                    name = f"{parent} > {number} {rest}" if parent else f"{number} {rest}"
                else:  # "3. Objective and content" -> "Objective and content"
                    parent, name = rest, rest
                if current["lines"]:
                    sections.append(current)
            else:
                if block == prev_block and not current["lines"]:
                    # Heading wrapped onto a second line: glue it to the previous one.
                    title = f"{current['section'].split(' > ')[-1]} {title}"
                    if parent and current["section"] == parent:
                        parent = None
                elif current["lines"]:
                    sections.append(current)
                # "3.1. Objective" is a subsection of the last unnumbered heading.
                if re.match(r"^\d+(\.\d+)*\.?\s", title) and parent:
                    name = f"{parent} > {title}"
                else:
                    parent, name = title, title
            current = {"section": name, "page": page, "lines": []}
        else:
            current["lines"].append(text)
        prev_block = block if is_heading else None
    if current["lines"]:
        sections.append(current)
    return sections


# ---------------------------------------------------------------- chunking
def split_text(text: str, size: int, overlap: int) -> list[str]:
    """Greedy split on line boundaries, carrying `overlap` chars to the next piece."""
    if len(text) <= size:
        return [text]
    pieces, buf = [], ""
    for line in text.split("\n"):
        if buf and len(buf) + len(line) + 1 > size:
            pieces.append(buf)
            buf = buf[-overlap:] if overlap else ""
        buf = f"{buf}\n{line}" if buf else line
    if buf.strip():
        pieces.append(buf)
    return pieces



def _document_label(pdf_path: Path, sections: list[dict]) -> str:
    """Use the official course identity from the syllabus header."""

    header = next(
        (s["text"] for s in sections if s["section"] == "Header"),
        "",
    )

    lines = [
        line.strip()
        for line in header.splitlines()
        if line.strip()
    ]

    # Regulations do not have a course code or course name.
    if "COURSE SYLLABUS" not in lines:
        if re.match(r"^[A-Z]{2}\d{4}", pdf_path.stem):
            raise ValueError(
                f"Missing syllabus header in {pdf_path.name}"
            )

        return pdf_path.stem.replace("_", " ")

    # The English course name follows the syllabus heading.
    title_index = lines.index("COURSE SYLLABUS") + 1

    # Extract the official course code.
    code = re.search(
        r"^Course code:\s*([A-Z]{2}\d{4})\b",
        header,
        re.MULTILINE,
    )

    if not code or title_index >= len(lines):
        raise ValueError(
            f"Missing course code or name in {pdf_path.name}"
        )

    return f"{code.group(1)} {lines[title_index]}"


def chunk_pdf(pdf_path: Path) -> list[Chunk]:
    sections = parse_sections(pdf_path)
    doc_label = _document_label(pdf_path, sections)

    chunks = []

    for s_idx, sec in enumerate(sections):
        for p_idx, piece in enumerate(
            split_text(
                sec["text"],
                config.CHUNK_SIZE,
                config.CHUNK_OVERLAP,
            )
        ):
            chunks.append(
                Chunk(
                    id=f"{pdf_path.stem}:{s_idx}:{p_idx}",
                    text=f"[{doc_label} | {sec['section']}]\n{piece}",
                    source=pdf_path.name,
                    section=sec["section"],
                    page=sec["page"],
                )
            )

    return chunks



# ---------------------------------------------------------------- indexing
def build_index(data_dir: Path = config.DATA_DIR, index_dir: Path = config.INDEX_DIR):
    import chromadb
    from sentence_transformers import SentenceTransformer

    pdfs = sorted(data_dir.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"No PDFs found in {data_dir}")

    chunks = [c for pdf in pdfs for c in chunk_pdf(pdf)]
    print(f"{len(pdfs)} PDF(s) -> {len(chunks)} chunks")

    model = SentenceTransformer(config.EMBED_MODEL)
    embeddings = model.encode(
        [config.DOC_PREFIX + c.text for c in chunks], normalize_embeddings=True, show_progress_bar=True
    )

    index_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(index_dir))
    try:
        client.delete_collection(config.COLLECTION)  # full rebuild each time
    except Exception:
        pass
    col = client.create_collection(config.COLLECTION, metadata={"hnsw:space": "cosine"})
    col.add(
        ids=[c.id for c in chunks],
        documents=[c.text for c in chunks],
        embeddings=embeddings.tolist(),
        metadatas=[{"source": c.source, "section": c.section, "page": c.page} for c in chunks],
    )

    # Plain copy of the chunks for BM25 and for inspection.
    (index_dir / "chunks.json").write_text(
        json.dumps([asdict(c) for c in chunks], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Index written to {index_dir}")
    return chunks
