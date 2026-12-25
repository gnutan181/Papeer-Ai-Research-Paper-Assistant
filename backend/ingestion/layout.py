"""What is on a PDF page, and where, read with PyMuPDF in milliseconds.

Ingestion reads a mixed PDF in passes, the fastest first:

1. Text: blocks with their boxes and fonts, chunked by headings. Published
   first, so questions work within seconds.
2. Tables: ``find_tables`` turns ruled tables into Markdown, one chunk per
   table with its header. About 0.1 s a page, so it runs after the text.
   Captioned tables that are not ruled, or whose rows run together, are
   left to Docling on the ocr queue, which reads table structure properly.
3. Figures: images and vector drawings big enough to be charts or diagrams
   (logos and icons are filtered out by size). Each is cropped and described
   by a vision model on the vision queue.

Pages without a text layer go to OCR instead (docling_parser.ocr_pages).
Every chunk carries its type, page and box: answers cite it, and the PDF
viewer highlights it (backend/ingestion/highlight.py).
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Collection
from dataclasses import dataclass, field
from hashlib import sha256
from typing import Any

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.ingestion.docling_parser import table_to_markdown

CHUNK_SIZE = 1000  # characters, as for every other source
HEADING_RATIO = 1.15  # a heading's font is this much larger than the body's
MAX_HEADING_CHARS = 120
MIN_FIGURE_SIDE = 48.0  # points (2/3 inch); smaller images are logos and icons
MIN_FIGURE_SHARE = 0.015  # of the page area
MAX_FIGURE_SHARE = 0.9  # larger is a page background or a scan, not a figure
MAX_TEXT_IN_DRAWING = 600  # characters; a framed box of text is not a chart
CAPTION_GAP = 40.0  # points between a figure or table and its caption
MAX_TABLE_CHARS = 3000  # longer tables are split, each part with the header
CROP_MARGIN = 6.0

# "Figure 2: ...", "Fig. 3.", "Table 1:": a caption, not a sentence about one.
FIGURE_CAPTION = re.compile(
    r"^\s*(?:fig(?:ure)?|chart|graph|plot)\.?\s*(\d+[a-z]?)\s*[:.|]", re.IGNORECASE
)
TABLE_CAPTION = re.compile(r"^\s*table\s*(\d+[a-z]?)\s*[:.|]", re.IGNORECASE)
MESSY_TABLE = 0.25  # share of cells with merged lines: Docling reads it instead

Box = list[float]  # [left, top, right, bottom] in PDF points, origin top left

_splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=200)


@dataclass
class Block:
    text: str
    box: Box
    size: float  # the font size most of its characters use
    bold: bool
    lines: int
    horizontal: bool = True  # not a rotated stamp in the margin


@dataclass
class TextLayer:
    chunks: list[Document] = field(default_factory=list)
    figures: list[dict[str, Any]] = field(default_factory=list)  # waiting for vision
    pages: list[int] = field(default_factory=list)  # pages read, from 1


# ── Text ──────────────────────────────────────────────────────────────────────


def read_blocks(page: Any) -> list[Block]:
    """The page's text blocks in reading order, with their boxes and fonts."""
    blocks = []
    for raw in page.get_text("dict")["blocks"]:
        if raw.get("type") != 0:  # an image block
            continue
        sizes: Counter[float] = Counter()
        bold = total = 0
        lines = []
        horizontal = all(abs(line["dir"][1]) < 0.1 for line in raw["lines"])
        for line in raw["lines"]:
            text = "".join(span["text"] for span in line["spans"])
            if text.strip():
                lines.append(text.strip())
            for span in line["spans"]:
                count = len(span["text"].strip())
                sizes[round(span["size"], 1)] += count
                total += count
                if span["flags"] & 16 or "bold" in span["font"].lower():
                    bold += count
        if not lines or not total:
            continue
        blocks.append(
            Block(
                "\n".join(lines),
                [round(value, 1) for value in raw["bbox"]],
                sizes.most_common(1)[0][0],
                bold >= 0.8 * total,
                len(lines),
                horizontal,
            )
        )
    return blocks


def body_size(pages: list[list[Block]]) -> float:
    """The font size of most text: what headings are larger than."""
    sizes: Counter[float] = Counter()
    for blocks in pages:
        for block in blocks:
            sizes[block.size] += len(block.text)
    return sizes.most_common(1)[0][0] if sizes else 10.0


def is_heading(block: Block, body: float) -> bool:
    text = " ".join(block.text.split())
    if (
        not text
        or not block.horizontal
        or len(text) > MAX_HEADING_CHARS
        or block.lines > 3
        or FIGURE_CAPTION.match(text)
        or TABLE_CAPTION.match(text)
        or not any(character.isalpha() for character in text)
    ):
        return False
    larger = block.size >= body * HEADING_RATIO
    bold = block.bold and block.size >= body - 0.5 and not text.endswith((".", ",", ";"))
    return larger or bold


def _union(boxes: list[Box]) -> Box:
    return [
        min(box[0] for box in boxes),
        min(box[1] for box in boxes),
        max(box[2] for box in boxes),
        max(box[3] for box in boxes),
    ]


def _chunk(
    text: str,
    title: str,
    page: int,
    box: Box,
    kind: str,
    parent: str,
    section: str | None,
    **extra: Any,
) -> Document:
    location = f"page {page}" + (f", section {section}" if section else "")
    if kind != "text":
        location += f", {kind}"
    return Document(
        page_content=text,
        metadata={
            "title": title,
            "page_number": page,
            "content_type": kind,
            "bbox": box,
            "section_title": section,
            "parent_id": sha256(f"{title}:{page}:{kind}:{parent}".encode()).hexdigest(),
            "parent_content": parent,
            "contextual_content": f"Document: {title}\nLocation: {location}\n\n{text}",
            **extra,
        },
    )


def page_chunks(
    blocks: list[Block], page: int, title: str, body: float, section: str | None
) -> tuple[list[Document], str | None]:
    """Chunks of one page, cut at headings and kept under CHUNK_SIZE. Each
    names the section it is in (carried over from earlier pages) and covers
    the box of its blocks. Returns the section the page ends in."""
    page_text = "\n".join(block.text for block in blocks)
    chunks: list[Document] = []
    current: list[Block] = []
    current_section = section

    def flush() -> None:
        if not current:
            return
        text = "\n".join(block.text for block in current)
        box = _union([block.box for block in current])
        parts = _splitter.split_text(text) if len(text) > 1.5 * CHUNK_SIZE else [text]
        # Each block's own box too: a chunk can run from the foot of one column
        # to the top of the next, and the union would cover both columns.
        boxes = [block.box for block in current]
        chunks.extend(
            _chunk(part, title, page, box, "text", page_text, current_section, boxes=boxes)
            for part in parts
        )
        current.clear()

    for block in blocks:
        if is_heading(block, body):
            if any(not is_heading(other, body) for other in current):
                flush()
            current_section = " ".join(block.text.split())
        elif current and sum(len(b.text) for b in current) + len(block.text) > CHUNK_SIZE:
            flush()
        current.append(block)
    flush()
    return chunks, current_section


def read_text_layer(
    path: str, skip_pages: Collection[int], title: str, find_figures: bool
) -> TextLayer:
    """Text chunks of every page with a text layer, and the figures to describe."""
    import pymupdf

    layer = TextLayer()
    with pymupdf.open(path) as doc:
        pages = [
            (number, page, read_blocks(page))
            for number, page in enumerate(doc, start=1)
            if number not in skip_pages
        ]
        body = body_size([blocks for _, _, blocks in pages])
        section = None
        for number, page, blocks in pages:
            chunks, section = page_chunks(blocks, number, title, body, section)
            layer.chunks += chunks
            layer.pages.append(number)
            if find_figures:
                layer.figures += figure_regions(page, number, blocks)
    return layer


# ── Figures ───────────────────────────────────────────────────────────────────


def _area(box: Box) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def _overlap(a: Box, b: Box) -> float:
    """How much of ``a`` lies inside ``b``, from 0 to 1."""
    inner = [max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])]
    return _area(inner) / _area(a) if _area(a) else 0.0


def _caption(
    box: Box, blocks: list[Block], pattern: re.Pattern[str]
) -> tuple[str | None, str | None]:
    """The caption below a region (or above it), and the number it gives."""
    best: tuple[float, Block] | None = None
    for block in blocks:
        match = pattern.match(block.text)
        across = min(box[2], block.box[2]) - max(box[0], block.box[0])
        if not match or across <= 0:
            continue
        gap = block.box[1] - box[3] if block.box[1] >= box[3] - 2 else box[1] - block.box[3]
        if -2 <= gap <= CAPTION_GAP and (best is None or gap < best[0]):
            best = (gap, block)
    if best is None:
        return None, None
    text = " ".join(best[1].text.split())
    return text, pattern.match(text).group(1)


def is_figure_size(box: Box, page_area: float) -> bool:
    width, height = box[2] - box[0], box[3] - box[1]
    if width < MIN_FIGURE_SIDE or height < MIN_FIGURE_SIDE:
        return False
    share = width * height / page_area
    return MIN_FIGURE_SHARE <= share <= MAX_FIGURE_SHARE and max(width, height) / min(
        width, height
    ) <= 12


def figure_regions(page: Any, number: int, blocks: list[Block]) -> list[dict[str, Any]]:
    """Images and vector drawings big enough to be charts or diagrams."""
    page_area = page.rect.width * page.rect.height
    found: list[tuple[Box, str]] = []
    for info in page.get_image_info():
        found.append(([round(v, 1) for v in info["bbox"]], "image"))
    for rect in page.cluster_drawings():
        box = [round(v, 1) for v in rect]
        inside = sum(len(b.text) for b in blocks if _overlap(b.box, box) > 0.8)
        if inside <= MAX_TEXT_IN_DRAWING:
            found.append((box, "drawing"))
    # Parts of one figure (an image with drawn labels) become one region.
    merged: list[tuple[Box, str]] = []
    for box, kind in sorted(found, key=lambda item: -_area(item[0])):
        for index, (other, other_kind) in enumerate(merged):
            if _overlap(box, other) > 0.3 or _overlap(other, box) > 0.3:
                merged[index] = (_union([box, other]), "image" if "image" in (kind, other_kind) else kind)
                break
        else:
            merged.append((box, kind))
    figures = []
    for box, kind in merged:
        if not is_figure_size(box, page_area):
            continue
        caption, figure_number = _caption(box, blocks, FIGURE_CAPTION)
        figures.append(
            {"page": number, "box": box, "kind": kind, "caption": caption, "number": figure_number}
        )
    return figures


def crop(page: Any, box: Box, dpi: int = 150) -> bytes:
    """A PNG of one region of a page, with a small margin."""
    import pymupdf

    rect = pymupdf.Rect(
        box[0] - CROP_MARGIN, box[1] - CROP_MARGIN, box[2] + CROP_MARGIN, box[3] + CROP_MARGIN
    ) & page.rect
    return page.get_pixmap(clip=rect, dpi=dpi).tobytes("png")


def figure_chunk(figure: dict[str, Any], analysis: Any, title: str) -> Document:
    """A chunk from a vision model's reading of a figure."""
    kind = {"chart": "chart", "table_image": "table"}.get(analysis.asset_type, "image")
    lines = [f"{'Table' if kind == 'table' else 'Figure'} on page {figure['page']} ({analysis.asset_type})."]
    if figure.get("caption"):
        lines.append(f"Caption: {figure['caption']}")
    lines.append(f"Summary: {analysis.summary}")
    for label, values in (
        ("Visible text", analysis.visible_text),
        ("Axes", analysis.axes),
        ("Legend", analysis.legend_items),
        ("Values", analysis.visible_values),
        ("Trends", analysis.trends),
        ("Relationships", analysis.relationships),
    ):
        if values:
            lines.append(f"{label}: {'; '.join(values)}")
    if analysis.conclusion:
        lines.append(f"Conclusion: {analysis.conclusion}")
    if analysis.uncertainties:
        lines.append(f"Uncertain: {'; '.join(analysis.uncertainties)}")
    text = "\n".join(lines)
    number = {"figure_number": figure["number"]} if figure.get("number") else {}
    return _chunk(text, title, figure["page"], figure["box"], kind, text, None, **number)


# ── Tables ────────────────────────────────────────────────────────────────────


def _markdown(table: Any) -> str:
    """The table's own cells, first row as header. (PyMuPDF's to_markdown may
    take the caption above a table for its header.)"""
    rows = [[" ".join((cell or "").split()) for cell in row] for row in table.extract()]
    rows = [row for row in rows if any(row)]
    return table_to_markdown(rows[0], rows[1:]).strip() if len(rows) > 1 else ""


def _messy(table: Any) -> bool:
    """Rows without rules between them come out as one cell of many lines."""
    cells = [cell for row in table.extract() for cell in row if cell]
    return bool(cells) and sum("\n" in cell for cell in cells) / len(cells) > MESSY_TABLE


@dataclass
class PageTables:
    tables: list[dict[str, Any]] = field(default_factory=list)  # ready to publish
    boxes: list[Box] = field(default_factory=list)  # every table found, clean or not
    needs_docling: bool = False  # a captioned table PyMuPDF could not read well


def find_tables(page: Any, number: int) -> PageTables:
    """Ruled tables on a text page, as Markdown with their box and caption.
    Says when Docling should read the page's tables instead."""
    blocks = read_blocks(page)
    found = PageTables()
    captions = [block for block in blocks if TABLE_CAPTION.match(block.text)]
    figure_page = any(FIGURE_CAPTION.match(block.text) for block in blocks)
    read: list[Block] = []  # captions of the tables published
    for table in page.find_tables().tables:
        box = [round(v, 1) for v in table.bbox]
        if _caption(box, blocks, FIGURE_CAPTION)[0]:
            continue  # lines of a drawing, captioned as a figure
        if figure_page and not _caption(box, blocks, TABLE_CAPTION)[0]:
            continue  # a grid without a table caption, next to a figure: part of it
        if table.row_count < 2 or table.col_count < 2:
            continue
        found.boxes.append(box)
        caption, table_number = _caption(box, blocks, TABLE_CAPTION)
        markdown = _markdown(table)
        if not markdown or _messy(table) or (
            caption is None and (table.row_count < 3 or table.col_count < 3)
        ):
            continue
        found.tables.append(
            {"page": number, "box": box, "markdown": markdown, "caption": caption, "number": table_number}
        )
        read += [block for block in captions if " ".join(block.text.split()) == caption]
    found.needs_docling = any(block not in read for block in captions)
    return found


def docling_table(table: dict[str, Any]) -> dict[str, Any]:
    """A table Docling read: its caption is the Markdown's first line."""
    match = TABLE_CAPTION.match(table["markdown"])
    return {**table, "caption": None, "number": match.group(1) if match else None}


def table_chunks(table: dict[str, Any], title: str) -> list[Document]:
    """One chunk per table, starting with its header. A long table is split,
    and every part repeats the header, so each part reads on its own."""
    lines = table["markdown"].splitlines()
    header, rows = lines[:2], lines[2:]
    parts: list[list[str]] = [[]]
    for row in rows:
        if parts[-1] and len("\n".join(header + parts[-1] + [row])) > MAX_TABLE_CHARS:
            parts.append([])
        parts[-1].append(row)
    name = f"Table {table['number']}" if table.get("number") else "Table"
    chunks = []
    for index, part in enumerate(parts, start=1):
        heading = f"{name} on page {table['page']}"
        if len(parts) > 1:
            heading += f" (part {index} of {len(parts)})"
        if table.get("caption"):
            heading += f". {table['caption']}"
        text = f"{heading}\n\n" + "\n".join(header + part)
        number = {"table_number": table["number"]} if table.get("number") else {}
        chunks.append(_chunk(text, title, table["page"], table["box"], "table", text, None, **number))
    return chunks


def drop_covered(figures: list[dict[str, Any]], tables: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """A ruled table is also a cluster of drawings: it is not a figure."""
    return [
        figure
        for figure in figures
        if not any(
            table["page"] == figure["page"] and _overlap(figure["box"], table["box"]) > 0.5
            for table in tables
        )
    ]
