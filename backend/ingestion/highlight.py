"""Chunks highlighted in the PDF itself, for the browser's own PDF viewer.

The marks are PDF annotations with their own appearance, so every viewer
(Chrome, Edge, Firefox, Acrobat) draws them, and the file stays the original
otherwise. A chunk is marked by the boxes stored with it; a chunk without
boxes (an older upload, an ArXiv paper) is found on its page by its words.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

# Fill colours, by chunk type. Neighbouring text chunks alternate, so the
# reader sees where one ends and the next begins.
TEXT_COLOURS = ((1.0, 0.86, 0.3), (0.55, 0.78, 1.0))
TYPE_COLOURS = {"table": (1.0, 0.62, 0.25), "chart": (0.75, 0.6, 1.0), "image": (0.75, 0.6, 1.0)}
FOCUS = (1.0, 0.85, 0.0)  # the passage an answer used, or the chosen chunk
QUOTE_WORDS = 6  # words searched at a time when a passage has no boxes
QUOTE_STEP = 3  # windows overlap, so a formula or a hyphen loses few words
MAX_QUOTE_SEARCHES = 60

Box = list[float]


@dataclass
class Mark:
    """One region to highlight: a chunk, or the passage an answer cited."""

    page: int  # from 1
    boxes: list[Box]
    kind: str = "text"
    label: str | None = None  # "#12"
    note: str | None = None  # shown when the mark is pointed at
    quote: str | None = None  # find these words when there are no boxes
    focus: bool = False


def _valid(box: Any) -> bool:
    return (
        isinstance(box, list)
        and len(box) == 4
        and all(isinstance(v, int | float) and not isinstance(v, bool) for v in box)
        and box[2] > box[0]
        and box[3] > box[1]
    )


def find_quote(page: Any, quote: str) -> list[Any]:
    """Rectangles of a passage's words on a page, searched a few words at a
    time: the passage may be cut short, or break across lines and columns."""
    words = quote.replace("…", " ").split()
    found: list[Any] = []
    searches = 0
    for start in range(0, max(len(words) - QUOTE_STEP, 1), QUOTE_STEP):
        if searches >= MAX_QUOTE_SEARCHES:
            break
        piece = " ".join(words[start : start + QUOTE_WORDS])
        if len(piece) < 12:
            continue
        searches += 1
        found += page.search_for(piece)
    return found


def _lines(rects: list[Any]) -> list[Any]:
    """Pieces of one line, side by side, become one rectangle."""
    merged: list[Any] = []
    for rect in sorted(rects, key=lambda r: (round(r.y0), r.x0)):
        last = merged[-1] if merged else None
        if (
            last is not None
            and abs(last.y0 - rect.y0) < 2
            and abs(last.y1 - rect.y1) < 2
            and rect.x0 - last.x1 < 8
        ):
            last |= rect
        else:
            merged.append(rect)
    return merged


def _label(page: Any, rect: Any, text: str, colour: tuple) -> None:
    """The chunk's number, in the margin beside its first line."""
    import pymupdf

    width = 6 + 4.2 * len(text)
    left = rect.x0 - width - 2 if rect.x0 - width - 2 >= 0 else rect.x0
    tag = pymupdf.Rect(left, rect.y0, left + width, rect.y0 + 9)
    label = page.add_freetext_annot(
        tag, text, fontsize=6.5, text_color=(0.15, 0.15, 0.2), fill_color=colour
    )
    label.set_opacity(0.9)
    label.update()


def _draw(page: Any, rects: list[Any], colour: tuple, mark: Mark) -> None:
    if mark.focus:
        # A highlighter over the passage, as a reader would mark it.
        annot = page.add_highlight_annot(_lines(rects))
        annot.set_colors(stroke=FOCUS)
        if mark.note:
            annot.set_info(title="Papeer", content=mark.note)
        annot.update()
        return
    for position, rect in enumerate(rects):
        annot = page.add_rect_annot(rect)
        annot.set_colors(stroke=colour, fill=colour)
        annot.set_border(width=0.4)
        annot.set_opacity(0.22)
        if mark.note:
            annot.set_info(title="Papeer", content=mark.note)
        annot.update()
        if position == 0 and mark.label:
            _label(page, rect, mark.label, colour)


def highlight(data: bytes, marks: Iterable[Mark]) -> bytes:
    """The PDF with the marks drawn on it. Focused marks go last, on top."""
    import pymupdf

    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        text_count = 0
        for mark in sorted(marks, key=lambda mark: mark.focus):
            if not 1 <= mark.page <= pdf.page_count:
                continue
            page = pdf[mark.page - 1]
            rects = [pymupdf.Rect(box) & page.rect for box in mark.boxes if _valid(box)]
            if not rects and mark.quote:
                rects = find_quote(page, mark.quote)
            rects = [rect for rect in rects if not rect.is_empty]
            if not rects:
                continue
            if mark.focus:
                colour = FOCUS
            elif mark.kind in TYPE_COLOURS:
                colour = TYPE_COLOURS[mark.kind]
            else:
                colour = TEXT_COLOURS[text_count % 2]
                text_count += 1
            _draw(page, rects, colour, mark)
        return pdf.tobytes(garbage=1, deflate=True)


def chunk_marks(chunks: list[dict[str, Any]], focus: int | None = None) -> list[Mark]:
    """Marks for a document's stored chunks (vector_store.list_chunks)."""
    names = {"table": "table", "chart": "chart", "image": "image"}
    marks = []
    for chunk in chunks:
        page = chunk.get("page")
        if not isinstance(page, int):
            continue
        boxes = chunk.get("boxes") or ([chunk["box"]] if chunk.get("box") else [])
        index = chunk.get("index")
        number = f"#{index + 1}" if isinstance(index, int) else None
        kind = chunk.get("type") or "text"
        marks.append(
            Mark(
                page,
                boxes,
                kind,
                label=number,
                note=f"Chunk {number} ({names.get(kind, 'text')})" if number else None,
                quote=None if boxes else chunk.get("text"),
                focus=focus is not None and index == focus,
            )
        )
    return marks
