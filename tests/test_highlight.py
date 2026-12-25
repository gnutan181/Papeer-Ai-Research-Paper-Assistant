"""Chunks and cited passages highlighted in the PDF itself."""

import pymupdf

from backend.ingestion.highlight import TYPE_COLOURS, Mark, chunk_marks, highlight


def _pdf() -> bytes:
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "Self-attention relates the positions of one sequence.")
    page.insert_text((72, 300), "Table 1: Scores.")
    return pdf.tobytes()


def _annotations(data: bytes) -> list[tuple[str, str, tuple]]:
    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        return [
            (a.type[1], a.info["content"], tuple(round(c, 2) for c in (a.colors["fill"] or ())))
            for a in pdf[0].annots()
        ]


def test_every_chunk_is_marked_numbered_and_coloured_by_type():
    chunks = [
        {"index": 0, "page": 1, "type": "text", "box": [70, 60, 400, 80], "boxes": [[70, 60, 400, 80]]},
        {"index": 1, "page": 1, "type": "table", "box": [70, 290, 300, 400]},
        {"index": 2, "page": None, "type": "text", "box": None, "text": "web text"},  # no page
    ]
    found = _annotations(highlight(_pdf(), chunk_marks(chunks)))
    squares = [(note, fill) for kind, note, fill in found if kind == "Square"]
    assert [note for note, _ in squares] == ["Chunk #1 (text)", "Chunk #2 (table)"]
    assert squares[1][1] == tuple(round(c, 2) for c in TYPE_COLOURS["table"])
    assert [note for kind, note, _ in found if kind == "FreeText"] == ["#1", "#2"]


def test_a_cited_passage_is_found_by_its_words_when_it_has_no_boxes():
    quote = "Self-attention relates the positions of one sequence."
    found = _annotations(highlight(_pdf(), [Mark(1, [], quote=quote, focus=True, note="Passage")]))
    assert [(kind, note) for kind, note, _ in found] == [("Highlight", "Passage")]
    missing = highlight(_pdf(), [Mark(1, [], quote="words that are not on the page", focus=True)])
    assert _annotations(missing) == []


def test_bad_boxes_and_pages_are_ignored():
    marks = [Mark(9, [[0, 0, 10, 10]]), Mark(1, [[5, 5, 1, 1], ["a", 1, 2, 3]])]
    assert _annotations(highlight(_pdf(), marks)) == []
