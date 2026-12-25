"""Docling runs its OCR models only where there is something for them to read."""

from __future__ import annotations

from types import SimpleNamespace

import fitz
import pytest

from backend.ingestion import docling_parser

TEXT = "A page with a text layer, long enough to be read directly."


@pytest.mark.parametrize(
    ("text", "picture", "expected"),
    [(TEXT, False, False), (TEXT, True, True), ("", False, True)],
    ids=["text", "text and a picture", "scan"],
)
def test_ocr_only_where_there_are_pictures(tmp_path, monkeypatch, text, picture, expected):
    pdf = fitz.open()
    page = pdf.new_page()
    page.insert_text((72, 72), text)
    if picture:
        image = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 20, 20), 0)
        page.insert_image(fitz.Rect(100, 100, 300, 300), pixmap=image)
    path = tmp_path / "paper.pdf"
    pdf.save(path)
    asked = []
    document = SimpleNamespace(tables=[], export_to_markdown=lambda page_no: "words")
    converter = SimpleNamespace(convert=lambda _path: SimpleNamespace(document=document))
    monkeypatch.setattr(
        docling_parser, "_converter", lambda enable_ocr: asked.append(enable_ocr) or converter
    )
    assert docling_parser.ocr_pages(str(path), [1], str(tmp_path)).text == {1: "words"}
    assert asked == [expected]
