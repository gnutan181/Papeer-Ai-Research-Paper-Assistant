"""PDF extraction, page by page: PyMuPDF for pages with a text layer, Docling
for pages that are images.

Docling runs layout, table and OCR models: about half a minute a page on a
CPU. Nearly every page of a research paper has a text layer, which PyMuPDF
reads in well under a second, so only image pages go to Docling. A mixed PDF
keeps both kinds, and the job system runs Docling on its own queue (see
backend/jobs/pipeline.py), so a scanned upload does not hold up text ones.
Docling is imported only for OCR, so text-only installs and unit tests never
load its models.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Collection
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from backend.config import Settings
from backend.ingestion.asset_store import AssetStore
from backend.ingestion.element_schema import (
    DocumentElement,
    deterministic_element_id,
    stable_content_hash,
)

logger = logging.getLogger(__name__)


def should_use_ocr(native_text: str, page_area: float | None = None) -> bool:
    """Route only sparse/image-only pages to OCR; avoid duplicate native OCR."""
    del page_area
    return len("".join(native_text.split())) < 40


def table_to_markdown(headers: list[str], rows: list[list[str]]) -> str:
    headers = [str(value).strip() or " " for value in headers]
    if not headers:
        return ""
    normalized_rows = [
        (list(map(str, row)) + [""] * len(headers))[: len(headers)] for row in rows
    ]
    return (
        "| "
        + " | ".join(headers)
        + " |\n| "
        + " | ".join(["---"] * len(headers))
        + " |\n"
        + "\n".join("| " + " | ".join(row) + " |" for row in normalized_rows)
    )


def is_meaningful_figure(
    width: float, height: float, page_area: float, min_area_ratio: float = 0.015
) -> bool:
    if width <= 0 or height <= 0 or page_area <= 0:
        return False
    ratio = width * height / page_area
    aspect = max(width / height, height / width)
    return ratio >= min_area_ratio and aspect <= 12


def _element(
    document_id: str,
    session_id: str,
    filename: str,
    page: int,
    content_type: str,
    text: str | None,
    method: str,
    **extra: Any,
) -> DocumentElement:
    content_hash = stable_content_hash(
        (text or extra.get("caption") or extra.get("image_key") or "").encode()
    )
    return DocumentElement(
        element_id=deterministic_element_id(
            document_id, content_type, page, content_hash, extra.get("parent_id")
        ),
        document_id=document_id,
        session_id=session_id,
        content_type=content_type,
        text=text,
        source_filename=filename,
        page_number=page,
        extraction_method=method,
        content_hash=content_hash,
        **extra,
    )


DOCLING_FAILED = "Docling was unavailable or failed; used the controlled text-only PDF fallback."


def image_pages(path: str) -> list[int]:
    """Numbers (from 1) of the pages without a text layer: scans and pictures.
    Only these need OCR; every other page is read directly."""
    import fitz

    with fitz.open(path) as doc:
        return [
            number
            for number, page in enumerate(doc, start=1)
            if should_use_ocr(page.get_text("text"))
        ]


def _pymupdf_fallback(
    path: str,
    document_id: str,
    session_id: str,
    filename: str,
    settings: Settings,
    warning: str | None = DOCLING_FAILED,
    skip_pages: Collection[int] = (),
) -> tuple[list[DocumentElement], list[str]]:
    import fitz

    # Closed on every path: on Windows an open file cannot be deleted.
    with fitz.open(path) as doc:
        if doc.page_count > settings.max_pdf_pages:
            raise ValueError(
                f"PDF has {doc.page_count} pages; the limit is {settings.max_pdf_pages}."
            )
        elements: list[DocumentElement] = []
        warnings = [warning] if warning else []
        for index, page in enumerate(doc, start=1):
            if index in skip_pages:
                continue  # read by OCR instead
            text = page.get_text("text").strip()
            method = "pymupdf_fallback"
            content_type = "ocr" if should_use_ocr(text) else "text"
            if text:
                elements.append(
                    _element(
                        document_id,
                        session_id,
                        filename,
                        index,
                        content_type,
                        text,
                        method,
                        extraction_confidence=0.6 if content_type == "ocr" else 0.9,
                    )
                )
            else:
                warnings.append(f"Page {index} contained no extractable text.")
    return elements, warnings


@lru_cache(maxsize=2)
def _converter(enable_ocr: bool) -> Any:
    """Docling's converter, built once per process: building it loads its models."""
    # API verified against Docling's PdfPipelineOptions documentation.
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions, RapidOcrOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    options = PdfPipelineOptions()
    options.do_table_structure = True
    options.do_ocr = enable_ocr
    if enable_ocr:
        options.ocr_options = RapidOcrOptions()
    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
    )


_converter_lock = threading.Lock()  # one conversion at a time per converter


def parse_pdf(
    path: str,
    document_id: str,
    session_id: str,
    settings: Settings,
    asset_store: AssetStore | None = None,
    skip_pages: Collection[int] = (),
) -> tuple[list[DocumentElement], list[str]]:
    """One element per page with a text layer, read by PyMuPDF in well under a
    second. Pages in ``skip_pages`` are left out: OCR reads them later
    (``ocr_pages``), on their own queue."""
    del asset_store
    return _pymupdf_fallback(
        path,
        document_id,
        session_id,
        Path(path).name,
        settings,
        warning=None,
        skip_pages=skip_pages,
    )


@dataclass
class DoclingPages:
    """What Docling read on some pages: Markdown by page, and the tables."""

    text: dict[int, str] = field(default_factory=dict)
    tables: list[dict[str, Any]] = field(default_factory=list)  # page, box, markdown


def ocr_pages(path: str, pages: list[int], directory: str) -> DoclingPages:
    """Docling (layout, tables, and OCR where there are pictures) on these pages only.

    The pages are copied into a small PDF first, so Docling spends nothing on
    the other pages. Tables come with their box on the original page, in PDF
    points from the top left. Raises when Docling fails."""
    import fitz

    subset = Path(directory) / "ocr-pages.pdf"
    with fitz.open(path) as source, fitz.open() as part:
        # A page of text without pictures has nothing for OCR to find.
        enable_ocr = any(
            source[page - 1].get_images() or should_use_ocr(source[page - 1].get_text("text"))
            for page in pages
        )
        for page in pages:
            part.insert_pdf(source, from_page=page - 1, to_page=page - 1)
        part.save(subset)
    try:
        with _converter_lock:
            document = _converter(enable_ocr).convert(subset).document
    finally:
        subset.unlink(missing_ok=True)
    result = DoclingPages()
    for position, page in enumerate(pages, start=1):
        text = document.export_to_markdown(page_no=position)
        # A picture without text leaves only its placeholder.
        result.text[page] = text.replace("<!-- image -->", "").strip()
    for table in document.tables:
        try:
            place = table.prov[0]
            height = document.pages[place.page_no].size.height
            box = place.bbox.to_top_left_origin(height)
            markdown = table.export_to_markdown(doc=document).strip()
        except Exception as exc:  # noqa: BLE001 - one odd table must not lose the rest
            logger.warning("A Docling table was skipped (%s)", type(exc).__name__)
            continue
        if markdown:
            result.tables.append(
                {
                    "page": pages[place.page_no - 1],
                    "box": [round(v, 1) for v in (box.l, box.t, box.r, box.b)],
                    "markdown": markdown,
                }
            )
    return result


def ocr_element(
    document_id: str, session_id: str, filename: str, page: int, text: str
) -> DocumentElement:
    return _element(
        document_id, session_id, filename, page, "ocr", text, "docling",
        extraction_confidence=0.8,
    )
