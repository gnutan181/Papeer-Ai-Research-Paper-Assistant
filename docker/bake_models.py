"""Download the models the API and worker load, so a new task starts without
fetching them from Hugging Face. Run at image build time with BAKE_MODELS=true.

Placeholder provider keys are enough: nothing here calls Groq, Qdrant or Tavily.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

for name, value in {
    "GROQ_API_KEY": "build",
    "TAVILY_API_KEY": "build",
    "QDRANT_URL": "https://build.invalid",
    "QDRANT_API_KEY": "build",
}.items():
    os.environ.setdefault(name, value)


def main() -> None:
    import fitz
    from langchain_core.documents import Document

    from backend.config import load_settings
    from backend.embeddings.visual_embeddings import VISUAL_MODEL
    from backend.vector_store import _get_embeddings, rerank_documents

    settings = load_settings()
    _get_embeddings().embed_query("bake")
    rerank_documents("bake", [Document(page_content="bake")], 1)
    if settings.enable_image_embeddings:
        from transformers import AutoModel, AutoProcessor

        AutoProcessor.from_pretrained(VISUAL_MODEL)
        AutoModel.from_pretrained(VISUAL_MODEL)
    # Converting a one-page PDF with the options of backend.ingestion.docling_parser
    # downloads Docling's layout, table and OCR models. Called directly, because
    # the parser falls back to PyMuPDF and would hide a failed download.
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions, RapidOcrOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    options = PdfPipelineOptions()
    options.do_table_structure = True
    options.do_ocr = settings.enable_ocr
    if settings.enable_ocr:
        options.ocr_options = RapidOcrOptions()
    converter = DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
    )
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "bake.pdf"
        pdf = fitz.open()
        pdf.new_page().insert_text((72, 72), "Papeer model bake")
        pdf.save(path)
        converter.convert(str(path))
    print("Models downloaded to", os.environ.get("HF_HOME"))


if __name__ == "__main__":
    main()
