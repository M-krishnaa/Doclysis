"""PDF -> list of Blocks with Docling (Step 1b).

This is the only module that imports Docling. Everything after it (chunking,
scanning, embedding) works on plain Blocks, so tests never need Docling and a
different parser could replace it without touching the chunker.

OCR is off: CUAD contracts carry a text layer, OCR made parsing ~4x slower and can
introduce character errors. A scanned PDF with no text layer is rejected instead.
"""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from docylsis.tracing import span

# Docling labels we drop: running headers/footers repeat on every page, pictures
# have no text in a text-only v1.
_SKIP_LABELS = {"page_header", "page_footer", "picture"}


class ParseError(Exception):
    """The PDF could not be turned into text. The message is safe to show the user."""


@dataclass(frozen=True)
class Block:
    page: int    # 1-based page where the block starts
    label: str   # Docling label: section_header, title, text, list_item, table, ...
    text: str


@lru_cache
def _converter():
    # Imported here so importing this module (and the test suite) stays fast.
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    opts = PdfPipelineOptions(do_ocr=False)
    return DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})


def parse_pdf(path: Path) -> list[Block]:
    with span("ingest.parse") as attrs:
        try:
            doc = _converter().convert(str(path)).document
        except Exception as exc:  # Docling raises several types; the caller needs one.
            raise ParseError(f"could not parse PDF: {type(exc).__name__}") from exc

        blocks = []
        for item, _level in doc.iterate_items():
            label = str(getattr(item, "label", "")).split(".")[-1].lower()
            if label in _SKIP_LABELS or not item.prov:
                continue
            if label == "table":
                text = item.export_to_markdown(doc=doc)
            else:
                text = getattr(item, "text", "")
            if text.strip():
                blocks.append(Block(page=item.prov[0].page_no, label=label, text=text.strip()))

        attrs.update(pages=len(doc.pages), blocks=len(blocks))
        if not blocks:
            raise ParseError("no text found; scanned PDFs without a text layer are not supported")
        return blocks
