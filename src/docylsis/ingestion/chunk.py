"""Blocks -> chunk payloads (Step 1b). Hand-written, structure-aware chunking.

Rules:
1. Drop noise blocks (bare page numbers, rule lines like "-----").
2. Track the current section. Docling labels few contract headings as
   section_header; clause headings ("4 FEES.") usually arrive as list_item, often
   with a page number glued on ("3 2. GRANT OF RIGHTS."). So a block is also a
   heading when it is short and almost all upper case. Leading numbers are stripped.
3. A chunk never crosses a page or a section: one page per chunk keeps citations exact.
4. Inside one page+section run, pack whole blocks up to max_words. A new chunk
   starts with the last overlap_words words of the previous one, so a sentence cut at
   a boundary is still whole in one of them. A block longer than the budget is split
   into word windows first. Every chunk has at most max_words words.

New chunks fail closed (scan_status "pending", injection_detected True): nothing
can be retrieved until a scanner has passed it.
"""

import re

from docylsis.ingestion.parse import Block
from docylsis.schemas.chunk import ChunkPayload
from docylsis.tracing import span

_NOISE = re.compile(r"^[\d\s.\-_=*|]*$")           # "14", "- 3 -", "-------"
_LEADING_NUMBERS = re.compile(r"^(?:[\d.()]+\s+)+")  # "3 2. ", "8 7 ", "1.2 ", "(4) "
_HEADER_LABELS = {"section_header", "title"}
MAX_HEADING_WORDS = 8


def heading_of(block: Block) -> str | None:
    """Return the section name if this block is a heading, else None."""
    text = _LEADING_NUMBERS.sub("", block.text).strip().rstrip(".:").strip()
    if not text:
        return None
    if block.label in _HEADER_LABELS:
        return text
    letters = [c for c in text if c.isalpha()]
    if len(text.split()) > MAX_HEADING_WORDS or len(letters) < 3:
        return None
    upper_share = sum(c.isupper() for c in letters) / len(letters)
    return text if upper_share >= 0.9 else None


def _pieces(text: str, size: int) -> list[str]:
    """Split one block into word windows of at most `size` words."""
    words = text.split()
    return [" ".join(words[i:i + size]) for i in range(0, len(words), size)]


def _pack(texts: list[str], max_words: int, overlap_words: int) -> list[str]:
    """Pack block texts (one page, one section) into chunks of at most max_words words."""
    pieces = [p for t in texts for p in _pieces(t, max_words - overlap_words)]
    chunks, current, count = [], [], 0
    for piece in pieces:
        n = len(piece.split())
        if current and count + n > max_words:
            chunks.append("\n".join(current))
            tail = " ".join("\n".join(current).split()[-overlap_words:]) if overlap_words else ""
            # Fits: a piece has at most max_words - overlap_words words.
            current, count = ([tail], len(tail.split())) if tail else ([], 0)
        current.append(piece)
        count += n
    if current:
        chunks.append("\n".join(current))
    return chunks


def chunk_blocks(
    blocks: list[Block],
    *,
    document_id: str,
    workspace_id: str,
    owner: str,
    filename: str,
    sensitive: bool,
    embedding_model: str,
    max_words: int = 300,
    overlap_words: int = 40,
) -> list[ChunkPayload]:
    if not 0 <= overlap_words < max_words:
        raise ValueError("need 0 <= overlap_words < max_words")

    with span("ingest.chunk", max_words=max_words, overlap_words=overlap_words) as attrs:
        # Group body text into runs of (page, section), in reading order.
        runs: list[tuple[int, str, list[str]]] = []
        section, dropped = "", 0
        for block in blocks:
            if _NOISE.match(block.text):
                dropped += 1
                continue
            heading = heading_of(block)
            if heading is not None:
                section = heading
                continue
            if runs and runs[-1][0] == block.page and runs[-1][1] == section:
                runs[-1][2].append(block.text)
            else:
                runs.append((block.page, section, [block.text]))

        chunks: list[ChunkPayload] = []
        per_page: dict[int, int] = {}
        for page, sec, texts in runs:
            for text in _pack(texts, max_words, overlap_words):
                per_page[page] = per_page.get(page, 0) + 1
                chunks.append(ChunkPayload(
                    chunk_id=f"{document_id}_P{page:03d}_C{per_page[page]:02d}",
                    document_id=document_id,
                    workspace_id=workspace_id,
                    owner=owner,
                    filename=filename,
                    page=page,
                    section=sec,
                    text=text,
                    sensitive=sensitive,
                    scanner_version="none",
                    embedding_model=embedding_model,
                ))

        attrs.update(blocks=len(blocks), noise_dropped=dropped, chunks=len(chunks),
                     sections=len({c.section for c in chunks}))
        return chunks
