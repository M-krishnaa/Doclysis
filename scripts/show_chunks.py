"""Parse and chunk one PDF, print one line per chunk for a visual check.

    uv run python scripts/show_chunks.py "path\\to\\contract.pdf"
"""

import sys
from pathlib import Path

from docylsis.config import get_settings
from docylsis.ingestion.chunk import chunk_blocks
from docylsis.ingestion.parse import ParseError, parse_pdf


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    path = Path(sys.argv[1])
    s = get_settings()
    try:
        blocks = parse_pdf(path)
    except ParseError as e:
        print(f"ERROR {e}")
        return 1
    chunks = chunk_blocks(blocks, document_id="DOCPREVIEW", workspace_id="WSPREVIEW", owner="preview",
                          filename=path.name, sensitive=False, embedding_model=s.embedding_model,
                          max_words=s.chunk_max_words, overlap_words=s.chunk_overlap_words)
    for c in chunks:
        first = " ".join(c.text.split())[:80]
        print(f"{c.chunk_id}  p{c.page:<3} {c.section[:28]:<28} {len(c.text.split()):>4}w  {first}")
    print(f"{len(blocks)} blocks -> {len(chunks)} chunks, {len({c.section for c in chunks})} sections")
    return 0


if __name__ == "__main__":
    sys.exit(main())
