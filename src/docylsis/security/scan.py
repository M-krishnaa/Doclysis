"""Ingestion-time injection scan. Step 1: a stub. Step 10 replaces it with Prompt Guard 2.

Chunks leave the chunker fail-closed (scan_status "pending", injection_detected
True). Only a scanner may mark them usable. Keeping that in one function means
step 10 changes this file and nothing else.

The stub flags nothing. Until step 10, ingest only your own trusted documents.
"""

from docylsis.schemas.chunk import ChunkPayload
from docylsis.tracing import span

SCANNER_VERSION = "stub-0"


def scan_chunks(chunks: list[ChunkPayload]) -> list[ChunkPayload]:
    with span("ingest.scan", scanner_version=SCANNER_VERSION, chunks=len(chunks)):
        return [c.model_copy(update={"scan_status": "completed", "injection_detected": False,
                                     "scanner_version": SCANNER_VERSION})
                for c in chunks]
