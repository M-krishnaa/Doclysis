"""Index one stored document: parse -> chunk -> scan -> embed -> index (Step 1c).

Runs as a background task after the upload response, because parsing alone takes
~35 s. The document's status tells the client where it is:

    stored -> indexing -> ready
                       -> failed   (nothing of it stays in Qdrant)

Dependencies are passed in, so tests run the real pipeline with a fake parser,
a fake embedder and an in-memory Qdrant.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from docylsis.config import get_settings
from docylsis.db.models import Document
from docylsis.db.session import get_sessionmaker
from docylsis.ingestion.chunk import chunk_blocks, embed_text
from docylsis.ingestion.parse import Block, ParseError, parse_pdf
from docylsis.retrieval.sparse import bm25_document
from docylsis.retrieval.store import ChunkStore
from docylsis.security.scan import scan_chunks
from docylsis.tracing import span

log = logging.getLogger(__name__)


@dataclass
class IndexDeps:
    parse: Callable[[Path], list[Block]]
    embedder: object  # needs embed_passages(texts) and count_truncated(texts)
    store: ChunkStore


def document_path(doc: Document, uploads_dir: Path) -> Path:
    return uploads_dir / doc.workspace_id / doc.id / doc.filename


def _set_status(document_id: str, status: str) -> None:
    with get_sessionmaker()() as s:
        doc = s.get(Document, document_id)
        if doc is not None:
            doc.status = status
            s.commit()


def index_document(document_id: str, deps: IndexDeps) -> str:
    """Returns the final status. Never raises: it runs where nobody could catch it."""
    settings = get_settings()
    with get_sessionmaker()() as s:
        doc = s.get(Document, document_id)
        if doc is None:
            log.warning("index_document: %s no longer exists", document_id)
            return "missing"
        doc.status = "indexing"
        s.commit()

    with span("ingest", document_id=document_id, sensitive=doc.sensitive) as attrs:
        try:
            blocks = deps.parse(document_path(doc, settings.uploads_dir))
            chunks = chunk_blocks(
                blocks, document_id=doc.id, workspace_id=doc.workspace_id, owner=doc.owner,
                filename=doc.filename, sensitive=doc.sensitive,
                embedding_model=settings.embedding_model,
                max_words=settings.chunk_max_words, overlap_words=settings.chunk_overlap_words,
            )
            chunks = scan_chunks(chunks)
            texts = [embed_text(c) for c in chunks]

            with span("ingest.embed", chunks=len(texts)) as emb:
                emb["truncated"] = deps.embedder.count_truncated(texts)
                dense = deps.embedder.embed_passages(texts)
                sparse = [bm25_document(t, settings.bm25_avg_len) for t in texts]

            with span("ingest.index", chunks=len(chunks)):
                deps.store.ensure_collection()
                deps.store.upsert(chunks, dense, sparse)
            status = "ready"
            attrs["chunks"] = len(chunks)
        except Exception as exc:
            status = "failed"
            attrs.update(failed=True, error_type=type(exc).__name__,
                         reason=str(exc) if isinstance(exc, ParseError) else "internal error")
            log.exception("indexing %s failed", document_id)
            try:  # a failure halfway through upsert must not leave stray chunks
                deps.store.delete_document(document_id)
            except Exception:
                log.exception("cleanup of %s in Qdrant failed", document_id)

    _set_status(document_id, status)
    return status


@lru_cache
def default_deps() -> IndexDeps:
    from qdrant_client import QdrantClient

    from docylsis.retrieval.embed import DIM, Embedder

    s = get_settings()
    client = QdrantClient(location=":memory:") if s.qdrant_url == ":memory:" else QdrantClient(url=s.qdrant_url)
    return IndexDeps(parse=parse_pdf, embedder=Embedder(s.embedding_model),
                     store=ChunkStore(client, s.qdrant_collection, DIM))


def get_indexer() -> Callable[[str], str]:
    """FastAPI dependency. Tests override it, so no request ever loads real models there."""
    return lambda document_id: index_document(document_id, default_deps())
