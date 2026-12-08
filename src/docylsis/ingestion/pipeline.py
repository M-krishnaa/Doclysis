"""Index one stored document: parse -> chunk -> scan -> embed -> index (Steps 1c, 1d).

Runs as a background task after the upload response, because parsing alone takes
~35 s. The document's status tells the client where it is:

    first upload:  stored -> indexing -> ready | failed
    replacement:   replacing -> ready (new version live, old one gone)
                             -> replace_failed (old version still live, untouched)

Replacement follows the spec's order: index the new version first, then delete the
old points. Point IDs include the version, so both coexist for a moment instead of
overwriting each other. The documents row (hash, version) changes only on success.

Dependencies are passed in, so tests run the real pipeline with a fake parser,
a fake embedder and an in-memory Qdrant.
"""

import logging
import shutil
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from docylsis.config import get_settings
from docylsis.db.models import Document
from docylsis.db.session import get_sessionmaker
from docylsis.ingestion import parse_cache
from docylsis.ingestion.chunk import chunk_blocks, embed_text
from docylsis.ingestion.parse import Block, ParseError, parse_pdf
from docylsis.retrieval.sparse import bm25_document
from docylsis.retrieval.store import ChunkStore, point_id
from docylsis.security.scan import StubScanner, load_scanner, scan_chunks
from docylsis.tracing import span
from docylsis.workspace.service import document_path

log = logging.getLogger(__name__)


@dataclass
class IndexDeps:
    parse: Callable[[Path], list[Block]]
    embedder: object  # needs embed_passages(texts) and count_truncated(texts)
    store: ChunkStore
    scanner: object = field(default_factory=StubScanner)  # default_deps sets Prompt Guard


def _update(document_id: str, **fields) -> bool:
    """Set fields on the row. False if the row is gone (deleted while indexing)."""
    with get_sessionmaker()() as s:
        doc = s.get(Document, document_id)
        if doc is None:
            return False
        for k, v in fields.items():
            setattr(doc, k, v)
        s.commit()
        return True


def index_document(document_id: str, deps: IndexDeps, new_version: int | None = None,
                   new_hash: str | None = None, new_sensitive: bool | None = None) -> str:
    """Index a document, or with new_version/new_hash/new_sensitive replace it. Returns the
    final status. Never raises: it runs where nobody could catch it.

    A replacement carries the sensitivity chosen with it: the new chunks are written
    with that flag, and the row takes it at the commit point (Step 8). Without this a
    re-upload marked sensitive would be indexed as non-sensitive."""
    settings = get_settings()
    with get_sessionmaker()() as s:
        doc = s.get(Document, document_id)
        if doc is None:
            log.warning("index_document: %s no longer exists", document_id)
            return "missing"
        replacing = new_version is not None
        if not replacing and doc.status == "replacing":
            # A replacement must be indexed with its new version and hash; indexing
            # without them would silently re-index the old file and report "ready".
            log.error("index_document: %s is being replaced; pass new_version and new_hash", document_id)
            return "replacing"
        version = new_version if replacing else doc.version
        file_hash = new_hash if replacing else doc.content_hash
        sensitive = new_sensitive if replacing and new_sensitive is not None else doc.sensitive
        if not replacing:
            doc.status = "indexing"
            s.commit()

    old_ids = deps.store.point_ids(document_id) if replacing else []
    new_ids: list[str] = []
    path = document_path(settings.uploads_dir, doc.workspace_id, doc.id, version, doc.filename)
    with span("ingest", document_id=document_id, version=version, replacing=replacing,
              sensitive=sensitive) as attrs:
        try:
            blocks = parse_cache.load(settings.cache_dir, doc.owner, file_hash)
            attrs["parse_cache"] = "hit" if blocks is not None else "miss"
            if blocks is None:
                blocks = deps.parse(path)
                parse_cache.save(settings.cache_dir, doc.owner, file_hash, blocks)
            chunks = chunk_blocks(
                blocks, document_id=doc.id, workspace_id=doc.workspace_id, owner=doc.owner,
                filename=doc.filename, sensitive=sensitive,
                embedding_model=settings.embedding_model,
                max_words=settings.chunk_max_words, overlap_words=settings.chunk_overlap_words,
            )
            chunks = scan_chunks(chunks, deps.scanner)
            new_ids = [point_id(c.chunk_id, version) for c in chunks]
            texts = [embed_text(c) for c in chunks]

            with span("ingest.embed", chunks=len(texts)) as emb:
                emb["truncated"] = deps.embedder.count_truncated(texts)
                dense = deps.embedder.embed_passages(texts)
                sparse = [bm25_document(t, settings.bm25_avg_len) for t in texts]

            with span("ingest.index", chunks=len(chunks)):
                deps.store.ensure_collection()
                deps.store.upsert(chunks, dense, sparse, version)

            # Commit point: the row now names the new version.
            fields = dict(version=version, content_hash=new_hash, sensitive=sensitive) if replacing else {}
            alive = _update(document_id, status="ready", **fields)
        except Exception as exc:
            attrs.update(failed=True, error_type=type(exc).__name__,
                         reason=str(exc) if isinstance(exc, ParseError) else "internal error")
            log.exception("indexing %s v%s failed", document_id, version)
            try:  # a failure halfway through upsert must not leave stray points
                deps.store.delete_points(new_ids)
            except Exception:
                log.exception("cleanup of %s v%s in Qdrant failed", document_id, version)
            if replacing:  # the old version stays live; drop the new file and its cache
                shutil.rmtree(path.parent, ignore_errors=True)
                parse_cache.remove(settings.cache_dir, doc.owner, file_hash)
                status = "replace_failed" if old_ids else "failed"
            else:
                status = "failed"
            _update(document_id, status=status)
            return status

        if not alive:  # deleted while we indexed: take our points back out
            deps.store.delete_points(new_ids)
            attrs["deleted_meanwhile"] = True
            return "missing"
        attrs["chunks"] = len(chunks)

        # After the commit point nothing is rolled back. A cleanup failure here
        # leaves old points (duplicates by chunk_id) or old files, never zero chunks.
        if replacing:
            with span("ingest.swap", old_points=len(old_ids)) as swap:
                try:
                    deps.store.delete_points(old_ids)
                    _remove_other_versions(settings.uploads_dir, doc, keep=version)
                    if doc.content_hash != file_hash:  # doc still holds the old row's values
                        parse_cache.remove(settings.cache_dir, doc.owner, doc.content_hash)
                except Exception:
                    swap["cleanup_failed"] = True
                    log.exception("cleanup of old version of %s failed", document_id)
    return "ready"


def _remove_other_versions(uploads_dir: Path, doc: Document, keep: int) -> None:
    doc_dir = uploads_dir / doc.workspace_id / doc.id
    if not doc_dir.exists():
        return
    keep_dir = document_path(uploads_dir, doc.workspace_id, doc.id, keep, doc.filename).parent
    for p in doc_dir.iterdir():
        if p != keep_dir:
            shutil.rmtree(p) if p.is_dir() else p.unlink()


@lru_cache
def default_deps() -> IndexDeps:
    from qdrant_client import QdrantClient

    from docylsis.retrieval.embed import DIM, Embedder

    s = get_settings()
    client = QdrantClient(location=":memory:") if s.qdrant_url == ":memory:" else QdrantClient(url=s.qdrant_url, timeout=s.qdrant_timeout)
    return IndexDeps(parse=parse_pdf, embedder=Embedder(s.embedding_model),
                     store=ChunkStore(client, s.qdrant_collection, DIM),
                     scanner=load_scanner(s.scanner, s.prompt_guard_model, s.scan_threshold))


def get_indexer() -> Callable[..., str]:
    """FastAPI dependency. Tests override it, so no request ever loads real models there."""
    return lambda document_id, **kw: index_document(document_id, default_deps(), **kw)


def get_store() -> ChunkStore:
    """FastAPI dependency for deletes. Opens no model, only the Qdrant client."""
    return default_deps().store
