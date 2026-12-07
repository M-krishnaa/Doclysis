"""index_document end to end with a fake parser, fake embedder and in-memory Qdrant."""

import pytest
from qdrant_client import QdrantClient
from sqlalchemy import select

from docylsis.db.models import Document, Span
from docylsis.db.session import get_sessionmaker
from docylsis.ingestion.parse import Block, ParseError
from docylsis.ingestion.pipeline import IndexDeps, index_document
from docylsis.retrieval.store import ChunkStore
from docylsis.workspace.service import create_workspace
from tests.conftest import FakeEmbedder

BLOCKS = [Block(1, "list_item", "4 FEES."), Block(1, "text", "Corio pays a license fee."),
          Block(2, "list_item", "11 TERM AND TERMINATION."), Block(2, "text", "Either party may terminate.")]


@pytest.fixture
def doc_id() -> str:
    with get_sessionmaker()() as s:
        ws = create_workspace(s, "user_a")
        s.add(Document(id="DOC1", workspace_id=ws.id, owner="user_a", filename="c.pdf",
                       content_hash="0" * 64, version=1, sensitive=True, status="stored"))
        s.commit()
    return "DOC1"


def deps(parse=lambda _path: BLOCKS, embedder=None) -> IndexDeps:
    return IndexDeps(parse=parse, embedder=embedder or FakeEmbedder(),
                     store=ChunkStore(QdrantClient(location=":memory:"), "chunks", 384))


def status(doc_id: str) -> str:
    with get_sessionmaker()() as s:
        return s.get(Document, doc_id).status


def test_success_indexes_scanned_chunks_and_sets_ready(doc_id):
    d = deps()
    assert index_document(doc_id, d) == "ready" and status(doc_id) == "ready"
    points, _ = d.store.client.scroll("chunks", limit=10)
    payloads = sorted((p.payload for p in points), key=lambda p: p["chunk_id"])
    assert [(p["page"], p["section"]) for p in payloads] == [(1, "FEES"), (2, "TERM AND TERMINATION")]
    assert all(p["scan_status"] == "completed" and not p["injection_detected"] for p in payloads)
    assert all(p["sensitive"] and p["owner"] == "user_a" for p in payloads)  # copied from the row


def test_parse_error_sets_failed_and_leaves_nothing(doc_id):
    def bad(_path):
        raise ParseError("no text found")
    d = deps(parse=bad)
    assert index_document(doc_id, d) == "failed" and status(doc_id) == "failed"
    d.store.ensure_collection()
    assert d.store.count_document(doc_id) == 0


def test_embedder_failure_sets_failed(doc_id):
    assert index_document(doc_id, deps(embedder=FakeEmbedder(fail=True))) == "failed"
    assert status(doc_id) == "failed"


def test_missing_document_is_ignored():
    assert index_document("NOPE", deps()) == "missing"


def test_spans_nest_under_ingest(doc_id):
    index_document(doc_id, deps())
    with get_sessionmaker()() as s:
        rows = list(s.scalars(select(Span)))
    root = next(r for r in rows if r.step == "ingest")
    children = {r.step for r in rows if r.parent_id == root.span_id}
    assert {"ingest.chunk", "ingest.scan", "ingest.embed", "ingest.index"} <= children
    assert root.attributes["chunks"] == 2
