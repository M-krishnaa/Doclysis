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


def deps(parse=lambda _path: BLOCKS, embedder=None, store=None) -> IndexDeps:
    return IndexDeps(parse=parse, embedder=embedder or FakeEmbedder(),
                     store=store or ChunkStore(QdrantClient(location=":memory:"), "chunks", 384))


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


# --- replacement (Step 1d) ----------------------------------------------------

NEW_BLOCKS = [Block(1, "list_item", "4 FEES."), Block(1, "text", "Corio pays a NEW fee."),
              Block(3, "text", "A page that v1 did not have.")]


def texts_in_store(store) -> list[str]:
    return sorted(p.payload["text"] for p in store.client.scroll("chunks", limit=50)[0])


def row(doc_id: str) -> Document:
    with get_sessionmaker()() as s:
        return s.get(Document, doc_id)


def start_replacement(doc_id: str, store) -> None:
    assert index_document(doc_id, deps(store=store)) == "ready"
    with get_sessionmaker()() as s:
        s.get(Document, doc_id).status = "replacing"
        s.commit()


def test_replacement_swaps_versions_after_indexing(doc_id, store):
    start_replacement(doc_id, store)
    status = index_document(doc_id, deps(parse=lambda _p: NEW_BLOCKS, store=store),
                            new_version=2, new_hash="1" * 64)
    assert status == "ready"
    assert texts_in_store(store) == ["A page that v1 did not have.", "Corio pays a NEW fee."]
    r = row(doc_id)
    assert (r.version, r.content_hash, r.status) == (2, "1" * 64, "ready")


def test_failed_replacement_keeps_old_version_live(doc_id, store):
    start_replacement(doc_id, store)
    before = texts_in_store(store)
    status = index_document(doc_id, deps(embedder=FakeEmbedder(fail=True), store=store),
                            new_version=2, new_hash="1" * 64)
    assert status == "replace_failed"
    assert texts_in_store(store) == before
    r = row(doc_id)
    assert (r.version, r.content_hash, r.status) == (1, "0" * 64, "replace_failed")


def sensitive_flags(store) -> set[bool]:
    pts, _ = store.client.scroll(store.collection, limit=1000)
    return {p.payload["sensitive"] for p in pts}


def test_replacement_takes_the_sensitivity_chosen_with_it(doc_id, store):
    start_replacement(doc_id, store)                     # the fixture document is sensitive
    assert sensitive_flags(store) == {True}
    status = index_document(doc_id, deps(parse=lambda _p: NEW_BLOCKS, store=store),
                            new_version=2, new_hash="1" * 64, new_sensitive=False)
    assert status == "ready" and sensitive_flags(store) == {False} and row(doc_id).sensitive is False


def test_failed_replacement_keeps_old_sensitivity(doc_id, store):
    start_replacement(doc_id, store)
    index_document(doc_id, deps(embedder=FakeEmbedder(fail=True), store=store),
                   new_version=2, new_hash="1" * 64, new_sensitive=False)
    assert row(doc_id).sensitive is True and sensitive_flags(store) == {True}


def test_document_deleted_while_indexing_leaves_no_points(doc_id, store):
    def parse_then_delete(_path):
        with get_sessionmaker()() as s:   # the user deletes the document mid-indexing
            s.delete(s.get(Document, doc_id))
            s.commit()
        return BLOCKS
    assert index_document(doc_id, deps(parse=parse_then_delete, store=store)) == "missing"
    assert store.count_document(doc_id) == 0


def test_cleanup_failure_after_swap_keeps_new_version(doc_id, store, monkeypatch):
    """Regression: a cleanup error after the commit point must not roll back the new
    version (it once deleted the new points after the old ones were already gone)."""
    start_replacement(doc_id, store)
    real_delete = store.delete_points

    def old_points_stuck(ids):
        raise ConnectionError("qdrant hiccup")
    monkeypatch.setattr(store, "delete_points", old_points_stuck)
    status = index_document(doc_id, deps(parse=lambda _p: NEW_BLOCKS, store=store),
                            new_version=2, new_hash="1" * 64)
    monkeypatch.setattr(store, "delete_points", real_delete)
    assert status == "ready" and row(doc_id).version == 2
    assert "Corio pays a NEW fee." in texts_in_store(store)  # new version is live (old may linger)


# --- parse cache (Step 1e) ------------------------------------------------------

from docylsis.config import get_settings  # noqa: E402
from docylsis.ingestion import parse_cache  # noqa: E402


def counting_parse(blocks):
    calls = []
    def parse(_path):
        calls.append(1)
        return blocks
    return parse, calls


def test_second_indexing_uses_the_parse_cache(doc_id, store):
    parse, calls = counting_parse(BLOCKS)
    index_document(doc_id, deps(parse=parse, store=store))
    index_document(doc_id, deps(parse=parse, store=store))
    assert len(calls) == 1
    with get_sessionmaker()() as s:
        hits = [r.attributes["parse_cache"] for r in s.scalars(select(Span).where(Span.step == "ingest"))]
    assert hits == ["miss", "hit"]


def test_swap_removes_old_cache_entry(doc_id, store):
    start_replacement(doc_id, store)
    d = get_settings().cache_dir
    assert parse_cache.load(d, "user_a", "0" * 64) is not None
    index_document(doc_id, deps(parse=lambda _p: NEW_BLOCKS, store=store), new_version=2, new_hash="1" * 64)
    assert parse_cache.load(d, "user_a", "0" * 64) is None
    assert parse_cache.load(d, "user_a", "1" * 64) == NEW_BLOCKS


def test_failed_replacement_removes_new_cache_entry(doc_id, store):
    start_replacement(doc_id, store)
    index_document(doc_id, deps(parse=lambda _p: NEW_BLOCKS, embedder=FakeEmbedder(fail=True), store=store),
                   new_version=2, new_hash="1" * 64)
    d = get_settings().cache_dir
    assert parse_cache.load(d, "user_a", "1" * 64) is None      # delete could never find it
    assert parse_cache.load(d, "user_a", "0" * 64) is not None  # old version's entry kept


def test_plain_reindex_of_a_document_being_replaced_is_refused(doc_id):
    """Indexing a replacement without its new version would re-index the old file."""
    with get_sessionmaker()() as s:
        s.get(Document, doc_id).status = "replacing"
        s.commit()
    assert index_document(doc_id, deps()) == "replacing"
    assert status(doc_id) == "replacing"
