"""ChunkStore on Qdrant's in-memory mode (no Docker)."""

import pytest
from qdrant_client import QdrantClient, models

from docylsis.retrieval.sparse import bm25_document, bm25_query
from docylsis.retrieval.store import ChunkStore, point_id
from docylsis.schemas.chunk import PAYLOAD_INDEX_FIELDS, ChunkPayload
from tests.conftest import FakeEmbedder


def make_chunk(doc: str, n: int, text: str) -> ChunkPayload:
    return ChunkPayload(chunk_id=f"{doc}_P001_C{n:02d}", document_id=doc, workspace_id="WS1",
                        owner="user_a", filename="c.pdf", page=1, section="FEES", text=text,
                        sensitive=False, injection_detected=False, scan_status="completed",
                        scanner_version="stub-0", embedding_model="bge-small-en-v1.5")


@pytest.fixture
def store(store) -> ChunkStore:  # the conftest in-memory store, collection created
    store.ensure_collection()
    return store


def add(store: ChunkStore, chunks: list[ChunkPayload], version: int = 1) -> None:
    emb = FakeEmbedder()
    texts = [c.text for c in chunks]
    store.upsert(chunks, emb.embed_passages(texts), [bm25_document(t, 10.0) for t in texts], version)


def test_collection_has_both_vectors(store):
    store.ensure_collection()  # second call is a no-op
    info = store.client.get_collection("chunks")
    assert info.config.params.vectors["dense"].size == 384
    assert info.config.params.sparse_vectors["bm25"].modifier == models.Modifier.IDF


@pytest.mark.slow
def test_payload_indexes_on_qdrant_server():
    """In-memory Qdrant ignores payload indexes, so this needs `docker compose up -d`."""
    client = QdrantClient(url="http://localhost:6333", timeout=3)
    try:
        client.get_collections()
    except Exception:
        pytest.skip("Qdrant server not running")
    name = "test_payload_indexes"
    client.delete_collection(name)
    try:
        ChunkStore(client, name, 384).ensure_collection()
        schema = client.get_collection(name).payload_schema
        assert set(PAYLOAD_INDEX_FIELDS) <= set(schema)
        assert schema["sensitive"].data_type == models.PayloadSchemaType.BOOL
        assert schema["owner"].data_type == models.PayloadSchemaType.KEYWORD
    finally:
        client.delete_collection(name)


def test_upsert_is_idempotent_and_keeps_payload(store):
    chunk = make_chunk("DOC1", 1, "Corio pays a license fee")
    add(store, [chunk])
    add(store, [chunk])
    assert store.count_document("DOC1") == 1
    point = store.client.retrieve("chunks", [point_id(chunk.chunk_id, 1)])[0]
    assert ChunkPayload(**point.payload) == chunk


def test_delete_document_removes_only_that_document(store):
    add(store, [make_chunk("DOC1", 1, "a"), make_chunk("DOC1", 2, "b"), make_chunk("DOC2", 1, "c")])
    store.delete_document("DOC1")
    assert store.count_document("DOC1") == 0 and store.count_document("DOC2") == 1


def test_bm25_search_finds_the_keyword_chunk(store):
    add(store, [make_chunk("DOC1", 1, "the parties agree to arbitration in California"),
                make_chunk("DOC1", 2, "Corio pays a license fee every quarter")])
    idx, vals = bm25_query("license fee")
    hits = store.client.query_points("chunks", query=models.SparseVector(indices=idx, values=vals),
                                     using="bm25", limit=1).points
    assert hits[0].payload["chunk_id"] == "DOC1_P001_C02"


def test_length_mismatch_rejected(store):
    with pytest.raises(ValueError):
        store.upsert([make_chunk("DOC1", 1, "a")], [], [], 1)


def test_versions_coexist_and_old_ids_can_be_deleted(store):
    add(store, [make_chunk("DOC1", 1, "old")], version=1)
    old_ids = store.point_ids("DOC1")
    add(store, [make_chunk("DOC1", 1, "new")], version=2)   # same chunk_id, new point
    assert store.count_document("DOC1") == 2
    store.delete_points(old_ids)
    (point,) = store.client.scroll("chunks", limit=5)[0]
    assert point.payload["text"] == "new"


def test_delete_workspace_and_missing_collection(store):
    add(store, [make_chunk("DOC1", 1, "a")])
    store.delete_workspace("WS1")
    assert store.count("workspace_id", "WS1") == 0
    empty = ChunkStore(store.client, "never_created", 384)
    empty.delete_document("X")      # no collection: nothing to do, no error
    assert empty.point_ids("X") == [] and empty.count_document("X") == 0
