"""Search and the access filter. User isolation is a deterministic pass/fail (spec 9.A)."""

import pytest

from docylsis.retrieval import search
from docylsis.retrieval.search import AccessViolation, Retriever, access_filter
from docylsis.retrieval.sparse import bm25_document
from docylsis.schemas.chunk import ChunkPayload
from tests.conftest import FakeEmbedder

TEXT = "Either party may terminate this Agreement with thirty days written notice."


def chunk(cid: str, *, ws: str, owner: str, text: str = TEXT, scan: str = "completed",
          injected: bool = False, doc: str | None = None) -> ChunkPayload:
    return ChunkPayload(chunk_id=cid, document_id=doc or cid.split("_")[0], workspace_id=ws,
                        owner=owner, filename="c.pdf", page=1, section="TERM", text=text,
                        sensitive=False, injection_detected=injected, scan_status=scan,
                        scanner_version="stub-0", embedding_model="bge-small-en-v1.5")


def index(store, chunks, version=1):
    emb = FakeEmbedder()
    store.ensure_collection()
    store.upsert(chunks, emb.embed_passages([c.text for c in chunks]),
                 [bm25_document(c.text, 10.0) for c in chunks], version)


@pytest.fixture
def retriever(store) -> Retriever:
    index(store, [
        chunk("DA1_P001_C01", ws="WSA", owner="user_a"),
        chunk("DA1_P001_C02", ws="WSA", owner="user_a", text="Fees are payable quarterly."),
        chunk("DA2_P001_C01", ws="WSA2", owner="user_a"),               # A's other workspace
        chunk("DB1_P001_C01", ws="WSB", owner="user_b"),                 # same text, user B
        chunk("DA3_P001_C01", ws="WSA", owner="user_a", injected=True),  # flagged
        chunk("DA4_P001_C01", ws="WSA", owner="user_a", scan="pending"),  # not scanned yet
        chunk("DA5_P001_C01", ws="WSA", owner="user_a", scan="failed"),   # scan failed
    ])
    return Retriever(store, FakeEmbedder(), candidates=20)


METHODS = ["dense", "bm25", "hybrid", "hybrid_native"]


@pytest.mark.parametrize("method,expected", [
    ("dense", {"DA1_P001_C01", "DA1_P001_C02"}),
    ("bm25", {"DA1_P001_C01"}),  # "Fees are payable quarterly." shares no term with the query
    ("hybrid", {"DA1_P001_C01", "DA1_P001_C02"}),
    ("hybrid_native", {"DA1_P001_C01", "DA1_P001_C02"}),
])
def test_only_own_scanned_clean_chunks_in_this_workspace(retriever, method, expected):
    hits = getattr(retriever, method)(TEXT, workspace_id="WSA", owner="user_a", k=50)
    assert {h.chunk.chunk_id for h in hits} == expected
    assert hits[0].chunk.chunk_id == "DA1_P001_C01"


@pytest.mark.parametrize("method", METHODS)
def test_user_b_never_sees_user_a(retriever, method):
    run = getattr(retriever, method)
    assert [h.chunk.owner for h in run(TEXT, workspace_id="WSB", owner="user_b", k=50)] == ["user_b"]
    # B naming A's workspace gets nothing: owner is part of the filter
    assert run(TEXT, workspace_id="WSA", owner="user_b", k=50) == []


@pytest.mark.parametrize("method", METHODS)
def test_empty_or_missing_collection(store, method):
    r = Retriever(store, FakeEmbedder())  # collection never created
    assert getattr(r, method)(TEXT, workspace_id="WSA", owner="user_a") == []


def test_filter_runs_inside_the_query(retriever, monkeypatch):
    seen = []
    real = retriever.store.client.query_points

    def spy(*args, **kwargs):
        seen.append(kwargs)
        return real(*args, **kwargs)
    monkeypatch.setattr(retriever.store.client, "query_points", spy)
    for m in METHODS:
        getattr(retriever, m)(TEXT, workspace_id="WSA", owner="user_a")
    expected = access_filter("WSA", "user_a")
    for kw in seen:
        filters = [kw.get("query_filter")] + [p.filter for p in kw.get("prefetch") or []]
        assert all(f == expected for f in filters if f is not None) and kw.get("query_filter") == expected


def test_broken_filter_raises_instead_of_leaking(retriever, monkeypatch):
    from qdrant_client import models
    monkeypatch.setattr(search, "access_filter", lambda ws, owner, **kw: models.Filter())  # filters nothing
    with pytest.raises(AccessViolation):
        retriever.dense(TEXT, workspace_id="WSA", owner="user_a", k=50)


def test_filter_requires_workspace_and_owner():
    with pytest.raises(ValueError):
        access_filter("", "user_a")
    with pytest.raises(ValueError):
        access_filter("WSA", "")


def test_k_is_respected(retriever):
    assert len(retriever.hybrid(TEXT, workspace_id="WSA", owner="user_a", k=1)) == 1


def test_replacement_window_duplicates_are_removed(store):
    index(store, [chunk("DX_P001_C01", ws="WSA", owner="user_a")], version=1)
    index(store, [chunk("DX_P001_C01", ws="WSA", owner="user_a", text=TEXT + " v2")], version=2)
    r = Retriever(store, FakeEmbedder())
    for m in METHODS:
        ids = [h.chunk.chunk_id for h in getattr(r, m)(TEXT, workspace_id="WSA", owner="user_a")]
        assert ids == ["DX_P001_C01"], m


def test_search_spans(retriever):
    from sqlalchemy import select
    from docylsis.db.models import Span
    from docylsis.db.session import get_sessionmaker
    retriever.hybrid(TEXT, workspace_id="WSA", owner="user_a")
    with get_sessionmaker()() as s:
        rows = {r.step: r for r in s.scalars(select(Span))}
    assert {"retrieve.hybrid", "retrieve.dense", "retrieve.bm25", "retrieve.fuse"} <= set(rows)
    assert rows["retrieve.dense"].parent_id == rows["retrieve.hybrid"].span_id


@pytest.mark.slow
def test_isolation_on_qdrant_server():
    """In-memory Qdrant filters with different code than the server (which uses the
    payload indexes), so the isolation guarantee is checked on the real server too."""
    from qdrant_client import QdrantClient

    from docylsis.retrieval.store import ChunkStore

    client = QdrantClient(url="http://127.0.0.1:6333", timeout=3)
    try:
        client.get_collections()
    except Exception:
        pytest.skip("Qdrant server not running")
    store = ChunkStore(client, "test_isolation", 384)
    client.delete_collection(store.collection)
    try:
        index(store, [chunk("DA1_P001_C01", ws="WSA", owner="user_a"),
                      chunk("DB1_P001_C01", ws="WSB", owner="user_b"),
                      chunk("DA3_P001_C01", ws="WSA", owner="user_a", injected=True),
                      chunk("DA4_P001_C01", ws="WSA", owner="user_a", scan="pending")])
        r = Retriever(store, FakeEmbedder())
        for m in METHODS:
            run = getattr(r, m)
            assert [h.chunk.chunk_id for h in run(TEXT, workspace_id="WSA", owner="user_a", k=50)] == ["DA1_P001_C01"], m
            assert run(TEXT, workspace_id="WSA", owner="user_b", k=50) == [], m
    finally:
        client.delete_collection(store.collection)


def test_own_rrf_matches_qdrant_rrf(store):
    """Cross-check: with the same k and candidate lists, my RRF and Qdrant's agree."""
    texts = [f"clause {i} " + " ".join(["terminate", "notice", "fee", "party"][: 1 + i % 4]) + f" word{i}"
             for i in range(12)]
    index(store, [chunk(f"DQ{i:02d}_P001_C01", ws="WSA", owner="user_a", text=t) for i, t in enumerate(texts)])
    r = Retriever(store, FakeEmbedder(), candidates=12)
    q = "terminate with notice and fee"
    mine = [h.chunk.chunk_id for h in r.hybrid(q, workspace_id="WSA", owner="user_a", k=5)]
    native = [h.chunk.chunk_id for h in r.hybrid_native(q, workspace_id="WSA", owner="user_a", k=5)]
    assert set(mine) == set(native)
