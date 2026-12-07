"""hybrid_rerank with a fake reranker (CI) and the real cross-encoder (slow)."""

import pytest
from sqlalchemy import select

from docylsis.db.models import Span
from docylsis.db.session import get_sessionmaker
from docylsis.retrieval.rerank import Reranker
from docylsis.retrieval.search import Retriever
from tests.conftest import FakeEmbedder, FakeReranker
from tests.test_search import chunk, index

Q = "can either party terminate with notice"


@pytest.fixture
def retriever(store):
    index(store, [
        chunk("DA1_P001_C01", ws="WSA", owner="user_a", text="Fees are due monthly."),
        chunk("DA1_P001_C02", ws="WSA", owner="user_a", text="Either party may terminate with notice."),
        chunk("DA1_P001_C03", ws="WSA", owner="user_a", text="The party may assign."),
        chunk("DA1_P001_C04", ws="WSA", owner="user_a", text="The party may assign."),  # tie with C03
        chunk("DB1_P001_C01", ws="WSB", owner="user_b", text="Either party may terminate with notice."),
        chunk("DA9_P001_C01", ws="WSA", owner="user_a", text="Either party may terminate with notice.",
              injected=True),
    ])
    return Retriever(store, FakeEmbedder(), candidates=10, reranker=FakeReranker(), rerank_depth=10)


def run(r, **kw):
    return r.hybrid_rerank(Q, workspace_id="WSA", owner="user_a", **kw)


def test_reorders_by_reranker_score(retriever):
    hits = run(retriever)
    assert hits[0].chunk.chunk_id == "DA1_P001_C02"
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


def test_ties_break_by_chunk_id_and_order_is_stable(retriever):
    ids = [h.chunk.chunk_id for h in run(retriever)]
    assert ids.index("DA1_P001_C03") < ids.index("DA1_P001_C04")
    assert ids == [h.chunk.chunk_id for h in run(retriever)]   # same query, same order


def test_k_and_depth(retriever):
    assert len(run(retriever, k=2)) == 2
    assert len(run(retriever, depth=1)) == 1   # only one candidate reaches the reranker


def test_filter_still_applies(retriever):
    ids = {h.chunk.chunk_id for h in run(retriever)}
    assert "DB1_P001_C01" not in ids and "DA9_P001_C01" not in ids
    assert retriever.hybrid_rerank(Q, workspace_id="WSA", owner="user_b") == []


def test_needs_a_reranker(store):
    with pytest.raises(ValueError):
        Retriever(store, FakeEmbedder()).hybrid_rerank(Q, workspace_id="WSA", owner="user_a")


def test_no_candidates_no_reranker_call(store):
    r = Retriever(store, FakeEmbedder(), reranker=FakeReranker())
    assert r.hybrid_rerank(Q, workspace_id="WSA", owner="user_a") == []


def test_spans(retriever):
    run(retriever)
    with get_sessionmaker()() as s:
        rows = {r.step: r for r in s.scalars(select(Span))}
    assert rows["retrieve.rerank"].parent_id == rows["retrieve.hybrid_rerank"].span_id
    assert rows["retrieve.hybrid"].parent_id == rows["retrieve.hybrid_rerank"].span_id
    assert rows["retrieve.rerank"].attributes["candidates"] == 4
    assert rows["retrieve.rerank"].attributes["top_score"] == 4.0


def test_unknown_model():
    with pytest.raises(ValueError):
        Reranker("no-such-model")


@pytest.mark.slow
def test_real_cross_encoder_prefers_the_answer():
    r = Reranker()
    scores = r.score("How long is the initial term of the agreement?", [
        "This License and Hosting Agreement is made between Corio and Commerce One.",
        "TERM AND TERMINATION\nThe term shall continue in full force and effect for an initial period of five (5) years.",
        "Corio shall pay license fees quarterly.",
    ])
    assert max(range(3), key=scores.__getitem__) == 1
