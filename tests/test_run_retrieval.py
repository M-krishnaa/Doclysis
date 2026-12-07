"""Experiment 1 runner on a tiny in-memory corpus (fake embedder): wiring, not quality."""

from docylsis.retrieval.search import Retriever
from docylsis.retrieval.sparse import bm25_document
from docylsis.schemas.chunk import ChunkPayload
from eval.gold.validate_gold import Evidence, GoldItem
from eval.run_retrieval import ARMS, METRICS, arm_functions, evaluate, judge, summarize
from tests.conftest import FakeEmbedder, FakeReranker

TERM = "The initial term of this Agreement is five (5) years from the Effective Date."
FEES = "Corio shall pay a license fee of one million dollars per quarter."


def chunk(cid, filename, text):
    return ChunkPayload(chunk_id=cid, document_id=cid[:4], workspace_id="WS", owner="eval",
                        filename=filename, page=1, section="", text=text, sensitive=False,
                        injection_detected=False, scan_status="completed", scanner_version="stub-0",
                        embedding_model="bge-small-en-v1.5")


def item(qid, question, doc, span, type_="factual"):
    return GoldItem(id=qid, question=question, type=type_, answerable=True, gold_answer="x",
                    evidence=[Evidence(document=doc, page=1, span=span)], split="dev")


def setup(store):
    chunks = [chunk("DOC1_P001_C01", "a.pdf", TERM), chunk("DOC2_P001_C01", "b.pdf", FEES)]
    store.ensure_collection()
    emb = FakeEmbedder()
    store.upsert(chunks, emb.embed_passages([c.text for c in chunks]),
                 [bm25_document(c.text, 10.0) for c in chunks], 1)
    return Retriever(store, emb, candidates=10, reranker=FakeReranker())


def test_judge_needs_the_right_document(store):
    r = setup(store)
    hits = r.dense(TERM, workspace_id="WS", owner="eval")
    same_text_other_doc = item("q001", "What is the term?", "zzz.pdf", "five (5) years from the Effective Date")
    assert judge(hits, same_text_other_doc) == [set(), set()]


def test_evaluate_and_summarize(store):
    r = setup(store)
    items = [item("q001", "What is the initial term in years?", "a.pdf", "initial term of this Agreement is five (5) years"),
             item("q002", "What license fee does Corio pay?", "b.pdf", "pay a license fee of one million dollars",
                  type_="keyword")]
    results = evaluate(arm_functions(r, ARMS, [30]), items, workspace_id="WS", owner="eval", k=10)
    assert all(len(rows) == 2 for rows in results.values())
    assert all(row["recall@10"] == 1.0 for rows in results.values() for row in rows)  # 2-chunk corpus
    summary = summarize(results)
    assert set(summary) == set(ARMS)
    assert all(set(METRICS) <= set(s) for s in summary.values())
    assert summary["hybrid"]["by_type"]["keyword"]["n"] == 1
    assert "ndcg@10_vs_dense" in summary["bm25"] and "ndcg@10_vs_dense" not in summary["dense"]


def test_depth_sweep_makes_one_arm_per_depth(store):
    names = list(arm_functions(setup(store), ["dense", "hybrid_rerank"], [20, 50]))
    assert names == ["dense", "hybrid_rerank@20", "hybrid_rerank@50"]
