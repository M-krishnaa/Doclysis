# 018 Cross-encoder reranking (MiniLM)

- **Problem:** first-stage retrieval finds the right document but ranks the answering clause too low (dev misses q006, q007, q011 had the gold chunk in the candidate pool at ranks 10 to 48).
- **How it works:** `src/docylsis/retrieval/rerank.py` loads `cross-encoder/ms-marco-MiniLM-L-6-v2` (22M parameters, CPU) through sentence-transformers. `Retriever.hybrid_rerank()` takes the hybrid top N (`rerank_depth`, default 20), scores each (question, section + chunk text) pair in one transformer pass, sorts by score with ties broken by `chunk_id` (same query, same order), and keeps the top K. A bi-encoder embeds question and chunk separately (fast, searches everything); a cross-encoder reads them together (slow, only for N candidates) and can weigh which words answer which. Scores are raw logits, used as a ranking signal; step 4 calibrates a threshold on them. Reranking only reorders chunks the access filter already allowed. Spans: `retrieve.hybrid_rerank` with children `retrieve.hybrid` and `retrieve.rerank` (candidates, top score).
- **Why:** the spec's choice; small enough for CPU; trained for passage relevance; the score doubles as the evidence signal for step 4.
- **Alternatives:** MiniLM L-12 (slower, usually slightly better: a later arm if needed); bge-reranker-base (stronger, ~5x slower on CPU); an LLM as reranker (much slower, costs tokens, and not deterministic); no reranker (measured below: clearly worse).
- **Test:** `tests/test_rerank.py` with a fake reranker: reorder, tie-breaking and stable order, K and depth, filter still applies, empty pool, spans. Slow: the real model ranks the term clause above title and fee chunks.
- **Dev result** (`retrieval-20261207-165423-b89a`, 10 questions, 50 documents):

| arm | Recall@10 | MRR | nDCG@10 | vs dense (paired) | ms mean / P95 |
|---|---|---|---|---|---|
| dense | 0.70 | 0.45 | 0.49 | - | 43 / 59 |
| hybrid (RRF) | 0.60 | 0.30 | 0.38 | -0.11 [-0.32, +0.01] | 80 / 130 |
| hybrid + rerank, N=20 | 0.90 | 0.62 | 0.67 | **+0.18 [+0.01, +0.33]** | 1313 / 1554 |
| N=30 | 0.90 | 0.61 | 0.67 | +0.18 [+0.01, +0.32] | 2008 / 2344 |
| N=50 / N=100 | 0.90 | 0.61 | 0.66 | +0.17 [+0.01, +0.32] | 2911 / 4439 |

  Reranking is the first change whose interval excludes 0 (just). Depth beyond 20 adds nothing on dev and costs ~65 ms per extra candidate, so N=20. Is the latency worth it? +1.3 s per question, before an LLM call of several seconds, for +0.18 nDCG@10 and three of four misses fixed: yes for Ask mode; the evidence check needs the scores anyway.
- **Limits:** 10 dev questions; the lower bound +0.01 is close to 0, so re-check on the full gold set. q002 is still missed at N=100 although the gold chunk is in the pool: the cross-encoder itself prefers the title chunk when the question names the contract. ~65 ms per pair on this CPU (chunks are ~400 tokens). MS MARCO is web search, not legal text; a legal-domain reranker is future work.
