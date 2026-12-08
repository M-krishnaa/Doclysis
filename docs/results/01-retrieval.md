# Experiment 1: retrieval ablation (held-out test split)

Run `retrieval-20261208-103750-ea2e`, git `50cdde8`: `uv run python -m eval.run_retrieval --split test`.
Corpus: 50 CUAD contracts (2,144 chunks) loaded through the normal upload path. Held fixed: chunks (max 300 words, overlap 40), BGE-small embeddings, K = 10, 50 candidates per retriever, RRF k = 60. 17 answerable test questions (unanswerable ones have no gold chunk to retrieve). Means with 95% bootstrap intervals; latency measured on this laptop's CPU (the reranker does not use the GPU).

| arm | Recall@5 | Recall@10 | MRR | nDCG@10 | latency mean / p95 |
|---|---|---|---|---|---|
| dense | 0.59 [0.35, 0.82] | 0.59 [0.35, 0.82] | 0.39 [0.20, 0.60] | 0.42 [0.23, 0.61] | 48 / 70 ms |
| BM25 (own) | 0.53 [0.29, 0.76] | 0.65 [0.41, 0.88] | 0.44 [0.25, 0.65] | 0.47 [0.28, 0.66] | 25 / 82 ms |
| hybrid, own RRF | 0.53 [0.29, 0.76] | 0.77 [0.53, 0.94] | 0.45 [0.26, 0.65] | 0.50 [0.32, 0.67] | 86 / 141 ms |
| hybrid, Qdrant native RRF | 0.53 [0.29, 0.76] | 0.77 [0.53, 0.94] | 0.48 [0.28, 0.69] | 0.52 [0.34, 0.70] | 50 / 100 ms |
| hybrid + rerank (depth 20) | **0.65** [0.41, 0.88] | **0.77** [0.53, 0.94] | **0.54** [0.33, 0.74] | **0.57** [0.38, 0.76] | 1,319 / 1,619 ms |

Paired bootstrap, nDCG@10 against dense: BM25 +0.05 [-0.16, +0.23], hybrid +0.08 [-0.06, +0.20], hybrid + rerank +0.15 [-0.00, +0.29]. **No difference is clear at n = 17**; every interval includes zero (the reranker's only just).

nDCG@10 by question type:

| arm | keyword (7) | factual (5) | paraphrase (4) | multi-doc (1) |
|---|---|---|---|---|
| dense | 0.63 | 0.32 | 0.27 | 0.00 |
| BM25 | 0.78 | 0.29 | 0.25 | 0.00 |
| hybrid | 0.78 | 0.33 | 0.33 | 0.00 |
| hybrid + rerank | **0.93** | 0.36 | 0.33 | 0.00 |

Dev split for comparison (31 questions, run `retrieval-20261207-171214-d443`), nDCG@10: dense 0.34, BM25 0.37, hybrid 0.37, hybrid + rerank 0.54.

**Default and why:** hybrid (own RRF) + cross-encoder rerank at depth 20, chosen on dev before this run and not changed after it. On test the order of the arms is the same as on dev and the reranker is best on every metric, but n = 17 is too small to call any gap significant. Keyword questions gain most (BM25 finds exact clause words; the reranker orders them). The own RRF matches Qdrant's native fusion on recall; native is slightly better on MRR and faster, the own one stays for transparency.

**Is the reranker's latency worth it?** It adds about 1.2 s per question on CPU. An Ask request with the local 3B model takes 5-30 s, so it is 5-20% of the total, for the largest single gain on both splits (+0.17 nDCG on dev, +0.07 over hybrid on test). Kept. On a GPU or with a smaller depth it would cost less.

**Failures** (recall@10 = 0): q008, q014 and q016 are missed by every arm; q020 by every arm except the reranker; reranking loses q024, which dense also misses:
- q008, q014 (paraphrase): "wants out ... without giving a reason" and "how far ahead must a party warn" share no words with "terminated ... upon ninety (90) days" or "written notification at least thirty (30) days prior"; BGE-small does not bridge them either.
- q016 (multi-doc): needs two contracts' governing-law clauses; one list of 10 rarely holds both (the router sends such questions remote, Step 9).
- q020 (factual): "after its initial term ends" vs. "continue on a month to month basis"; only the cross-encoder ranks it into the top 10.

**Limits:** 17 test questions, one annotator (gold set built from CUAD spans), one corpus, CPU latency. Wide intervals are the honest result.
