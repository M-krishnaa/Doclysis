# 017 Retrieval evaluation (Experiment 1 harness)

- **Problem:** decide, with numbers, which retrieval arm Ask mode uses by default, and whether hybrid search beats dense-only on contracts.
- **How it works:** `eval/run_retrieval.py` loads the corpus through the normal upload path (`eval/corpus.py`: every gold contract plus the frozen distractor list `eval/gold/distractors.txt`, 42 CUAD contracts drawn once with seed 13; the workspace is reconciled on every load, so the indexed corpus is exactly that set, and the list's hash is saved in each run's config), runs each arm on the answerable questions of one split, and saves config, git SHA and results to `eval_runs` and `eval/runs/`. Metrics are hand-written in `eval/metrics.py`: Recall@5, Recall@10, MRR, nDCG@10 (binary gains). Relevance is per gold evidence item: a chunk covers an evidence item when it is from that document and contains a contiguous run of at least half the span's words. nDCG gives a gain only for the first chunk that covers each evidence item, so overlapping chunks of one clause count once. Uncertainty: percentile bootstrap over questions (2,000 resamples) and a paired bootstrap of nDCG@10 differences against dense; an interval containing 0 is reported as "no clear difference". Latency is measured per question after a warm-up query, mean and P95. Results are split by question type and every miss is listed by ID.
- **Why span-based relevance:** gold labels are text spans so they survive chunking changes (spec section 6); judging by chunk ID would tie the gold set to one chunker. Half and contiguous: robust to a span cut by a chunk boundary, but common words alone never match.
- **Alternatives:** relevance by page (too loose: a page holds several clauses); full-span containment (misses spans split across chunks); graded relevance (no graded labels in CUAD); `ranx` or `pytrec_eval` for metrics (fine libraries, but the spec asks me to write the metrics myself, and they are ~40 lines).
- **Test:** `tests/test_metrics.py` (hand-computed Recall, MRR and nDCG; coverage rule incl. split and scattered spans; bootstrap determinism; paired difference), `tests/test_run_retrieval.py` (wiring on a tiny in-memory corpus).
- **Limits:** with ~12 dev questions, intervals are wide; the 50-question gold set is needed before conclusions. Distractors are random contracts, not hard negatives. Single run per arm; latency depends on this laptop. Unanswerable questions are excluded here and used in step 4.

## First dev run (retrieval-20261207-164223-3872, 10 answerable dev questions, 50 documents)

| arm | Recall@5 | Recall@10 | MRR | nDCG@10 | ms mean / P95 |
|---|---|---|---|---|---|
| dense | 0.55 | 0.70 | 0.45 | 0.49 [0.26, 0.72] | 45 / 105 |
| bm25 | 0.50 | 0.70 | 0.34 | 0.43 [0.22, 0.66] | 16 / 29 |
| hybrid (my RRF) | 0.60 | 0.60 | 0.30 | 0.38 [0.17, 0.59] | 64 / 86 |
| hybrid_native | 0.60 | 0.60 | 0.35 | 0.40 [0.19, 0.63] | 40 / 59 |

- No arm differs clearly from dense: every paired nDCG@10 interval contains 0. With 10 questions this is expected; it is not evidence that hybrid is useless.
- By type (small n): BM25 is best on keyword questions (0.83) and scores 0 on paraphrases; dense is best on paraphrases (0.50).
- All four misses are real (each gold span is in exactly one indexed chunk). q002: the question names the contract, so title and preamble chunks outrank the term clause (gold chunk at dense rank 132, BM25 rank 46). q011: dense ranks the gold chunk 1st, BM25 68th (outside the 50 candidates), and RRF drops it: a chunk ranked 5th in both lists scores 2/65 against 1/61. RRF rewards agreement and can bury a single strong signal.
- The first run's latency (~4 s per query) was an artifact: `localhost` on Windows tries IPv6 first and waits ~2 s per connection (2057 ms vs 12 ms per call measured). The Qdrant URL is now `127.0.0.1`. Also fixed: `hybrid_native` used Qdrant's default RRF k; it now uses the same k as my RRF, and a test checks both give the same top results.
- Not yet a resume number: dev split only, 10 questions. Report on the test split once, at the end, with the full gold set.
