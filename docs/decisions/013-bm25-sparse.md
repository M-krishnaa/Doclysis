# 013 Hand-written BM25 as Qdrant sparse vectors

- **Problem:** exact legal terms, numbers and names ("thirty (30) days", "indemnify") are matched poorly by dense vectors. BM25 rewards exact term overlap.
- **How it works:** `src/docylsis/retrieval/sparse.py`. BM25 per term is IDF(t) x tf-part(t, d). The tf-part, `tf * (k1+1) / (tf + k1 * (1 - b + b * |d| / avgdl))`, depends only on the chunk, so it is computed at indexing and stored as the sparse value. IDF changes with the collection, so Qdrant adds it at query time (`modifier=IDF`). The query vector is 1.0 per distinct term; the dot product gives the BM25 score. Terms map to indices with a 4-byte BLAKE2b hash (Python's `hash()` is salted per process). k1=1.2, b=0.75, avgdl=180 (setting `DOCYLSIS_BM25_AVG_LEN`). Tokens: lowercase alphanumeric runs, no stemming, no stop words.
- **Why:** ~40 lines I can derive on a whiteboard; Experiment 1 compares BM25 directly, so I must know exactly what it does.
- **Alternatives:** fastembed `Qdrant/bm25` (same idea with stemming and stop words, hidden); a separate BM25 index such as `rank_bm25` or SQLite FTS5 (a second store to keep in step with Qdrant).
- **Test:** `tests/test_sparse.py`: tokenizer, stable hash, saturation, length normalization, exact formula value, query vector. `tests/test_store.py`: a BM25 query finds the keyword chunk in Qdrant.
- **Limits:** avgdl is a fixed setting, not the live average. No stemming ("terminate" does not match "termination"). Hash collisions are possible but rare in 2^32. IDF spans all users' chunks (see note 011).
