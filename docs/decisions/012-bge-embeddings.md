# 012 BGE-small embeddings through sentence-transformers

- **Problem:** turn chunks and questions into vectors whose cosine similarity reflects meaning, so paraphrased questions find their clause.
- **How it works:** `BAAI/bge-small-en-v1.5` (33M parameters, 384 dims, 512-token limit) via `sentence-transformers` on CPU (`src/docylsis/retrieval/embed.py`). Vectors are L2-normalized. BGE is asymmetric: queries get the prefix "Represent this sentence for searching relevant passages: ", passages none. The embedded passage text is section heading + chunk text (spec section 7); the stored text stays clean. Texts over 512 tokens are counted (`truncated` on the `ingest.embed` span).
- **Why:** small enough for CPU (Corio's 50 chunks in a few seconds), strong on retrieval benchmarks for its size, the spec's locked choice. sentence-transformers reuses the torch already installed for Docling.
- **Alternatives:** E5-small (similar size, `query:`/`passage:` prefixes; a candidate for an Experiment 1 variant); fastembed (ONNX, lighter, but a second runtime next to torch); larger embedders (too slow on this CPU for the gain).
- **Test:** CI uses a deterministic fake embedder. Slow test: real BGE on Corio; the gold span's own text retrieves its page first (checks prefix and vector wiring).
- **Limits:** first load downloads ~130 MB. Dense alone misses keyword-anchored questions: for q002 the title chunk outranks the term clause (BM25 ranks it 2nd). That is what Experiment 1 measures.
