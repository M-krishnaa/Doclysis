# 021 Local RAG with Ollama and structured citations

- **Problem:** produce an answer from the context pack with citations the user can check, on the local GPU, without the model inventing sources or pages.
- **How it works:** `src/docylsis/generation/ask.py`. Ask mode = hybrid + rerank, evidence check (abstain before any model call), context pack with the local budget, one call to `qwen2.5:3b` through `generation/llm.py` (Ollama `/api/chat`, stdlib `urllib`). The model must return JSON `{insufficient, claims: [{text, chunk_ids, quote}]}`: Ollama structured outputs constrain the shape, Pydantic validates it again. The model never writes file names or pages; our code maps each chunk ID to the chunk record's file, page and section. Chunk IDs that were not in the context are reported, never turned into citations. Abstention reasons: `insufficient_evidence` (gate), `model_declined`, `invalid_output` (schema failure or answer cut at the token limit), `model_error` (server down). `POST /workspaces/{ws}/ask` (404 for someone else's workspace). Spans `ask` > `evidence.check`, `context.build`, `llm.local` (model, num_ctx, estimated and counted prompt tokens, answer tokens, truncated); no text.
- **Settings:** `num_ctx` 4096 sent on every call (Ollama's default would truncate silently), 768 answer tokens, temperature 0, seed 0. The schema is bounded (at most 3 claims, 3 chunk IDs per claim, quotes up to 200 characters): Ollama compiles it into a grammar, so the bounds hold during generation. Without them qwen2.5:3b repeated one chunk ID until the answer budget ran out (5 of 18 dev answers invalid); with 5 claims and 400-character quotes, long quotes still overflowed 512 tokens (1 of 18). With the current bounds: 0 of 18.
- **Why qwen2.5:3b:** fits a 4 GB GPU at Q4 with a 4k context; good at JSON. The Step 13 bake-off compares it with llama3.2:3b.
- **Alternatives:** the `ollama` Python package (one more dependency for one POST); free-text answers with `[1]` markers parsed afterwards (fragile, and markers cannot carry quotes); letting the model write page numbers (the failure the spec forbids).
- **Test:** `tests/test_ask.py` with FakeLLM and fake retrieval: citations come from chunk records, prompt carries delimited sources of this user only and the schema and `num_ctx`, foreign or made-up chunk IDs never become citations, insufficient evidence skips the model, another user's question sees nothing, invalid or declined output abstains, model errors abstain, span tree without text, endpoint 200/404/422.
- **Dev run** (31 questions, `scripts/ask.py --gold-split dev`, 4 GB GPU, qwen2.5:3b Q4):

| measure | value |
|---|---|
| abstained by the evidence gate (no model call) | 13 |
| model calls | 18; latency mean 7.6 s, max 26 s (first call loads the model) |
| invalid structured output | 0 of 18 |
| model said "insufficient" | 0 of 18 |
| quotes found verbatim in the cited chunk | 15 of 24 |
| counted / estimated prompt tokens | mean 0.71, max 0.77 (estimate is safely high) |
| unanswerable abstained / answerable answered | 5 of 8 / 15 of 23 |

- **What the numbers say:** the 3B model never declines. When the gate lets an unanswerable question through (q017, q046, q051), it answers with an unrelated clause. The gate and the verifier (Step 7) must carry abstention; the escalation router (Step 9) is the other remedy. Of the 9 quotes not found verbatim, 7 match once punctuation is ignored (straight vs. curly quotes, `[ * ]` vs `[*]`, a cut-off ending), 1 is exact in a different chunk than the one cited, 1 is a paraphrase. Step 7 decides how much normalization a quote check may apply.
- **Limits:** quote correctness is not checked here (Step 7); answers are not yet scored against gold answers; one model, one run.
