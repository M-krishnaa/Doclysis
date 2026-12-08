# 026 Analyze mode: whole-document extraction and summary, verified item by item

- **Problem:** Ask answers one question from the top chunks. Analyze has to read a whole document: summarize it, or fill a fixed schema (parties, governing law, term, renewal, termination for convenience), with a quote and page for every value (spec 7.10).
- **How it works:** `src/docylsis/analysis/analyze.py`, endpoint `POST /workspaces/{ws}/documents/{doc}/analyze`.
  - `read_document` (retrieval/search.py) scrolls one document's chunks through the same access filter as search and sorts them into reading order (page, chunk). Chunks excluded by the filter (flagged, failed or pending) are listed by ID, page and reason, never read.
  - `make_batches` packs consecutive chunks into batches that fill the model's budget (the same budget arithmetic as the context builder). A chunk too large for an empty batch is reported as `too_large`, not sent.
  - `route_analysis`: a sensitive chunk or the local-only toggle keeps the job local; with a remote model, a job needing more than `analyze_large_batches` (4) local batches goes remote, where its bigger window means fewer calls. Before every remote call, `ensure_remote_allowed` re-checks the pack.
  - Per batch: schema-constrained output, Pydantic validation, one escalation local -> remote on invalid output (not for private data).
  - Every value or summary point is verified on its own with the Step 7 verifier against its batch. Fields are independent, so one bad field is reported as `unverified` and does not throw away the others (unlike Ask, which is all-or-nothing). For each field, the first verified value in document order wins.
  - Spans: `analyze`, `analyze.read`, `analyze.batch`, `route` (mode analyze), `llm.*`, `verify`; counts and IDs, no contract text.
- **Why map over batches, then merge:** the whole contract rarely fits a 4K local window; map-reduce with a deterministic merge (document order) keeps every value traceable to one chunk. A second model pass to merge would add a call and a place to invent text.
- **Alternatives:** retrieve per field with Ask (cheaper, but misses fields stated far from the query words, and "not found" would only mean "not retrieved"); one remote call over the whole document (simple, but sensitive documents could never use it and local runs would truncate); a hierarchical summary of summaries (quotes lose their source chunk).
- **Gold set:** `eval/gold/analyze_gold.jsonl`, 6 contracts x 5 fields = 30 rows, drawn with seed 2026 from the corpus (contracts with at most 40 chunks, a bias toward shorter contracts) by `eval/gold/draft_analyze_gold.py`. Every expected value is a CUAD lawyer annotation, including 15 "absent" rows. Scoring (`eval/run_analyze.py`): correct if the verified quote overlaps an annotated span; for absent fields, any found value is a false positive.
- **Test:** `tests/test_analyze.py`, 17 tests with scripted fakes: reading order, skipped chunks reported without text, other documents and owners excluded, verified vs. unverified fields, first-in-order wins across batches, citations outside the batch fail, field subsets, summary points, invalid output escalated once, large jobs routed remote, sensitive documents and the toggle never remote, oversize chunk skipped, empty document, spans, endpoint (404, 409 not ready, 422), eval scoring.
- **Non-answers:** the 3B model writes "Not specified", "none" or the field description as a value, with a real quote attached, so the verifier accepted it and, as the first value in document order, it hid real values later in the document. `is_non_answer` now drops these (counted as `non_answers`), and the prompt says to leave such fields out.
- **Ollama deadline:** one call stalled for 2,209 s. urllib's timeout bounds each socket read, and a non-streamed reply sends nothing until it is done. `OllamaClient` now streams and enforces a 120 s wall-clock deadline (normal batches take 7-20 s); an overrun counts as degenerate output, like the repeat limit.
- **Measured** (qwen2.5:3b, local, 6 contracts, `uv run python -m eval.run_analyze`):

  | run | present fields correct | absent fields left empty | quotes verified | time |
  |---|---|---|---|---|
  | first | 5/15 | 7/15 | 44/59 | 897 s (one 764 s stall) |
  | non-answer filter | 7/15 | 13/15 | 20/29 | 2,368 s (one 2,209 s stall) |
  | + streaming deadline (final) | 6/15 | 13/15 | 21/33 | 166 s |

  The fixes were found on this same set (there is no held-out split), so the gain is optimistic. Present fields: 6 correct, 5 wrong, 4 missed. In 3 of the 5 wrong rows the value was right but its quote did not show it (parties cited to a signature line, a term year cited to a recital): the verifier proves a quote exists in the chunk, not that it supports the value. The 7 -> 6 change between the last two runs is run-to-run variation at temperature 0 (GPU nondeterminism).
- **Limits:** six contracts is a smoke test, not a benchmark. Values are judged through their quotes, not semantically. A value split across two chunks cannot be quoted whole. Summary quality is checked only for grounding, not for coverage.
