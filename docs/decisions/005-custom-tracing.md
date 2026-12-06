# 005 Custom span tracing in SQLite

- **Problem:** per-step latency, routing reasons, retries and escalations must be queryable for the experiments and dashboard.
- **How it works:** `span(step, **attrs)` (`src/docylsis/tracing/span.py`) is a context manager. On entry it creates a UUID, takes the parent from a `current_span_id` ContextVar and makes itself current; on exit it measures `perf_counter` duration, sets `status` to `ok` or `error` (exception re-raised), restores the parent and inserts one `spans` row. Attributes can be added inside the block. Keys that usually hold raw content (`text`, `prompt`, `response`, ...) are rejected so no document text is stored. A failed write is logged, never raised: tracing cannot break a request.
- **Why:** ~60 readable lines I can explain end to end; SQL over spans gives every number the README needs.
- **Alternative:** OpenTelemetry + Langfuse (listed as future work; more moving parts, hides the mechanics).
- **Test:** `tests/test_span.py`: nesting and parent links, error status, content-key rejection, write failure tolerance, mocked LLM call traced.
- **Limits:** one synchronous INSERT per span (fine for one user); attribute *values* are not scanned for content, only keys.
