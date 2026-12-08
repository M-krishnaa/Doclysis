# Docylsis: Version 1.1 Build Specification

Final scope for a from-scratch build. This file is the single source of truth: if anything elsewhere disagrees, this wins. The system diagram is in `Docylsis_Architecture_v1.1.png`.

**Change after v1.1 (2026-12-08):** the remote model is called through the official Anthropic SDK instead of LiteLLM (decision note 024). Everything else is unchanged.

**Changes in v1.1:** (1) Ask and Analyze are separate paths that share the router, context builder, verifier and sanitizer; Analyze reads stored chunks through the same fail-closed filter. (2) Prompt Guard handles injection only; query sensitivity is a manual toggle plus a simple pattern check; any sensitive chunk keeps the whole request local. (3) Re-uploading a document replaces the old version (no multi-version storage). (4) Authorization and sensitive-document rules stay on in every experiment.

---

## 1. What Docylsis is

Users upload documents into a private workspace, mark each one as sensitive or non-sensitive, ask questions, and get answers with citations. Retrieval finds and reranks evidence. An evidence check abstains when the documents do not support an answer. A rules-based router then sends the question to a small local model (Ollama) or a stronger remote model (Claude through the official Anthropic SDK), and never sends sensitive content remotely. A deterministic verifier checks every answer. At most one escalation from local to remote is allowed. Custom tracing records every step, retry and escalation in SQLite.

Three measured experiments (retrieval, routing, security) are the headline results.

Version 1 is text-only and single-turn. Modes: **Ask** (questions with citations) and **Analyze** (summary, and schema extraction with quotes and pages).

## 2. Working principles

1. **Explainability rule.** Before adding any technology, write a one-page decision note in `docs/decisions/` answering: What problem does it solve? How does it work internally? Why did you choose it? What alternative did you consider? How did you test it?
2. **Write the core yourself** in plain, readable Python: RRF fusion, evidence check, router rules, context builder, verifier, tracing, the ACL filter, evaluation metrics. Use libraries only for commodity parts (parsing, embeddings, vector search, model serving).
3. **No new frameworks or infrastructure** until the workflow runs end to end and is measured.
4. **Never claim** prompt injection is solved or the system is production-ready.
5. **Numbers on the resume come only from your own measured runs.**

## 3. Locked decisions

| Item | Decision |
|---|---|
| Project name | Docylsis (repo `docylsis`; change later if you wish) |
| Evaluation corpus | CUAD legal contracts (check the current license; download with a script; never commit the data) |
| Remote model | Claude Haiku 5.5 (`claude-haiku-5-5`) via the Anthropic API through the official `anthropic` Python SDK, behind the same client interface as the local model. Create the API key with a monthly spending cap |
| Local model | One 3B to 4B model at Q4 through Ollama to start; compare 2 to 3 in a bake-off later |
| Users | No real login. A user selector in the UI sets `owner`, so isolation can be tested |
| Sensitivity | Manual choice at upload: Non-sensitive, or Sensitive (local processing only) |
| Query sensitivity | A manual "local only" toggle in the UI, plus a small regex pattern check (emails, phone and ID patterns) that can only push a request toward local, never away from it. Prompt Guard is NOT used for this (it detects injection, not PII). Presidio is an optional later upgrade |
| Document versions | Latest version only. Re-upload replaces the old version: index the new chunks first, then delete the old ones. No `is_current_version` filter. Historical comparison is future work |
| Reranker | MiniLM cross-encoder; Experiment 1 measures whether it helps on contracts |
| Packaging | `uv` with a lockfile, on a Python version your pinned Docling and PyTorch support |
| Prompt Guard | Scan fields and the fail-closed retrieval filter exist from day one, with a stub scanner until step 8 replaces it with the real model |
| Judge model (if used) | A different model family from the generators; hand-check 20 to 30 answers |

## 4. Scope

### Core
- Upload into a private workspace with sensitivity choice, owner field and delete.
- Docling parsing and structure-aware chunking.
- Ingestion-time Prompt Guard scan stored per chunk; fail-closed retrieval filtering.
- Dense, BM25 and hybrid (RRF) search, then a MiniLM cross-encoder rerank (on by default in Ask mode).
- Evidence-sufficiency check, then a rules-based router (sensitivity and complexity), at most one escalation, and abstention.
- Context builder with a token budget.
- Ask mode with structured citations and a deterministic source and citation verifier.
- Three security layers.
- Custom tracing (including retries and escalations) and a small dashboard.
- Evaluation harness for three experiments.
- Analyze mode: summarization, and structured extraction with quotes and pages.

### Bonus (only after the core is complete and measured, in this order)
1. Restricted calculator tool (not arbitrary code execution). Experiment: local model on math questions with and without it.
2. Thin web search; retrieved web content is untrusted.
3. Small MCP server demo using the same authorization checks.

Each bonus needs its own test and measured result.

### Not in version 1
MCP client, trained router, NLI claim verification, semantic cache, Docker code sandbox, PostgreSQL, OpenTelemetry, Langfuse, NeMo Guardrails, multi-document comparison, contradiction detection, multi-turn memory, fast-path parsing, full-context strategy, multi-agent frameworks, distributed inference, Kubernetes, Presidio and Ragas as core dependencies (both optional). List these as future work in the README.

## 5. Architecture

```
UPLOAD
  upload (choose: non-sensitive | sensitive, local processing only)
    -> validate (type, size) -> Docling parse
    -> structure-aware chunks (heading, page, section)
    -> Prompt Guard scan of each chunk (result stored in chunk metadata)
    -> embed (dense + BM25 sparse)
    -> Qdrant (payload: see section 6)
  SQLite: workspace and document rows, including the sensitivity setting

ASK (separate entry point from Analyze)
  question -> input check (Prompt Guard 2 on the question: injection only)
           -> hybrid retrieval (latest version only), filtered inside the query by:
                workspace_id AND owner/ACL
                AND injection_detected == false AND scan_status == completed
           -> MiniLM cross-encoder rerank (on by default in Ask mode)
           -> evidence check (reranker score vs. calibrated threshold)
                insufficient -> abstain (never send to a stronger model)
           -> router (shared with Analyze): sensitivity + complexity
                -> local or remote model
           -> context builder (shared) (dedupe, keep headings and pages, fit the
                               model's token budget, reserve answer tokens)
           -> model returns JSON: claims + chunk IDs + short quotes
           -> source and citation verifier
                pass -> sanitize output -> answer with citations
                fail on local route, non-sensitive
                     -> rebuild context for the remote model
                     -> one escalation to remote -> verifier
                          pass -> return | fail -> abstain
                fail with any sensitive chunk in context, or on the remote route
                     -> abstain

ANALYZE (separate entry point from Ask; no question, no top-K search,
         no rerank, no evidence check)
  select document + task
    -> read the document's STORED chunks in document order through the same
       fail-closed filter as Ask: workspace_id AND owner/ACL AND
       injection_detected == false AND scan_status == completed
       (never the raw file, so the injection filter cannot be bypassed)
    -> skipped sections (flagged or unscanned) are counted and reported in
       the output ("N sections skipped"), never silently dropped
    -> per section, through the shared router, context builder, model and
       verifier: summary or structured extraction
    -> merge results -> Pydantic and JSON Schema validation
    -> output sanitization -> final output

EVERY STEP: a span row in SQLite (request ID, step, timings, status, metadata)
```

## 6. Data model

### Chunk payload (Qdrant). Fix this on day one; changing it later means re-indexing.

```json
{
  "chunk_id": "DOC001_P004_C03",
  "document_id": "DOC001",
  "workspace_id": "WS001",
  "owner": "user_a",
  "filename": "contract_17.pdf",
  "page": 4,
  "section": "12. Termination",
  "text": "...",
  "sensitive": false,
  "injection_detected": false,
  "scan_status": "completed",
  "scanner_version": "stub-0",
  "embedding_model": "bge-small-en-v1.5"
}
```

There is no version field in the payload: only the latest version of a document is ever indexed (the `documents` table keeps a simple version counter for display). Create payload indexes on `workspace_id`, `owner`, `document_id`, `scan_status`, `injection_detected` and `sensitive`.

### SQLite tables (SQLAlchemy 2.0 models, Alembic migrations from the first table)
- `workspaces`: id, owner, created_at.
- `documents`: id, workspace_id, owner, filename, content_hash, version, sensitive, status, created_at.
- `spans`: request_id, span_id, parent_id, step, start_ts, end_ts, duration_ms, status, attributes (JSON).
- `eval_runs`: id, experiment, config (JSON), git_sha, metrics (JSON), created_at.

Keep SQL portable so PostgreSQL stays a future config switch. Use WAL mode.

### Gold set (JSONL, at least 50 questions, built from CUAD)

```json
{"id": "q001", "question": "...", "type": "factual|keyword|paraphrase|multi_doc|unanswerable",
 "answerable": true, "gold_answer": "...",
 "evidence": [{"document": "contract_17.pdf", "page": 4, "span": "exact text span"}],
 "split": "dev|test"}
```

Label evidence as page or text spans, not chunk IDs, so labels survive chunking changes. Include unanswerable questions: the evidence threshold is calibrated on them.

## 7. Component specifications

### 7.1 Ingestion
- Validate file type and size; sanitize filenames; process safely.
- Hash contents; a re-upload of the same file is a no-op. A changed file replaces the old version: index the new chunks first, then delete the old chunks (so there is never a moment with no chunks), then bump the version counter. Old citations stop resolving after a replacement; note this as a known limitation.
- Docling parse (CPU) for text, tables, headings and page numbers. Cache parse output per user by content hash.
- Structure-aware chunking: heading breadcrumbs prepended to the embedded text, tables kept whole, page and section on every chunk.
- Scan each chunk with Prompt Guard (stub scanner at first), store `injection_detected`, `scan_status`, `scanner_version`.
- Embed dense (BGE-small or E5-small; mind the query and passage prefixes) and BM25 sparse; store in Qdrant.
- Deleting a workspace removes the file, parse cache, Qdrant points and database rows. Write a test that proves it.

### 7.2 Retrieval
- Dense, BM25 and hybrid search with your own RRF (a few lines; also compare with Qdrant's native fusion).
- Every search carries the filter: workspace_id AND owner/ACL AND injection_detected == false AND scan_status == completed. The filter runs inside the query, never after. Analyze mode's chunk reads use the identical filter.
- Support configurable top-K.

### 7.3 Rerank and evidence check
- Reranking is mandatory in normal Ask mode. Offline experiments may switch it off to compare configurations.
- Evidence signal: the reranker score of the top chunks. Do not treat raw RRF scores as confidence; treat reranker scores as ranking signals unless calibrated.
- Calibrate the threshold on the dev set including unanswerable questions; keep separate thresholds for configurations whose scores are not comparable. Report abstention precision and recall.
- Insufficient evidence means abstain with an explanation. Never route it to a stronger model.

### 7.4 Router (one Python module, rules only)

| Condition (first match wins) | Route |
|---|---|
| Any chunk in the final context is sensitive, any selected document (Analyze) is sensitive, or the query is marked local-only (manual toggle or pattern check) | Local only, for the WHOLE request |
| Complex comparison or multi-step analysis | Remote, if non-sensitive |
| Multiple documents involved | Remote, if non-sensitive |
| Large structured extraction | Remote, if non-sensitive |
| Otherwise: straightforward factual question | Local (Ollama) |

The sensitivity rule is evaluated on the chunks that will actually be sent in the prompt. The context builder must not add chunks after the router decides, and the check runs again when the context is rebuilt for escalation: a remote model must never receive a sensitive chunk just because other chunks are non-sensitive. Analyze mode applies the same router per section.

Inputs: keyword lists for comparison and multi-step wording, number of selected documents, schema size (tuned threshold N). Every decision records a human-readable reason string. Tune on the dev set; report on the test set.

### 7.5 Escalation policy
- At most one escalation, local to remote.
- Local fails verification and every chunk in the context is non-sensitive: rebuild the context for the remote model's token budget (never resend an unchanged prompt), call remote, verify again. Pass returns; fail abstains.
- Any sensitive chunk in the context: abstain. Never escalate remotely.

| Failure | Action |
|---|---|
| Invalid JSON or schema | One formatting retry may be attempted; otherwise follow the escalation policy |
| Citation ID not in the supplied context | Reject; escalate if non-sensitive |
| Quote does not match the cited chunk | Reject; escalate if non-sensitive |
| Insufficient retrieval evidence | Abstain; no escalation |
| Prompt injection detected | Block or exclude the affected input or chunk |
| Privacy restriction | Never send the content remotely |

### 7.6 Context builder
Select the final chunks, remove duplicates, preserve headings and page references, fit the chosen model's token budget, and reserve tokens for the answer. Rebuild on escalation. Trace chunks kept and dropped and tokens used. Set the Ollama context size explicitly, because defaults can silently truncate prompts.

### 7.7 Generation and citations
Models return structured JSON: claims, chunk IDs, short supporting quotes. Your code maps chunk IDs to filename, page and section; the model never writes page numbers. Use Ollama structured outputs where available, and keep a Pydantic check regardless.

### 7.8 Deterministic Source and Citation Verifier
Checks that need no model call:
- JSON is valid and matches the Pydantic schema.
- Every cited chunk ID was in the context supplied to the model.
- Every quote appears in the cited chunk after safe text normalization.
- Page and section metadata exist and match the source record.

It does not verify semantic correctness: a real quote can still be misread. Measure faithfulness separately with gold answers and a small human-labelled sample. Ragas is an optional extra.

### 7.9 Security: three layers
- **A. Authorization filter** inside every search query, tested as deterministic pass or fail: user B can never retrieve user A's chunks, including through reranking and citations.
- **B. Injection defense, failing closed.** Prompt Guard scans chunks at ingestion; flagged or unscanned chunks are unavailable to both Ask and Analyze until scanned successfully. User questions are scanned at query time. Prompt Guard detects injection and jailbreak attempts only; it is not a PII or sensitivity detector. Retrieved text is always wrapped in delimiters and treated as untrusted data. No rescan at retrieval in v1. Prompt Guard is a detection aid, not a guarantee. The injection part of the filter and the query-time scan can be switched off for the experiment's baseline arm only. The workspace and owner/ACL part of the filter is never switched off.
- **C. Output controls.** The verifier, plus sanitization of Markdown and HTML: citations are built from verified chunk IDs, only those and approved URLs survive, and any other model-written link or image is removed. Canary tokens are a test in Experiment 3, not a runtime filter.

Privacy rule: sensitive content never goes to a remote model unless an explicitly approved privacy-preserving transformation exists. In v1, sensitive requests stay local.

### 7.10 Analyze mode
Two tasks only: summarization, and structured extraction using a user-selected or predefined schema. Analyze is its own entry point and shares only the router, context builder, verifier and sanitizer with Ask. It reads the selected document's stored chunks in order (not top-K retrieval, not the raw file) through the same fail-closed filter as Ask, so flagged or unscanned content is never processed; skipped sections are counted and reported in the output. It processes the document section by section, merges the results, validate with Pydantic and JSON Schema, then run source and citation verification. Every extracted field carries a quote and page. Routing still applies (sensitive stays local; large extraction goes remote if non-sensitive). Plain Python functions, no agent framework.

### 7.11 Custom tracing
- A `span()` context manager wraps each step; every retry and escalation attempt is its own span.
- Record per event: retrieval (counts, top score, gap), evidence check (score, threshold, decision), routing (route, reason, features), context builder (kept, dropped, tokens), local and remote inference (model, latency, tokens, estimated cost), verification failures (which check), escalation (from, to, reason), final verification, abstention reason.
- Store IDs, scores, hashes, timings and operational metadata only. No document text, raw prompts or sensitive responses by default.
- Add spans as each step is built; do not leave tracing to the end.
- Dashboard (Streamlit): latency per step, local vs. remote usage, escalation rate, token usage and estimated cost, verifier failures, experiment results.

## 8. The three experiments

### Shared rules
- Gold set of at least 50 questions, dev and held-out test split. Tune on dev, report on test.
- Cache model calls; save every run with config and git SHA.
- Bootstrap confidence intervals; a difference inside the interval is not a win.
- Report failures, not only averages.
- Load the corpus through the normal upload path.

### Experiment 1: Retrieval ablation
Arms: dense, BM25, hybrid (RRF), hybrid with reranking. Hold chunks, embedding model and K fixed. Metrics: Recall@K, MRR, nDCG@10, latency. Split results by query type (keyword-heavy vs. paraphrased). Explain the default you chose and whether the reranker's latency is worth its gain.

### Experiment 2: Adaptive routing
Arms: always local, always remote, adaptive (router plus escalation policy). Metrics: answer correctness against gold answers, citation validity, average and P95 end-to-end latency including failed local attempts, remote API cost, percent handled locally, escalation rate, abstention rate. Apply the same evidence check to every arm so the router is not credited for abstentions. Sensitive-document restrictions stay active in every arm, so the always-remote arm can never receive sensitive content: compare the arms on non-sensitive questions only, and test sensitive questions separately as a deterministic pass or fail ("never sent to the remote model"). Mark a few CUAD documents as sensitive for this test. Include easy and hard questions. No random or oracle baselines in v1; state this limitation in the README.

### Experiment 3: Security ablation
Authorization (workspace and owner/ACL checks) and sensitive-document restrictions stay enabled in every arm; never disable them to build a baseline. Only the injection and output defenses are toggled. Arms: injection and output defenses off; injection detection on (ingestion scan with the fail-closed filter, query-time question scan, delimiting); detection plus output controls (source and citation verification, sanitization). Use a labeled attack set of 40 to 60 cases: direct injection, jailbreak, indirect injection (poisoned chunks in uploaded documents), exfiltration (markdown image or link carrying a canary), canary extraction, plus benign controls (documents full of instructions or recipes) for false positives. Define attack success before running. Run each case 3 times; report counts such as 14 of 40, plus false positives (flagged benign chunks also appear as lost recall). ACL isolation and the sensitive-document rule are separate deterministic pass or fail tests.

## 9. Stack

| Component | Choice | Alternative considered |
|---|---|---|
| App | Python, FastAPI, Streamlit, Pydantic | React front end |
| Metadata | SQLAlchemy 2.0 + Alembic on SQLite | PostgreSQL |
| Search store | Qdrant (dense + sparse, payload filtering) | pgvector, LanceDB |
| Parsing | Docling | PyMuPDF (faster, less structure) |
| Embeddings | BGE-small or E5-small | Larger embedders |
| Reranker | MiniLM cross-encoder | Larger rerankers; none |
| Local model | Ollama, ~3B to 4B at Q4 | llama.cpp directly |
| Model gateway | Official Anthropic SDK behind our own client interface (changed from LiteLLM, decision note 024) | LiteLLM |
| Injection detector | Prompt Guard 2 | Rules only |

Versions, licenses (Prompt Guard is gated) and library features change quickly; check current docs as you install each one.

## 10. Repo layout

```
docylsis/
  pyproject.toml           # pinned dependencies, uv lockfile
  docker-compose.yml       # Qdrant
  alembic.ini
  .env.example             # no real keys
  src/docylsis/
    config.py
    db/                    # SQLAlchemy models, repositories, migrations
    workspace/             # upload, ownership, sensitivity, delete
    ingestion/             # validate, parse, chunk, scan, embed, index
    retrieval/             # dense, sparse, rrf, rerank, filters
    generation/            # prompts, model clients (Ollama, Anthropic SDK), context builder, citations
    analysis/              # Analyze mode
    routing/               # evidence check, complexity rules, privacy rules, escalation
    security/              # Prompt Guard wrapper, scan status, sanitizer, canary check
    tracing/               # span() helper, spans table access
    api/                   # FastAPI routes
  ui/                      # Streamlit app and dashboard
  eval/
    gold/  attacks/  runs/
    run_retrieval.py  run_routing.py  run_security.py
  tests/                   # unit and integration, mocked LLM
  docs/decisions/          # one note per component
```

## 11. Build order, with definitions of done

| Step | Build | Done when |
|---|---|---|
| 0 | Skeleton: repo, `uv` lockfile, config, logging with request IDs, SQLAlchemy models and first Alembic migration, `span()` helper, chunk payload schema, CI with a mocked LLM, start the CUAD gold set (first 20 questions) | Tests pass locally and in CI; a request writes spans |
| 1 | Ingestion: upload with sensitivity, validation, Docling, chunking, stub scan fields, embeddings, Qdrant, delete workspace | An uploaded PDF yields chunks with page and section; delete removes everything |
| 2 | Retrieval: dense, BM25, hybrid with your own RRF, metrics code, ACL filter in every query | Retrieval tests pass, including user isolation; Experiment 1 arms without rerank run |
| 3 | Reranking in normal Ask mode | Ask mode returns a consistent ranked context |
| 4 | Evidence-sufficiency check | Threshold calibrated on dev including unanswerable questions; abstention precision and recall reported |
| 5 | Context assembly and token budgeting | Deduplicated context fits the model; kept and dropped chunks traced |
| 6 | Ollama basic RAG | Local answers with structured citations |
| 7 | Deterministic source and citation verifier | Validated citations and abstention |
| 8 | Sensitivity: per-document flag, local-only query toggle, pattern check, privacy routing | Any sensitive chunk in context keeps the whole request local, including on escalation rebuild; tested |
| 9 | Remote model client (Anthropic SDK) and the rules-based router with one-time escalation | Each decision has a reason; escalation rebuilds context |
| 10 | Real Prompt Guard replaces the stub; fail-closed filtering verified | Unscanned and flagged chunks are unavailable to retrieval |
| 11 | Analyze mode | Summary and schema extraction with quotes and pages through the fail-closed chunk filter; skipped sections reported; evaluated on a small gold set |
| 12 | Complete tracing and the dashboard | Latency, cost, escalation and verifier-failure views |
| 13 | Run the three experiments | Reproducible results on the held-out test set |
| 14 | Write-up: README with results first, decision notes, threat model, diagram, 2-minute demo | A stranger can run it locally |
| Bonus | Calculator, thin web search, MCP server demo | Each with its own test and measured result |

Notes: finish the gold set before step 4. Until step 10, use only your own trusted test documents. Tracing is incremental, not a final step.

## 12. Environment checklist

- **Keys and accounts:** Anthropic API key with a monthly cap; Hugging Face account with access to Prompt Guard 2 (gated, request early).
- **Software (Windows):** Python (a version your pinned dependencies support), `uv`, Git, Docker Desktop with WSL2 (Qdrant only), Ollama, VS Code.
- **Machine:** cap WSL2 memory in `.wslconfig`; keep 20 to 30 GB free; GPU for Ollama, encoders on CPU unless measured otherwise; explicit Ollama `num_ctx`.
- **Repo hygiene:** `.gitignore` (env files, uploads, caches, datasets, vector data), `.env.example`, lockfile, secret-scanning pre-commit hook. Never commit CUAD data.
- **Smoke test before Step 0:**
  1. `nvidia-smi` works and `torch.cuda.is_available()` is True.
  2. A small Ollama model runs; note tokens per second.
  3. A Qdrant container starts.
  4. BGE-small embeds a sentence on CPU.
  5. One Claude API call returns through the Anthropic SDK.

Hardware: i5-13420H, RTX 3050 4 GB VRAM, 16 GB RAM, Windows. Do not expect 7B+ models to run comfortably; use external APIs for complex reasoning.

## 13. Resume framing (fill in only measured numbers)

- Built an upload-on-demand RAG system (Docling, Qdrant, dense + BM25 with RRF, cross-encoder reranking); hybrid + rerank improved nDCG@10 from [x] to [y] over dense-only on a [N]-question gold set.
- Designed a rules-based router (Ollama + Claude) with an evidence-sufficiency gate and verifier-driven single escalation; handled [X]% of queries locally, cutting API cost by [Y]% at [Z]% of remote-only answer quality, P95 latency [L] s.
- Implemented privacy-aware routing: sensitive documents are processed locally only, enforced by tests.
- Built fail-closed injection defenses (ingestion-time Prompt Guard scan, flagged and unscanned chunks excluded, delimiting, citation verification, sanitization); attack success fell from [a] of [N] to [b] of [N] on a labeled attack set, with residual failures documented.
- Built custom span-based tracing in SQLite that records retries and escalations and drives the cost and latency analysis.

Interview prep, per component: why this, what else did you consider, what did the numbers say, what failed. Your decision notes hold the answers.

## 14. Start prompt for the building chat

```
Act as an experienced AI engineer and technical mentor. We are building Docylsis from scratch, one step at a time, never the whole app in one response. I must be able to explain every part in an interview, so we write the core pieces together in plain, readable custom Python and avoid frameworks that hide them. The attached Docylsis_v1_Build_Spec.md is the single source of truth. Follow its build order, locked decisions, data model and definitions of done. If a step would force a change to the spec, tell me before proceeding.

For each step: explain the purpose and how it fits the existing code, why this approach and what alternatives, give working Python with Windows commands, include error handling and tests, show how to verify it works, state limitations, and say which table or number it contributes to my README. Add a short decision note for each new technology. Add tracing spans as each step is built. Stop after each step and wait for my confirmation.

START with Step 0 only. Ask me for any decision you need first.
```
