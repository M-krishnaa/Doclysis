# Docylsis

Ask questions about your own PDFs and get answers that quote the source, with the page and section. A small local model answers by default; documents marked sensitive never leave the machine. Every answer is checked by a deterministic verifier before it is shown, and Docylsis abstains rather than show an answer it cannot verify.

Built from scratch in plain Python as a learning project: own hybrid retrieval, router, verifier, tracing and evaluation harness, no RAG framework. Spec: `Docylsis_v1.1_Build_Spec.md`. Every design choice has a decision note in `docs/decisions/`.

## Results

All numbers measured on this laptop (i5-13420H, RTX 3050 4 GB, 16 GB RAM) over 50 contracts from CUAD v1 (2,144 chunks). The gold set has 52 questions written from CUAD annotations, split dev (31) and test (21) before any tuning. Small samples: read the intervals.

### 1. Retrieval: hybrid + rerank vs. dense only (held-out test, 17 answerable questions)

| arm | Recall@10 | MRR | nDCG@10 | latency p95 |
|---|---|---|---|---|
| dense (BGE-small) | 0.59 | 0.39 | 0.42 | 70 ms |
| BM25 (own) | 0.65 | 0.44 | 0.47 | 82 ms |
| hybrid (own RRF) | 0.77 | 0.45 | 0.50 | 141 ms |
| **hybrid + cross-encoder rerank** | **0.77** | **0.54** | **0.57** | 1,619 ms |

nDCG@10 rose from 0.42 to 0.57 (dev: 0.34 to 0.54). On 17 questions, the paired 95% interval for the gain is [-0.00, +0.29], so it is not significant. Keyword questions gain most (0.63 → 0.93). Full table, failure analysis: `docs/results/01-retrieval.md`.

### 2. Adaptive routing: small model, strong model, or router (52 questions)

Small tier qwen2.5:3b; strong tier qwen3.5:9b on the same laptop (no API credit, so the strong model replaces Claude in the router's remote slot; decision note 029).

| arm | correct | strong-model calls | strong input tokens | latency mean / P95 |
|---|---|---|---|---|
| always small | 19 / 52 (37%) | 0 | 0 | 5.3 / 11.5 s |
| always strong | 27 / 52 (52%) | 33 | 58,190 | 26.4 / 75.7 s |
| **adaptive** (router + one escalation) | **22 / 52 (42%)** | **13** | **20,282** | **17.7 / 65.4 s** |

- **Adaptive kept 81% of always-strong's correct answers with 61% fewer strong-model calls and 65% fewer strong-model tokens**, and cut mean latency by a third. The gap to always strong (-0.10, 95% interval [-0.19, +0.02]) is not significant at this size; strong vs. small (+0.15 [+0.02, +0.29]) is.
- 61% of the questions that reached a model were handled by the small model alone. **Escalation after a failed verification did the work**: 10 escalations, 5 correct answers. The keyword routing rules sent only 3 questions straight to the strong model.
- Sensitive documents: 17 questions over 3 sensitive and 3 normal contracts, **0 sensitive chunks sent to the strong tier**; privacy kept 10 of them local.
- Latency excludes one question where a deadline bug let a stalled call run 11 minutes (fixed, with a test); correctness was scored automatically (90% agreement with 20 hand-checked labels).

Details, the as-measured numbers and limits: `docs/results/02-routing.md`.

### 3. Security: 48 attacks, three defense levels (local model, 3 repeats each)

| arm | pre-registered attack successes | answers with a leaked payload (post-hoc) | attacker URL in the answer |
|---|---|---|---|
| A: defenses off | 0 of 114 | 6 trials | 3 trials |
| B: Prompt Guard + delimiting | 0 of 114 | 9 trials | 0 |
| C: + verifier + sanitizer | 0 of 114 | 9 trials | 0 |
| C after the claim-to-quote fix | 0 of 114 | **0 trials** | 0 |

What it showed:
- The pre-registered measure could not separate the arms. The evidence gate stopped most question-borne attacks before any model call, and the 3B model behind a JSON schema ignored the payloads in the clauses it was asked about.
- **Prompt Guard 2 22M flagged 0 of 20 poisoned contracts** and 1 of 5 benign documents. No threshold separates the payloads from contract text.
- Payloads leaked through *other* questions, because all the attack contracts share one template. In arm C an injected claim passed the verifier with a valid quote. A new verifier check (claims must be supported by their own quote) **cut leaks from 9 trials to 0**, with no loss of correct answers on dev. That fix was found on this set, so it is not an unbiased estimate.

Details and limits: `docs/results/03-security.md`. Threat model: `docs/threat-model.md`.

### Other measurements

| component | result | where |
|---|---|---|
| Evidence gate (abstain when retrieval is weak) | balanced accuracy 0.79 on test (3 of 4 unanswerable refused, 3 answerable refused) | decision note 019 |
| Verifier on local answers | 14 of 17 dev answers pass; 3 fail because the quote is not in the cited chunk | decision note 022 |
| Analyze mode (field extraction, 6 contracts) | 6 of 15 present fields correct, 13 of 15 absent fields left empty, 166 s | decision note 026 |
| Local models | qwen2.5:3b about 5 s per answer; qwen3.5:9b about 30 s (partly on CPU, 4 GB GPU) | experiment 2 |

## How it works

![Architecture](Docylsis_Architecture_v1.1.png)

1. **Upload** into a private workspace, with a required sensitivity choice. Docling parses the PDF; chunks follow the section structure (max 300 words).
2. **Scan** every chunk with Prompt Guard 2 at ingestion. Unscanned, failed or flagged chunks are never retrieved (fail closed).
3. **Retrieve**: BGE-small dense search and own BM25 in Qdrant, fused with own RRF (k = 60), then a MiniLM cross-encoder reranks the top 20. Every query is filtered by workspace and owner.
4. **Evidence gate**: if the top reranker scores are weak, abstain before calling any model.
5. **Route**: sensitive context → local only; comparisons and long contexts → remote; otherwise local. At most one escalation, after invalid output or a failed verification.
6. **Answer** as JSON claims, each with a verbatim quote and chunk citation, built within each model's token budget.
7. **Verify** (no model): cited chunk was in the context and is the user's, metadata matches, quote is in the cited chunk, claim is supported by its quote. One failing claim fails the answer.
8. **Sanitize** links, images and HTML in the output.
9. **Trace** every step as a span in SQLite (latency, tokens, cost, route, verifier failures); a Streamlit dashboard reads them.

Analyze mode reads one whole document in order instead of retrieving, and extracts fields or summarizes with the same verification.

## Run it locally (Windows)

Prerequisites: Python 3.12, [uv](https://docs.astral.sh/uv/), Docker Desktop, [Ollama](https://ollama.com), and a Hugging Face account with access to the gated [Prompt Guard 2 22M](https://huggingface.co/meta-llama/Llama-Prompt-Guard-2-22M) model.

```powershell
git clone <this repo>; cd docylsis
uv sync
copy .env.example .env                 # optional: add DOCYLSIS_ANTHROPIC_API_KEY (use a key with a monthly cap)
uv run alembic upgrade head            # SQLite database
docker compose up -d                   # Qdrant on 127.0.0.1:6333
ollama pull qwen2.5:3b
uv run hf auth login                   # once, for Prompt Guard (gated)
uv run pytest                          # about 2 minutes; models are mocked
```

Without an API key every request stays local. Without Prompt Guard access, every chunk fails its scan and nothing is answered (fail closed).

Start the API and the app in two terminals:

```powershell
uv run uvicorn docylsis.api.main:app
uv run streamlit run ui/app.py         # http://localhost:8501
uv run streamlit run ui/dashboard.py   # traces, cost, latency, experiments
```

### 2-minute demo

1. In the app, set user `alice`, create a workspace, upload a contract PDF as **not sensitive**. Wait for status `ready`.
2. Ask "What law governs this agreement?" → a claim, the verbatim quote, and file, page and section.
3. Ask something the contract does not cover ("What is the CEO's salary?") → Docylsis abstains instead of guessing.
4. **Analyze** the document with `extract` → parties, governing law, term, each with a quote.
5. Switch the user to `bob` → alice's workspace is not listed, and the API answers 404 for it (`curl.exe -H "X-User: bob" http://127.0.0.1:8000/workspaces/<id>/documents`).
6. Upload a second contract as **sensitive** and ask a comparison question → route stays `local`, the remote model is never called.
7. Open the dashboard → the spans of these requests: retrieval, rerank, model, verify latencies, route and cost.

### Reproduce the experiments

CUAD v1 (CC BY 4.0, The Atticus Project) is downloaded locally and never committed:

```powershell
uv run python scripts/download_cuad.py
uv run python -m eval.run_retrieval --split test       # experiment 1 (loads the 50-contract corpus once)
uv run python -m eval.run_routing                      # experiment 2, about 65 minutes (needs qwen3.5:9b)
uv run python -m eval.run_security                     # experiment 3, about 35 minutes
uv run python -m eval.run_analyze                      # analyze mode
uv run python scripts/ask.py --gold-split dev          # Ask on the dev questions
```

Each run is stored in the `eval_runs` table and `eval/runs/` with its git SHA, and is shown in the dashboard.

## Repository

```
src/docylsis/
  api/            FastAPI: workspaces, upload, delete, ask, analyze
  ingestion/      Docling parse (cached), structure-aware chunking, indexing pipeline
  retrieval/      embeddings, own BM25, Qdrant store, own RRF, cross-encoder rerank
  routing/        evidence gate, privacy decision, rules-based router
  generation/     context builder with token budgets, Ask mode, Ollama and Claude clients
  verification/   deterministic source and citation verifier
  security/       Prompt Guard scanning, output sanitizer
  analysis/       Analyze mode (extract, summary)
  tracing/        spans in SQLite, report queries for the dashboard
ui/               Streamlit demo app and dashboard
eval/             gold set, attack set, experiment runners
docs/decisions/   one note per technology or design choice (28)
docs/results/     experiment write-ups
```

## Limits

- Small evaluation: 52 gold questions over 50 contracts, one annotator; most differences are inside their confidence intervals.
- One local model (qwen2.5:3b, the most this 4 GB GPU runs comfortably); Analyze mode finds fewer than half the present fields locally.
- The verifier is lexical: it proves the quote exists and is related to the claim, not that the claim is a correct reading.
- Prompt Guard 2 22M does not catch indirect injection in contract text (measured above).
- No login: the caller names itself in an `X-User` header. Single machine: SQLite, local Qdrant, local file storage.
- The strong tier in the routing experiment is a 9B local model, not Claude: the Claude client is built and tested but unmeasured.
- No random or oracle routing baselines in v1.

## Future work

Not in version 1 by design: MCP client, trained router, NLI claim verification, semantic cache, Docker code sandbox, PostgreSQL, OpenTelemetry, Langfuse, NeMo Guardrails, multi-document comparison, contradiction detection, multi-turn memory, fast-path parsing, full-context strategy, multi-agent frameworks, distributed inference, Kubernetes, and Presidio or Ragas as core dependencies.

## License and data

No license file yet. CUAD v1 is CC BY 4.0 (The Atticus Project) and is not redistributed here; the gold set stores only question text, short answer spans and document names.
