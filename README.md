# Docylsis

Private-workspace document Q&A with citations, privacy-aware local/remote routing, a deterministic verifier and custom tracing. Spec: `Docylsis_v1.1_Build_Spec.md`.

Results go here once measured (spec §13).

## Run locally (Windows)

```
uv sync
uv run alembic upgrade head
uv run pytest
uv run uvicorn docylsis.api.main:app --reload
curl.exe -H "X-Request-ID: demo-1" http://127.0.0.1:8000/health
uv run python scripts/show_spans.py demo-1
```

Evaluation data: `uv run python scripts/download_cuad.py` (CUAD v1, CC BY 4.0, The Atticus Project; kept out of git).
