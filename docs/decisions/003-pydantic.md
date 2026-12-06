# 003 Pydantic and pydantic-settings

- **Problem:** the Qdrant chunk payload must never drift (drift = re-index); config must come from env vars, not code.
- **How it works:** `ChunkPayload` declares every field and type; `extra="forbid"` rejects unknown keys, `Literal` restricts `scan_status`, `ge=1` guards `page`. Unscanned defaults are fail-closed (`scan_status="pending"`, `injection_detected=True`). `Settings` reads `DOCYLSIS_*` env vars and `.env`.
- **Why:** validation at the boundary with clear errors; FastAPI already uses it.
- **Alternative:** dataclasses + hand-written checks; JSON Schema only.
- **Test:** `tests/test_chunk_schema.py` (spec example round-trips; extra, missing and invalid fields rejected), `tests/test_config.py`.
