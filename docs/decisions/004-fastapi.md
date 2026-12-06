# 004 FastAPI

- **Problem:** an HTTP entry point for upload, Ask and Analyze, with a per-request ID that every log line and span carries.
- **How it works:** an ASGI app; the `request_context` middleware reads `X-Request-ID` (accepted only if it matches `[A-Za-z0-9._-]{1,64}`, else a UUID is generated), stores it in a ContextVar, opens the root span `http.request`, and echoes the ID in the response. ContextVars are copied into the endpoint's task/thread, so nested spans see the same ID with no argument passing.
- **Why:** Pydantic-native validation, automatic OpenAPI docs, `TestClient` for in-process tests.
- **Alternative:** Flask (no native async or Pydantic); Streamlit only (UI and logic tangled, hard to test).
- **Test:** `tests/test_api.py`: `/health` writes two linked spans with the given request ID; missing or unsafe IDs are replaced; 404s are traced.
