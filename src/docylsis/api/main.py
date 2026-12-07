"""FastAPI app. Step 0 has one route, /health, to prove that a request writes spans."""

import logging
import re
import uuid

from fastapi import FastAPI, Request, Response
from sqlalchemy import text

from docylsis.api.workspaces import router as workspaces_router
from docylsis.config import get_settings
from docylsis.db.session import get_engine
from docylsis.logging_setup import request_id_var, setup_logging
from docylsis.tracing import span

setup_logging(get_settings().log_level)
log = logging.getLogger(__name__)

app = FastAPI(title="Docylsis")
app.include_router(workspaces_router)

# A client-supplied request ID is untrusted input: accept only short, plain IDs.
_SAFE_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def resolve_request_id(header_value: str | None) -> str:
    if header_value and _SAFE_REQUEST_ID.match(header_value):
        return header_value
    return str(uuid.uuid4())


@app.middleware("http")
async def request_context(request: Request, call_next) -> Response:
    request_id = resolve_request_id(request.headers.get("X-Request-ID"))
    token = request_id_var.set(request_id)
    try:
        with span("http.request", method=request.method, path=request.url.path) as attrs:
            response = await call_next(request)
            attrs["status_code"] = response.status_code
        response.headers["X-Request-ID"] = request_id
        log.info("%s %s -> %s", request.method, request.url.path, response.status_code)
        return response
    finally:
        request_id_var.reset(token)


@app.get("/health")
def health() -> dict:
    with span("health.check") as attrs:
        try:
            with get_engine().connect() as conn:
                conn.execute(text("SELECT 1"))
            attrs["db_ok"] = True
        except Exception:
            log.exception("database check failed")
            attrs["db_ok"] = False
    return {"status": "ok" if attrs["db_ok"] else "degraded", "db_ok": attrs["db_ok"]}
