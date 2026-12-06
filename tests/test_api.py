from fastapi.testclient import TestClient
from sqlalchemy import select

from docylsis.api.main import app, resolve_request_id
from docylsis.db.models import Span
from docylsis.db.session import get_sessionmaker


def spans_for(request_id: str) -> dict[str, Span]:
    with get_sessionmaker()() as s:
        return {r.step: r for r in s.scalars(select(Span).where(Span.request_id == request_id))}


def test_health_request_writes_linked_spans():
    resp = TestClient(app).get("/health", headers={"X-Request-ID": "demo-1"})
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "db_ok": True}
    assert resp.headers["X-Request-ID"] == "demo-1"

    spans = spans_for("demo-1")
    assert set(spans) == {"http.request", "health.check"}
    root, child = spans["http.request"], spans["health.check"]
    assert child.parent_id == root.span_id
    assert root.attributes == {"method": "GET", "path": "/health", "status_code": 200}
    assert child.attributes == {"db_ok": True}


def test_request_id_generated_when_missing():
    resp = TestClient(app).get("/health")
    rid = resp.headers["X-Request-ID"]
    assert len(rid) == 36 and spans_for(rid)


def test_unsafe_request_id_replaced():
    assert resolve_request_id("x" * 65) != "x" * 65
    assert resolve_request_id("a b<script>") != "a b<script>"
    assert resolve_request_id("ok-id_1.2") == "ok-id_1.2"


def test_unknown_route_still_traced():
    resp = TestClient(app).get("/nope", headers={"X-Request-ID": "r404"})
    assert resp.status_code == 404
    assert spans_for("r404")["http.request"].attributes["status_code"] == 404
