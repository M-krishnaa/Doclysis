"""Step 1 definition of done: delete removes everything (file, rows, Qdrant points)."""

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from docylsis.api.main import app
from docylsis.config import get_settings
from docylsis.db.models import Document, Workspace
from docylsis.db.session import get_sessionmaker
from docylsis.ingestion.parse import Block
from docylsis.ingestion.pipeline import IndexDeps, index_document
from tests.conftest import FakeEmbedder

PDF = b"%PDF-1.4\n1 0 obj<<>>endobj\ntrailer<<>>\n%%EOF\n"
BLOCKS = [Block(1, "list_item", "4 FEES."), Block(1, "text", "Corio pays a fee."),
          Block(2, "text", "Either party may terminate.")]
A = {"X-User": "user_a"}


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


def indexed_document(client, store, ws: str, name: str) -> str:
    """Upload through the API, then run the real pipeline (fake parser and embedder)."""
    resp = client.post(f"/workspaces/{ws}/documents", headers=A, data={"sensitive": "false"},
                       files={"file": (name, PDF + name.encode(), "application/pdf")})
    doc_id = resp.json()["document_id"]
    deps = IndexDeps(parse=lambda _p: BLOCKS, embedder=FakeEmbedder(), store=store)
    assert index_document(doc_id, deps) == "ready"
    return doc_id


def count(model) -> int:
    with get_sessionmaker()() as s:
        return s.scalar(select(func.count()).select_from(model))


def files_under(path) -> list:
    return [p for p in path.rglob("*") if p.is_file()] if path.exists() else []


def test_delete_workspace_removes_file_rows_and_points(client, store):
    ws = client.post("/workspaces", headers=A).json()["id"]
    doc_ids = [indexed_document(client, store, ws, n) for n in ("a.pdf", "b.pdf")]
    other_ws = client.post("/workspaces", headers=A).json()["id"]
    keep = indexed_document(client, store, other_ws, "c.pdf")
    root, cache = get_settings().uploads_dir, get_settings().cache_dir
    assert store.count("workspace_id", ws) > 0 and files_under(root / ws)
    assert len(files_under(cache / "user_a")) == 3

    assert client.delete(f"/workspaces/{ws}", headers=A).status_code == 204

    assert store.count("workspace_id", ws) == 0
    assert all(store.count_document(d) == 0 for d in doc_ids)
    assert not (root / ws).exists()
    assert len(files_under(cache / "user_a")) == 1   # only c.pdf, in the other workspace
    with get_sessionmaker()() as s:
        assert s.get(Workspace, ws) is None
        assert s.scalar(select(func.count()).select_from(Document).where(Document.workspace_id == ws)) == 0
    # the other workspace is untouched
    assert store.count_document(keep) > 0 and files_under(root / other_ws) and count(Document) == 1


def test_delete_document_removes_only_that_document(client, store):
    ws = client.post("/workspaces", headers=A).json()["id"]
    gone, kept = (indexed_document(client, store, ws, n) for n in ("a.pdf", "b.pdf"))
    assert client.delete(f"/workspaces/{ws}/documents/{gone}", headers=A).status_code == 204
    assert store.count_document(gone) == 0 and store.count_document(kept) > 0
    assert not (get_settings().uploads_dir / ws / gone).exists()
    assert len(files_under(get_settings().cache_dir / "user_a")) == 1
    assert client.get(f"/workspaces/{ws}/documents/{gone}", headers=A).status_code == 404
    assert client.get(f"/workspaces/{ws}/documents/{kept}", headers=A).status_code == 200


def test_other_user_cannot_delete(client, store):
    ws = client.post("/workspaces", headers=A).json()["id"]
    doc = indexed_document(client, store, ws, "a.pdf")
    b = {"X-User": "user_b"}
    assert client.delete(f"/workspaces/{ws}/documents/{doc}", headers=b).status_code == 404
    assert client.delete(f"/workspaces/{ws}", headers=b).status_code == 404
    assert store.count_document(doc) > 0 and count(Workspace) == 1


def test_store_failure_deletes_nothing(client, store, monkeypatch):
    ws = client.post("/workspaces", headers=A).json()["id"]
    doc = indexed_document(client, store, ws, "a.pdf")

    def down(*_a, **_k):
        raise ConnectionError("qdrant down")
    monkeypatch.setattr(store, "delete_workspace", down)
    assert client.delete(f"/workspaces/{ws}", headers=A).status_code == 503
    assert count(Workspace) == 1 and count(Document) == 1
    assert store.count_document(doc) > 0 and files_under(get_settings().uploads_dir / ws)


def test_delete_writes_span(client, store):
    from docylsis.db.models import Span
    ws = client.post("/workspaces", headers=A).json()["id"]
    indexed_document(client, store, ws, "a.pdf")
    client.delete(f"/workspaces/{ws}", headers=A)
    with get_sessionmaker()() as s:
        sp = s.scalars(select(Span).where(Span.step == "delete.workspace")).one()
    assert sp.attributes["documents"] == 1 and sp.attributes["files"] == 1 and sp.attributes["points"] == 2
    assert sp.attributes["cache_entries"] == 1
