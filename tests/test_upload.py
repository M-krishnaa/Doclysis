import hashlib

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from docylsis.api.main import app
from docylsis.config import get_settings
from docylsis.db.models import Document, Span
from docylsis.db.session import get_sessionmaker
from docylsis.workspace.service import UploadRejected, safe_filename

PDF = b"%PDF-1.4\n1 0 obj<<>>endobj\ntrailer<<>>\n%%EOF\n"
CUAD_NAME = "FTENETWORKS,INC_02_18_2016-EX-99.4-STRATEGIC ALLIANCE AGREEMENT.PDF"


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


def make_workspace(client: TestClient, user: str = "user_a") -> str:
    resp = client.post("/workspaces", headers={"X-User": user})
    assert resp.status_code == 201
    return resp.json()["id"]


def upload(client, ws, *, user="user_a", name="contract.pdf", data=PDF, sensitive="false",
           request_id=None):
    headers = {"X-User": user}
    if request_id:
        headers["X-Request-ID"] = request_id
    form = {} if sensitive is None else {"sensitive": sensitive}
    return client.post(f"/workspaces/{ws}/documents", headers=headers,
                       files={"file": (name, data, "application/pdf")}, data=form)


def count_documents() -> int:
    with get_sessionmaker()() as s:
        return s.scalar(select(func.count()).select_from(Document))


# --- happy path ----------------------------------------------------------------

def test_upload_stores_row_file_and_spans(client):
    ws = make_workspace(client)
    resp = upload(client, ws, name=CUAD_NAME, sensitive="true", request_id="up-1")
    assert resp.status_code == 201, resp.text
    body = resp.json()
    assert body["filename"] == CUAD_NAME  # real contract names keep their commas
    assert body["sensitive"] is True and body["version"] == 1 and body["status"] == "stored"

    with get_sessionmaker()() as s:
        doc = s.get(Document, body["document_id"])
        assert doc.owner == "user_a" and doc.workspace_id == ws and len(doc.content_hash) == 64
        spans = {r.step: r for r in s.scalars(select(Span).where(Span.request_id == "up-1"))}
    stored = get_settings().uploads_dir / ws / doc.id / "v1" / CUAD_NAME
    assert stored.read_bytes() == PDF
    assert {"ingest.validate", "ingest.store"} <= set(spans)
    assert spans["ingest.store"].attributes["document_id"] == doc.id
    assert spans["ingest.validate"].parent_id == spans["http.request"].span_id


def test_same_file_again_is_noop(client):
    ws = make_workspace(client)
    first = upload(client, ws).json()
    again = upload(client, ws)
    assert again.status_code == 200
    assert again.json()["duplicate"] is True and again.json()["document_id"] == first["document_id"]
    assert count_documents() == 1


def set_status(doc_id: str, status: str) -> None:
    with get_sessionmaker()() as s:
        s.get(Document, doc_id).status = status
        s.commit()


def test_same_name_new_content_starts_replacement(client, indexer):
    ws = make_workspace(client)
    doc_id = upload(client, ws).json()["document_id"]
    set_status(doc_id, "ready")
    new = PDF + b"changed"
    resp = upload(client, ws, data=new)
    assert resp.status_code == 202
    assert resp.json()["version"] == 2 and resp.json()["status"] == "replacing"
    assert count_documents() == 1
    assert indexer.calls[-1] == (doc_id, {"new_version": 2, "new_hash": hashlib.sha256(new).hexdigest(),
                                          "new_sensitive": False})
    v2 = get_settings().uploads_dir / ws / doc_id / "v2" / "contract.pdf"
    assert v2.read_bytes() == new
    with get_sessionmaker()() as s:  # row still describes v1 until indexing succeeds
        assert s.get(Document, doc_id).version == 1


def test_replacement_carries_its_own_sensitivity(client, indexer):
    ws = make_workspace(client)
    doc_id = upload(client, ws, sensitive="false").json()["document_id"]
    set_status(doc_id, "ready")
    assert upload(client, ws, data=PDF + b"changed", sensitive="true").status_code == 202
    assert indexer.calls[-1][1]["new_sensitive"] is True


def test_same_file_with_other_sensitivity_is_refused(client):
    ws = make_workspace(client)
    doc_id = upload(client, ws, sensitive="false").json()["document_id"]
    resp = upload(client, ws, sensitive="true")
    assert resp.status_code == 409 and "sensitivity" in resp.json()["detail"]
    with get_sessionmaker()() as s:
        assert s.get(Document, doc_id).sensitive is False


def test_replacement_refused_while_busy(client):
    ws = make_workspace(client)
    upload(client, ws)                                   # status "stored": not indexed yet
    resp = upload(client, ws, data=PDF + b"changed")
    assert resp.status_code == 409 and count_documents() == 1


# --- validation ------------------------------------------------------------------

@pytest.mark.parametrize("name,data,status", [
    ("notes.txt", b"hello", 415),          # wrong extension
    ("fake.pdf", b"MZ\x90\x00binary", 415),  # extension says PDF, content does not
    ("empty.pdf", b"", 400),
])
def test_bad_files_rejected(client, name, data, status):
    ws = make_workspace(client)
    assert upload(client, ws, name=name, data=data).status_code == status
    assert count_documents() == 0


def test_oversized_file_rejected(client, monkeypatch):
    monkeypatch.setenv("DOCYLSIS_MAX_UPLOAD_BYTES", "100")
    get_settings.cache_clear()
    ws = make_workspace(client)
    assert upload(client, ws, data=PDF + b"x" * 200).status_code == 413
    assert count_documents() == 0


def test_sensitivity_choice_required(client):
    ws = make_workspace(client)
    assert upload(client, ws, sensitive=None).status_code == 422


def test_path_traversal_name_stays_inside_uploads(client):
    ws = make_workspace(client)
    resp = upload(client, ws, name="..\\..\\..\\Windows\\evil.pdf")
    assert resp.status_code == 201
    assert resp.json()["filename"] == "evil.pdf"
    root = get_settings().uploads_dir.resolve()
    files = [p.resolve() for p in root.rglob("*") if p.is_file()]
    assert len(files) == 1 and files[0].is_relative_to(root)


@pytest.mark.parametrize("raw,expected", [
    ("../../etc/passwd.pdf", "passwd.pdf"),
    ("C:\\Users\\x\\doc.PDF", "doc.PDF"),
    ("CON.pdf", "_CON.pdf"),
    ("a<b>c:d|e?.pdf", "a_b_c_d_e_.pdf"),
    ("  .hidden.pdf  ", "hidden.pdf"),
])
def test_safe_filename(raw, expected):
    assert safe_filename(raw) == expected


@pytest.mark.parametrize("raw", ["", ".pdf", "report.exe", "report.pdf.exe", "dir/"])
def test_safe_filename_rejects(raw):
    with pytest.raises(UploadRejected):
        safe_filename(raw)


# --- ownership -------------------------------------------------------------------

def test_other_users_workspace_looks_missing(client):
    ws = make_workspace(client, "user_a")
    resp = upload(client, ws, user="user_b")
    assert resp.status_code == 404  # same answer as a workspace that does not exist
    assert upload(client, "WSNOPE", user="user_b").status_code == 404
    assert count_documents() == 0


def test_missing_or_bad_user_header(client):
    assert client.post("/workspaces").status_code == 401
    assert client.post("/workspaces", headers={"X-User": "a b/c"}).status_code == 400


# --- failure cleanup -------------------------------------------------------------

def test_db_failure_leaves_no_orphan_file(client, monkeypatch):
    ws = make_workspace(client)

    def failing_commit(self):
        raise RuntimeError("disk full")

    with monkeypatch.context() as m, pytest.raises(RuntimeError):
        m.setattr(Session, "commit", failing_commit)
        upload(client, ws)
    assert not [p for p in get_settings().uploads_dir.rglob("*") if p.is_file()]
    assert count_documents() == 0


def test_new_upload_schedules_indexing_once(client, indexer):
    ws = make_workspace(client)
    first = upload(client, ws)
    assert first.status_code == 201
    assert indexer.calls == [first.json()["document_id"]]
    upload(client, ws)                      # same file again: no second indexing
    assert len(indexer.calls) == 1


def test_document_status_endpoint(client):
    ws = make_workspace(client)
    doc_id = upload(client, ws).json()["document_id"]
    resp = client.get(f"/workspaces/{ws}/documents/{doc_id}", headers={"X-User": "user_a"})
    assert resp.status_code == 200 and resp.json()["status"] == "stored"
    other = client.get(f"/workspaces/{ws}/documents/{doc_id}", headers={"X-User": "user_b"})
    assert other.status_code == 404
    missing = client.get(f"/workspaces/{ws}/documents/DOCNOPE", headers={"X-User": "user_a"})
    assert missing.status_code == 404


def test_lists_show_only_the_callers_own(client):
    """List endpoints used by the demo app: no other user's workspace or documents."""
    ws_a, ws_b = make_workspace(client, "user_a"), make_workspace(client, "user_b")
    doc = upload(client, ws_a).json()["document_id"]
    mine = [w["id"] for w in client.get("/workspaces", headers={"X-User": "user_a"}).json()]
    assert ws_a in mine and ws_b not in mine
    docs = client.get(f"/workspaces/{ws_a}/documents", headers={"X-User": "user_a"}).json()
    assert [d["document_id"] for d in docs] == [doc] and docs[0]["filename"] == "contract.pdf"
    assert client.get(f"/workspaces/{ws_a}/documents", headers={"X-User": "user_b"}).status_code == 404
