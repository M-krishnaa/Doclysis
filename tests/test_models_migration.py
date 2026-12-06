import pytest
from sqlalchemy import inspect, text
from sqlalchemy.exc import IntegrityError

from docylsis.db.models import Document, Workspace
from docylsis.db.session import get_engine, get_sessionmaker


def test_migration_creates_spec_tables():
    tables = set(inspect(get_engine()).get_table_names())
    assert {"workspaces", "documents", "spans", "eval_runs", "alembic_version"} <= tables


def test_spans_columns_match_spec():
    cols = {c["name"] for c in inspect(get_engine()).get_columns("spans")}
    assert cols == {"request_id", "span_id", "parent_id", "step", "start_ts", "end_ts",
                    "duration_ms", "status", "attributes"}


def test_wal_mode_enabled():
    with get_engine().connect() as conn:
        assert conn.execute(text("PRAGMA journal_mode")).scalar() == "wal"


def test_document_requires_existing_workspace():
    with get_sessionmaker()() as s:
        s.add(Document(id="DOC001", workspace_id="NOPE", owner="user_a",
                       filename="a.pdf", content_hash="x"))
        with pytest.raises(IntegrityError):
            s.commit()


def test_deleting_workspace_cascades_to_documents():
    Session = get_sessionmaker()
    with Session() as s:
        s.add(Workspace(id="WS001", owner="user_a"))
        s.flush()  # no ORM relationship, so insert the parent explicitly first
        s.add(Document(id="DOC001", workspace_id="WS001", owner="user_a",
                       filename="a.pdf", content_hash="x"))
        s.commit()
    with get_engine().begin() as conn:
        conn.execute(text("DELETE FROM workspaces WHERE id='WS001'"))
        assert conn.execute(text("SELECT count(*) FROM documents")).scalar() == 0
