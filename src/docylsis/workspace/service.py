"""Workspaces and documents (Steps 1a, 1d): ownership, validation, safe storage,
replacement and deletion.

Everything here is plain functions over a SQLAlchemy session, so the API layer
only translates HTTP <-> these calls and the logic is testable without HTTP.

Upload flow:
    owned workspace? -> validate (name, type, size) -> hash -> same name already here?
        same hash      -> no-op, return the existing row
        different hash -> write the new version's file, status "replacing"; the caller
                          schedules indexing, which swaps versions only on success
        new name       -> write file, insert row (file removed again if the insert fails)

Files live at uploads/<workspace>/<document>/v<version>/<filename>.

Delete order: Qdrant points -> database rows -> files and parse cache entries. If Qdrant fails, nothing is
deleted (StoreUnavailable), so a search point never outlives its database row.
"""

import hashlib
import re
import shutil
import unicodedata
import uuid
from pathlib import Path, PureWindowsPath

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from docylsis.db.models import Document, Workspace
from docylsis.ingestion import parse_cache
from docylsis.tracing import span


class UploadRejected(Exception):
    """A client error with the HTTP status the API should return."""

    def __init__(self, status_code: int, reason: str):
        super().__init__(reason)
        self.status_code = status_code
        self.reason = reason


class StoreUnavailable(Exception):
    """The search store could not delete; nothing else was deleted either."""


class DocumentNotFound(Exception):
    """Missing document, or one in a workspace the caller does not own."""


class WorkspaceNotFound(Exception):
    """Raised for a missing workspace AND for one owned by someone else,
    so a caller cannot probe which workspace IDs exist."""


# Statuses during which a document's files and points are still being written.
BUSY_STATUSES = {"stored", "indexing", "replacing"}


def document_path(uploads_dir: Path, workspace_id: str, document_id: str, version: int,
                  filename: str) -> Path:
    path = uploads_dir / workspace_id / document_id / f"v{version}" / filename
    legacy = uploads_dir / workspace_id / document_id / filename  # Step 1a layout
    if version == 1 and not path.exists() and legacy.exists():
        return legacy
    return path


def content_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def new_id(prefix: str) -> str:
    return f"{prefix}{uuid.uuid4().hex[:8].upper()}"


def create_workspace(session: Session, owner: str) -> Workspace:
    ws = Workspace(id=new_id("WS"), owner=owner)
    session.add(ws)
    session.commit()
    return ws


def get_owned_workspace(session: Session, owner: str, workspace_id: str) -> Workspace:
    ws = session.get(Workspace, workspace_id)
    if ws is None or ws.owner != owner:
        raise WorkspaceNotFound(workspace_id)
    return ws


# --- validation -------------------------------------------------------------

_UNSAFE_CHARS = re.compile(r"[^\w .,()&'-]")
# Windows refuses these names even with an extension (CON.pdf, nul.pdf, ...).
_WINDOWS_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)),
                     *(f"LPT{i}" for i in range(1, 10))}


def safe_filename(raw: str) -> str:
    """Reduce a client-supplied name to a plain .pdf file name that is safe on disk.

    Drops any directory part (both / and \\ separators), normalizes Unicode,
    replaces unusual characters, and avoids Windows reserved device names.
    Commas, spaces and parentheses are kept because real contract names use them.
    """
    name = PureWindowsPath(raw.replace("/", "\\")).name  # last path component only
    name = unicodedata.normalize("NFKC", name)
    name = _UNSAFE_CHARS.sub("_", name).strip(" .")
    if not name.lower().endswith(".pdf") or len(name) <= len(".pdf"):
        raise UploadRejected(415, "only .pdf files are accepted")
    stem = name[: -len(".pdf")]
    if stem.split(".")[0].upper() in _WINDOWS_RESERVED:
        name = f"_{name}"
    if len(name) > 200:
        name = name[: 200 - len(".pdf")] + ".pdf"
    return name


def validate_pdf_bytes(data: bytes, max_bytes: int) -> None:
    if not data:
        raise UploadRejected(400, "file is empty")
    if len(data) > max_bytes:
        raise UploadRejected(413, f"file is larger than {max_bytes} bytes")
    # The extension is only a claim; the header is what makes it a PDF.
    if not data.startswith(b"%PDF-"):
        raise UploadRejected(415, "file content is not a PDF")


# --- upload -----------------------------------------------------------------

def upload_document(
    session: Session,
    *,
    owner: str,
    workspace_id: str,
    filename: str,
    data: bytes,
    sensitive: bool,
    uploads_dir: Path,
    max_bytes: int,
) -> tuple[Document, str]:
    """Store one uploaded PDF. Returns (document, outcome), outcome one of
    "new", "duplicate", "replace". For "replace" the row still describes the old
    version; doc.version + 1 is the new one."""
    ws = get_owned_workspace(session, owner, workspace_id)

    with span("ingest.validate", size_bytes=len(data)):
        name = safe_filename(filename)
        validate_pdf_bytes(data, max_bytes)
        digest = content_hash(data)

    with span("ingest.store", workspace_id=ws.id, content_hash=digest[:12]) as attrs:
        existing = session.scalar(
            select(Document).where(Document.workspace_id == ws.id, Document.filename == name)
        )
        if existing is not None:
            attrs["document_id"] = existing.id
            if existing.content_hash == digest:
                if existing.sensitive != sensitive:
                    # Same file, other sensitivity: refuse rather than silently keep the old
                    # flag. Changing it in place would mean rewriting every chunk payload.
                    attrs["outcome"] = "sensitivity_conflict"
                    raise UploadRejected(409, "this file is already uploaded with a different sensitivity "
                                              "setting; delete it and upload it again to change it")
                attrs["outcome"] = "duplicate"
                return existing, "duplicate"
            if existing.status in BUSY_STATUSES:
                raise UploadRejected(409, "this document is still being processed; try again when it is ready")
            new_version = existing.version + 1
            path = document_path(uploads_dir, ws.id, existing.id, new_version, name)
            _write_atomic(path, data)
            existing.status = "replacing"
            try:
                session.commit()
            except BaseException:
                session.rollback()
                shutil.rmtree(path.parent, ignore_errors=True)
                raise
            attrs.update(outcome="replace", new_version=new_version)
            return existing, "replace"

        doc = Document(id=new_id("DOC"), workspace_id=ws.id, owner=owner, filename=name,
                       content_hash=digest, version=1, sensitive=sensitive,
                       status="stored")
        attrs.update(document_id=doc.id, outcome="new", sensitive=sensitive)

        doc_dir = uploads_dir / ws.id / doc.id
        try:
            _write_atomic(document_path(uploads_dir, ws.id, doc.id, 1, name), data)
            session.add(doc)
            session.commit()
        except IntegrityError:
            session.rollback()
            shutil.rmtree(doc_dir, ignore_errors=True)
            raise UploadRejected(409, "a file with this name was uploaded at the same time")
        except BaseException:
            session.rollback()
            shutil.rmtree(doc_dir, ignore_errors=True)  # no orphan files without a row
            raise
        return doc, "new"


# --- delete -----------------------------------------------------------------

def delete_document(session: Session, store, *, owner: str, workspace_id: str, document_id: str,
                    uploads_dir: Path, cache_dir: Path) -> None:
    ws = get_owned_workspace(session, owner, workspace_id)
    doc = session.get(Document, document_id)
    if doc is None or doc.workspace_id != ws.id:
        raise DocumentNotFound(document_id)
    with span("delete.document", workspace_id=ws.id, document_id=doc.id) as attrs:
        attrs["points"] = _delete_points(lambda: store.count_document(doc.id),
                                         lambda: store.delete_document(doc.id))
        owner_, digest = doc.owner, doc.content_hash
        session.delete(doc)
        session.commit()
        attrs["files"] = _remove_tree(uploads_dir / ws.id / doc.id)
        attrs["cache_entries"] = parse_cache.remove(cache_dir, owner_, digest)


def delete_workspace(session: Session, store, *, owner: str, workspace_id: str,
                     uploads_dir: Path, cache_dir: Path) -> None:
    ws = get_owned_workspace(session, owner, workspace_id)
    with span("delete.workspace", workspace_id=ws.id) as attrs:
        attrs["points"] = _delete_points(lambda: store.count("workspace_id", ws.id),
                                         lambda: store.delete_workspace(ws.id))
        cached = [(d.owner, d.content_hash) for d in session.query(Document).filter_by(workspace_id=ws.id)]
        attrs["documents"] = session.query(Document).filter_by(workspace_id=ws.id).delete()
        session.delete(ws)
        session.commit()
        attrs["files"] = _remove_tree(uploads_dir / ws.id)
        attrs["cache_entries"] = sum(parse_cache.remove(cache_dir, o, h) for o, h in cached)


def _delete_points(count, delete) -> int:
    try:
        n = count()
        delete()
        return n
    except Exception as exc:
        raise StoreUnavailable(str(exc)) from exc


def _remove_tree(path: Path) -> int:
    """Delete a folder; returns how many files it held. Missing folder is fine."""
    if not path.exists():
        return 0
    n = sum(1 for p in path.rglob("*") if p.is_file())
    shutil.rmtree(path)
    return n


def _write_atomic(path: Path, data: bytes) -> None:
    """Write to a temp name, then rename: readers never see a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_bytes(data)
    tmp.replace(path)
