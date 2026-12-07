"""Workspaces and document upload (Step 1a): ownership, validation, safe storage.

Everything here is plain functions over a SQLAlchemy session, so the API layer
only translates HTTP <-> these calls and the logic is testable without HTTP.

Upload flow:
    owned workspace? -> validate (name, type, size) -> hash -> same name already here?
        same hash      -> no-op, return the existing row
        different hash -> 409 until Step 1d adds replacement
        new name       -> write file, insert row (file removed again if the insert fails)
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
from docylsis.tracing import span


class UploadRejected(Exception):
    """A client error with the HTTP status the API should return."""

    def __init__(self, status_code: int, reason: str):
        super().__init__(reason)
        self.status_code = status_code
        self.reason = reason


class WorkspaceNotFound(Exception):
    """Raised for a missing workspace AND for one owned by someone else,
    so a caller cannot probe which workspace IDs exist."""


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
) -> tuple[Document, bool]:
    """Store one uploaded PDF. Returns (document, duplicate)."""
    ws = get_owned_workspace(session, owner, workspace_id)

    with span("ingest.validate", size_bytes=len(data)):
        name = safe_filename(filename)
        validate_pdf_bytes(data, max_bytes)
        content_hash = hashlib.sha256(data).hexdigest()

    with span("ingest.store", workspace_id=ws.id, content_hash=content_hash[:12]) as attrs:
        existing = session.scalar(
            select(Document).where(Document.workspace_id == ws.id, Document.filename == name)
        )
        if existing is not None:
            attrs["document_id"] = existing.id
            if existing.content_hash == content_hash:
                attrs["duplicate"] = True
                return existing, True
            raise UploadRejected(409, "a different file with this name exists; "
                                      "replacing documents arrives in step 1d")

        doc = Document(id=new_id("DOC"), workspace_id=ws.id, owner=owner, filename=name,
                       content_hash=content_hash, version=1, sensitive=sensitive,
                       status="stored")
        attrs.update(document_id=doc.id, duplicate=False, sensitive=sensitive)

        doc_dir = uploads_dir / ws.id / doc.id
        try:
            _write_atomic(doc_dir / name, data)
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
        return doc, False


def _write_atomic(path: Path, data: bytes) -> None:
    """Write to a temp name, then rename: readers never see a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_bytes(data)
    tmp.replace(path)
