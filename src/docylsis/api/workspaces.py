"""HTTP routes for workspaces and uploads. Translation only: logic lives in docylsis.workspace.service.

There is no real login (spec section 3). The caller names itself in the X-User header,
which the UI's user selector will set. This makes isolation testable; it is not authentication.
"""

import re
from collections.abc import Callable, Iterator
from typing import Annotated

from fastapi import (APIRouter, BackgroundTasks, Depends, File, Form, Header, HTTPException,
                     Response, UploadFile)
from sqlalchemy.orm import Session

from docylsis.config import get_settings
from docylsis.db.models import Document
from docylsis.db.session import get_sessionmaker
from docylsis.ingestion.pipeline import get_indexer
from docylsis.workspace import service

router = APIRouter(prefix="/workspaces", tags=["workspaces"])

_SAFE_USER = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def get_session() -> Iterator[Session]:
    with get_sessionmaker()() as session:
        yield session


def current_user(x_user: Annotated[str | None, Header()] = None) -> str:
    if x_user is None:
        raise HTTPException(401, "X-User header required")
    if not _SAFE_USER.match(x_user):
        raise HTTPException(400, "invalid X-User")
    return x_user


SessionDep = Annotated[Session, Depends(get_session)]
UserDep = Annotated[str, Depends(current_user)]


@router.post("", status_code=201)
def create_workspace(session: SessionDep, user: UserDep) -> dict:
    ws = service.create_workspace(session, user)
    return {"id": ws.id, "owner": ws.owner}


@router.post("/{workspace_id}/documents", status_code=201)
async def upload_document(
    workspace_id: str,
    response: Response,
    session: SessionDep,
    user: UserDep,
    background: BackgroundTasks,
    indexer: Annotated[Callable[[str], str], Depends(get_indexer)],
    file: Annotated[UploadFile, File()],
    sensitive: Annotated[bool, Form()],  # required: the user must choose (spec section 3)
) -> dict:
    settings = get_settings()
    # Read at most one byte past the limit, so an oversized upload is never loaded whole.
    data = await file.read(settings.max_upload_bytes + 1)
    try:
        doc, duplicate = service.upload_document(
            session, owner=user, workspace_id=workspace_id, filename=file.filename or "",
            data=data, sensitive=sensitive, uploads_dir=settings.uploads_dir,
            max_bytes=settings.max_upload_bytes,
        )
    except service.WorkspaceNotFound:
        raise HTTPException(404, "workspace not found")
    except service.UploadRejected as e:
        raise HTTPException(e.status_code, e.reason)
    if duplicate:
        response.status_code = 200
    else:
        background.add_task(indexer, doc.id)  # runs after the response is sent
    return {"document_id": doc.id, "filename": doc.filename, "version": doc.version,
            "sensitive": doc.sensitive, "status": doc.status, "duplicate": duplicate}


@router.get("/{workspace_id}/documents/{document_id}")
def get_document(workspace_id: str, document_id: str, session: SessionDep, user: UserDep) -> dict:
    """Poll this after upload until status is ready or failed."""
    try:
        service.get_owned_workspace(session, user, workspace_id)
    except service.WorkspaceNotFound:
        raise HTTPException(404, "workspace not found")
    doc = session.get(Document, document_id)
    if doc is None or doc.workspace_id != workspace_id:
        raise HTTPException(404, "document not found")
    return {"document_id": doc.id, "filename": doc.filename, "version": doc.version,
            "sensitive": doc.sensitive, "status": doc.status}
