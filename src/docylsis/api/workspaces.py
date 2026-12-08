"""HTTP routes for workspaces and uploads. Translation only: logic lives in docylsis.workspace.service.

There is no real login (spec section 3). The caller names itself in the X-User header,
which the UI's user selector will set. This makes isolation testable; it is not authentication.
"""

import dataclasses
import re
from collections.abc import Callable, Iterator
from typing import Annotated

from fastapi import (APIRouter, BackgroundTasks, Depends, File, Form, Header, HTTPException,
                     Response, UploadFile)
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from docylsis.config import get_settings
from docylsis.db.models import Document, Workspace
from docylsis.db.session import get_sessionmaker
from docylsis.analysis.analyze import FIELDS, analyze
from docylsis.generation.ask import AskDeps, ask, get_ask_deps
from docylsis.ingestion.pipeline import get_indexer, get_store
from docylsis.retrieval.store import ChunkStore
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


@router.get("")
def list_workspaces(session: SessionDep, user: UserDep) -> list[dict]:
    """The caller's own workspaces, newest first; never anyone else's."""
    rows = session.scalars(select(Workspace).where(Workspace.owner == user).order_by(Workspace.created_at.desc()))
    return [{"id": w.id, "owner": w.owner} for w in rows]


@router.get("/{workspace_id}/documents")
def list_documents(workspace_id: str, session: SessionDep, user: UserDep) -> list[dict]:
    """Documents of one of the caller's workspaces, by file name."""
    try:
        service.get_owned_workspace(session, user, workspace_id)
    except service.WorkspaceNotFound:
        raise HTTPException(404, "workspace not found")
    rows = session.scalars(select(Document).where(Document.workspace_id == workspace_id).order_by(Document.filename))
    return [{"document_id": d.id, "filename": d.filename, "version": d.version, "sensitive": d.sensitive,
             "status": d.status} for d in rows]


@router.post("/{workspace_id}/documents", status_code=201)
async def upload_document(
    workspace_id: str,
    response: Response,
    session: SessionDep,
    user: UserDep,
    background: BackgroundTasks,
    indexer: Annotated[Callable[..., str], Depends(get_indexer)],
    file: Annotated[UploadFile, File()],
    sensitive: Annotated[bool, Form()],  # required: the user must choose (spec section 3)
) -> dict:
    settings = get_settings()
    # Read at most one byte past the limit, so an oversized upload is never loaded whole.
    data = await file.read(settings.max_upload_bytes + 1)
    try:
        doc, outcome = service.upload_document(
            session, owner=user, workspace_id=workspace_id, filename=file.filename or "",
            data=data, sensitive=sensitive, uploads_dir=settings.uploads_dir,
            max_bytes=settings.max_upload_bytes,
        )
    except service.WorkspaceNotFound:
        raise HTTPException(404, "workspace not found")
    except service.UploadRejected as e:
        raise HTTPException(e.status_code, e.reason)
    version = doc.version
    if outcome == "duplicate":
        response.status_code = 200
    elif outcome == "replace":
        # 202: accepted; the old version stays live until the new one is indexed.
        response.status_code = 202
        version = doc.version + 1
        background.add_task(indexer, doc.id, new_version=version, new_hash=service.content_hash(data),
                            new_sensitive=sensitive)
    else:
        background.add_task(indexer, doc.id)  # runs after the response is sent
    return {"document_id": doc.id, "filename": doc.filename, "version": version,
            "sensitive": doc.sensitive, "status": doc.status, "duplicate": outcome == "duplicate"}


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


StoreDep = Annotated[ChunkStore, Depends(get_store)]


@router.delete("/{workspace_id}/documents/{document_id}", status_code=204)
def delete_document(workspace_id: str, document_id: str, session: SessionDep, user: UserDep,
                    store: StoreDep) -> None:
    try:
        service.delete_document(session, store, owner=user, workspace_id=workspace_id,
                                document_id=document_id, uploads_dir=get_settings().uploads_dir,
                                cache_dir=get_settings().cache_dir)
    except (service.WorkspaceNotFound, service.DocumentNotFound):
        raise HTTPException(404, "document not found")
    except service.StoreUnavailable:
        raise HTTPException(503, "search store unavailable; nothing was deleted")


@router.delete("/{workspace_id}", status_code=204)
def delete_workspace(workspace_id: str, session: SessionDep, user: UserDep, store: StoreDep) -> None:
    try:
        service.delete_workspace(session, store, owner=user, workspace_id=workspace_id,
                                 uploads_dir=get_settings().uploads_dir,
                                 cache_dir=get_settings().cache_dir)
    except service.WorkspaceNotFound:
        raise HTTPException(404, "workspace not found")
    except service.StoreUnavailable:
        raise HTTPException(503, "search store unavailable; nothing was deleted")


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    local_only: bool = False   # the UI's "local only" toggle: never sent to a remote model


AskDepsDep = Annotated[AskDeps, Depends(get_ask_deps)]


@router.post("/{workspace_id}/ask")
def ask_question(workspace_id: str, body: AskRequest, session: SessionDep, user: UserDep, deps: AskDepsDep) -> dict:
    """Ask mode. Answers come only from this user's ready, scanned chunks in this workspace."""
    try:
        service.get_owned_workspace(session, user, workspace_id)
    except service.WorkspaceNotFound:
        raise HTTPException(404, "workspace not found")
    result = ask(body.question, workspace_id=workspace_id, owner=user, retriever=deps.retriever, llm=deps.llm,
                 settings=get_settings(), local_only=body.local_only, remote_llm=deps.remote,
                 question_scanner=deps.scanner)
    return dataclasses.asdict(result)


class AnalyzeRequest(BaseModel):
    task: str = Field(pattern="^(extract|summary)$")
    fields: list[str] | None = None   # extract: a subset of the predefined schema; default all
    local_only: bool = False


@router.post("/{workspace_id}/documents/{document_id}/analyze")
def analyze_document(workspace_id: str, document_id: str, body: AnalyzeRequest, session: SessionDep, user: UserDep,
                     deps: AskDepsDep) -> dict:
    """Analyze mode: summary or field extraction over one ready document."""
    try:
        service.get_owned_workspace(session, user, workspace_id)
    except service.WorkspaceNotFound:
        raise HTTPException(404, "workspace not found")
    doc = session.get(Document, document_id)
    if doc is None or doc.workspace_id != workspace_id:
        raise HTTPException(404, "document not found")
    if doc.status != "ready":
        raise HTTPException(409, f"document is {doc.status}, not ready")
    unknown = [f for f in body.fields or [] if f not in FIELDS]
    if unknown:
        raise HTTPException(422, f"unknown fields {unknown}; choose from {list(FIELDS)}")
    result = analyze(document_id, task=body.task, workspace_id=workspace_id, owner=user,
                     store=deps.retriever.store, llm=deps.llm, settings=get_settings(), fields=body.fields,
                     local_only=body.local_only, remote_llm=deps.remote)
    return dataclasses.asdict(result)
