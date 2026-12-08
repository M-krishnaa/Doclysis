"""Experiment corpus: every gold contract plus a frozen list of CUAD distractors
(eval/gold/distractors.txt), loaded through the normal upload path (spec section 8).

With only the gold contracts, retrieval is too easy (every answer is in one of a few
documents). Distractors from the same corpus make the arms work for it. The list is
frozen, not drawn per run, so adding gold questions never changes which distractors
are in the corpus; a distractor that becomes a gold contract simply counts as gold.

The workspace is reconciled on every load: documents no longer on the list are
deleted, so the indexed corpus is always exactly gold + distractors.

State lives in eval/runs/corpus.json (not committed): the workspace ID and document
IDs, so the next run reuses the indexed corpus.
"""

import json
import time
from dataclasses import dataclass
from pathlib import Path

from docylsis.config import get_settings
from docylsis.db.models import Document, Workspace
from docylsis.db.session import get_sessionmaker
from docylsis.ingestion.pipeline import IndexDeps, index_document
from docylsis.workspace.service import (UploadRejected, content_hash, create_workspace, delete_document,
                                       safe_filename, upload_document)
from eval.gold.validate_gold import CUAD_PDF, GoldItem

RUNS_DIR = Path(__file__).resolve().parent / "runs"
DISTRACTORS = Path(__file__).resolve().parent / "gold" / "distractors.txt"
STATE = RUNS_DIR / "corpus.json"
OWNER = "eval"


@dataclass
class Corpus:
    workspace_id: str
    owner: str
    documents: dict[str, str]   # stored filename -> document_id
    failed: dict[str, str]      # CUAD filename -> reason


def read_distractors(path: Path = DISTRACTORS) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [ln.strip() for ln in lines if ln.strip() and not ln.startswith("#")]


def choose(items: list[GoldItem], distractors: list[str], pdf_dir: Path = CUAD_PDF) -> list[Path]:
    """Gold contracts first, then the distractors that are not gold."""
    by_name = {p.name: p for p in sorted(pdf_dir.rglob("*")) if p.suffix.lower() == ".pdf"}
    gold = sorted({e.document for i in items for e in i.evidence})
    wanted = gold + [d for d in distractors if d not in set(gold)]
    missing = [n for n in wanted if n not in by_name]
    if missing:
        raise FileNotFoundError(f"not in CUAD: {missing}")
    return [by_name[n] for n in wanted]


def load(paths: list[Path], deps: IndexDeps, owner: str = OWNER, state_path: Path = STATE,
         sensitive: frozenset[str] = frozenset()) -> Corpus:
    """Upload and index every path (skipping ones already ready), then delete workspace
    documents that are not in paths. Safe to re-run; resumes after a crash.
    sensitive: file names uploaded as sensitive (local model only)."""
    settings = get_settings()
    with get_sessionmaker()() as s:
        ws_id = None
        if state_path.exists():
            ws_id = json.loads(state_path.read_text(encoding="utf-8"))["workspace_id"]
            if s.get(Workspace, ws_id) is None:
                ws_id = None  # database was reset: start over
        if ws_id is None:
            ws_id = create_workspace(s, owner).id

    documents, failed = {}, {}
    state_path.parent.mkdir(exist_ok=True)

    def save_state() -> None:  # after every document, so a killed run resumes here
        state_path.write_text(json.dumps({"workspace_id": ws_id, "documents": documents, "failed": failed},
                                         indent=1), encoding="utf-8")

    save_state()
    start = time.perf_counter()
    for n, path in enumerate(paths, 1):
        with get_sessionmaker()() as s:
            try:
                data = path.read_bytes()
                doc, outcome = upload_document(s, owner=owner, workspace_id=ws_id, filename=path.name,
                                               data=data, sensitive=path.name in sensitive,
                                               uploads_dir=settings.uploads_dir, max_bytes=settings.max_upload_bytes)
            except UploadRejected as e:
                failed[path.name] = e.reason
                continue
        if outcome == "replace":   # a changed file: index the new version, as the API does
            status = index_document(doc.id, deps, new_version=doc.version + 1, new_hash=content_hash(data),
                                    new_sensitive=path.name in sensitive)
        else:
            status = doc.status if doc.status == "ready" else index_document(doc.id, deps)
        if status == "ready":
            documents[doc.filename] = doc.id
        else:
            failed[path.name] = status
        save_state()
        print(f"  [{n:>3}/{len(paths)}] {status:<7} {time.perf_counter() - start:6.0f}s  {path.name[:70]}",
              flush=True)

    wanted = {safe_filename(p.name) for p in paths}
    with get_sessionmaker()() as s:
        extra = [(d.id, d.filename) for d in s.query(Document).filter_by(workspace_id=ws_id)
                 if d.filename not in wanted]
        for doc_id, name in extra:
            delete_document(s, deps.store, owner=owner, workspace_id=ws_id, document_id=doc_id,
                            uploads_dir=settings.uploads_dir, cache_dir=settings.cache_dir)
            print(f"  removed (no longer in the corpus): {name[:70]}", flush=True)
    return Corpus(ws_id, owner, documents, failed)

