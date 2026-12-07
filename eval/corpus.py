"""Experiment corpus: every gold contract plus random CUAD distractors (fixed seed),
loaded through the normal upload path (spec section 8: shared rules).

With only the gold contracts, retrieval is too easy (every answer is in one of 8
documents). Distractors from the same corpus make the arms work for it.

State lives in eval/runs/corpus_<seed>_<n>.json (not committed): the workspace ID
and document IDs, so the next run reuses the indexed corpus. The parse cache makes
re-indexing fast if Qdrant is ever wiped.
"""

import json
import random
import time
from dataclasses import dataclass
from pathlib import Path

from docylsis.config import get_settings
from docylsis.db.models import Workspace
from docylsis.db.session import get_sessionmaker
from docylsis.ingestion.pipeline import IndexDeps, index_document
from docylsis.workspace.service import UploadRejected, create_workspace, upload_document
from eval.gold.validate_gold import CUAD_PDF, GoldItem

RUNS_DIR = Path(__file__).resolve().parent / "runs"
OWNER = "eval"


@dataclass
class Corpus:
    workspace_id: str
    owner: str
    documents: dict[str, str]   # stored filename -> document_id
    failed: dict[str, str]      # CUAD filename -> reason


def choose(items: list[GoldItem], n_total: int, seed: int, pdf_dir: Path = CUAD_PDF) -> list[Path]:
    by_name = {p.name: p for p in sorted(pdf_dir.rglob("*")) if p.suffix.lower() == ".pdf"}
    gold = sorted({e.document for i in items for e in i.evidence})
    missing = [g for g in gold if g not in by_name]
    if missing:
        raise FileNotFoundError(f"gold documents not in CUAD: {missing}")
    others = sorted(set(by_name) - set(gold))
    if n_total < len(gold) or n_total - len(gold) > len(others):
        raise ValueError(f"n_total must be between {len(gold)} and {len(gold) + len(others)}")
    picked = random.Random(seed).sample(others, n_total - len(gold))
    return [by_name[n] for n in gold + sorted(picked)]


def _state_path(seed: int, n_total: int) -> Path:
    return RUNS_DIR / f"corpus_{seed}_{n_total}.json"


def load(paths: list[Path], deps: IndexDeps, seed: int, owner: str = OWNER) -> Corpus:
    """Upload and index every path (skipping ones already ready). Safe to re-run."""
    settings = get_settings()
    state_path = _state_path(seed, len(paths))
    with get_sessionmaker()() as s:
        ws_id = None
        if state_path.exists():
            ws_id = json.loads(state_path.read_text(encoding="utf-8"))["workspace_id"]
            if s.get(Workspace, ws_id) is None:
                ws_id = None  # database was reset: start over
        if ws_id is None:
            ws_id = create_workspace(s, owner).id

    documents, failed = {}, {}
    RUNS_DIR.mkdir(exist_ok=True)

    def save_state() -> None:  # after every document, so a killed run resumes here
        state_path.write_text(json.dumps({"workspace_id": ws_id, "documents": documents, "failed": failed},
                                         indent=1), encoding="utf-8")

    save_state()
    start = time.perf_counter()
    for n, path in enumerate(paths, 1):
        with get_sessionmaker()() as s:
            try:
                doc, _ = upload_document(s, owner=owner, workspace_id=ws_id, filename=path.name,
                                         data=path.read_bytes(), sensitive=False,
                                         uploads_dir=settings.uploads_dir, max_bytes=settings.max_upload_bytes)
            except UploadRejected as e:
                failed[path.name] = e.reason
                continue
        status = doc.status if doc.status == "ready" else index_document(doc.id, deps)
        if status == "ready":
            documents[doc.filename] = doc.id
        else:
            failed[path.name] = status
        save_state()
        print(f"  [{n:>3}/{len(paths)}] {status:<7} {time.perf_counter() - start:6.0f}s  {path.name[:70]}",
              flush=True)

    return Corpus(ws_id, owner, documents, failed)

