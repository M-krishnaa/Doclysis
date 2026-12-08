"""Experiment corpus: frozen distractors, gold first, workspace reconciled."""

import pytest
from sqlalchemy import select

from docylsis.db.models import Document
from docylsis.db.session import get_sessionmaker
from docylsis.ingestion.parse import Block
from docylsis.ingestion.pipeline import IndexDeps
from eval import corpus
from eval.gold.validate_gold import Evidence, GoldItem
from tests.conftest import FakeEmbedder

PDF = b"%PDF-1.4\n1 0 obj<<>>endobj\ntrailer<<>>\n%%EOF\n"


def gold(*docs: str) -> list[GoldItem]:
    return [GoldItem(id=f"q{n:03d}", question="What is the term?", type="factual", answerable=True,
                     gold_answer="x", evidence=[Evidence(document=d, page=1, span="term")], split="dev")
            for n, d in enumerate(docs, 1)]


@pytest.fixture
def pdf_dir(tmp_path):
    d = tmp_path / "cuad" / "Part_I"
    d.mkdir(parents=True)
    for name in ("G1.PDF", "G2.PDF", "D1.PDF", "D2.PDF", "D3.PDF"):
        (d / name).write_bytes(PDF + name.encode())
    return tmp_path / "cuad"


def test_choose_gold_first_and_gold_distractor_not_twice(pdf_dir):
    paths = corpus.choose(gold("G1.PDF", "D2.PDF"), ["D1.PDF", "D2.PDF", "D3.PDF"], pdf_dir)
    assert [p.name for p in paths] == ["D2.PDF", "G1.PDF", "D1.PDF", "D3.PDF"]


def test_choose_rejects_unknown(pdf_dir):
    with pytest.raises(FileNotFoundError):
        corpus.choose(gold("G1.PDF"), ["NOPE.PDF"], pdf_dir)


def test_read_distractors_skips_comments(tmp_path):
    f = tmp_path / "d.txt"
    f.write_text("# header\nA.PDF\n\nB.PDF\n", encoding="utf-8")
    assert corpus.read_distractors(f) == ["A.PDF", "B.PDF"]


def test_committed_list_is_42_unique_contracts():
    names = corpus.read_distractors()
    assert len(names) == 42 == len(set(names)) and all(n.upper().endswith(".PDF") for n in names)


def test_load_resumes_and_reconciles(pdf_dir, store, tmp_path):
    deps = IndexDeps(parse=lambda _p: [Block(1, "text", "The term is five years.")],
                     embedder=FakeEmbedder(), store=store)
    state = tmp_path / "corpus.json"
    first = corpus.load(corpus.choose(gold("G1.PDF"), ["D1.PDF", "D2.PDF"], pdf_dir), deps, state_path=state)
    assert sorted(first.documents) == ["D1.PDF", "D2.PDF", "G1.PDF"] and not first.failed

    # D2 leaves the list: same workspace, D2's row and points are deleted
    second = corpus.load(corpus.choose(gold("G1.PDF"), ["D1.PDF"], pdf_dir), deps, state_path=state)
    assert second.workspace_id == first.workspace_id
    with get_sessionmaker()() as s:
        names = sorted(s.scalars(select(Document.filename).where(Document.workspace_id == first.workspace_id)))
    assert names == ["D1.PDF", "G1.PDF"]
    assert store.count_document(first.documents["D2.PDF"]) == 0
    assert store.count("workspace_id", first.workspace_id) == 2


def test_changed_file_is_replaced_not_reindexed(pdf_dir, store, tmp_path):
    """A file whose bytes changed must be indexed as a new version (was: old file re-indexed)."""
    text = {"v": "The term is five years."}
    deps = IndexDeps(parse=lambda _p: [Block(1, "text", text["v"])], embedder=FakeEmbedder(), store=store)
    state = tmp_path / "corpus.json"
    paths = corpus.choose(gold("G1.PDF"), [], pdf_dir)
    first = corpus.load(paths, deps, state_path=state)
    doc_id = first.documents["G1.PDF"]

    paths[0].write_bytes(PDF + b"changed")
    text["v"] = "The term is ten years."
    corpus.load(paths, deps, state_path=state)
    with get_sessionmaker()() as s:
        doc = s.get(Document, doc_id)
        assert (doc.version, doc.status) == (2, "ready")
    pts, _ = store.client.scroll(store.collection, limit=10)
    assert [p.payload["text"] for p in pts] == ["The term is ten years."]
