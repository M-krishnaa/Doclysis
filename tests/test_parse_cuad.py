"""Real Docling on a real CUAD contract, checked against the verified gold spans.

Slow (~60 s) and needs the CUAD download, so it is opt-in and never runs in CI:
    uv run pytest -m slow
"""

import hashlib
from pathlib import Path

import pytest

from docylsis.ingestion.chunk import chunk_blocks
from docylsis.ingestion.parse import ParseError, parse_pdf
from eval.gold.validate_gold import load, normalize

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[1]
CORIO = "CORIOINC_07_20_2000-EX-10.5-LICENSE AND HOSTING AGREEMENT.PDF"
PDF = ROOT / "data/cuad/CUAD_v1/full_contract_pdf/Part_III/Hosting" / CORIO


@pytest.fixture(scope="module")
def corio_chunks():
    if not PDF.exists():
        pytest.skip("CUAD not downloaded (run scripts/download_cuad.py)")
    blocks = parse_pdf(PDF)
    return chunk_blocks(blocks, document_id="DOCCORIO", workspace_id="WS1", owner="user_a",
                        filename=CORIO, sensitive=False, embedding_model="bge-small-en-v1.5")


def test_every_corio_gold_span_is_in_a_chunk_on_its_page(corio_chunks):
    evidence = [e for item in load() for e in item.evidence if e.document == CORIO]
    assert evidence, "gold set has no Corio evidence"
    problems = []  # collect all, so one bad label does not hide the others
    for ev in evidence:
        pages = sorted({c.page for c in corio_chunks if normalize(ev.span) in normalize(c.text)})
        if ev.page not in pages:
            problems.append(f"gold page {ev.page}, chunk pages {pages}: {ev.span[:50]!r}")
    assert not problems, "\n".join(problems)


def test_corio_has_sections(corio_chunks):
    sections = {c.section for c in corio_chunks}
    assert {"GRANT OF RIGHTS", "FEES", "TERM AND TERMINATION"} <= sections


def test_non_pdf_raises_parse_error(tmp_path):
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"%PDF-1.4 not really a pdf")
    with pytest.raises(ParseError):
        parse_pdf(bad)


def test_corio_end_to_end_real_bge_and_qdrant(corio_chunks):
    """parse -> chunk -> scan -> real BGE -> Docker Qdrant; then a gold question finds its page."""
    from qdrant_client import QdrantClient

    from docylsis.ingestion.chunk import embed_text
    from docylsis.retrieval.embed import DIM, Embedder
    from docylsis.retrieval.sparse import bm25_document
    from docylsis.retrieval.store import ChunkStore
    from docylsis.security.scan import scan_chunks

    client = QdrantClient(url="http://127.0.0.1:6333", timeout=5)
    try:
        client.get_collections()
    except Exception:
        pytest.skip("Qdrant server not running (docker compose up -d)")

    chunks = scan_chunks(corio_chunks)
    emb = Embedder()
    texts = [embed_text(c) for c in chunks]
    store = ChunkStore(client, "test_e2e_corio", DIM)
    client.delete_collection(store.collection)
    try:
        store.ensure_collection()
        store.upsert(chunks, emb.embed_passages(texts), [bm25_document(t, 180.0) for t in texts], 1)
        assert store.count_document("DOCCORIO") == len(chunks)

        # Sanity, not quality: the gold span's own words must find its page first.
        # (Question-level retrieval quality is Experiment 1's job, not a pass/fail test.)
        ev = next(i for i in load() if i.id == "q002").evidence[0]
        top = client.query_points(store.collection, query=emb.embed_query(ev.span),
                                  using="dense", limit=1).points[0]
        assert top.payload["page"] == ev.page

        store.delete_document("DOCCORIO")
        assert store.count_document("DOCCORIO") == 0
    finally:
        client.delete_collection(store.collection)


def test_step1_definition_of_done_through_the_api(monkeypatch):
    """Real API, real pipeline, Docker Qdrant: an uploaded PDF yields chunks with
    page and section; deleting the workspace removes file, rows and points."""
    from fastapi.testclient import TestClient
    from qdrant_client import QdrantClient

    from docylsis.api.main import app
    from docylsis.config import get_settings
    from docylsis.ingestion import pipeline

    if not PDF.exists():
        pytest.skip("CUAD not downloaded")
    try:
        QdrantClient(url="http://127.0.0.1:6333", timeout=3).get_collections()
    except Exception:
        pytest.skip("Qdrant server not running (docker compose up -d)")

    monkeypatch.setenv("DOCYLSIS_QDRANT_COLLECTION", "test_step1_dod")
    get_settings.cache_clear()
    pipeline.default_deps.cache_clear()
    app.dependency_overrides.clear()       # real indexer and store, not the test fakes
    store = pipeline.default_deps().store
    store.client.delete_collection(store.collection)
    try:
        client, a = TestClient(app), {"X-User": "user_a"}
        ws = client.post("/workspaces", headers=a).json()["id"]
        resp = client.post(f"/workspaces/{ws}/documents", headers=a, data={"sensitive": "true"},
                           files={"file": (CORIO, PDF.read_bytes(), "application/pdf")})
        doc = resp.json()["document_id"]   # TestClient runs the background task before returning
        assert client.get(f"/workspaces/{ws}/documents/{doc}", headers=a).json()["status"] == "ready"

        points, _ = store.client.scroll(store.collection, limit=500)
        assert points and all(p.payload["page"] >= 1 for p in points)
        assert {"GRANT OF RIGHTS", "TERM AND TERMINATION"} <= {p.payload["section"] for p in points}
        assert all(p.payload["sensitive"] and p.payload["owner"] == "user_a" for p in points)

        assert client.delete(f"/workspaces/{ws}", headers=a).status_code == 204
        assert store.count("workspace_id", ws) == 0
        assert not (get_settings().uploads_dir / ws).exists()
        from docylsis.ingestion import parse_cache
        digest = hashlib.sha256(PDF.read_bytes()).hexdigest()
        assert not parse_cache.entry_path(get_settings().cache_dir, "user_a", digest).exists()
        assert client.get(f"/workspaces/{ws}/documents/{doc}", headers=a).status_code == 404
    finally:
        store.client.delete_collection(store.collection)
        pipeline.default_deps.cache_clear()
        get_settings.cache_clear()
