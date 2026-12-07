"""Real Docling on a real CUAD contract, checked against the verified gold spans.

Slow (~60 s) and needs the CUAD download, so it is opt-in and never runs in CI:
    uv run pytest -m slow
"""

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
