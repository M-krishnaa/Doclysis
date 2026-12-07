"""Chunker and stub scan on hand-made Blocks. No Docling, runs in CI."""

import pytest
from sqlalchemy import select

from docylsis.db.models import Span
from docylsis.db.session import get_sessionmaker
from docylsis.ingestion.chunk import chunk_blocks, heading_of
from docylsis.ingestion.parse import Block
from docylsis.security.scan import SCANNER_VERSION, scan_chunks

META = dict(document_id="DOC0001", workspace_id="WS0001", owner="user_a",
            filename="c.pdf", sensitive=False, embedding_model="bge-small-en-v1.5")


def words(n: int, tag: str = "w") -> str:
    return " ".join(f"{tag}{i}" for i in range(n))


def chunk(blocks, **kw):
    return chunk_blocks(blocks, **META, **kw)


@pytest.mark.parametrize("block,expected", [
    (Block(1, "list_item", "3 2. GRANT OF RIGHTS."), "GRANT OF RIGHTS"),
    (Block(1, "list_item", "4 FEES."), "FEES"),
    (Block(1, "list_item", "8 7 WARRANTIES AND DISCLAIMER."), "WARRANTIES AND DISCLAIMER"),
    (Block(1, "section_header", "Background"), "Background"),
    (Block(1, "text", "EXHIBIT A"), "EXHIBIT A"),
    (Block(1, "list_item", "NO. OF USERS:"), "NO. OF USERS"),
    (Block(1, "list_item", '"ASP" means Application Service Provider.'), None),
    (Block(1, "text", "EXCEPT AS SET FORTH HEREIN, NEITHER PARTY MAKES ANY WARRANTY OF ANY KIND."), None),
    (Block(1, "text", "DEMONSTRATION SOFTWARE. Hosted BuySite v 6.0"), None),
    (Block(1, "text", "A."), None),
])
def test_heading_detection(block, expected):
    assert heading_of(block) == expected


def test_section_and_page_are_tracked_and_noise_dropped():
    blocks = [
        Block(1, "list_item", "4 FEES."),
        Block(1, "text", "Corio pays a fee."),
        Block(1, "text", "1"),                 # page number
        Block(1, "text", "-------------"),     # rule line
        Block(2, "text", "Fees are due monthly."),
        Block(2, "list_item", "11 TERM AND TERMINATION."),
        Block(2, "text", "Either party may terminate."),
    ]
    out = chunk(blocks)
    assert [(c.chunk_id, c.page, c.section, c.text) for c in out] == [
        ("DOC0001_P001_C01", 1, "FEES", "Corio pays a fee."),
        ("DOC0001_P002_C01", 2, "FEES", "Fees are due monthly."),
        ("DOC0001_P002_C02", 2, "TERM AND TERMINATION", "Either party may terminate."),
    ]


def test_text_before_any_heading_has_empty_section():
    assert chunk([Block(1, "text", "Preamble.")])[0].section == ""


def test_chunks_respect_budget_and_overlap():
    blocks = [Block(1, "text", words(100, f"b{i}_")) for i in range(5)]  # 500 words, one run
    out = chunk(blocks, max_words=300, overlap_words=40)
    assert len(out) == 2
    assert all(len(c.text.split()) <= 300 for c in out)
    first, second = out[0].text.split(), out[1].text.split()
    assert second[:40] == first[-40:]                   # overlap carried over
    joined = set(first) | set(second)
    assert all(w in joined for b in blocks for w in b.text.split())  # nothing lost


def test_oversized_block_is_split():
    out = chunk([Block(1, "text", words(1000))], max_words=300, overlap_words=40)
    assert all(len(c.text.split()) <= 300 for c in out)
    assert out[0].text.split()[0] == "w0" and out[-1].text.split()[-1] == "w999"


def test_no_overlap_across_page_or_section():
    blocks = [Block(1, "text", words(50, "p1_")), Block(2, "text", words(50, "p2_"))]
    out = chunk(blocks)
    assert out[1].text == words(50, "p2_")


def test_new_chunks_fail_closed_until_scanned():
    out = chunk([Block(1, "text", "hello")])
    assert out[0].scan_status == "pending" and out[0].injection_detected is True
    scanned = scan_chunks(out)
    assert scanned[0].scan_status == "completed" and scanned[0].injection_detected is False
    assert scanned[0].scanner_version == SCANNER_VERSION
    assert out[0].scan_status == "pending"  # original not mutated


def test_sensitivity_and_owner_copied_to_every_chunk():
    out = chunk_blocks([Block(1, "text", words(700))], **{**META, "sensitive": True})
    assert len(out) > 1 and all(c.sensitive and c.owner == "user_a" for c in out)


def test_bad_overlap_rejected():
    with pytest.raises(ValueError):
        chunk([Block(1, "text", "x")], max_words=50, overlap_words=50)


def test_chunk_and_scan_write_spans():
    scan_chunks(chunk([Block(1, "text", "hello")]))
    with get_sessionmaker()() as s:
        rows = {r.step: r for r in s.scalars(select(Span))}
    assert rows["ingest.chunk"].attributes["chunks"] == 1
    assert rows["ingest.scan"].attributes["scanner_version"] == SCANNER_VERSION


def test_tables_are_never_split():
    table = "| a | b |\n" + " ".join(["cell"] * 400)
    out = chunk([Block(1, "text", words(50)), Block(1, "table", table), Block(1, "text", words(20, "z"))])
    assert any(c.text == table for c in out)         # whole, alone
    assert all(len(c.text.split()) <= 300 for c in out if c.text != table)


def test_small_table_is_packed_with_text():
    out = chunk([Block(1, "text", "Pricing follows."), Block(1, "table", "| fee | 10 |")])
    assert len(out) == 1


def test_embed_text_prepends_section():
    from docylsis.ingestion.chunk import embed_text
    c = chunk([Block(1, "list_item", "4 FEES."), Block(1, "text", "Corio pays.")])[0]
    assert embed_text(c) == "FEES\nCorio pays."
    assert embed_text(chunk([Block(1, "text", "Preamble.")])[0]) == "Preamble."
