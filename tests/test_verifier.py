"""Deterministic verifier: every check passes and fails on hand-built cases."""

import pytest
from sqlalchemy import select

from docylsis.db.models import Span
from docylsis.db.session import get_sessionmaker
from docylsis.generation.ask import AnsweredClaim, Citation
from docylsis.generation.context import ModelBudget, build_context
from docylsis.retrieval.search import Hit
from docylsis.schemas.chunk import ChunkPayload
from docylsis.verification.verifier import normalize, normalize_quote, verify

TEXT_A = "Either party may terminate this Agreement upon “thirty (30) days” written notice. Fees: [ * ] per unit."
TEXT_B = "This Agreement is governed by the laws of the State of Florida."


def rec(cid, text, *, ws="W", owner="u", page=4, section="TERM", scan="completed", injected=False):
    return ChunkPayload(chunk_id=cid, document_id=cid.split("_")[0], workspace_id=ws, owner=owner, filename="c.pdf",
                        page=page, section=section, text=text, sensitive=False, injection_detected=injected,
                        scan_status=scan, scanner_version="stub-0", embedding_model="bge-small-en-v1.5")


def pack_of(*records):
    return build_context([Hit(r, 1.0) for r in records], budget=ModelBudget("m", 4096, 512), fixed_text="Q")


A, B = rec("D1_P004_C01", TEXT_A), rec("D1_P009_C01", TEXT_B, page=9, section="LAW")
PACK = pack_of(A, B)


def claim(quote, *recs, unknown=(), cite=None):
    cites = cite or tuple(Citation(r.chunk_id, r.filename, r.page, r.section) for r in recs)
    return AnsweredClaim("text", quote, cites, tuple(unknown))


def run(*claims, pack=PACK):
    return verify(list(claims), pack, workspace_id="W", owner="u")


def checks(v):
    return [f.check for f in v.failures]


@pytest.mark.parametrize("quote", [
    "terminate this Agreement upon \"thirty (30) days\" written notice",   # straight vs curly quotes
    "EITHER PARTY   may terminate",                                      # case, whitespace
    "...upon “thirty (30) days” written notice.",                        # ellipsis and trailing period
    "Fees: [*] per unit", "Fees: [***] per unit",                         # redaction markers
])
def test_safe_normalization_passes(quote):
    assert run(claim(quote, A)).passed


@pytest.mark.parametrize("quote", [
    "either party may end this Agreement upon thirty days notice",       # paraphrase
    "party may terminate upon written notice",                           # words dropped
    "terminate this Agreement ... written notice",                       # inner ellipsis
])
def test_paraphrase_fails(quote):
    assert checks(run(claim(quote, A))) == ["quote_not_in_cited_chunk"]


def test_quote_in_another_context_chunk_is_named():
    (f,) = run(claim("governed by the laws of the State of Florida", A)).failures
    assert f.check == "quote_not_in_cited_chunk" and "D1_P009_C01" in f.detail


def test_quote_in_one_of_several_cited_chunks_passes():
    assert run(claim("laws of the State of Florida", A, B)).passed


def test_short_quote_fails():
    assert checks(run(claim("notice", A))) == ["quote_too_short"]


def test_chunk_not_in_context():
    v = run(claim("laws of the State of Florida", B, unknown=["OTHER_P001_C01"]))
    assert checks(v) == ["chunk_not_in_context"] and v.failures[0].chunk_id == "OTHER_P001_C01"
    assert checks(run(claim("laws of the State of Florida"))) == ["chunk_not_in_context"]   # cites nothing


def test_metadata_mismatch():
    wrong_page = (Citation(B.chunk_id, B.filename, 3, B.section),)
    assert checks(run(claim("laws of the State of Florida", cite=wrong_page))) == ["metadata_mismatch"]


@pytest.mark.parametrize("bad", [dict(owner="other"), dict(ws="W2"), dict(scan="pending"), dict(injected=True)])
def test_access(bad):
    r = rec("D7_P001_C01", TEXT_B, **bad)
    assert "access" in checks(run(claim("laws of the State of Florida", r), pack=pack_of(r)))


def test_one_bad_claim_fails_the_answer():
    v = run(claim("laws of the State of Florida", B), claim("made up words here", B))
    assert not v.passed and [f.claim for f in v.failures] == [1]


def test_parser_spacing_before_punctuation():
    r = rec("D8_P001_C01", "Prior to the expiration of the term of cooperation , this Agreement ( as amended ) ends.")
    assert run(claim("term of cooperation, this Agreement (as amended) ends", r), pack=pack_of(r)).passed


def test_normalize():
    assert normalize("A “B” – […]") == 'a "b" - [...]'
    assert normalize_quote('  "Hello, world."  ') == "hello, world"


def test_span_names_checks_not_text():
    run(claim("made up words here", B))
    with get_sessionmaker()() as s:
        sp = s.scalars(select(Span).where(Span.step == "verify")).one()
    assert sp.attributes["passed"] is False
    assert sp.attributes["failures"] == [["quote_not_in_cited_chunk", 0, "D1_P009_C01"]]
    assert "made up" not in str(sp.attributes)
