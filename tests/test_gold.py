import pytest

from eval.gold.validate_gold import GoldItem, load, span_errors


def test_gold_file_valid_and_has_first_20():
    items = load()
    assert len(items) >= 20
    assert {i.type for i in items} == {"factual", "keyword", "paraphrase", "multi_doc", "unanswerable"}
    assert {i.split for i in items} == {"dev", "test"}


def test_unanswerable_with_evidence_rejected():
    with pytest.raises(ValueError):
        GoldItem(id="q999", question="What is X?", type="unanswerable", answerable=False,
                 gold_answer="", evidence=[{"document": "a.pdf", "page": 1, "span": "x"}], split="dev")


def test_multi_doc_needs_two_documents():
    with pytest.raises(ValueError):
        GoldItem(id="q999", question="Compare X?", type="multi_doc", answerable=True, gold_answer="y",
                 evidence=[{"document": "a.pdf", "page": 1, "span": "x"}], split="dev")


def test_span_check_ignores_whitespace_and_flags_missing(tmp_path):
    (tmp_path / "c.txt").write_text("The term   of this\nAgreement is ten years.", encoding="utf-8")
    ok = GoldItem(id="q001", question="Term?", type="factual", answerable=True, gold_answer="10y",
                  evidence=[{"document": "c.PDF", "span": "term of this Agreement"}], split="dev")
    bad = ok.model_copy(update={"evidence": [ok.evidence[0].model_copy(update={"span": "five years"})]})
    assert span_errors([ok], tmp_path) == []
    assert len(span_errors([bad], tmp_path)) == 1
