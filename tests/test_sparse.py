"""Hand-written BM25 sparse vectors."""

import pytest

from docylsis.retrieval.sparse import K1, bm25_document, bm25_query, term_index, tokenize


def weight(text: str, term: str, avg_len: float = 10.0) -> float:
    idx, vals = bm25_document(text, avg_len)
    return dict(zip(idx, vals)).get(term_index(term), 0.0)


def test_tokenize_lowercases_and_splits_on_punctuation():
    assert tokenize("Either party MAY terminate (30) days.") == ["either", "party", "may", "terminate", "30", "days"]


def test_term_index_is_stable_and_32_bit():
    assert term_index("terminate") == term_index("terminate")  # not Python's salted hash()
    assert 0 <= term_index("terminate") < 2**32


def test_tf_saturates():
    once, twice, ten = (weight(" ".join(["fee"] * n + ["x"] * (10 - n)), "fee") for n in (1, 2, 10))
    assert once < twice < ten < K1 + 1          # grows, but never past k1 + 1
    assert (twice - once) > (ten - twice) / 8   # each extra occurrence adds less


def test_longer_document_gets_lower_weight():
    assert weight("fee " + "x " * 5, "fee") > weight("fee " + "x " * 50, "fee")


def test_matches_bm25_formula():
    # tf=2, |d|=4, avgdl=4 -> norm = k1 * (1 - b + b) = k1
    assert weight("fee fee a b", "fee", avg_len=4.0) == pytest.approx(2 * (K1 + 1) / (2 + K1))


def test_query_vector_is_one_per_distinct_term():
    idx, vals = bm25_query("fee fee termination")
    assert len(idx) == 2 and vals == [1.0, 1.0] and idx == sorted(idx)


def test_empty_text():
    assert bm25_document("", 10.0) == ([], []) and bm25_query("...") == ([], [])
