"""Retrieval metrics on hand-computed examples."""

import math

import pytest

from eval.metrics import (bootstrap_ci, covers, longest_common_run, mrr, ndcg_at_k,
                          paired_bootstrap_diff, recall_at_k)

SPAN = "shall continue in full force and effect for an initial period of five (5) years."


def test_longest_common_run():
    assert longest_common_run("a b c d".split(), "x b c y".split()) == 2
    assert longest_common_run([], ["a"]) == 0


def test_covers_full_half_and_scattered():
    assert covers("This Agreement " + SPAN + " Thereafter it renews.", SPAN)
    half = "shall continue in full force and effect for an"  # 9 of 15 words, contiguous
    assert covers("page break here " + half, SPAN)
    assert not covers("shall continue in full force", SPAN)  # 5 of 15: too little
    scattered = "years five period initial an for effect and force full in continue shall"
    assert not covers(scattered, SPAN)                       # same words, no run
    assert covers('"Five (5) YEARS," the parties agreed', "five (5) years")  # case, punctuation


def test_recall():
    ranked = [set(), {0}, set(), {1}]
    assert recall_at_k(ranked, 2, k=2) == 0.5
    assert recall_at_k(ranked, 2, k=4) == 1.0
    assert recall_at_k([], 1, k=5) == 0.0


def test_mrr():
    assert mrr([set(), set(), {0}]) == pytest.approx(1 / 3)
    assert mrr([set()]) == 0.0


def test_ndcg_single_evidence():
    assert ndcg_at_k([{0}], 1) == 1.0
    assert ndcg_at_k([set(), {0}], 1) == pytest.approx(1 / math.log2(3))


def test_ndcg_counts_each_evidence_once():
    # three chunks of the same clause: only the first gains
    assert ndcg_at_k([{0}, {0}, {0}], 2) == pytest.approx(1 / (1 + 1 / math.log2(3)))


def test_ndcg_two_evidence_found_at_1_and_3():
    dcg = 1 + 1 / math.log2(4)
    ideal = 1 + 1 / math.log2(3)
    assert ndcg_at_k([{0}, set(), {1}], 2) == pytest.approx(dcg / ideal)


def test_undefined_without_evidence():
    with pytest.raises(ValueError):
        recall_at_k([{0}], 0, k=1)
    with pytest.raises(ValueError):
        ndcg_at_k([{0}], 0)


def test_bootstrap_is_deterministic_and_brackets_the_mean():
    values = [0, 1, 1, 0, 1, 1, 1, 0, 1, 1]
    mean, lo, hi = bootstrap_ci(values, seed=1)
    assert mean == 0.7 and lo <= mean <= hi and (lo, hi) == bootstrap_ci(values, seed=1)[1:]
    assert bootstrap_ci([0.5] * 5) == (0.5, 0.5, 0.5)


def test_paired_difference():
    mean, lo, hi = paired_bootstrap_diff([1, 1, 1, 1], [0, 0, 0, 0])
    assert (mean, lo, hi) == (1.0, 1.0, 1.0)
    mean, lo, hi = paired_bootstrap_diff([1, 0, 1, 0], [0, 1, 0, 1])
    assert mean == 0.0 and lo < 0 < hi        # no win
    with pytest.raises(ValueError):
        paired_bootstrap_diff([1], [1, 2])
