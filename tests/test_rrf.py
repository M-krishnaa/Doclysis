"""RRF on hand-computed examples."""

import pytest

from docylsis.retrieval.rrf import rrf


def test_worked_example():
    # k=60: a is 1st and 2nd -> 1/61 + 1/62; b is 2nd and 1st -> same; c only 3rd in one list
    out = dict(rrf([["a", "b", "c"], ["b", "a"]], k=60))
    assert out["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert out["a"] == pytest.approx(out["b"])
    assert out["c"] == pytest.approx(1 / 63)


def test_agreement_beats_a_single_first_place():
    # x is first in one list only; y is 2nd in both -> y wins
    order = [d for d, _ in rrf([["x", "y"], ["z", "y"]], k=60)]
    assert order[0] == "y"


def test_ties_are_deterministic_and_empty_input():
    assert [d for d, _ in rrf([["b"], ["a"]])] == ["a", "b"]
    assert rrf([]) == [] and rrf([[], []]) == []


def test_bad_k():
    with pytest.raises(ValueError):
        rrf([["a"]], k=0)
