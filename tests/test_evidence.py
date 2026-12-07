"""Evidence check and threshold calibration."""

import pytest
from sqlalchemy import select

from docylsis.db.models import Span
from docylsis.db.session import get_sessionmaker
from docylsis.routing.evidence import (CalibrationMismatch, check_evidence, config_key, signal_value)
from docylsis.retrieval.search import Hit
from eval.calibrate_evidence import metrics_at, sweep
from tests.test_search import chunk

KEY = config_key("ms-marco-MiniLM-L-6-v2", 20)


def hits(*scores):
    return [Hit(chunk(f"D{i}_P001_C01", ws="W", owner="u"), s) for i, s in enumerate(scores)]


def check(h, threshold=0.0, signal="top1"):
    return check_evidence(h, threshold=threshold, signal=signal, config_key=KEY, calibrated_for=KEY)


def test_signals():
    assert signal_value(hits(3.0, 1.0, -1.0, 9.0), "top1") == 3.0
    assert signal_value(hits(3.0, 1.0, -1.0, 9.0), "top3_mean") == 1.0   # only the first three
    assert signal_value(hits(2.0), "top3_mean") == 2.0
    assert signal_value([], "top1") is None
    with pytest.raises(ValueError):
        signal_value(hits(1.0), "max")


def test_sufficient_and_insufficient():
    assert check(hits(0.5), threshold=0.4).sufficient
    no = check(hits(0.3), threshold=0.4)
    assert not no.sufficient and "0.30" in no.reason and "0.40" in no.reason


def test_threshold_is_inclusive():
    assert check(hits(0.4), threshold=0.4).sufficient


def test_nothing_retrieved_abstains():
    d = check([], threshold=-100.0)
    assert not d.sufficient and d.signal is None and "No passage" in d.reason


def test_threshold_from_another_config_refused():
    with pytest.raises(CalibrationMismatch):
        check_evidence(hits(1.0), threshold=0.0, signal="top1", config_key=config_key("other", 20),
                       calibrated_for=KEY)


def test_span_records_decision_not_text():
    check(hits(0.5), threshold=0.4)
    with get_sessionmaker()() as s:
        sp = s.scalars(select(Span).where(Span.step == "evidence.check")).one()
    assert sp.attributes["sufficient"] is True and sp.attributes["value"] == 0.5


def row(qid, answerable, top1, evidence=True):
    return {"id": qid, "type": "factual" if answerable else "unanswerable", "answerable": answerable,
            "evidence_in_context": answerable and evidence, "signals": {"top1": top1, "top3_mean": top1}}


ROWS = [row("a1", True, 5.0), row("a2", True, 3.0), row("a3", True, -2.0, evidence=False),
        row("u1", False, -3.0), row("u2", False, -1.0), row("u3", False, 4.0)]


def test_metrics_at_hand_computed():
    m = metrics_at(ROWS, "top1", 0.0)   # abstain: a3, u1, u2
    assert m["precision"] == pytest.approx(2 / 3) and m["recall"] == pytest.approx(2 / 3)
    assert m["answerable_abstained"] == ["a3"] and m["answerable_abstained_with_evidence"] == []
    assert m["unanswerable_answered"] == ["u3"]
    assert m["balanced_accuracy"] == pytest.approx((2 / 3 + 2 / 3) / 2)


def test_sweep_picks_best_and_lowest_on_ties():
    best = sweep(ROWS, "top1")
    # candidates are midpoints of -3,-2,-1,3,4,5. t=1.0 (abstain a3,u1,u2) and t=4.5
    # (abstain all but a1) both reach (2/3 + 2/3)/2; the tie goes to the lower threshold.
    assert best["balanced_accuracy"] == pytest.approx(2 / 3)
    assert best["threshold"] == pytest.approx(1.0)


def test_none_signal_always_abstains():
    rows = [row("u", False, None), row("a", True, 1.0)]
    assert metrics_at(rows, "top1", -100.0)["recall"] == 1.0
