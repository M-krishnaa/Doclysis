import importlib
import json

import pytest
from sqlalchemy import select

from docylsis.db.models import Span
from docylsis.db.session import get_sessionmaker
from docylsis.logging_setup import request_id_var
from docylsis.tracing import span


def all_spans() -> list[Span]:
    with get_sessionmaker()() as s:
        return list(s.scalars(select(Span)))


def test_nested_spans_share_request_and_link_parent():
    token = request_id_var.set("req-1")
    try:
        with span("outer"):
            with span("inner", k=5) as attrs:
                attrs["top_score"] = 0.9
    finally:
        request_id_var.reset(token)

    by_step = {r.step: r for r in all_spans()}
    outer, inner = by_step["outer"], by_step["inner"]
    assert outer.request_id == inner.request_id == "req-1"
    assert outer.parent_id is None
    assert inner.parent_id == outer.span_id
    assert inner.attributes == {"k": 5, "top_score": 0.9}
    assert inner.duration_ms >= 0 and outer.end_ts >= inner.end_ts


def test_error_is_recorded_and_reraised():
    with pytest.raises(ZeroDivisionError):
        with span("boom"):
            1 / 0
    (row,) = all_spans()
    assert row.status == "error"
    assert row.attributes["error_type"] == "ZeroDivisionError"


def test_raw_content_keys_rejected_up_front():
    with pytest.raises(ValueError):
        with span("bad", text="secret contract text"):
            pass
    assert all_spans() == []


def test_raw_content_added_inside_block_is_not_stored():
    with span("bad") as attrs:
        attrs["prompt"] = "secret"
    assert all_spans() == []


def test_write_failure_does_not_break_caller(monkeypatch):
    span_mod = importlib.import_module("docylsis.tracing.span")  # package re-exports the function

    def broken():
        raise RuntimeError("db down")

    monkeypatch.setattr(span_mod, "get_sessionmaker", broken)
    with span("still-runs") as attrs:
        attrs["n"] = 1  # no exception should escape


def test_fake_llm_call_is_traced(fake_llm):
    with span("llm.local", model=fake_llm.model) as attrs:
        reply = json.loads(fake_llm.complete([{"role": "user", "content": "q"}]).text)
        attrs["n_claims"] = len(reply["claims"])
    (row,) = all_spans()
    assert row.attributes == {"model": "fake-llm", "n_claims": 1}
    assert len(fake_llm.calls) == 1
