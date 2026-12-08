"""Request grouping for spans opened outside HTTP requests."""

from sqlalchemy import select

from docylsis.db.models import Span
from docylsis.db.session import get_sessionmaker
from docylsis.tracing import span


def test_root_span_outside_a_request_starts_its_own_request_id():
    from docylsis.logging_setup import request_id_var
    with span("job.a"):
        with span("job.a.child"):
            pass
    with span("job.b"):
        pass
    assert request_id_var.get() == "-"                       # restored afterwards
    with get_sessionmaker()() as s:
        rows = {r.step: r.request_id for r in s.scalars(select(Span).where(Span.step.like("job.%")))}
    assert rows["job.a"].startswith("job-") and rows["job.a"] == rows["job.a.child"] != rows["job.b"]


def test_http_request_id_is_kept():
    from docylsis.logging_setup import request_id_var
    token = request_id_var.set("req-1")
    try:
        with span("job.http"):
            pass
    finally:
        request_id_var.reset(token)
    with get_sessionmaker()() as s:
        assert s.scalars(select(Span).where(Span.step == "job.http")).one().request_id == "req-1"
