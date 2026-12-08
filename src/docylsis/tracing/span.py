"""Custom tracing: one `span()` context manager, one row per span in the `spans` table.

Usage:
    with span("retrieval", k=20) as attrs:
        ...
        attrs["top_score"] = 0.83   # attributes can be added while the step runs

- request_id comes from the logging ContextVar, so all spans of one request share it.
  A root span opened outside an HTTP request (scripts, evals) starts its own
  request_id ("job-..."), so every Ask or Analyze call is one group on the dashboard.
- parent_id comes from a second ContextVar holding the currently open span, so
  nesting `with span(...)` blocks builds the tree automatically.
- If the block raises, the span is stored with status="error" and the exception re-raised.
- Tracing must never break a request: if writing the row fails, we log and continue.
- Only IDs, scores, counts, hashes and timings belong in attributes (spec 7.11).
  Keys that usually carry raw content are rejected outright.
"""

import logging
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone

from docylsis.db.models import Span
from docylsis.db.session import get_sessionmaker
from docylsis.logging_setup import request_id_var

log = logging.getLogger(__name__)

current_span_id: ContextVar[str | None] = ContextVar("current_span_id", default=None)

FORBIDDEN_ATTR_KEYS = frozenset({"text", "prompt", "response", "content", "question", "answer"})


def _check_attrs(attrs: dict) -> None:
    bad = FORBIDDEN_ATTR_KEYS.intersection(attrs)
    if bad:
        raise ValueError(f"span attributes must not hold raw content: {sorted(bad)}")


@contextmanager
def span(step: str, **attrs) -> Iterator[dict]:
    _check_attrs(attrs)
    span_id = str(uuid.uuid4())
    parent_id = current_span_id.get()
    token = current_span_id.set(span_id)
    rid_token = None
    if parent_id is None and request_id_var.get() == "-":
        rid_token = request_id_var.set(f"job-{uuid.uuid4().hex[:16]}")
    start_ts = datetime.now(timezone.utc)
    t0 = time.perf_counter()
    status = "ok"
    try:
        yield attrs
    except BaseException as exc:
        status = "error"
        attrs["error_type"] = type(exc).__name__
        raise
    finally:
        duration_ms = (time.perf_counter() - t0) * 1000
        current_span_id.reset(token)
        request_id = request_id_var.get()
        if rid_token is not None:
            request_id_var.reset(rid_token)
        _write(
            Span(
                span_id=span_id,
                request_id=request_id,
                parent_id=parent_id,
                step=step,
                start_ts=start_ts,
                end_ts=datetime.now(timezone.utc),
                duration_ms=round(duration_ms, 3),
                status=status,
                attributes=attrs,
            )
        )


def _write(row: Span) -> None:
    try:
        _check_attrs(row.attributes)  # catches keys added inside the block
        with get_sessionmaker()() as session:
            session.add(row)
            session.commit()
    except Exception:
        log.exception("failed to write span %s (%s)", row.step, row.span_id)
