"""Dashboard views over synthetic spans, and the Streamlit page run headless."""

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

from docylsis.db.session import get_sessionmaker
from docylsis.tracing import report, span

T0 = datetime(2026, 12, 1, tzinfo=timezone.utc)


def row(step, ms=10.0, span_status="ok", rid="r1", day=0, **attrs):
    return {"request_id": rid, "step": step, "start_ts": T0 + timedelta(days=day), "duration_ms": ms,
            "status": span_status, "attributes": attrs}


@pytest.fixture
def spans():
    return pd.DataFrame([
        row("ask", 100, rid="r1", **{"status": "answered", "reason": "", "escalated": False}),
        row("ask", 300, rid="r2", **{"status": "abstained", "reason": "verification_failed", "escalated": True}),
        row("ask", 50, rid="r3", **{"status": "abstained", "reason": "insufficient_evidence"}),
        row("route", rid="r1", route="local", rule="default", mode="ask"),
        row("route", rid="r2", route="local", rule="default", mode="ask"),
        row("route", rid="a1", route="local", rule="privacy", mode="analyze"),
        row("llm.local", 80, rid="r1", model="qwen", prompt_tokens=100, completion_tokens=20, cost_usd=0.0,
            truncated=False),
        row("llm.local", 90, rid="r2", model="qwen", prompt_tokens=200, completion_tokens=30, truncated=True),
        row("llm.remote", 120, rid="r2", day=1, model="haiku", prompt_tokens=1000, completion_tokens=100,
            cost_usd=0.002),
        row("escalation", rid="r2", from_model="qwen", to_model="haiku", reason="verification_failed",
            allowed=True),
        row("verify", rid="r1", passed=True, failures=[]),
        row("verify", rid="r2", passed=False, failures=[["quote_not_in_cited_chunk", 0, "C1"],
                                                       ["quote_too_short", 1, None]]),
        row("verify", rid="r2", passed=False, failures=[["quote_not_in_cited_chunk", 0, "C2"]]),
        row("ingest.scan", rid="i1", chunks=10, flagged=["C9"]),
        row("ingest.scan", rid="i2", chunks=5, flagged=[], scan_failed=True),
        row("query.scan", rid="r1", flagged=False),
        row("query.scan", rid="r4", flagged=True),
        row("query.scan", rid="r5", flagged=None),
        row("sanitize", rid="r1", removed={"images": 2}, total=2),
        row("retrieve.dense", 5, span_status="error", rid="r3"),
    ])


def test_headline(spans):
    h = report.headline(spans)
    assert (h["ask_requests"], h["answered"], h["escalated"], h["model_calls"], h["remote_calls"]) == (3, 1, 1, 3, 1)
    assert h["answer_rate"] == pytest.approx(1 / 3) and h["remote_share"] == pytest.approx(1 / 3)
    assert h["cost_usd"] == 0.002


def test_latency(spans):
    lat = report.latency(spans).set_index("step")
    assert lat.loc["ask", "calls"] == 3 and lat.loc["ask", "p50_ms"] == 100 and lat.loc["ask", "max_ms"] == 300
    assert lat.loc["retrieve.dense", "errors"] == 1
    assert report.latency(spans).iloc[0]["step"] == "ask"                    # slowest p95 first


def test_outcomes_and_routes(spans):
    o = report.outcomes(spans)
    assert set(map(tuple, o[["status", "reason"]].values)) == {
        ("answered", "-"), ("abstained", "verification_failed"), ("abstained", "insufficient_evidence")}
    r = report.routes(spans).set_index(["mode", "rule"])["decisions"]
    assert r[("ask", "default")] == 2 and r[("analyze", "privacy")] == 1


def test_usage(spans):
    by_model = report.usage(spans).set_index("model")
    assert by_model.loc["local: qwen", "prompt_tokens"] == 300 and by_model.loc["local: qwen", "truncated"] == 1
    assert by_model.loc["remote: haiku", "cost_usd"] == 0.002
    assert list(report.usage(spans, by="day")["calls"]) == [2, 1]


def test_verifier_and_escalations(spans):
    totals, checks = report.verifier_failures(spans)
    assert totals == {"verifications": 3, "passed": 1}
    assert dict(zip(checks["check"], checks["failures"])) == {"quote_not_in_cited_chunk": 2, "quote_too_short": 1}
    e = report.escalations(spans)
    assert e.iloc[0][["from_model", "to_model", "count"]].tolist() == ["qwen", "haiku", 1]


def test_security(spans):
    assert report.security(spans) == {"chunks_scanned": 15, "chunks_flagged": 1, "ingest_scan_failures": 1,
                                      "questions_scanned": 3, "questions_flagged": 1, "question_scan_failures": 1,
                                      "outputs_sanitized": 1, "items_removed": 2}


def test_empty_window():
    empty = pd.DataFrame(columns=report.SPAN_COLUMNS)
    assert report.headline(empty)["answer_rate"] is None
    for view in (report.latency, report.outcomes, report.routes, report.escalations, report.usage):
        assert view(empty).empty
    assert report.verifier_failures(empty)[0] == {"verifications": 0, "passed": 0}
    assert report.security(empty)["chunks_scanned"] == 0


def test_request_trace(spans):
    t = report.request_trace(spans, "r2")
    assert "escalation" in set(t["step"]) and len(t) == 7


def test_load_from_database():
    with span("ask", status="answered", reason="", escalated=False):
        with span("llm.local", model="qwen", prompt_tokens=5, completion_tokens=1):
            pass
    with get_sessionmaker()() as s:
        df = report.load_spans(s)
        assert report.load_spans(s, since=datetime.now(timezone.utc) + timedelta(hours=1)).empty
    assert report.headline(df)["answered"] == 1
    assert df["request_id"].nunique() == 1                          # one job, one request id


def test_dashboard_page_runs():
    from streamlit.testing.v1 import AppTest
    from docylsis.db.models import EvalRun
    with span("ask", status="abstained", reason="insufficient_evidence"):
        pass
    with get_sessionmaker()() as s:
        s.add(EvalRun(id="analyze-1", experiment="analyze", config={}, git_sha="abc",
                      metrics={"present_correct": "6/15", "seconds": 166}))
        s.commit()
    at = AppTest.from_file(str(Path(__file__).parents[1] / "ui" / "dashboard.py"), default_timeout=60).run()
    assert not at.exception
    assert at.metric[0].value == "1"


def test_trace_puts_parent_first_on_equal_start_times():
    df = pd.DataFrame([row("query.scan", 5, rid="x"), row("ask", 500, rid="x")])
    assert list(report.request_trace(df, "x")["step"]) == ["ask", "query.scan"]
