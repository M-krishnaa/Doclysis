"""Dashboard data (Step 12, spec 7.11): plain functions from span and eval-run rows to tables.

Each view is one function over a DataFrame, so it is tested without a browser and
ui/dashboard.py only renders. Spans hold IDs, counts, scores and timings, never text,
so nothing shown here can leak document content.

Columns of `spans`: request_id, step, start_ts, duration_ms, status, attributes (dict).
"""

from datetime import datetime

import pandas as pd
from sqlalchemy import select

from docylsis.db.models import EvalRun, Span

SPAN_COLUMNS = ["request_id", "step", "start_ts", "duration_ms", "status", "attributes"]


def load_spans(session, since: datetime | None = None) -> pd.DataFrame:
    q = select(Span.request_id, Span.step, Span.start_ts, Span.duration_ms, Span.status, Span.attributes)
    if since is not None:
        q = q.where(Span.start_ts >= since)
    return pd.DataFrame(session.execute(q).all(), columns=SPAN_COLUMNS)


def load_runs(session) -> pd.DataFrame:
    rows = session.execute(select(EvalRun.id, EvalRun.experiment, EvalRun.git_sha, EvalRun.created_at,
                                  EvalRun.metrics)).all()
    df = pd.DataFrame(rows, columns=["id", "experiment", "git_sha", "created_at", "metrics"])
    return df.sort_values("created_at", ascending=False, ignore_index=True)


def _steps(spans: pd.DataFrame, *names: str, prefix: str | None = None) -> pd.DataFrame:
    """Rows of the given steps, with their attributes expanded into columns."""
    mask = spans["step"].isin(names)
    if prefix:
        mask |= spans["step"].str.startswith(prefix)
    rows = spans[mask]
    attrs = pd.DataFrame(list(rows["attributes"]), index=rows.index)
    # The span's own status (ok/error) is renamed so an attribute such as Ask's
    # status (answered/abstained) keeps its name.
    return rows.drop(columns="attributes").rename(columns={"status": "span_status"}).join(attrs)


def latency(spans: pd.DataFrame) -> pd.DataFrame:
    """Latency per step: calls, p50, p95, max (ms) and errors, slowest p95 first."""
    if spans.empty:
        return pd.DataFrame(columns=["step", "calls", "p50_ms", "p95_ms", "max_ms", "errors"])
    g = spans.groupby("step")
    out = pd.DataFrame({"calls": g.size(), "p50_ms": g["duration_ms"].quantile(0.5),
                        "p95_ms": g["duration_ms"].quantile(0.95), "max_ms": g["duration_ms"].max(),
                        "errors": g["status"].apply(lambda s: int((s == "error").sum()))})
    return out.round(1).sort_values("p95_ms", ascending=False).reset_index()


def outcomes(spans: pd.DataFrame) -> pd.DataFrame:
    """Ask requests by status and reason (answered, or why it abstained)."""
    ask = _steps(spans, "ask")
    if ask.empty:
        return pd.DataFrame(columns=["status", "reason", "requests"])
    ask["reason"] = ask["reason"].fillna("").replace("", "-")
    return ask.groupby(["status", "reason"]).size().rename("requests").reset_index() \
        .sort_values("requests", ascending=False, ignore_index=True)


def routes(spans: pd.DataFrame) -> pd.DataFrame:
    """Router decisions by mode, route and rule."""
    r = _steps(spans, "route")
    if r.empty:
        return pd.DataFrame(columns=["mode", "route", "rule", "decisions"])
    r["mode"] = r.get("mode", pd.Series(index=r.index, dtype=object)).fillna("ask")
    return r.groupby(["mode", "route", "rule"]).size().rename("decisions").reset_index()


def headline(spans: pd.DataFrame) -> dict:
    """Top-line numbers: requests, answer and abstain rates, remote share, escalations, cost."""
    ask = _steps(spans, "ask")
    llm = _steps(spans, prefix="llm.")
    n = len(ask)
    escalated = int(ask["escalated"].fillna(False).astype(bool).sum()) if n and "escalated" in ask else 0
    calls = len(llm)
    remote = int((llm["step"] == "llm.remote").sum()) if calls else 0
    cost = float(llm["cost_usd"].fillna(0).sum()) if calls and "cost_usd" in llm else 0.0
    answered = int((ask["status"] == "answered").sum()) if n else 0
    return {"ask_requests": n, "answered": answered, "answer_rate": answered / n if n else None,
            "escalated": escalated, "escalation_rate": escalated / n if n else None,
            "model_calls": calls, "remote_calls": remote, "remote_share": remote / calls if calls else None,
            "cost_usd": round(cost, 4)}


def escalations(spans: pd.DataFrame) -> pd.DataFrame:
    """Escalation attempts by from-model, to-model, reason and whether privacy allowed it."""
    e = _steps(spans, "escalation")
    cols = ["from_model", "to_model", "reason", "allowed"]
    if e.empty:
        return pd.DataFrame(columns=cols + ["count"])
    return e.groupby(cols, dropna=False).size().rename("count").reset_index()


def usage(spans: pd.DataFrame, by: str = "model") -> pd.DataFrame:
    """Model calls, tokens and estimated cost, per model (by="model") or per day (by="day")."""
    llm = _steps(spans, prefix="llm.")
    cols = ["calls", "prompt_tokens", "completion_tokens", "cost_usd", "truncated"]
    if llm.empty:
        return pd.DataFrame(columns=[by] + cols)
    for c in ("prompt_tokens", "completion_tokens", "cost_usd"):
        llm[c] = pd.to_numeric(llm.get(c), errors="coerce").fillna(0)
    llm["truncated"] = llm.get("truncated", False)
    llm["truncated"] = llm["truncated"].fillna(False).astype(bool)
    llm["day"] = pd.to_datetime(llm["start_ts"], utc=True).dt.date
    llm["model"] = llm["step"].str.removeprefix("llm.") + ": " + llm["model"].fillna("?")
    g = llm.groupby(by)
    out = pd.DataFrame({"calls": g.size(), "prompt_tokens": g["prompt_tokens"].sum().astype(int),
                        "completion_tokens": g["completion_tokens"].sum().astype(int),
                        "cost_usd": g["cost_usd"].sum().round(4), "truncated": g["truncated"].sum().astype(int)})
    return out.reset_index()


def verifier_failures(spans: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Verifications run and passed, and failures by check (each failure is (check, claim, chunk))."""
    v = _steps(spans, "verify")
    if v.empty:
        return {"verifications": 0, "passed": 0}, pd.DataFrame(columns=["check", "failures"])
    checks = [f[0] for fs in v["failures"].dropna() for f in fs]
    table = pd.Series(checks, dtype=object).value_counts().rename_axis("check").rename("failures").reset_index()
    return {"verifications": len(v), "passed": int(v["passed"].fillna(False).astype(bool).sum())}, table


def security(spans: pd.DataFrame) -> dict:
    """Injection scanning and output sanitization counts."""
    ingest = _steps(spans, "ingest.scan")
    query = _steps(spans, "query.scan")
    sani = _steps(spans, "sanitize")
    flagged = sum(len(f) for f in ingest.get("flagged", pd.Series(dtype=object)).dropna())
    failed = int(ingest.get("scan_failed", pd.Series(dtype=object)).fillna(False).astype(bool).sum())
    qflags = query.get("flagged", pd.Series(dtype=object))
    return {"chunks_scanned": int(pd.to_numeric(ingest.get("chunks"), errors="coerce").fillna(0).sum())
            if not ingest.empty else 0,
            "chunks_flagged": flagged, "ingest_scan_failures": failed,
            "questions_scanned": len(query), "questions_flagged": int((qflags == True).sum()),  # noqa: E712
            "question_scan_failures": int(qflags.isna().sum()) if not query.empty else 0,
            "outputs_sanitized": len(sani),
            "items_removed": int(pd.to_numeric(sani.get("total"), errors="coerce").fillna(0).sum())
            if not sani.empty else 0}


def request_trace(spans: pd.DataFrame, request_id: str) -> pd.DataFrame:
    """Every step of one request, in time order: the drill-down view."""
    # Windows' wall clock is coarse, so a parent and its first child can share a start
    # time; the longer span (the parent) goes first.
    r = spans[spans["request_id"] == request_id].sort_values(["start_ts", "duration_ms"], ascending=[True, False])
    return r[["start_ts", "step", "duration_ms", "status", "attributes"]].reset_index(drop=True)
