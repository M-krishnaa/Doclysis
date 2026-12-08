"""Docylsis dashboard (Step 12): read-only views over the spans and eval_runs tables.

    uv run streamlit run ui/dashboard.py

All numbers come from docylsis.tracing.report; this file only lays them out.
"""

from datetime import datetime, timedelta, timezone

import pandas as pd
import streamlit as st

from docylsis.db.session import get_sessionmaker
from docylsis.tracing import report

st.set_page_config(page_title="Docylsis dashboard", layout="wide")
st.title("Docylsis dashboard")

window = st.sidebar.selectbox("Time window", ["Last 24 hours", "Last 7 days", "Last 30 days", "All time"], index=3)
days = {"Last 24 hours": 1, "Last 7 days": 7, "Last 30 days": 30}.get(window)
since = datetime.now(timezone.utc) - timedelta(days=days) if days else None


@st.cache_data(ttl=30)
def load(since):
    with get_sessionmaker()() as s:
        return report.load_spans(s, since), report.load_runs(s)


spans, runs = load(since)
if st.sidebar.button("Refresh"):
    st.cache_data.clear()
    st.rerun()
st.sidebar.caption(f"{len(spans):,} spans, {spans['request_id'].nunique() if len(spans) else 0:,} requests")


def pct(x):
    return "n/a" if x is None else f"{x:.0%}"


h = report.headline(spans)
c = st.columns(6)
c[0].metric("Ask requests", h["ask_requests"])
c[1].metric("Answered", pct(h["answer_rate"]), help="Share of Ask requests answered with verified claims")
c[2].metric("Escalated", pct(h["escalation_rate"]), help="Local -> remote, at most once per request")
c[3].metric("Model calls", h["model_calls"])
c[4].metric("Remote share", pct(h["remote_share"]), help="Share of model calls that went to the remote model")
c[5].metric("Estimated cost", f"${h['cost_usd']:.4f}")

tab_lat, tab_route, tab_cost, tab_verify, tab_sec, tab_runs, tab_req = st.tabs(
    ["Latency", "Routing and outcomes", "Tokens and cost", "Verifier", "Security", "Experiments", "Request trace"])

with tab_lat:
    lat = report.latency(spans)
    st.subheader("Latency per step")
    if lat.empty:
        st.info("No spans in this window.")
    else:
        top = lat.head(15).set_index("step")
        st.bar_chart(top[["p50_ms", "p95_ms"]], horizontal=True, stack=False)
        st.dataframe(lat, hide_index=True, width="stretch")

with tab_route:
    left, right = st.columns(2)
    left.subheader("Router decisions")
    left.dataframe(report.routes(spans), hide_index=True, width="stretch")
    right.subheader("Ask outcomes")
    right.dataframe(report.outcomes(spans), hide_index=True, width="stretch")
    st.subheader("Escalations")
    esc = report.escalations(spans)
    if esc.empty:
        st.caption("No escalations in this window (they need a remote model: set DOCYLSIS_ANTHROPIC_API_KEY).")
    else:
        st.dataframe(esc, hide_index=True, width="stretch")

with tab_cost:
    st.subheader("Per model")
    st.dataframe(report.usage(spans, by="model"), hide_index=True, width="stretch")
    st.subheader("Per day")
    daily = report.usage(spans, by="day")
    if not daily.empty:
        st.bar_chart(daily.set_index("day")[["prompt_tokens", "completion_tokens"]])
        st.dataframe(daily, hide_index=True, width="stretch")
    st.caption("Cost is estimated from token counts and the configured prices; local models cost 0.")

with tab_verify:
    totals, checks = report.verifier_failures(spans)
    a, b = st.columns(2)
    a.metric("Verifications", totals["verifications"])
    b.metric("Passed", totals["passed"])
    if checks.empty:
        st.caption("No verifier failures in this window.")
    else:
        st.bar_chart(checks.set_index("check"), horizontal=True)
        st.dataframe(checks, hide_index=True, width="stretch")

with tab_sec:
    sec = report.security(spans)
    cols = st.columns(4)
    cols[0].metric("Chunks scanned", f"{sec['chunks_scanned']:,}")
    cols[1].metric("Chunks flagged", sec["chunks_flagged"])
    cols[2].metric("Questions flagged", f"{sec['questions_flagged']} of {sec['questions_scanned']}")
    cols[3].metric("Outputs sanitized", f"{sec['items_removed']} removed in {sec['outputs_sanitized']}")
    st.caption(f"Scan failures: {sec['ingest_scan_failures']} at ingestion, "
               f"{sec['question_scan_failures']} at query time (both fail closed).")

with tab_runs:
    st.subheader("Evaluation runs")
    if runs.empty:
        st.info("No evaluation runs saved yet.")
    else:
        exp = st.selectbox("Experiment", sorted(runs["experiment"].unique()))
        sel = runs[runs["experiment"] == exp]
        metrics = pd.json_normalize(list(sel["metrics"]))
        metrics.index = list(sel["id"])
        st.dataframe(sel[["id", "git_sha", "created_at"]], hide_index=True, width="stretch")
        st.dataframe(metrics, width="stretch")

with tab_req:
    st.subheader("One request, step by step")
    if spans.empty:
        st.info("No spans in this window.")
    else:
        latest = (spans.groupby("request_id")["start_ts"].max().sort_values(ascending=False).head(200).index)
        rid = st.selectbox("Request", list(latest))
        trace = report.request_trace(spans, rid)
        trace["attributes"] = trace["attributes"].map(str)
        st.dataframe(trace, hide_index=True, width="stretch")
