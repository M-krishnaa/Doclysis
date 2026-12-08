"""Docylsis demo app (Step 14): a thin client over the HTTP API.

    uv run uvicorn docylsis.api.main:app          (terminal 1)
    uv run streamlit run ui/app.py                (terminal 2)

Every action is an API call with the X-User header, so the app gets exactly the
checks any other client gets: it cannot see another user's workspace, and it holds
no model, store or database access of its own. Each response's X-Request-ID is
shown so the run can be found in the dashboard (ui/dashboard.py).
"""

import json
import os
import urllib.error
import urllib.request
import uuid

import streamlit as st

API = os.environ.get("DOCYLSIS_API", "http://127.0.0.1:8000")


def call(method: str, path: str, user: str, *, body: dict | None = None, upload: tuple | None = None):
    """(status, data, request_id). upload = (filename, bytes, sensitive)."""
    headers = {"X-User": user}
    data = None
    if body is not None:
        data, headers["Content-Type"] = json.dumps(body).encode(), "application/json"
    elif upload is not None:
        name, content, sensitive = upload
        boundary = uuid.uuid4().hex
        safe = name.replace('"', "")
        data = (f'--{boundary}\r\nContent-Disposition: form-data; name="sensitive"\r\n\r\n'
                f'{"true" if sensitive else "false"}\r\n'
                f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{safe}"\r\n'
                f'Content-Type: application/pdf\r\n\r\n').encode() + content + f"\r\n--{boundary}--\r\n".encode()
        headers["Content-Type"] = f"multipart/form-data; boundary={boundary}"
    req = urllib.request.Request(API + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            raw = r.read()
            return r.status, (json.loads(raw) if raw else None), r.headers.get("X-Request-ID")
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            detail = json.loads(raw).get("detail", raw.decode(errors="replace"))
        except ValueError:
            detail = raw.decode(errors="replace")
        return e.code, detail, e.headers.get("X-Request-ID")
    except urllib.error.URLError as e:
        return 0, f"API not reachable at {API}: {e.reason}", None


def show_error(status, detail, rid):
    st.error(f"{status}: {detail}" + (f"  (request {rid})" if rid else ""))


st.set_page_config(page_title="Docylsis", layout="wide")
st.title("Docylsis")
user = st.sidebar.text_input("User (X-User header)", value="demo_user")

status, workspaces, rid = call("GET", "/workspaces", user)
if status != 200:
    show_error(status, workspaces, rid)
    st.stop()
if st.sidebar.button("New workspace"):
    call("POST", "/workspaces", user)
    st.rerun()
if not workspaces:
    st.info("No workspace yet: create one in the sidebar.")
    st.stop()
ws = st.sidebar.selectbox("Workspace", [w["id"] for w in workspaces])
local_only = st.sidebar.toggle("Local only (never use the remote model)", value=False)

# --- documents ---------------------------------------------------------------------
st.header("Documents")
with st.form("upload", clear_on_submit=True):
    f = st.file_uploader("PDF", type=["pdf"])
    sensitive = st.radio("Sensitivity (required)", ["not sensitive", "sensitive: local model only"], index=None)
    if st.form_submit_button("Upload") and f is not None:
        if sensitive is None:
            st.warning("Choose a sensitivity first.")
        else:
            s, d, r = call("POST", f"/workspaces/{ws}/documents", user,
                           upload=(f.name, f.getvalue(), sensitive.startswith("sensitive")))
            st.success(f"{d['status']}: {f.name}") if s in (200, 201) else show_error(s, d, r)

status, docs, rid = call("GET", f"/workspaces/{ws}/documents", user)
if status != 200:
    show_error(status, docs, rid)
    st.stop()
if docs:
    st.dataframe(docs, hide_index=True, width="stretch")
    if any(d["status"] not in ("ready", "failed") for d in docs) and st.button("Refresh status"):
        st.rerun()
else:
    st.caption("No documents in this workspace.")


def citation(c: dict | None) -> str:
    return f"{c['filename']} p{c['page']} [{c['section']}]" if c else "?"


# --- ask ---------------------------------------------------------------------------
st.header("Ask")
question = st.text_input("Question about the documents in this workspace")
if st.button("Ask", disabled=not question):
    with st.spinner("Searching, answering, verifying..."):
        s, r, rid = call("POST", f"/workspaces/{ws}/ask", user, body={"question": question, "local_only": local_only})
    if s != 200:
        show_error(s, r, rid)
    else:
        st.caption(f"request {rid} · route {r['route']} · model {r['model']} · {r['status']}")
        if r["status"] == "answered":
            for c in r["claims"]:
                st.markdown(f"**{c['text']}**")
                st.markdown(f"> {c['quote']}")
                st.caption("; ".join(citation(x) for x in c["citations"]))
        else:
            st.warning(f"No answer ({r['reason']}): {r['message']}")

# --- analyze -----------------------------------------------------------------------
st.header("Analyze one document")
ready = {d["filename"]: d["document_id"] for d in docs if d["status"] == "ready"}
if ready:
    name = st.selectbox("Document", list(ready))
    task = st.radio("Task", ["extract", "summary"], horizontal=True)
    if st.button("Analyze"):
        with st.spinner("Reading the whole document..."):
            s, r, rid = call("POST", f"/workspaces/{ws}/documents/{ready[name]}/analyze", user,
                             body={"task": task, "local_only": local_only})
        if s != 200:
            show_error(s, r, rid)
        else:
            st.caption(f"request {rid} · route {r['route']} · {r['unverified']} unverified items dropped")
            if task == "extract":
                st.dataframe([{"field": k, "status": v["status"], "value": v.get("value"),
                               "quote": v.get("quote"), "source": citation(v.get("citation"))}
                              for k, v in r["fields"].items()], hide_index=True, width="stretch")
            else:
                for p in r["points"]:
                    st.markdown(f"- {p['text']}  \n  _{citation(p['citation'])}_")
            if r["skipped"]:
                st.caption(f"{len(r['skipped'])} chunks skipped (flagged or not scanned)")
else:
    st.caption("No ready document to analyze.")
