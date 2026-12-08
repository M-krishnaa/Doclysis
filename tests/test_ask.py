"""Ask mode end to end with fakes: retrieval, evidence gate, context, model, citations."""

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from docylsis.api.main import app
from docylsis.config import get_settings
from docylsis.db.models import Span
from docylsis.db.session import get_sessionmaker
from docylsis.generation.ask import ANSWER_SCHEMA, AskDeps, ask, get_ask_deps
from docylsis.generation.llm import DegenerateOutput, LLMError
from docylsis.retrieval.search import Retriever
from tests.conftest import FakeEmbedder, FakeLLM, FakeReranker
from tests.test_search import chunk, index

Q = "can either party terminate the agreement with notice"
GOOD = "DA1_P004_C01"


@pytest.fixture
def retriever(store):
    index(store, [
        chunk(GOOD, ws="WSA", owner="user_a", text="Either party may terminate the agreement with thirty days notice."),
        chunk("DA1_P002_C01", ws="WSA", owner="user_a", text="Fees are due monthly."),
        chunk("DB1_P001_C01", ws="WSB", owner="user_b", text="Either party may terminate the agreement with notice."),
    ])
    return Retriever(store, FakeEmbedder(), candidates=10, reranker=FakeReranker(), rerank_depth=10)


def reply(*claims, insufficient=False):
    return {"insufficient": insufficient,
            "claims": [{"text": t, "chunk_ids": ids, "quote": q} for t, ids, q in claims]}


def run(retriever, llm, question=Q, owner="user_a", ws="WSA"):
    return ask(question, workspace_id=ws, owner=owner, retriever=retriever, llm=llm, settings=get_settings())


def test_answer_with_citations_from_chunk_records(retriever):
    llm = FakeLLM(reply(("Yes, on thirty days notice.", [GOOD], "terminate the agreement with thirty days notice")))
    r = run(retriever, llm)
    assert r.status == "answered" and len(r.claims) == 1
    (c,) = r.claims[0].citations
    assert (c.chunk_id, c.filename, c.page, c.section) == (GOOD, "c.pdf", 1, "TERM")   # from the chunk record
    assert r.claims[0].unknown_chunk_ids == ()
    assert r.prompt_tokens == 100 and r.prompt_tokens_estimated > 0


def test_prompt_has_delimited_sources_and_only_own_chunks(retriever):
    llm = FakeLLM(reply(("x", [GOOD], "with thirty days notice")))
    run(retriever, llm)
    system, user = llm.calls[0]
    assert system["role"] == "system" and "untrusted" in system["content"]
    assert f'<source id="{GOOD}"' in user["content"] and "DB1_P001_C01" not in user["content"]
    assert llm.kwargs["schema"] == ANSWER_SCHEMA
    assert llm.kwargs["num_ctx"] == get_settings().local_num_ctx     # always sent explicitly


def test_cited_id_outside_context_fails_verification(retriever):
    llm = FakeLLM(reply(("x", [GOOD, "DB1_P001_C01", "MADE_UP"], "with thirty days notice")))
    r = run(retriever, llm)
    assert (r.status, r.reason, r.claims) == ("abstained", "verification_failed", [])
    assert [(f.check, f.chunk_id) for f in r.failures] == [("chunk_not_in_context", "DB1_P001_C01"),
                                                          ("chunk_not_in_context", "MADE_UP")]


def test_made_up_quote_fails_verification(retriever):
    r = run(retriever, FakeLLM(reply(("x", [GOOD], "the parties agree to arbitration"))))
    assert r.reason == "verification_failed" and r.failures[0].check == "quote_not_in_cited_chunk"
    assert "not shown" in r.message


def test_insufficient_evidence_abstains_without_calling_the_model(retriever):
    llm = FakeLLM()
    r = run(retriever, llm, question="zebra quantum velvet")
    assert (r.status, r.reason) == ("abstained", "insufficient_evidence") and llm.calls == []
    assert "support" in r.message or "No passage" in r.message


def test_other_users_question_sees_nothing(retriever):
    llm = FakeLLM()
    r = run(retriever, llm, owner="user_b")          # user_b, workspace WSA: no chunks pass the filter
    assert r.reason == "insufficient_evidence" and llm.calls == []


@pytest.mark.parametrize("bad", ["not json", '{"claims": [{"text": "x", "chunk_ids": [], "quote": "q"}]}',
                                 '{"claims": [{"text": "x"}]}'])
def test_invalid_output_abstains(retriever, bad):
    r = run(retriever, FakeLLM(bad))
    assert (r.status, r.reason) == ("abstained", "invalid_output") and r.claims == []


def test_model_declines(retriever):
    assert run(retriever, FakeLLM(reply(insufficient=True))).reason == "model_declined"
    assert run(retriever, FakeLLM(reply())).reason == "model_declined"


def test_model_error_abstains(retriever):
    class Down(FakeLLM):
        def complete(self, messages, **kw):
            raise LLMError("down")
    assert run(retriever, Down()).reason == "model_error"


def test_spans_no_text(retriever):
    run(retriever, FakeLLM(reply(("x", [GOOD], "with thirty days notice"))))
    with get_sessionmaker()() as s:
        spans = {sp.step: sp for sp in s.scalars(select(Span))}
    assert {"ask", "evidence.check", "context.build", "llm.local", "verify"} <= spans.keys()
    assert spans["llm.local"].parent_id == spans["ask"].span_id
    assert spans["llm.local"].attributes["prompt_tokens"] == 100
    assert spans["ask"].attributes["status"] == "answered"
    assert "terminate" not in str([sp.attributes for sp in spans.values()])


def test_endpoint(retriever):
    llm = FakeLLM(reply(("Yes.", [GOOD], "thirty days notice")))
    app.dependency_overrides[get_ask_deps] = lambda: AskDeps(retriever, llm)
    try:
        client = TestClient(app)
        ws = client.post("/workspaces", headers={"X-User": "user_a"}).json()["id"]
        # chunks were indexed under workspace WSA; ask in the new, empty workspace -> abstain
        r = client.post(f"/workspaces/{ws}/ask", json={"question": Q}, headers={"X-User": "user_a"})
        assert r.status_code == 200 and r.json()["reason"] == "insufficient_evidence"
        assert client.post(f"/workspaces/{ws}/ask", json={"question": Q},
                           headers={"X-User": "user_b"}).status_code == 404
        assert client.post(f"/workspaces/{ws}/ask", json={"question": ""},
                           headers={"X-User": "user_a"}).status_code == 422
    finally:
        app.dependency_overrides.pop(get_ask_deps, None)


def test_schema_is_bounded_against_repetition_loops():
    claim = ANSWER_SCHEMA["$defs"]["Claim"]["properties"]
    assert claim["chunk_ids"]["maxItems"] == 3 and claim["quote"]["maxLength"] == 200
    assert ANSWER_SCHEMA["properties"]["claims"]["maxItems"] == 3


def test_model_loop_is_invalid_output_not_server_error(retriever):
    class Loops(FakeLLM):
        def complete(self, messages, **kw):
            raise DegenerateOutput("prediction aborted, token repeat limit reached")
    assert run(retriever, Loops()).reason == "invalid_output"


def test_ask_records_privacy_decision(retriever):
    good = reply(("Yes.", [GOOD], "with thirty days notice"))
    assert run(retriever, FakeLLM(good)).local_only is False
    r = ask(Q, workspace_id="WSA", owner="user_a", retriever=retriever, llm=FakeLLM(good),
            settings=get_settings(), local_only=True)
    assert r.local_only is True and r.privacy_reasons == ("user_local_only",)
    r = run(retriever, FakeLLM(good), question=Q + " email me at a@b.com")
    assert "pattern:email" in r.privacy_reasons
