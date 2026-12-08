"""Privacy routing: sensitive chunks, the local-only toggle and patterns keep a request local."""

import pytest
from sqlalchemy import select

from docylsis.db.models import Span
from docylsis.db.session import get_sessionmaker
from docylsis.generation.context import ModelBudget, build_context
from docylsis.retrieval.search import Hit
from docylsis.routing.privacy import (PrivacyViolation, decide_privacy, ensure_remote_allowed, find_patterns,
                                      rebuild_for_remote)
from tests.test_verifier import rec

LOCAL = ModelBudget("local", 900, 100)        # room for one long chunk, not two
REMOTE = ModelBudget("remote", 32000, 1024)
def long(n):                                   # ~1,800 characters, ~600 estimated tokens
    return f"Clause text {n}. " * 120


def pack(*records, budget=REMOTE):
    return build_context([Hit(r, 1.0) for r in records], budget=budget, fixed_text="Q", max_chunks=5)


def sens(cid, text=None, sensitive=True):
    r = rec(cid, text or f"Confidential terms of {cid}.")   # distinct text: equal texts are deduplicated
    return r.model_copy(update={"sensitive": sensitive})


@pytest.mark.parametrize("text,expected", [
    ("contact jane.doe@example.com about this", ["email"]),
    ("call +91 98765 43210 tomorrow", ["phone"]),
    ("call (555) 123-4567", ["phone"]),
    ("my number is 9876543210", ["phone"]),
    ("SSN 123-45-6789", ["us_ssn"]),
    ("aadhaar 2345 6789 0123", ["india_aadhaar"]),
    ("PAN ABCDE1234F", ["india_pan"]),
    ("card 4111 1111 1111 1111", ["card_number"]),
])
def test_patterns_found(text, expected):
    assert set(expected) <= set(find_patterns(text))


@pytest.mark.parametrize("text", [
    "What is the term of the agreement signed on 2019-08-22?",
    "Does Section 12.2 allow termination within 30 days?",
    "Exhibit 10.38 says USD 1,000,000 is payable",
    "card 4111 1111 1111 1112",                                 # fails the Luhn check
    "How long must records be kept after the 2013 agreement ends?",
])
def test_ordinary_contract_questions_are_not_flagged(text):
    assert find_patterns(text) == []


def test_non_sensitive_request_may_go_remote():
    p = pack(sens("D1_P001_C01", sensitive=False))
    d = decide_privacy("What is the term?", p, user_local_only=False)
    assert (d.local_only, d.reasons) == (False, ())
    ensure_remote_allowed(d, p)          # does not raise


@pytest.mark.parametrize("question,local,records,reason", [
    ("What is the term?", False, ["sensitive"], "sensitive_chunk"),
    ("What is the term?", True, ["plain"], "user_local_only"),
    ("Email jane@example.com the term", False, ["plain"], "pattern:email"),
])
def test_each_rule_keeps_the_whole_request_local(question, local, records, reason):
    recs = [sens("D1_P001_C01", sensitive=False)] + [sens(f"D{i}_P001_C01", sensitive=r == "sensitive")
                                                    for i, r in enumerate(records, 2)]
    p = pack(*recs)
    d = decide_privacy(question, p, user_local_only=local)
    assert d.local_only and reason in d.reasons
    with pytest.raises(PrivacyViolation):
        ensure_remote_allowed(d, p)


def test_guard_checks_the_pack_itself():
    """Defense in depth: a pack with a sensitive chunk is refused even with a stale 'remote ok' decision."""
    clean = pack(sens("D1_P001_C01", sensitive=False))
    ok = decide_privacy("q", clean, user_local_only=False)
    with pytest.raises(PrivacyViolation):
        ensure_remote_allowed(ok, pack(sens("D2_P001_C01")))


def test_sensitive_chunk_that_was_dropped_does_not_count():
    p = pack(sens("D1_P001_C01", long(1), sensitive=False), sens("D2_P001_C01", long(2)), budget=LOCAL)
    assert p.chunk_ids == ("D1_P001_C01",)
    assert decide_privacy("q", p, user_local_only=False).local_only is False


def test_escalation_rebuild_rechecks_the_bigger_context():
    """Local pack is clean because the sensitive chunk did not fit; the remote rebuild has room for it."""
    hits = [Hit(sens("D1_P001_C01", long(1), sensitive=False), 2.0),
            Hit(sens("D2_P001_C01", long(2)), 1.0)]
    local = build_context(hits, budget=LOCAL, fixed_text="Q", max_chunks=5)
    assert decide_privacy("q", local, user_local_only=False).local_only is False
    remote_pack, decision = rebuild_for_remote("q", hits, budget=REMOTE, fixed_text="Q", max_chunks=5,
                                               user_local_only=False)
    assert "D2_P001_C01" in remote_pack.chunk_ids
    assert decision.local_only and decision.reasons == ("sensitive_chunk",)
    with pytest.raises(PrivacyViolation):
        ensure_remote_allowed(decision, remote_pack)


def test_rebuild_keeps_user_toggle():
    hits = [Hit(sens("D1_P001_C01", sensitive=False), 1.0)]
    _, d = rebuild_for_remote("q", hits, budget=REMOTE, fixed_text="Q", max_chunks=5, user_local_only=True)
    assert d.local_only


def test_span_records_reasons_not_text():
    decide_privacy("Email jane@example.com", pack(sens("D2_P001_C01")), user_local_only=False)
    with get_sessionmaker()() as s:
        sp = s.scalars(select(Span).where(Span.step == "privacy.check")).one()
    assert sp.attributes["reasons"] == ["sensitive_chunk", "pattern:email"]
    assert sp.attributes["sensitive_chunks"] == ["D2_P001_C01"]
    assert "jane" not in str(sp.attributes)
