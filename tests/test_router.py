"""Router rules, first match wins; every decision has a reason."""

import pytest
from sqlalchemy import select

from docylsis.db.models import Span
from docylsis.db.session import get_sessionmaker
from docylsis.generation.context import ModelBudget, build_context
from docylsis.retrieval.search import Hit
from docylsis.routing.privacy import PrivacyDecision
from docylsis.routing.router import route
from tests.test_verifier import rec

CLEAN = PrivacyDecision(False, ())
LOCAL_ONLY = PrivacyDecision(True, ("sensitive_chunk",))


def hits(*doc_scores):
    return [Hit(rec(f"D{d}_P001_C0{i}", f"text {d} {i}"), s) for i, (d, s) in enumerate(doc_scores, 1)]


def decide(question, h, privacy=CLEAN, remote=True):
    pack = build_context(h, budget=ModelBudget("m", 4096, 512), fixed_text="Q")
    return route(question, h, pack, privacy, remote_available=remote, doc_score=3.0)


ONE_DOC = hits((1, 6.0), (1, 4.0), (2, 0.5))


@pytest.mark.parametrize("question,h,privacy,remote,expected", [
    ("Compare the termination clauses", ONE_DOC, LOCAL_ONLY, True, ("local", "privacy")),
    ("Compare the termination clauses", ONE_DOC, CLEAN, False, ("local", "no_remote")),
    ("Compare the termination clauses", ONE_DOC, CLEAN, True, ("remote", "comparison")),
    ("How long does each agreement last?", ONE_DOC, CLEAN, True, ("remote", "comparison")),
    ("Calculate the total fees", ONE_DOC, CLEAN, True, ("remote", "multi_step")),
    ("What is the governing law?", hits((1, 6.0), (2, 4.0)), CLEAN, True, ("remote", "multi_document")),
    ("What is the governing law?", ONE_DOC, CLEAN, True, ("local", "default")),
])
def test_rules_first_match_wins(question, h, privacy, remote, expected):
    d = decide(question, h, privacy, remote)
    assert (d.route, d.rule) == expected and d.reason


def test_weak_documents_do_not_count():
    d = decide("What is the governing law?", hits((1, 6.0), (2, 2.9), (3, 0.1)))
    assert d.features["strong_documents"] == 1 and d.route == "local"


def test_privacy_reason_is_readable():
    d = decide("Compare them", ONE_DOC, PrivacyDecision(True, ("user_local_only", "pattern:email")))
    assert d.reason == "kept local for privacy: user_local_only, pattern:email"


def test_route_span():
    decide("Compare the two", ONE_DOC)
    with get_sessionmaker()() as s:
        sp = s.scalars(select(Span).where(Span.step == "route")).one()
    assert sp.attributes["route"] == "remote" and sp.attributes["rule"] == "comparison"
    assert sp.attributes["comparison_words"] == ["compare"]
