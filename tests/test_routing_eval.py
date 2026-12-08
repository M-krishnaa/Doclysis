"""Experiment 2 scoring rules (eval/run_routing.py), as pre-registered."""

from types import SimpleNamespace as NS

from docylsis.generation.ask import AnsweredClaim, Citation
from eval.gold.validate_gold import GoldItem
from eval.run_routing import Recorder, cites_gold, correct, key_tokens, p95


def item(answer="Florida", answerable=True, doc="A.PDF", page=3):
    return GoldItem(id="q001", question="Which law?", type="factual" if answerable else "unanswerable",
                    answerable=answerable, gold_answer=answer if answerable else "",
                    evidence=[{"document": doc, "page": page, "span": "the laws of Florida"}] if answerable else [],
                    split="test")


def result(status="answered", text="", quote="", filename="A.PDF", page=3):
    claims = [AnsweredClaim(text, quote, (Citation("C1", filename, page, "LAW"),), ())] if status == "answered" else []
    return NS(status=status, claims=claims)


def test_key_tokens_numbers_words_and_both_forms():
    assert key_tokens("thirty (30) days' notice, $1,000") == {"thirty", "30", "day", "notice", "1000"}


def test_answer_with_half_the_key_tokens_is_correct():
    it = item("Five years from the Effective Date.")             # five, year, effective, date
    assert correct(it, result(text="The initial term is five years."))       # five, year: 2 of 4
    assert not correct(it, result(text="The term is ten years."))           # year: 1 of 4


def test_abstention_rules():
    assert correct(item(answerable=False), result("abstained"))
    assert not correct(item(answerable=False), result(text="Florida"))
    assert not correct(item(), result("abstained"))


def test_cites_gold_needs_document_and_page():
    assert cites_gold(item(), result(text="Florida"))
    assert not cites_gold(item(), result(text="Florida", page=4))


def test_p95_and_recorder_times_failed_calls():
    assert p95([1, 2, 3, 4, 100]) == 100 and p95([5]) == 5

    class Boom:
        model = "m"

        def complete(self, messages, **kw):
            raise RuntimeError("down")

    r = Recorder(Boom())
    try:
        r.complete([{"role": "user", "content": "hi"}])
    except RuntimeError:
        pass
    assert len(r.calls) == 1 and r.calls[0][1] == "hi" and r.model == "m"


def test_run_arm_resumes_and_checkpoints(tmp_path, monkeypatch):
    import json

    from eval import run_routing
    calls = []

    def fake_ask(question, **kw):
        calls.append(question)
        return NS(status="abstained", reason="insufficient_evidence", route=None, escalated=False, route_reason="",
                  escalation_note="", claims=[])

    monkeypatch.setattr(run_routing, "ask", fake_ask)
    a, b = item(), item().model_copy(update={"id": "q002", "question": "Second?"})
    progress = tmp_path / "p.jsonl"
    done = {("adaptive", "q001"): {"arm": "adaptive", "id": "q001", "correct": True}}
    small, strong = Recorder(NS(model="s")), Recorder(NS(model="b"))
    rows = run_routing.run_arm("adaptive", [a, b], "W", "u", NS(retriever=None, scanner=None), small, strong,
                               NS(model_copy=lambda update: None), done=done, progress=progress)
    assert calls == ["Second?"] and [r["id"] for r in rows] == ["q001", "q002"]
    saved = [json.loads(line) for line in progress.read_text().splitlines()]
    assert [r["id"] for r in saved] == ["q002"] and "strong_prompts" not in saved[0]
