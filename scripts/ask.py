"""Ask questions against the experiment corpus with the real local model (needs Docker Qdrant + Ollama).

    uv run python scripts/ask.py "Who may terminate the Corio agreement?"
    uv run python scripts/ask.py --gold q001 q004 q017     # gold questions, gold answer shown
    uv run python scripts/ask.py --gold-split dev           # every dev question + a summary

Prints the answer, its citations (file, page, section from the chunk records), verifier
failures (check and detail), latency, and
the estimated vs. server-counted prompt tokens.
"""

import argparse
import json
import statistics
from collections import Counter
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from docylsis.config import get_settings  # noqa: E402
from docylsis.generation.ask import ask, default_ask_deps  # noqa: E402
from eval.corpus import STATE  # noqa: E402
from eval.gold.validate_gold import load  # noqa: E402


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows console is cp1252
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?")
    ap.add_argument("--gold", nargs="*", default=[])
    ap.add_argument("--gold-split", choices=["dev", "test"])
    args = ap.parse_args()

    state = json.loads(Path(STATE).read_text(encoding="utf-8"))
    items = {i.id: i for i in load()}
    todo = [(None, args.question)] if args.question else []
    todo += [(items[q], items[q].question) for q in args.gold]
    if args.gold_split:
        todo += [(i, i.question) for i in items.values() if i.split == args.gold_split]
    if not todo:
        ap.error("give a question, --gold ids or --gold-split")

    deps, settings = default_ask_deps(), get_settings()
    rows = []
    for item, question in todo:
        t0 = time.perf_counter()
        r = ask(question, workspace_id=state["workspace_id"], owner="eval", retriever=deps.retriever,
                llm=deps.llm, settings=settings, remote_llm=deps.remote,
                question_scanner=deps.scanner)
        ms = (time.perf_counter() - t0) * 1000
        print(f"\n=== {item.id + ' ' if item else ''}{question}")
        if item:
            print(f"    gold ({'answerable' if item.answerable else 'unanswerable'}): {item.gold_answer or '-'}")
        print(f"    {r.status}{' (' + r.reason + ')' if r.reason else ''}  {ms:.0f} ms  "
              f"prompt tokens est {r.prompt_tokens_estimated} / counted {r.prompt_tokens}  "
              f"answer tokens {r.completion_tokens}")
        if r.route:
            print(f"    route {r.route} ({r.route_reason}); model {r.model}; cost ${r.cost_usd:.5f}"
                  + (f"; {r.escalation_note}" if r.escalation_note else ""))
        if r.message:
            print(f"    {r.message}")
        for c in r.claims:
            cites = "; ".join(f"{x.filename[:40]} p{x.page} [{x.section[:30]}]" for x in c.citations)
            print(f"  - {c.text}\n      quote: \"{c.quote}\"\n      cites: {cites}")
        for f in r.failures:
            print(f"  ! claim {f.claim}: {f.check} ({f.detail})")
        rows.append({"item": item, "r": r, "ms": ms})

    if len(rows) > 1:
        print("\n--- summary")
        routed = Counter(x["r"].route for x in rows if x["r"].route)
        print(f"routes: {dict(routed)}; escalated {sum(x['r'].escalated for x in rows)}; "
              f"remote cost ${sum(x['r'].cost_usd for x in rows):.4f}"
              + ("" if deps.remote else " (no remote model configured)"))
        answered = [x for x in rows if x["r"].status == "answered"]
        print(f"{len(rows)} questions: answered {len(answered)}, abstained "
              f"{len(rows) - len(answered)} ({', '.join(sorted({x['r'].reason for x in rows if x['r'].reason}))})")
        called = [x for x in rows if x["r"].prompt_tokens]
        if called:
            ratios = [x["r"].prompt_tokens / x["r"].prompt_tokens_estimated for x in called]
            print(f"model latency: mean {statistics.fmean(x['ms'] for x in called):.0f} ms, "
                  f"max {max(x['ms'] for x in called):.0f} ms over {len(called)} model calls")
            print(f"counted / estimated prompt tokens: mean {statistics.fmean(ratios):.2f}, max {max(ratios):.2f} "
                  "(must stay <= 1.0 for the budget to be safe)")
        verified = [x for x in rows if x["r"].reason in ("", "verification_failed")]
        if verified:
            checks = Counter(f.check for x in verified for f in x["r"].failures)
            print(f"verifier: {len(answered)}/{len(verified)} answers passed; failed checks: {dict(checks) or '-'}")
        gold = [x for x in rows if x["item"]]
        if gold:
            un = [x for x in gold if not x["item"].answerable]
            print(f"unanswerable abstained: {sum(x['r'].status == 'abstained' for x in un)}/{len(un)}; "
                  f"answerable answered: {sum(x['r'].status == 'answered' for x in gold if x['item'].answerable)}"
                  f"/{len(gold) - len(un)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
