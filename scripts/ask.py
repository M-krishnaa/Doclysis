"""Ask questions against the experiment corpus with the real local model (needs Docker Qdrant + Ollama).

    uv run python scripts/ask.py "Who may terminate the Corio agreement?"
    uv run python scripts/ask.py --gold q001 q004 q017     # gold questions, gold answer shown
    uv run python scripts/ask.py --gold-split dev           # every dev question + a summary

Prints the answer, its citations (file, page, section from the chunk records), whether
each quote occurs in its cited chunk (a preview of the Step 7 verifier), latency, and
the estimated vs. server-counted prompt tokens.
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from docylsis.config import get_settings  # noqa: E402
from docylsis.generation.ask import ask, default_ask_deps  # noqa: E402
from qdrant_client import models  # noqa: E402
from eval.corpus import STATE  # noqa: E402
from eval.gold.validate_gold import load, normalize  # noqa: E402


def chunk_text(store, chunk_id: str) -> str:
    pts, _ = store.client.scroll(store.collection, limit=1, scroll_filter=models.Filter(
        must=[models.FieldCondition(key="chunk_id", match=models.MatchValue(value=chunk_id))]))
    return pts[0].payload["text"] if pts else ""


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
                llm=deps.llm, settings=settings)
        ms = (time.perf_counter() - t0) * 1000
        print(f"\n=== {item.id + ' ' if item else ''}{question}")
        if item:
            print(f"    gold ({'answerable' if item.answerable else 'unanswerable'}): {item.gold_answer or '-'}")
        print(f"    {r.status}{' (' + r.reason + ')' if r.reason else ''}  {ms:.0f} ms  "
              f"prompt tokens est {r.prompt_tokens_estimated} / counted {r.prompt_tokens}  "
              f"answer tokens {r.completion_tokens}")
        if r.message:
            print(f"    {r.message}")
        quotes_ok = []
        for c in r.claims:
            ok = any(normalize(c.quote) in normalize(chunk_text(deps.retriever.store, x.chunk_id))
                     for x in c.citations)
            quotes_ok.append(ok)
            cites = "; ".join(f"{x.filename[:40]} p{x.page} [{x.section[:30]}]" for x in c.citations) or "NONE"
            print(f"  - {c.text}\n      quote {'found' if ok else 'NOT FOUND'}: \"{c.quote}\"\n      cites: {cites}"
                  + (f"\n      ids not in context: {c.unknown_chunk_ids}" if c.unknown_chunk_ids else ""))
        rows.append({"item": item, "r": r, "ms": ms, "quotes_ok": quotes_ok})

    if len(rows) > 1:
        print("\n--- summary")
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
        q = [ok for x in answered for ok in x["quotes_ok"]]
        if q:
            print(f"quotes found in their cited chunk: {sum(q)}/{len(q)}")
        gold = [x for x in rows if x["item"]]
        if gold:
            un = [x for x in gold if not x["item"].answerable]
            print(f"unanswerable abstained: {sum(x['r'].status == 'abstained' for x in un)}/{len(un)}; "
                  f"answerable answered: {sum(x['r'].status == 'answered' for x in gold if x['item'].answerable)}"
                  f"/{len(gold) - len(un)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
