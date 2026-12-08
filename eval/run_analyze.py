"""Analyze-mode evaluation (Step 11) on eval/gold/analyze_gold.jsonl.

    uv run python -m eval.run_analyze                 # router decides (local without an API key)
    uv run python -m eval.run_analyze --local-only

Scoring per (document, field), against CUAD's lawyer annotations:
- present in CUAD: correct if the field was found, its quote verified, and the quote
  overlaps an annotated span (one contains the other, or at least half of the quote's
  words are in the span). Found but elsewhere = wrong; not found = missed.
- absent in CUAD: correct if not reported as found; a found value is a false positive.
Quote validity = verified items / all items the model produced (fields and dropped ones).
Results go to eval/runs/analyze-<time>.json (not committed).
"""

import argparse
import json
import random
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from qdrant_client import QdrantClient

from docylsis.analysis.analyze import FIELDS, analyze
from docylsis.config import get_settings
from docylsis.db.models import EvalRun
from docylsis.db.session import get_sessionmaker
from docylsis.generation.llm import AnthropicClient, OllamaClient
from docylsis.retrieval.embed import DIM
from docylsis.retrieval.store import ChunkStore
from docylsis.verification.verifier import normalize_quote
from docylsis.workspace.service import safe_filename
from eval import corpus
from eval.run_retrieval import git_sha

GOLD = Path(__file__).parent / "gold" / "analyze_gold.jsonl"


def overlaps(quote: str, spans: list[str]) -> bool:
    q = normalize_quote(quote)
    words = set(q.split())
    for span in map(normalize_quote, spans):
        if q in span or span in q:
            return True
        if words and len(words & set(span.split())) / len(words) >= 0.5:
            return True
    return False


def score(gold_row: dict, got: dict) -> str:
    found = got["status"] == "found"
    if not gold_row["present"]:
        return "false_positive" if found else "correct_absent"
    if not found:
        return "missed"
    return "correct" if overlaps(got["quote"], gold_row["spans"]) else "wrong"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--local-only", action="store_true")
    args = ap.parse_args()
    s = get_settings()
    state = json.loads(Path(corpus.STATE).read_text(encoding="utf-8"))
    store = ChunkStore(QdrantClient(url=s.qdrant_url), s.qdrant_collection, DIM)
    llm = OllamaClient(s.local_model, s.ollama_url)
    remote = None
    if s.anthropic_api_key is not None:
        remote = AnthropicClient(s.remote_model, api_key=s.anthropic_api_key.get_secret_value(), effort=s.remote_effort,
                                 usd_per_mtok_in=s.remote_usd_per_mtok_in, usd_per_mtok_out=s.remote_usd_per_mtok_out)
    gold: dict[str, list[dict]] = {}
    for line in GOLD.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        gold.setdefault(row["document"], []).append(row)

    outcomes, rows, docs = Counter(), [], []
    items = verified = 0
    for name, grows in gold.items():
        doc_id = state["documents"][safe_filename(name)]
        t0 = time.perf_counter()
        r = analyze(doc_id, task="extract", workspace_id=state["workspace_id"], owner=corpus.OWNER, store=store,
                    llm=llm, settings=s, local_only=args.local_only, remote_llm=remote)
        secs = time.perf_counter() - t0
        n_found = sum(f["candidates"] for f in r.fields.values())
        items += n_found
        verified += n_found - r.unverified
        print(f"\n{name[:60]}  route={r.route} batches={len(r.batches)} "
              f"invalid={sum(b.status != 'ok' for b in r.batches)} skipped={len(r.skipped)} {secs:.0f}s ${r.cost_usd:.4f}")
        for g in grows:
            got = r.fields[g["field"]]
            o = score(g, got)
            outcomes[o] += 1
            rows.append({"document": name, "field": g["field"], "present": g["present"], "outcome": o,
                         "value": got["value"], "quote": got["quote"], "status": got["status"]})
            print(f"  {g['field']:<28} {o:<15} {(got['value'] or '')[:60]}")
        docs.append({"document": name, "route": r.route, "seconds": round(secs, 1), "cost_usd": r.cost_usd,
                     "batches": [asdict(b) for b in r.batches], "skipped": len(r.skipped)})

    present = sum(g["present"] for v in gold.values() for g in v)
    absent = sum(not g["present"] for v in gold.values() for g in v)
    summary = {
        "fields": sum(outcomes.values()),
        "present_correct": f"{outcomes['correct']}/{present}",
        "present_wrong": outcomes["wrong"], "present_missed": outcomes["missed"],
        "absent_correct": f"{outcomes['correct_absent']}/{absent}",
        "quote_validity": f"{verified}/{items}",
        "seconds": round(sum(d["seconds"] for d in docs)),
        "cost_usd": round(sum(d["cost_usd"] for d in docs), 4),
        "per_field": {f: dict(Counter(r["outcome"] for r in rows if r["field"] == f)) for f in FIELDS},
    }
    print("\n" + json.dumps(summary, indent=2))
    run_id = f"analyze-{time.strftime('%Y%m%d-%H%M%S')}-{random.Random().getrandbits(16):04x}"
    config = {"local_model": s.local_model, "remote_model": s.remote_model if remote else None,
              "local_only": args.local_only, "gold_rows": len(rows), "analyze_large_batches": s.analyze_large_batches}
    sha = git_sha()
    with get_sessionmaker()() as session:
        session.add(EvalRun(id=run_id, experiment="analyze", config=config, git_sha=sha,
                            metrics={k: v for k, v in summary.items() if k != "per_field"}))
        session.commit()
    out = corpus.RUNS_DIR / f"{run_id}.json"
    out.write_text(json.dumps({"id": run_id, "git_sha": sha, "config": config, "summary": summary, "docs": docs,
                               "rows": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
