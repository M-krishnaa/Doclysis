"""Calibrate the evidence threshold on dev; report abstention precision and recall.

    uv run python -u -m eval.calibrate_evidence                 # dev: choose signal + threshold
    uv run python -u -m eval.calibrate_evidence --split test    # once, at the end: apply, no tuning

Should abstain = unanswerable question (spec section 7.3). For every question, Ask
mode retrieval runs (hybrid + rerank) and the evidence signals are recorded. Every
midpoint between observed signal values is a candidate threshold; the chosen one
maximizes balanced accuracy = mean(answer rate on answerable, abstain rate on
unanswerable), ties to the lower threshold (answer more).

Abstention precision = abstained AND unanswerable / abstained.
Abstention recall    = abstained AND unanswerable / unanswerable.
Also reported: answerable questions that were abstained on, split by whether their
gold evidence was in the top 5 (a real loss) or not (no answer was possible anyway).
"""

import argparse
import json
import uuid
from datetime import datetime, timezone

from docylsis.config import get_settings
from docylsis.db.models import EvalRun
from docylsis.db.session import get_sessionmaker
from docylsis.ingestion.pipeline import default_deps
from docylsis.retrieval.rerank import Reranker
from docylsis.retrieval.search import Retriever
from docylsis.routing.evidence import SIGNALS, config_key, signal_value
from eval import corpus as corpus_mod
from eval.gold.validate_gold import GoldItem, load
from eval.metrics import recall_at_k
from eval.run_retrieval import git_sha, judge

CONTEXT_K = 5  # chunks a prompt will carry; "evidence retrieved" means in these


def collect(retriever: Retriever, items: list[GoldItem], *, workspace_id: str, owner: str) -> list[dict]:
    rows = []
    for item in items:
        hits = retriever.hybrid_rerank(item.question, workspace_id=workspace_id, owner=owner, k=10)
        retrieved = item.answerable and recall_at_k(judge(hits, item), len(item.evidence), CONTEXT_K) > 0
        rows.append({"id": item.id, "type": item.type, "answerable": item.answerable,
                     "evidence_in_context": retrieved,
                     "signals": {s: signal_value(hits, s) for s in SIGNALS}})
    return rows


def metrics_at(rows: list[dict], signal: str, threshold: float) -> dict:
    def abstains(r):
        v = r["signals"][signal]
        return v is None or v < threshold
    unans = [r for r in rows if not r["answerable"]]
    ans = [r for r in rows if r["answerable"]]
    tp = sum(abstains(r) for r in unans)
    fp = [r for r in ans if abstains(r)]
    abstained = tp + len(fp)
    answer_rate = 1 - len(fp) / len(ans) if ans else 0.0
    abstain_rate = tp / len(unans) if unans else 0.0
    return {
        "threshold": threshold,
        "balanced_accuracy": (answer_rate + abstain_rate) / 2,
        "precision": tp / abstained if abstained else None,
        "recall": abstain_rate,
        "abstained": abstained,
        "unanswerable": len(unans),
        "answerable_abstained": [r["id"] for r in fp],
        "answerable_abstained_with_evidence": [r["id"] for r in fp if r["evidence_in_context"]],
        "unanswerable_answered": [r["id"] for r in unans if not abstains(r)],
    }


def sweep(rows: list[dict], signal: str) -> dict:
    """Best threshold for one signal (balanced accuracy, ties to the lower threshold)."""
    values = sorted({r["signals"][signal] for r in rows if r["signals"][signal] is not None})
    if not values:
        raise ValueError("no signal values")
    candidates = [values[0] - 1.0] + [(a + b) / 2 for a, b in zip(values, values[1:])] + [values[-1] + 1.0]
    return max((metrics_at(rows, signal, t) for t in candidates),
               key=lambda m: (m["balanced_accuracy"], -m["threshold"]))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--signal", choices=sorted(SIGNALS), default=None,
                    help="dev only: use this signal instead of the best balanced accuracy (record why "
                         "in decision note 019)")
    args = ap.parse_args()

    settings = get_settings()
    all_items = load()
    items = [i for i in all_items if i.split == args.split]
    deps = default_deps()
    corpus = corpus_mod.load(corpus_mod.choose(all_items, corpus_mod.read_distractors()), deps)
    retriever = Retriever(deps.store, deps.embedder, rrf_k=settings.rrf_k, candidates=settings.retrieval_candidates,
                          reranker=Reranker(settings.rerank_model), rerank_depth=settings.rerank_depth)
    key = config_key(settings.rerank_model, settings.rerank_depth)

    rows = collect(retriever, items, workspace_id=corpus.workspace_id, owner=corpus.owner)
    n_un = sum(not r["answerable"] for r in rows)
    print(f"{len(rows)} {args.split} questions ({n_un} unanswerable), config {key}\n")
    print(f"{'id':<6}{'type':<14}{'top1':>8}{'top3_mean':>11}  evidence in top {CONTEXT_K}")
    for r in sorted(rows, key=lambda r: r["signals"]["top1"] or -99):
        s = r["signals"]
        ev = "-" if not r["answerable"] else ("yes" if r["evidence_in_context"] else "no")
        print(f"{r['id']:<6}{r['type']:<14}{s['top1']:>8.2f}{s['top3_mean']:>11.2f}  {ev}")

    if args.split == "dev":
        results = {s: sweep(rows, s) for s in SIGNALS}
        chosen = args.signal or max(SIGNALS, key=lambda s: (results[s]["balanced_accuracy"], s == "top1"))
    else:
        if settings.evidence_calibrated_for != key:
            raise SystemExit(f"threshold not calibrated for {key}; run the dev calibration first")
        chosen = settings.evidence_signal
        results = {chosen: metrics_at(rows, chosen, settings.evidence_threshold)}

    for s, m in results.items():
        p = "n/a" if m["precision"] is None else f"{m['precision']:.2f}"
        print(f"\n{s}{' (chosen)' if s == chosen else ''}: threshold {m['threshold']:.3f}  "
              f"balanced accuracy {m['balanced_accuracy']:.2f}")
        print(f"  abstention precision {p}  recall {m['recall']:.2f} "
              f"({m['abstained']} abstained, {m['unanswerable']} unanswerable)")
        print(f"  unanswerable but answered: {', '.join(m['unanswerable_answered']) or '-'}")
        print(f"  answerable but abstained:  {', '.join(m['answerable_abstained']) or '-'}"
              f"  (of these, evidence was in context: {', '.join(m['answerable_abstained_with_evidence']) or '-'})")

    run_id = f"evidence-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:4]}"
    config = {"split": args.split, "config_key": key, "context_k": CONTEXT_K, "chosen_signal": chosen,
              "questions": len(rows), "unanswerable": n_un}
    sha = git_sha()
    with get_sessionmaker()() as s:
        s.add(EvalRun(id=run_id, experiment="evidence", config=config, git_sha=sha, metrics=results))
        s.commit()
    (corpus_mod.RUNS_DIR / f"{run_id}.json").write_text(
        json.dumps({"id": run_id, "git_sha": sha, "config": config, "results": results, "rows": rows}, indent=1),
        encoding="utf-8")
    if args.split == "dev":
        m = results[chosen]
        print(f"\nSet in config.py (or .env):\n  evidence_signal = \"{chosen}\"\n"
              f"  evidence_threshold = {m['threshold']:.3f}\n  evidence_calibrated_for = \"{key}\"")
    print(f"\nSaved {run_id} (git {sha})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
