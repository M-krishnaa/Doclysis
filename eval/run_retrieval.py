"""Experiment 1: retrieval ablation (spec section 8): dense, BM25, hybrid (my RRF),
Qdrant's native hybrid, and hybrid + cross-encoder rerank.

    docker compose up -d
    uv run python -u -m eval.run_retrieval                              # dev split
    uv run python -u -m eval.run_retrieval --rerank-depths 20,30,50,100  # depth sweep
    uv run python -u -m eval.run_retrieval --split test                 # once, at the end

Held fixed across arms: corpus, chunks, embedding model, K. Unanswerable questions
are excluded (they calibrate the evidence threshold in step 4). Each run is saved to
the eval_runs table and to eval/runs/ with its config and git SHA.
"""

import argparse
import json
import statistics
import subprocess
import time
import uuid
from collections.abc import Callable
from datetime import datetime, timezone

from docylsis.config import get_settings
from docylsis.db.models import EvalRun
from docylsis.db.session import get_sessionmaker
from docylsis.ingestion.pipeline import default_deps
from docylsis.retrieval.rerank import Reranker
from docylsis.retrieval.search import Hit, Retriever
from docylsis.workspace.service import safe_filename
from eval import corpus as corpus_mod
from eval.gold.validate_gold import GoldItem, load
from eval.metrics import bootstrap_ci, covers, mrr, ndcg_at_k, paired_bootstrap_diff, recall_at_k

ARMS = ["dense", "bm25", "hybrid", "hybrid_native", "hybrid_rerank"]
METRICS = ["recall@5", "recall@10", "mrr", "ndcg@10"]


def judge(hits: list[Hit], item: GoldItem) -> list[set[int]]:
    """ranked[i] = indices of the evidence items the i-th hit covers."""
    targets = [(safe_filename(e.document), e.span) for e in item.evidence]
    return [{j for j, (doc, span) in enumerate(targets)
             if h.chunk.filename == doc and covers(h.chunk.text, span)} for h in hits]


def arm_functions(retriever: Retriever, arms: list[str], rerank_depths: list[int]) -> dict[str, Callable]:
    """Name -> search function. hybrid_rerank becomes one arm per depth when sweeping."""
    out: dict[str, Callable] = {}
    for arm in arms:
        if arm == "hybrid_rerank":
            for d in rerank_depths:
                name = arm if len(rerank_depths) == 1 else f"{arm}@{d}"
                out[name] = lambda q, d=d, **kw: retriever.hybrid_rerank(q, depth=d, **kw)
        else:
            out[arm] = getattr(retriever, arm)
    return out


def evaluate(arms: dict[str, Callable], items: list[GoldItem], *, workspace_id: str,
             owner: str, k: int) -> dict[str, list[dict]]:
    depth = max(k, 10)
    results: dict[str, list[dict]] = {arm: [] for arm in arms}
    for item in items:
        for arm, search in arms.items():
            t0 = time.perf_counter()
            hits = search(item.question, workspace_id=workspace_id, owner=owner, k=depth)
            latency_ms = (time.perf_counter() - t0) * 1000
            ranked, n = judge(hits, item), len(item.evidence)
            results[arm].append({
                "id": item.id, "type": item.type, "latency_ms": latency_ms,
                "recall@5": recall_at_k(ranked, n, 5), "recall@10": recall_at_k(ranked, n, 10),
                "mrr": mrr(ranked[:10]), "ndcg@10": ndcg_at_k(ranked, n, 10),
                "top": [(h.chunk.filename[:40], h.chunk.page) for h in hits[:3]],
            })
    return results


def summarize(results: dict[str, list[dict]], baseline: str = "dense") -> dict:
    out = {}
    for arm, rows in results.items():
        lat = sorted(r["latency_ms"] for r in rows)
        summary = {m: dict(zip(("mean", "lo", "hi"), bootstrap_ci([r[m] for r in rows]))) for m in METRICS}
        summary["latency_ms"] = {"mean": statistics.fmean(lat), "p95": lat[min(len(lat) - 1, int(0.95 * len(lat)))]}
        summary["by_type"] = {t: {m: statistics.fmean(r[m] for r in rows if r["type"] == t) for m in METRICS}
                              | {"n": sum(r["type"] == t for r in rows)}
                              for t in sorted({r["type"] for r in rows})}
        if arm != baseline and baseline in results:
            base = [r["ndcg@10"] for r in results[baseline]]
            summary[f"ndcg@10_vs_{baseline}"] = dict(zip(("mean", "lo", "hi"),
                                                     paired_bootstrap_diff([r["ndcg@10"] for r in rows], base)))
        summary["misses@10"] = [r["id"] for r in rows if r["recall@10"] == 0]
        out[arm] = summary
    return out


def gold_names(items: list[GoldItem]) -> set[str]:
    return {e.document for i in items for e in i.evidence}


def file_sha(path) -> str:
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def git_sha() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                             check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def print_report(summary: dict) -> None:
    print(f"\n{'arm':<18}" + "".join(f"{m:>22}" for m in METRICS) + f"{'ms mean/p95':>16}")
    for arm, s in summary.items():
        cells = "".join(f"{s[m]['mean']:>8.3f} [{s[m]['lo']:.2f},{s[m]['hi']:.2f}]" for m in METRICS)
        print(f"{arm:<18}{cells}{s['latency_ms']['mean']:>9.0f}/{s['latency_ms']['p95']:.0f}")
    print("\nnDCG@10 by question type:")
    types = sorted({t for s in summary.values() for t in s["by_type"]})
    print(f"{'arm':<18}" + "".join(f"{t:>14}" for t in types))
    for arm, s in summary.items():
        print(f"{arm:<18}" + "".join(f"{s['by_type'][t]['ndcg@10']:>10.3f} n={s['by_type'][t]['n']}"
                                     if t in s["by_type"] else f"{'-':>14}" for t in types))
    for arm, s in summary.items():
        if "ndcg@10_vs_dense" in s:
            d = s["ndcg@10_vs_dense"]
            verdict = "better" if d["lo"] > 0 else "worse" if d["hi"] < 0 else "no clear difference"
            print(f"{arm} vs dense, nDCG@10: {d['mean']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}] -> {verdict}")
    print("\nmissed in top 10 (recall@10 = 0):")
    for arm, s in summary.items():
        print(f"  {arm:<18} {', '.join(s['misses@10']) or '-'}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--rerank-depths", default=None, help="comma list, e.g. 20,30,50,100 (default: setting)")
    args = ap.parse_args()
    arms = args.arms.split(",")
    if unknown := set(arms) - set(ARMS):
        ap.error(f"unknown arms: {sorted(unknown)}")

    settings = get_settings()
    all_items = load()
    items = [i for i in all_items if i.split == args.split and i.answerable]
    deps = default_deps()

    distractors = corpus_mod.read_distractors()
    paths = corpus_mod.choose(all_items, distractors)
    print(f"Loading corpus ({len(paths)} documents: gold + {len(paths) - len(gold_names(all_items))} distractors)...")
    corpus = corpus_mod.load(paths, deps)
    gold_docs = {safe_filename(e.document) for i in all_items for e in i.evidence}
    if missing := gold_docs - set(corpus.documents):
        raise SystemExit(f"gold documents failed to index: {sorted(missing)}")
    print(f"{len(corpus.documents)} documents ready, {len(corpus.failed)} failed: {corpus.failed or ''}")

    depths = [int(d) for d in args.rerank_depths.split(",")] if args.rerank_depths else [settings.rerank_depth]
    retriever = Retriever(deps.store, deps.embedder, rrf_k=settings.rrf_k, candidates=settings.retrieval_candidates,
                          reranker=Reranker(settings.rerank_model), rerank_depth=settings.rerank_depth)
    # load BGE (and the cross-encoder) before timing anything
    retriever.dense("warm up", workspace_id=corpus.workspace_id, owner=corpus.owner)
    if "hybrid_rerank" in arms:
        retriever.hybrid_rerank("warm up", workspace_id=corpus.workspace_id, owner=corpus.owner)
    functions = arm_functions(retriever, arms, depths)

    print(f"Running {len(functions)} arms on {len(items)} {args.split} questions...")
    results = evaluate(functions, items, workspace_id=corpus.workspace_id, owner=corpus.owner,
                       k=settings.retrieval_k)
    summary = summarize(results)
    print_report(summary)

    config = {"split": args.split, "arms": arms, "questions": len(items), "corpus_docs": len(corpus.documents),
              "corpus_failed": len(corpus.failed), "distractors_file_sha": file_sha(corpus_mod.DISTRACTORS), "k": settings.retrieval_k,
              "candidates": settings.retrieval_candidates, "rrf_k": settings.rrf_k,
              "rerank_model": settings.rerank_model, "rerank_depths": depths,
              "embedding_model": settings.embedding_model, "chunk_max_words": settings.chunk_max_words,
              "chunk_overlap_words": settings.chunk_overlap_words, "bm25_avg_len": settings.bm25_avg_len}
    run_id = f"retrieval-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:4]}"
    sha = git_sha()
    with get_sessionmaker()() as s:
        s.add(EvalRun(id=run_id, experiment="retrieval", config=config, git_sha=sha, metrics=summary))
        s.commit()
    out = corpus_mod.RUNS_DIR / f"{run_id}.json"
    out.write_text(json.dumps({"id": run_id, "git_sha": sha, "config": config, "summary": summary,
                               "per_question": results}, indent=1), encoding="utf-8")
    print(f"\nSaved {run_id} (git {sha}) to eval_runs and {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
