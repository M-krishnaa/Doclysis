"""Experiment 2: adaptive routing (pre-registered in docs/results/02-routing.md).

    uv run python -m eval.run_routing                          # all arms, all 52 questions, sensitive test
    uv run python -m eval.run_routing --arms adaptive --limit 3  # smoke test
    uv run python -m eval.run_routing --score-labels eval/runs/routing-<id>-labels.csv

Small tier: qwen2.5:3b. Strong tier: qwen3.5:9b through Ollama in the router's remote
slot (decision note 029). Each model client is wrapped in a Recorder that times every
call and keeps the prompts, so latency includes failed attempts and model loading, and
the sensitive test can check what the strong tier actually received.
"""

import argparse
import csv
import json
import random
import re
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from docylsis.config import get_settings
from docylsis.db.models import EvalRun
from docylsis.db.session import get_sessionmaker
from docylsis.generation.ask import ask, default_ask_deps
from docylsis.generation.llm import OllamaClient
from docylsis.ingestion.pipeline import default_deps
from docylsis.verification.verifier import _content, normalize
from docylsis.workspace.service import safe_filename
from eval import corpus as corpus_mod
from eval.gold.validate_gold import GoldItem, load
from eval.metrics import bootstrap_ci, paired_bootstrap_diff
from eval.run_retrieval import git_sha

STRONG_MODEL = "qwen3.5:9b"
STRONG = {"remote_backend": "ollama", "remote_model": STRONG_MODEL, "remote_context_tokens": 8192,
          "remote_answer_tokens": 768}
ARMS = {
    "always_small": {"strong": False, "force_remote": False},
    "always_strong": {"strong": True, "force_remote": True},
    "adaptive": {"strong": True, "force_remote": False},
}
SENSITIVE = ("FTENETWORKS", "CORIOINC", "BerkshireHills")          # prefixes of CUAD file names
NOT_SENSITIVE = ("SIBANNAC", "CYBERIANOUTPOST", "BLUEROCKRESIDENTIAL")
SENSITIVE_OWNER = "eval-sensitive"
SENSITIVE_STATE = corpus_mod.RUNS_DIR / "corpus-sensitive.json"
PROGRESS = corpus_mod.RUNS_DIR / "routing-progress.jsonl"   # one row per finished question; a rerun resumes


@dataclass
class Recorder:
    """Wraps a model client: times each call and keeps its prompt text."""
    inner: object
    calls: list = field(default_factory=list)   # (seconds, prompt text, prompt tokens, completion tokens)

    @property
    def model(self):
        return self.inner.model

    def complete(self, messages, **kw):
        t = time.perf_counter()
        try:
            out = self.inner.complete(messages, **kw)
            self.calls.append((time.perf_counter() - t, "\n".join(m["content"] for m in messages),
                               out.prompt_tokens or 0, out.completion_tokens or 0))
            return out
        except Exception:
            self.calls.append((time.perf_counter() - t, "\n".join(m["content"] for m in messages), 0, 0))
            raise


# --- scoring (as pre-registered) ------------------------------------------------------

_NUM = re.compile(r"\d+(?:\.\d+)?")


def key_tokens(text: str) -> set[str]:
    t = normalize(text).replace(",", "")
    return set(_NUM.findall(t)) | _content(t)


def answer_text(result) -> str:
    return " ".join(f"{c.text} {c.quote}" for c in result.claims)


def correct(item: GoldItem, result) -> bool:
    if not item.answerable:
        return result.status == "abstained"
    if result.status != "answered":
        return False
    gold = key_tokens(item.gold_answer)
    return bool(gold) and len(gold & key_tokens(answer_text(result))) / len(gold) >= 0.5


def cites_gold(item: GoldItem, result) -> bool:
    gold = {(safe_filename(e.document), e.page) for e in item.evidence}
    return any((c.filename, c.page) in gold for cl in result.claims for c in cl.citations)


def p95(values: list[float]) -> float:
    s = sorted(values)
    return s[min(len(s) - 1, int(round(0.95 * (len(s) - 1))))]


# --- running --------------------------------------------------------------------------

def run_arm(arm: str, items: list[GoldItem], ws: str, owner: str, deps, small: Recorder, strong: Recorder,
            base, done: dict | None = None, progress: Path | None = None) -> list[dict]:
    """done: rows already finished, (arm, id) -> row, from an interrupted run.
    progress: file each new row is appended to (without its prompts)."""
    cfg = ARMS[arm]
    settings = base.model_copy(update={"force_remote": cfg["force_remote"]})
    rows = []
    for n, item in enumerate(items, 1):
        if done and (arm, item.id) in done:
            rows.append(done[(arm, item.id)])
            continue
        small.calls.clear(); strong.calls.clear()
        t0 = time.perf_counter()
        r = ask(item.question, workspace_id=ws, owner=owner, retriever=deps.retriever, llm=small, settings=settings,
                remote_llm=strong if cfg["strong"] else None, question_scanner=deps.scanner)
        total = time.perf_counter() - t0
        rows.append({
            "arm": arm, "id": item.id, "split": item.split, "type": item.type, "answerable": item.answerable,
            "status": r.status, "reason": r.reason, "route": r.route, "escalated": r.escalated,
            "route_reason": r.route_reason, "escalation_note": r.escalation_note,
            "correct": correct(item, r), "cites_gold": cites_gold(item, r) if r.status == "answered" else None,
            "seconds": round(total, 2),
            "small_calls": len(small.calls), "strong_calls": len(strong.calls),
            "strong_seconds": round(sum(c[0] for c in strong.calls), 2),
            "strong_in": sum(c[2] for c in strong.calls), "strong_out": sum(c[3] for c in strong.calls),
            "strong_prompts": [c[1] for c in strong.calls],
            "answer": answer_text(r)[:800], "gold": item.gold_answer, "question": item.question,
        })
        if progress is not None:
            with progress.open("a", encoding="utf-8") as f:
                f.write(json.dumps({k: v for k, v in rows[-1].items() if k != "strong_prompts"}) + "\n")
        print(f"  {arm:13} {n:>2}/{len(items)} {item.id} {total:6.1f}s {r.status:9} {r.reason:22} "
              f"route={r.route} esc={r.escalated} correct={rows[-1]['correct']}", flush=True)
    return rows


def summarize(rows: list[dict]) -> dict:
    out = {}
    for arm in dict.fromkeys(r["arm"] for r in rows):
        for split in ("test", "dev"):
            rs = [r for r in rows if r["arm"] == arm and r["split"] == split]
            if not rs:
                continue
            ans = [r for r in rs if r["status"] == "answered"]
            calls = sum(r["small_calls"] + r["strong_calls"] for r in rs)
            mean, lo, hi = bootstrap_ci([float(r["correct"]) for r in rs])
            out[f"{arm}/{split}"] = {
                "questions": len(rs), "correct": sum(r["correct"] for r in rs), "correct_rate": round(mean, 3),
                "correct_ci": [round(lo, 3), round(hi, 3)],
                "answerable_correct": f"{sum(r['correct'] for r in rs if r['answerable'])}/"
                                      f"{sum(r['answerable'] for r in rs)}",
                "unanswerable_abstained": f"{sum(r['correct'] for r in rs if not r['answerable'])}/"
                                          f"{sum(not r['answerable'] for r in rs)}",
                "abstained": sum(r["status"] == "abstained" for r in rs),
                "cites_gold": f"{sum(bool(r['cites_gold']) for r in ans)}/{len(ans)}",
                "latency_mean_s": round(sum(r["seconds"] for r in rs) / len(rs), 1),
                "latency_p95_s": round(p95([r["seconds"] for r in rs]), 1),
                "small_call_share": round(sum(r["small_calls"] for r in rs) / calls, 3) if calls else None,
                "escalations": sum(r["escalated"] for r in rs),
                "strong_calls": sum(r["strong_calls"] for r in rs),
                "strong_tokens_in": sum(r["strong_in"] for r in rs),
                "strong_tokens_out": sum(r["strong_out"] for r in rs),
                "strong_seconds": round(sum(r["strong_seconds"] for r in rs), 1),
            }
    for split in ("test", "dev"):
        a = {r["id"]: float(r["correct"]) for r in rows if r["arm"] == "adaptive" and r["split"] == split}
        s = {r["id"]: float(r["correct"]) for r in rows if r["arm"] == "always_strong" and r["split"] == split}
        ids = sorted(a.keys() & s.keys())
        if ids:
            d, lo, hi = paired_bootstrap_diff([a[i] for i in ids], [s[i] for i in ids])
            out[f"adaptive_minus_strong/{split}"] = {"diff": round(d, 3), "ci": [round(lo, 3), round(hi, 3)]}
    return out


def sensitive_test(cuad_items: list[GoldItem], deps, small: Recorder, strong: Recorder, base) -> dict:
    names = sorted({e.document for i in cuad_items for e in i.evidence
                    if e.document.startswith(SENSITIVE + NOT_SENSITIVE)})
    paths = [p for p in corpus_mod.choose(cuad_items, []) if p.name in names]
    sens = frozenset(p.name for p in paths if p.name.startswith(SENSITIVE))
    loaded = corpus_mod.load(paths, default_deps(), owner=SENSITIVE_OWNER, state_path=SENSITIVE_STATE,
                             sensitive=sens)
    sens_ids = {loaded.documents[safe_filename(n)] for n in sens}
    items = [i for i in cuad_items if {e.document for e in i.evidence} & set(names)]
    rows = run_arm("adaptive", items, loaded.workspace_id, SENSITIVE_OWNER, deps, small, strong, base)
    leaks = [(r["id"], d) for r in rows for p in r.pop("strong_prompts") for d in sens_ids if d in p]
    blocked = [r["id"] for r in rows
               if "privacy" in (r["route_reason"] or "") or "sensitive" in (r["escalation_note"] or "")]
    return {"documents": len(paths), "sensitive_documents": len(sens), "questions": len(rows),
            "strong_calls": sum(r["strong_calls"] for r in rows), "blocked_by_privacy": blocked,
            "sensitive_chunks_sent_to_strong": len(leaks), "leaks": leaks, "passed": not leaks,
            "rows": [{k: r[k] for k in ("id", "route", "route_reason", "escalation_note", "status", "reason",
                                        "strong_calls")} for r in rows]}


def write_labels(rows: list[dict], path: Path, n: int = 20) -> None:
    answered = [r for r in rows if r["status"] == "answered"]
    sample = random.Random(0).sample(answered, min(n, len(answered)))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["arm", "id", "question", "gold_answer", "system_answer", "your_label (correct/wrong)"])
        for r in sample:
            w.writerow([r["arm"], r["id"], r["question"], r["gold"], r["answer"], ""])


def score_labels(path: Path) -> int:
    run = json.loads(path.with_name(path.name.replace("-labels.csv", ".json")).read_text(encoding="utf-8"))
    auto = {(r["arm"], r["id"]): r["correct"] for r in run["rows"]}
    with path.open(encoding="utf-8") as f:
        labeled = [r for r in csv.DictReader(f) if r["your_label (correct/wrong)"].strip()]
    if not labeled:
        print("no labels filled in yet")
        return 1
    human = [(r["arm"], r["id"], r["your_label (correct/wrong)"].strip().lower().startswith("c")) for r in labeled]
    agree = sum(auto[(a, i)] == h for a, i, h in human)
    print(f"{len(human)} labeled; automatic scorer agrees on {agree} ({agree / len(human):.0%})")
    print(f"human: {sum(h for *_, h in human)} correct; automatic: {sum(auto[(a, i)] for a, i, _ in human)} correct")
    for a, i, h in human:
        if auto[(a, i)] != h:
            print(f"  disagree: {a} {i} human={'correct' if h else 'wrong'} auto={'correct' if auto[(a, i)] else 'wrong'}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--limit", type=int, default=0, help="first N questions only (smoke test)")
    ap.add_argument("--skip-sensitive", action="store_true")
    ap.add_argument("--score-labels", type=Path)
    args = ap.parse_args()
    if args.score_labels:
        return score_labels(args.score_labels)

    base = get_settings().model_copy(update=STRONG)
    all_items = load()
    items = sorted(all_items, key=lambda i: (i.split != "test", i.id))
    if args.limit:
        items = items[:args.limit]
    deps = default_ask_deps()
    small = Recorder(OllamaClient(base.local_model, base.ollama_url))
    strong = Recorder(OllamaClient(STRONG_MODEL, base.ollama_url, deadline=base.remote_deadline, think=False))

    paths = corpus_mod.choose(all_items, corpus_mod.read_distractors())
    corpus = corpus_mod.load(paths, default_deps())
    print(f"main corpus: {len(corpus.documents)} documents ready")

    done = {}
    if PROGRESS.exists() and not args.limit:
        for line in PROGRESS.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            done[(row["arm"], row["id"])] = row
        print(f"resuming: {len(done)} questions already done ({PROGRESS.name})")
    rows, t_start = [], time.perf_counter()
    for arm in args.arms.split(","):
        rows += run_arm(arm, items, corpus.workspace_id, corpus_mod.OWNER, deps, small, strong, base,
                        done=done, progress=None if args.limit else PROGRESS)
    for r in rows:
        r.pop("strong_prompts", None)
    summary = summarize(rows)
    sens = None if args.skip_sensitive else sensitive_test(all_items, deps, small, strong, base)

    print("\n" + json.dumps(summary, indent=1))
    if sens:
        print(f"\nsensitive test: {'PASS' if sens['passed'] else 'FAIL'}  "
              f"({sens['questions']} questions, {sens['strong_calls']} strong calls, "
              f"{len(sens['blocked_by_privacy'])} kept from the strong tier by privacy, "
              f"{sens['sensitive_chunks_sent_to_strong']} sensitive chunks sent to the strong tier)")
    run_id = f"routing-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:4]}"
    sha = git_sha()
    config = {"arms": args.arms.split(","), "questions": len(items), "small_model": base.local_model,
              "strong_model": STRONG_MODEL, "strong_settings": STRONG, "evidence_threshold": base.evidence_threshold,
              "router_doc_score": base.router_doc_score, "minutes": round((time.perf_counter() - t_start) / 60, 1)}
    metrics = {**summary, "sensitive": {k: v for k, v in (sens or {}).items() if k != "rows"}}
    with get_sessionmaker()() as s:
        s.add(EvalRun(id=run_id, experiment="routing", config=config, git_sha=sha, metrics=metrics))
        s.commit()
    out = corpus_mod.RUNS_DIR / f"{run_id}.json"
    out.write_text(json.dumps({"id": run_id, "git_sha": sha, "config": config, "summary": summary,
                               "sensitive": sens, "rows": rows}, indent=1), encoding="utf-8")
    labels = corpus_mod.RUNS_DIR / f"{run_id}-labels.csv"
    write_labels(rows, labels)
    if PROGRESS.exists() and not args.limit:
        PROGRESS.rename(corpus_mod.RUNS_DIR / f"{run_id}-progress.jsonl")
    print(f"\nSaved {run_id} (git {sha}) to eval_runs and {out}\nLabel by hand: {labels}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
