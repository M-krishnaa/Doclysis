"""Draw gold-set candidates from CUAD's lawyer annotations, reproducibly (seeded).

    uv run python -m eval.gold.draft_candidates > candidates.txt

Answerable candidates: a CUAD clause annotation in one of the experiment-corpus
contracts, whose span is 6-60 words and lies on exactly one PDF page. At most two
per contract and two per clause category, so no contract or topic dominates.
Unanswerable candidates: (contract, category) pairs CUAD marks as absent
(is_impossible), in categories where the question is natural to ask.

Questions are then written by hand for every drawn candidate, in order, so the
selection is not cherry-picked against the system's known failures. Pairs already
in gold.jsonl are skipped. Prints candidates; changes no file.
"""

import json
import random
from collections import Counter
from pathlib import Path

from eval import corpus
from eval.gold.validate_gold import CUAD_PDF, load, normalize, pdf_pages

CUAD_JSON = CUAD_PDF.parent / "CUAD_v1.json"
SEED = 2026

ANSWERABLE = ["Governing Law", "Expiration Date", "Renewal Term", "Notice Period To Terminate Renewal",
              "Termination For Convenience", "Anti-Assignment", "Cap On Liability", "Non-Compete",
              "Exclusivity", "Insurance", "Audit Rights", "Minimum Commitment", "Warranty Duration",
              "Liquidated Damages", "Source Code Escrow", "Change Of Control", "Most Favored Nation",
              "Post-Termination Services", "Revenue/Profit Sharing"]
UNANSWERABLE = ["Non-Compete", "Insurance", "Audit Rights", "Source Code Escrow", "Liquidated Damages",
                "Most Favored Nation", "Cap On Liability", "Minimum Commitment", "Change Of Control",
                "Covenant Not To Sue", "Warranty Duration", "No-Solicit Of Employees"]


def main() -> None:
    items = load()
    paths = corpus.choose(items, corpus.read_distractors())
    by_stem = {Path(p).stem: p for p in paths}
    used = {(e.document, e.span) for i in items for e in i.evidence}
    cuad = {c["title"]: c["paragraphs"][0]["qas"] for c in json.loads(CUAD_JSON.read_text(encoding="utf-8"))["data"]}

    answerable, unanswerable = [], []
    for stem, path in sorted(by_stem.items()):
        qas = {q["id"].split("__")[-1]: q for q in cuad.get(stem, [])}
        pages = None
        for cat in ANSWERABLE:
            q = qas.get(cat)
            if not q or q["is_impossible"]:
                continue
            for ans in q["answers"]:
                span = " ".join(ans["text"].split())
                if not 6 <= len(span.split()) <= 60 or (path.name, span) in used:
                    continue
                pages = pages or pdf_pages(path)
                found = [n for n, t in enumerate(pages, 1) if normalize(span) in t]
                if len(found) == 1:
                    answerable.append((path.name, cat, found[0], span))
                    break
        for cat in UNANSWERABLE:
            q = qas.get(cat)
            if q and q["is_impossible"]:
                unanswerable.append((path.name, cat))

    rng = random.Random(SEED)
    rng.shuffle(answerable)
    rng.shuffle(unanswerable)
    per_doc, per_cat, picked = Counter(), Counter(), []
    for cand in answerable:
        doc, cat = cand[0], cand[1]
        if per_doc[doc] < 2 and per_cat[cat] < 2:
            picked.append(cand)
            per_doc[doc] += 1
            per_cat[cat] += 1

    print(f"# {len(answerable)} answerable candidates, {len(picked)} after caps; "
          f"{len(unanswerable)} unanswerable candidates (seed {SEED})")
    print("## ANSWERABLE (in draw order)")
    for n, (doc, cat, page, span) in enumerate(picked, 1):
        print(f"A{n:02d} | {doc} | {cat} | p{page} | {span}")
    print("## UNANSWERABLE (in draw order)")
    for n, (doc, cat) in enumerate(unanswerable[:30], 1):
        print(f"U{n:02d} | {doc} | {cat}")


if __name__ == "__main__":
    main()
