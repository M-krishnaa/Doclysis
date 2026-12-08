"""Build the Analyze-mode gold set from CUAD's lawyer annotations, reproducibly.

    uv run python -m eval.gold.draft_analyze_gold > eval/gold/analyze_gold.jsonl

Six contracts drawn with a fixed seed from the experiment corpus, limited to contracts
with at most MAX_CHUNKS indexed chunks so a local run stays within minutes (a stated
bias toward shorter contracts). For each of the five predefined fields one line:
present (CUAD has an annotation) with the annotated spans, or absent (CUAD marks the
clause as missing), so "not found" is tested too. No question wording is written by
hand here: every expected value comes from CUAD.
"""

import json
import random
from pathlib import Path

from qdrant_client import QdrantClient, models

from docylsis.config import get_settings
from docylsis.workspace.service import safe_filename
from eval import corpus
from eval.gold.validate_gold import CUAD_PDF, load

SEED, N_DOCS, MAX_CHUNKS = 2026, 6, 40
CATEGORY = {"parties": "Parties", "governing_law": "Governing Law", "term": "Expiration Date",
            "renewal": "Renewal Term", "termination_for_convenience": "Termination For Convenience"}


def main() -> None:
    cuad = {c["title"]: {q["id"].split("__")[-1]: q for q in c["paragraphs"][0]["qas"]}
            for c in json.loads((CUAD_PDF.parent / "CUAD_v1.json").read_text(encoding="utf-8"))["data"]}
    state = json.loads(Path(corpus.STATE).read_text(encoding="utf-8"))
    client = QdrantClient(url=get_settings().qdrant_url)
    eligible = []
    for path in sorted(corpus.choose(load(), corpus.read_distractors()), key=lambda p: Path(p).name):
        doc_id = state["documents"].get(safe_filename(Path(path).name))
        n = client.count("chunks", count_filter=models.Filter(must=[models.FieldCondition(
            key="document_id", match=models.MatchValue(value=doc_id))]), exact=True).count if doc_id else 0
        if 0 < n <= MAX_CHUNKS and all(c in cuad.get(Path(path).stem, {}) for c in CATEGORY.values()):
            eligible.append(Path(path).name)
    picked = random.Random(SEED).sample(eligible, N_DOCS)
    for name in sorted(picked):
        qas = cuad[Path(name).stem]
        for field, cat in CATEGORY.items():
            q = qas[cat]
            spans = sorted({" ".join(a["text"].split()) for a in q["answers"]})
            print(json.dumps({"document": name, "field": field, "present": not q["is_impossible"], "spans": spans},
                             ensure_ascii=False))


if __name__ == "__main__":
    main()
