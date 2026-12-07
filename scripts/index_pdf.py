"""Index one PDF into Docker Qdrant through the real pipeline, then run one dense and one
BM25 query against it. A quick manual check of Step 1c.

    docker compose up -d
    uv run python scripts/index_pdf.py "path\\to\\contract.pdf" "When can either party terminate?"
"""

import sys
from pathlib import Path

from qdrant_client import models

from docylsis.config import get_settings
from docylsis.db.models import Document
from docylsis.db.session import get_sessionmaker
from docylsis.ingestion.pipeline import default_deps, index_document
from docylsis.retrieval.sparse import bm25_query
from docylsis.workspace.service import upload_document, create_workspace


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    pdf, question = Path(sys.argv[1]), sys.argv[2]
    s = get_settings()
    with get_sessionmaker()() as session:
        ws = create_workspace(session, "preview")
        doc, _ = upload_document(session, owner="preview", workspace_id=ws.id, filename=pdf.name,
                                 data=pdf.read_bytes(), sensitive=False, uploads_dir=s.uploads_dir,
                                 max_bytes=s.max_upload_bytes)
    deps = default_deps()
    status = index_document(doc.id, deps)
    print(f"{doc.id}: {status}, {deps.store.count_document(doc.id)} chunks in Qdrant")
    if status != "ready":
        return 1

    only_doc = models.Filter(must=[models.FieldCondition(key="document_id",
                                                         match=models.MatchValue(value=doc.id))])
    idx, vals = bm25_query(question)
    for name, query, using in [("dense", deps.embedder.embed_query(question), "dense"),
                               ("bm25", models.SparseVector(indices=idx, values=vals), "bm25")]:
        hits = deps.store.client.query_points(s.qdrant_collection, query=query, using=using,
                                              query_filter=only_doc, limit=3).points
        print(f"\n{name}:")
        for h in hits:
            p = h.payload
            print(f"  {h.score:.3f}  p{p['page']:<3} {p['section'][:28]:<28} {' '.join(p['text'].split())[:70]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
