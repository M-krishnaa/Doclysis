"""Dense, BM25 and hybrid search, all behind one access filter (Step 2).

Every query carries the same filter, inside the Qdrant query (spec section 7.2):

    workspace_id == W  AND  owner == caller  AND  scan_status == "completed"
                       AND  injection_detected == false

Inside, not after: filtering a top-K list afterwards would return fewer than K
results, and a bug in the post-filter would leak other users' text. As a second
line of defence, every returned payload is checked again; a mismatch raises
instead of returning (it would mean the filter itself is broken).

Hybrid = my RRF over a dense list and a BM25 list (each `candidates` long).
hybrid_native = Qdrant's own RRF over the same two lists, kept to compare against.
hybrid_rerank = hybrid top `rerank_depth`, rescored by the cross-encoder: the Ask
mode default (spec section 7.3). Reranking only reorders chunks the filter allowed.
"""

import re
from dataclasses import dataclass

from qdrant_client import models

from docylsis.ingestion.chunk import embed_text
from docylsis.retrieval.rrf import rrf
from docylsis.retrieval.sparse import bm25_query
from docylsis.retrieval.store import ChunkStore
from docylsis.schemas.chunk import ChunkPayload
from docylsis.tracing import span


class AccessViolation(Exception):
    """A search returned a chunk the filter should have excluded. Never expected."""


@dataclass(frozen=True)
class Hit:
    chunk: ChunkPayload
    score: float  # cosine, BM25, RRF or reranker logit by method: compare only within one


def _match(key: str, value) -> models.FieldCondition:
    return models.FieldCondition(key=key, match=models.MatchValue(value=value))


def access_filter(workspace_id: str, owner: str, *, injection_filter: bool = True) -> models.Filter:
    """The one filter every search and every Analyze chunk read uses.

    injection_filter=False drops only the scan conditions, for the security
    experiment's baseline arm (spec 7.9 B, 8). Workspace and owner always apply."""
    if not workspace_id or not owner:
        raise ValueError("workspace_id and owner are required")
    must = [_match("workspace_id", workspace_id), _match("owner", owner)]
    if injection_filter:
        must += [_match("scan_status", "completed"), _match("injection_detected", False)]
    return models.Filter(must=must)


def _check(payload: dict, workspace_id: str, owner: str, injection_filter: bool = True) -> ChunkPayload:
    chunk = ChunkPayload(**payload)
    if chunk.workspace_id != workspace_id or chunk.owner != owner:
        raise AccessViolation(f"filter let through chunk {chunk.chunk_id}")
    if injection_filter and (chunk.scan_status != "completed" or chunk.injection_detected):
        raise AccessViolation(f"filter let through unscanned or flagged chunk {chunk.chunk_id}")
    return chunk


class Retriever:
    def __init__(self, store: ChunkStore, embedder, rrf_k: int = 60, candidates: int = 50,
                 reranker=None, rerank_depth: int = 30, injection_filter: bool = True):
        self.injection_filter = injection_filter   # False only in the security experiment's baseline arm
        self.store, self.embedder = store, embedder
        self.rrf_k, self.candidates = rrf_k, candidates
        self.reranker, self.rerank_depth = reranker, rerank_depth

    def _query(self, query, using: str, flt: models.Filter, limit: int,
               workspace_id: str, owner: str) -> list[Hit]:
        if not self.store.client.collection_exists(self.store.collection):
            return []
        points = self.store.client.query_points(
            self.store.collection, query=query, using=using, query_filter=flt, limit=limit,
            with_payload=True,
        ).points
        return _dedupe([Hit(_check(p.payload, workspace_id, owner, self.injection_filter), p.score)
                        for p in points])

    def dense(self, query: str, *, workspace_id: str, owner: str, k: int = 10) -> list[Hit]:
        flt = access_filter(workspace_id, owner, injection_filter=self.injection_filter)
        with span("retrieve.dense", k=k) as attrs:
            hits = self._query(self.embedder.embed_query(query), "dense", flt, k, workspace_id, owner)
            attrs.update(hits=len(hits), top_score=hits[0].score if hits else None)
        return hits

    def bm25(self, query: str, *, workspace_id: str, owner: str, k: int = 10) -> list[Hit]:
        flt = access_filter(workspace_id, owner, injection_filter=self.injection_filter)
        with span("retrieve.bm25", k=k) as attrs:
            idx, vals = bm25_query(query)
            hits = [] if not idx else self._query(models.SparseVector(indices=idx, values=vals),
                                                  "bm25", flt, k, workspace_id, owner)
            attrs.update(hits=len(hits), top_score=hits[0].score if hits else None)
        return hits

    def hybrid(self, query: str, *, workspace_id: str, owner: str, k: int = 10) -> list[Hit]:
        with span("retrieve.hybrid", k=k, candidates=self.candidates, rrf_k=self.rrf_k) as attrs:
            dense = self.dense(query, workspace_id=workspace_id, owner=owner, k=self.candidates)
            sparse = self.bm25(query, workspace_id=workspace_id, owner=owner, k=self.candidates)
            with span("retrieve.fuse", method="rrf"):
                chunks = {h.chunk.chunk_id: h.chunk for h in dense + sparse}
                fused = rrf([[h.chunk.chunk_id for h in dense], [h.chunk.chunk_id for h in sparse]],
                            k=self.rrf_k)
            hits = [Hit(chunks[cid], score) for cid, score in fused[:k]]
            attrs["hits"] = len(hits)
        return hits

    def hybrid_rerank(self, query: str, *, workspace_id: str, owner: str, k: int = 10,
                      depth: int | None = None) -> list[Hit]:
        """Ask mode retrieval. Scores are reranker logits; ties break by chunk_id, so the
        same query over the same index always gives the same order."""
        if self.reranker is None:
            raise ValueError("hybrid_rerank needs a reranker")
        depth = depth or self.rerank_depth
        with span("retrieve.hybrid_rerank", k=k, depth=depth) as attrs:
            candidates = self.hybrid(query, workspace_id=workspace_id, owner=owner, k=depth)
            with span("retrieve.rerank", model=self.reranker.name, candidates=len(candidates)) as rr:
                scores = self.reranker.score(query, [embed_text(h.chunk) for h in candidates])
                ranked = sorted(zip(candidates, scores), key=lambda pair: (-pair[1], pair[0].chunk.chunk_id))
                rr["top_score"] = ranked[0][1] if ranked else None
                rr["gap"] = ranked[0][1] - ranked[1][1] if len(ranked) > 1 else None   # top-1 margin
            hits = [Hit(h.chunk, s) for h, s in ranked[:k]]
            attrs["hits"] = len(hits)
        return hits

    def hybrid_native(self, query: str, *, workspace_id: str, owner: str, k: int = 10) -> list[Hit]:
        """Qdrant's built-in RRF, for comparison with hybrid() in Experiment 1."""
        flt = access_filter(workspace_id, owner, injection_filter=self.injection_filter)
        with span("retrieve.hybrid_native", k=k, candidates=self.candidates) as attrs:
            if not self.store.client.collection_exists(self.store.collection):
                return []
            idx, vals = bm25_query(query)
            prefetch = [models.Prefetch(query=self.embedder.embed_query(query), using="dense",
                                        filter=flt, limit=self.candidates)]
            if idx:
                prefetch.append(models.Prefetch(query=models.SparseVector(indices=idx, values=vals),
                                                using="bm25", filter=flt, limit=self.candidates))
            points = self.store.client.query_points(
                self.store.collection, prefetch=prefetch,
                # Same k as hybrid(): with Qdrant's default k the two arms are not comparable.
                query=models.RrfQuery(rrf=models.Rrf(k=self.rrf_k)),
                query_filter=flt, limit=k, with_payload=True,
            ).points
            hits = _dedupe([Hit(_check(p.payload, workspace_id, owner, self.injection_filter), p.score)
                            for p in points])
            attrs["hits"] = len(hits)
        return hits


def _dedupe(hits: list[Hit]) -> list[Hit]:
    """Keep the best-ranked hit per chunk_id. Two exist only for a few seconds after a
    replacement, when old and new versions are both indexed (note 014)."""
    seen, out = set(), []
    for h in hits:
        if h.chunk.chunk_id not in seen:
            seen.add(h.chunk.chunk_id)
            out.append(h)
    return out


_ORDER = re.compile(r"_P(\d+)_C(\d+)$")


def reading_order(chunk_id: str) -> tuple[int, int]:
    m = _ORDER.search(chunk_id)
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


def read_document(store: ChunkStore, document_id: str, *, workspace_id: str, owner: str
                  ) -> tuple[list[ChunkPayload], list[dict]]:
    """Analyze mode's chunk read (spec 7.10): every usable chunk of one document, in
    reading order, through the same access filter as search. Also returns the chunks
    that were skipped (flagged, failed or not yet scanned) as metadata only: their
    text is never read."""
    with span("analyze.read", document_id=document_id) as attrs:
        if not store.client.collection_exists(store.collection):   # nothing indexed yet
            attrs.update(chunks=0, skipped=0)
            return [], []
        f = access_filter(workspace_id, owner)
        f.must.append(_match("document_id", document_id))
        usable, offset = [], None
        while True:
            points, offset = store.client.scroll(store.collection, scroll_filter=f, limit=256, offset=offset)
            usable += [_check(p.payload, workspace_id, owner) for p in points]
            if offset is None:
                break
        # Same workspace and owner, any scan state; payload without text.
        meta_filter = models.Filter(must=[_match("workspace_id", workspace_id), _match("owner", owner),
                                          _match("document_id", document_id)])
        meta, offset = [], None
        while True:
            points, offset = store.client.scroll(store.collection, scroll_filter=meta_filter, limit=256, offset=offset,
                                                 with_payload=["chunk_id", "page", "section", "scan_status",
                                                               "injection_detected"])
            meta += [p.payload for p in points]
            if offset is None:
                break
        ok = {c.chunk_id for c in usable}
        skipped = sorted(({"chunk_id": m["chunk_id"], "page": m["page"], "section": m["section"],
                           "why": "flagged" if m["scan_status"] == "completed" else m["scan_status"]}
                          for m in meta if m["chunk_id"] not in ok), key=lambda m: reading_order(m["chunk_id"]))
        usable = sorted(_dedupe_chunks(usable), key=lambda c: reading_order(c.chunk_id))
        attrs.update(chunks=len(usable), skipped=len(skipped))
    return usable, skipped


def _dedupe_chunks(chunks: list[ChunkPayload]) -> list[ChunkPayload]:
    """During a replacement both versions can exist briefly; keep one per chunk_id."""
    seen, out = set(), []
    for c in chunks:
        if c.chunk_id not in seen:
            seen.add(c.chunk_id)
            out.append(c)
    return out
