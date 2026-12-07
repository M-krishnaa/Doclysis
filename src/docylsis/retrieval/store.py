"""Qdrant collection for chunks: one point per chunk, two named vectors (Step 1c).

    dense : BGE-small, 384 dims, cosine
    bm25  : sparse, values from retrieval/sparse.py, IDF added by Qdrant (modifier=IDF)

Point IDs are UUIDs derived from chunk_id AND document version. Indexing the same
version twice overwrites it; a replacement (new version) gets new IDs, so it can be
indexed next to the old version before the old points are deleted (spec section 3).
"""

import uuid
import warnings

from qdrant_client import QdrantClient, models

from docylsis.schemas.chunk import PAYLOAD_INDEX_FIELDS, ChunkPayload

_POINT_NAMESPACE = uuid.UUID("6f1c2a8e-0d3b-4c5a-9e7f-1a2b3c4d5e6f")
_BOOL_FIELDS = {"injection_detected", "sensitive"}


def point_id(chunk_id: str, version: int) -> str:
    return str(uuid.uuid5(_POINT_NAMESPACE, f"{chunk_id}@v{version}"))


def _match(key: str, value) -> models.FieldCondition:
    return models.FieldCondition(key=key, match=models.MatchValue(value=value))


class ChunkStore:
    def __init__(self, client: QdrantClient, collection: str, dim: int):
        self.client, self.collection, self.dim = client, collection, dim

    def ensure_collection(self) -> None:
        """Create the collection and payload indexes if missing. Safe to call on every start."""
        if self.client.collection_exists(self.collection):
            return
        self.client.create_collection(
            self.collection,
            vectors_config={"dense": models.VectorParams(size=self.dim, distance=models.Distance.COSINE)},
            sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
        with warnings.catch_warnings():  # in-memory Qdrant warns that indexes are no-ops
            warnings.simplefilter("ignore", UserWarning)
            for field in PAYLOAD_INDEX_FIELDS:
                schema = models.PayloadSchemaType.BOOL if field in _BOOL_FIELDS else models.PayloadSchemaType.KEYWORD
                self.client.create_payload_index(self.collection, field, field_schema=schema)

    def upsert(self, chunks: list[ChunkPayload], dense: list[list[float]],
               sparse: list[tuple[list[int], list[float]]], version: int) -> None:
        if not (len(chunks) == len(dense) == len(sparse)):
            raise ValueError("chunks, dense and sparse must have the same length")
        points = [
            models.PointStruct(
                id=point_id(c.chunk_id, version),
                vector={"dense": d, "bm25": models.SparseVector(indices=s[0], values=s[1])},
                payload=c.model_dump(),
            )
            for c, d, s in zip(chunks, dense, sparse)
        ]
        self.client.upsert(self.collection, points=points, wait=True)

    def _delete_where(self, key: str, value: str) -> None:
        # wait=True: return only once Qdrant has applied the delete.
        if self.client.collection_exists(self.collection):
            flt = models.Filter(must=[_match(key, value)])
            self.client.delete(self.collection, points_selector=models.FilterSelector(filter=flt), wait=True)

    def delete_document(self, document_id: str) -> None:
        self._delete_where("document_id", document_id)

    def delete_workspace(self, workspace_id: str) -> None:
        self._delete_where("workspace_id", workspace_id)

    def delete_points(self, ids: list[str]) -> None:
        if ids:
            self.client.delete(self.collection, points_selector=models.PointIdsList(points=ids), wait=True)

    def point_ids(self, document_id: str) -> list[str]:
        """IDs of every point of a document, all versions (used before a replacement)."""
        if not self.client.collection_exists(self.collection):
            return []
        flt = models.Filter(must=[_match("document_id", document_id)])
        ids, offset = [], None
        while True:
            points, offset = self.client.scroll(self.collection, scroll_filter=flt, limit=256, offset=offset,
                                                with_payload=False, with_vectors=False)
            ids += [str(p.id) for p in points]
            if offset is None:
                return ids

    def count(self, key: str, value: str) -> int:
        if not self.client.collection_exists(self.collection):
            return 0
        flt = models.Filter(must=[_match(key, value)])
        return self.client.count(self.collection, count_filter=flt, exact=True).count

    def count_document(self, document_id: str) -> int:
        return self.count("document_id", document_id)
