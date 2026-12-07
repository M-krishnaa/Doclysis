"""Qdrant collection for chunks: one point per chunk, two named vectors (Step 1c).

    dense : BGE-small, 384 dims, cosine
    bm25  : sparse, values from retrieval/sparse.py, IDF added by Qdrant (modifier=IDF)

Point IDs are UUIDs derived from chunk_id, so indexing the same chunk twice
overwrites it instead of creating a duplicate.
"""

import uuid
import warnings

from qdrant_client import QdrantClient, models

from docylsis.schemas.chunk import PAYLOAD_INDEX_FIELDS, ChunkPayload

_POINT_NAMESPACE = uuid.UUID("6f1c2a8e-0d3b-4c5a-9e7f-1a2b3c4d5e6f")
_BOOL_FIELDS = {"injection_detected", "sensitive"}


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(_POINT_NAMESPACE, chunk_id))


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
               sparse: list[tuple[list[int], list[float]]]) -> None:
        if not (len(chunks) == len(dense) == len(sparse)):
            raise ValueError("chunks, dense and sparse must have the same length")
        points = [
            models.PointStruct(
                id=point_id(c.chunk_id),
                vector={"dense": d, "bm25": models.SparseVector(indices=s[0], values=s[1])},
                payload=c.model_dump(),
            )
            for c, d, s in zip(chunks, dense, sparse)
        ]
        self.client.upsert(self.collection, points=points, wait=True)

    def delete_document(self, document_id: str) -> None:
        self.client.delete(
            self.collection,
            points_selector=models.FilterSelector(filter=models.Filter(must=[_match("document_id", document_id)])),
            wait=True,
        )

    def count_document(self, document_id: str) -> int:
        flt = models.Filter(must=[_match("document_id", document_id)])
        return self.client.count(self.collection, count_filter=flt, exact=True).count
