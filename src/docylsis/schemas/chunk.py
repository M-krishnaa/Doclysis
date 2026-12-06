"""Qdrant chunk payload, fixed on day one (spec section 6). Changing it later means re-indexing."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ScanStatus = Literal["pending", "completed", "failed"]

# Step 1 creates a Qdrant payload index on each of these.
PAYLOAD_INDEX_FIELDS = (
    "workspace_id",
    "owner",
    "document_id",
    "scan_status",
    "injection_detected",
    "sensitive",
)


class ChunkPayload(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    chunk_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    workspace_id: str = Field(min_length=1)
    owner: str = Field(min_length=1)
    filename: str = Field(min_length=1)
    page: int = Field(ge=1)
    section: str
    text: str
    sensitive: bool
    # Fail-closed defaults: a chunk is unusable until a scan has completed and found nothing.
    injection_detected: bool = True
    scan_status: ScanStatus = "pending"
    scanner_version: str
    embedding_model: str
