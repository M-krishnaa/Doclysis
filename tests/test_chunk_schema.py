import pytest
from pydantic import ValidationError

from docylsis.schemas.chunk import PAYLOAD_INDEX_FIELDS, ChunkPayload

SPEC_EXAMPLE = {
    "chunk_id": "DOC001_P004_C03",
    "document_id": "DOC001",
    "workspace_id": "WS001",
    "owner": "user_a",
    "filename": "contract_17.pdf",
    "page": 4,
    "section": "12. Termination",
    "text": "...",
    "sensitive": False,
    "injection_detected": False,
    "scan_status": "completed",
    "scanner_version": "stub-0",
    "embedding_model": "bge-small-en-v1.5",
}


def test_spec_example_round_trips():
    assert ChunkPayload(**SPEC_EXAMPLE).model_dump() == SPEC_EXAMPLE


def test_unknown_field_rejected():
    with pytest.raises(ValidationError):
        ChunkPayload(**SPEC_EXAMPLE, version=2)  # spec: no version field in the payload


@pytest.mark.parametrize("field", ["workspace_id", "owner", "page", "sensitive"])
def test_required_field_missing_rejected(field):
    data = {k: v for k, v in SPEC_EXAMPLE.items() if k != field}
    with pytest.raises(ValidationError):
        ChunkPayload(**data)


def test_bad_scan_status_and_page_rejected():
    with pytest.raises(ValidationError):
        ChunkPayload(**{**SPEC_EXAMPLE, "scan_status": "done"})
    with pytest.raises(ValidationError):
        ChunkPayload(**{**SPEC_EXAMPLE, "page": 0})


def test_unscanned_chunk_defaults_fail_closed():
    data = {k: v for k, v in SPEC_EXAMPLE.items() if k not in ("injection_detected", "scan_status")}
    chunk = ChunkPayload(**data)
    assert chunk.scan_status == "pending" and chunk.injection_detected is True


def test_index_fields_exist_on_payload():
    assert set(PAYLOAD_INDEX_FIELDS) <= set(ChunkPayload.model_fields)
