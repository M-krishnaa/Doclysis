import json
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config

from docylsis.config import get_settings
from docylsis.db.session import get_engine
from docylsis.generation.llm import LLMResult

ROOT = Path(__file__).resolve().parents[1]


def run_migrations(db_url: str) -> None:
    cfg = Config(str(ROOT / "alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", db_url)
    cfg.attributes["configure_logger"] = False
    command.upgrade(cfg, "head")


@pytest.fixture(autouse=True)
def db_url(tmp_path, monkeypatch) -> str:
    """Every test gets its own migrated SQLite file; the real docylsis.db is never touched."""
    url = f"sqlite:///{(tmp_path / 'test.db').as_posix()}"
    monkeypatch.setenv("DOCYLSIS_DB_URL", url)
    monkeypatch.setenv("DOCYLSIS_UPLOADS_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("DOCYLSIS_CACHE_DIR", str(tmp_path / "cache"))
    get_settings.cache_clear()
    get_engine.cache_clear()
    run_migrations(url)
    yield url
    get_engine().dispose()  # release the file handle so Windows can delete tmp_path
    get_settings.cache_clear()
    get_engine.cache_clear()


class RecordingIndexer:
    """Replaces background indexing in API tests: records document IDs, loads no models."""

    def __init__(self):
        self.calls: list[str] = []

    def __call__(self, document_id: str, **kw) -> str:
        self.calls.append((document_id, kw) if kw else document_id)
        return "stored"


@pytest.fixture(autouse=True)
def indexer():
    from docylsis.api.main import app
    from docylsis.ingestion.pipeline import get_indexer

    rec = RecordingIndexer()
    app.dependency_overrides[get_indexer] = lambda: rec
    yield rec
    app.dependency_overrides.pop(get_indexer, None)


@pytest.fixture(autouse=True)
def store():
    """In-memory Qdrant for every test; API deletes use it instead of Docker."""
    from qdrant_client import QdrantClient

    from docylsis.api.main import app
    from docylsis.ingestion.pipeline import get_store
    from docylsis.retrieval.store import ChunkStore

    s = ChunkStore(QdrantClient(location=":memory:"), "chunks", 384)
    app.dependency_overrides[get_store] = lambda: s
    yield s
    app.dependency_overrides.pop(get_store, None)


class FakeEmbedder:
    """Deterministic 384-dim vectors from word hashes, so similar texts get similar vectors."""

    def __init__(self, fail: bool = False):
        self.fail = fail

    def _vec(self, text: str) -> list[float]:
        import hashlib, math
        v = [0.0] * 384
        for w in text.lower().split():
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 384] += 1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    def count_truncated(self, texts):
        return 0

    def embed_passages(self, texts):
        if self.fail:
            raise RuntimeError("embedder down")
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


class FakeReranker:
    """Scores by how many distinct query words a text contains. Deterministic, no model."""

    name = "fake-reranker"

    def __init__(self):
        self.calls = 0

    def score(self, query, texts):
        self.calls += 1
        q = set(query.lower().split())
        return [float(len(q & set(t.lower().split()))) for t in texts]


class FakeLLM:
    """Stands in for every model call in tests and CI. Returns canned, valid JSON and records calls."""

    model = "fake-llm"

    def __init__(self, reply: dict | None = None):
        self.reply = reply or {
            "claims": [{"text": "The agreement terminates after 5 years.",
                        "chunk_ids": ["DOC001_P004_C03"], "quote": "terminate after five (5) years"}]
        }
        self.calls: list[list[dict]] = []

    def complete(self, messages: list[dict], **kwargs) -> LLMResult:
        self.calls.append(messages)
        self.kwargs = kwargs
        text = self.reply if isinstance(self.reply, str) else json.dumps(self.reply)
        return LLMResult(text=text, model=self.model, prompt_tokens=100, completion_tokens=20)


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM()
