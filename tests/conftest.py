import json
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config

from docylsis.config import get_settings
from docylsis.db.session import get_engine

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
    get_settings.cache_clear()
    get_engine.cache_clear()
    run_migrations(url)
    yield url
    get_engine().dispose()  # release the file handle so Windows can delete tmp_path
    get_settings.cache_clear()
    get_engine.cache_clear()


class FakeLLM:
    """Stands in for every model call in tests and CI. Returns canned, valid JSON and records calls."""

    model = "fake-llm"

    def __init__(self, reply: dict | None = None):
        self.reply = reply or {
            "claims": [{"text": "The agreement terminates after 5 years.",
                        "chunk_ids": ["DOC001_P004_C03"], "quote": "terminate after five (5) years"}]
        }
        self.calls: list[list[dict]] = []

    def complete(self, messages: list[dict]) -> str:
        self.calls.append(messages)
        return json.dumps(self.reply)


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM()
