from docylsis.config import Settings


def test_env_overrides_defaults(monkeypatch):
    monkeypatch.setenv("DOCYLSIS_LOG_LEVEL", "DEBUG")
    assert Settings().log_level == "DEBUG"


def test_default_db_is_sqlite(monkeypatch):
    monkeypatch.delenv("DOCYLSIS_DB_URL", raising=False)
    assert Settings(_env_file=None).db_url.startswith("sqlite:///")
