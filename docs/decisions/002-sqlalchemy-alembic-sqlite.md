# 002 SQLAlchemy 2.0 + Alembic on SQLite

- **Problem:** store workspaces, documents, spans and eval runs with a schema that can evolve without losing data.
- **How it works:** typed `Mapped[...]` models define tables (`src/docylsis/db/models.py`). Alembic compares models to the database and writes a migration script (`0001_initial_tables.py`, reviewed by hand); `alembic upgrade head` applies scripts in order and records the revision in `alembic_version`. Every SQLite connection runs `PRAGMA journal_mode=WAL` (readers do not block the writer, so the dashboard can read spans while the API writes) and `PRAGMA foreign_keys=ON` (SQLite ignores FKs otherwise). `render_as_batch=True` lets later migrations alter SQLite tables by copy-and-swap.
- **Why:** SQLite is zero-ops for one user; only portable column types are used, so PostgreSQL is a URL change.
- **Alternative:** raw `sqlite3` (no migrations, hand-written SQL); PostgreSQL now (extra infrastructure before it is needed).
- **Test:** `tests/test_models_migration.py` runs the real migration on a temp DB and checks tables, span columns, WAL, FK rejection and cascade delete.
