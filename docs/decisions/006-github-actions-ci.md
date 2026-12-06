# 006 GitHub Actions CI with a mocked LLM

- **Problem:** catch regressions on every push without API keys, GPUs or cost.
- **How it works:** `.github/workflows/ci.yml` runs on Ubuntu and Windows: `uv sync --locked`, `pytest`, gold-set schema check. Model calls use the `FakeLLM` fixture in `tests/conftest.py`, which returns canned JSON and records calls. Each test gets its own migrated SQLite file.
- **Why:** free for public repos, next to the code; the Windows leg matches my dev machine.
- **Alternative:** local pre-push hook only (no record); GitLab CI.
- **Test:** the workflow itself; a green run is the Step 0 definition of done.
