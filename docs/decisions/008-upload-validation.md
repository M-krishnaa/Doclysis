# 008 Upload validation and storage (python-multipart)

- **Problem:** uploads are the first trust boundary: client-chosen names, types and sizes reach the disk and the parser.
- **How it works:** FastAPI needs `python-multipart` to parse `multipart/form-data`. The route reads at most `max_upload_bytes + 1` bytes, then `workspace/service.py`:
  1. Ownership: a workspace that is missing or owned by someone else returns the same 404, so IDs cannot be probed.
  2. `safe_filename`: keep only the last path component (both `/` and `\`), NFKC-normalize, replace unusual characters, require `.pdf`, prefix Windows reserved names (`CON.pdf` -> `_CON.pdf`).
  3. Content: non-empty, under 20 MB, starts with `%PDF-` (the extension is only a claim).
  4. SHA-256 hash. Same name + same hash -> no-op. Same name + new hash -> 409 until Step 1d adds replacement.
  5. Write to `uploads/{workspace}/{doc}/{name}.part`, rename, insert the row. If the insert fails, the folder is deleted, so no orphan files.
  A database `UNIQUE(workspace_id, filename)` (migration 0002) makes concurrent uploads of the same name safe.
- **Why:** the checks are small and visible; the DB constraint beats an app-level race check.
- **Alternative:** `python-magic`/libmagic for type sniffing (native dependency, awkward on Windows; one header check is enough for PDF-only); streaming to disk in chunks (not needed at 20 MB).
- **Test:** `tests/test_upload.py`: valid upload + spans, duplicate, conflict, wrong type, fake PDF, empty, oversized, missing sensitivity, path traversal, name cleaning, cross-user 404, header checks, cleanup after a DB failure.
- **Limits:** `X-User` is not authentication. A `%PDF-` header does not prove the rest of the file is a valid PDF; Docling rejects broken files in Step 1b. No antivirus scan.
