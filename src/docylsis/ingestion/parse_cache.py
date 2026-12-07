"""Parse cache: Docling output per user by content hash (spec section 7.1, Step 1e).

    cache/<owner>/<sha256>.<parser tag>.json   -> list of Blocks

Parsing is the slow step (~35 s per contract); chunking, scanning and embedding
after it take seconds. With the cache, re-indexing the same file (experiments,
a changed chunk size, a re-upload into another workspace) skips Docling.

Per user, not global: one user's upload must never be able to tell whether another
user uploaded the same file (a cache hit is faster, so a shared cache leaks that).
The parser tag holds the Docling version and options, so upgrading Docling or
switching OCR on misses the old entries instead of serving stale output.
A corrupt entry counts as a miss and is removed.
"""

import json
import logging
import os
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

from docylsis.ingestion.parse import Block

log = logging.getLogger(__name__)

PARSER_TAG = f"docling-{version('docling')}-ocr0"


def _dir(cache_dir: Path, owner: str) -> Path:
    return cache_dir / owner


def entry_path(cache_dir: Path, owner: str, content_hash: str) -> Path:
    return _dir(cache_dir, owner) / f"{content_hash}.{PARSER_TAG}.json"


def load(cache_dir: Path, owner: str, content_hash: str) -> list[Block] | None:
    path = entry_path(cache_dir, owner, content_hash)
    if not path.exists():
        return None
    try:
        return [Block(**b) for b in json.loads(path.read_text(encoding="utf-8"))]
    except (ValueError, TypeError, OSError):
        log.warning("corrupt parse cache entry %s; ignoring it", path.name)
        path.unlink(missing_ok=True)
        return None


def save(cache_dir: Path, owner: str, content_hash: str, blocks: list[Block]) -> None:
    path = entry_path(cache_dir, owner, content_hash)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(json.dumps([asdict(b) for b in blocks], ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)  # readers never see a half-written entry


def remove(cache_dir: Path, owner: str, content_hash: str) -> int:
    """Remove every entry for this file (all parser tags). Returns how many."""
    entries = list(_dir(cache_dir, owner).glob(f"{content_hash}.*.json"))
    for p in entries:
        p.unlink(missing_ok=True)
    return len(entries)
