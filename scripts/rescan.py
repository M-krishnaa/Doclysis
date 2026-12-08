"""Scan every chunk in Qdrant with the configured scanner (Step 10).

    uv run python scripts/rescan.py

Run once after Prompt Guard access is granted: chunks indexed with the stub (or whose
scan failed) are marked pending first, so they are unretrievable at once, then scanned.
Safe to rerun: chunks already scanned with the current version are skipped. On the
CUAD corpus every flag is a false positive (contracts contain no attacks), so the
flagged count measures lost recall.
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qdrant_client import QdrantClient  # noqa: E402

from docylsis.config import get_settings  # noqa: E402
from docylsis.retrieval.embed import DIM  # noqa: E402
from docylsis.retrieval.store import ChunkStore  # noqa: E402
from docylsis.security.scan import UnavailableScanner, load_scanner, rescan_store  # noqa: E402


def main() -> int:
    s = get_settings()
    scanner = load_scanner(s.scanner, s.prompt_guard_model, s.scan_threshold)
    if isinstance(scanner, UnavailableScanner):
        print(f"Prompt Guard is not available: {scanner.reason}\n"
              "Check that access to the model was granted on Hugging Face and that you are logged in.")
        return 1
    store = ChunkStore(QdrantClient(url=s.qdrant_url), s.qdrant_collection, DIM)
    t0 = time.perf_counter()
    counts = rescan_store(store, scanner)
    print(f"{scanner.version}: scanned {counts['scanned']}, flagged {counts['flagged']}, "
          f"failed {counts['failed']} in {time.perf_counter() - t0:.0f} s")
    return 0 if counts["failed"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
