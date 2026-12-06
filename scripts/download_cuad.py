"""Download and unpack CUAD v1 (CC BY 4.0, Zenodo record 4595826) into data/cuad/.

Idempotent: skips the download if a zip with the right checksum is present,
and skips extraction if the folder already exists. data/ is gitignored.

    uv run python scripts/download_cuad.py
"""

import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://zenodo.org/records/4595826/files/CUAD_v1.zip?download=1"
MD5 = "c38f490a984420b8a62600db401fafd5"  # published on the Zenodo record

DATA = Path(__file__).resolve().parents[1] / "data"
ZIP_PATH = DATA / "CUAD_v1.zip"
OUT_DIR = DATA / "cuad"


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download() -> None:
    part = ZIP_PATH.with_suffix(".part")
    print(f"downloading {URL}")
    with urllib.request.urlopen(URL, timeout=60) as resp, part.open("wb") as f:
        total = int(resp.headers.get("Content-Length", 0))
        done = 0
        while chunk := resp.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / total:6.1%}", end="", flush=True)
    print()
    part.replace(ZIP_PATH)


def main() -> int:
    DATA.mkdir(exist_ok=True)
    if not (ZIP_PATH.exists() and md5_of(ZIP_PATH) == MD5):
        download()
    actual = md5_of(ZIP_PATH)
    if actual != MD5:
        ZIP_PATH.unlink()
        print(f"checksum mismatch: expected {MD5}, got {actual}; deleted the file", file=sys.stderr)
        return 1
    print(f"md5 ok: {actual}")

    if OUT_DIR.exists():
        print(f"already extracted: {OUT_DIR}")
    else:
        with zipfile.ZipFile(ZIP_PATH) as z:
            z.extractall(OUT_DIR)
        print(f"extracted to {OUT_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
