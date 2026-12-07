"""Validate the gold set (spec section 6).

    uv run python eval/gold/validate_gold.py            # schema + spans found in CUAD text
    uv run python eval/gold/validate_gold.py --strict   # also: every evidence page filled in
    uv run python eval/gold/validate_gold.py --pdf      # also: each page matches the PDF page index

Drafted items have "page": null until a human checks the PDF and fills it in.
Span matching ignores whitespace differences, because PDF and TXT extraction space text differently.
"""

import argparse
import re
import sys
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ROOT = Path(__file__).resolve().parents[2]
GOLD_PATH = Path(__file__).with_name("gold.jsonl")
CUAD_TXT = ROOT / "data" / "cuad" / "CUAD_v1" / "full_contract_txt"
CUAD_PDF = ROOT / "data" / "cuad" / "CUAD_v1" / "full_contract_pdf"


class Evidence(BaseModel):
    model_config = ConfigDict(extra="forbid")
    document: str = Field(min_length=1)
    page: int | None = Field(default=None, ge=1)
    span: str = Field(min_length=1)


class GoldItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(pattern=r"^q\d{3}$")
    question: str = Field(min_length=5)
    type: Literal["factual", "keyword", "paraphrase", "multi_doc", "unanswerable"]
    answerable: bool
    gold_answer: str
    evidence: list[Evidence]
    split: Literal["dev", "test"]

    @model_validator(mode="after")
    def consistent(self):
        if self.answerable != (self.type != "unanswerable"):
            raise ValueError("answerable must be false exactly when type is unanswerable")
        if self.answerable and not (self.evidence and self.gold_answer):
            raise ValueError("answerable items need a gold_answer and evidence")
        if not self.answerable and self.evidence:
            raise ValueError("unanswerable items must have no evidence")
        if self.type == "multi_doc" and len({e.document for e in self.evidence}) < 2:
            raise ValueError("multi_doc items need evidence from at least two documents")
        return self


def normalize(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def load(path: Path = GOLD_PATH) -> list[GoldItem]:
    items = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                items.append(GoldItem.model_validate_json(line))
            except ValueError as e:
                raise ValueError(f"{path.name} line {n}: {e}") from e
    ids = [i.id for i in items]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate ids")
    return items


def span_errors(items: list[GoldItem], txt_dir: Path = CUAD_TXT) -> list[str]:
    errors, cache = [], {}
    for item in items:
        for ev in item.evidence:
            stem = Path(ev.document).stem
            if stem not in cache:
                txt = txt_dir / f"{stem}.txt"
                cache[stem] = normalize(txt.read_text(encoding="utf-8")) if txt.exists() else None
            if cache[stem] is None:
                errors.append(f"{item.id}: no CUAD text for {ev.document}")
            elif normalize(ev.span) not in cache[stem]:
                errors.append(f"{item.id}: span not found in {ev.document}: {ev.span[:60]!r}")
    return errors


def pdf_pages(pdf: Path) -> list[str]:
    """Whitespace-normalized text of each PDF page, index 0 = page 1."""
    import pypdfium2  # installed with Docling; only this optional check needs it
    doc = pypdfium2.PdfDocument(pdf)
    try:
        return [normalize(page.get_textpage().get_text_range()) for page in doc]
    finally:
        doc.close()


def page_errors(items: list[GoldItem], pdf_dir: Path = CUAD_PDF) -> list[str]:
    """Check each evidence page against the PDF page index (what citations use),
    not the page number printed on the page."""
    paths = {p.name: p for p in pdf_dir.rglob("*") if p.suffix.lower() == ".pdf"}
    errors, cache = [], {}
    for item in items:
        for ev in item.evidence:
            if ev.document not in paths:
                errors.append(f"{item.id}: no CUAD PDF for {ev.document}")
                continue
            if ev.document not in cache:
                cache[ev.document] = pdf_pages(paths[ev.document])
            span = normalize(ev.span)
            found = [n for n, text in enumerate(cache[ev.document], 1) if span in text]
            if not found:
                errors.append(f"{item.id}: span not on any single PDF page (page break inside it?): "
                              f"{ev.span[:60]!r}")
            elif ev.page not in found:
                errors.append(f"{item.id}: page {ev.page}, but span is on PDF page(s) {found}")
    return errors


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict", action="store_true", help="require every evidence page")
    ap.add_argument("--pdf", action="store_true",
                    help="check every evidence page against the CUAD PDF page index")
    args = ap.parse_args()

    items = load()
    problems = []
    if CUAD_TXT.exists():
        problems += span_errors(items)
    else:
        print("CUAD text not found; skipped span check (run scripts/download_cuad.py)")
    if args.pdf:
        if CUAD_PDF.exists():
            problems += page_errors(items)
        else:
            problems.append("--pdf given but CUAD PDFs not found (run scripts/download_cuad.py)")
    missing_pages = [i.id for i in items for e in i.evidence if e.page is None]
    if args.strict and missing_pages:
        problems.append(f"pages missing: {sorted(set(missing_pages))}")

    by_type = {}
    for i in items:
        by_type[i.type] = by_type.get(i.type, 0) + 1
    print(f"{len(items)} items | by type {by_type} | "
          f"dev {sum(i.split == 'dev' for i in items)} / test {sum(i.split == 'test' for i in items)} | "
          f"evidence pages missing: {len(missing_pages)}")
    for p in problems:
        print("ERROR", p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
