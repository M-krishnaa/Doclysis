# 007 CUAD as the evaluation corpus

- **Problem:** retrieval and answer quality need real documents with expert-labeled clause spans.
- **How it works:** `scripts/download_cuad.py` fetches CUAD v1 from Zenodo record 4595826 (CC BY 4.0), checks the published MD5, and extracts to `data/cuad/` (gitignored). 510 contracts as PDF and TXT plus `CUAD_v1.json` with 41 clause categories. Gold questions (`eval/gold/gold.jsonl`) are written against those clause annotations; categories with no annotation in a contract become unanswerable questions. Evidence is a page plus a text span, so labels survive chunking changes.
- **Why:** licensed for reuse, legal text has headings and long clauses (good for structure-aware chunking), and paraphrase vs keyword questions are natural.
- **Alternative:** synthetic questions over my own documents (no external ground truth); SQuAD-style datasets (short passages, not documents).
- **Test:** `validate_gold.py` checks the schema and that every span occurs in the CUAD text (whitespace-normalized); `--strict` also requires the page.
- **Attribution:** CUAD, The Atticus Project, CC BY 4.0. Contracts are SEC filings.
