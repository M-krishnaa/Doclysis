# 007 CUAD as the evaluation corpus

- **Problem:** retrieval and answer quality need real documents with expert-labeled clause spans.
- **How it works:** `scripts/download_cuad.py` fetches CUAD v1 from Zenodo record 4595826 (CC BY 4.0), checks the published MD5, and extracts to `data/cuad/` (gitignored). 510 contracts as PDF and TXT plus `CUAD_v1.json` with 41 clause categories. Gold questions (`eval/gold/gold.jsonl`) are written against those clause annotations; categories with no annotation in a contract become unanswerable questions. Evidence is a page plus a text span, so labels survive chunking changes.
- **Why:** licensed for reuse, legal text has headings and long clauses (good for structure-aware chunking), and paraphrase vs keyword questions are natural.
- **Alternative:** synthetic questions over my own documents (no external ground truth); SQuAD-style datasets (short passages, not documents).
- **Test:** `validate_gold.py` checks the schema and that every span occurs in the CUAD text (whitespace-normalized); `--strict` also requires the page.
- **Attribution:** CUAD, The Atticus Project, CC BY 4.0. Contracts are SEC filings.

## How the gold set was built (52 items)

- **q001-q020:** written by hand against CUAD annotations; pages verified against the PDF page index with `validate_gold.py --pdf` (15 labels were corrected from printed page numbers, commit 921709b).
- **q021-q052:** candidates drawn reproducibly by `eval/gold/draft_candidates.py` (seed 2026) from the 50 experiment-corpus contracts only, so no new indexing was needed. Answerable: CUAD lawyer-annotated spans of 6-60 words found on exactly one PDF page, in 19 clause categories, at most two per contract and two per category. Unanswerable: (contract, category) pairs CUAD marks as absent, one per contract.
- Candidates were taken in draw order, not picked. Rules applied without judgement: the first three same-category pairs became multi_doc questions; the remaining single-contract items rotate factual, keyword, paraphrase; dev/test split by seeded shuffle. Question and answer wording was written by Claude (the coding assistant) and is the only hand-written part; spans and pages come from CUAD and the PDFs.
- Each unanswerable candidate was checked by searching the contract text for the category's keywords. One was rejected: Cyberian Outpost "change of control" (CUAD marks it absent, but the assignment clause covers mergers, so the question would be answerable). One hard negative was kept on purpose: EcoScience has warranties but no warranty duration.
- Totals: 14 factual, 11 keyword, 10 paraphrase, 5 multi_doc, 12 unanswerable; dev 31, test 21.
- **Known bias:** the questions name their contract, as a user would. This favours title and preamble chunks (failure mode seen on q002 and q021). **Review:** the wording of q021-q052 should be read by the project owner before the test-split run.
