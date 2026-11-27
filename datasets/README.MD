# Real-World Evaluation Dataset Guide

This harness evaluates Projects 1 and 2 exclusively against **real-world enterprise PDFs** stored locally in `datasets/pdfs/` (gitignored to protect privacy and avoid repository bloat).

## Recommended Zero-Cost Real-World PDFs to Drop Into `datasets/pdfs/`

Pick 1 real PDF from each enterprise category (never fabricate clean dummy files):

1. **Government Regulation (Legal / Compliance):**
   - NIST AI Risk Management Framework (`NIST.AI.100-1.pdf` from `nvlpubs.nist.gov`) or EU GDPR official PDF (`eur-lex.europa.eu`).
2. **Insurance Policy:**
   - Any public specimen commercial/auto/health policy PDF from a state insurance department or insurer website.
3. **Financial Statement / Filing:**
   - A real bank statement (such as your `sbi.pdf` or Standard Chartered statement) or a public company 10-K/annual report PDF.
4. **Technical Documentation:**
   - Any real cloud/API whitepaper or PostgreSQL/FastAPI release documentation exported as PDF.

## How to Curate Unbiased Ground-Truth Cases

1. Place your real PDFs in `datasets/pdfs/`.
2. Open each PDF directly in a PDF viewer (NOT through our parser's output!) and write 2–3 real questions a customer would ask, recording:
   - `expected_document`: exact filename uploaded to Project 1
   - `expected_pages`: physical 1-indexed page numbers verified by eye
   - `ground_truth_answer`: exact factual answer from the PDF
   - `expected_answer_keywords`: objective numbers/terms that must appear
3. Always include **unanswerable** and **sensitive_action** cases so refusal and HITL safety gates are measured alongside accuracy.
