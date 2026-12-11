# RAG Assignment: Image-to-Text OCR Pipeline

A beginner-friendly, step-by-step **Retrieval-Augmented Generation (RAG)** assistant built over a PDF whose pages are converted to images and extracted via **OCR**.

---

## Pipeline Steps Implemented

### Indexing (Build Once)
1. **Load & Extract (OCR)** — Converts each PDF page to a 300-DPI PNG image (`PyMuPDF`) and extracts text using **Tesseract OCR** (`pytesseract`), keeping the `page` number.
2. **Clean Text** — Applies all 5 cleaning steps and counts every operation:
   - Whitespace Removal
   - Header and Footer Removal
   - Page Number Removal
   - Duplicate Text Removal
   - Text Normalization (Unicode NFKC, smart quotes/dashes, OCR bullets)
3. **Chunk (Semantic)** — Splits sentences using `all-MiniLM-L6-v2` similarity (`similarity_threshold=0.3`, `min_chars=120`, `max_chars=700`, never across pages).
4. **Embed** — Encodes chunks with **Sentence Transformers** (`sentence-transformers/all-MiniLM-L6-v2`, 384 dims).
5. **Vector Store** — Stores chunks, metadata (`page`, `chunk_id`), and vectors in **ChromaDB** (`cosine` distance).

### Query Time (Every Question)
6. **Retrieve (Hybrid Search)** — Combines **BM25 keyword search** (`rank_bm25`) + **Dense vector search** (ChromaDB) using **Reciprocal Rank Fusion (RRF)** and returns Top `K = 3` chunks.
7. **Generate Answers (LLM)** — Answers **only** from retrieved context, **cites the page number** (`[page X]`), and **refuses** if out of scope (`threshold = 0.3`). Uses `GEMINI_API_KEY` or `OPENAI_API_KEY` if set in `.env`, otherwise runs **offline** using local `Qwen/Qwen2.5-1.5B-Instruct`.

### Evaluation
8. **Compare Pipelines (`golden_test_set.csv` -> `results.csv`)** — Evaluates **Naive RAG** vs **Required (Hybrid)** on all 5 required metrics (`K = 3`).

---

## Evaluation Summary (`K = 3`)

| Pipeline | Hit@3 | MRR | Correctness | Faithfulness | Refusal rate |
|---|---:|---:|---:|---:|---|
| `Naive RAG` | 1.00 | 1.00 | 0.88 | 0.90 | 1.00 (3 of 3) |
| `Required (Hybrid)` | 1.00 | 1.00 | 0.79 | 0.82 | 1.00 (3 of 3) |

- Wrongly refused in-scope questions: `Naive 0 | Required 0`
- Average time per question: `Naive 3.42 s | Required 3.70 s`

---

## Project Files

- [`rag_pipeline.py`](rag_pipeline.py) — Easy-to-read implementation of Steps 0–8
- [`data/sample_pdf_with_images_and_text.pdf`](data/sample_pdf_with_images_and_text.pdf) — Input PDF document
- [`golden_test_set.csv`](golden_test_set.csv) — Golden evaluation questions (`Q1–Q5` + `X1–X3`)
- [`results.csv`](results.csv) — Per-question evaluation results
- [`terminal_output.txt`](terminal_output.txt) — Exact Terminal Output Guide blocks for Steps 0–8
- [`requirements.txt`](requirements.txt) — Python dependencies

---

## How to Run from a Fresh Start

1. Install Tesseract OCR (macOS):
   ```bash
   brew install tesseract
   ```
2. Install Python packages:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the complete pipeline (asks 3 demo questions + prompts for 1 instructor question):
   ```bash
   python3 rag_pipeline.py
   ```
   Or pass the instructor question directly via CLI:
   ```bash
   python3 rag_pipeline.py --instructor-question "How can a student use one computer?"
   ```
