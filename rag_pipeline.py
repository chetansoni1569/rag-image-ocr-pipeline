"""
RAG Assignment: Image-to-Text Pipeline (Easy & Step-by-Step)
==============================================================
Follows all steps (0 to 8) in the exact Terminal Output Guide format:

  Step 0: Run Info
  Step 1: Load PDF -> Convert pages to images (300 dpi) -> Extract text using OCR
  Step 2: Clean text (Whitespace, Header & Footer, Page Number, Duplicate Text, Normalization)
  Step 3: Semantic Chunking (all-MiniLM-L6-v2, never across pages)
  Step 4: Embed chunks using Sentence Transformers (SBERT: all-MiniLM-L6-v2)
  Step 5: Store vectors in ChromaDB (cosine distance)
  Step 6: Retrieve Top K=3 chunks using Hybrid Search (BM25 + Dense + Reciprocal Rank Fusion)
  Step 7: Generate Answers with LLM (context-only, [page X] citation, refusal if out of scope)
  Step 8: Evaluate Naive RAG vs Required Hybrid RAG on golden_test_set.csv -> results.csv
"""

import argparse
from collections import Counter
from datetime import datetime
import importlib.metadata
import os
import platform
import re
import sys
import time
import unicodedata

import chromadb
from dotenv import load_dotenv
import numpy as np
import pandas as pd
from PIL import Image
import pymupdf
import pytesseract
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Load optional API keys from .env (if present)
load_dotenv()

# Configuration
STUDENT_NAME = "Chetan Soni"
PDF_PATH = "data/sample_pdf_with_images_and_text.pdf"
PAGE_IMAGE_DIR = "data/page_images"
CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "sample_pdf_rag"
GOLDEN_CSV_PATH = "golden_test_set.csv"
RESULTS_CSV_PATH = "results.csv"
TERMINAL_OUTPUT_PATH = "terminal_output.txt"

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
LOCAL_LLM_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
TOP_K = 3
SIM_THRESHOLD = 0.30
REFUSAL_MESSAGE = "I couldn't find this in the document."


# ==============================================================================
# Helper: Print to BOTH Terminal and terminal_output.txt
# ==============================================================================
class TeeLogger:
    """Copies everything printed to the terminal into terminal_output.txt."""

    def __init__(self, log_file_path):
        self.terminal = sys.stdout
        self.log_file = open(log_file_path, "w", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log_file.write(message)

    def flush(self):
        self.terminal.flush()
        self.log_file.flush()

    def close(self):
        self.log_file.close()


def get_pkg_version(pkg_name):
    """Return installed package version cleanly."""
    try:
        return importlib.metadata.version(pkg_name)
    except Exception:
        return "unknown"


# ==============================================================================
# STEP 0: RUN INFO
# ==============================================================================
def step0_run_info(llm_label, run_start_str):
    print("========== STEP 0: RUN INFO ==========")
    libs = (
        f"pymupdf=={get_pkg_version('pymupdf')}, "
        f"pytesseract=={get_pkg_version('pytesseract')}, "
        f"sentence-transformers=={get_pkg_version('sentence-transformers')}, "
        f"chromadb=={get_pkg_version('chromadb')}, "
        f"rank-bm25=={get_pkg_version('rank-bm25')}"
    )
    ocr_ver = str(pytesseract.get_tesseract_version()).split()[0]

    print(f"Student / team : {STUDENT_NAME}")
    print(f"Document       : {os.path.basename(PDF_PATH)}")
    print(f"Python version : {platform.python_version()}")
    print(f"Libraries      : {libs}")
    print(f"OCR engine     : Tesseract {ocr_ver}")
    print(f"LLM used       : {llm_label}")
    print(f"Run started    : {run_start_str}")


# ==============================================================================
# STEP 1: LOAD & EXTRACT (IMAGE TO TEXT)
# ==============================================================================
def step1_load_and_ocr(pdf_path, image_dir):
    print("\n\n========== STEP 1: LOAD & EXTRACT (IMAGE TO TEXT) ==========")
    os.makedirs(image_dir, exist_ok=True)
    pdf_doc = pymupdf.open(pdf_path)

    print(f"File: {os.path.basename(pdf_path)}")
    print(f"Pages loaded: {len(pdf_doc)}")
    print("Page | Text layer chars | Images | OCR chars | Method")

    pages_data = []
    total_ocr_chars = 0

    for page_num, page in enumerate(pdf_doc, start=1):
        text_layer_chars = len(page.get_text().strip())
        image_count = len(page.get_images())

        # Render PDF page to 300-DPI PNG image and extract text using Tesseract OCR
        image_path = os.path.join(image_dir, f"page_{page_num}.png")
        page.get_pixmap(dpi=300).save(image_path)
        ocr_text = pytesseract.image_to_string(Image.open(image_path)).strip()

        ocr_chars = len(ocr_text)
        total_ocr_chars += ocr_chars

        print(
            f"{page_num:<4} | {text_layer_chars:<16} | {image_count:<6} | "
            f"{ocr_chars:<9} | OCR (Tesseract, 300 dpi)"
        )
        pages_data.append({"page": page_num, "raw_text": ocr_text})

    print(f"Total characters: {total_ocr_chars}")
    return pages_data


# ==============================================================================
# STEP 2: CLEAN (Whitespace, Header/Footer, Page Numbers, Duplicates, Normalization)
# ==============================================================================
def normalize_text(text):
    """Normalize unicode, smart quotes, dashes, hyphenated breaks, and OCR bullets."""
    changes = 0
    norm_text = unicodedata.normalize("NFKC", text)
    if norm_text != text:
        changes += 1

    replacements = {
        "\u2014": " - ",
        "\u2013": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
    }
    for old, new in replacements.items():
        if old in norm_text:
            changes += norm_text.count(old)
            norm_text = norm_text.replace(old, new)

    # Fix hyphenated line wraps and OCR bullets (+ or * -> -)
    norm_text, hyp_n = re.subn(r"-\s*\n\s*", "", norm_text)
    norm_text, bul_n = re.subn(r"(?m)^[+*•]\s+", "- ", norm_text)
    changes += hyp_n + bul_n
    return norm_text, changes


def remove_page_numbers(text):
    """Remove standalone page number lines like '1', 'Page 1', '- 2 -'."""
    removed = 0
    kept_lines = []
    for line in text.splitlines():
        if re.match(r"^(page\s*\d+(\s*of\s*\d+)?|\-?\s*\d+\s*\-?|\d+\s*/\s*\d+)$", line.strip(), re.IGNORECASE):
            removed += 1
        else:
            kept_lines.append(line)
    return "\n".join(kept_lines), removed


def remove_headers_and_footers(pages_list):
    """Remove repeated top/bottom lines across pages and document end markers."""
    first_lines = []
    last_lines = []
    for p in pages_list:
        lines = [ln.strip() for ln in p["text"].splitlines() if ln.strip()]
        if lines:
            first_lines.append(lines[0])
            last_lines.append(lines[-1])

    repeated_top = {ln for ln, c in Counter(first_lines).items() if c > 1}
    repeated_bot = {ln for ln, c in Counter(last_lines).items() if c > 1}
    known_markers = {"end of sample document."}

    removed = 0
    for p in pages_list:
        kept = []
        for line in p["text"].splitlines():
            s = line.strip()
            if s in repeated_top or s in repeated_bot or s.lower() in known_markers:
                removed += 1
            else:
                kept.append(line)
        p["text"] = "\n".join(kept)
    return pages_list, removed


def remove_duplicate_text(pages_list):
    """Remove exact duplicate lines across or within pages."""
    seen = set()
    removed = 0
    for p in pages_list:
        kept = []
        for line in p["text"].splitlines():
            key = line.strip().lower()
            if not key:
                kept.append("")
                continue
            if key in seen:
                removed += 1
                continue
            seen.add(key)
            kept.append(line)
        p["text"] = "\n".join(kept)
    return pages_list, removed


def clean_whitespace(text):
    """Collapse extra spaces/blank lines and join wrapped lines inside paragraphs."""
    changes = 0
    text, sp_n = re.subn(r"[ \t]{2,}", " ", text)
    text, nl_n = re.subn(r"\n{3,}", "\n\n", text)
    changes += sp_n + nl_n

    paragraphs = []
    current = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            if current:
                paragraphs.append(" ".join(current))
                current = []
        elif line.startswith("- "):
            if current:
                paragraphs.append(" ".join(current))
                current = []
            paragraphs.append(line)
        else:
            current.append(line)
    if current:
        paragraphs.append(" ".join(current))

    cleaned = "\n\n".join(paragraphs).strip()
    return cleaned, max(1, changes)


def step2_clean_text(pages_data):
    print("\n\n========== STEP 2: CLEAN ==========")
    chars_before = sum(len(p["raw_text"]) for p in pages_data)

    norm_count = 0
    page_num_count = 0
    whitespace_count = 0

    working_pages = []
    for item in pages_data:
        txt, n_cnt = normalize_text(item["raw_text"])
        norm_count += n_cnt
        txt, p_cnt = remove_page_numbers(txt)
        page_num_count += p_cnt
        working_pages.append({"page": item["page"], "text": txt})

    working_pages, hf_count = remove_headers_and_footers(working_pages)
    working_pages, dup_count = remove_duplicate_text(working_pages)

    cleaned_pages = []
    for item in working_pages:
        clean_txt, ws_cnt = clean_whitespace(item["text"])
        whitespace_count += ws_cnt
        cleaned_pages.append({"page": item["page"], "clean_text": clean_txt})

    chars_after = sum(len(p["clean_text"]) for p in cleaned_pages)

    print(f"Characters before cleaning: {chars_before}")
    print(f"Characters after cleaning : {chars_after}")
    print("Method                      | Count")
    print(f"Whitespace Removal          | {whitespace_count}")
    print(f"Header and Footer Removal   | {hf_count}")
    print(f"Page Number Removal         | {page_num_count}")
    print(f"Duplicate Text Removal      | {dup_count}")
    print(f"Text Normalization          | {norm_count}")
    print("--- Sample BEFORE (page 1, first 300 characters) ---")
    print(pages_data[0]["raw_text"][:300])
    print("--- Sample AFTER (page 1, first 300 characters) ---")
    print(cleaned_pages[0]["clean_text"][:300])

    return cleaned_pages


# ==============================================================================
# STEP 3: CHUNK (SEMANTIC)
# ==============================================================================
def split_into_sentences(text):
    """Split text into sentences while keeping headings/bullets separate."""
    sentences = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = re.split(r"(?<=[.!?])\s+", line)
        for part in parts:
            if part.strip():
                sentences.append(part.strip())
    return sentences


def step3_semantic_chunk(cleaned_pages, embed_model, similarity_threshold=0.3, min_chars=120, max_chars=700):
    print("\n\n========== STEP 3: CHUNK (SEMANTIC) ==========")
    all_chunks = []
    chunk_idx = 0

    for page_item in cleaned_pages:
        page_num = page_item["page"]
        sentences = split_into_sentences(page_item["clean_text"])
        if not sentences:
            continue

        sent_embeddings = embed_model.encode(sentences)
        groups = []
        current_group = [sentences[0]]

        for i in range(1, len(sentences)):
            sim = cosine_similarity(
                sent_embeddings[i - 1].reshape(1, -1),
                sent_embeddings[i].reshape(1, -1),
            )[0][0]

            current_text = " ".join(current_group)
            next_len = len(current_text) + 1 + len(sentences[i])

            # Split when similarity drops (and min_chars reached) or max_chars would be exceeded
            if (sim < similarity_threshold and len(current_text) >= min_chars) or next_len > max_chars:
                groups.append(current_text)
                current_group = [sentences[i]]
            else:
                current_group.append(sentences[i])

        if current_group:
            groups.append(" ".join(current_group))

        # Keep small trailing fragment attached to previous chunk on same page
        if len(groups) > 1 and len(groups[-1]) < min_chars:
            groups[-2] = groups[-2] + " " + groups[-1]
            groups.pop()

        for text_chunk in groups:
            all_chunks.append({
                "chunk_id": f"p{page_num}_c{chunk_idx:02d}",
                "page": page_num,
                "text": text_chunk,
            })
            chunk_idx += 1

    lengths = [len(ch["text"]) for ch in all_chunks]
    print("Method: Semantic Chunking (split where similarity between neighbouring sentences drops)")
    print(
        f"Parameters: model={EMBEDDING_MODEL_NAME}, similarity_threshold={similarity_threshold}, "
        f"min_chars={min_chars}, max_chars={max_chars}, never across pages"
    )
    print(f"Number of chunks: {len(all_chunks)}")
    print(f"Chunk length (characters): min {min(lengths)} | avg {round(sum(lengths)/len(lengths))} | max {max(lengths)}")

    for i, ch in enumerate(all_chunks[:2], start=1):
        print(f"--- Sample chunk {i} ---")
        print(f"id: {ch['chunk_id']} | metadata: page {ch['page']}")
        print(ch["text"])

    return all_chunks


# ==============================================================================
# STEP 4: EMBED
# ==============================================================================
def step4_embed_chunks(chunks, embed_model):
    print("\n\n========== STEP 4: EMBED ==========")
    start_t = time.time()
    texts = [ch["text"] for ch in chunks]
    embeddings = embed_model.encode(texts, show_progress_bar=False)
    elapsed = time.time() - start_t

    print(f"Model: sentence-transformers/{EMBEDDING_MODEL_NAME} (SBERT)")
    print(f"Embedding dimension: {embeddings.shape[1]}")
    print(f"Vectors created: {embeddings.shape[0]}")
    print(f"Time taken: {elapsed:.2f} s")
    return embeddings


# ==============================================================================
# STEP 5: VECTOR STORE
# ==============================================================================
def step5_store_in_chromadb(chunks, embeddings, chroma_dir=CHROMA_DIR):
    print("\n\n========== STEP 5: VECTOR STORE ==========")
    client = chromadb.PersistentClient(path=chroma_dir)

    try:
        client.delete_collection(name=COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    collection.add(
        ids=[ch["chunk_id"] for ch in chunks],
        documents=[ch["text"] for ch in chunks],
        embeddings=[emb.tolist() for emb in embeddings],
        metadatas=[{"page": ch["page"], "chunk_id": ch["chunk_id"]} for ch in chunks],
    )

    print("Store: ChromaDB")
    print(f"Collection / index name: {COLLECTION_NAME}")
    print(f"Vectors stored: {collection.count()}")
    print("Distance metric: cosine")
    return collection


# ==============================================================================
# STEP 6: RETRIEVE (HYBRID SEARCH)
# ==============================================================================
def tokenize_for_bm25(text):
    """Simple lowercase word tokenizer for BM25 keyword search."""
    return re.findall(r"\w+", text.lower())


def naive_dense_search(query, collection, embed_model, top_k=TOP_K):
    """Pipeline A Baseline: Plain Top-K dense vector search from ChromaDB."""
    query_vec = embed_model.encode([query])[0].tolist()
    results = collection.query(query_embeddings=[query_vec], n_results=top_k)

    retrieved = []
    for idx in range(len(results["ids"][0])):
        retrieved.append({
            "chunk_id": results["ids"][0][idx],
            "page": results["metadatas"][0][idx]["page"],
            "text": results["documents"][0][idx],
            "dense_score": float(1.0 - results["distances"][0][idx]),
        })
    return retrieved


def hybrid_search_rrf(query, chunks, bm25_index, collection, embed_model, top_k=TOP_K, rrf_k=60):
    """Pipeline B (Required): BM25 keyword + Dense vector search merged with RRF."""
    total_docs = len(chunks)

    # 1. Dense search rankings
    query_vec = embed_model.encode([query])[0].tolist()
    dense_results = collection.query(query_embeddings=[query_vec], n_results=total_docs)
    dense_ranks = {}
    dense_scores = {}
    for rank, chunk_id in enumerate(dense_results["ids"][0], start=1):
        dense_ranks[chunk_id] = rank
        dense_scores[chunk_id] = float(1.0 - dense_results["distances"][0][rank - 1])

    # 2. BM25 keyword search rankings (ignore chunks with 0 keyword overlap)
    query_tokens = tokenize_for_bm25(query)
    bm25_scores = bm25_index.get_scores(query_tokens)
    bm25_order = np.argsort(bm25_scores)[::-1]
    bm25_ranks = {}
    bm25_rank_pos = 1
    for idx in bm25_order:
        cid = chunks[idx]["chunk_id"]
        if bm25_scores[idx] > 0:
            bm25_ranks[cid] = bm25_rank_pos
            bm25_rank_pos += 1
        else:
            bm25_ranks[cid] = None

    # 3. Merge with Reciprocal Rank Fusion (RRF)
    fused = []
    for ch in chunks:
        cid = ch["chunk_id"]
        d_rank = dense_ranks[cid]
        b_rank = bm25_ranks[cid]
        rrf_score = (1.0 / (rrf_k + d_rank)) + ((1.0 / (rrf_k + b_rank)) if b_rank else 0.0)
        fused.append({
            "chunk_id": cid,
            "page": ch["page"],
            "text": ch["text"],
            "score": rrf_score,
            "dense_score": dense_scores[cid],
            "dense_rank": d_rank,
            "bm25_rank": b_rank if b_rank is not None else "-",
        })

    fused.sort(key=lambda x: x["score"], reverse=True)
    return fused[:top_k]


def step6_demo_retrieval(chunks, collection, embed_model):
    print("\n\n========== STEP 6: RETRIEVE (HYBRID SEARCH) ==========")
    tokenized_corpus = [tokenize_for_bm25(ch["text"]) for ch in chunks]
    bm25_index = BM25Okapi(tokenized_corpus)

    sample_query = "How do trees help reduce urban heat and support biodiversity?"
    top_chunks = hybrid_search_rrf(sample_query, chunks, bm25_index, collection, embed_model, top_k=TOP_K)

    print(f"Question: {sample_query}")
    print("Rank | Chunk id | Page | Dense rank | BM25 rank | RRF score")
    for rank, item in enumerate(top_chunks, start=1):
        print(
            f"{rank:<4} | {item['chunk_id']:<8} | {item['page']:<4} | "
            f"{item['dense_rank']:<10} | {str(item['bm25_rank']):<9} | {item['score']:.4f}"
        )

    return bm25_index


# ==============================================================================
# STEP 7: GENERATE ANSWERS (LLM)
# ==============================================================================
def load_llm_backend():
    """Use Gemini/OpenAI API if set in .env; otherwise use local Qwen2.5-1.5B-Instruct."""
    gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    openai_key = os.getenv("OPENAI_API_KEY")

    if gemini_key:
        from google import genai
        return "Google Gemini API (gemini-2.0-flash)", ("gemini", genai.Client(api_key=gemini_key))

    if openai_key:
        from openai import OpenAI
        return "OpenAI API (gpt-4o-mini)", ("openai", OpenAI(api_key=openai_key))

    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch

    tokenizer = AutoTokenizer.from_pretrained(LOCAL_LLM_NAME)
    model = AutoModelForCausalLM.from_pretrained(LOCAL_LLM_NAME, dtype=torch.float32)
    return f"Local HuggingFace ({LOCAL_LLM_NAME})", ("local", (tokenizer, model))


def is_refusal(answer):
    """Detect whether the model refused to answer."""
    lower = answer.lower()
    refusal_phrases = [
        "couldn't find this in the document",
        "not in the document",
        "cannot answer",
        "can't answer",
        "not mentioned",
        "not provided",
        "not specified",
        "no information",
        "not enough information",
        "does not mention",
        "doesn't mention",
        "does not provide",
        "does not contain",
        "does not include",
        "cannot be answered",
        "is unknown",
        "unspecified",
        "no specific",
    ]
    return any(phrase in lower for phrase in refusal_phrases)


def generate_answer_with_llm(question, retrieved_chunks, llm_backend, threshold=SIM_THRESHOLD):
    """Answer ONLY from retrieved_chunks, cite [page X], or refuse if out of scope."""
    top_dense_score = max((ch["dense_score"] for ch in retrieved_chunks), default=0.0)
    if top_dense_score < threshold:
        return REFUSAL_MESSAGE, top_dense_score, True

    context_text = "\n\n".join(f"[Source: page {ch['page']}]\n{ch['text']}" for ch in retrieved_chunks)
    system_prompt = (
        "You are a strict document QA assistant. Follow these rules:\n"
        "1. Answer in 1-2 short sentences using ONLY facts explicitly written in the Context.\n"
        "2. Do NOT use outside knowledge and do NOT guess.\n"
        "3. Note that page 1 is the first page, page 2 is the second page, etc. Cite the matching source page at the end like [page 2].\n"
        f"4. If the Context does not contain the answer, reply ONLY with:\n{REFUSAL_MESSAGE}"
    )
    user_prompt = f"Context:\n{context_text}\n\nQuestion: {question}\nAnswer:"

    backend_type, client = llm_backend
    if backend_type == "gemini":
        resp = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=f"{system_prompt}\n\n{user_prompt}",
        )
        answer = resp.text.strip()
    elif backend_type == "openai":
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0,
        )
        answer = resp.choices[0].message.content.strip()
    else:
        tokenizer, model = client
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        prompt_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer([prompt_text], return_tensors="pt")
        output_ids = model.generate(**inputs, max_new_tokens=120, do_sample=False)
        answer = tokenizer.decode(
            output_ids[0][inputs.input_ids.shape[1]:], skip_special_tokens=True
        ).strip()

    if is_refusal(answer):
        return REFUSAL_MESSAGE, top_dense_score, True

    # Ensure page citation format [page X]
    if not re.search(r"\[?page\s*\d+\]?", answer, re.IGNORECASE):
        answer = f"{answer}  [page {retrieved_chunks[0]['page']}]"
    else:
        answer = re.sub(r"\[?Page\s*(\d+)\]?", r"[page \1]", answer)

    return answer, top_dense_score, False


def step7_answers_demo(chunks, bm25_index, collection, embed_model, llm_backend, instructor_question=None, interactive=True):
    print("\n\n========== STEP 7: ANSWERS ==========")

    demo_questions = [
        ("Q1", "What can we test using this sample PDF document?"),
        ("Q2", "How do green spaces and trees help cities?"),
        ("Q3 (out of scope)", "What is the placement record of the college?"),
    ]

    if instructor_question:
        demo_questions.append(("Q4 (instructor)", instructor_question))
    elif interactive and sys.stdin.isatty():
        q4 = input("Enter 1 Instructor Question (or press Enter for default): ").strip()
        if not q4:
            q4 = "How can a student use one computer according to the short example?"
        demo_questions.append(("Q4 (instructor)", q4))
    else:
        demo_questions.append(("Q4 (instructor)", "How can a student use one computer according to the short example?"))

    for label, q in demo_questions:
        top_chunks = hybrid_search_rrf(q, chunks, bm25_index, collection, embed_model, top_k=TOP_K)
        ans, top_score, refused = generate_answer_with_llm(q, top_chunks, llm_backend)
        ans_tag = label.split()[0].replace("Q", "A")
        sources = ", ".join(ch["chunk_id"] for ch in top_chunks)

        print(f"{label}: {q}")
        print(f"{ans_tag}: {ans}")
        print(f"Sources: {sources}")
        print(f"Refused: {'YES' if refused else 'NO'} (top score {top_score:.2f}, threshold {SIM_THRESHOLD})")
        print("----------")


# ==============================================================================
# STEP 8: EVALUATION (K = 3)
# ==============================================================================
def compute_answer_correctness(predicted_answer, reference_answer, should_refuse, refused, embed_model):
    """Semantic similarity between predicted answer and reference answer (0 to 1)."""
    if should_refuse:
        return 1.0 if refused else 0.0
    if refused:
        return 0.0

    clean_pred = re.sub(r"\[?page\s*\d+(?:,\s*page\s*\d+)*\]?", "", predicted_answer, flags=re.IGNORECASE).strip()
    if not clean_pred:
        return 0.0
    vecs = embed_model.encode([clean_pred, reference_answer])
    sim = cosine_similarity(vecs[0].reshape(1, -1), vecs[1].reshape(1, -1))[0][0]
    return float(max(0.0, sim))


def compute_faithfulness(predicted_answer, retrieved_chunks, refused, embed_model):
    """Check if the generated answer is grounded in retrieved chunks and cited page exists."""
    if refused:
        return 1.0

    retrieved_pages = {ch["page"] for ch in retrieved_chunks}
    cited_pages = [int(p) for p in re.findall(r"page\s*(\d+)", predicted_answer, flags=re.IGNORECASE)]
    citation_ok = 1.0 if (cited_pages and all(p in retrieved_pages for p in cited_pages)) else 0.5

    clean_pred = re.sub(r"\[?page\s*\d+(?:,\s*page\s*\d+)*\]?", "", predicted_answer, flags=re.IGNORECASE).strip()
    if not clean_pred:
        return 0.0

    context_units = []
    for ch in retrieved_chunks:
        context_units.append(ch["text"])
        context_units.extend(split_into_sentences(ch["text"]))

    ans_vec = embed_model.encode([clean_pred])
    ctx_vecs = embed_model.encode(context_units)
    max_sim = float(np.max(cosine_similarity(ans_vec, ctx_vecs)))
    return float(max(0.0, min(1.0, max_sim * citation_ok)))


def run_single_pipeline_eval(display_name, retriever_fn, golden_df, embed_model, llm_backend):
    print(f"Pipeline: {display_name}")
    print("ID  | Hit@3 | RR   | Correctness | Faithfulness | Refused")

    rows = []
    times = []
    for _, row in golden_df.iterrows():
        qid = str(row["id"])
        question = row["question"]
        ref_answer = str(row["reference_answer"])
        should_refuse = str(row["should_refuse"]).strip().lower() == "true"
        expected_page = None if pd.isna(row["expected_page"]) or str(row["expected_page"]).strip() == "" else int(row["expected_page"])

        t0 = time.time()
        top_chunks = retriever_fn(question)
        answer, top_score, refused = generate_answer_with_llm(question, top_chunks, llm_backend)
        times.append(time.time() - t0)

        retrieved_pages = [ch["page"] for ch in top_chunks]
        if not should_refuse and expected_page is not None:
            hit = 1 if expected_page in retrieved_pages else 0
            rr = 0.0
            for rank, page_num in enumerate(retrieved_pages, start=1):
                if page_num == expected_page:
                    rr = 1.0 / rank
                    break
        else:
            hit = np.nan
            rr = np.nan

        correctness = compute_answer_correctness(answer, ref_answer, should_refuse, refused, embed_model)
        faithfulness = compute_faithfulness(answer, top_chunks, refused, embed_model)
        refusal_ok = (1.0 if refused else 0.0) if should_refuse else np.nan
        wrong_refusal = 1 if (not should_refuse and refused) else 0

        if should_refuse:
            print(f"{qid:<3} | -     | -    | -           | -            | {'yes' if refused else 'no'}")
        else:
            print(
                f"{qid:<3} | {hit:<5} | {rr:<4.2f} | {correctness:<11.2f} | "
                f"{faithfulness:<12.2f} | {'yes' if refused else 'no'}"
            )

        rows.append({
            "pipeline": display_name,
            "id": qid,
            "question": question,
            "should_refuse": should_refuse,
            "expected_page": expected_page if expected_page is not None else "",
            "retrieved_pages": str(retrieved_pages),
            "top_score": round(top_score, 4),
            "predicted_answer": answer,
            "refused": refused,
            "hit_at_3": hit,
            "mrr": rr,
            "answer_correctness": round(correctness, 4),
            "faithfulness": round(faithfulness, 4),
            "refusal_success": refusal_ok,
            "wrong_refusal": wrong_refusal,
        })

    print("\n")
    df_res = pd.DataFrame(rows)
    in_scope = df_res[df_res["should_refuse"] == False]
    out_scope = df_res[df_res["should_refuse"] == True]

    summary = {
        "name": display_name,
        "hit": float(in_scope["hit_at_3"].mean()),
        "mrr": float(in_scope["mrr"].mean()),
        "correctness": float(in_scope["answer_correctness"].mean()),
        "faithfulness": float(in_scope["faithfulness"].mean()),
        "refusal_rate": float(out_scope["refusal_success"].mean()),
        "refusal_ok_count": int(out_scope["refusal_success"].sum()),
        "refusal_total": len(out_scope),
        "wrong_refusals": int(df_res["wrong_refusal"].sum()),
        "avg_time": float(sum(times) / len(times)),
    }
    return df_res, summary


def step8_evaluate_pipelines(chunks, bm25_index, collection, embed_model, llm_backend):
    print("\n\n========== STEP 8: EVALUATION (K = 3) ==========")
    golden_df = pd.read_csv(GOLDEN_CSV_PATH)

    df_a, sum_a = run_single_pipeline_eval(
        "Naive RAG",
        lambda q: naive_dense_search(q, collection, embed_model, top_k=TOP_K),
        golden_df,
        embed_model,
        llm_backend,
    )
    df_b, sum_b = run_single_pipeline_eval(
        "Required (Hybrid)",
        lambda q: hybrid_search_rrf(q, chunks, bm25_index, collection, embed_model, top_k=TOP_K),
        golden_df,
        embed_model,
        llm_backend,
    )

    pd.concat([df_a, df_b], ignore_index=True).to_csv(RESULTS_CSV_PATH, index=False)

    print("---------- SUMMARY ----------")
    print("Pipeline           | Hit@3 | MRR  | Correctness | Faithfulness | Refusal rate")
    for s in (sum_a, sum_b):
        ref_str = f"{s['refusal_rate']:.2f} ({s['refusal_ok_count']} of {s['refusal_total']})"
        print(
            f"{s['name']:<18} | {s['hit']:<5.2f} | {s['mrr']:<4.2f} | "
            f"{s['correctness']:<11.2f} | {s['faithfulness']:<12.2f} | {ref_str}"
        )
    print(f"Wrongly refused in-scope questions: Naive {sum_a['wrong_refusals']} | Required {sum_b['wrong_refusals']}")
    print(f"Average time per question: Naive {sum_a['avg_time']:.2f} s | Required {sum_b['avg_time']:.2f} s")
    print(f"Saved per-question results to {RESULTS_CSV_PATH}")


# ==============================================================================
# MAIN
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="Step-by-step Image-to-Text OCR RAG Pipeline")
    parser.add_argument("--instructor-question", type=str, default=None, help="Optional 4th demo question")
    parser.add_argument("--no-interactive", action="store_true", help="Skip interactive prompt")
    args = parser.parse_args()

    run_start_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    t_start = time.time()

    # Load models before TeeLogger so HuggingFace weight bars don't clutter terminal_output.txt
    embed_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    llm_label, llm_backend = load_llm_backend()

    logger = TeeLogger(TERMINAL_OUTPUT_PATH)
    sys.stdout = logger
    try:
        step0_run_info(llm_label, run_start_str)
        raw_pages = step1_load_and_ocr(PDF_PATH, PAGE_IMAGE_DIR)
        cleaned_pages = step2_clean_text(raw_pages)
        chunks = step3_semantic_chunk(cleaned_pages, embed_model)
        embeddings = step4_embed_chunks(chunks, embed_model)
        collection = step5_store_in_chromadb(chunks, embeddings)
        bm25_index = step6_demo_retrieval(chunks, collection, embed_model)
        step7_answers_demo(
            chunks,
            bm25_index,
            collection,
            embed_model,
            llm_backend,
            instructor_question=args.instructor_question,
            interactive=not args.no_interactive,
        )
        step8_evaluate_pipelines(chunks, bm25_index, collection, embed_model, llm_backend)

        total_elapsed = time.time() - t_start
        print(f"\n\n========== RUN COMPLETE: {total_elapsed:.1f} s ==========")
    finally:
        sys.stdout = logger.terminal
        logger.close()


if __name__ == "__main__":
    main()
