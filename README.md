# Multimodal RAG for Tables and Images

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://multimodal-rag-drav7k7p3msdryterlwtcy.streamlit.app)

**Live Demo:** https://multimodal-rag-drav7k7p3msdryterlwtcy.streamlit.app

A full-stack, portfolio-grade **Multimodal Retrieval-Augmented Generation (RAG)** system built with Python, FastAPI, PyMuPDF, pdfplumber, Unstructured, RapidOCR, Pandas, ChromaDB, and Streamlit. It ingests complex PDF documents containing narrative text, numerical tables, charts, diagrams, and scanned pages, and answers questions with verified numerical computations and page-level source citations.

---

## Why Multimodal RAG?

Traditional text-only RAG systems flatten PDFs into plain text strings, which causes three major failures:
1. **Broken tables**: Column alignment disappears, headers decouple from numbers, and mid-row chunk splits corrupt values.
2. **Invisible charts & diagrams**: Bar charts, line graphs, and pie charts embedded as images or vector graphics are ignored.
3. **Unreadable scanned pages**: Image-only PDF pages yield empty text without OCR.

**Multimodal RAG for Tables and Images** solves all three by combining structure-preserving table extraction, deterministic Pandas numerical calculation, Vision-LLM + OCR chart understanding, scanned-page OCR, and hybrid semantic retrieval in ChromaDB.

---

## System Architecture

```
PDF Upload (Streamlit / FastAPI)
  │
  ▼
PDF Validator & Safe Storage (utils/helpers.py, backend/pdf_processor.py)
  │
  ├──► Table Extractor (pdfplumber + PyMuPDF) ──► Headers, Rows, Markdown, CSV, Summary (row-safe)
  ├──► Text Extractor + Scanned-Page OCR (PyMuPDF + RapidOCR / Tesseract) ──► Page-aligned Chunks
  └──► Image & Vector-Chart Extractor ──► Vision Analyzer (OpenAI / Gemini / Ollama / Local OCR+CV)
  │
  ▼
Embedding Pipeline (Local ONNX all-MiniLM-L6-v2 / OpenAI / Gemini)
  │
  ▼
ChromaDB Persistent Vector Store (Multimodal Collection + Text-Only Baseline Collection)
  │
  ▼
User Question ──► Hybrid Retriever ──► Pandas Table Calculator ──► Grounded Answer Generator
  │
  ▼
Source Verification Panel (Doc Name, Page #, Table Markdown/CSV, Original Chart/Image)
```

---

## Key Features

- **PDF Validation & Safe Ingestion**: Validates `.pdf` extension, magic bytes (`%PDF-`), readability, and file size limits (`MAX_FILE_SIZE_MB`), sanitizes filenames, and tracks processing progress.
- **Automatic Scanned-PDF OCR**: Detects image-only/low-text pages and runs **RapidOCR** (ONNX Runtime, zero external OS binaries required) or **Tesseract** when available.
- **Intelligent Table Extraction & Pandas Calculation Engine**:
  - Extracts tables using `pdfplumber` and `PyMuPDF` with bounding-box deduplication.
  - Preserves column headers and exact numerical values; exports **Markdown** and **CSV**.
  - Never splits a table mid-row during chunking (`split_table_markdown_by_rows`).
  - Uses **Pandas** (`backend/table_calculator.py`) for deterministic lookups, `max`, `min`, `sum`, `mean`, comparisons, and percentage changes instead of relying on LLM mental math.
- **Chart & Image Understanding**:
  - Extracts both embedded raster images and dense **vector-drawn charts** (`page.get_drawings()`).
  - Supports **OpenAI Vision (`gpt-4o-mini` / `gpt-4o`)**, **Google Gemini Vision (`gemini-2.5-flash`)**, and **Ollama (`llava`)**, with a transparent **Local OCR + OpenCV fallback** (`local-ocr-cv-fallback`) when no API key is configured.
- **Modular Providers**: Swap LLM, Vision, and Embedding providers via `.env` or session sidebar without changing application code.
- **Source Verification Below Every Answer**: Displays source document name, PDF page number, content type, similarity score, interactive Markdown/CSV tables, and extracted chart/image thumbnails.
- **22-Question Evaluation Dashboard**: Benchmarks **Traditional Text-Only RAG** vs. **Multimodal RAG** across Direct Text, Scanned OCR, Table Numerical, Chart Understanding, Comparisons, Percentage Calculations, and Multi-Source questions.

---

## Project Structure

```
multimodal-rag/
├── app.py                          # Streamlit SaaS dashboard entry point
├── requirements.txt                # Python dependencies
├── .env.example                    # Environment variable template
├── README.md
│
├── backend/
│   ├── api.py                      # FastAPI REST API (/health, /documents/upload, /query, /evaluate)
│   ├── models.py                   # Pydantic domain & API schemas
│   ├── pdf_processor.py            # Ingestion orchestrator & metadata persistence
│   ├── text_extractor.py           # Page-aligned text extraction + scanned-page OCR
│   ├── ocr_engine.py               # RapidOCR (ONNX) + Tesseract wrapper
│   ├── table_extractor.py          # Structure-preserving table parser (Markdown/CSV/row-safe chunks)
│   ├── table_calculator.py         # Pandas deterministic numerical calculation engine
│   ├── image_extractor.py          # Raster image & vector chart extractor
│   ├── vision_analyzer.py          # Modular VLM analyzer (OpenAI, Gemini, Ollama, Local OCR+CV)
│   ├── embeddings.py               # Embedding providers (Local ONNX MiniLM, OpenAI, Gemini)
│   ├── vector_store.py             # ChromaDB persistent multimodal & text-only collections
│   ├── retriever.py                # Hybrid semantic + lexical/modality-aware retriever
│   ├── answer_generator.py         # Grounded LLM answer generator + token/cost tracking
│   ├── source_verifier.py          # Page-level citation builder & numeric grounding checks
│   ├── rag_pipeline.py             # End-to-end RAG pipeline service
│   └── evaluator.py                # 22-question comparative evaluation suite
│
├── frontend/
│   ├── dashboard.py                # KPI metrics, modality charts, and provider status
│   ├── upload.py                   # Drag-and-drop upload, progress bar, extracted preview
│   ├── chat.py                     # Conversational Q&A, suggested prompts, source verifier
│   ├── document_explorer.py        # Page-by-page, table, and chart/image inspector
│   └── evaluation.py               # Text-Only vs. Multimodal interactive benchmark UI
│
├── utils/
│   ├── config.py                   # Pydantic settings & environment loading
│   ├── logger.py                   # Rotating file & stdout structured logger
│   ├── helpers.py                  # PDF validation, filename sanitization, chunking, number parsing
│   └── sample_data.py              # Generator for realistic sample financial & retail PDFs
│
├── tests/                          # Pytest unit & integration test suite
│   ├── conftest.py
│   ├── test_pdf_processing.py
│   ├── test_table_extraction.py
│   ├── test_retrieval.py
│   └── test_rag_pipeline.py
│
├── data/                           # Uploads, extracted images, processed JSON, sample PDFs
└── vector_db/                      # ChromaDB persistence & cached ONNX embedding weights
```

---

## Setup & Installation

### 1. Create Virtual Environment & Install Dependencies

```bash
cd multimodal-rag
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure Environment Variables

Copy `.env.example` to `.env`:

```bash
cp .env.example .env
```

Edit `.env` to add your preferred AI provider key (optional — see **Local-Only Mode** below):

- **OpenAI**: Set `OPENAI_API_KEY=...` (uses `gpt-4o-mini` for chat & vision, `text-embedding-3-small` for embeddings).
- **Google Gemini**: Set `GEMINI_API_KEY=...` (uses `gemini-2.5-flash` for chat & vision, `text-embedding-004` for embeddings).
- **Local Ollama**: Run Ollama locally (`ollama serve`, `ollama pull llama3.1`, `ollama pull llava`) and set `LLM_PROVIDER=ollama`, `VISION_PROVIDER=ollama`.
- **Local-Only Mode (No API Key Required)**: Leave `OPENAI_API_KEY` and `GEMINI_API_KEY` empty. The system automatically runs:
  - **Embeddings**: Real local neural embeddings (`all-MiniLM-L6-v2` via ONNX Runtime) stored in ChromaDB.
  - **OCR & Charts**: Real local **RapidOCR** + OpenCV structural analysis (`local-ocr-cv-fallback`).
  - **Answers & Calculations**: Real **Pandas** deterministic table calculations + extractive grounded answers with page citations.
  - *Note*: Configuring a Vision-LLM (`OPENAI_API_KEY`, `GEMINI_API_KEY`, or Ollama `llava`) is recommended for rich semantic interpretation of charts that lack embedded text labels (such as unlabeled trend shapes or photographs).

---

## Running the Application

### Launch the Streamlit Dashboard (Recommended)

```bash
source .venv/bin/activate
streamlit run app.py
```

Open `http://localhost:8501` in your browser. Click **Generate & Load Sample PDFs** on the **Document Upload** page (or upload your own PDFs) to immediately test tables, charts, scanned OCR, AI Chat, Document Explorer, and the 22-question Evaluation Dashboard.

### Launch the FastAPI REST Backend (Optional / API Mode)

```bash
source .venv/bin/activate
uvicorn backend.api:app --reload --port 8000
```

Interactive OpenAPI docs will be available at `http://127.0.0.1:8000/docs`.

Main endpoints:
- `GET /health` — Provider & ChromaDB status
- `GET /stats` — Document, table, chart, and vector record counts
- `POST /documents/upload` — Upload and process a PDF
- `GET /documents` / `GET /documents/{doc_id}` / `DELETE /documents/{doc_id}`
- `POST /query` — Run multimodal (or `text_only_mode: true`) RAG query
- `POST /evaluate` — Run the 22-question comparative evaluation suite

---

## Running Tests

```bash
source .venv/bin/activate
pytest -v tests
```

The test suite verifies PDF validation & path-traversal sanitization, scanned-page OCR, structure-preserving table extraction, row-safe Markdown splitting, Pandas financial computations, ChromaDB indexing & retrieval, FastAPI endpoints, and the 22-question evaluator.
