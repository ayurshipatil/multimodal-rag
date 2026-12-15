"""FastAPI backend service for Multimodal RAG for Tables and Images."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.evaluator import RAGEvaluator
from backend.models import DocumentMetadata, ProcessedDocument, RAGResponse
from backend.pdf_processor import PDFValidationError
from backend.rag_pipeline import MultimodalRAGPipeline
from utils.config import get_settings
from utils.logger import get_logger

logger = get_logger(__name__)

app = FastAPI(
    title="Multimodal RAG for Tables and Images API",
    description="REST API for multimodal PDF processing, ChromaDB retrieval, Pandas table computation, and grounded QA.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@lru_cache(maxsize=1)
def get_pipeline() -> MultimodalRAGPipeline:
    settings = get_settings()
    return MultimodalRAGPipeline(settings)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, description="User question to answer from uploaded PDFs.")
    top_k: int = Field(default=6, ge=1, le=20)
    doc_ids: list[str] | None = None
    content_types: list[str] | None = None
    chat_history: list[dict[str, str]] | None = None
    text_only_mode: bool = False


class EvalRequest(BaseModel):
    ensure_samples: bool = True


@app.get("/health")
def health() -> dict[str, Any]:
    pipeline = get_pipeline()
    return {
        "status": "ok",
        "providers": pipeline.settings.get_sanitized_provider_status(),
        "vector_store": pipeline.vector_store.get_stats(),
    }


@app.get("/stats")
def dashboard_stats() -> dict[str, Any]:
    return get_pipeline().get_dashboard_stats()


@app.get("/documents", response_model=list[DocumentMetadata])
def list_documents() -> list[DocumentMetadata]:
    return get_pipeline().list_documents()


@app.post("/documents/upload", response_model=DocumentMetadata)
async def upload_document(file: UploadFile = File(...)) -> DocumentMetadata:
    pipeline = get_pipeline()
    content = await file.read()
    try:
        processed = pipeline.ingest_bytes(content, file.filename or "uploaded.pdf")
        return processed.metadata
    except PDFValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Document ingestion failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Failed to process PDF: {exc}") from exc


@app.get("/documents/{doc_id}", response_model=ProcessedDocument)
def get_document(doc_id: str) -> ProcessedDocument:
    doc = get_pipeline().get_document(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
    return doc


@app.delete("/documents/{doc_id}")
def delete_document(doc_id: str) -> dict[str, Any]:
    deleted = get_pipeline().delete_document(doc_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
    return {"deleted": True, "doc_id": doc_id}


@app.post("/query", response_model=RAGResponse)
def query_documents(req: QueryRequest) -> RAGResponse:
    pipeline = get_pipeline()
    return pipeline.query(
        question=req.question,
        top_k=req.top_k,
        doc_ids=req.doc_ids,
        content_types=req.content_types,
        chat_history=req.chat_history,
        text_only_mode=req.text_only_mode,
    )


@app.post("/evaluate")
def run_evaluation(req: EvalRequest | None = None) -> dict[str, Any]:
    pipeline = get_pipeline()
    evaluator = RAGEvaluator(pipeline)
    ensure = req.ensure_samples if req else True
    return evaluator.run_comparison(ensure_samples=ensure)
