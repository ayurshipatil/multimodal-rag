"""Shared Pydantic domain models for the Multimodal RAG pipeline."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class ContentType(str, Enum):
    TEXT = "text"
    TABLE = "table"
    CHART = "chart"
    IMAGE = "image"


class TextChunk(BaseModel):
    chunk_id: str
    doc_id: str
    doc_name: str
    page_number: int
    content_type: ContentType = ContentType.TEXT
    text: str
    is_ocr: bool = False
    char_count: int = 0
    extraction_method: str = "pymupdf"


class ExtractedTable(BaseModel):
    table_id: str
    doc_id: str
    doc_name: str
    page_number: int
    table_index: int
    headers: list[str]
    rows: list[list[str]]
    markdown: str
    csv: str
    summary: str = ""
    num_rows: int = 0
    num_cols: int = 0
    extraction_method: str = "pdfplumber"
    bbox: list[float] | None = None


class ExtractedImage(BaseModel):
    image_id: str
    doc_id: str
    doc_name: str
    page_number: int
    image_index: int
    image_path: str
    width: int
    height: int
    is_chart_candidate: bool = False
    ocr_text: str = ""
    description: str = ""
    chart_type: str = "unknown"
    vision_model: str = ""
    vision_status: str = "pending"
    content_type: ContentType = ContentType.IMAGE
    bbox: list[float] | None = None


class DocumentMetadata(BaseModel):
    doc_id: str
    doc_name: str
    file_path: str
    file_size_bytes: int
    total_pages: int
    scanned_pages: list[int] = Field(default_factory=list)
    num_text_chunks: int = 0
    num_tables: int = 0
    num_images: int = 0
    num_charts: int = 0
    processing_time_sec: float = 0.0
    status: str = "processed"
    error_message: str | None = None
    processed_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class ProcessedDocument(BaseModel):
    metadata: DocumentMetadata
    text_chunks: list[TextChunk] = Field(default_factory=list)
    tables: list[ExtractedTable] = Field(default_factory=list)
    images: list[ExtractedImage] = Field(default_factory=list)


class RetrievedContext(BaseModel):
    chunk_id: str
    doc_id: str
    doc_name: str
    page_number: int
    content_type: ContentType
    content: str
    score: float
    metadata: dict[str, Any] = Field(default_factory=dict)


class SourceCitation(BaseModel):
    doc_id: str
    doc_name: str
    page_number: int
    content_type: ContentType
    snippet: str
    score: float
    table_id: str | None = None
    table_markdown: str | None = None
    table_csv: str | None = None
    image_id: str | None = None
    image_path: str | None = None
    vision_model: str | None = None


class RAGResponse(BaseModel):
    question: str
    answer: str
    citations: list[SourceCitation] = Field(default_factory=list)
    retrieved_contexts: list[RetrievedContext] = Field(default_factory=list)
    pandas_calculation: dict[str, Any] | None = None
    model_used: str = ""
    provider_used: str = ""
    latency_sec: float = 0.0
    token_usage: dict[str, int] = Field(default_factory=dict)
    estimated_cost_usd: float | None = None
    grounded: bool = True
