"""Unified Multimodal RAG pipeline orchestrating ingestion, indexing, retrieval, Pandas calculations, and QA."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

try:
    import pymupdf as fitz  # PyMuPDF
except ImportError:  # pragma: no cover
    import fitz  # type: ignore[no-redef]

from backend.answer_generator import AnswerGenerator
from backend.embeddings import BaseEmbeddingProvider, create_embedding_provider
from backend.models import (
    DocumentMetadata,
    ExtractedImage,
    ExtractedTable,
    ProcessedDocument,
    RAGResponse,
)
from backend.pdf_processor import PDFProcessor
from backend.retriever import MultimodalRetriever
from backend.source_verifier import SourceVerifier
from backend.table_calculator import TableCalculator
from backend.vector_store import MultimodalVectorStore
from utils.config import Settings, get_settings
from utils.helpers import chunk_text, clean_text
from utils.logger import get_logger

logger = get_logger(__name__)


class MultimodalRAGPipeline:
    """High-level service coordinating document processing, vector storage, retrieval, and QA."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.settings.ensure_directories()

        self.pdf_processor = PDFProcessor(self.settings)
        self.embedding_provider: BaseEmbeddingProvider = create_embedding_provider(self.settings)
        self.vector_store = MultimodalVectorStore(
            persist_dir=self.settings.vector_db_dir,
            embedding_provider=self.embedding_provider,
        )
        self.retriever = MultimodalRetriever(self.vector_store)
        self.table_calculator = TableCalculator()
        self.answer_generator = AnswerGenerator(self.settings)
        self.source_verifier = SourceVerifier()

        # In-memory cache of processed documents loaded from disk
        self._docs_cache: dict[str, ProcessedDocument] = {}
        self._load_existing_documents()

    def _load_existing_documents(self) -> None:
        for meta in self.pdf_processor.list_processed_documents():
            doc = self.pdf_processor.load_processed_document(meta.doc_id)
            if doc is not None:
                self._docs_cache[meta.doc_id] = doc

    def reload_providers(self, settings: Settings) -> None:
        """Refresh AI providers when runtime settings (e.g., API keys) change."""
        self.settings = settings
        self.pdf_processor = PDFProcessor(settings)
        self.embedding_provider = create_embedding_provider(settings)
        self.vector_store = MultimodalVectorStore(
            persist_dir=settings.vector_db_dir,
            embedding_provider=self.embedding_provider,
        )
        self.retriever = MultimodalRetriever(self.vector_store)
        self.answer_generator = AnswerGenerator(settings)

    def ingest_bytes(
        self,
        file_bytes: bytes,
        filename: str,
        progress_callback: Callable[[str, float], None] | None = None,
    ) -> ProcessedDocument:
        """Process uploaded PDF bytes and index both multimodal and text-only collections."""
        processed = self.pdf_processor.process_bytes(
            file_bytes=file_bytes,
            filename=filename,
            progress_callback=progress_callback,
        )
        self._index_processed_document(processed)
        return processed

    def ingest_file(
        self,
        pdf_path: str | Path,
        progress_callback: Callable[[str, float], None] | None = None,
    ) -> ProcessedDocument:
        """Process a PDF file on disk and index it in ChromaDB."""
        processed = self.pdf_processor.process_file(
            pdf_path=pdf_path,
            progress_callback=progress_callback,
        )
        self._index_processed_document(processed)
        return processed

    def _index_processed_document(self, processed: ProcessedDocument) -> None:
        self._docs_cache[processed.metadata.doc_id] = processed
        self.vector_store.index_document(processed)

        # Also index raw plain-text chunks (no tables/vision/OCR) for Text-Only RAG comparison
        raw_page_chunks: list[tuple[int, str]] = []
        pdf_path = Path(processed.metadata.file_path)
        if pdf_path.exists():
            try:
                with fitz.open(pdf_path) as doc:
                    for page_idx in range(doc.page_count):
                        txt = clean_text(doc[page_idx].get_text("text"))
                        if txt:
                            for ch in chunk_text(
                                txt,
                                chunk_size=self.settings.chunk_size,
                                chunk_overlap=self.settings.chunk_overlap,
                            ):
                                raw_page_chunks.append((page_idx + 1, ch))
            except Exception as exc:
                logger.warning("Failed text-only baseline indexing for %s: %s", processed.metadata.doc_name, exc)

        self.vector_store.index_text_only_chunks(
            doc_id=processed.metadata.doc_id,
            doc_name=processed.metadata.doc_name,
            page_chunks=raw_page_chunks,
        )

    def ensure_all_indexed(self) -> None:
        """Ensure every processed document on disk is indexed in both multimodal and text-only collections."""
        if not self._docs_cache:
            return
        for doc_id, doc in self._docs_cache.items():
            mm_existing = self.vector_store.collection.get(where={"doc_id": doc_id}, limit=1)
            txt_existing = self.vector_store.text_only_collection.get(where={"doc_id": doc_id}, limit=1)
            if not mm_existing.get("ids") or not txt_existing.get("ids"):
                self._index_processed_document(doc)

    def list_documents(self) -> list[DocumentMetadata]:
        self._load_existing_documents()
        return [doc.metadata for doc in self._docs_cache.values()]

    def get_document(self, doc_id: str) -> ProcessedDocument | None:
        if doc_id not in self._docs_cache:
            doc = self.pdf_processor.load_processed_document(doc_id)
            if doc is not None:
                self._docs_cache[doc_id] = doc
        return self._docs_cache.get(doc_id)

    def delete_document(self, doc_id: str) -> bool:
        self.vector_store.delete_document(doc_id)
        self._docs_cache.pop(doc_id, None)
        return self.pdf_processor.delete_processed_document(doc_id)

    def get_dashboard_stats(self) -> dict[str, Any]:
        docs = self.list_documents()
        vs_stats = self.vector_store.get_stats()
        return {
            "total_documents": len(docs),
            "total_pages": sum(d.total_pages for d in docs),
            "total_tables": sum(d.num_tables for d in docs),
            "total_charts_and_images": sum(d.num_charts + d.num_images for d in docs),
            "total_charts": sum(d.num_charts for d in docs),
            "total_images": sum(d.num_images for d in docs),
            "total_text_chunks": sum(d.num_text_chunks for d in docs),
            "scanned_pages_count": sum(len(d.scanned_pages) for d in docs),
            "avg_processing_time_sec": (
                round(sum(d.processing_time_sec for d in docs) / len(docs), 2) if docs else 0.0
            ),
            "vector_store": vs_stats,
            "providers": {
                "llm": self.answer_generator.provider.provider_name,
                "vision": self.pdf_processor.vision_analyzer.provider.provider_name,
                "embedding": self.embedding_provider.provider_name,
            },
        }

    def query(
        self,
        question: str,
        top_k: int | None = None,
        doc_ids: list[str] | None = None,
        content_types: list[str] | None = None,
        chat_history: list[dict[str, str]] | None = None,
        text_only_mode: bool = False,
    ) -> RAGResponse:
        """Execute end-to-end RAG (multimodal or text-only baseline) with Pandas verification & citations."""
        start_time = time.perf_counter()
        q = question.strip()
        if not q:
            return RAGResponse(
                question=question,
                answer="Please enter a non-empty question.",
                grounded=False,
            )

        self.ensure_all_indexed()
        if not self._docs_cache:
            return RAGResponse(
                question=q,
                answer="No documents have been uploaded yet. Please upload at least one PDF document first.",
                model_used=self.answer_generator.provider.provider_name,
                provider_used=self.answer_generator.provider.provider_name,
                grounded=True,
            )

        k = top_k or self.settings.top_k_results
        contexts = self.retriever.retrieve(
            query=q,
            top_k=k,
            doc_ids=doc_ids,
            content_types=content_types,
            text_only_mode=text_only_mode,
        )

        pandas_calc: dict[str, Any] | None = None
        tables_by_id: dict[str, ExtractedTable] = {}
        images_by_id: dict[str, ExtractedImage] = {}

        if not text_only_mode:
            candidate_tables = self.retriever.resolve_tables_for_contexts(contexts, self._docs_cache)
            # Also allow Pandas calculator to inspect tables from filtered docs if no table was in top-k
            if not candidate_tables:
                target_docs = (
                    [self._docs_cache[d] for d in doc_ids if d in self._docs_cache]
                    if doc_ids
                    else list(self._docs_cache.values())
                )
                for d in target_docs:
                    candidate_tables.extend(d.tables)

            tables_by_id = {t.table_id: t for t in candidate_tables}
            images_by_id = self.retriever.resolve_images_for_contexts(contexts, self._docs_cache)
            pandas_calc = self.table_calculator.analyze_question(q, candidate_tables)

        gen = self.answer_generator.generate_answer(
            question=q,
            contexts=contexts,
            pandas_calc=pandas_calc,
            chat_history=chat_history,
        )
        citations = self.source_verifier.build_citations(
            contexts=contexts,
            tables_by_id=tables_by_id if not text_only_mode else {},
            images_by_id=images_by_id if not text_only_mode else {},
        )

        latency = round(time.perf_counter() - start_time, 3)
        return RAGResponse(
            question=q,
            answer=gen.answer,
            citations=citations,
            retrieved_contexts=contexts,
            pandas_calculation=pandas_calc,
            model_used=gen.model_used,
            provider_used=gen.provider_used,
            latency_sec=latency,
            token_usage=gen.token_usage,
            estimated_cost_usd=gen.estimated_cost_usd,
            grounded=gen.grounded,
        )
