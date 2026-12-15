"""Tests for ChromaDB vector indexing and multimodal semantic retrieval."""

from __future__ import annotations

from pathlib import Path

from backend.embeddings import create_embedding_provider
from backend.models import ContentType
from backend.pdf_processor import PDFProcessor
from backend.retriever import MultimodalRetriever
from backend.vector_store import MultimodalVectorStore


def test_chromadb_indexing_and_multimodal_retrieval(test_settings, sample_pdf_paths: list[Path]) -> None:
    processor = PDFProcessor(test_settings)
    doc = processor.process_file(sample_pdf_paths[0])

    emb = create_embedding_provider(test_settings)
    store = MultimodalVectorStore(test_settings.vector_db_dir, emb)
    indexed = store.index_document(doc)
    assert indexed >= 9

    retriever = MultimodalRetriever(store)

    # Table retrieval
    tbl_hits = retriever.retrieve("Consolidated Annual Financial Summary revenue 2024", top_k=4)
    assert any(h.content_type == ContentType.TABLE and h.page_number == 1 for h in tbl_hits)

    # Chart retrieval
    chart_hits = retriever.retrieve("Geographic revenue share pie chart Europe North America", top_k=4)
    assert any(h.content_type == ContentType.CHART and h.page_number == 3 for h in chart_hits)

    # OCR scanned page retrieval
    ocr_hits = retriever.retrieve("Audit Committee Chair Elena Rostova R&D investment", top_k=4)
    assert any(h.page_number == 4 for h in ocr_hits)

    # Deletion removes records cleanly
    store.delete_document(doc.metadata.doc_id)
    assert store.get_stats()["multimodal_record_count"] == 0
