"""End-to-end PDF processing orchestrator (validation, text, tables, images, OCR, vision)."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Callable

try:
    import pymupdf as fitz  # PyMuPDF
except ImportError:  # pragma: no cover
    import fitz  # type: ignore[no-redef]

from backend.image_extractor import ImageExtractor
from backend.models import ContentType, DocumentMetadata, ProcessedDocument
from backend.ocr_engine import OCREngine
from backend.table_extractor import TableExtractor
from backend.text_extractor import TextExtractor
from backend.vision_analyzer import VisionAnalyzer
from utils.config import Settings
from utils.helpers import generate_doc_id, sanitize_filename, validate_pdf_bytes
from utils.logger import get_logger

logger = get_logger(__name__)

ProgressCallback = Callable[[str, float], None]


class PDFValidationError(ValueError):
    """Raised when an uploaded PDF fails validation checks."""


class PDFProcessor:
    """Coordinates PDF validation, multimodal extraction, vision analysis, and metadata storage."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.settings.ensure_directories()
        self.ocr_engine = OCREngine()
        self.table_extractor = TableExtractor()
        self.text_extractor = TextExtractor(
            ocr_engine=self.ocr_engine,
            ocr_enabled=settings.ocr_enabled,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        self.image_extractor = ImageExtractor(
            output_base_dir=settings.extracted_images_dir,
            ocr_engine=self.ocr_engine,
            min_width=settings.min_image_width,
            min_height=settings.min_image_height,
        )
        self.vision_analyzer = VisionAnalyzer(settings)

    def process_bytes(
        self,
        file_bytes: bytes,
        filename: str,
        progress_callback: ProgressCallback | None = None,
    ) -> ProcessedDocument:
        """Validate, safely store, and process uploaded PDF bytes."""
        safe_name = sanitize_filename(filename)
        is_valid, reason = validate_pdf_bytes(
            file_bytes=file_bytes,
            filename=safe_name,
            max_size_bytes=self.settings.max_file_size_bytes,
        )
        if not is_valid:
            raise PDFValidationError(reason)

        doc_id = generate_doc_id(file_bytes, safe_name)
        stored_pdf_path = self.settings.uploads_dir / f"{doc_id}_{safe_name}"
        stored_pdf_path.write_bytes(file_bytes)

        return self._process_stored_pdf(
            pdf_path=stored_pdf_path,
            doc_id=doc_id,
            doc_name=safe_name,
            file_size_bytes=len(file_bytes),
            progress_callback=progress_callback,
        )

    def process_file(
        self,
        pdf_path: str | Path,
        progress_callback: ProgressCallback | None = None,
    ) -> ProcessedDocument:
        """Validate and process an existing PDF file on disk."""
        src = Path(pdf_path)
        if not src.exists():
            raise FileNotFoundError(f"PDF file not found: {src}")
        return self.process_bytes(
            file_bytes=src.read_bytes(),
            filename=src.name,
            progress_callback=progress_callback,
        )

    def _process_stored_pdf(
        self,
        pdf_path: Path,
        doc_id: str,
        doc_name: str,
        file_size_bytes: int,
        progress_callback: ProgressCallback | None = None,
    ) -> ProcessedDocument:
        start_time = time.perf_counter()

        def notify(stage: str, pct: float) -> None:
            if progress_callback:
                progress_callback(stage, pct)

        notify("Opening PDF and inspecting pages...", 0.1)
        with fitz.open(pdf_path) as doc:
            total_pages = doc.page_count

        notify("Extracting structured tables...", 0.25)
        tables, table_bboxes_by_page = self.table_extractor.extract_tables(
            pdf_path=pdf_path,
            doc_id=doc_id,
            doc_name=doc_name,
        )

        notify("Extracting text and running OCR on scanned pages...", 0.45)
        text_chunks, scanned_pages, _ = self.text_extractor.extract_text(
            pdf_path=pdf_path,
            doc_id=doc_id,
            doc_name=doc_name,
            table_bboxes_by_page=table_bboxes_by_page,
        )

        notify("Extracting embedded images and vector charts...", 0.65)
        images = self.image_extractor.extract_images(
            pdf_path=pdf_path,
            doc_id=doc_id,
            doc_name=doc_name,
            table_bboxes_by_page=table_bboxes_by_page,
            scanned_pages=scanned_pages,
        )

        notify("Analyzing charts and images with vision pipeline...", 0.82)
        images = self.vision_analyzer.analyze_images(images)

        elapsed = round(time.perf_counter() - start_time, 3)
        num_charts = sum(1 for img in images if img.content_type == ContentType.CHART)
        num_plain_images = len(images) - num_charts

        if not text_chunks and not tables and not images:
            status = "empty_extraction"
            err_msg = "No text, tables, or images could be extracted from this PDF."
        else:
            status = "processed"
            err_msg = None

        metadata = DocumentMetadata(
            doc_id=doc_id,
            doc_name=doc_name,
            file_path=str(pdf_path),
            file_size_bytes=file_size_bytes,
            total_pages=total_pages,
            scanned_pages=scanned_pages,
            num_text_chunks=len(text_chunks),
            num_tables=len(tables),
            num_images=num_plain_images,
            num_charts=num_charts,
            processing_time_sec=elapsed,
            status=status,
            error_message=err_msg,
        )

        processed = ProcessedDocument(
            metadata=metadata,
            text_chunks=text_chunks,
            tables=tables,
            images=images,
        )

        self._save_processed_document(processed)
        notify("Document extraction complete.", 1.0)
        logger.info(
            "Processed %s (%s): %d pages, %d text chunks, %d tables, %d charts, %d images in %.2fs",
            doc_name,
            doc_id,
            total_pages,
            len(text_chunks),
            len(tables),
            num_charts,
            num_plain_images,
            elapsed,
        )
        return processed

    def _save_processed_document(self, processed: ProcessedDocument) -> None:
        out_file = self.settings.processed_dir / f"{processed.metadata.doc_id}.json"
        out_file.write_text(processed.model_dump_json(indent=2), encoding="utf-8")

    def load_processed_document(self, doc_id: str) -> ProcessedDocument | None:
        path = self.settings.processed_dir / f"{doc_id}.json"
        if not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        return ProcessedDocument.model_validate(data)

    def list_processed_documents(self) -> list[DocumentMetadata]:
        docs: list[DocumentMetadata] = []
        for path in sorted(self.settings.processed_dir.glob("*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                docs.append(DocumentMetadata.model_validate(data["metadata"]))
            except Exception as exc:
                logger.warning("Failed to load processed metadata from %s: %s", path.name, exc)
        return docs

    def delete_processed_document(self, doc_id: str) -> bool:
        """Delete processed JSON, extracted images directory, and uploaded PDF."""
        deleted = False
        json_path = self.settings.processed_dir / f"{doc_id}.json"
        if json_path.exists():
            try:
                data = json.loads(json_path.read_text(encoding="utf-8"))
                pdf_file = Path(data.get("metadata", {}).get("file_path", ""))
                if pdf_file.exists() and pdf_file.parent == self.settings.uploads_dir:
                    pdf_file.unlink()
            except Exception:
                pass
            json_path.unlink()
            deleted = True

        img_dir = self.settings.extracted_images_dir / doc_id
        if img_dir.exists():
            shutil.rmtree(img_dir, ignore_errors=True)
            deleted = True

        return deleted
