"""PDF text extraction with automatic scanned-page detection and OCR."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

try:
    import pymupdf as fitz  # PyMuPDF
except ImportError:  # pragma: no cover
    import fitz  # type: ignore[no-redef]

from backend.models import ContentType, TextChunk
from backend.ocr_engine import OCREngine
from utils.helpers import chunk_text, clean_text
from utils.logger import get_logger

logger = get_logger(__name__)


def _rects_overlap_significantly(
    block_rect: tuple[float, float, float, float],
    table_rect: list[float] | tuple[float, float, float, float],
    threshold: float = 0.65,
) -> bool:
    """Return True if at least `threshold` of block_rect's area lies inside table_rect."""
    bx0, by0, bx1, by1 = block_rect
    tx0, ty0, tx1, ty1 = table_rect
    ix0 = max(bx0, tx0)
    iy0 = max(by0, ty0)
    ix1 = min(bx1, tx1)
    iy1 = min(by1, ty1)
    if ix1 <= ix0 or iy1 <= iy0:
        return False
    inter_area = (ix1 - ix0) * (iy1 - iy0)
    block_area = max(1e-6, (bx1 - bx0) * (by1 - by0))
    return (inter_area / block_area) >= threshold


class TextExtractor:
    """Extracts page-aligned text from PDFs, using OCR on scanned pages."""

    def __init__(
        self,
        ocr_engine: OCREngine | None = None,
        ocr_enabled: bool = True,
        chunk_size: int = 800,
        chunk_overlap: int = 120,
        scanned_char_threshold: int = 40,
    ) -> None:
        self.ocr_engine = ocr_engine or OCREngine()
        self.ocr_enabled = ocr_enabled
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.scanned_char_threshold = scanned_char_threshold

    def extract_text(
        self,
        pdf_path: str | Path,
        doc_id: str,
        doc_name: str,
        table_bboxes_by_page: dict[int, list[list[float]]] | None = None,
        use_unstructured_fallback: bool = True,
    ) -> tuple[list[TextChunk], list[int], dict[int, str]]:
        """
        Extract text chunks across all pages of a PDF.

        Returns:
            (text_chunks, scanned_page_numbers, full_page_texts_by_page)
        """
        path = Path(pdf_path)
        table_bboxes_by_page = table_bboxes_by_page or {}
        chunks: list[TextChunk] = []
        scanned_pages: list[int] = []
        page_texts: dict[int, str] = {}

        with fitz.open(path) as doc:
            for page_idx in range(doc.page_count):
                page_number = page_idx + 1
                page = doc[page_idx]
                table_rects = table_bboxes_by_page.get(page_number, [])

                raw_full_text = clean_text(page.get_text("text"))
                filtered_text = self._extract_non_table_text(page, table_rects)
                is_ocr = False
                method = "pymupdf"

                # Scanned page detection: very little native text
                if len(raw_full_text) < self.scanned_char_threshold:
                    if self.ocr_enabled:
                        pix = page.get_pixmap(dpi=200)
                        ocr_text = clean_text(self.ocr_engine.extract_text_from_bytes(pix.tobytes("png")))
                        if ocr_text:
                            filtered_text = ocr_text
                            raw_full_text = ocr_text
                            is_ocr = True
                            method = f"ocr:{self.ocr_engine.backend_name}"
                            scanned_pages.append(page_number)
                            logger.info(
                                "Scanned page detected: %s page %d (%d OCR chars)",
                                doc_name,
                                page_number,
                                len(ocr_text),
                            )
                    elif use_unstructured_fallback and not filtered_text:
                        filtered_text = self._unstructured_page_text(path, page_number)
                        if filtered_text:
                            method = "unstructured"

                # Fallback to full page text if filtering removed everything unexpectedly
                effective_text = filtered_text if filtered_text else raw_full_text
                page_texts[page_number] = raw_full_text or effective_text

                if not effective_text:
                    continue

                page_chunks = chunk_text(
                    effective_text,
                    chunk_size=self.chunk_size,
                    chunk_overlap=self.chunk_overlap,
                )
                for chunk_idx, content in enumerate(page_chunks):
                    chunk_id = f"{doc_id}_p{page_number}_txt_{chunk_idx}"
                    chunks.append(
                        TextChunk(
                            chunk_id=chunk_id,
                            doc_id=doc_id,
                            doc_name=doc_name,
                            page_number=page_number,
                            content_type=ContentType.TEXT,
                            text=content,
                            is_ocr=is_ocr,
                            char_count=len(content),
                            extraction_method=method,
                        )
                    )

        return chunks, scanned_pages, page_texts

    def _extract_non_table_text(
        self,
        page: fitz.Page,
        table_rects: Iterable[list[float]],
    ) -> str:
        """Extract text blocks excluding blocks inside extracted table bounding boxes."""
        rects = list(table_rects)
        if not rects:
            return clean_text(page.get_text("text"))

        blocks = page.get_text("blocks")
        kept_blocks: list[str] = []
        for block in sorted(blocks, key=lambda b: (round(b[1], 1), round(b[0], 1))):
            if len(block) < 7 or block[6] != 0:  # 0 = text block
                continue
            b_rect = (float(block[0]), float(block[1]), float(block[2]), float(block[3]))
            if any(_rects_overlap_significantly(b_rect, t_rect) for t_rect in rects):
                continue
            text = clean_text(str(block[4]))
            if text:
                kept_blocks.append(text)

        return clean_text("\n\n".join(kept_blocks))

    def _unstructured_page_text(self, pdf_path: Path, page_number: int) -> str:
        """Optional unstructured fast-strategy fallback for tricky PDFs."""
        try:
            from unstructured.partition.pdf import partition_pdf

            elements = partition_pdf(filename=str(pdf_path), strategy="fast")
            page_elems = [
                str(el).strip()
                for el in elements
                if getattr(getattr(el, "metadata", None), "page_number", None) == page_number
                and str(el).strip()
            ]
            return clean_text("\n\n".join(page_elems))
        except Exception as exc:
            logger.debug("Unstructured fallback failed on %s p%d: %s", pdf_path.name, page_number, exc)
            return ""
