"""Tests for PDF validation, text extraction, OCR scanned-page detection, and image extraction."""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.models import ContentType
from backend.pdf_processor import PDFProcessor, PDFValidationError
from utils.helpers import sanitize_filename, validate_pdf_bytes


def test_pdf_validation_rejects_invalid_inputs() -> None:
    ok, msg = validate_pdf_bytes(b"not a pdf", "notes.txt")
    assert not ok and ".pdf" in msg

    ok, msg = validate_pdf_bytes(b"", "empty.pdf")
    assert not ok and "empty" in msg.lower()

    ok, msg = validate_pdf_bytes(b"plain text pretending to be pdf", "fake.pdf")
    assert not ok and "%PDF-" in msg

    ok, msg = validate_pdf_bytes(b"%PDF-1.4 dummy", "big.pdf", max_size_bytes=5)
    assert not ok and "maximum" in msg.lower()


def test_sanitize_filename_prevents_path_traversal() -> None:
    assert sanitize_filename("../../etc/passwd") == "passwd.pdf"
    assert sanitize_filename("Q4 Report (Final)!.pdf") == "Q4_Report_Final.pdf"


def test_process_invalid_bytes_raises_validation_error(test_settings) -> None:
    processor = PDFProcessor(test_settings)
    with pytest.raises(PDFValidationError):
        processor.process_bytes(b"corrupted data", "bad.pdf")


def test_multimodal_pdf_processing_and_scanned_ocr(test_settings, sample_pdf_paths: list[Path]) -> None:
    acme_pdf = sample_pdf_paths[0]
    processor = PDFProcessor(test_settings)
    doc = processor.process_file(acme_pdf)

    assert doc.metadata.status == "processed"
    assert doc.metadata.total_pages == 4
    assert doc.metadata.scanned_pages == [4]
    assert doc.metadata.num_tables == 2
    assert doc.metadata.num_charts >= 3

    # Verify scanned page 4 OCR text was captured
    ocr_chunks = [c for c in doc.text_chunks if c.is_ocr]
    assert len(ocr_chunks) >= 1
    assert any("Rostova" in c.text and "142" in c.text for c in ocr_chunks)

    # Verify extracted chart files exist on disk with vision/OCR metadata
    chart_imgs = [i for i in doc.images if i.content_type == ContentType.CHART]
    assert len(chart_imgs) >= 3
    for img in chart_imgs:
        assert Path(img.image_path).exists()
        assert img.description
        assert img.vision_model
