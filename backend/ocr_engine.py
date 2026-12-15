"""OCR engine wrapper supporting RapidOCR (ONNX, zero system deps) and Tesseract."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from PIL import Image

from utils.logger import get_logger

logger = get_logger(__name__)


class OCREngine:
    """Runs OCR on images or rendered PDF pages using RapidOCR with optional Tesseract fallback."""

    def __init__(self) -> None:
        self._rapid_ocr: Any = None
        self._rapid_init_attempted = False
        self._tesseract_available = shutil.which("tesseract") is not None

    def _get_rapid_ocr(self) -> Any:
        if self._rapid_init_attempted:
            return self._rapid_ocr
        self._rapid_init_attempted = True
        try:
            from rapidocr_onnxruntime import RapidOCR

            self._rapid_ocr = RapidOCR()
            logger.info("Initialized RapidOCR ONNX runtime engine.")
        except Exception as exc:
            logger.warning("RapidOCR unavailable (%s); checking pytesseract fallback.", exc)
            self._rapid_ocr = None
        return self._rapid_ocr

    def extract_text_from_image(self, image_path: str | Path) -> str:
        """Extract text from an image file using RapidOCR or pytesseract."""
        path = Path(image_path)
        if not path.exists():
            return ""

        rapid = self._get_rapid_ocr()
        if rapid is not None:
            try:
                result, _ = rapid(str(path))
                if result:
                    lines = [item[1].strip() for item in result if len(item) >= 2 and item[1].strip()]
                    return "\n".join(lines)
            except Exception as exc:
                logger.warning("RapidOCR failed on %s: %s", path.name, exc)

        if self._tesseract_available:
            try:
                import pytesseract

                with Image.open(path) as img:
                    return pytesseract.image_to_string(img).strip()
            except Exception as exc:
                logger.warning("Tesseract OCR failed on %s: %s", path.name, exc)

        return ""

    def extract_text_from_bytes(self, image_bytes: bytes) -> str:
        """Extract text from raw image bytes (PNG/JPEG)."""
        if not image_bytes:
            return ""
        rapid = self._get_rapid_ocr()
        if rapid is not None:
            try:
                result, _ = rapid(image_bytes)
                if result:
                    lines = [item[1].strip() for item in result if len(item) >= 2 and item[1].strip()]
                    return "\n".join(lines)
            except Exception as exc:
                logger.warning("RapidOCR bytes extraction failed: %s", exc)

        if self._tesseract_available:
            try:
                import io
                import pytesseract

                with Image.open(io.BytesIO(image_bytes)) as img:
                    return pytesseract.image_to_string(img).strip()
            except Exception as exc:
                logger.warning("Tesseract bytes extraction failed: %s", exc)

        return ""

    @property
    def backend_name(self) -> str:
        if self._get_rapid_ocr() is not None:
            return "rapidocr-onnxruntime"
        if self._tesseract_available:
            return "pytesseract"
        return "none"
