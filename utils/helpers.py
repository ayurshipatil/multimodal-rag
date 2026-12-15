"""Shared helper functions for validation, text chunking, and number parsing."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any


def sanitize_filename(filename: str) -> str:
    """Sanitize an uploaded filename to prevent path traversal and invalid characters."""
    base = Path(filename).name
    stem = Path(base).stem if base.lower().endswith(".pdf") else base
    cleaned_stem = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("._-")
    if not cleaned_stem:
        cleaned_stem = "uploaded_document"
    return f"{cleaned_stem}.pdf"


def generate_doc_id(file_bytes: bytes, filename: str) -> str:
    """Generate a deterministic, collision-resistant document ID from content and name."""
    digest = hashlib.sha256(file_bytes).hexdigest()[:12]
    stem = Path(sanitize_filename(filename)).stem[:24].lower()
    return f"{stem}_{digest}"


def validate_pdf_bytes(
    file_bytes: bytes,
    filename: str,
    max_size_bytes: int = 50 * 1024 * 1024,
) -> tuple[bool, str]:
    """Validate uploaded PDF bytes for extension, size, header signature, and readability."""
    if not filename or not filename.lower().endswith(".pdf"):
        return False, "Only .pdf files are supported."

    if not file_bytes:
        return False, "Uploaded PDF file is empty."

    if len(file_bytes) > max_size_bytes:
        max_mb = max_size_bytes / (1024 * 1024)
        return False, f"File exceeds the maximum allowed size of {max_mb:.1f} MB."

    if not file_bytes.lstrip().startswith(b"%PDF-"):
        return False, "Invalid PDF file signature (missing %PDF- header)."

    try:
        import pymupdf as fitz  # PyMuPDF

        with fitz.open(stream=file_bytes, filetype="pdf") as doc:
            if doc.page_count == 0:
                return False, "PDF contains zero pages."
    except Exception as exc:
        return False, f"Failed to parse PDF structure: {exc}"

    return True, "Valid PDF document."


def clean_text(text: str) -> str:
    """Normalize whitespace while preserving meaningful paragraph breaks."""
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_text(text: str, chunk_size: int = 800, chunk_overlap: int = 120) -> list[str]:
    """Split text into overlapping chunks along paragraph and sentence boundaries."""
    cleaned = clean_text(text)
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    paragraphs = [p.strip() for p in cleaned.split("\n\n") if p.strip()]
    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        if len(para) > chunk_size:
            # Flush existing buffer
            if current:
                chunks.append(current.strip())
                current = ""
            # Split long paragraph by sentences
            sentences = re.split(r"(?<=[.!?])\s+", para)
            sent_buf = ""
            for sent in sentences:
                if len(sent_buf) + len(sent) + 1 <= chunk_size:
                    sent_buf = f"{sent_buf} {sent}".strip()
                else:
                    if sent_buf:
                        chunks.append(sent_buf)
                    if len(sent) > chunk_size:
                        step = max(1, chunk_size - chunk_overlap)
                        for start in range(0, len(sent), step):
                            chunks.append(sent[start : start + chunk_size].strip())
                        sent_buf = ""
                    else:
                        sent_buf = sent
            if sent_buf:
                current = sent_buf
        elif len(current) + len(para) + 2 <= chunk_size:
            current = f"{current}\n\n{para}".strip()
        else:
            if current:
                chunks.append(current.strip())
            overlap_prefix = current[-chunk_overlap:].strip() if chunk_overlap > 0 and current else ""
            if overlap_prefix and len(overlap_prefix) + len(para) + 2 <= chunk_size:
                current = f"{overlap_prefix}\n\n{para}".strip()
            else:
                current = para

    if current:
        chunks.append(current.strip())

    return [c for c in chunks if c]


_NUMERIC_RE = re.compile(
    r"^\s*(?P<neg_paren>\()?\s*(?P<sign>[+-])?\s*(?:[$€£¥₹]\s*)?"
    r"(?P<num>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)"
    r"\s*(?P<suffix>%|billion|million|bn|mn|b|m|k)?\s*(?(neg_paren)\))\s*$",
    re.IGNORECASE,
)


def parse_numeric_value(val: Any) -> float | None:
    """Parse formatted financial or scientific numbers (e.g. '$1,250.50', '(420)', '18.5%')."""
    if val is None:
        return None
    if isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        if val != val:  # NaN check
            return None
        return float(val)

    s = str(val).strip()
    if not s or s in {"-", "--", "N/A", "n/a", "nan", "None"}:
        return None

    match = _NUMERIC_RE.match(s)
    if not match:
        return None

    num = float(match.group("num").replace(",", ""))
    if match.group("neg_paren") or match.group("sign") == "-":
        num = -abs(num)

    suffix = (match.group("suffix") or "").lower()
    if suffix in {"b", "bn", "billion"}:
        num *= 1_000_000_000.0
    elif suffix in {"m", "mn", "million"}:
        num *= 1_000_000.0
    elif suffix == "k":
        num *= 1_000.0

    return num
