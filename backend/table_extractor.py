"""Intelligent PDF table extraction preserving structure, headers, and numeric fidelity."""

from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Any

try:
    import pymupdf as fitz  # PyMuPDF
except ImportError:  # pragma: no cover
    import fitz  # type: ignore[no-redef]
import pdfplumber

from backend.models import ExtractedTable
from utils.helpers import parse_numeric_value
from utils.logger import get_logger

logger = get_logger(__name__)


def _bbox_iou(b1: list[float] | None, b2: list[float] | None) -> float:
    if not b1 or not b2:
        return 0.0
    ix0 = max(b1[0], b2[0])
    iy0 = max(b1[1], b2[1])
    ix1 = min(b1[2], b2[2])
    iy1 = min(b1[3], b2[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    a1 = max(1e-6, (b1[2] - b1[0]) * (b1[3] - b1[1]))
    a2 = max(1e-6, (b2[2] - b2[0]) * (b2[3] - b2[1]))
    return inter / max(1e-6, a1 + a2 - inter)


def _clean_cell(value: Any) -> str:
    if value is None:
        return ""
    return " ".join(str(value).replace("\r", " ").replace("\n", " ").split()).strip()


def _normalize_raw_table(raw_rows: list[list[Any]]) -> tuple[list[str], list[list[str]]] | None:
    """Clean raw extracted grid into non-empty headers and aligned data rows."""
    cleaned_rows = [[_clean_cell(c) for c in row] for row in raw_rows if row]
    # Drop completely empty rows
    cleaned_rows = [r for r in cleaned_rows if any(cell != "" for cell in r)]
    if len(cleaned_rows) < 2:
        return None

    max_cols = max(len(r) for r in cleaned_rows)
    if max_cols < 2:
        return None

    padded = [r + [""] * (max_cols - len(r)) for r in cleaned_rows]

    # Drop columns that are completely empty across all rows
    non_empty_col_indices = [
        c_idx for c_idx in range(max_cols) if any(row[c_idx] != "" for row in padded)
    ]
    if len(non_empty_col_indices) < 2:
        return None

    compact = [[row[c_idx] for c_idx in non_empty_col_indices] for row in padded]
    raw_headers = compact[0]
    data_rows = compact[1:]

    # Ensure non-empty and unique column headers
    seen: dict[str, int] = {}
    headers: list[str] = []
    for idx, h in enumerate(raw_headers):
        base = h if h else f"Column_{idx + 1}"
        count = seen.get(base, 0) + 1
        seen[base] = count
        headers.append(base if count == 1 else f"{base}_{count}")

    # Filter out duplicate header rows sometimes repeated inside multi-line tables
    filtered_rows = [r for r in data_rows if r != raw_headers and any(cell != "" for cell in r)]
    if not filtered_rows:
        return None

    return headers, filtered_rows


def table_to_markdown(headers: list[str], rows: list[list[str]]) -> str:
    """Format headers and rows into a clean GitHub-flavored Markdown table."""
    safe_headers = [h.replace("|", "\\|") for h in headers]
    header_line = "| " + " | ".join(safe_headers) + " |"
    sep_line = "| " + " | ".join(["---"] * len(safe_headers)) + " |"
    row_lines = [
        "| " + " | ".join(cell.replace("|", "\\|") for cell in row) + " |"
        for row in rows
    ]
    return "\n".join([header_line, sep_line, *row_lines])


def table_to_csv(headers: list[str], rows: list[list[str]]) -> str:
    """Serialize headers and rows into a standard CSV string."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(headers)
    writer.writerows(rows)
    return buf.getvalue().strip()


def build_table_summary(
    doc_name: str,
    page_number: int,
    table_id: str,
    headers: list[str],
    rows: list[list[str]],
) -> str:
    """Build a structured natural-language summary of a table for semantic retrieval."""
    col_list = ", ".join(headers)
    row_labels = [r[0] for r in rows[:12] if r and r[0]]
    numeric_notes: list[str] = []

    for col_idx, col_name in enumerate(headers):
        vals = [parse_numeric_value(r[col_idx]) for r in rows if col_idx < len(r)]
        nums = [v for v in vals if v is not None]
        if nums:
            numeric_notes.append(f"{col_name} (min={min(nums):g}, max={max(nums):g})")

    parts = [
        f"Table {table_id} from {doc_name} (Page {page_number}).",
        f"Columns ({len(headers)}): {col_list}.",
        f"Total rows: {len(rows)}.",
    ]
    if row_labels:
        parts.append(f"Row categories/items: {', '.join(row_labels)}.")
    if numeric_notes:
        parts.append(f"Numeric ranges: {'; '.join(numeric_notes)}.")
    return " ".join(parts)


def split_table_markdown_by_rows(table: ExtractedTable, max_chars: int = 1800) -> list[str]:
    """
    Split a large table into row-complete Markdown chunks, never breaking mid-row.
    Repeats headers in every split so each chunk remains self-contained.
    """
    if len(table.markdown) <= max_chars:
        return [table.markdown]

    safe_headers = [h.replace("|", "\\|") for h in table.headers]
    header_block = (
        "| " + " | ".join(safe_headers) + " |\n"
        + "| " + " | ".join(["---"] * len(safe_headers)) + " |"
    )
    chunks: list[str] = []
    current_lines = [header_block]
    current_len = len(header_block)

    for row in table.rows:
        row_line = "| " + " | ".join(cell.replace("|", "\\|") for cell in row) + " |"
        if current_len + len(row_line) + 1 > max_chars and len(current_lines) > 1:
            chunks.append("\n".join(current_lines))
            current_lines = [header_block, row_line]
            current_len = len(header_block) + len(row_line) + 1
        else:
            current_lines.append(row_line)
            current_len += len(row_line) + 1

    if len(current_lines) > 1:
        chunks.append("\n".join(current_lines))

    return chunks


class TableExtractor:
    """Extracts structured tables from PDFs using pdfplumber and PyMuPDF."""

    def extract_tables(
        self,
        pdf_path: str | Path,
        doc_id: str,
        doc_name: str,
    ) -> tuple[list[ExtractedTable], dict[int, list[list[float]]]]:
        """
        Extract all tables from a PDF while preserving headers and exact values.

        Returns:
            (extracted_tables, table_bboxes_by_page)
        """
        path = Path(pdf_path)
        all_tables: list[ExtractedTable] = []
        bboxes_by_page: dict[int, list[list[float]]] = {}

        with pdfplumber.open(path) as plumber_doc, fitz.open(path) as fitz_doc:
            num_pages = min(len(plumber_doc.pages), fitz_doc.page_count)

            for page_idx in range(num_pages):
                page_number = page_idx + 1
                candidates: list[dict[str, Any]] = []

                # 1. pdfplumber extraction (bordered tables first, then text-aligned fallback)
                p_page = plumber_doc.pages[page_idx]
                found_plumber = p_page.find_tables()
                if not found_plumber:
                    found_plumber = p_page.find_tables(
                        table_settings={
                            "vertical_strategy": "text",
                            "horizontal_strategy": "text",
                            "intersection_tolerance": 5,
                        }
                    )

                for tbl in found_plumber:
                    raw = tbl.extract()
                    norm = _normalize_raw_table(raw) if raw else None
                    if norm:
                        headers, rows = norm
                        bbox = [float(x) for x in tbl.bbox] if tbl.bbox else None
                        candidates.append(
                            {
                                "headers": headers,
                                "rows": rows,
                                "bbox": bbox,
                                "method": "pdfplumber",
                                "score": len(rows) * len(headers),
                            }
                        )

                # 2. PyMuPDF find_tables() extraction
                f_page = fitz_doc[page_idx]
                try:
                    fitz_finder = f_page.find_tables()
                    for ft in fitz_finder.tables:
                        raw = ft.extract()
                        norm = _normalize_raw_table(raw) if raw else None
                        if norm:
                            headers, rows = norm
                            bbox = [float(x) for x in ft.bbox] if ft.bbox else None
                            candidates.append(
                                {
                                    "headers": headers,
                                    "rows": rows,
                                    "bbox": bbox,
                                    "method": "pymupdf",
                                    "score": len(rows) * len(headers),
                                }
                            )
                except Exception as exc:
                    logger.debug("PyMuPDF find_tables skipped on %s p%d: %s", doc_name, page_number, exc)

                deduped = self._deduplicate_candidates(candidates)
                for tbl_idx, cand in enumerate(deduped):
                    headers = cand["headers"]
                    rows = cand["rows"]
                    table_id = f"{doc_id}_p{page_number}_tbl_{tbl_idx}"
                    md = table_to_markdown(headers, rows)
                    csv_str = table_to_csv(headers, rows)
                    summary = build_table_summary(doc_name, page_number, table_id, headers, rows)
                    bbox = cand["bbox"]

                    extracted = ExtractedTable(
                        table_id=table_id,
                        doc_id=doc_id,
                        doc_name=doc_name,
                        page_number=page_number,
                        table_index=tbl_idx,
                        headers=headers,
                        rows=rows,
                        markdown=md,
                        csv=csv_str,
                        summary=summary,
                        num_rows=len(rows),
                        num_cols=len(headers),
                        extraction_method=cand["method"],
                        bbox=bbox,
                    )
                    all_tables.append(extracted)
                    if bbox:
                        bboxes_by_page.setdefault(page_number, []).append(bbox)

        logger.info("Extracted %d tables from %s", len(all_tables), doc_name)
        return all_tables, bboxes_by_page

    def _deduplicate_candidates(self, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Deduplicate overlapping table detections from pdfplumber and PyMuPDF."""
        if not candidates:
            return []

        # Prefer pdfplumber slightly on ties, otherwise larger cell count
        sorted_cands = sorted(
            candidates,
            key=lambda c: (c["score"], 1 if c["method"] == "pdfplumber" else 0),
            reverse=True,
        )
        kept: list[dict[str, Any]] = []
        for cand in sorted_cands:
            is_dup = False
            for existing in kept:
                if _bbox_iou(cand["bbox"], existing["bbox"]) > 0.45:
                    is_dup = True
                    break
                if cand["headers"] == existing["headers"] and cand["rows"] == existing["rows"]:
                    is_dup = True
                    break
            if not is_dup:
                kept.append(cand)

        # Sort top-to-bottom by bbox y0 for deterministic reading order
        kept.sort(key=lambda c: c["bbox"][1] if c["bbox"] else 0.0)
        return kept
