"""Tests for structure-preserving table extraction, row-safe splitting, and Pandas calculations."""

from __future__ import annotations

from pathlib import Path

from backend.models import ExtractedTable
from backend.table_calculator import TableCalculator
from backend.table_extractor import TableExtractor, split_table_markdown_by_rows, table_to_csv, table_to_markdown
from utils.helpers import parse_numeric_value


def test_parse_numeric_value_handles_financial_formats() -> None:
    assert parse_numeric_value("$1,250.50") == 1250.50
    assert parse_numeric_value("(420)") == -420.0
    assert parse_numeric_value("18.5%") == 18.5
    assert parse_numeric_value("2.5M") == 2_500_000.0
    assert parse_numeric_value("Q1 2024") is None
    assert parse_numeric_value("N/A") is None


def test_table_extraction_preserves_headers_rows_markdown_and_csv(sample_pdf_paths: list[Path]) -> None:
    extractor = TableExtractor()
    tables, bboxes = extractor.extract_tables(
        pdf_path=sample_pdf_paths[0],
        doc_id="acme_test",
        doc_name="acme_annual_financial_report_2024.pdf",
    )

    assert len(tables) == 2
    assert 1 in bboxes and 2 in bboxes

    t1 = tables[0]
    assert t1.page_number == 1
    assert "Fiscal Year" in t1.headers
    assert "Revenue ($M)" in t1.headers
    assert t1.num_rows == 4
    assert "| 2024 | 1050 |" in t1.markdown
    assert "2024,1050,866,184" in t1.csv


def test_split_table_markdown_never_splits_mid_row() -> None:
    headers = ["Item", "Revenue", "Profit"]
    rows = [[f"Segment_{i}", f"{100 + i}", f"{20 + i}"] for i in range(40)]
    tbl = ExtractedTable(
        table_id="big_tbl",
        doc_id="d1",
        doc_name="doc.pdf",
        page_number=1,
        table_index=0,
        headers=headers,
        rows=rows,
        markdown=table_to_markdown(headers, rows),
        csv=table_to_csv(headers, rows),
        num_rows=len(rows),
        num_cols=len(headers),
    )

    parts = split_table_markdown_by_rows(tbl, max_chars=400)
    assert len(parts) > 1
    reconstructed_data_lines = []
    for part in parts:
        lines = part.splitlines()
        # Every split must repeat the header + separator
        assert lines[0] == "| Item | Revenue | Profit |"
        assert lines[1] == "| --- | --- | --- |"
        for data_line in lines[2:]:
            # Every row line must start and end with pipe and have 3 cells
            assert data_line.startswith("| ") and data_line.endswith(" |")
            assert len(data_line.split("|")) == 5
            reconstructed_data_lines.append(data_line)

    assert len(reconstructed_data_lines) == 40


def test_pandas_table_calculator_operations(sample_pdf_paths: list[Path]) -> None:
    extractor = TableExtractor()
    tables, _ = extractor.extract_tables(sample_pdf_paths[0], "acme_test", "acme.pdf")
    calc = TableCalculator()

    # Exact lookup
    res_rev = calc.analyze_question("What was the total revenue in 2024?", tables)
    assert res_rev is not None
    assert res_rev["computed_value"] == 1050.0

    # Max / highest
    res_max = calc.analyze_question("Which segment had the highest 2024 profit?", tables)
    assert res_max is not None
    assert res_max["operation"] == "max"
    assert res_max["computed_value"] == 92.0
    assert "Cloud" in res_max["matched_rows"]

    # Percentage increase
    res_pct = calc.analyze_question("What is the percentage increase in net profit from 2023 to 2024?", tables)
    assert res_pct is not None
    assert res_pct["operation"] == "percentage_change"
    assert abs(res_pct["computed_value"] - 64.2857) < 0.05

    # Cross-column percentage increase (2023 Revenue vs 2024 Revenue for Enterprise AI)
    res_seg_pct = calc.analyze_question(
        "What is the percentage increase in Enterprise AI revenue from 2023 to 2024?", tables
    )
    assert res_seg_pct is not None
    assert abs(res_seg_pct["computed_value"] - 79.3103) < 0.05
