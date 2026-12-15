"""Pandas-powered deterministic numerical calculation engine for extracted PDF tables."""

from __future__ import annotations

import re
from typing import Any

import pandas as pd

from backend.models import ExtractedTable
from utils.helpers import parse_numeric_value
from utils.logger import get_logger

logger = get_logger(__name__)

_STOPWORDS = {
    "what", "was", "were", "is", "are", "the", "in", "of", "for", "and", "to", "from",
    "a", "an", "by", "on", "with", "between", "did", "does", "do", "how", "much", "many",
    "which", "who", "company", "companies", "document", "report", "table", "recorded",
    "value", "values", "category", "has", "have", "had", "recorded", "across", "all",
}


def _tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOPWORDS]


class TableCalculator:
    """Performs exact Pandas aggregations, comparisons, and percentage calculations on tables."""

    def table_to_dataframe(self, table: ExtractedTable) -> tuple[pd.DataFrame, dict[str, list[float | None]]]:
        """Convert an ExtractedTable to a raw string DataFrame and parsed numeric column map."""
        df = pd.DataFrame(table.rows, columns=table.headers)
        numeric_map: dict[str, list[float | None]] = {}
        for col in df.columns:
            parsed = [parse_numeric_value(v) for v in df[col].tolist()]
            # Treat column as numeric if at least half of non-empty entries parse cleanly
            non_empty = [v for v in df[col].tolist() if str(v).strip()]
            num_count = sum(1 for p in parsed if p is not None)
            if non_empty and num_count >= max(1, len(non_empty) // 2):
                numeric_map[col] = parsed
        return df, numeric_map

    def analyze_question(
        self,
        question: str,
        tables: list[ExtractedTable],
    ) -> dict[str, Any] | None:
        """
        Inspect the question and candidate tables; if a deterministic Pandas calculation applies,
        compute and return the verified result dict.
        """
        if not tables:
            return None

        q_lower = question.lower()
        q_tokens = set(_tokenize(question))
        if not q_tokens:
            return None

        best_table: ExtractedTable | None = None
        best_score = 0.0
        for tbl in tables:
            tbl_tokens = set(_tokenize(" ".join(tbl.headers)))
            for row in tbl.rows:
                if row:
                    tbl_tokens.update(_tokenize(row[0]))
            overlap = len(q_tokens & tbl_tokens)
            if overlap > best_score:
                best_score = float(overlap)
                best_table = tbl

        if best_table is None or best_score == 0:
            return None

        df, numeric_map = self.table_to_dataframe(best_table)
        if not numeric_map:
            return None

        # Ignore pure year-label identifier columns (e.g. "Fiscal Year") as metric targets when other numeric cols exist
        metric_cols = [
            col for col in numeric_map.keys()
            if "year" not in col.lower() and col != best_table.headers[0]
        ]
        if not metric_cols:
            metric_cols = list(numeric_map.keys())

        target_col = self._pick_target_column(q_tokens, q_lower, metric_cols)
        if target_col is None:
            return None

        label_col = best_table.headers[0]
        labels = [str(v).strip() for v in df[label_col].tolist()]
        values = numeric_map[target_col]

        # Identify row matches explicitly mentioned in question (e.g., "2023", "2024", "Cloud")
        matched_row_indices = self._match_rows(q_lower, q_tokens, labels)
        # Also check if multiple metric columns match years (e.g., "2023 Revenue ($M)" & "2024 Revenue ($M)")
        year_metric_cols = self._match_multiple_metric_columns(q_lower, q_tokens, metric_cols)

        wants_pct = any(k in q_lower for k in ("percent", "percentage", "%", "increase", "decrease", "growth", "change"))
        wants_compare = any(k in q_lower for k in ("compare", "difference", "versus", "vs", "between"))
        wants_max = any(k in q_lower for k in ("highest", "maximum", "max", "largest", "most", "top", "best", "peak"))
        wants_min = any(k in q_lower for k in ("lowest", "minimum", "min", "smallest", "least", "worst"))
        wants_sum = any(k in q_lower for k in ("total", "sum", "combined", "overall")) and not matched_row_indices
        wants_mean = any(k in q_lower for k in ("average", "mean", "avg"))

        # Case 1: Percentage change or comparison across two metric columns (e.g. 2023 Revenue vs 2024 Revenue)
        if len(year_metric_cols) >= 2 and (wants_pct or wants_compare):
            col_a, col_b = year_metric_cols[0], year_metric_cols[1]
            # If a specific row (like "Cloud") is matched, compare that row across the two columns; else compare column totals
            if len(matched_row_indices) == 1:
                idx = matched_row_indices[0]
                v_a = numeric_map[col_a][idx]
                v_b = numeric_map[col_b][idx]
                entity = labels[idx]
            else:
                v_a = float(pd.Series([x for x in numeric_map[col_a] if x is not None]).sum())
                v_b = float(pd.Series([x for x in numeric_map[col_b] if x is not None]).sum())
                entity = f"All {label_col}s (sum)"

            if v_a is not None and v_b is not None:
                diff = v_b - v_a
                pct = (diff / v_a * 100.0) if v_a != 0 else None
                formula = (
                    f"{entity}: {col_a} = {v_a:g}, {col_b} = {v_b:g}, difference = {diff:+g}"
                    + (f", percentage change = ({v_b:g} - {v_a:g}) / {v_a:g} * 100 = {pct:+.2f}%" if pct is not None else "")
                )
                return self._build_result(
                    best_table,
                    operation="percentage_change" if wants_pct else "comparison",
                    target_column=f"{col_a} vs {col_b}",
                    computed_value=round(pct if (wants_pct and pct is not None) else diff, 4),
                    formula=formula,
                    summary=formula,
                    matched_rows=[entity],
                )

        # Case 2: Percentage change or comparison between two matched rows in one metric column
        if (wants_pct or wants_compare) and len(matched_row_indices) >= 2:
            i1, i2 = matched_row_indices[0], matched_row_indices[1]
            v1, v2 = values[i1], values[i2]
            if v1 is not None and v2 is not None:
                diff = v2 - v1
                pct = (diff / v1 * 100.0) if v1 != 0 else None
                formula = (
                    f"{target_col}: {labels[i1]} = {v1:g}, {labels[i2]} = {v2:g}, "
                    f"difference = {diff:+g}"
                    + (f", percentage change = ({v2:g} - {v1:g}) / {v1:g} * 100 = {pct:+.2f}%" if pct is not None else "")
                )
                return self._build_result(
                    best_table,
                    operation="percentage_change" if wants_pct else "comparison",
                    target_column=target_col,
                    computed_value=round(pct if (wants_pct and pct is not None) else diff, 4),
                    formula=formula,
                    summary=formula,
                    matched_rows=[labels[i1], labels[i2]],
                )

        # Case 2b: Percentage change requested without explicit two rows -> compare last two valid rows
        valid_pairs = [(i, labels[i], values[i]) for i in range(len(values)) if values[i] is not None]
        if wants_pct and len(valid_pairs) >= 2 and not matched_row_indices:
            (_, l1, v1), (_, l2, v2) = valid_pairs[-2], valid_pairs[-1]
            if v1 != 0:
                diff = v2 - v1
                pct = diff / v1 * 100.0
                formula = (
                    f"{target_col} from {l1} ({v1:g}) to {l2} ({v2:g}): "
                    f"({v2:g} - {v1:g}) / {v1:g} * 100 = {pct:+.2f}% (difference: {diff:+g})"
                )
                return self._build_result(
                    best_table,
                    operation="percentage_change",
                    target_column=target_col,
                    computed_value=round(pct, 4),
                    formula=formula,
                    summary=formula,
                    matched_rows=[l1, l2],
                )

        # Case 3: Maximum / Highest
        if wants_max and valid_pairs:
            best_i, best_lbl, best_val = max(valid_pairs, key=lambda x: x[2])
            raw_str = str(df[target_col].iloc[best_i])
            summary = f"Highest {target_col} is {raw_str} (numeric {best_val:g}) for {label_col} '{best_lbl}'."
            return self._build_result(
                best_table,
                operation="max",
                target_column=target_col,
                computed_value=best_val,
                formula=f"max({target_col}) = {best_val:g} at {best_lbl}",
                summary=summary,
                matched_rows=[best_lbl],
            )

        # Case 4: Minimum / Lowest
        if wants_min and valid_pairs:
            min_i, min_lbl, min_val = min(valid_pairs, key=lambda x: x[2])
            raw_str = str(df[target_col].iloc[min_i])
            summary = f"Lowest {target_col} is {raw_str} (numeric {min_val:g}) for {label_col} '{min_lbl}'."
            return self._build_result(
                best_table,
                operation="min",
                target_column=target_col,
                computed_value=min_val,
                formula=f"min({target_col}) = {min_val:g} at {min_lbl}",
                summary=summary,
                matched_rows=[min_lbl],
            )

        # Case 5: Single row exact lookup (e.g., "What was total revenue in 2024?")
        if len(matched_row_indices) == 1:
            idx = matched_row_indices[0]
            val = values[idx]
            raw_str = str(df[target_col].iloc[idx])
            if val is not None:
                summary = f"For {label_col} '{labels[idx]}', {target_col} is {raw_str} (numeric {val:g})."
                return self._build_result(
                    best_table,
                    operation="lookup",
                    target_column=target_col,
                    computed_value=val,
                    formula=f"row[{labels[idx]}][{target_col}] = {raw_str}",
                    summary=summary,
                    matched_rows=[labels[idx]],
                )

        # Case 6: Sum / Total across all rows
        if wants_sum and valid_pairs:
            total = float(pd.Series([v for _, _, v in valid_pairs]).sum())
            summary = f"Sum of {target_col} across {len(valid_pairs)} rows is {total:g}."
            return self._build_result(
                best_table,
                operation="sum",
                target_column=target_col,
                computed_value=round(total, 4),
                formula=f"sum({target_col}) = {total:g}",
                summary=summary,
                matched_rows=[lbl for _, lbl, _ in valid_pairs],
            )

        # Case 7: Mean / Average across all rows
        if wants_mean and valid_pairs:
            avg = float(pd.Series([v for _, _, v in valid_pairs]).mean())
            summary = f"Average {target_col} across {len(valid_pairs)} rows is {avg:.4g}."
            return self._build_result(
                best_table,
                operation="mean",
                target_column=target_col,
                computed_value=round(avg, 4),
                formula=f"mean({target_col}) = {avg:.4g}",
                summary=summary,
                matched_rows=[lbl for _, lbl, _ in valid_pairs],
            )

        return None

    def _pick_target_column(
        self,
        q_tokens: set[str],
        q_lower: str,
        metric_cols: list[str],
    ) -> str | None:
        best_col: str | None = None
        best_score = -1.0
        for col in metric_cols:
            c_tokens = set(_tokenize(col))
            score = float(len(q_tokens & c_tokens))
            # Boost exact substring matches like "profit", "revenue", "margin", "orders", "gmv"
            for tok in c_tokens:
                if len(tok) >= 3 and tok in q_lower:
                    score += 0.5
            if score > best_score:
                best_score = score
                best_col = col
        if best_score <= 0 and len(metric_cols) == 1:
            return metric_cols[0]
        return best_col if best_score > 0 else None

    def _match_multiple_metric_columns(
        self,
        q_lower: str,
        q_tokens: set[str],
        metric_cols: list[str],
    ) -> list[str]:
        """Find multiple metric columns differing by year or qualifier mentioned in the question."""
        matched: list[str] = []
        years_in_q = re.findall(r"\b20\d{2}\b", q_lower)
        if len(years_in_q) >= 2:
            for yr in years_in_q:
                for col in metric_cols:
                    if yr in col and col not in matched:
                        # Ensure the main metric token also aligns if present
                        col_tokens = set(_tokenize(col)) - {yr}
                        if not col_tokens or (col_tokens & q_tokens):
                            matched.append(col)
        return matched

    def _match_rows(self, q_lower: str, q_tokens: set[str], labels: list[str]) -> list[int]:
        matches: list[tuple[int, int]] = []
        for idx, lbl in enumerate(labels):
            lbl_lower = lbl.lower()
            if not lbl_lower:
                continue
            if lbl_lower in q_lower:
                matches.append((idx, len(lbl_lower) + 10))
                continue
            lbl_tokens = set(_tokenize(lbl))
            overlap = len(lbl_tokens & q_tokens)
            if overlap > 0 and overlap == len(lbl_tokens):
                matches.append((idx, overlap))
        # Preserve original row order for time-series consistency (e.g. 2023 then 2024)
        matches.sort(key=lambda pair: pair[0])
        return [idx for idx, _ in matches]

    def _build_result(
        self,
        table: ExtractedTable,
        operation: str,
        target_column: str,
        computed_value: float,
        formula: str,
        summary: str,
        matched_rows: list[str],
    ) -> dict[str, Any]:
        return {
            "table_id": table.table_id,
            "doc_id": table.doc_id,
            "doc_name": table.doc_name,
            "page_number": table.page_number,
            "operation": operation,
            "target_column": target_column,
            "computed_value": computed_value,
            "formula": formula,
            "summary": summary,
            "matched_rows": matched_rows,
        }
