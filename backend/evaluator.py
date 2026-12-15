"""Evaluation suite comparing Traditional Text-Only RAG vs. Multimodal RAG across 22 test questions."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from backend.models import RAGResponse
from backend.rag_pipeline import MultimodalRAGPipeline
from utils.sample_data import generate_sample_pdfs


@dataclass
class EvalTestCase:
    question_id: str
    category: str
    question: str
    expected_doc: str
    expected_pages: list[int]
    expected_numbers: list[str] = field(default_factory=list)
    expected_keywords: list[str] = field(default_factory=list)


EVAL_BENCHMARK: list[EvalTestCase] = [
    # --- 1. Direct Text & Scanned OCR Questions (4) ---
    EvalTestCase(
        question_id="Q01",
        category="Direct Text",
        question="Who is the Chief Executive Officer of Acme Corporation?",
        expected_doc="acme_annual_financial_report_2024.pdf",
        expected_pages=[1],
        expected_keywords=["Marcus Vance"],
    ),
    EvalTestCase(
        question_id="Q02",
        category="Direct Text",
        question="How many employees did Acme Corporation have in 2024?",
        expected_doc="acme_annual_financial_report_2024.pdf",
        expected_pages=[1],
        expected_numbers=["3240"],
        expected_keywords=["3,240"],
    ),
    EvalTestCase(
        question_id="Q03",
        category="Direct Text (Scanned OCR)",
        question="Who is the Audit Committee Chair listed in the internal audit certification memo?",
        expected_doc="acme_annual_financial_report_2024.pdf",
        expected_pages=[4],
        expected_keywords=["Elena", "Rostova"],
    ),
    EvalTestCase(
        question_id="Q04",
        category="Direct Text (Scanned OCR)",
        question="What was Acme's confirmed R&D investment in 2024 according to the scanned audit memo?",
        expected_doc="acme_annual_financial_report_2024.pdf",
        expected_pages=[4],
        expected_numbers=["142"],
        expected_keywords=["142"],
    ),
    # --- 2. Table-Based Numerical Questions (4) ---
    EvalTestCase(
        question_id="Q05",
        category="Table Numerical",
        question="What was Acme's total revenue in 2024?",
        expected_doc="acme_annual_financial_report_2024.pdf",
        expected_pages=[1],
        expected_numbers=["1050"],
        expected_keywords=["1050"],
    ),
    EvalTestCase(
        question_id="Q06",
        category="Table Numerical",
        question="What was the highest revenue recorded in the Consolidated Annual Financial Summary table?",
        expected_doc="acme_annual_financial_report_2024.pdf",
        expected_pages=[1],
        expected_numbers=["1050"],
        expected_keywords=["2024", "1050"],
    ),
    EvalTestCase(
        question_id="Q07",
        category="Table Numerical",
        question="Which business segment had the highest 2024 profit?",
        expected_doc="acme_annual_financial_report_2024.pdf",
        expected_pages=[2],
        expected_numbers=["92"],
        expected_keywords=["Cloud"],
    ),
    EvalTestCase(
        question_id="Q08",
        category="Table Numerical",
        question="Which commerce channel had the lowest return rate in 2024?",
        expected_doc="global_retail_metrics_2024.pdf",
        expected_pages=[1],
        expected_numbers=["3.1"],
        expected_keywords=["Retail Stores"],
    ),
    # --- 3. Chart-Based Questions (4) ---
    EvalTestCase(
        question_id="Q09",
        category="Chart Understanding",
        question="According to the quarterly trajectory line chart, what were revenue and net profit in Q4 24?",
        expected_doc="acme_annual_financial_report_2024.pdf",
        expected_pages=[3],
        expected_numbers=["290", "55"],
        expected_keywords=["290", "55"],
    ),
    EvalTestCase(
        question_id="Q10",
        category="Chart Understanding",
        question="Based on the geographic revenue share pie chart, what percentage of 2024 revenue came from Europe?",
        expected_doc="acme_annual_financial_report_2024.pdf",
        expected_pages=[3],
        expected_numbers=["27"],
        expected_keywords=["Europe", "27"],
    ),
    EvalTestCase(
        question_id="Q11",
        category="Chart Understanding",
        question="From the channel conversion rate bar chart, what was the conversion rate for Retail Stores?",
        expected_doc="global_retail_metrics_2024.pdf",
        expected_pages=[1],
        expected_numbers=["18.2"],
        expected_keywords=["Retail Stores", "18.2"],
    ),
    EvalTestCase(
        question_id="Q12",
        category="Chart Understanding",
        question="What 2024 revenue figure is shown for Cloud in the segment comparison bar chart?",
        expected_doc="acme_annual_financial_report_2024.pdf",
        expected_pages=[2],
        expected_numbers=["440"],
        expected_keywords=["Cloud", "440"],
    ),
    # --- 4. Comparison Questions (4) ---
    EvalTestCase(
        question_id="Q13",
        category="Comparison",
        question="Compare Acme's revenue in 2023 and 2024.",
        expected_doc="acme_annual_financial_report_2024.pdf",
        expected_pages=[1],
        expected_numbers=["800", "1050", "250"],
        expected_keywords=["800", "1050"],
    ),
    EvalTestCase(
        question_id="Q14",
        category="Comparison",
        question="Compare Acme's net profit in 2023 and 2024.",
        expected_doc="acme_annual_financial_report_2024.pdf",
        expected_pages=[1],
        expected_numbers=["112", "184", "72"],
        expected_keywords=["112", "184"],
    ),
    EvalTestCase(
        question_id="Q15",
        category="Comparison",
        question="Compare 2024 revenue between Cloud and Hardware segments.",
        expected_doc="acme_annual_financial_report_2024.pdf",
        expected_pages=[2],
        expected_numbers=["440", "195"],
        expected_keywords=["Cloud", "Hardware"],
    ),
    EvalTestCase(
        question_id="Q16",
        category="Comparison",
        question="Compare GMV between Direct Web and Mobile App channels in 2024.",
        expected_doc="global_retail_metrics_2024.pdf",
        expected_pages=[1],
        expected_numbers=["496", "522"],
        expected_keywords=["Direct Web", "Mobile App"],
    ),
    # --- 5. Percentage Calculation Questions (3) ---
    EvalTestCase(
        question_id="Q17",
        category="Percentage Calculation",
        question="What is the percentage increase in Acme's net profit from 2023 to 2024?",
        expected_doc="acme_annual_financial_report_2024.pdf",
        expected_pages=[1],
        expected_numbers=["64.29"],
        expected_keywords=["64.29"],
    ),
    EvalTestCase(
        question_id="Q18",
        category="Percentage Calculation",
        question="What is the percentage increase in Acme's revenue from 2023 to 2024?",
        expected_doc="acme_annual_financial_report_2024.pdf",
        expected_pages=[1],
        expected_numbers=["31.25"],
        expected_keywords=["31.25"],
    ),
    EvalTestCase(
        question_id="Q19",
        category="Percentage Calculation",
        question="What is the percentage increase in Enterprise AI revenue from 2023 to 2024?",
        expected_doc="acme_annual_financial_report_2024.pdf",
        expected_pages=[2],
        expected_numbers=["79.31"],
        expected_keywords=["79.31"],
    ),
    # --- 6. Multi-Source Questions (3) ---
    EvalTestCase(
        question_id="Q20",
        category="Multi-Source",
        question="What were Acme's cash and cash equivalents on December 31, 2024 and total active customers in 2024?",
        expected_doc="acme_annual_financial_report_2024.pdf",
        expected_pages=[1, 4],
        expected_numbers=["318", "4280"],
        expected_keywords=["318"],
    ),
    EvalTestCase(
        question_id="Q21",
        category="Multi-Source",
        question="Which region had 48% of 2024 revenue and which segment achieved a 23.8% margin?",
        expected_doc="acme_annual_financial_report_2024.pdf",
        expected_pages=[2, 3],
        expected_numbers=["48", "23.8"],
        expected_keywords=["North America", "Enterprise AI"],
    ),
    EvalTestCase(
        question_id="Q22",
        category="Multi-Source",
        question="What was Mobile App GMV in Global Retail Metrics and what was Acme's 2024 operating cost?",
        expected_doc="global_retail_metrics_2024.pdf",
        expected_pages=[1],
        expected_numbers=["522", "866"],
        expected_keywords=["522", "866"],
    ),
]


def _normalize_text_for_match(text: str) -> str:
    return re.sub(r"[,$%]", "", text.lower())


def _extract_numeric_tokens(text: str) -> set[str]:
    raw_nums = re.findall(r"\d[\d,]*(?:\.\d+)?", text)
    return {n.replace(",", "") for n in raw_nums}


def _score_response(tc: EvalTestCase, resp: RAGResponse) -> dict[str, Any]:
    norm_ans = _normalize_text_for_match(resp.answer)
    ans_nums = _extract_numeric_tokens(resp.answer)
    if resp.pandas_calculation:
        ans_nums |= _extract_numeric_tokens(str(resp.pandas_calculation.get("summary", "")))
        norm_ans += " " + _normalize_text_for_match(str(resp.pandas_calculation.get("summary", "")))

    # Numerical exact-match check
    if tc.expected_numbers:
        matched_nums = sum(1 for n in tc.expected_numbers if n in ans_nums)
        num_exact = matched_nums == len(tc.expected_numbers)
        num_score = matched_nums / len(tc.expected_numbers)
    else:
        num_exact = True
        num_score = 1.0

    # Keyword check
    if tc.expected_keywords:
        matched_kw = sum(1 for kw in tc.expected_keywords if _normalize_text_for_match(kw) in norm_ans)
        kw_score = matched_kw / len(tc.expected_keywords)
    else:
        kw_score = 1.0

    # Combined answer accuracy: all expected numbers (if any) + >=50% keywords
    if tc.expected_numbers:
        answer_correct = num_exact and kw_score >= 0.5
    else:
        answer_correct = kw_score >= 0.5

    # Source correctness: expected doc and at least one expected page in citations
    cited_pairs = {(c.doc_name, c.page_number) for c in resp.citations}
    source_correct = any((tc.expected_doc, p) in cited_pairs for p in tc.expected_pages)

    # Retrieval quality: max cosine similarity of matching source in retrieved contexts
    matching_scores = [
        ctx.score
        for ctx in resp.retrieved_contexts
        if ctx.doc_name == tc.expected_doc and ctx.page_number in tc.expected_pages
    ]
    retrieval_quality = max(matching_scores) if matching_scores else 0.0

    return {
        "answer_correct": answer_correct,
        "numerical_exact_match": num_exact if tc.expected_numbers else None,
        "num_score": round(num_score, 3),
        "source_correct": source_correct,
        "retrieval_quality": round(retrieval_quality, 4),
        "latency_sec": resp.latency_sec,
        "cost_usd": resp.estimated_cost_usd or 0.0,
        "answer_preview": resp.answer[:240],
        "cited_sources": [f"{c.doc_name} p.{c.page_number} ({c.content_type.value})" for c in resp.citations[:3]],
    }


class RAGEvaluator:
    """Runs benchmark evaluation comparing Text-Only RAG vs. Multimodal RAG."""

    def __init__(self, pipeline: MultimodalRAGPipeline) -> None:
        self.pipeline = pipeline

    def ensure_sample_documents_loaded(self) -> list[str]:
        """Generate and ingest sample PDFs if they are not already indexed."""
        existing_names = {d.doc_name for d in self.pipeline.list_documents()}
        needed = {"acme_annual_financial_report_2024.pdf", "global_retail_metrics_2024.pdf"}
        if not needed.issubset(existing_names):
            pdf_paths = generate_sample_pdfs(self.pipeline.settings.samples_dir)
            for p in pdf_paths:
                if p.name not in existing_names:
                    self.pipeline.ingest_file(p)
        return sorted(list(needed))

    def run_comparison(self, ensure_samples: bool = True) -> dict[str, Any]:
        """Execute all 22 benchmark questions in both Text-Only and Multimodal modes."""
        if ensure_samples:
            self.ensure_sample_documents_loaded()

        docs = self.pipeline.list_documents()
        avg_parse_time = (
            round(sum(d.processing_time_sec for d in docs) / len(docs), 3) if docs else 0.0
        )
        total_parse_time = round(sum(d.processing_time_sec for d in docs), 3)

        rows: list[dict[str, Any]] = []
        for tc in EVAL_BENCHMARK:
            txt_resp = self.pipeline.query(tc.question, top_k=6, text_only_mode=True)
            mm_resp = self.pipeline.query(tc.question, top_k=6, text_only_mode=False)

            txt_eval = _score_response(tc, txt_resp)
            mm_eval = _score_response(tc, mm_resp)

            rows.append(
                {
                    "question_id": tc.question_id,
                    "category": tc.category,
                    "question": tc.question,
                    "expected_source": f"{tc.expected_doc} (p.{','.join(map(str, tc.expected_pages))})",
                    "text_only": txt_eval,
                    "multimodal": mm_eval,
                }
            )

        summary = {
            "total_questions": len(rows),
            "pdf_parsing_time_total_sec": total_parse_time,
            "pdf_parsing_time_avg_sec": avg_parse_time,
            "text_only_summary": self._aggregate(rows, "text_only"),
            "multimodal_summary": self._aggregate(rows, "multimodal"),
            "by_category": self._aggregate_by_category(rows),
            "results": rows,
        }
        return summary

    def _aggregate(self, rows: list[dict[str, Any]], mode_key: str) -> dict[str, Any]:
        n = max(1, len(rows))
        overall_acc = sum(1 for r in rows if r[mode_key]["answer_correct"]) / n
        src_acc = sum(1 for r in rows if r[mode_key]["source_correct"]) / n
        avg_ret = sum(r[mode_key]["retrieval_quality"] for r in rows) / n
        avg_lat = sum(r[mode_key]["latency_sec"] for r in rows) / n
        avg_cost = sum(r[mode_key]["cost_usd"] for r in rows) / n

        num_rows = [r for r in rows if r[mode_key]["numerical_exact_match"] is not None]
        num_acc = (
            sum(1 for r in num_rows if r[mode_key]["numerical_exact_match"]) / max(1, len(num_rows))
        )

        tbl_rows = [
            r for r in rows
            if r["category"] in {"Table Numerical", "Comparison", "Percentage Calculation"}
        ]
        tbl_acc = (
            sum(1 for r in tbl_rows if r[mode_key]["answer_correct"]) / max(1, len(tbl_rows))
        )

        return {
            "overall_accuracy_pct": round(overall_acc * 100, 1),
            "table_question_accuracy_pct": round(tbl_acc * 100, 1),
            "numerical_exact_match_pct": round(num_acc * 100, 1),
            "source_correctness_pct": round(src_acc * 100, 1),
            "avg_retrieval_quality": round(avg_ret, 4),
            "avg_latency_sec": round(avg_lat, 3),
            "avg_cost_per_query_usd": round(avg_cost, 6),
        }

    def _aggregate_by_category(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        categories: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            categories.setdefault(r["category"], []).append(r)

        out: list[dict[str, Any]] = []
        for cat, items in categories.items():
            cnt = len(items)
            out.append(
                {
                    "category": cat,
                    "count": cnt,
                    "text_only_accuracy_pct": round(
                        sum(1 for i in items if i["text_only"]["answer_correct"]) / cnt * 100, 1
                    ),
                    "multimodal_accuracy_pct": round(
                        sum(1 for i in items if i["multimodal"]["answer_correct"]) / cnt * 100, 1
                    ),
                    "text_only_source_pct": round(
                        sum(1 for i in items if i["text_only"]["source_correct"]) / cnt * 100, 1
                    ),
                    "multimodal_source_pct": round(
                        sum(1 for i in items if i["multimodal"]["source_correct"]) / cnt * 100, 1
                    ),
                }
            )
        return out
