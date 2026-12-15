"""End-to-end tests for the Multimodal RAG pipeline, FastAPI endpoints, and 22-question evaluator."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from backend import api as api_module
from backend.evaluator import EVAL_BENCHMARK, RAGEvaluator
from backend.models import ContentType
from backend.rag_pipeline import MultimodalRAGPipeline


def test_end_to_end_rag_pipeline_answers_and_citations(test_settings, sample_pdf_paths: list[Path]) -> None:
    pipeline = MultimodalRAGPipeline(test_settings)
    for pdf_path in sample_pdf_paths:
        pipeline.ingest_file(pdf_path)

    # 1. Table numerical + Pandas percentage calculation
    resp = pipeline.query("What is the percentage increase in Acme's net profit from 2023 to 2024?")
    assert resp.grounded
    assert resp.pandas_calculation is not None
    assert "64.29" in resp.answer
    assert any(c.doc_name == "acme_annual_financial_report_2024.pdf" and c.page_number == 1 for c in resp.citations)
    assert any(c.content_type == ContentType.TABLE and c.table_csv for c in resp.citations)

    # 2. Chart question
    chart_resp = pipeline.query("Based on the geographic revenue share pie chart, what percentage came from Europe?")
    assert "27" in chart_resp.answer
    assert any(
        c.content_type == ContentType.CHART and c.image_path and Path(c.image_path).exists()
        for c in chart_resp.citations
    )

    # 3. Scanned OCR page question
    ocr_resp = pipeline.query("Who is the Audit Committee Chair in the internal audit certification memo?")
    assert "Rostova" in ocr_resp.answer
    assert any(c.page_number == 4 for c in ocr_resp.citations)

    # 4. Out-of-domain question should report insufficient info
    oob_resp = pipeline.query("What is the recipe for chocolate chip cookies in Antarctica?")
    assert "does not contain sufficient information" in oob_resp.answer.lower() or "do not contain sufficient information" in oob_resp.answer.lower()


def test_fastapi_endpoints(test_settings, sample_pdf_paths: list[Path], monkeypatch) -> None:
    isolated_pipeline = MultimodalRAGPipeline(test_settings)
    monkeypatch.setattr(api_module, "get_pipeline", lambda: isolated_pipeline)

    client = TestClient(api_module.app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    # Reject non-PDF upload
    bad_up = client.post(
        "/documents/upload",
        files={"file": ("notes.txt", b"hello world", "text/plain")},
    )
    assert bad_up.status_code == 400

    # Valid PDF upload
    pdf_bytes = sample_pdf_paths[1].read_bytes()
    good_up = client.post(
        "/documents/upload",
        files={"file": ("global_retail_metrics_2024.pdf", pdf_bytes, "application/pdf")},
    )
    assert good_up.status_code == 200
    doc_id = good_up.json()["doc_id"]

    docs_res = client.get("/documents")
    assert docs_res.status_code == 200
    assert any(d["doc_id"] == doc_id for d in docs_res.json())

    q_res = client.post("/query", json={"question": "Which channel had the lowest return rate in 2024?"})
    assert q_res.status_code == 200
    body = q_res.json()
    assert "Retail Stores" in body["answer"]
    assert len(body["citations"]) >= 1

    del_res = client.delete(f"/documents/{doc_id}")
    assert del_res.status_code == 200
    assert del_res.json()["deleted"] is True


def test_evaluator_runs_22_questions_comparison(test_settings, sample_pdf_paths: list[Path]) -> None:
    assert len(EVAL_BENCHMARK) >= 20
    pipeline = MultimodalRAGPipeline(test_settings)
    for pdf_path in sample_pdf_paths:
        pipeline.ingest_file(pdf_path)

    evaluator = RAGEvaluator(pipeline)
    report = evaluator.run_comparison(ensure_samples=False)

    assert report["total_questions"] == len(EVAL_BENCHMARK)
    mm = report["multimodal_summary"]
    txt = report["text_only_summary"]
    assert mm["overall_accuracy_pct"] > txt["overall_accuracy_pct"]
    assert mm["table_question_accuracy_pct"] >= 90.0
    assert mm["source_correctness_pct"] >= 90.0
