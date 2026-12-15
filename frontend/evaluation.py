"""Evaluation Dashboard comparing Traditional Text-Only RAG vs. Multimodal RAG."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from backend.evaluator import EVAL_BENCHMARK, RAGEvaluator
from backend.rag_pipeline import MultimodalRAGPipeline
from frontend.styles import render_page_banner


def render_evaluation(pipeline: MultimodalRAGPipeline) -> None:
    render_page_banner(
        "📈 Evaluation Dashboard: Text-Only RAG vs. Multimodal RAG",
        f"Live benchmark across {len(EVAL_BENCHMARK)} test questions spanning Direct Text, Scanned OCR, "
        "Table Numerical, Chart Understanding, Comparisons, Percentage Calculations, and Multi-Source reasoning.",
    )

    col_btn, col_info = st.columns([1.3, 2.7])
    with col_btn:
        run_clicked = st.button("🚀 Run 22-Question Benchmark", type="primary", use_container_width=True)
    with col_info:
        st.caption(
            "Automatically loads sample PDFs if not yet indexed and queries both the plain Text-Only "
            "ChromaDB collection and the Multimodal ChromaDB + Pandas + Vision pipeline."
        )

    if run_clicked:
        with st.spinner("Running 22-question Text-Only vs. Multimodal evaluation benchmark..."):
            evaluator = RAGEvaluator(pipeline)
            report = evaluator.run_comparison(ensure_samples=True)
            st.session_state["eval_report"] = report

    report = st.session_state.get("eval_report")
    if not report:
        st.markdown(
            """
            <div class="cta-box">
                <h3 style="margin:0 0 0.35rem 0; color:#F8FAFC;">Ready to Benchmark</h3>
                <p style="margin:0; color:#CBD5E1; font-size:0.9rem;">
                    Click <b>Run 22-Question Benchmark</b> above to compare Traditional Text-Only RAG against
                    Multimodal RAG on accuracy, numerical exact-match, source correctness, retrieval similarity, and latency.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        preview_df = pd.DataFrame(
            [
                {
                    "ID": tc.question_id,
                    "Category": tc.category,
                    "Question": tc.question,
                    "Expected Document": tc.expected_doc,
                    "Pages": ", ".join(map(str, tc.expected_pages)),
                }
                for tc in EVAL_BENCHMARK
            ]
        )
        with st.expander(f"Preview Benchmark Suite ({len(EVAL_BENCHMARK)} questions)", expanded=False):
            st.dataframe(preview_df, use_container_width=True, hide_index=True)
        return

    txt = report["text_only_summary"]
    mm = report["multimodal_summary"]

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric(
        "Overall Accuracy",
        f"{mm['overall_accuracy_pct']}%",
        delta=f"{mm['overall_accuracy_pct'] - txt['overall_accuracy_pct']:+.1f}% vs Text-Only",
    )
    m2.metric(
        "Table Accuracy",
        f"{mm['table_question_accuracy_pct']}%",
        delta=f"{mm['table_question_accuracy_pct'] - txt['table_question_accuracy_pct']:+.1f}% vs Text-Only",
    )
    m3.metric(
        "Numerical Exact-Match",
        f"{mm['numerical_exact_match_pct']}%",
        delta=f"{mm['numerical_exact_match_pct'] - txt['numerical_exact_match_pct']:+.1f}% vs Text-Only",
    )
    m4.metric(
        "Source Correctness",
        f"{mm['source_correctness_pct']}%",
        delta=f"{mm['source_correctness_pct'] - txt['source_correctness_pct']:+.1f}% vs Text-Only",
    )
    m5.metric(
        "Avg PDF Parse Time",
        f"{report['pdf_parsing_time_avg_sec']:.2f}s",
        help=f"Total parsing time across indexed docs: {report['pdf_parsing_time_total_sec']:.2f}s",
    )

    st.write("")
    s1, s2, s3 = st.columns(3)
    s1.markdown(
        f'<div class="provider-card"><div class="provider-label">Retrieval Quality (Cosine Sim)</div>'
        f'<div class="provider-value">Multimodal: {mm["avg_retrieval_quality"]:.4f} vs Text-Only: {txt["avg_retrieval_quality"]:.4f}</div></div>',
        unsafe_allow_html=True,
    )
    s2.markdown(
        f'<div class="provider-card"><div class="provider-label">Average Query Latency</div>'
        f'<div class="provider-value">Multimodal: {mm["avg_latency_sec"]:.3f}s vs Text-Only: {txt["avg_latency_sec"]:.3f}s</div></div>',
        unsafe_allow_html=True,
    )
    cost_label = f"${mm['avg_cost_per_query_usd']:.6f}" if mm["avg_cost_per_query_usd"] > 0 else "$0.000000 (Local / Fallback)"
    s3.markdown(
        f'<div class="provider-card"><div class="provider-label">Estimated Cost per Query</div>'
        f'<div class="provider-value">{cost_label}</div></div>',
        unsafe_allow_html=True,
    )

    st.write("")
    c1, c2 = st.columns(2)

    with c1:
        overall_df = pd.DataFrame(
            [
                {"Metric": "Overall Accuracy", "System": "Text-Only RAG", "Score (%)": txt["overall_accuracy_pct"]},
                {"Metric": "Overall Accuracy", "System": "Multimodal RAG", "Score (%)": mm["overall_accuracy_pct"]},
                {"Metric": "Table Accuracy", "System": "Text-Only RAG", "Score (%)": txt["table_question_accuracy_pct"]},
                {"Metric": "Table Accuracy", "System": "Multimodal RAG", "Score (%)": mm["table_question_accuracy_pct"]},
                {"Metric": "Numerical Exact-Match", "System": "Text-Only RAG", "Score (%)": txt["numerical_exact_match_pct"]},
                {"Metric": "Numerical Exact-Match", "System": "Multimodal RAG", "Score (%)": mm["numerical_exact_match_pct"]},
                {"Metric": "Source Correctness", "System": "Text-Only RAG", "Score (%)": txt["source_correctness_pct"]},
                {"Metric": "Source Correctness", "System": "Multimodal RAG", "Score (%)": mm["source_correctness_pct"]},
            ]
        )
        fig_overall = px.bar(
            overall_df,
            x="Metric",
            y="Score (%)",
            color="System",
            barmode="group",
            title="Core Quality Metrics: Text-Only vs. Multimodal RAG",
            text_auto=True,
            color_discrete_map={"Text-Only RAG": "#64748B", "Multimodal RAG": "#3B82F6"},
        )
        fig_overall.update_layout(
            yaxis_range=[0, 115],
            height=380,
            margin=dict(l=20, r=20, t=50, b=20),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#E2E8F0",
        )
        st.plotly_chart(fig_overall, use_container_width=True)

    with c2:
        cat_rows = []
        for item in report["by_category"]:
            cat_rows.append({"Category": item["category"], "System": "Text-Only RAG", "Accuracy (%)": item["text_only_accuracy_pct"]})
            cat_rows.append({"Category": item["category"], "System": "Multimodal RAG", "Accuracy (%)": item["multimodal_accuracy_pct"]})
        cat_df = pd.DataFrame(cat_rows)
        fig_cat = px.bar(
            cat_df,
            x="Category",
            y="Accuracy (%)",
            color="System",
            barmode="group",
            title="Accuracy Breakdown by Question Category",
            text_auto=True,
            color_discrete_map={"Text-Only RAG": "#64748B", "Multimodal RAG": "#10B981"},
        )
        fig_cat.update_layout(
            yaxis_range=[0, 115],
            height=380,
            margin=dict(l=20, r=20, t=50, b=20),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#E2E8F0",
        )
        st.plotly_chart(fig_cat, use_container_width=True)

    st.markdown("### Per-Question Comparison Results")
    cat_filter = st.multiselect(
        "Filter by Category",
        sorted({r["category"] for r in report["results"]}),
    )

    detail_rows = []
    for r in report["results"]:
        if cat_filter and r["category"] not in cat_filter:
            continue
        detail_rows.append(
            {
                "ID": r["question_id"],
                "Category": r["category"],
                "Question": r["question"],
                "Expected Source": r["expected_source"],
                "Text-Only Pass": r["text_only"]["answer_correct"],
                "Multimodal Pass": r["multimodal"]["answer_correct"],
                "MM Exact Num": r["multimodal"]["numerical_exact_match"],
                "MM Source OK": r["multimodal"]["source_correct"],
                "MM Retrieval Sim": r["multimodal"]["retrieval_quality"],
                "Multimodal Answer Preview": r["multimodal"]["answer_preview"],
            }
        )
    st.dataframe(pd.DataFrame(detail_rows), use_container_width=True, hide_index=True)
