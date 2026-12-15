"""Dashboard view displaying portfolio KPIs, modality breakdown, quick actions, and system status."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from backend.rag_pipeline import MultimodalRAGPipeline
from utils.sample_data import generate_sample_pdfs


def _go_to(page_key: str) -> None:
    st.session_state["nav_page"] = page_key
    st.rerun()


def render_dashboard(pipeline: MultimodalRAGPipeline) -> None:
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-pill">Multimodal Document Intelligence · ChromaDB + Pandas + Vision</div>
            <h1 class="hero-title">Multimodal RAG for Tables &amp; Images</h1>
            <p class="hero-sub">
                Extract structured tables, charts, diagrams, and scanned pages from complex PDFs.
                Run deterministic Pandas calculations, semantic vector search, and grounded Q&amp;A with
                page-level source verification.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Quick Action Navigation Row
    qa1, qa2, qa3, qa4 = st.columns(4)
    if qa1.button("📤 Upload PDFs", use_container_width=True):
        _go_to("Document Upload")
    if qa2.button("💬 Open AI Chat", use_container_width=True, type="primary"):
        _go_to("AI Chat")
    if qa3.button("🗂️ Explore Documents", use_container_width=True):
        _go_to("Document Explorer")
    if qa4.button("📈 Run 22-Q Benchmark", use_container_width=True):
        _go_to("Evaluation Dashboard")

    st.write("")
    stats = pipeline.get_dashboard_stats()
    docs = pipeline.list_documents()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Documents Uploaded", stats["total_documents"])
    col2.metric("Pages Processed", stats["total_pages"], help=f"Scanned OCR pages: {stats['scanned_pages_count']}")
    col3.metric("Tables Extracted", stats["total_tables"])
    col4.metric(
        "Charts & Images Analyzed",
        stats["total_charts_and_images"],
        help=f"Charts: {stats['total_charts']} | Images: {stats['total_images']}",
    )

    if not docs:
        st.markdown(
            """
            <div class="cta-box">
                <h3 style="margin:0 0 0.4rem 0; color:#F8FAFC;">Get Started in One Click</h3>
                <p style="margin:0; color:#CBD5E1; font-size:0.92rem;">
                    No PDFs are indexed yet. Load the two built-in sample reports (<b>Acme 2024 Annual Financial Report</b>
                    with tables, bar/line/pie charts, and a scanned audit memo page + <b>Global Retail Metrics 2024</b>)
                    or upload your own PDFs to explore the full pipeline.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        c_demo, c_up, _ = st.columns([1.4, 1.1, 1.5])
        if c_demo.button("🚀 Load Sample Demo Reports", type="primary", use_container_width=True):
            with st.spinner("Generating and indexing sample PDFs into ChromaDB..."):
                paths = generate_sample_pdfs(pipeline.settings.samples_dir)
                for p in paths:
                    pipeline.ingest_file(p)
            st.success("Sample PDFs processed and indexed!")
            st.rerun()
        if c_up.button("📄 Upload Your Own PDF", use_container_width=True):
            _go_to("Document Upload")

    st.markdown("### Pipeline Architecture Highlights")
    f1, f2, f3, f4 = st.columns(4)
    with f1:
        st.markdown(
            """
            <div class="feature-card">
                <div class="feature-icon">📝</div>
                <div class="feature-title">Text &amp; Scanned OCR</div>
                <div class="feature-desc">
                    Page-aligned PyMuPDF extraction with automatic RapidOCR fallback on scanned image-only pages.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with f2:
        st.markdown(
            """
            <div class="feature-card">
                <div class="feature-icon">📊</div>
                <div class="feature-title">Tables + Pandas Math</div>
                <div class="feature-desc">
                    Row-safe Markdown &amp; CSV extraction paired with deterministic Pandas lookups, comparisons, and % growth.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with f3:
        st.markdown(
            """
            <div class="feature-card">
                <div class="feature-icon">🖼️</div>
                <div class="feature-title">Vision Chart Analysis</div>
                <div class="feature-desc">
                    Extracts raster figures &amp; vector plots for OpenAI/Gemini/Ollama Vision or local OCR+CV indexing.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with f4:
        st.markdown(
            """
            <div class="feature-card">
                <div class="feature-icon">🔍</div>
                <div class="feature-title">Source Verification</div>
                <div class="feature-desc">
                    Every answer links directly to document name, PDF page number, Markdown tables, and extracted charts.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")
    st.markdown("### Active Pipeline Configuration")
    p_col1, p_col2, p_col3, p_col4 = st.columns(4)
    p_col1.markdown(
        f'<div class="provider-card"><div class="provider-label">LLM Provider</div><div class="provider-value">{stats["providers"]["llm"]}</div></div>',
        unsafe_allow_html=True,
    )
    p_col2.markdown(
        f'<div class="provider-card"><div class="provider-label">Vision Provider</div><div class="provider-value">{stats["providers"]["vision"]}</div></div>',
        unsafe_allow_html=True,
    )
    p_col3.markdown(
        f'<div class="provider-card"><div class="provider-label">Embeddings</div><div class="provider-value">{stats["providers"]["embedding"]}</div></div>',
        unsafe_allow_html=True,
    )
    p_col4.markdown(
        f'<div class="provider-card"><div class="provider-label">ChromaDB Records</div><div class="provider-value">Multimodal: {stats["vector_store"]["multimodal_record_count"]} · Text-Only: {stats["vector_store"]["text_only_record_count"]}</div></div>',
        unsafe_allow_html=True,
    )

    if not docs:
        return

    st.write("")
    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        modality_df = pd.DataFrame(
            [
                {"Modality": "Text Chunks", "Count": stats["total_text_chunks"]},
                {"Modality": "Tables", "Count": stats["total_tables"]},
                {"Modality": "Charts", "Count": stats["total_charts"]},
                {"Modality": "Images", "Count": stats["total_images"]},
            ]
        )
        fig = px.bar(
            modality_df,
            x="Modality",
            y="Count",
            color="Modality",
            title="Indexed Content Breakdown by Modality",
            text_auto=True,
            color_discrete_sequence=["#3B82F6", "#10B981", "#A855F7", "#F59E0B"],
        )
        fig.update_layout(
            showlegend=False,
            height=340,
            margin=dict(l=20, r=20, t=48, b=20),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#E2E8F0",
        )
        st.plotly_chart(fig, use_container_width=True)

    with chart_col2:
        doc_df = pd.DataFrame(
            [
                {
                    "Document": d.doc_name,
                    "Pages": d.total_pages,
                    "Tables": d.num_tables,
                    "Charts/Images": d.num_charts + d.num_images,
                    "Parse Time (s)": d.processing_time_sec,
                }
                for d in docs
            ]
        )
        fig2 = px.bar(
            doc_df,
            x="Document",
            y="Parse Time (s)",
            title="PDF Processing Time per Document (seconds)",
            text_auto=True,
            color_discrete_sequence=["#38BDF8"],
        )
        fig2.update_layout(
            height=340,
            margin=dict(l=20, r=20, t=48, b=20),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#E2E8F0",
        )
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("### Indexed Document Summary")
    summary_rows = [
        {
            "Document Name": d.doc_name,
            "Pages": d.total_pages,
            "Scanned (OCR)": len(d.scanned_pages),
            "Text Chunks": d.num_text_chunks,
            "Tables": d.num_tables,
            "Charts": d.num_charts,
            "Images": d.num_images,
            "Parse Time (s)": d.processing_time_sec,
            "Status": d.status,
        }
        for d in docs
    ]
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)
